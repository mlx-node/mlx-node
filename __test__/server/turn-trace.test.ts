/**
 * Per-turn trace production on the serve path.
 *
 * `SessionRegistry` wraps its model in {@link TurnTraceModel} once, so every
 * `ChatSession` it allocates — `/v1/responses` and `/v1/messages`, streaming
 * or not — appends one JSONL record per completed turn. These tests drive
 * the wrapper and the registry seam with a stub `SessionCapableModel` and a
 * temp-dir `MetricsTrace`.
 */

import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type {
  ChatMessage,
  ChatResult,
  ChatStreamProgress,
  ColdCacheStats,
  ColdSidecarStats,
  MemoryGovernorStatus,
  PromptParts,
  TurnGovernorCounters,
} from '@mlx-node/core';
import {
  ChatSession,
  type ChatStreamControl,
  type ChatStreamEvent,
  type SessionCapableModel,
} from '@mlx-node/lm/chat-session';
import { canonicalCacheRoot } from '@mlx-node/lm/cold-tier';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

const { mockMemoryGovernorCounters, mockMemoryGovernorStatus } = vi.hoisted(() => ({
  mockMemoryGovernorCounters: vi.fn<() => TurnGovernorCounters | null>(() => null),
  mockMemoryGovernorStatus: vi.fn<() => MemoryGovernorStatus | null>(() => null),
}));

vi.mock('@mlx-node/core', () => ({
  __internal__: { clearCache: () => {} },
  memoryGovernorCounters: () => mockMemoryGovernorCounters(),
  memoryGovernorStatus: () => mockMemoryGovernorStatus(),
}));

import {
  MetricsTrace,
  RESIDENCY_DELTA_FIELDS,
  type MetricsTraceRecord,
} from '../../packages/server/src/metrics-trace.js';
import {
  LOAD_RESIDENCY_FIELDS,
  type PipelineStats,
  type TurnProgressSnapshot,
} from '../../packages/server/src/native-progress.js';
import { SessionRegistry } from '../../packages/server/src/session-registry.js';
import {
  CLIENT_SOURCE_HEADER,
  clientSessionOf,
  clientSourceOf,
  MAX_JSON_OBJECT_KEYS,
  MAX_PROMPT_DIVERGE_MESSAGES,
  MAX_PROMPT_FINGERPRINT_BYTES,
  MAX_PROMPT_REUSE_SESSIONS,
  measuredPrefillOf,
  MEDIA_SAMPLE_BYTES,
  PROMPT_REUSE_TTL_MS,
  stampClient,
  TurnTraceModel,
  turnCounters,
  type ClientSource,
  type TracedChatConfig,
  type TurnTraceDeps,
} from '../../packages/server/src/turn-trace.js';
import { WorkLedger } from '../../packages/server/src/work-ledger.js';

const FIXED_NOW = Date.UTC(2026, 6, 21, 12, 0, 0); // 2026-07-21

function coldStats(overrides: Partial<ColdCacheStats> = {}): ColdCacheStats {
  return {
    enabled: true,
    root: '/private/tmp/cache/mlx-paged-v1',
    quotaBytes: 1_000_000,
    hits: 10,
    misses: 4,
    enqueued: 7,
    queueDrops: 1,
    bytesWritten: 2048,
    bytesRestored: 4096,
    evictions: 2,
    corruptions: 0,
    writeErrors: 0,
    restoreDeclines: 3,
    ...overrides,
  };
}

function sidecarStats(overrides: Partial<ColdSidecarStats> = {}): ColdSidecarStats {
  return {
    captureReached: 5,
    chainEmpty: 1,
    boundarySkips: 2,
    alreadyPersisted: 1,
    enqueued: 3,
    queueDrops: 0,
    installed: 4,
    ...overrides,
  };
}

function makeResult(overrides: Partial<ChatResult> = {}): ChatResult {
  return {
    text: 'ok',
    toolCalls: [],
    thinking: undefined,
    thinkingEnabled: true,
    numTokens: 7,
    promptTokens: 100,
    reasoningTokens: 2,
    finishReason: 'stop',
    rawText: 'ok',
    cachedTokens: 60,
    performance: {
      ttftMs: 125,
      prefillTokensPerSecond: 800,
      decodeTokensPerSecond: 50,
      mtpCycles: 3,
      mtpMeanAcceptedTokensTotal: 1.6,
    },
    ...overrides,
  };
}

/** A snapshot as the addon hands it, the native timers left out as an older addon leaves them out. */
function asNative(snap: TurnProgressSnapshot): ChatStreamProgress {
  return snap as ChatStreamProgress;
}

function makeFinalEvent(overrides: Record<string, unknown> = {}): ChatStreamEvent {
  return {
    text: 'ok',
    done: true as const,
    finishReason: 'stop',
    toolCalls: [],
    thinking: null,
    thinkingEnabled: true,
    numTokens: 7,
    promptTokens: 100,
    reasoningTokens: 2,
    rawText: 'ok',
    cachedTokens: 60,
    ...overrides,
  } as ChatStreamEvent;
}

/** A `SessionCapableModel` stub with one scripted result per entry point. */
function makeInner(overrides: Partial<Record<keyof SessionCapableModel, unknown>> = {}): SessionCapableModel {
  const result = makeResult();
  return {
    chatSessionStart: vi.fn(async () => result),
    chatSessionContinue: vi.fn(async () => result),
    chatSessionContinueTool: vi.fn(async () => result),
    chatStreamSessionStart: vi.fn(async function* () {
      yield { text: 'o', done: false as const };
      yield makeFinalEvent();
    }),
    chatStreamSessionContinue: vi.fn(async function* () {
      yield makeFinalEvent();
    }),
    chatStreamSessionContinueTool: vi.fn(async function* () {
      yield makeFinalEvent();
    }),
    resetCaches: vi.fn(async () => {}),
    ...overrides,
  } as unknown as SessionCapableModel;
}

/** A partial store's `residencyInfo()` whose counters the test moves; every other counter stays 0. */
function residencyModel(inner: SessionCapableModel, counters: Record<string, number>): SessionCapableModel {
  return Object.assign(inner, {
    residencyInfo: () => {
      const info: Record<string, unknown> = { residency: 'store-plan', partialExpertSlots: 412, expertCount: 512 };
      for (const key of LOAD_RESIDENCY_FIELDS) info[key] = 0;
      for (const key of RESIDENCY_DELTA_FIELDS) info[key] = 0;
      return { ...info, ...counters };
    },
  });
}

const RESIDENCY_ROW_KEYS: readonly string[] = [...RESIDENCY_DELTA_FIELDS, 'expertResidency', 'expertSlots'];

function traceFile(dir: string): string {
  return join(dir, `2026-07-21-${process.pid}.jsonl`);
}

function readTraceLines(dir: string): MetricsTraceRecord[] {
  return readFileSync(traceFile(dir), 'utf8')
    .split('\n')
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line) as MetricsTraceRecord);
}

describe('TurnTraceModel', () => {
  let dir: string;
  const savedEnv = process.env.MLX_AGENT_METRICS;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-turn-trace-'));
    delete process.env.MLX_AGENT_METRICS;
    mockMemoryGovernorCounters.mockReset();
    mockMemoryGovernorCounters.mockReturnValue(null);
    mockMemoryGovernorStatus.mockReset();
    mockMemoryGovernorStatus.mockReturnValue(null);
  });

  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
    if (savedEnv === undefined) delete process.env.MLX_AGENT_METRICS;
    else process.env.MLX_AGENT_METRICS = savedEnv;
    mockMemoryGovernorCounters.mockReset();
    mockMemoryGovernorCounters.mockReturnValue(null);
    mockMemoryGovernorStatus.mockReset();
    mockMemoryGovernorStatus.mockReturnValue(null);
  });

  it('records one allowlisted line per completed non-streaming turn', async () => {
    const inner = makeInner();
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    let coldCalls = 0;
    const model = new TurnTraceModel(inner, {
      modelName: 'qwen-small',
      trace,
      now: () => FIXED_NOW,
      // First call: turn-start baseline. Second: end-of-turn snapshot.
      coldStats: () => coldStats({ hits: 10 + coldCalls++ * 2 }),
      sidecarStats: () => sidecarStats(),
      watermarks: { cold: {}, sidecar: {} },
    });

    const result = await model.chatSessionContinue([{ role: 'user', content: 'hi' }], {
      cacheOwnerId: 'owner-1',
    });
    expect(result.finishReason).toBe('stop');

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatchObject({
      v: 2,
      pid: process.pid,
      outcome: 'ok',
      endpoint: 'other',
      stream: false,
      dispatch: 'continue',
      sessionId: 'owner-1',
      model: 'qwen-small',
      finishReason: 'stop',
      promptTokens: 100,
      cachedTokens: 60,
      outputTokens: 7,
      reasoningTokens: 2,
      ttftMs: 125,
      decodeTps: 50,
      mtpCycles: 3,
      mtpMeanAccepted: 1.6,
      // Baseline hits=10, end hits=12 → delta 2.
      coldHits: 2,
      coldMisses: 0,
      coldCorruptionsTotal: 0,
      coldEnabled: true,
      coldRoot: '/private/tmp/cache/mlx-paged-v1',
      coldSidecarCaptureReached: 0,
      durationMs: 0,
    });
    // Non-streamed turn derives prefillMs & prefillTokens from prefillTokensPerSecond & (promptTokens - cachedTokens).
    expect(lines[0]!.prefillTokens).toBe(40);
    expect(lines[0]!.prefillMs).toBe(50);
    expect('prefillTps' in lines[0]!).toBe(false);
    // Free text from the result must never reach the file.
    const raw = readFileSync(traceFile(dir), 'utf8');
    expect(raw).not.toContain('"text"');
    expect(raw).not.toContain('rawText');
  });

  // A drafted turn's line names its drafted cycles, the drafts proposed and
  // accepted over them, and the rows per verify.
  // Mutation: drop `mtpProposed` from the line → red.
  // Mutation: rows per verify read as the drafts alone → red.
  it('names the drafted cycles, proposed, accepted and rows per verify of a drafted turn', async () => {
    const drafted = makeResult({
      performance: {
        ttftMs: 125,
        prefillTokensPerSecond: 800,
        decodeTokensPerSecond: 50,
        mtpCycles: 4,
        mtpMeanDepth: 2.5,
        mtpMeanAcceptedTokens: 1.25,
        mtpMeanAcceptedTokensTotal: 2.25,
      },
    });
    const model = new TurnTraceModel(makeInner({ chatSessionContinue: vi.fn(async () => drafted) }), {
      modelName: 'flash-next',
      trace: new MetricsTrace({ dir, now: () => FIXED_NOW }),
      now: () => FIXED_NOW,
      coldStats: () => undefined,
      sidecarStats: () => undefined,
      watermarks: { cold: {}, sidecar: {} },
    });
    await model.chatSessionContinue([{ role: 'user', content: 'hi' }], { cacheOwnerId: 'owner-1' });
    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({
      mtpCycles: 4,
      mtpProposed: 10,
      mtpAcceptedDrafts: 5,
      mtpVerifyRows: 3.5,
      mtpMeanAccepted: 2.25,
    });
  });

  it('attributes a turn to the requesting alias stamped on the config', async () => {
    // One SessionRegistry (and one wrapper) serves every alias of a model;
    // the request's modelAlias must win over the binding name.
    const model = new TurnTraceModel(makeInner(), {
      modelName: 'qwen-small',
      trace: new MetricsTrace({ dir, now: () => FIXED_NOW }),
      now: () => FIXED_NOW,
      coldStats: () => coldStats(),
      sidecarStats: () => sidecarStats(),
      watermarks: { cold: {}, sidecar: {} },
    });
    await model.chatSessionContinue([{ role: 'user', content: 'hi' }], {
      modelAlias: 'qwen-small-q4',
    } as Parameters<typeof model.chatSessionContinue>[1]);

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(1);
    expect(lines[0].model).toBe('qwen-small-q4');
  });

  it('resolves the fallback modelName per turn so a surviving alias wins', async () => {
    // Aliased models share one registry built under the FIRST name; when
    // that name is unregistered the resolver must surface a live alias,
    // not keep stamping the dead one.
    let current: string | undefined = 'alias-a';
    const model = new TurnTraceModel(makeInner(), {
      modelName: () => current,
      trace: new MetricsTrace({ dir, now: () => FIXED_NOW }),
      now: () => FIXED_NOW,
      coldStats: () => coldStats(),
      sidecarStats: () => sidecarStats(),
      watermarks: { cold: {}, sidecar: {} },
    });
    current = 'alias-b';
    await model.chatSessionContinue([{ role: 'user', content: 'hi' }], null);

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(1);
    expect(lines[0].model).toBe('alias-b');
  });

  it('sums overlapping turns without double-counting shared counter advances', async () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    // One mutable counter both turns read. Timeline: slow begins (seeds at
    // 10) → slow bumps +2 → fast begins → fast bumps +1 → fast finishes
    // (reads 13) → slow bumps +3 → slow finishes (reads 16). Real advance
    // across both turns is 16 − 10 = 6; naive per-turn baselines would
    // record 6 + 3 = 9, counting the +2 window twice.
    let counter = 10;
    const bump = (n: number) => {
      counter += n;
    };
    const sharedMarks = { cold: {}, sidecar: {} };
    const makeModel = (chatSessionContinue: () => Promise<ChatResult>) =>
      new TurnTraceModel(makeInner({ chatSessionContinue }), {
        modelName: 'qwen-small',
        trace,
        now: () => FIXED_NOW,
        coldStats: () => coldStats({ hits: counter }),
        sidecarStats: () => sidecarStats(),
        // The two wrappers share one marks store — same as every registry
        // wrapper in a serve process sharing SHARED_WATERMARKS.
        watermarks: sharedMarks,
      });
    const slow = makeModel(async () => {
      bump(2);
      const result = makeResult();
      bump(3);
      return result;
    });
    const fast = makeModel(async () => {
      bump(1);
      return makeResult();
    });

    const slowTurn = slow.chatSessionContinue([]);
    // Let slow's synchronous begin + inner dispatch run before fast begins.
    await Promise.resolve();
    await fast.chatSessionContinue([]);
    await slowTurn;

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(2);
    const hits = lines.map((l) => l.coldHits ?? 0);
    // Attribution may skew toward one turn; the sum is exact and monotone.
    expect(hits.reduce((a, b) => a + b, 0)).toBe(6);
    for (const h of hits) expect(h).toBeGreaterThanOrEqual(0);
  });

  it('records after the terminal streaming event and streams every event through', async () => {
    const inner = makeInner();
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const model = new TurnTraceModel(inner, {
      modelName: 'qwen-small',
      trace,
      now: () => FIXED_NOW,
      coldStats: () => coldStats(),
      sidecarStats: () => sidecarStats(),
      watermarks: { cold: {}, sidecar: {} },
    });

    const seen: ChatStreamEvent[] = [];
    for await (const event of model.chatStreamSessionStart([{ role: 'user', content: 'hi' }])) {
      seen.push(event);
    }
    expect(seen).toHaveLength(2);
    expect(seen[1]).toMatchObject({ done: true, finishReason: 'stop' });

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatchObject({
      finishReason: 'stop',
      outputTokens: 7,
      cachedTokens: 60,
      // coldStats() returns the same snapshot at start and end → zero deltas.
      coldHits: 0,
      coldEnabled: true,
    });
    expect(lines[0].traceId).toBeTruthy();
  });

  function deps(overrides: Partial<TurnTraceDeps> = {}): TurnTraceDeps {
    return {
      modelName: 'qwen-small',
      trace: new MetricsTrace({ dir, now: () => FIXED_NOW }),
      now: () => FIXED_NOW,
      coldStats: () => coldStats(),
      sidecarStats: () => sidecarStats(),
      watermarks: { cold: {}, sidecar: {} },
      memory: () => ({ activeBytes: 1000, peakBytes: 2000 }),
      pipelineStats: () => null,
      stateTierMode: () => undefined,
      ...overrides,
    };
  }

  function progress(overrides: Partial<TurnProgressSnapshot> = {}): ChatStreamProgress {
    return asNative({
      phase: 'decode',
      prefillTotal: 40,
      prefillDone: 40,
      cachedTokens: 60,
      generatedTokens: 5,
      ...overrides,
    });
  }

  it('records an error turn when the dispatch throws', async () => {
    const model = new TurnTraceModel(
      makeInner({
        chatSessionContinueTool: vi.fn(async () => {
          throw new Error('native exploded with secret prompt text');
        }),
      }),
      deps(),
    );
    await expect(model.chatSessionContinueTool([])).rejects.toThrow('native exploded');

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatchObject({
      outcome: 'error',
      errorKind: 'exception',
      finishReason: 'error',
      dispatch: 'continue_tool',
      stream: false,
      memActiveBytes: 1000,
      memPeakBytes: 2000,
    });
    // A non-stream turn has no progress snapshot to place the failure.
    expect('failPhase' in lines[0]!).toBe(false);
    expect(readFileSync(traceFile(dir), 'utf8')).not.toContain('secret');
  });

  it('records a cancelled turn when the signal aborted', async () => {
    const controller = new AbortController();
    const model = new TurnTraceModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          controller.abort();
          throw new Error('aborted');
        }),
      }),
      deps(),
    );
    await expect(model.chatSessionStart([], null, controller.signal)).rejects.toThrow('aborted');

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatchObject({ outcome: 'cancelled', finishReason: 'cancelled' });
    expect('errorKind' in lines[0]!).toBe(false);
  });

  it('records a cancelled stream that ended without a terminal event', async () => {
    const model = new TurnTraceModel(
      makeInner({
        chatStreamSessionStart: vi.fn(async function* (
          _messages: unknown,
          _config: unknown,
          _signal: unknown,
          ref?: ChatStreamControl,
        ) {
          const snap = progress({ phase: 'decode', generatedTokens: 3, decodeElapsedMs: 10, prefillElapsedMs: 5 });
          if (ref) ref.read = () => snap;
          try {
            yield { text: 'a', done: false as const };
            yield { text: 'b', done: false as const };
          } finally {
            if (ref) ref.read = null;
          }
        }),
      }),
      deps(),
    );
    // The consumer stops early: `return()` on the generator.
    for await (const _ of model.chatStreamSessionStart([])) break;

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatchObject({
      outcome: 'cancelled',
      finishReason: 'cancelled',
      stream: true,
      failPhase: 'decode',
      outputTokens: 3,
      cachedTokens: 60,
      promptTokens: 100,
      prefillDoneTokens: 40,
    });
  });

  it('records finishReason error as outcome error with errorKind finish_error', async () => {
    const model = new TurnTraceModel(
      makeInner({ chatSessionStart: vi.fn(async () => makeResult({ finishReason: 'error', numTokens: 4 })) }),
      deps(),
    );
    const result = await model.chatSessionStart([]);
    expect(result.finishReason).toBe('error');

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatchObject({
      outcome: 'error',
      errorKind: 'finish_error',
      finishReason: 'error',
      outputTokens: 4,
      promptTokens: 100,
    });
  });

  it('does not record the media-held restart reroute', async () => {
    const before = turnCounters();
    const model = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          throw new Error('IMAGE_CHANGE_REQUIRES_SESSION_RESTART: images changed');
        }),
      }),
      deps(),
    );
    await expect(model.chatSessionContinue([])).rejects.toThrow('IMAGE_CHANGE_REQUIRES_SESSION_RESTART');

    expect(existsSync(traceFile(dir))).toBe(false);
    expect(model.turnStats().live).toBe(0);
    const after = turnCounters();
    expect(after.error).toBe(before.error);
    expect(after.cancelled).toBe(before.cancelled);
  });

  it('failed turns carry no cold deltas and still advance the marks', async () => {
    let counter = 10;
    const shared = deps({ coldStats: () => coldStats({ hits: counter }), watermarks: { cold: {}, sidecar: {} } });
    const failing = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          counter += 3;
          throw new Error('native exploded');
        }),
      }),
      shared,
    );
    const passing = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          counter += 1;
          return makeResult();
        }),
      }),
      shared,
    );
    await expect(failing.chatSessionContinue([])).rejects.toThrow('native exploded');
    await passing.chatSessionContinue([]);

    const lines = readTraceLines(dir);
    expect(lines.map((l) => l.outcome)).toEqual(['error', 'ok']);
    for (const key of Object.keys(lines[0]!)) expect(key.startsWith('cold')).toBe(false);
    expect(lines[1]!.coldHits).toBe(1);
  });

  it('captures the last progress snapshot when the stream bridge clears the reader', async () => {
    const model = new TurnTraceModel(
      makeInner({
        chatStreamSessionContinue: vi.fn(async function* (
          _messages: unknown,
          _config: unknown,
          _signal: unknown,
          ref?: ChatStreamControl,
        ) {
          let snap = progress({ phase: 'prefill', prefillDone: 10, generatedTokens: undefined, prefillElapsedMs: 3 });
          if (ref) ref.read = () => snap;
          try {
            yield { text: '', done: false as const };
            snap = progress({ phase: 'done', prefillDone: 20, generatedTokens: undefined, prefillElapsedMs: 8 });
            throw new Error('native failure in prefill');
          } finally {
            if (ref) ref.read = null;
          }
        }),
      }),
      deps(),
    );
    await expect(async () => {
      for await (const _ of model.chatStreamSessionContinue([])) {
        // drains until the throw
      }
    }).rejects.toThrow('native failure');

    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({
      outcome: 'error',
      errorKind: 'exception',
      failPhase: 'prefill',
      prefillDoneTokens: 20,
    });
  });

  it("forwards progress to the caller's ref", async () => {
    const seen: Array<ChatStreamProgress | null> = [];
    const outer: ChatStreamControl = { read: null, stop: null };
    const model = new TurnTraceModel(
      makeInner({
        chatStreamSessionStart: vi.fn(async function* (
          _messages: unknown,
          _config: unknown,
          _signal: unknown,
          ref?: ChatStreamControl,
        ) {
          const snap = progress();
          if (ref) ref.read = () => snap;
          try {
            yield { text: 'a', done: false as const };
            yield makeFinalEvent();
          } finally {
            if (ref) ref.read = null;
          }
        }),
      }),
      deps(),
    );
    for await (const event of model.chatStreamSessionStart([], null, undefined, outer)) {
      if (!event.done) seen.push(outer.read?.() ?? null);
    }
    expect(seen).toEqual([progress()]);
    expect(outer.read).toBeNull();
  });

  it("forwards stop to the caller's control", async () => {
    const nativeStop = vi.fn(() => true);
    const outer: ChatStreamControl = { read: null, stop: null };
    const stopped: boolean[] = [];
    const model = new TurnTraceModel(
      makeInner({
        chatStreamSessionStart: vi.fn(async function* (
          _messages: unknown,
          _config: unknown,
          _signal: unknown,
          control?: ChatStreamControl,
        ) {
          if (control) control.stop = nativeStop;
          try {
            yield { text: 'a', done: false as const };
            yield makeFinalEvent();
          } finally {
            if (control) control.stop = null;
          }
        }),
      }),
      deps(),
    );
    for await (const event of model.chatStreamSessionStart([], null, undefined, outer)) {
      if (!event.done) stopped.push(outer.stop?.() ?? false);
    }
    expect(stopped).toEqual([true]);
    expect(nativeStop).toHaveBeenCalledTimes(1);
    expect(outer.stop).toBeNull();
  });

  // Mutation: `finishTurn` ignores `stopped` → red (toolCallCount 1).
  it('a turn a stop match ended records no tool calls, as ChatSession reports it', async () => {
    const call = { id: 'c1', name: 'read', arguments: '{}', status: 'ok', rawContent: '' };
    const turn = async (stopAccepted: boolean | null): Promise<void> => {
      const outer: ChatStreamControl = { read: null, stop: null };
      const model = new TurnTraceModel(
        makeInner({
          chatStreamSessionStart: vi.fn(async function* (
            _messages: unknown,
            _config: unknown,
            _signal: unknown,
            control?: ChatStreamControl,
          ) {
            if (control) control.stop = () => stopAccepted === true;
            try {
              yield { text: 'a', done: false as const };
              yield makeFinalEvent({ toolCalls: [call] });
            } finally {
              if (control) control.stop = null;
            }
          }),
        }),
        deps(),
      );
      for await (const event of model.chatStreamSessionStart([], null, undefined, outer)) {
        if (!event.done && stopAccepted !== null) outer.stop?.();
      }
    };
    await turn(true);
    await turn(false);
    await turn(null);
    expect(readTraceLines(dir).map((line) => line.toolCallCount)).toEqual([0, 1, 1]);
  });

  /** A streamed turn whose reader returns `snap` through the terminal event, then `after` until cleared. */
  function streamWith(
    snap: () => TurnProgressSnapshot,
    final: ChatStreamEvent = makeFinalEvent(),
    after?: TurnProgressSnapshot,
  ) {
    return makeInner({
      chatStreamSessionStart: vi.fn(async function* (
        _messages: unknown,
        _config: unknown,
        _signal: unknown,
        ref?: ChatStreamControl,
      ) {
        let read = snap;
        if (ref) ref.read = () => asNative(read());
        try {
          yield { text: 'a', done: false as const };
          yield final;
          if (after !== undefined) read = () => after;
        } finally {
          if (ref) ref.read = null;
        }
      }),
    });
  }

  async function drainStart(model: TurnTraceModel): Promise<void> {
    for await (const _ of model.chatStreamSessionStart([])) {
      // drains
    }
  }

  const FINISHED = { phase: 'done', prefillTotal: 400, prefillElapsedMs: 250, decodeElapsedMs: 900 } as const;

  it('records the measured prefill window of a finished stream', async () => {
    const model = new TurnTraceModel(
      streamWith(() => ({ ...FINISHED })),
      deps(),
    );
    await drainStart(model);
    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({ outcome: 'ok', stream: true, prefillMs: 250, prefillTokens: 400 });
    expect('prefillOwnMs' in line!).toBe(false);
    expect('prefillTps' in line!).toBe(false);
  });

  it('persists prefillOwnMs directly from native TurnProgress independent of ttftPartsMs.ownPrefill', async () => {
    const model = new TurnTraceModel(
      streamWith(
        () => ({ ...FINISHED, prefillOwnMs: 82.5 }),
        makeFinalEvent({
          performance: {
            ttftMs: 260,
            prefillTokensPerSecond: 1600,
            decodeTokensPerSecond: 50,
            ttftPartsMs: { ownPrefill: 190, claimWait: 10, decode: 50, otherPrefill: 10 },
          },
        }),
      ),
      deps(),
    );
    await drainStart(model);
    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({
      outcome: 'ok',
      prefillMs: 250,
      prefillOwnMs: 82.5,
      prefillTokens: 400,
      ttftPartsMs: { ownPrefill: 190, claimWait: 10, decode: 50, otherPrefill: 10 },
    });

    // Zero or non-finite prefillOwnMs is omitted even when ttftPartsMs.ownPrefill is present.
    const zeroModel = new TurnTraceModel(
      streamWith(
        () => ({ ...FINISHED, prefillOwnMs: 0 }),
        makeFinalEvent({
          performance: {
            ttftMs: 260,
            prefillTokensPerSecond: 1600,
            decodeTokensPerSecond: 50,
            ttftPartsMs: { ownPrefill: 190, claimWait: 10, decode: 50, otherPrefill: 10 },
          },
        }),
      ),
      deps(),
    );
    await drainStart(zeroModel);
    const lines = readTraceLines(dir);
    expect('prefillOwnMs' in lines[1]!).toBe(false);
  });

  it('writes no prefill window when native never began a prefill', async () => {
    const model = new TurnTraceModel(
      streamWith(() => ({ phase: 'done', prefillElapsedMs: 250, decodeElapsedMs: 900 })),
      deps(),
    );
    await drainStart(model);
    const [line] = readTraceLines(dir);
    expect(line!.outcome).toBe('ok');
    expect('prefillMs' in line!).toBe(false);
    expect('prefillTokens' in line!).toBe(false);
  });

  it('writes no prefill window while the window is still running', async () => {
    const model = new TurnTraceModel(
      streamWith(() => ({ phase: 'done', prefillTotal: 400, prefillElapsedMs: 250 })),
      deps(),
    );
    await drainStart(model);
    const [line] = readTraceLines(dir);
    expect('prefillMs' in line!).toBe(false);
    expect('prefillTokens' in line!).toBe(false);
  });

  it('reads the prefill window at the terminal event, before the reader is cleared', async () => {
    const model = new TurnTraceModel(
      streamWith(() => ({ ...FINISHED }), makeFinalEvent(), { phase: 'done', prefillElapsedMs: 9 }),
      deps(),
    );
    await drainStart(model);
    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({ prefillMs: 250, prefillTokens: 400 });
  });

  it('still records the turn when the progress reader throws', async () => {
    const model = new TurnTraceModel(
      streamWith(() => {
        throw new Error('handle gone');
      }),
      deps(),
    );
    await drainStart(model);
    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({ outcome: 'ok', finishReason: 'stop', outputTokens: 7 });
    expect('prefillMs' in line!).toBe(false);
  });

  it('a finish_error stream carries no prefill window', async () => {
    const model = new TurnTraceModel(
      streamWith(() => ({ ...FINISHED }), makeFinalEvent({ finishReason: 'error', numTokens: 0 })),
      deps(),
    );
    await drainStart(model);
    const [line] = readTraceLines(dir);
    expect(line!.outcome).toBe('error');
    expect('prefillMs' in line!).toBe(false);
    expect('prefillTokens' in line!).toBe(false);
  });

  it('a cancelled stream carries no prefill window', async () => {
    const controller = new AbortController();
    const model = new TurnTraceModel(
      streamWith(() => ({ ...FINISHED })),
      deps(),
    );
    for await (const event of model.chatStreamSessionStart([], null, controller.signal)) {
      if (!event.done) {
        controller.abort();
        break;
      }
    }
    const [line] = readTraceLines(dir);
    expect(line!.outcome).toBe('cancelled');
    expect('prefillMs' in line!).toBe(false);
    expect('prefillTokens' in line!).toBe(false);
  });

  it('measuredPrefillOf rejects a snapshot that is not a measured window', () => {
    expect(measuredPrefillOf(null)).toBeUndefined();
    expect(measuredPrefillOf(undefined)).toBeUndefined();
    expect(measuredPrefillOf({ ...FINISHED, prefillTotal: 0 })).toBeUndefined();
    expect(measuredPrefillOf({ ...FINISHED, prefillElapsedMs: 0 })).toBeUndefined();
    expect(measuredPrefillOf({ ...FINISHED, prefillElapsedMs: Number.NaN })).toBeUndefined();
    expect(measuredPrefillOf({ ...FINISHED, prefillTotal: 1.5 })).toBeUndefined();
    expect(measuredPrefillOf({ ...FINISHED })).toEqual({ prefillMs: 250, prefillTokens: 400 });
  });

  it('stamps queueMs, loadWaitMs, resolveMs, preDispatchMs and endpoint from turnMeta', async () => {
    const model = new TurnTraceModel(makeInner(), deps());
    const config: TracedChatConfig = {
      turnMeta: { endpoint: 'responses', queueMs: 3, loadWaitMs: 4, resolveMs: 5, preDispatchMs: 15 },
      tools: [
        { type: 'function', function: { name: 'a' } },
        { type: 'function', function: { name: 'b' } },
      ] as TracedChatConfig['tools'],
    };
    await model.chatSessionStart(
      [{ role: 'user', content: 'x', images: [new Uint8Array(1), new Uint8Array(1)] }],
      config,
    );

    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({
      endpoint: 'responses',
      queueMs: 3,
      loadWaitMs: 4,
      resolveMs: 5,
      preDispatchMs: 15,
      toolCount: 2,
      imageCount: 2,
      dispatch: 'start',
      toolCallCount: 0,
    });
  });

  it('records the retained slot reason and request-start first-token latency across wait/slot/server prep', async () => {
    const model = new TurnTraceModel(
      streamWith(() =>
        progress({
          phase: 'done',
          lastSlotReason: 'prefill_order',
          waitMs: 20,
          slotMs: 5_300,
          prepareMs: 30,
          firstTokenMs: 5_350,
          prefillTotal: 40,
          prefillElapsedMs: 461,
          decodeElapsedMs: 1_200,
          generatedTokens: 10,
        }),
      ),
      deps(),
    );
    for await (const _ of model.chatStreamSessionStart([], {
      turnMeta: {
        endpoint: 'messages',
        preDispatchMs: 25,
        handlerStartedAt: FIXED_NOW - 100,
      },
    } as TracedChatConfig)) {
      // drains
    }

    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({
      slotReason: 'prefill_order',
      nativeFirstTokenMs: 5_350,
      startToFirstTokenMs: 5_450,
      waitMs: 20,
      slotMs: 5_300,
      prepareMs: 30,
      serverPrepMs: 75,
    });
    expect(line.ttftMs).toBeUndefined();
  });

  // Mutation: drop the outcome copy from `finishTurn` → red.
  it('records the thinking config and the native thought outcome, plain and streamed, stop and length', async () => {
    const outcome = {
      reasoningClose: 'cycle',
      reasoningCutAt: 764,
      reasoningCyclePeriod: 300,
      reasoningStrayCloses: 1,
    };
    const config = (): TracedChatConfig =>
      ({
        maxNewTokens: 28_384,
        thinkingTokenBudget: 12_000,
        thinkingCycleGuard: true,
        thinkingEndText: 'the end text never reaches the record',
        turnMeta: { endpoint: 'messages', thinkingBudgetFrom: 'server' },
      }) as TracedChatConfig;
    const want = {
      ...outcome,
      thinkingBudget: 12_000,
      thinkingBudgetFrom: 'server',
      thinkingGuard: true,
      outputCap: 28_384,
    };
    for (const finishReason of ['stop', 'length']) {
      const plain = new TurnTraceModel(
        makeInner({ chatSessionStart: vi.fn(async () => makeResult({ finishReason, ...outcome } as never)) }),
        deps(),
      );
      await plain.chatSessionStart([], config());
      const streamed = new TurnTraceModel(
        makeInner({
          chatStreamSessionStart: vi.fn(async function* () {
            yield makeFinalEvent({ finishReason, ...outcome });
          }),
        }),
        deps(),
      );
      for await (const _event of streamed.chatStreamSessionStart([], config())) {
        // drain
      }
    }
    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(4);
    for (const line of lines) expect(line).toMatchObject(want);
    expect(lines.map((line) => line.finishReason)).toEqual(['stop', 'stop', 'length', 'length']);
    expect(JSON.stringify(lines)).not.toContain('the end text');
  });

  it('drops an outcome value outside its list, and writes none of the fields an older addon does not send', async () => {
    const odd = new TurnTraceModel(
      makeInner({
        chatSessionStart: vi.fn(async () =>
          makeResult({
            reasoningClose: 'gave-up',
            reasoningCutAt: -1,
            reasoningCyclePeriod: 0,
            reasoningStrayCloses: 1.5,
          } as never),
        ),
      }),
      deps(),
    );
    await odd.chatSessionStart([], { turnMeta: { endpoint: 'messages', thinkingBudgetFrom: 'elsewhere' } } as never);
    const old = new TurnTraceModel(makeInner(), deps());
    await old.chatSessionStart([], { maxNewTokens: 64 });
    const [first, second] = readTraceLines(dir);
    for (const key of [
      'reasoningClose',
      'reasoningCutAt',
      'reasoningCyclePeriod',
      'reasoningStrayCloses',
      'thinkingBudget',
      'thinkingBudgetFrom',
      'thinkingGuard',
    ]) {
      expect([key, key in first!]).toEqual([key, false]);
      expect([key, key in second!]).toEqual([key, false]);
    }
    expect(second!.outputCap).toBe(64);
  });

  it('records a turn with no turnMeta as endpoint other', async () => {
    const model = new TurnTraceModel(makeInner(), deps());
    await model.chatSessionStart([]);
    const [line] = readTraceLines(dir);
    expect(line!.endpoint).toBe('other');
    expect('queueMs' in line!).toBe(false);
  });

  it('a stream that ends in an error after decode began records failPhase decode', async () => {
    const model = new TurnTraceModel(
      makeInner({
        chatStreamSessionStart: vi.fn(async function* (
          _messages: unknown,
          _config: unknown,
          _signal: unknown,
          ref?: ChatStreamControl,
        ) {
          // Native flips the phase to `done` before it sends the error.
          const snap = progress({ phase: 'done', prefillElapsedMs: 5, decodeElapsedMs: 9, generatedTokens: 6 });
          if (ref) ref.read = () => snap;
          try {
            yield { text: 'a', done: false as const };
            throw new Error('decode failure');
          } finally {
            if (ref) ref.read = null;
          }
        }),
      }),
      deps(),
    );
    await expect(async () => {
      for await (const _ of model.chatStreamSessionStart([])) {
        // drains until the throw
      }
    }).rejects.toThrow('decode failure');
    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({ outcome: 'error', failPhase: 'decode', outputTokens: 6 });
  });

  it('a finish_error turn reads the live progress, not the captured one', async () => {
    const model = new TurnTraceModel(
      makeInner({
        chatStreamSessionStart: vi.fn(async function* (
          _messages: unknown,
          _config: unknown,
          _signal: unknown,
          ref?: ChatStreamControl,
        ) {
          const snap = progress({ phase: 'done', prefillElapsedMs: 5, decodeElapsedMs: undefined, prefillDone: 12 });
          if (ref) ref.read = () => snap;
          try {
            yield makeFinalEvent({ finishReason: 'error', numTokens: 0 });
          } finally {
            if (ref) ref.read = null;
          }
        }),
      }),
      deps(),
    );
    for await (const _ of model.chatStreamSessionStart([])) {
      // drains
    }
    const [line] = readTraceLines(dir);
    expect(line).toMatchObject({
      outcome: 'error',
      errorKind: 'finish_error',
      failPhase: 'prefill',
      prefillDoneTokens: 12,
    });
  });

  // Mutation: read the window from `inner.contextLimits()` again → red (spy count).
  it('stamps modelId, modelType and ctxWindow from identity, preferring the served window', async () => {
    const identity = { modelId: 'Qwen3.6-27B', modelType: 'qwen3_5', contextWindow: 131072 };
    const contextLimits = vi.fn(() => ({
      trainedWindowTokens: 262144,
      effectiveWindowTokens: 99999,
      pagedBlockCapacity: 0,
      pagedBlockSize: 0,
    }));
    const withLimits = new TurnTraceModel(makeInner({ contextLimits }), deps({ identity, ctxWindow: 65536 }));
    const withoutLimits = new TurnTraceModel(makeInner(), deps({ identity }));
    await withLimits.chatSessionStart([], { modelAlias: 'claude-haiku-4-5' } as TracedChatConfig);
    await withoutLimits.chatSessionStart([]);

    const lines = readTraceLines(dir);
    expect(lines[0]).toMatchObject({
      model: 'claude-haiku-4-5',
      modelId: 'Qwen3.6-27B',
      modelType: 'qwen3_5',
      ctxWindow: 65536,
    });
    expect(lines[1]).toMatchObject({ model: 'qwen-small', modelId: 'Qwen3.6-27B', ctxWindow: 131072 });
    expect(contextLimits).not.toHaveBeenCalled();
  });

  // A qwen3_5 / qwen3_5_moe turn's disk cache is the SSD state tier, which
  // `coldEnabled` (the process tier) does not see: the record carries its mode.
  // Mutation: drop the family gate → the qwen3 line carries `stateTier` → red.
  // Mutation: drop the `stateTier` write → the qwen3_5 lines lack it → red.
  it('records the SSD state tier mode on qwen3_5 and qwen3_5_moe turns only', async () => {
    const tierOf = (modelType: string) =>
      new TurnTraceModel(
        makeInner(),
        deps({
          identity: { modelId: modelType, modelType, contextWindow: 4096 },
          coldStats: () => coldStats({ enabled: false, root: '' }),
          stateTierMode: () => 'persistent',
        }),
      );
    await tierOf('qwen3_5').chatSessionStart([]);
    await tierOf('qwen3_5_moe').chatSessionStart([]);
    await tierOf('qwen3').chatSessionStart([]);
    await new TurnTraceModel(
      makeInner(),
      deps({ identity: { modelId: 'q', modelType: 'qwen3_5', contextWindow: 4096 }, stateTierMode: () => 'later' }),
    ).chatSessionStart([]);

    const lines = readTraceLines(dir);
    expect(lines[0]).toMatchObject({ modelType: 'qwen3_5', coldEnabled: false, stateTier: 'persistent' });
    expect(lines[1]).toMatchObject({ modelType: 'qwen3_5_moe', coldEnabled: false, stateTier: 'persistent' });
    expect(lines[2]).toMatchObject({ modelType: 'qwen3', coldEnabled: false });
    expect(lines[2]).not.toHaveProperty('stateTier');
    expect(lines[3]).not.toHaveProperty('stateTier');
  });

  // Flash Next's tier is its own: the governor never sees it, so with no reader
  // passed in the row takes the wrapped model's `stateTierMode()`. Its proof of
  // persistence is this field; `coldEnabled` stays false.
  // Mutation: leave `qwen4_exp` out of `COLD_TIER_STATE_FAMILIES` → red.
  // Mutation: read the governor instead of the model's method → red.
  it('a qwen4_exp turn records its model tier', async () => {
    for (const mode of ['persistent', 'temp']) {
      const inner = Object.assign(makeInner(), { stateTierMode: () => mode });
      await new TurnTraceModel(
        inner,
        deps({
          identity: { modelId: 'flash', modelType: 'qwen4_exp', contextWindow: 4096 },
          coldStats: () => coldStats({ enabled: false, root: '' }),
          stateTierMode: undefined,
        }),
      ).chatSessionStart([]);
    }

    const lines = readTraceLines(dir);
    expect(lines[0]).toMatchObject({ modelType: 'qwen4_exp', coldEnabled: false, stateTier: 'persistent' });
    expect(lines[1]).toMatchObject({ modelType: 'qwen4_exp', coldEnabled: false, stateTier: 'temp' });
  });

  it('a model exposing coldCacheStats() records per-model cold counters isolated per instance', async () => {
    let hitsA = 0;
    let restoredA = 0;
    let failNextA = false;
    const innerA = Object.assign(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          if (failNextA) {
            hitsA += 4;
            restoredA += 8192;
            throw new Error('boom');
          }
          hitsA += 6;
          restoredA += 12288;
          return makeResult();
        }),
      }),
      {
        stateTierMode: () => 'persistent',
        coldCacheStats: () =>
          coldStats({
            enabled: true,
            root: '/tmp/qwen4-tier-a',
            hits: hitsA,
            bytesRestored: restoredA,
          }),
      },
    );

    let hitsB = 100;
    let restoredB = 50000;
    const innerB = Object.assign(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          hitsB += 3;
          restoredB += 4096;
          return makeResult();
        }),
      }),
      {
        stateTierMode: () => 'temp',
        coldCacheStats: () =>
          coldStats({
            enabled: true,
            root: '/tmp/qwen4-tier-b',
            hits: hitsB,
            bytesRestored: restoredB,
          }),
      },
    );

    // No `coldStats` or `watermarks` injected: each wrapper reads its own
    // `inner.coldCacheStats()` with isolated per-instance watermarks.
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const modelA = new TurnTraceModel(innerA, {
      trace,
      modelName: 'qwen4-a',
      identity: { modelId: 'q4-a', modelType: 'qwen4_exp', contextWindow: 4096 },
      now: () => FIXED_NOW,
      sidecarStats: () => undefined,
      governorStats: () => null,
      memory: () => undefined,
      pipelineStats: () => null,
    });
    const modelB = new TurnTraceModel(innerB, {
      trace,
      modelName: 'qwen4-b',
      identity: { modelId: 'q4-b', modelType: 'qwen4_exp', contextWindow: 4096 },
      now: () => FIXED_NOW,
      sidecarStats: () => undefined,
      governorStats: () => null,
      memory: () => undefined,
      pipelineStats: () => null,
    });

    await modelA.chatSessionStart([]);
    await modelB.chatSessionStart([]);
    failNextA = true;
    await expect(modelA.chatSessionStart([])).rejects.toThrow('boom');
    failNextA = false;
    await modelA.chatSessionStart([]);

    const lines = readTraceLines(dir);
    expect(lines[0]).toMatchObject({
      model: 'qwen4-a',
      coldEnabled: true,
      coldRoot: canonicalCacheRoot('/tmp/qwen4-tier-a'),
      coldHits: 6,
      coldBytesRestored: 12288,
      stateTier: 'persistent',
    });
    expect(lines[1]).toMatchObject({
      model: 'qwen4-b',
      coldEnabled: true,
      coldRoot: canonicalCacheRoot('/tmp/qwen4-tier-b'),
      coldHits: 3,
      coldBytesRestored: 4096,
      stateTier: 'temp',
    });
    expect(lines[2]).toMatchObject({ model: 'qwen4-a', outcome: 'error' });
    // Failed turn advanced modelA's watermark, so turn 4 records only its own +6/+12288.
    expect(lines[3]).toMatchObject({
      model: 'qwen4-a',
      coldEnabled: true,
      coldHits: 6,
      coldBytesRestored: 12288,
    });
  });

  // Mutation: add a model-local `coldCacheStats()` turn to the shared cold live
  // set -> cancelling a concurrent process-wide turn floors `sharedMarks.cold`
  // at the model-local turn's 0 baseline, so the next process-wide turn inherits
  // the cancelled turn's +7 hits (reports 9 instead of 2) -> red.
  it('a live model-local coldCacheStats() turn does not floor a cancelled process-wide turn watermark', async () => {
    let localHits = 0;
    let globalHits = 100;
    let sidecarEnqueued = 10;
    const sharedMarks = { cold: {}, sidecar: {} };
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });

    let releaseLocal!: () => void;
    const localGate = new Promise<void>((resolve) => {
      releaseLocal = resolve;
    });

    const localInner = Object.assign(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          await localGate;
          localHits += 2;
          sidecarEnqueued += 1;
          return makeResult();
        }),
      }),
      {
        coldCacheStats: () =>
          coldStats({
            enabled: true,
            root: '/tmp/qwen4-model-local',
            hits: localHits,
          }),
      },
    );
    const modelLocal = new TurnTraceModel(localInner, {
      trace,
      modelName: 'qwen4-local',
      identity: { modelId: 'q4', modelType: 'qwen4_exp', contextWindow: 4096 },
      now: () => FIXED_NOW,
      sidecarStats: () => sidecarStats({ enqueued: sidecarEnqueued }),
      governorStats: () => null,
      watermarks: sharedMarks,
      memory: () => undefined,
      pipelineStats: () => null,
    });

    let globalCalls = 0;
    const cancelController = new AbortController();
    const modelGlobal = new TurnTraceModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          globalCalls += 1;
          if (globalCalls === 1) {
            globalHits += 7;
            sidecarEnqueued += 3;
            cancelController.abort();
            throw new Error('aborted');
          }
          globalHits += 2;
          return makeResult();
        }),
      }),
      {
        trace,
        modelName: 'qwen3-global',
        identity: { modelId: 'q3', modelType: 'qwen3', contextWindow: 4096 },
        now: () => FIXED_NOW,
        coldStats: () =>
          coldStats({
            enabled: true,
            root: '/tmp/global-cold-tier',
            hits: globalHits,
          }),
        sidecarStats: () => sidecarStats({ enqueued: sidecarEnqueued }),
        governorStats: () => null,
        watermarks: sharedMarks,
        memory: () => undefined,
        pipelineStats: () => null,
      },
    );

    // 1. Start the model-local turn (localHits baseline = 0, sidecar baseline = 10).
    const localTurn = modelLocal.chatSessionStart([]);
    await Promise.resolve();

    // 2. While the model-local turn is still live, run and cancel a process-wide
    //    turn that accumulates +7 process-wide cold hits and +3 sidecar enqueues.
    await expect(modelGlobal.chatSessionStart([], null, cancelController.signal)).rejects.toThrow('aborted');

    // 3. Run a successful process-wide turn (+2 hits) while model-local is still live:
    //    it must NOT inherit the cancelled process-wide turn's +7 hits!
    await modelGlobal.chatSessionStart([]);

    // 4. Finish the model-local turn (+2 local hits, +1 sidecar enqueue).
    releaseLocal();
    await localTurn;

    const [cancelledGlobal, okGlobal, okLocal] = readTraceLines(dir);
    expect(cancelledGlobal).toMatchObject({ model: 'qwen3-global', outcome: 'cancelled' });
    for (const key of Object.keys(cancelledGlobal!)) expect(key.startsWith('cold')).toBe(false);
    expect(okGlobal).toMatchObject({
      model: 'qwen3-global',
      outcome: 'ok',
      coldHits: 2,
    });
    expect(okLocal).toMatchObject({
      model: 'qwen4-local',
      outcome: 'ok',
      coldHits: 2,
    });
    // Shared process-wide sidecar flooring across the live model-local turn still holds:
    // +3 during the overlap + +1 after = 4 total recorded across the two surviving turns.
    expect((okGlobal!.coldSidecarEnqueued ?? 0) + (okLocal!.coldSidecarEnqueued ?? 0)).toBe(4);
  });

  // Hy4-flash's stored states sit in its own tier too; the governor it
  // registers with never publishes that tier's mode.
  // Mutation: leave `hy_v4_flash` out of `COLD_TIER_STATE_FAMILIES` → red.
  // Mutation: read the governor instead of the model's method → red.
  it('a hy_v4_flash turn records its model tier', async () => {
    for (const mode of ['persistent', 'temp', 'off']) {
      const inner = Object.assign(makeInner(), { stateTierMode: () => mode });
      await new TurnTraceModel(
        inner,
        deps({
          identity: { modelId: 'hy4', modelType: 'hy_v4_flash', contextWindow: 4096 },
          coldStats: () => coldStats({ enabled: false, root: '' }),
          stateTierMode: undefined,
        }),
      ).chatSessionStart([]);
    }

    const lines = readTraceLines(dir);
    expect(lines.map((line) => [line.modelType, line.coldEnabled, line.stateTier])).toEqual([
      ['hy_v4_flash', false, 'persistent'],
      ['hy_v4_flash', false, 'temp'],
      ['hy_v4_flash', false, 'off'],
    ]);
  });

  it('a live turn names the session its request named, and null for a request that named none', async () => {
    const gates: Array<() => void> = [];
    const inner = makeInner({
      chatSessionContinue: vi.fn(
        () =>
          new Promise<ChatResult>((resolve) => {
            gates.push(() => resolve(makeResult()));
          }),
      ),
    });
    const model = new TurnTraceModel(inner, deps());
    const named = model.chatSessionContinue([], { clientSession: 'acp-1' } as TracedChatConfig);
    const unnamed = model.chatSessionContinue([]);
    expect(model.liveTurns().map((turn) => turn.clientSession)).toEqual(['acp-1', null]);
    gates[0]!();
    await named;
    expect(model.liveTurns().map((turn) => turn.clientSession)).toEqual([null]);
    gates[1]!();
    await unnamed;
    expect(model.liveTurns()).toEqual([]);
  });

  it('reads the session header only in the id shape: one trimmed value of 8 to 64 letters, digits and hyphens', () => {
    const uuid = '019ad2b3-5c1e-7f00-8a1b-0123456789ab';
    const read = (value: string | string[]) => clientSessionOf({ 'x-grok-session-id': value });
    expect(read(uuid)).toBe(uuid);
    expect(read(` ${uuid} `)).toBe(uuid);
    expect(read('ABCdef09')).toBe('ABCdef09');
    expect(read('a'.repeat(64))).toBe('a'.repeat(64));
    expect(read('a'.repeat(7))).toBeUndefined();
    expect(read('a'.repeat(65))).toBeUndefined();
    expect(read('  ')).toBeUndefined();
    for (const bad of ['acp_1234', 'acp 1234', 'acp.1234', 'acp:1234', 'acpé1234', '1234\n5678', 'abcdefg%2F']) {
      expect(read(bad)).toBeUndefined();
    }
    for (const path of ['../../etc/passwd', '..\\..\\x1234', '/tmp/abcdefgh', 'abcd/../efgh', '........']) {
      expect(read(path)).toBeUndefined();
    }
    expect(read([uuid, uuid])).toBeUndefined();
    expect(clientSessionOf({ 'x-grok-conv-id': uuid })).toBeUndefined();
    expect(clientSessionOf(undefined)).toBeUndefined();
  });

  it('stamps the call kind: turn with an index, compact by its request id, else side; nothing without an id', () => {
    const uuid = '019ad2b3-5c1e-7f00-8a1b-0123456789ab';
    const stamp = (headers: Record<string, string | string[]>) => {
      const config: TracedChatConfig = {};
      stampClient(config, headers);
      return [config.clientSession, config.clientCall, config.clientTurn];
    };
    const session = { 'x-grok-session-id': uuid };
    expect(stamp({ ...session, 'x-grok-turn-idx': '12' })).toEqual([uuid, 'turn', 12]);
    expect(stamp({ ...session, 'x-grok-turn-idx': '0', 'x-grok-req-id': 'xai-compact-1' })).toEqual([uuid, 'turn', 0]);
    expect(stamp({ ...session, 'x-grok-req-id': 'xai-compact-9f1c' })).toEqual([uuid, 'compact', undefined]);
    expect(stamp({ ...session, 'x-grok-req-id': 'xai-recap-9f1c' })).toEqual([uuid, 'side', undefined]);
    expect(stamp({ ...session, 'x-grok-req-id': 'pre-xai-compact-1' })).toEqual([uuid, 'side', undefined]);
    expect(stamp(session)).toEqual([uuid, 'side', undefined]);
    for (const index of ['', '-1', '1.5', '1e3', '0x10', ' 1 2', '9'.repeat(16), '99999999999999999']) {
      expect(stamp({ ...session, 'x-grok-turn-idx': index })).toEqual([uuid, 'side', undefined]);
    }
    expect(stamp({ ...session, 'x-grok-turn-idx': ['1', '2'] })).toEqual([uuid, 'side', undefined]);
    expect(stamp({ 'x-grok-session-id': 'acp-1', 'x-grok-turn-idx': '3' })).toEqual([undefined, undefined, undefined]);
    expect(stamp({ 'x-grok-turn-idx': '3', 'x-grok-req-id': 'xai-compact-1' })).toEqual([
      undefined,
      undefined,
      undefined,
    ]);
  });

  it('parses and stamps allowlisted x-mlx-client even without a session header', () => {
    expect(CLIENT_SOURCE_HEADER).toBe('x-mlx-client');
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: 'delegate' })).toBe('delegate');
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: '  Delegate  ' })).toBe('delegate');
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: ['delegate'] })).toBe('delegate');
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: [' Delegate '] })).toBe('delegate');
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: 'other' })).toBeUndefined();
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: '' })).toBeUndefined();
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: '   ' })).toBeUndefined();
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: [] })).toBeUndefined();
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: ['delegate', 'other'] })).toBeUndefined();
    expect(clientSourceOf({ [CLIENT_SOURCE_HEADER]: ['delegate', 'delegate'] })).toBeUndefined();
    expect(clientSourceOf({})).toBeUndefined();
    expect(clientSourceOf(undefined)).toBeUndefined();

    // Without x-grok-session-id, stampClient still stamps clientSource.
    const delegateOnly: TracedChatConfig = {};
    stampClient(delegateOnly, { [CLIENT_SOURCE_HEADER]: 'Delegate' });
    expect(delegateOnly.clientSource).toBe('delegate');
    expect('clientSession' in delegateOnly).toBe(false);

    // Unknown or empty values leave clientSource omitted (not set to undefined).
    for (const raw of ['other', '', '   ', ['delegate', 'other'], []]) {
      const cfg: TracedChatConfig = {};
      stampClient(cfg, { [CLIENT_SOURCE_HEADER]: raw });
      expect('clientSource' in cfg).toBe(false);
    }

    // Combined with session + turn headers, both are stamped.
    const uuid = '019ad2b3-5c1e-7f00-8a1b-0123456789ab';
    const combined: TracedChatConfig = {};
    stampClient(combined, {
      [CLIENT_SOURCE_HEADER]: [' delegate '],
      'x-grok-session-id': uuid,
      'x-grok-turn-idx': '4',
    });
    expect(combined).toEqual({
      clientSource: 'delegate',
      clientSession: uuid,
      clientCall: 'turn',
      clientTurn: 4,
    });
  });

  it('liveTurns includes clientSource when stamped and omits the key otherwise', async () => {
    const gates: Array<() => void> = [];
    let streamRelease!: () => void;
    const streamGate = new Promise<void>((resolve) => {
      streamRelease = resolve;
    });
    const inner = makeInner({
      chatSessionContinue: vi.fn(
        () =>
          new Promise<ChatResult>((resolve) => {
            gates.push(() => resolve(makeResult()));
          }),
      ),
      chatStreamSessionStart: vi.fn(async function* () {
        yield { text: 'a', done: false as const };
        await streamGate;
        yield { text: '', done: true as const, finishReason: 'stop', toolCalls: [], numTokens: 1, promptTokens: 5 };
      }),
    });
    const model = new TurnTraceModel(inner, deps());
    const delegateCfg: TracedChatConfig = {};
    stampClient(delegateCfg, { [CLIENT_SOURCE_HEADER]: 'delegate' });
    const bogusCfg = { clientSource: 'other' as unknown as ClientSource } as TracedChatConfig;

    const delegateTurn = model.chatSessionContinue([], delegateCfg);
    const plainTurn = model.chatSessionContinue([]);
    const bogusTurn = model.chatSessionContinue([], bogusCfg);
    const streamIter = model.chatStreamSessionStart([], delegateCfg)[Symbol.asyncIterator]();
    await streamIter.next();

    const live = model.liveTurns();
    expect(live).toHaveLength(4);
    expect(live[0]).toMatchObject({ clientSession: null, clientSource: 'delegate', stream: false });
    expect('clientSource' in live[1]!).toBe(false);
    expect('clientSource' in live[2]!).toBe(false);
    expect(live[3]).toMatchObject({ clientSession: null, clientSource: 'delegate', stream: true });

    for (const release of gates) release();
    streamRelease();
    await Promise.all([delegateTurn, plainTurn, bogusTurn]);
    while (!(await streamIter.next()).done) {
      // Drain stream.
    }
    expect(model.liveTurns()).toEqual([]);
  });

  it('writes the agent session, call kind and turn index on every outcome, and nothing for a free-text session', async () => {
    const uuid = '019ad2b3-5c1e-7f00-8a1b-0123456789ab';
    const failing = makeInner({
      chatSessionContinue: vi.fn(async () => {
        throw new Error('native exploded');
      }),
    });
    const model = new TurnTraceModel(makeInner(), deps());
    const broken = new TurnTraceModel(failing, deps());
    const config = (over: Partial<TracedChatConfig>): TracedChatConfig => ({ cacheOwnerId: 'owner-1', ...over });
    await model.chatSessionStart([], config({ clientSession: uuid, clientCall: 'turn', clientTurn: 4 }));
    await model.chatSessionStart([], config({ clientSession: uuid, clientCall: 'compact' }));
    await model.chatSessionStart([], config({ clientSession: uuid, clientCall: 'side', clientTurn: 4 }));
    await expect(
      broken.chatSessionContinue([], config({ clientSession: uuid, clientCall: 'turn', clientTurn: 5 })),
    ).rejects.toThrow('native exploded');
    await model.chatSessionStart([], config({ clientSession: '../../etc/passwd', clientCall: 'turn', clientTurn: 1 }));
    await model.chatSessionStart([], config({ clientSession: uuid }));
    await model.chatSessionStart([], config({}));

    const lines = readTraceLines(dir);
    expect(lines.map((line) => [line.outcome, line.clientSession, line.clientCall, line.clientTurn])).toEqual([
      ['ok', uuid, 'turn', 4],
      ['ok', uuid, 'compact', undefined],
      ['ok', uuid, 'side', undefined],
      ['error', uuid, 'turn', 5],
      ['ok', undefined, undefined, undefined],
      ['ok', undefined, undefined, undefined],
      ['ok', undefined, undefined, undefined],
    ]);
    expect(lines.every((line) => line.sessionId === 'owner-1')).toBe(true);
    expect(readFileSync(traceFile(dir), 'utf8')).not.toContain('passwd');
  });

  // Mutation: drop the `clientCall === 'turn'` check → the side call overwrites the file → red.
  it("records native's prompt kinds and replaces the session's size file on each main turn only", async () => {
    const uuid = '019ad2b3-5c1e-7f00-8a1b-0123456789ab';
    const contextDir = join(dir, 'context');
    const promptParts = (user: number, tools: number): PromptParts => ({
      system: 0,
      tools,
      user,
      thinking: 10,
      text: 20,
      toolCalls: 0,
      toolResults: 0,
      images: 0,
      opener: 3,
      messages: [
        { role: 'user', tokens: user, thinking: 0, toolCalls: 0, images: 0 },
        { role: 'assistant', tokens: 27, thinking: 10, toolCalls: 0, images: 0 },
      ],
    });
    const results = [
      makeResult({ promptTokens: 100, promptParts: promptParts(50, 20) }),
      makeResult({ promptTokens: 101, promptParts: promptParts(51, 20) }),
      makeResult({ promptTokens: 120, promptParts: promptParts(30, 60) }),
      makeResult({ promptTokens: 100, promptParts: promptParts(50, 20) }),
      makeResult({ promptTokens: 100 }),
    ];
    const inner = makeInner({ chatSessionStart: vi.fn(async () => results.shift()) });
    const model = new TurnTraceModel(inner, deps({ contextDir }));
    const config = (over: Partial<TracedChatConfig>): TracedChatConfig => ({ cacheOwnerId: 'owner-1', ...over });
    const file = join(contextDir, `${uuid}.json`);

    await model.chatSessionStart([], config({ clientSession: uuid, clientCall: 'turn', clientTurn: 1 }));
    const first = JSON.parse(readFileSync(file, 'utf8'));
    expect(first).toEqual({
      v: 1,
      traceId: first.traceId,
      ts: FIXED_NOW,
      promptTokens: 100,
      outputTokens: 7,
      tools: 20,
      open: 3,
      messages: [
        { r: 'u', n: 50 },
        { r: 'a', n: 27, th: 10 },
      ],
    });
    expect(statSync(file).mode & 0o777).toBe(0o600);
    expect(statSync(contextDir).mode & 0o777).toBe(0o700);

    await model.chatSessionStart([], config({ clientSession: uuid, clientCall: 'turn', clientTurn: 2 }));
    expect(JSON.parse(readFileSync(file, 'utf8')).messages[0]).toEqual({ r: 'u', n: 51 });

    await model.chatSessionStart([], config({ clientSession: uuid, clientCall: 'side' }));
    await model.chatSessionStart([], config({ clientSession: '../../etc/passwd', clientCall: 'turn', clientTurn: 3 }));
    await model.chatSessionStart([], config({ clientSession: uuid, clientCall: 'turn', clientTurn: 4 }));
    expect(JSON.parse(readFileSync(file, 'utf8')).promptTokens).toBe(101);
    expect(readdirSync(contextDir)).toEqual([`${uuid}.json`]);

    const lines = readTraceLines(dir);
    expect(lines.map((line) => line.promptParts?.user)).toEqual([50, 51, 30, 50, undefined]);
    expect(lines[0]!.promptParts).toEqual({
      system: 0,
      tools: 20,
      user: 50,
      thinking: 10,
      text: 20,
      toolCalls: 0,
      toolResults: 0,
      images: 0,
    });
  });

  it('writes no size file for a list that does not sum to the prompt or names a role outside the four', async () => {
    const uuid = '019ad2b3-5c1e-7f00-8a1b-0123456789ab';
    const contextDir = join(dir, 'context');
    const parts = {
      system: 0,
      tools: 0,
      user: 97,
      thinking: 0,
      text: 3,
      toolCalls: 0,
      toolResults: 0,
      images: 0,
      opener: 3,
      messages: [{ role: 'user', tokens: 97, thinking: 0, toolCalls: 0, images: 0 }],
    } satisfies PromptParts;
    const results = [
      makeResult({ promptParts: { ...parts, messages: [{ ...parts.messages[0]!, tokens: 96 }] } }),
      makeResult({
        promptParts: { ...parts, messages: [{ ...parts.messages[0]!, role: 'developer' as 'user' }] },
      }),
      makeResult({ promptParts: { ...parts, messages: undefined } }),
    ];
    const inner = makeInner({ chatSessionStart: vi.fn(async () => results.shift()) });
    const model = new TurnTraceModel(inner, deps({ contextDir }));
    for (let turn = 0; turn < 3; turn++) {
      await model.chatSessionStart([], {
        cacheOwnerId: 'owner-1',
        clientSession: uuid,
        clientCall: 'turn',
        clientTurn: turn,
      } as TracedChatConfig);
    }
    expect(existsSync(contextDir)).toBe(false);
    expect(readTraceLines(dir).every((line) => line.promptParts?.user === 97)).toBe(true);
  });
  it('reports concurrency and concurrencyPeak for overlapping turns', async () => {
    const gates: Array<() => void> = [];
    const inner = makeInner({
      chatSessionContinue: vi.fn(
        () =>
          new Promise<ChatResult>((resolve) => {
            gates.push(() => resolve(makeResult()));
          }),
      ),
    });
    const model = new TurnTraceModel(inner, deps());
    const first = model.chatSessionContinue([]);
    const second = model.chatSessionContinue([]);
    expect(model.turnStats()).toMatchObject({ live: 2, begun: 2 });
    gates[0]!();
    await first;
    const third = model.chatSessionContinue([]);
    gates[1]!();
    await second;
    gates[2]!();
    await third;

    const lines = readTraceLines(dir);
    expect(lines.map((l) => [l.concurrency, l.concurrencyPeak])).toEqual([
      [1, 2],
      [2, 2],
      [2, 2],
    ]);
    expect(model.turnStats()).toMatchObject({ live: 0, begun: 3 });
  });

  it('credits streamed tokens to the process counter exactly once', async () => {
    let snap = progress({ generatedTokens: 0 });
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const model = new TurnTraceModel(
      makeInner({
        chatStreamSessionStart: vi.fn(async function* (
          _messages: unknown,
          _config: unknown,
          _signal: unknown,
          ref?: ChatStreamControl,
        ) {
          if (ref) ref.read = () => snap;
          try {
            yield { text: 'a', done: false as const };
            await gate;
            yield makeFinalEvent({ numTokens: 10 });
          } finally {
            if (ref) ref.read = null;
          }
        }),
      }),
      deps(),
    );
    const before = turnCounters().outputTokens;
    const iterator = model.chatStreamSessionStart([])[Symbol.asyncIterator]();
    await iterator.next();
    snap = progress({ generatedTokens: 4 });
    const [live] = model.liveTurns();
    expect(live).toMatchObject({ model: 'qwen-small', stream: true, dispatch: 'start', progress: snap });
    expect(turnCounters().outputTokens - before).toBe(4);
    model.liveTurns();
    expect(turnCounters().outputTokens - before).toBe(4);
    snap = progress({ generatedTokens: 7 });
    model.liveTurns();
    expect(turnCounters().outputTokens - before).toBe(7);
    release();
    while (!(await iterator.next()).done) {
      // drains
    }
    expect(turnCounters().outputTokens - before).toBe(10);
    expect(model.liveTurns()).toEqual([]);
  });

  // MUTATION: close the lane without the final snapshot -> decode stays at the last read (500 ms) -> red.
  it("credits a live turn's native clocks and kept tokens to the work ledger, and closes it with the final snapshot", async () => {
    let clock = FIXED_NOW;
    const ledger = new WorkLedger();
    const timers = { waitMs: 20, slotMs: 0, prepareMs: 50 };
    let snap = progress({
      ...timers,
      phase: 'prefill',
      prefillTotal: 400,
      prefillDone: 0,
      generatedTokens: undefined,
      prefillElapsedMs: 300,
    });
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const model = new TurnTraceModel(
      makeInner({
        chatStreamSessionStart: vi.fn(async function* (
          _messages: unknown,
          _config: unknown,
          _signal: unknown,
          ref?: ChatStreamControl,
        ) {
          if (ref) ref.read = () => snap;
          try {
            yield { text: 'a', done: false as const };
            await gate;
            yield makeFinalEvent({ numTokens: 41 });
          } finally {
            if (ref) ref.read = null;
          }
        }),
      }),
      deps({ now: () => clock, work: ledger }),
    );
    const iterator = model.chatStreamSessionStart([])[Symbol.asyncIterator]();
    await iterator.next();
    clock += 400;
    model.liveTurns();
    expect(ledger.totals().ms).toMatchObject({ waiting: 20, prepare: 50, prefill: 300, decode: 0 });

    snap = progress({ ...timers, prefillTotal: 400, prefillDone: 400, prefillElapsedMs: 330, decodeElapsedMs: 500 });
    snap.generatedTokens = 21;
    clock += 600;
    model.liveTurns();
    // Native ran on to its end before the terminal event; no live read sees it.
    snap = progress({ ...timers, phase: 'done', prefillTotal: 400, prefillDone: 400, prefillElapsedMs: 330 });
    snap.decodeElapsedMs = 1500;
    snap.generatedTokens = 41;
    clock += 1000;
    release();
    while (!(await iterator.next()).done) {
      // drains
    }
    expect(model.liveTurns()).toEqual([]);
    const totals = ledger.advance(clock, []);
    expect(totals.ms).toEqual({ loading: 0, waiting: 20, prepare: 50, prefill: 330, decode: 1500, running: 0 });
    expect([totals.outTokens, totals.outMs]).toEqual([40, 1500]);
    expect([totals.prefillTokens, totals.prefillMs]).toEqual([400, 330]);
  });

  // MUTATION: credit a non-streamed turn's final tokens to the output pair -> outTokens 6 -> red.
  it('a non-streamed turn runs in the ledger from dispatch to settle, with no output pair', async () => {
    let clock = FIXED_NOW;
    const ledger = new WorkLedger();
    let release!: () => void;
    const model = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(
          () =>
            new Promise<ChatResult>((resolve) => {
              release = () => resolve(makeResult());
            }),
        ),
      }),
      deps({ now: () => clock, work: ledger }),
    );
    const turn = model.chatSessionContinue([]);
    clock += 700;
    model.liveTurns();
    expect(ledger.totals().ms.running).toBe(700);
    clock += 300;
    release();
    await turn;
    const totals = ledger.advance(clock, []);
    expect(totals.ms.running).toBe(1000);
    expect([totals.outTokens, totals.outMs]).toEqual([0, 0]);
  });

  // MUTATION: skip the ledger close in `settle` -> the reroute's 250 ms never reach the ledger -> red.
  it('a rerouted turn closes its lane with the time it ran', async () => {
    let clock = FIXED_NOW;
    const ledger = new WorkLedger();
    const model = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          clock += 250;
          throw new Error('IMAGE_CHANGE_REQUIRES_SESSION_RESTART: images changed');
        }),
      }),
      deps({ now: () => clock, work: ledger }),
    );
    await expect(model.chatSessionContinue([])).rejects.toThrow('IMAGE_CHANGE_REQUIRES_SESSION_RESTART');
    clock += 1000;
    expect(ledger.advance(clock, []).ms.running).toBe(250);
  });

  it("consumes a failed turn's counter increments instead of leaking them to the next record", async () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    // Timeline: marks seed at 10 → failed turn bumps +3 and throws →
    // successful turn bumps +1 → records. Without discard-turn mark
    // advances the success would report 4 (the failed turn's +3 folded in);
    // with them it reports only its own +1.
    let counter = 10;
    const bump = (n: number) => {
      counter += n;
    };
    const sharedMarks = { cold: {}, sidecar: {} };
    const deps = {
      modelName: 'qwen-small',
      trace,
      now: () => FIXED_NOW,
      coldStats: () => coldStats({ hits: counter }),
      sidecarStats: () => sidecarStats(),
      watermarks: sharedMarks,
    };
    const failing = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          bump(3);
          throw new Error('native exploded');
        }),
      }),
      deps,
    );
    const passing = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          bump(1);
          return makeResult();
        }),
      }),
      deps,
    );

    await expect(failing.chatSessionContinue([])).rejects.toThrow('native exploded');
    await passing.chatSessionContinue([]);

    const lines = readTraceLines(dir).filter((l) => l.outcome === 'ok');
    expect(lines).toHaveLength(1);
    expect(lines[0]!.coldHits).toBe(1);
  });

  it('a failed turn mid-overlap consumes nothing still inside a live turn\u2019s window', async () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    // Timeline: slow begins (seeds at 10) → fast begins → fast bumps +3 and
    // throws → slow bumps +3 and finishes (reads 16). The failed turn's
    // discard must floor its mark advance at slow's baseline (10): keying on
    // the current counter (13) would eat +3 of slow's own window and slow
    // would record 3 instead of the real 6.
    let counter = 10;
    const bump = (n: number) => {
      counter += n;
    };
    const sharedMarks = { cold: {}, sidecar: {} };
    const deps = {
      modelName: 'qwen-small',
      trace,
      now: () => FIXED_NOW,
      coldStats: () => coldStats({ hits: counter }),
      sidecarStats: () => sidecarStats(),
      watermarks: sharedMarks,
    };
    let releaseSlow!: () => void;
    const slowGate = new Promise<void>((res) => {
      releaseSlow = res;
    });
    const slow = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          await slowGate;
          bump(3);
          return makeResult();
        }),
      }),
      deps,
    );
    const fast = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          bump(3);
          throw new Error('native exploded');
        }),
      }),
      deps,
    );

    const slowTurn = slow.chatSessionContinue([]);
    // Let slow's begin snapshot land before fast dispatches.
    await Promise.resolve();
    await expect(fast.chatSessionContinue([])).rejects.toThrow('native exploded');
    releaseSlow();
    await slowTurn;

    const lines = readTraceLines(dir).filter((l) => l.outcome === 'ok');
    expect(lines).toHaveLength(1);
    expect(lines[0]!.coldHits).toBe(6);
  });

  it("consumes an error-finish turn's increments the same way", async () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    let counter = 10;
    const bump = (n: number) => {
      counter += n;
    };
    const sharedMarks = { cold: {}, sidecar: {} };
    const deps = {
      modelName: 'qwen-small',
      trace,
      now: () => FIXED_NOW,
      coldStats: () => coldStats({ hits: counter }),
      sidecarStats: () => sidecarStats(),
      watermarks: sharedMarks,
    };
    const erroring = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          bump(3);
          return makeResult({ finishReason: 'error' });
        }),
      }),
      deps,
    );
    const passing = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          bump(1);
          return makeResult();
        }),
      }),
      deps,
    );

    const errorResult = await erroring.chatSessionContinue([]);
    expect(errorResult.finishReason).toBe('error');
    await passing.chatSessionContinue([]);

    const lines = readTraceLines(dir).filter((l) => l.outcome === 'ok');
    expect(lines).toHaveLength(1);
    expect(lines[0]!.coldHits).toBe(1);
  });

  it('writes nothing at all when the sink is disabled, the size file included', async () => {
    process.env.MLX_AGENT_METRICS = '0';
    const promptParts: PromptParts = {
      system: 0,
      tools: 0,
      user: 97,
      thinking: 0,
      text: 3,
      toolCalls: 0,
      toolResults: 0,
      images: 0,
      opener: 3,
      messages: [{ role: 'user', tokens: 97, thinking: 0, toolCalls: 0, images: 0 }],
    };
    const inner = makeInner({ chatSessionStart: vi.fn(async () => makeResult({ promptParts })) });
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const contextDir = join(dir, 'context');
    const model = new TurnTraceModel(inner, {
      modelName: 'qwen-small',
      trace,
      now: () => FIXED_NOW,
      watermarks: { cold: {}, sidecar: {} },
      contextDir,
    });

    await model.chatSessionStart([], {
      clientSession: '019ad2b3-5c1e-7f00-8a1b-0123456789ab',
      clientCall: 'turn',
      clientTurn: 1,
    } as TracedChatConfig);
    for await (const _ of model.chatStreamSessionStart([])) {
      // drains
    }
    expect(() => readFileSync(traceFile(dir), 'utf8')).toThrow();
    expect(existsSync(contextDir)).toBe(false);
  });

  it('forwards optional capability members verbatim and omits absent ones', async () => {
    const inner = makeInner({
      hasBlockPagedCache: vi.fn(() => true),
      hasMtpWeights: vi.fn(() => true),
      mtpAutoEnabled: vi.fn(() => false),
      maxConcurrentSequences: vi.fn(() => 4),
    });
    const model = new TurnTraceModel(inner, {
      modelName: 'qwen-small',
      trace: new MetricsTrace({ dir, now: () => FIXED_NOW }),
      watermarks: { cold: {}, sidecar: {} },
    });

    expect(model.hasBlockPagedCache?.()).toBe(true);
    expect(model.hasMtpWeights?.()).toBe(true);
    // The opt-out must reach ChatSession.mtpAutoDefaultAllowed unaltered —
    // a wrapper that dropped it would silently re-enable MTP on nemotron_h.
    expect(model.mtpAutoEnabled?.()).toBe(false);
    expect(model.maxConcurrentSequences?.()).toBe(4);
    // Not defined on the stub → must stay absent on the wrapper.
    expect(model.applyChatTemplate).toBeUndefined();
    expect(model.supportsImages).toBeUndefined();
    expect(model.releaseCacheOwner).toBeUndefined();
  });

  it.each([
    { className: 'NemotronHModel', autoEnabled: false, enableMtp: undefined },
    { className: 'Qwen35Model', autoEnabled: true, enableMtp: true },
  ])(
    'preserves the inner proto-walk MTP verdict for a getter-less $className',
    async ({ className, autoEnabled, enableMtp }) => {
      // The wrapper's own `TurnTraceModel` proto matches nothing, so
      // `ChatSession`'s suppressed-class fallback must run on the INNER
      // chain — the synthesized `mtpAutoEnabled` forwarder is what carries it.
      const Ctor = { [className]: class {} }[className]!;
      const inner = Object.assign(Object.create(Ctor.prototype) as object, makeInner(), {
        hasMtpWeights: vi.fn(() => true),
      }) as SessionCapableModel;
      const model = new TurnTraceModel(inner, {
        modelName: 'm',
        trace: new MetricsTrace({ dir, now: () => FIXED_NOW }),
        watermarks: { cold: {}, sidecar: {} },
      });

      expect(model.mtpAutoEnabled?.()).toBe(autoEnabled);

      const session = new ChatSession(model);
      await session.send('Hello');
      const [, config] = (inner.chatSessionStart as ReturnType<typeof vi.fn>).mock.calls[0]!;
      expect(config?.enableMtp).toBe(enableMtp);
    },
  );

  /** A stream whose native reader returns `snap`; it ends on `final`, or is abandoned when `final` is null. */
  function phasedStream(snap: TurnProgressSnapshot, final: ChatStreamEvent | null) {
    return makeInner({
      chatStreamSessionStart: vi.fn(async function* (
        _messages: unknown,
        _config: unknown,
        _signal: unknown,
        ref?: ChatStreamControl,
      ) {
        if (ref) ref.read = () => snap as unknown as ChatStreamProgress;
        try {
          yield { text: 'a', done: false as const };
          if (final !== null) yield final;
        } finally {
          if (ref) ref.read = null;
        }
      }),
    });
  }

  it('ok and cancelled records carry the three native timers', async () => {
    const done: TurnProgressSnapshot = {
      phase: 'done',
      prefillTotal: 400,
      prefillElapsedMs: 250,
      decodeElapsedMs: 900,
      waitMs: 75_070.25,
      slotMs: 0,
      prepareMs: 4_210.5,
    };
    await drainStart(new TurnTraceModel(phasedStream(done, makeFinalEvent()), deps()));
    const slot: TurnProgressSnapshot = { phase: 'slot', waitMs: 3, slotMs: 1_500, prepareMs: 0 };
    for await (const _ of new TurnTraceModel(phasedStream(slot, null), deps()).chatStreamSessionStart([])) break;

    const [ok, cancelled] = readTraceLines(dir);
    expect(ok).toMatchObject({ outcome: 'ok', waitMs: 75_070.25, slotMs: 0, prepareMs: 4_210.5, prefillMs: 250 });
    expect(cancelled).toMatchObject({
      outcome: 'cancelled',
      failPhase: 'slot',
      waitMs: 3,
      slotMs: 1_500,
      prepareMs: 0,
    });
  });

  it('a stream cancelled while preparing records failPhase prepare', async () => {
    const snap: TurnProgressSnapshot = { phase: 'prepare', waitMs: 1, slotMs: 0, prepareMs: 800, cachedTokens: 19_000 };
    for await (const _ of new TurnTraceModel(phasedStream(snap, null), deps()).chatStreamSessionStart([])) break;
    expect(readTraceLines(dir)[0]).toMatchObject({ outcome: 'cancelled', failPhase: 'prepare', prepareMs: 800 });
  });

  it.each([
    { name: 'is refused after a slot wait', snap: { waitMs: 2, slotMs: 30_000, prepareMs: 40 }, phase: 'slot' },
    { name: 'fails restoring its prefix', snap: { waitMs: 2, slotMs: 0, prepareMs: 900 }, phase: 'prepare' },
    { name: 'fails before pickup', snap: { waitMs: 5 }, phase: 'queued' },
    { name: 'fails before its prefill on an older native', snap: {}, phase: 'queued' },
  ] as const)('a stream that $name records failPhase $phase', async ({ snap, phase }) => {
    const done: TurnProgressSnapshot = { phase: 'done', ...snap };
    const model = new TurnTraceModel(
      makeInner({
        chatStreamSessionStart: vi.fn(async function* (
          _messages: unknown,
          _config: unknown,
          _signal: unknown,
          ref?: ChatStreamControl,
        ) {
          if (ref) ref.read = () => asNative(done);
          try {
            yield { text: '', done: false as const };
            throw new Error('scheduler refused the turn');
          } finally {
            if (ref) ref.read = null;
          }
        }),
      }),
      deps(),
    );
    await expect(async () => {
      for await (const _ of model.chatStreamSessionStart([])) {
        // drains until the throw
      }
    }).rejects.toThrow('scheduler refused the turn');
    expect(readTraceLines(dir)[0]).toMatchObject({ outcome: 'error', failPhase: phase });
  });

  it('an older native reports no timers, and the record carries none', async () => {
    await drainStart(new TurnTraceModel(phasedStream({ ...FINISHED }, makeFinalEvent()), deps()));
    const [line] = readTraceLines(dir);
    for (const key of ['waitMs', 'slotMs', 'prepareMs', 'pipelinesCreated', 'pipelineCreateMs']) {
      expect(key in line!).toBe(false);
    }
  });

  // Timeline on one model: slow begins (marks seed at 10) -> slow +2 -> fast begins -> fast +1 -> fast records
  // (13) -> slow +3 -> slow records (16). The advance is 6.
  // MUTATION: diff against the turn's own begin value -> slow 6 + fast 3 = 9 -> red.
  it('residency deltas of two overlapping turns sum to the counter advance', async () => {
    const counters = { routeTries: 10, slotMisses: 100 };
    const bump = (n: number) => {
      counters.routeTries += n;
      counters.slotMisses += 10 * n;
    };
    let releaseSlow!: () => void;
    const slowGate = new Promise<void>((resolve) => {
      releaseSlow = resolve;
    });
    let calls = 0;
    const inner = residencyModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          calls += 1;
          if (calls === 1) {
            bump(2);
            await slowGate;
            bump(3);
          } else {
            bump(1);
          }
          return makeResult();
        }),
      }),
      counters,
    );
    const model = new TurnTraceModel(inner, deps());
    const slowTurn = model.chatSessionContinue([]);
    await Promise.resolve();
    await model.chatSessionContinue([]);
    releaseSlow();
    await slowTurn;

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(2);
    expect(lines.map((line) => line.routeTries)).toEqual([3, 3]);
    expect(lines.reduce((sum, line) => sum + (line.routeTries ?? 0), 0)).toBe(6);
    expect(lines.reduce((sum, line) => sum + (line.slotMisses ?? 0), 0)).toBe(60);
    for (const line of lines) expect(line).toMatchObject({ expertResidency: 'store-plan', expertSlots: 412 });
  });

  // MUTATION: the failure path writes no residency deltas -> the cancelled row lacks them and the next turn
  // inherits its +5 (6) -> red.
  it('a cancelled turn records its own residency deltas and moves the marks', async () => {
    const counters = { routeTries: 40, routeReplays: 7 };
    const controller = new AbortController();
    let calls = 0;
    const inner = residencyModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          calls += 1;
          if (calls === 1) {
            counters.routeTries += 5;
            counters.routeReplays += 2;
            controller.abort();
            throw new Error('aborted');
          }
          counters.routeTries += 1;
          return makeResult();
        }),
      }),
      counters,
    );
    const model = new TurnTraceModel(inner, deps());
    await expect(model.chatSessionStart([], null, controller.signal)).rejects.toThrow('aborted');
    await model.chatSessionStart([]);

    const [cancelled, ok] = readTraceLines(dir);
    expect(cancelled).toMatchObject({ outcome: 'cancelled', routeTries: 5, routeReplays: 2 });
    expect(ok).toMatchObject({ outcome: 'ok', routeTries: 1, routeReplays: 0 });
  });

  // MUTATION: leave the `prefill*` keys out of RESIDENCY_DELTA_FIELDS -> they are absent from the row -> red.
  it('a turn row carries the deltas of the fill, group and prefill-share counters', async () => {
    const advance = {
      fillCalls: 16,
      fillMicros: 16_376,
      fillReadBytes: 209_567_744,
      groupPasses: 4,
      groupWindows: 16,
      prefillFillCalls: 14,
      prefillFillMicros: 15_000,
      prefillFillReadBytes: 200_000_000,
      prefillSlotMisses: 63,
      prefillCheckpointBytesRead: 208_595_552,
      prefillRouteReplays: 0,
    };
    const counters: Record<string, number> = {};
    for (const [key, value] of Object.entries(advance)) counters[key] = 1000 + value;
    const inner = residencyModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          for (const [key, value] of Object.entries(advance)) counters[key] = 1000 + 2 * value;
          return makeResult();
        }),
      }),
      counters,
    );
    await new TurnTraceModel(inner, deps()).chatSessionStart([]);

    expect(readTraceLines(dir)[0]).toMatchObject(advance);
  });

  it('passes the native Qwen4 prefill chunk through turnConfig without reusing the server paged tuning', async () => {
    const info: Record<string, unknown> = {
      residency: 'store-plan',
      partialExpertSlots: 412,
      expertCount: 512,
      prefillChunkTokens: 4096,
    };
    for (const key of LOAD_RESIDENCY_FIELDS) info[key] = 0;
    for (const key of RESIDENCY_DELTA_FIELDS) info[key] = 0;
    const inner = Object.assign(makeInner({ hasBlockPagedCache: vi.fn(() => true) }), {
      residencyInfo: () => info,
    });

    const savedChunk = process.env.MLX_PAGED_PREFILL_CHUNK_SIZE;
    process.env.MLX_PAGED_PREFILL_CHUNK_SIZE = '2048';
    try {
      await new TurnTraceModel(inner, deps()).chatSessionStart([]);
    } finally {
      if (savedChunk === undefined) delete process.env.MLX_PAGED_PREFILL_CHUNK_SIZE;
      else process.env.MLX_PAGED_PREFILL_CHUNK_SIZE = savedChunk;
    }

    const [line] = readTraceLines(dir);
    expect(line.turnConfig).toMatchObject({
      pagedPrefillChunk: 2048,
      nativePrefillChunk: 4096,
    });
  });

  // MUTATION: leave the `prefix*` keys out of RESIDENCY_DELTA_FIELDS -> they are absent from the row -> red.
  it('a turn row carries the deltas of the prefix-state publications, refusals, skips and drops', async () => {
    const advance = {
      prefixPublished: 2,
      prefixRestored: 1,
      prefixRefusedRoom: 3,
      prefixRefusedLive: 4,
      prefixRefusedRegister: 5,
      prefixRefusedOffGrid: 6,
      prefixRefusedDraft: 7,
      prefixSkippedReuseOff: 8,
      prefixSkippedNoPoints: 9,
      prefixMissedReplay: 10,
      prefixDroppedKv: 11,
      prefixDroppedMemory: 12,
    };
    const counters: Record<string, number> = {};
    for (const [key, value] of Object.entries(advance)) counters[key] = 100 + value;
    const inner = residencyModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          for (const [key, value] of Object.entries(advance)) counters[key] = 100 + 2 * value;
          return makeResult();
        }),
      }),
      counters,
    );
    await new TurnTraceModel(inner, deps()).chatSessionStart([]);

    expect(readTraceLines(dir)[0]).toMatchObject(advance);
  });

  // MUTATION: leave `residencyPromotions` out of RESIDENCY_DELTA_FIELDS -> it is absent from the row -> red.
  it('a turn whose close moved a host-gate store up to whole records the move and the direct store', async () => {
    let state = { residency: 'host-gate', partialExpertSlots: 409, residencyPromotions: 0 };
    const inner = Object.assign(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          state = { residency: 'direct', partialExpertSlots: 512, residencyPromotions: 1 };
          return makeResult();
        }),
      }),
      {
        residencyInfo: () => {
          const info: Record<string, unknown> = { expertCount: 512 };
          for (const key of LOAD_RESIDENCY_FIELDS) info[key] = 0;
          for (const key of RESIDENCY_DELTA_FIELDS) info[key] = 0;
          return { ...info, ...state };
        },
      },
    );
    const model = new TurnTraceModel(inner, deps());
    await model.chatSessionStart([]);
    await model.chatSessionStart([]);

    const [moved, next] = readTraceLines(dir);
    expect(moved).toMatchObject({ residencyPromotions: 1, expertResidency: 'direct', expertSlots: 512 });
    expect(next).toMatchObject({ residencyPromotions: 0, expertResidency: 'direct', expertSlots: 512 });
  });

  // MUTATION: leave `residencyPromotionRefusals` out of RESIDENCY_DELTA_FIELDS -> it is absent from the row -> red.
  it('a turn whose close could not move a host-gate store records the refusal and the partial store', async () => {
    let state = { residency: 'host-gate', partialExpertSlots: 409, residencyPromotionRefusals: 0 };
    const inner = Object.assign(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          state = { residency: 'host-gate', partialExpertSlots: 409, residencyPromotionRefusals: 1 };
          return makeResult();
        }),
      }),
      {
        residencyInfo: () => {
          const info: Record<string, unknown> = { expertCount: 512 };
          for (const key of LOAD_RESIDENCY_FIELDS) info[key] = 0;
          for (const key of RESIDENCY_DELTA_FIELDS) info[key] = 0;
          return { ...info, ...state };
        },
      },
    );
    const model = new TurnTraceModel(inner, deps());
    await model.chatSessionStart([]);
    await model.chatSessionStart([]);

    const [refused, next] = readTraceLines(dir);
    expect(refused).toMatchObject({
      residencyPromotionRefusals: 1,
      residencyPromotions: 0,
      expertResidency: 'host-gate',
      expertSlots: 409,
    });
    expect(next).toMatchObject({ residencyPromotionRefusals: 0, expertResidency: 'host-gate', expertSlots: 409 });
  });

  // MUTATION: leave `draftOneRowCycles` out of RESIDENCY_DELTA_FIELDS -> it is absent from the row -> red.
  it('a drafted turn records its one-row cycles, which the speculative cycle count leaves out', async () => {
    let cycles = 0;
    const inner = Object.assign(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          cycles += 16;
          return makeResult();
        }),
      }),
      {
        residencyInfo: () => {
          const info: Record<string, unknown> = { expertCount: 512, residency: 'direct', partialExpertSlots: 512 };
          for (const key of LOAD_RESIDENCY_FIELDS) info[key] = 0;
          for (const key of RESIDENCY_DELTA_FIELDS) info[key] = 0;
          return { ...info, draftOneRowCycles: cycles };
        },
      },
    );
    const model = new TurnTraceModel(inner, deps());
    await model.chatSessionStart([]);
    await model.chatSessionStart([]);

    const [first, second] = readTraceLines(dir);
    expect(first).toMatchObject({ draftOneRowCycles: 16, expertResidency: 'direct' });
    expect(second).toMatchObject({ draftOneRowCycles: 16 });
  });

  // MUTATION: leave `laneSteps` out of RESIDENCY_DELTA_FIELDS -> it is absent from the row -> red.
  it('a turn records the lane steps it ran beside other turns', async () => {
    let steps = 0;
    const inner = Object.assign(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          steps += 24;
          return makeResult();
        }),
      }),
      {
        residencyInfo: () => {
          const info: Record<string, unknown> = { expertCount: 512, residency: 'direct', partialExpertSlots: 512 };
          for (const key of LOAD_RESIDENCY_FIELDS) info[key] = 0;
          for (const key of RESIDENCY_DELTA_FIELDS) info[key] = 0;
          return { ...info, laneSteps: steps };
        },
      },
    );
    const model = new TurnTraceModel(inner, deps());
    await model.chatSessionStart([]);
    await model.chatSessionStart([]);

    const [first, second] = readTraceLines(dir);
    expect(first).toMatchObject({ laneSteps: 24, expertResidency: 'direct' });
    expect(second).toMatchObject({ laneSteps: 24 });
  });

  it('a model without residencyInfo, or with another one, writes no residency key', async () => {
    const other = Object.assign(makeInner(), {
      residencyInfo: () => ({ denseBytes: 1, bankSwitches: 2, inTurn: false }),
    });
    await new TurnTraceModel(makeInner(), deps()).chatSessionStart([]);
    await new TurnTraceModel(other, deps()).chatSessionStart([]);

    for (const line of readTraceLines(dir)) {
      expect(Object.keys(line).filter((key) => RESIDENCY_ROW_KEYS.includes(key))).toEqual([]);
    }
  });

  it('records the pipelines created between turn begin and end, and none while the counter is off', async () => {
    let stats: PipelineStats | null = { createdLoading: 200, createdServing: 5, loadingMs: 70_000, servingMs: 100 };
    const inner = makeInner({
      chatSessionStart: vi.fn(async () => {
        stats = { createdLoading: 200, createdServing: 8, loadingMs: 70_000, servingMs: 400.5 };
        return makeResult();
      }),
    });
    const model = new TurnTraceModel(inner, deps({ pipelineStats: () => stats }));
    await model.chatSessionStart([]);
    stats = null;
    await model.chatSessionStart([]);

    const [counted, off] = readTraceLines(dir);
    expect(counted).toMatchObject({ pipelinesCreated: 3, pipelineCreateMs: 300.5 });
    expect('pipelinesCreated' in off!).toBe(false);
    expect('pipelineCreateMs' in off!).toBe(false);
  });

  it('tracks governor state publication deltas for state-tier families only, with watermark chaining', async () => {
    const gov = { publicationsRefused: 10, diskStatePublications: 4 };
    const sharedMarks = { cold: {}, sidecar: {} };
    const makeModel = (modelType: string, chatSessionContinue: () => Promise<ChatResult> = async () => makeResult()) =>
      new TurnTraceModel(
        makeInner({ chatSessionContinue }),
        deps({
          identity: { modelId: modelType, modelType, contextWindow: 4096 },
          governorStats: () => ({ ...gov }),
          watermarks: sharedMarks,
        }),
      );

    // Non-state family omits governor publication fields.
    await makeModel('qwen3', async () => {
      gov.publicationsRefused += 99;
      return makeResult();
    }).chatSessionContinue([]);

    // Reset baseline before overlapping state-family turns:
    // slow begins (109, 4) -> slow +2 refused, +1 disk -> fast begins -> fast +1 refused, +2 disk ->
    // fast finishes (112, 7) -> slow +3 refused, +1 disk -> slow finishes (115, 8).
    let releaseSlow!: () => void;
    const slowGate = new Promise<void>((res) => {
      releaseSlow = res;
    });
    const slow = makeModel('qwen3_5', async () => {
      gov.publicationsRefused += 2;
      gov.diskStatePublications += 1;
      await slowGate;
      gov.publicationsRefused += 3;
      gov.diskStatePublications += 1;
      return makeResult();
    });
    const fast = makeModel('qwen3_5', async () => {
      gov.publicationsRefused += 1;
      gov.diskStatePublications += 2;
      return makeResult();
    });

    const slowTurn = slow.chatSessionContinue([]);
    await Promise.resolve();
    await fast.chatSessionContinue([]);
    releaseSlow();
    await slowTurn;

    const [dense, first, second] = readTraceLines(dir);
    expect('statePublicationsRefused' in dense!).toBe(false);
    expect('stateDiskPublications' in dense!).toBe(false);
    expect('statePublicationsRefusedTotal' in dense!).toBe(false);
    expect((first!.statePublicationsRefused ?? 0) + (second!.statePublicationsRefused ?? 0)).toBe(6);
    expect((first!.stateDiskPublications ?? 0) + (second!.stateDiskPublications ?? 0)).toBe(4);
    expect(first!.statePublicationsRefusedTotal).toBe(112);
    expect(second!.statePublicationsRefusedTotal).toBe(115);
  });

  it('consumes failed turn governor publication increments when alone, and floors them during overlap', async () => {
    const gov = { publicationsRefused: 10, diskStatePublications: 2 };
    const sharedMarks = { cold: {}, sidecar: {} };
    const stateDeps = deps({
      identity: { modelId: 'q', modelType: 'qwen3_5_moe', contextWindow: 4096 },
      governorStats: () => ({ ...gov }),
      watermarks: sharedMarks,
    });

    // 1) Alone failure consumes +3 refused / +2 disk so the next ok turn sees only its own +1 / +1.
    const failing = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          gov.publicationsRefused += 3;
          gov.diskStatePublications += 2;
          throw new Error('boom');
        }),
      }),
      stateDeps,
    );
    const passing = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          gov.publicationsRefused += 1;
          gov.diskStatePublications += 1;
          return makeResult();
        }),
      }),
      stateDeps,
    );
    await expect(failing.chatSessionContinue([])).rejects.toThrow('boom');
    await passing.chatSessionContinue([]);

    // 2) Failure mid-overlap floors at slow's begin baseline (14, 5), never eating slow's increments.
    let releaseSlow!: () => void;
    const slowGate = new Promise<void>((res) => {
      releaseSlow = res;
    });
    const slow = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          await slowGate;
          gov.publicationsRefused += 2;
          gov.diskStatePublications += 1;
          return makeResult();
        }),
      }),
      stateDeps,
    );
    const midFail = new TurnTraceModel(
      makeInner({
        chatSessionContinue: vi.fn(async () => {
          gov.publicationsRefused += 4;
          gov.diskStatePublications += 3;
          throw new Error('mid-fail');
        }),
      }),
      stateDeps,
    );
    const slowTurn = slow.chatSessionContinue([]);
    await Promise.resolve();
    await expect(midFail.chatSessionContinue([])).rejects.toThrow('mid-fail');
    releaseSlow();
    await slowTurn;

    const lines = readTraceLines(dir);
    expect(lines.map((l) => l.outcome)).toEqual(['error', 'ok', 'error', 'ok']);
    expect('statePublicationsRefused' in lines[0]!).toBe(false);
    expect(lines[1]).toMatchObject({
      statePublicationsRefused: 1,
      stateDiskPublications: 1,
      statePublicationsRefusedTotal: 14,
    });
    expect('statePublicationsRefused' in lines[2]!).toBe(false);
    expect(lines[3]).toMatchObject({
      statePublicationsRefused: 6,
      stateDiskPublications: 4,
      statePublicationsRefusedTotal: 20,
    });
  });

  it('omits governor publication fields when governorStats returns null', async () => {
    const model = new TurnTraceModel(
      makeInner(),
      deps({
        identity: { modelId: 'q', modelType: 'qwen3_5', contextWindow: 4096 },
        governorStats: () => null,
      }),
    );
    await model.chatSessionStart([]);
    const [line] = readTraceLines(dir);
    expect('statePublicationsRefused' in line!).toBe(false);
    expect('stateDiskPublications' in line!).toBe(false);
    expect('statePublicationsRefusedTotal' in line!).toBe(false);
  });

  // Governor counters sum over currently registered models, so unloading Model A
  // drops the sum without any new refusal or disk spill occurring.
  // Mutation: feed governor counters into the reset-aware `delta()` helper ->
  // Turn 2 invents 40 refused / 20 disk and drops total from 100 to 40 -> red.
  it('does not invent phantom governor deltas or decrease refused total when another model unloads', async () => {
    const models = {
      a: { publicationsRefused: 58, diskStatePublications: 29 },
      b: { publicationsRefused: 40, diskStatePublications: 20 },
    };
    let aLoaded = true;
    const readGov = () => ({
      publicationsRefused: (aLoaded ? models.a.publicationsRefused : 0) + models.b.publicationsRefused,
      diskStatePublications: (aLoaded ? models.a.diskStatePublications : 0) + models.b.diskStatePublications,
    });
    const sharedMarks = { cold: {}, sidecar: {} };
    const makeModel = (modelId: string, chatSessionContinue: () => Promise<ChatResult>) =>
      new TurnTraceModel(
        makeInner({ chatSessionContinue }),
        deps({
          identity: { modelId, modelType: 'qwen3_5', contextWindow: 4096 },
          governorStats: readGov,
          watermarks: sharedMarks,
        }),
      );

    // Turn 1: baseline 98/49 -> increments +2/+1 to sum 100/50 (A=60/30, B=40/20).
    await makeModel('model-a', async () => {
      models.a.publicationsRefused += 2;
      models.a.diskStatePublications += 1;
      return makeResult();
    }).chatSessionContinue([]);

    // Turn 2: starts at 100/50, Model A unloads mid-turn so sum drops to 40/20,
    // and Model B finishes with no new refusals or disk publications.
    await makeModel('model-b', async () => {
      aLoaded = false;
      return makeResult();
    }).chatSessionContinue([]);

    // Turn 3: Model B increments from 40/20 to 42/23.
    await makeModel('model-b', async () => {
      models.b.publicationsRefused += 2;
      models.b.diskStatePublications += 3;
      return makeResult();
    }).chatSessionContinue([]);

    const [t1, t2, t3] = readTraceLines(dir);
    expect(t1).toMatchObject({
      statePublicationsRefused: 2,
      stateDiskPublications: 1,
      statePublicationsRefusedTotal: 100,
    });
    expect(t2).toMatchObject({
      statePublicationsRefused: 0,
      stateDiskPublications: 0,
      statePublicationsRefusedTotal: 100,
    });
    expect(t3).toMatchObject({
      statePublicationsRefused: 2,
      stateDiskPublications: 3,
      statePublicationsRefusedTotal: 102,
    });
  });

  // Mutation: leave `govMarks` stuck at 100 in `beginTurn` or `discardTurn` after
  // an unload -> subsequent increments below 100 are swallowed as 0 -> red.
  it('re-baselines governor marks across unloads between turns and during failed turns', async () => {
    // 1) Unload between turns: both a quiet post-unload turn and an immediate
    // post-unload increment record accurately without dropping the monotonic total.
    const gov = { publicationsRefused: 95, diskStatePublications: 48 };
    const marksA = { cold: {}, sidecar: {} };
    const makeA = (chatSessionContinue: () => Promise<ChatResult>) =>
      new TurnTraceModel(
        makeInner({ chatSessionContinue }),
        deps({
          identity: { modelId: 'q-a', modelType: 'qwen3_5', contextWindow: 4096 },
          governorStats: () => ({ ...gov }),
          watermarks: marksA,
        }),
      );

    await makeA(async () => {
      gov.publicationsRefused = 100;
      gov.diskStatePublications = 50;
      return makeResult();
    }).chatSessionContinue([]);

    // Model A unloads between Turn 1 and Turn 2.
    gov.publicationsRefused = 40;
    gov.diskStatePublications = 20;

    await makeA(async () => makeResult()).chatSessionContinue([]);
    await makeA(async () => {
      gov.publicationsRefused = 42;
      gov.diskStatePublications = 23;
      return makeResult();
    }).chatSessionContinue([]);

    // Another unload between Turn 3 and Turn 4, followed by immediate increments in Turn 4.
    gov.publicationsRefused = 10;
    gov.diskStatePublications = 5;
    await makeA(async () => {
      gov.publicationsRefused = 11;
      gov.diskStatePublications = 7;
      return makeResult();
    }).chatSessionContinue([]);

    // 2) Unload during a discarded/failed turn + a subsequent failed turn's increments.
    const govB = { publicationsRefused: 100, diskStatePublications: 50 };
    const marksB = { cold: {}, sidecar: {} };
    const makeB = (chatSessionContinue: () => Promise<ChatResult>) =>
      new TurnTraceModel(
        makeInner({ chatSessionContinue }),
        deps({
          identity: { modelId: 'q-b', modelType: 'qwen3_5_moe', contextWindow: 4096 },
          governorStats: () => ({ ...govB }),
          watermarks: marksB,
        }),
      );

    await makeB(async () => makeResult()).chatSessionContinue([]);
    // Unload mid-turn followed by exception -> discardTurn must lower marks to 40/20
    // while keeping publicationsRefusedTotal at 100.
    await expect(
      makeB(async () => {
        govB.publicationsRefused = 40;
        govB.diskStatePublications = 20;
        throw new Error('aborted during unload');
      }).chatSessionContinue([]),
    ).rejects.toThrow('aborted during unload');
    // Next ok turn increments 40/20 -> 42/23.
    await makeB(async () => {
      govB.publicationsRefused = 42;
      govB.diskStatePublications = 23;
      return makeResult();
    }).chatSessionContinue([]);
    // Failed turn after unload consumes +3/+1 into the monotonic total (102 -> 105).
    await expect(
      makeB(async () => {
        govB.publicationsRefused = 45;
        govB.diskStatePublications = 24;
        throw new Error('failed after unload');
      }).chatSessionContinue([]),
    ).rejects.toThrow('failed after unload');
    // Next ok turn increments +1/+2 -> delta 1/2, monotonic total 106.
    await makeB(async () => {
      govB.publicationsRefused = 46;
      govB.diskStatePublications = 26;
      return makeResult();
    }).chatSessionContinue([]);

    const lines = readTraceLines(dir);
    expect(
      lines
        .slice(0, 4)
        .map((l) => [l.statePublicationsRefused, l.stateDiskPublications, l.statePublicationsRefusedTotal]),
    ).toEqual([
      [5, 2, 100],
      [0, 0, 100],
      [2, 3, 102],
      [1, 2, 103],
    ]);
    const okB = lines.slice(4).filter((l) => l.outcome === 'ok');
    expect(
      okB.map((l) => [l.statePublicationsRefused, l.stateDiskPublications, l.statePublicationsRefusedTotal]),
    ).toEqual([
      [0, 0, 100],
      [2, 3, 102],
      [1, 2, 106],
    ]);
  });

  it('emits always-on cheap diagnostics (itlMs, ttftPartsMs, decodeGapCauses, poolGrow, prefixMatchSource, turnMem, turnGovDelta) while gating perfMetrics and profilePhases', async () => {
    let offProcCall = 0;
    let offGovCall = 0;
    const procMemSpy = vi.fn(() =>
      offProcCall++ === 0
        ? {
            physFootprint: 4_000_000_000,
            peakPhysFootprint: 4_500_000_000,
            diskReadBytes: 1_000_000,
            swapUsed: 50_000_000,
            memorystatusLevel: 65,
          }
        : {
            physFootprint: 4_050_000_000,
            peakPhysFootprint: 4_550_000_000,
            diskReadBytes: 1_100_000,
            swapUsed: 51_000_000,
            memorystatusLevel: 64,
          },
    );
    const govFullSpy = vi.fn(() =>
      offGovCall++ === 0
        ? {
            replans: 1,
            resourceSuspensions: 0,
            resourceTimeouts: 0,
            deniedReservations: 0,
            metalOutOfMemory: 0,
            publicationsRefused: 0,
          }
        : {
            replans: 2,
            resourceSuspensions: 0,
            resourceTimeouts: 0,
            deniedReservations: 1,
            metalOutOfMemory: 0,
            publicationsRefused: 0,
          },
    );
    const progress: ChatStreamProgress = {
      phase: 'done',
      slotReason: 'memory',
      waitMs: 5,
      slotMs: 12,
      prepareMs: 18,
      setupMs: 7.5,
      prefillTotal: 200,
      prefillElapsedMs: 120,
      decodeElapsedMs: 450,
      firstTokenMs: 155,
      generatedTokens: 10,
    };
    const perfWithOptIn = {
      ttftMs: 150,
      prefillTokensPerSecond: 1600,
      decodeTokensPerSecond: 40,
      itlMs: {
        samples: 9,
        mean: 25,
        p50: 20,
        p95: 45,
        p99: 600,
        max: 620,
        stallsOver500Ms: 1,
        topStalls: [{ tokenIndex: 4, ms: 620, offsetMs: 145.5 }],
      },
      ttftPartsMs: { ownPrefill: 110, claimWait: 12, decode: 8, otherPrefill: 20 },
      decodeGapCauses: {
        prefillUnit: 1,
        claimWait: 0,
        ssdRead: 0,
        poolRelease: 0,
        replan: 0,
        other: 0,
        prefillMs: 620,
      },
      poolGrow: {
        count: 1,
        totalMs: 3.5,
        drainMs: 1.25,
        growMs: 2.0,
        allocMs: 1.0,
        copyMs: 0.5,
        syncMs: 0.25,
        oomRetries: 0,
      },
      prefixMatchSource: 'ram_state',
      profilePhases: [
        { name: 'forward', totalMs: 300, avgUsPerToken: 30000, count: 10 },
        { name: 'bad phase with spaces', totalMs: 10, avgUsPerToken: 1000, count: 10 },
      ],
    };

    // 1. Default turn (perfMetrics OFF): emits cheap diagnostics + turnMem + turnGovDelta, keeps perfMetrics & profilePhases OFF.
    let offClock = FIXED_NOW;
    const innerOff = Object.assign(
      streamWith(() => progress, makeFinalEvent({ performance: perfWithOptIn })),
      { hasBlockPagedCache: () => true, maxConcurrentSequences: () => 4 },
    );
    const modelOff = new TurnTraceModel(
      innerOff,
      deps({
        now: () => offClock,
        procKey: '1700000000000-4242',
        identity: {
          modelId: 'Qwen3.5-27B',
          modelType: 'qwen3_5',
          contextWindow: 131072,
          variant: '4bit',
          format: 'mlx',
        },
        kvFormat: 'int8',
        maxConcurrent: 4,
        memory: () => ({ activeBytes: 1_000, peakBytes: 2_000, cacheBytes: 500 }),
        processMemory: procMemSpy,
        governorFullStats: govFullSpy,
      }),
    );
    for await (const event of modelOff.chatStreamSessionStart([], {
      enableMtp: true,
      mtpDepth: 3,
      mtpAdaptiveDepth: false,
      reuseCache: true,
      reasoningEffort: 'high',
      temperature: 0.7,
      topP: 0.9,
      topK: 40,
      turnMeta: { endpoint: 'messages', handlerStartedAt: FIXED_NOW - 100, preDispatchMs: 25 },
    } as TracedChatConfig)) {
      if (!event.done) offClock = FIXED_NOW + 605;
    }
    expect(procMemSpy).toHaveBeenCalledTimes(2);
    expect(govFullSpy).toHaveBeenCalledTimes(2);

    // 2. Opt-in turn (perfMetrics ON via header/config): also emits perfMetrics: true and sanitized profilePhases.
    let onClock = FIXED_NOW;
    let procCall = 0;
    let govCall = 0;
    const innerOn = Object.assign(
      streamWith(() => progress, makeFinalEvent({ performance: perfWithOptIn })),
      { hasBlockPagedCache: () => true, maxConcurrentSequences: () => 4 },
    );
    const modelOn = new TurnTraceModel(
      innerOn,
      deps({
        now: () => onClock,
        identity: {
          modelId: 'Qwen3.5-27B',
          modelType: 'qwen3_5',
          contextWindow: 131072,
          variant: '4bit',
          format: 'mlx',
        },
        kvFormat: 'int8',
        maxConcurrent: 4,
        memory: () => ({ activeBytes: 1_000, peakBytes: 2_000, cacheBytes: 500 }),
        processMemory: () =>
          procCall++ === 0
            ? {
                physFootprint: 4_000_000_000,
                peakPhysFootprint: 4_500_000_000,
                diskReadBytes: 1_000_000,
                swapUsed: 50_000_000,
                memorystatusLevel: 65,
              }
            : {
                physFootprint: 4_100_000_000,
                peakPhysFootprint: 4_600_000_000,
                diskReadBytes: 1_250_000,
                swapUsed: 52_000_000,
                memorystatusLevel: 62,
              },
        governorFullStats: () =>
          govCall++ === 0
            ? {
                replans: 1,
                resourceSuspensions: 0,
                resourceTimeouts: 0,
                deniedReservations: 2,
                metalOutOfMemory: 0,
                publicationsRefused: 1,
              }
            : {
                replans: 3,
                resourceSuspensions: 1,
                resourceTimeouts: 0,
                deniedReservations: 2,
                metalOutOfMemory: 1,
                publicationsRefused: 2,
              },
      }),
    );
    const optInCfg: TracedChatConfig = {};
    stampClient(optInCfg, { 'x-mlx-perf-metrics': 'true' });
    for await (const event of modelOn.chatStreamSessionStart([], optInCfg)) {
      if (!event.done) onClock = FIXED_NOW + 605;
    }

    // 3. Thrown error carries sanitized errorCode and turnMem even without perfMetrics, without leaking prompt/user text.
    const throwingInner = makeInner({
      chatSessionStart: vi.fn(async () => {
        throw new Error('MetalOutOfMemory while decoding secret prompt "password123"');
      }),
    });
    const modelErr = new TurnTraceModel(
      throwingInner,
      deps({
        processMemory: () => ({
          physFootprint: 5_000_000_000,
          peakPhysFootprint: 5_000_000_000,
          diskReadBytes: 2_000_000,
        }),
        governorFullStats: () => ({
          replans: 0,
          resourceSuspensions: 0,
          resourceTimeouts: 0,
          deniedReservations: 0,
          metalOutOfMemory: 1,
          publicationsRefused: 0,
        }),
      }),
    );
    await expect(modelErr.chatSessionStart([], { perfMetrics: true })).rejects.toThrow();

    const [offLine, onLine, errLine] = readTraceLines(dir);
    expect(offLine).toMatchObject({
      outcome: 'ok',
      procKey: '1700000000000-4242',
      startTs: FIXED_NOW - 100,
      startToFirstTokenMs: 255,
      firstTokenTs: FIXED_NOW + 155,
      slotReason: 'memory',
      setupMs: 7.5,
      decodeElapsedMs: 450,
      memCacheBytes: 500,
      itlMs: perfWithOptIn.itlMs,
      ttftPartsMs: perfWithOptIn.ttftPartsMs,
      decodeGapCauses: perfWithOptIn.decodeGapCauses,
      poolGrow: perfWithOptIn.poolGrow,
      prefixMatchSource: 'ram_state',
      turnMem: {
        physFootprint: 4_050_000_000,
        peakPhysFootprint: 4_550_000_000,
        swapUsed: 51_000_000,
        diskReadBytesDelta: 100_000,
        memorystatusLevel: 64,
      },
      turnGovDelta: {
        replans: 1,
        resourceSuspensions: 0,
        resourceTimeouts: 0,
        deniedReservations: 1,
        metalOutOfMemory: 0,
        publicationsRefused: 0,
      },
      turnConfig: {
        kvFormat: 'int8',
        kvQuant: 'symmetric_int8',
        paged: true,
        maxConcurrent: 4,
        modelVariant: '4bit',
        modelFormat: 'mlx',
        enableMtp: true,
        mtpDepth: 3,
        mtpAdaptiveDepth: false,
        reuseCache: true,
        reasoningEffort: 'high',
        temperature: 0.7,
        topP: 0.9,
        topK: 40,
      },
    });
    expect('perfMetrics' in offLine!).toBe(false);
    expect('profilePhases' in offLine!).toBe(false);

    expect(onLine).toMatchObject({
      perfMetrics: true,
      startTs: FIXED_NOW,
      firstTokenTs: FIXED_NOW + 155,
      itlMs: perfWithOptIn.itlMs,
      ttftPartsMs: perfWithOptIn.ttftPartsMs,
      decodeGapCauses: perfWithOptIn.decodeGapCauses,
      poolGrow: perfWithOptIn.poolGrow,
      prefixMatchSource: 'ram_state',
      profilePhases: [{ name: 'forward', totalMs: 300, avgUsPerToken: 30000, count: 10 }],
      turnMem: {
        physFootprint: 4_100_000_000,
        peakPhysFootprint: 4_600_000_000,
        swapUsed: 52_000_000,
        diskReadBytesDelta: 250_000,
        memorystatusLevel: 62,
      },
      turnGovDelta: {
        replans: 2,
        resourceSuspensions: 1,
        resourceTimeouts: 0,
        deniedReservations: 0,
        metalOutOfMemory: 1,
        publicationsRefused: 1,
      },
    });

    expect(errLine).toMatchObject({
      outcome: 'error',
      errorKind: 'exception',
      errorCode: 'MetalOutOfMemory',
      perfMetrics: true,
      turnMem: { physFootprint: 5_000_000_000, peakPhysFootprint: 5_000_000_000, diskReadBytesDelta: 0 },
    });
    expect(JSON.stringify(errLine)).not.toContain('password123');
  });

  it('anchors firstTokenTs to terminal clock minus decodeElapsedMs and sinceDoneMs when native prerender delays TurnProgress creation', async () => {
    // 1. 3,800 ms spent in native prerender before TurnProgress was created:
    //    startTs = 1000, ts = 6000, firstTokenMs = 200 (excludes prerender!), decodeElapsedMs = 1000, sinceDoneMs = 0.
    //    True first-token wall clock is 6000 - 1000 = 5000 (NOT 1000 + 200 = 1200).
    let clock = 1000;
    const delayedSnap: ChatStreamProgress = {
      phase: 'done',
      waitMs: 5,
      firstTokenMs: 200,
      decodeElapsedMs: 1000,
      sinceDoneMs: 0,
      generatedTokens: 20,
    };
    const delayedPerf = {
      ttftMs: 200,
      prefillTokensPerSecond: 1000,
      decodeTokensPerSecond: 20,
      itlMs: {
        samples: 19,
        mean: 50,
        p50: 20,
        p95: 80,
        p99: 550,
        max: 550,
        stallsOver500Ms: 1,
        topStalls: [{ tokenIndex: 8, ms: 550, offsetMs: 420 }],
      },
    };
    const delayedModel = new TurnTraceModel(
      streamWith(() => delayedSnap, makeFinalEvent({ performance: delayedPerf })),
      deps({ now: () => clock }),
    );
    for await (const event of delayedModel.chatStreamSessionStart([], {
      turnMeta: { endpoint: 'messages', handlerStartedAt: 1000 },
    } as TracedChatConfig)) {
      if (!event.done) clock = 6000;
    }

    // 2. Non-zero sinceDoneMs shifts firstTokenTs back from ts by decodeElapsedMs + sinceDoneMs.
    clock = 1000;
    const laggedSnap: ChatStreamProgress = {
      phase: 'done',
      waitMs: 5,
      firstTokenMs: 200,
      decodeElapsedMs: 1000,
      sinceDoneMs: 35,
      generatedTokens: 20,
    };
    const laggedModel = new TurnTraceModel(
      streamWith(() => laggedSnap, makeFinalEvent()),
      deps({ now: () => clock }),
    );
    for await (const event of laggedModel.chatStreamSessionStart([], {
      turnMeta: { endpoint: 'messages', handlerStartedAt: 1000 },
    } as TracedChatConfig)) {
      if (!event.done) clock = 6000;
    }

    // 3. Fallback when decodeElapsedMs is absent: derives firstTokenTs from startTs + firstTokenMs.
    clock = 1000;
    const noDecodeSnap: TurnProgressSnapshot = {
      phase: 'done',
      waitMs: 5,
      firstTokenMs: 200,
      generatedTokens: 1,
    };
    const fallbackModel = new TurnTraceModel(
      streamWith(() => noDecodeSnap, makeFinalEvent()),
      deps({ now: () => clock }),
    );
    for await (const event of fallbackModel.chatStreamSessionStart([])) {
      if (!event.done) clock = 6000;
    }

    const [delayedLine, laggedLine, fallbackLine] = readTraceLines(dir);
    expect(delayedLine).toMatchObject({
      startTs: 1000,
      ts: 6000,
      nativeFirstTokenMs: 200,
      startToFirstTokenMs: 4000,
      decodeElapsedMs: 1000,
      firstTokenTs: 5000,
    });
    expect(delayedLine!.firstTokenTs! + delayedLine!.itlMs!.topStalls![0]!.offsetMs!).toBe(5420);
    expect(laggedLine).toMatchObject({
      startTs: 1000,
      ts: 6000,
      nativeFirstTokenMs: 200,
      startToFirstTokenMs: 3965,
      firstTokenTs: 4965,
    });
    expect(fallbackLine).toMatchObject({
      startTs: 1000,
      ts: 6000,
      firstTokenTs: 1200,
    });
  });

  it('reports prefix reuse against the previous successful prompt even when /perf-metrics is off', async () => {
    const results = [
      makeResult({ promptTokens: 139_715, cachedTokens: 126_240 }),
      makeResult({ promptTokens: 160_548, cachedTokens: 61_312 }),
      makeResult({ promptTokens: 171_687, cachedTokens: 160_544 }),
    ];
    let next = 0;
    const inner = makeInner({
      chatSessionStart: vi.fn(async () => results[next++]!),
    });
    const model = new TurnTraceModel(inner, deps());
    const session = {
      'x-grok-session-id': '01a274e0-6d45-731e-902a-5de76c76e72d',
      'x-grok-turn-idx': '1',
    };
    const first: TracedChatConfig = {};
    stampClient(first, session);
    await model.chatSessionStart([], first);
    const second: TracedChatConfig = {};
    stampClient(second, session);
    await model.chatSessionStart([], second);
    const third: TracedChatConfig = {};
    stampClient(third, { ...session, 'x-mlx-perf-metrics': 'true' });
    await model.chatSessionStart([], third);

    const [firstLine, secondLine, thirdLine] = readTraceLines(dir);
    expect('prefixReuseLostTokens' in firstLine!).toBe(false);
    expect('perfMetrics' in secondLine!).toBe(false);
    expect(secondLine).toMatchObject({
      prevPromptTokens: 139_715,
      prevCachedTokens: 126_240,
      prevTurnGapMs: 0,
      // The parent session's 139,715-token prompt lost its cached tail while
      // it idled behind two subagents: min(139715, 160548) - 61312.
      prefixReuseLostTokens: 78_403,
    });
    expect(thirdLine).toMatchObject({
      perfMetrics: true,
      prevPromptTokens: 160_548,
      prevCachedTokens: 61_312,
      prefixReuseLostTokens: 4,
    });
  });

  it('bounds prompt-reuse history with an LRU cap of MAX_PROMPT_REUSE_SESSIONS', async () => {
    const records: Array<Record<string, unknown>> = [];
    let promptTokens = 1000;
    const inner = makeInner({
      chatSessionStart: vi.fn(async () => makeResult({ promptTokens, cachedTokens: 0 })),
    });
    const model = new TurnTraceModel(
      inner,
      deps({
        trace: { record: (rec) => records.push({ ...rec }) },
      }),
    );
    const sid = (i: number) => `sess-${String(i).padStart(6, '0')}`;

    // Fill MAX_PROMPT_REUSE_SESSIONS + 1 distinct sessions: s0 is oldest and evicted when s1024 arrives.
    promptTokens = 1000;
    await model.chatSessionStart([], { clientSession: sid(0), clientCall: 'turn' } as TracedChatConfig);
    promptTokens = 2000;
    await model.chatSessionStart([], { clientSession: sid(1), clientCall: 'turn' } as TracedChatConfig);
    promptTokens = 500;
    for (let i = 2; i <= MAX_PROMPT_REUSE_SESSIONS; i++) {
      await model.chatSessionStart([], { clientSession: sid(i), clientCall: 'turn' } as TracedChatConfig);
    }

    // s1 is still retained (cap is 1024); running it with perfMetrics reports its baseline and refreshes it to MRU.
    promptTokens = 2100;
    await model.chatSessionStart([], {
      clientSession: sid(1),
      clientCall: 'turn',
      perfMetrics: true,
    } as TracedChatConfig);
    expect(records.at(-1)).toMatchObject({ prevPromptTokens: 2000, prevCachedTokens: 0 });

    // s0 was evicted when the 1025th distinct session was recorded.
    promptTokens = 1100;
    await model.chatSessionStart([], {
      clientSession: sid(0),
      clientCall: 'turn',
      perfMetrics: true,
    } as TracedChatConfig);
    expect(records.at(-1)?.prevPromptTokens).toBeUndefined();

    // Refreshing an older key moves it to MRU so the next eviction drops the true LRU entry instead.
    // Right now the oldest retained session is s2; refresh s2, then insert one new session -> s3 is evicted, s2 survives.
    promptTokens = 600;
    await model.chatSessionStart([], { clientSession: sid(2), clientCall: 'turn' } as TracedChatConfig);
    await model.chatSessionStart([], {
      clientSession: sid(MAX_PROMPT_REUSE_SESSIONS + 1),
      clientCall: 'turn',
    } as TracedChatConfig);

    promptTokens = 650;
    await model.chatSessionStart([], {
      clientSession: sid(2),
      clientCall: 'turn',
      perfMetrics: true,
    } as TracedChatConfig);
    expect(records.at(-1)).toMatchObject({ prevPromptTokens: 600 });

    promptTokens = 550;
    await model.chatSessionStart([], {
      clientSession: sid(3),
      clientCall: 'turn',
      perfMetrics: true,
    } as TracedChatConfig);
    expect(records.at(-1)?.prevPromptTokens).toBeUndefined();
  });

  it('expires prompt-reuse history after PROMPT_REUSE_TTL_MS and clears it on resetCaches()', async () => {
    let clock = FIXED_NOW;
    const inner = makeInner({
      chatSessionStart: vi.fn(async () => makeResult({ promptTokens: 4000, cachedTokens: 1000 })),
    });
    const model = new TurnTraceModel(inner, deps({ now: () => clock }));
    const cfg = (perfMetrics: boolean): TracedChatConfig => ({
      clientSession: '01a274e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
      ...(perfMetrics ? { perfMetrics: true } : {}),
    });

    await model.chatSessionStart([], cfg(false));

    // Within TTL (exactly 24h) -> baseline still applies.
    clock += PROMPT_REUSE_TTL_MS;
    await model.chatSessionStart([], cfg(true));

    // Past TTL (24h + 1ms) -> stale entry ignored/evicted.
    clock += PROMPT_REUSE_TTL_MS + 1;
    await model.chatSessionStart([], cfg(true));

    // Immediately after resetCaches() -> cleared, next turn has no previous baseline.
    await model.resetCaches();
    clock += 100;
    await model.chatSessionStart([], cfg(true));

    // Missing clientCall -> ignored even when clientSession is present.
    await model.chatSessionStart([], {
      clientSession: '01a274e0-6d45-731e-902a-5de76c76e72d',
      perfMetrics: true,
    } as TracedChatConfig);

    const [, withinTtl, pastTtl, afterReset, missingCall] = readTraceLines(dir);
    expect(withinTtl).toMatchObject({
      prevPromptTokens: 4000,
      prevCachedTokens: 1000,
      prevTurnGapMs: PROMPT_REUSE_TTL_MS,
      prefixReuseLostTokens: 3000,
    });
    expect('prevPromptTokens' in pastTtl!).toBe(false);
    expect('prevPromptTokens' in afterReset!).toBe(false);
    expect('prevPromptTokens' in missingCall!).toBe(false);
  });

  it('snapshots prompt-reuse baseline at beginTurn so overlapping same-session turns compare against the pre-turn state', async () => {
    let clock = FIXED_NOW;
    let releaseTurn2!: () => void;
    const turn2Gate = new Promise<void>((resolve) => {
      releaseTurn2 = resolve;
    });
    let call = 0;
    const inner = makeInner({
      chatSessionStart: vi.fn(async () => {
        call += 1;
        if (call === 1) {
          clock += 50;
          return makeResult({ promptTokens: 1000, cachedTokens: 0 });
        }
        if (call === 2) {
          await turn2Gate;
          clock += 50;
          return makeResult({ promptTokens: 1200, cachedTokens: 996 });
        }
        clock += 20;
        return makeResult({ promptTokens: 5000, cachedTokens: 1000 });
      }),
    });
    const model = new TurnTraceModel(inner, deps({ now: () => clock }));
    const cfg = (perfMetrics: boolean): TracedChatConfig => ({
      clientSession: '01a274e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
      ...(perfMetrics ? { perfMetrics: true } : {}),
    });

    // Turn 1 finishes at FIXED_NOW + 50.
    await model.chatSessionStart([], cfg(false));

    // Turn 2 starts at FIXED_NOW + 150 (100ms after Turn 1).
    clock = FIXED_NOW + 150;
    const turn2 = model.chatSessionStart([], cfg(true));
    await Promise.resolve();

    // Overlapping Turn 3 starts at FIXED_NOW + 160 and finishes FIRST at FIXED_NOW + 180.
    clock = FIXED_NOW + 160;
    await model.chatSessionStart([], cfg(true));

    // Turn 2 finishes AFTER Turn 3 at FIXED_NOW + 230.
    releaseTurn2();
    await turn2;

    const [, turn3Line, turn2Line] = readTraceLines(dir);
    expect(turn3Line).toMatchObject({
      prevPromptTokens: 1000,
      prevCachedTokens: 0,
      prevTurnGapMs: 110,
      prefixReuseLostTokens: 0,
    });
    // Turn 2 must compare against Turn 1 (its pre-turn baseline), not Turn 3 (5000 tokens).
    expect(turn2Line).toMatchObject({
      prevPromptTokens: 1000,
      prevCachedTokens: 0,
      prevTurnGapMs: 100,
      prefixReuseLostTokens: 4,
    });
  });

  it('isolates prompt-reuse baselines by cacheSalt without leaking raw salt strings to traces', async () => {
    let clock = FIXED_NOW;
    const results = [
      makeResult({ promptTokens: 20_000, cachedTokens: 15_000 }),
      makeResult({ promptTokens: 25_000, cachedTokens: 2_000 }),
      makeResult({ promptTokens: 22_000, cachedTokens: 18_000 }),
      makeResult({ promptTokens: 30_000, cachedTokens: 24_000 }),
      makeResult({ promptTokens: 10_000, cachedTokens: 0 }),
      makeResult({ promptTokens: 12_000, cachedTokens: 9_000 }),
    ];
    let next = 0;
    const inner = makeInner({
      chatSessionStart: vi.fn(async () => results[next++]!),
    });
    const model = new TurnTraceModel(inner, deps({ now: () => clock }));
    const headers = {
      'x-grok-session-id': '01a274e0-6d45-731e-902a-5de76c76e72d',
      'x-grok-turn-idx': '1',
      'x-mlx-perf-metrics': 'true',
    };
    const saltA = 'tenant-alpha-secret-salt-001';
    const saltB = 'tenant-beta-secret-salt-002';

    const makeCfg = (cacheSalt?: string): TracedChatConfig => {
      const cfg: TracedChatConfig = cacheSalt === undefined ? {} : { cacheSalt };
      stampClient(cfg, headers);
      return cfg;
    };

    // Turn 1: saltA establishes its own baseline at FIXED_NOW + 10.
    clock = FIXED_NOW + 10;
    await model.chatSessionStart([], makeCfg(saltA));

    // Turn 2: same session + clientCall, different cacheSalt (saltB) -> independent baseline.
    clock = FIXED_NOW + 20;
    await model.chatSessionStart([], makeCfg(saltB));

    // Turn 3: back to saltA -> compares against Turn 1 (20_000), not Turn 2 (25_000).
    clock = FIXED_NOW + 60;
    await model.chatSessionStart([], makeCfg(saltA));

    // Turn 4: back to saltB -> compares against Turn 2 (25_000).
    clock = FIXED_NOW + 100;
    await model.chatSessionStart([], makeCfg(saltB));

    // Turn 5: unsalted (undefined) -> independent of saltA and saltB.
    clock = FIXED_NOW + 150;
    await model.chatSessionStart([], makeCfg(undefined));

    // Turn 6: empty string salt -> same unsalted namespace as undefined (compares against Turn 5).
    clock = FIXED_NOW + 200;
    await model.chatSessionStart([], makeCfg(''));

    const [turn1, turn2, turn3, turn4, turn5, turn6] = readTraceLines(dir);
    expect('prevPromptTokens' in turn1!).toBe(false);
    expect('prefixReuseLostTokens' in turn1!).toBe(false);

    expect('prevPromptTokens' in turn2!).toBe(false);
    expect('prevCachedTokens' in turn2!).toBe(false);
    expect('prevTurnGapMs' in turn2!).toBe(false);
    expect('prefixReuseLostTokens' in turn2!).toBe(false);

    expect(turn3).toMatchObject({
      perfMetrics: true,
      prevPromptTokens: 20_000,
      prevCachedTokens: 15_000,
      prevTurnGapMs: 50,
      prefixReuseLostTokens: 2_000,
    });
    expect(turn4).toMatchObject({
      perfMetrics: true,
      prevPromptTokens: 25_000,
      prevCachedTokens: 2_000,
      prevTurnGapMs: 80,
      prefixReuseLostTokens: 1_000,
    });

    expect('prevPromptTokens' in turn5!).toBe(false);
    expect('prefixReuseLostTokens' in turn5!).toBe(false);
    expect(turn6).toMatchObject({
      perfMetrics: true,
      prevPromptTokens: 10_000,
      prevCachedTokens: 0,
      prevTurnGapMs: 50,
      prefixReuseLostTokens: 1_000,
    });

    const rawTrace = readFileSync(traceFile(dir), 'utf8');
    expect(rawTrace).not.toContain(saltA);
    expect(rawTrace).not.toContain(saltB);
  });

  it('guards invalid snap.firstTokenMs and reads residencyInfo only once during beginTurn', async () => {
    const info: Record<string, unknown> = {
      residency: 'direct',
      partialExpertSlots: 512,
      expertCount: 512,
      prefillChunkTokens: 4096,
    };
    for (const key of LOAD_RESIDENCY_FIELDS) info[key] = 0;
    for (const key of RESIDENCY_DELTA_FIELDS) info[key] = 0;
    const residencyInfo = vi.fn(() => info);

    const badStream = Object.assign(
      streamWith(() =>
        progress({
          phase: 'done',
          firstTokenMs: -50,
          prefillTotal: 40,
          prefillElapsedMs: 100,
          decodeElapsedMs: 200,
          generatedTokens: 5,
        }),
      ),
      { residencyInfo },
    );
    const model = new TurnTraceModel(badStream, deps());
    for await (const _ of model.chatStreamSessionStart([], {
      turnMeta: { endpoint: 'messages', preDispatchMs: 10, handlerStartedAt: FIXED_NOW - 100 },
    } as TracedChatConfig)) {
      // drain
    }

    // One read in beginTurn (reused for buildTurnConfig) + one read in finishTurn (residencyDeltas) = 2 total.
    expect(residencyInfo).toHaveBeenCalledTimes(2);
    const [line] = readTraceLines(dir);
    expect(line!.turnConfig).toMatchObject({ nativePrefillChunk: 4096 });
    expect('nativeFirstTokenMs' in line!).toBe(false);
    expect('startToFirstTokenMs' in line!).toBe(false);
  });

  it('omits diskReadBytesDelta for unsupported platform sentinel (0, 0, 0) but preserves genuine measured zero', async () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    // 1. Windows/Linux sentinel: physFootprint === 0 -> omit diskReadBytesDelta (and empty turnMem).
    const sentinelModel = new TurnTraceModel(
      makeInner(),
      deps({
        trace,
        processMemory: () => ({
          physFootprint: 0,
          peakPhysFootprint: 0,
          diskReadBytes: 0,
        }),
      }),
    );
    await sentinelModel.chatSessionStart([], { perfMetrics: true });

    // 2. macOS genuine measured zero: physFootprint > 0 and diskReadBytes === 0 at start & end -> emit delta 0.
    const measuredZeroModel = new TurnTraceModel(
      makeInner(),
      deps({
        trace,
        processMemory: () => ({
          physFootprint: 128_000_000,
          peakPhysFootprint: 128_000_000,
          diskReadBytes: 0,
        }),
      }),
    );
    await measuredZeroModel.chatSessionStart([], { perfMetrics: true });

    const [sentinelLine, measuredZeroLine] = readTraceLines(dir);
    expect(sentinelLine!.perfMetrics).toBe(true);
    expect('turnMem' in sentinelLine!).toBe(false);
    expect(measuredZeroLine).toMatchObject({
      perfMetrics: true,
      turnMem: {
        physFootprint: 128_000_000,
        peakPhysFootprint: 128_000_000,
        diskReadBytesDelta: 0,
      },
    });
  });

  it('prefers narrow memoryGovernorCounters() on turn boundaries without calling memoryGovernorStatus()', async () => {
    let phase = 0;
    const makeCounters = (n: number): TurnGovernorCounters => ({
      replans: 2 + n,
      resourceSuspensions: 1 + n,
      resourceTimeouts: 0,
      deniedReservations: 10 + n,
      metalOutOfMemory: n,
      publicationsRefused: 5 + n * 2,
      dflash2Disk: 'persistent',
      dflash2DiskPublications: 3 + n,
    });

    mockMemoryGovernorCounters.mockImplementation(() => makeCounters(phase));
    mockMemoryGovernorStatus.mockImplementation(() => {
      throw new Error('memoryGovernorStatus() must not be called when memoryGovernorCounters() is available');
    });

    // 1. Default production path: reads core.memoryGovernorCounters() once at begin + once at end, never touches status.
    const okModel = new TurnTraceModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          phase = 1;
          return makeResult();
        }),
      }),
      deps({
        identity: { modelId: 'Qwen3.5-27B', modelType: 'qwen3_5', contextWindow: 131072 },
        stateTierMode: undefined,
      }),
    );
    await okModel.chatSessionStart([]);
    expect(mockMemoryGovernorCounters).toHaveBeenCalledTimes(2);
    expect(mockMemoryGovernorStatus).not.toHaveBeenCalled();

    // 2. Failing turn: exactly 2 counter calls (begin + recordFailure shared by discardTurn and turnGovDelta).
    mockMemoryGovernorCounters.mockClear();
    phase = 1;
    const errModel = new TurnTraceModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          phase = 2;
          throw new Error('CapacityExhausted');
        }),
      }),
      deps({
        identity: { modelId: 'Qwen3.5-27B', modelType: 'qwen3_5', contextWindow: 131072 },
        stateTierMode: undefined,
      }),
    );
    await expect(errModel.chatSessionStart([])).rejects.toThrow('CapacityExhausted');
    expect(mockMemoryGovernorCounters).toHaveBeenCalledTimes(2);
    expect(mockMemoryGovernorStatus).not.toHaveBeenCalled();

    // 3. Explicit deps.memoryGovernorCounters stub overrides core defaults and never calls status.
    mockMemoryGovernorCounters.mockClear();
    let customPhase = 10;
    const customCounters = vi.fn(() => makeCounters(customPhase));
    const customModel = new TurnTraceModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          customPhase = 11;
          return makeResult();
        }),
      }),
      deps({
        identity: { modelId: 'Qwen3.5-27B', modelType: 'qwen3_5', contextWindow: 131072 },
        stateTierMode: undefined,
        memoryGovernorCounters: customCounters,
      }),
    );
    await customModel.chatSessionStart([]);
    expect(customCounters).toHaveBeenCalledTimes(2);
    expect(mockMemoryGovernorCounters).not.toHaveBeenCalled();
    expect(mockMemoryGovernorStatus).not.toHaveBeenCalled();

    const [okLine, errLine, customLine] = readTraceLines(dir);
    expect(okLine).toMatchObject({
      outcome: 'ok',
      stateTier: 'persistent',
      statePublicationsRefused: 2,
      stateDiskPublications: 1,
      statePublicationsRefusedTotal: 7,
      turnGovDelta: {
        replans: 1,
        resourceSuspensions: 1,
        resourceTimeouts: 0,
        deniedReservations: 1,
        metalOutOfMemory: 1,
        publicationsRefused: 2,
      },
    });
    expect(errLine).toMatchObject({
      outcome: 'error',
      errorCode: 'CapacityExhausted',
      turnGovDelta: {
        replans: 1,
        resourceSuspensions: 1,
        resourceTimeouts: 0,
        deniedReservations: 1,
        metalOutOfMemory: 1,
        publicationsRefused: 2,
      },
    });
    expect(customLine).toMatchObject({
      outcome: 'ok',
      stateTier: 'persistent',
      statePublicationsRefused: 2,
      stateDiskPublications: 1,
      turnGovDelta: {
        replans: 1,
        resourceSuspensions: 1,
        resourceTimeouts: 0,
        deniedReservations: 1,
        metalOutOfMemory: 1,
        publicationsRefused: 2,
      },
    });
  });

  it('falls back to injected memoryGovernorStatus() and deduplicates it to one read per turn boundary', async () => {
    let phase = 0;
    const makeStatus = (n: number): MemoryGovernorStatus =>
      ({
        deniedReservations: 10 + n,
        counters: {
          replans: 2 + n,
          resourceSuspensions: 1 + n,
          resourceTimeouts: 0,
          metalOutOfMemory: n,
          publicationsRefused: 5 + n * 2,
        },
        dflash2States: {
          diskStatePublications: 3 + n,
          disk: { mode: 'persistent' },
        },
      }) as unknown as MemoryGovernorStatus;

    const injectedStatus = vi.fn(() => makeStatus(phase));

    // 1. Successful qwen3_5 turn: exactly 2 calls total (1 begin + 1 finish) populate stateTier, state deltas, and turnGovDelta.
    const okModel = new TurnTraceModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          phase = 1;
          return makeResult();
        }),
      }),
      deps({
        identity: { modelId: 'Qwen3.5-27B', modelType: 'qwen3_5', contextWindow: 131072 },
        stateTierMode: undefined,
        memoryGovernorStatus: injectedStatus,
      }),
    );
    await okModel.chatSessionStart([]);
    expect(injectedStatus).toHaveBeenCalledTimes(2);
    expect(mockMemoryGovernorCounters).not.toHaveBeenCalled();

    // 2. Failing qwen3_5 turn: exactly 2 calls total (1 begin + 1 recordFailure shared by discardTurn and turnGovDelta).
    injectedStatus.mockClear();
    phase = 1;
    const errModel = new TurnTraceModel(
      makeInner({
        chatSessionStart: vi.fn(async () => {
          phase = 2;
          throw new Error('CapacityExhausted');
        }),
      }),
      deps({
        identity: { modelId: 'Qwen3.5-27B', modelType: 'qwen3_5', contextWindow: 131072 },
        stateTierMode: undefined,
        memoryGovernorStatus: injectedStatus,
      }),
    );
    await expect(errModel.chatSessionStart([])).rejects.toThrow('CapacityExhausted');
    expect(injectedStatus).toHaveBeenCalledTimes(2);
    expect(mockMemoryGovernorCounters).not.toHaveBeenCalled();

    const [okLine, errLine] = readTraceLines(dir);
    expect(okLine).toMatchObject({
      outcome: 'ok',
      stateTier: 'persistent',
      statePublicationsRefused: 2,
      stateDiskPublications: 1,
      statePublicationsRefusedTotal: 7,
      turnGovDelta: {
        replans: 1,
        resourceSuspensions: 1,
        resourceTimeouts: 0,
        deniedReservations: 1,
        metalOutOfMemory: 1,
        publicationsRefused: 2,
      },
    });
    expect(errLine).toMatchObject({
      outcome: 'error',
      errorCode: 'CapacityExhausted',
      turnGovDelta: {
        replans: 1,
        resourceSuspensions: 1,
        resourceTimeouts: 0,
        deniedReservations: 1,
        metalOutOfMemory: 1,
        publicationsRefused: 2,
      },
    });
  });

  it('detects prefixPromptDiverged (none, tools, message + index) in memory without writing prompt content or hashes to disk', async () => {
    const model = new TurnTraceModel(makeInner(), deps());
    const toolA = [{ type: 'function', function: { name: 'read_file', description: 'Read a secret file' } }];
    const toolB = [{ type: 'function', function: { name: 'write_file', description: 'Write a secret file' } }];
    const cfg = (tools?: typeof toolA): TracedChatConfig => ({
      clientSession: '01a274e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
      ...(tools !== undefined ? { tools } : {}),
    });
    const sys: ChatMessage = { role: 'system', content: 'SECRET_SYSTEM_PROMPT_TEXT' };
    const u1: ChatMessage = { role: 'user', content: 'SECRET_USER_1' };
    const a1: ChatMessage = { role: 'assistant', content: 'SECRET_ASSISTANT_1' };
    const u2: ChatMessage = { role: 'user', content: 'SECRET_USER_2' };

    // Turn 1: establishes baseline -> no divergence fields.
    await model.chatSessionStart([sys, u1], cfg(toolA));
    // Turn 2: strictly appends messages with same tools -> 'none'.
    await model.chatSessionStart([sys, u1, a1, u2], cfg(toolA));
    // Turn 3: tool definition changes -> 'tools' (no prefixDivergeMsgIndex).
    await model.chatSessionStart([sys, u1, a1, u2], cfg(toolB));
    // Turn 4: message at index 2 changed -> 'message' + index 2.
    await model.chatSessionStart([sys, u1, { role: 'assistant', content: 'EDITED_ASSISTANT_1' }, u2], cfg(toolB));
    // Turn 5: conversation truncated to fewer messages -> 'message' + index curr.length (2).
    await model.chatSessionStart([sys, u1], cfg(toolB));
    // Turn 6: binary image bytes on message 1 changed -> 'message' + index 1.
    const u1ImgA: ChatMessage = { role: 'user', content: 'SECRET_USER_1', images: [new Uint8Array([1, 2, 3, 4])] };
    const u1ImgB: ChatMessage = { role: 'user', content: 'SECRET_USER_1', images: [new Uint8Array([1, 2, 3, 9])] };
    await model.chatSessionStart([sys, u1ImgA], cfg(toolB));
    await model.chatSessionStart([sys, u1ImgB], cfg(toolB));
    // Turn 8: chatSessionContinue (delta only) must NOT falsely report divergence.
    await model.chatSessionContinue([{ role: 'user', content: 'delta-only' }], cfg(toolB));

    // Separate session testing > MAX_PROMPT_DIVERGE_MESSAGES (512) truncation guard.
    const bigCfg: TracedChatConfig = {
      clientSession: '01b374e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
    };
    const bigPrompt: ChatMessage[] = Array.from({ length: MAX_PROMPT_DIVERGE_MESSAGES + 5 }, (_, i) => ({
      role: i % 2 === 0 ? 'user' : 'assistant',
      content: `m-${i}`,
    }));
    await model.chatSessionStart(bigPrompt, bigCfg);
    // Identical first 512 messages, truncated -> must NOT falsely emit 'none'.
    await model.chatSessionStart([...bigPrompt, { role: 'user', content: 'tail' }], bigCfg);
    // Divergence at index 10 (< 512) IS still detected even when truncated.
    const editedBig = bigPrompt.map((m, i) => (i === 10 ? { ...m, content: 'changed-10' } : m));
    await model.chatSessionStart(editedBig, bigCfg);

    const lines = readTraceLines(dir);
    expect('prefixPromptDiverged' in lines[0]!).toBe(false);
    expect(lines[1]!.prefixPromptDiverged).toBe('none');
    expect('prefixDivergeMsgIndex' in lines[1]!).toBe(false);
    expect(lines[2]!.prefixPromptDiverged).toBe('tools');
    expect('prefixDivergeMsgIndex' in lines[2]!).toBe(false);
    expect(lines[3]).toMatchObject({ prefixPromptDiverged: 'message', prefixDivergeMsgIndex: 2 });
    expect(lines[4]).toMatchObject({ prefixPromptDiverged: 'message', prefixDivergeMsgIndex: 2 });
    expect(lines[5]).toMatchObject({ prefixPromptDiverged: 'message', prefixDivergeMsgIndex: 1 });
    expect(lines[6]).toMatchObject({ prefixPromptDiverged: 'message', prefixDivergeMsgIndex: 1 });
    expect('prefixPromptDiverged' in lines[7]!).toBe(false);

    // Truncated session: turn 2 omits prefixPromptDiverged rather than falsely reporting 'none'; turn 3 catches index 10.
    expect('prefixPromptDiverged' in lines[8]!).toBe(false);
    expect('prefixPromptDiverged' in lines[9]!).toBe(false);
    expect(lines[10]).toMatchObject({ prefixPromptDiverged: 'message', prefixDivergeMsgIndex: 10 });

    const raw = readFileSync(traceFile(dir), 'utf8');
    expect(raw).not.toContain('SECRET_SYSTEM_PROMPT_TEXT');
    expect(raw).not.toContain('SECRET_USER_1');
    expect(raw).not.toContain('EDITED_ASSISTANT_1');
    expect(raw).not.toContain('Read a secret file');
    expect(raw).not.toContain('toolsHash');
    expect(raw).not.toContain('messageHashes');
  });

  it('samples 10 MiB binary media buffers in O(1), detects head/middle/tail divergence, and omits prefixPromptDiverged rather than falsely claiming none', async () => {
    const model = new TurnTraceModel(makeInner(), deps());
    const cfg: TracedChatConfig = {
      clientSession: '01c474e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
    };
    const tenMiB = 10 * 1024 * 1024;
    const baseImg = new Uint8Array(tenMiB);
    baseImg[0] = 0x11;
    baseImg[Math.floor(tenMiB / 2)] = 0x22;
    baseImg[tenMiB - 1] = 0x33;

    const unsampledGapMut = baseImg.slice();
    unsampledGapMut[MEDIA_SAMPLE_BYTES + 100] = 0x99;
    const headMut = baseImg.slice();
    headMut[100] = 0xaa;
    const midMut = baseImg.slice();
    midMut[Math.floor(tenMiB / 2)] = 0xbb;
    const tailMut = baseImg.slice();
    tailMut[tenMiB - 100] = 0xcc;

    const sys: ChatMessage = { role: 'system', content: 'sys' };
    const msgOf = (img: Uint8Array): ChatMessage => ({ role: 'user', content: 'image', images: [img] });

    // Turn 1: baseline with 10 MiB image.
    await model.chatSessionStart([sys, msgOf(baseImg)], cfg);
    // Turn 2: unchanged 10 MiB image + appended messages -> omits prefixPromptDiverged (sampled, inconclusive).
    await model.chatSessionStart(
      [sys, msgOf(baseImg), { role: 'assistant', content: 'ok' }, { role: 'user', content: 'next' }],
      cfg,
    );
    // Turn 3: mutation only in unsampled gap -> still omits prefixPromptDiverged (never falsely 'none').
    await model.chatSessionStart(
      [
        sys,
        msgOf(unsampledGapMut),
        { role: 'assistant', content: 'ok' },
        { role: 'user', content: 'next' },
        { role: 'assistant', content: 'ok2' },
      ],
      cfg,
    );
    // Turn 4: head mutation -> 'message' at index 1.
    await model.chatSessionStart([sys, msgOf(headMut), { role: 'assistant', content: 'ok' }], cfg);
    // Turn 5: middle mutation -> 'message' at index 1.
    await model.chatSessionStart([sys, msgOf(midMut), { role: 'assistant', content: 'ok' }], cfg);
    // Turn 6: tail mutation -> 'message' at index 1.
    await model.chatSessionStart([sys, msgOf(tailMut), { role: 'assistant', content: 'ok' }], cfg);

    // Small media (<= 3 * MEDIA_SAMPLE_BYTES = 12 KiB) is hashed in full and still reports 'none' when identical.
    const smallCfg: TracedChatConfig = {
      clientSession: '01c574e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
    };
    const smallImg = new Uint8Array(MEDIA_SAMPLE_BYTES * 3);
    smallImg[0] = 0x01;
    smallImg[smallImg.byteLength - 1] = 0x02;
    await model.chatSessionStart([sys, msgOf(smallImg)], smallCfg);
    await model.chatSessionStart([sys, msgOf(smallImg), { role: 'assistant', content: 'ok' }], smallCfg);

    const lines = readTraceLines(dir);
    expect('prefixPromptDiverged' in lines[0]!).toBe(false);
    expect('prefixPromptDiverged' in lines[1]!).toBe(false);
    expect('prefixPromptDiverged' in lines[2]!).toBe(false);
    expect(lines[3]).toMatchObject({ prefixPromptDiverged: 'message', prefixDivergeMsgIndex: 1 });
    expect(lines[4]).toMatchObject({ prefixPromptDiverged: 'message', prefixDivergeMsgIndex: 1 });
    expect(lines[5]).toMatchObject({ prefixPromptDiverged: 'message', prefixDivergeMsgIndex: 1 });
    expect('prefixPromptDiverged' in lines[6]!).toBe(false);
    expect(lines[7]!.prefixPromptDiverged).toBe('none');
  });

  it('aborts fingerprinting and omits prefixPromptDiverged when text, tools, or wide JSON objects exceed bounds', async () => {
    const model = new TurnTraceModel(makeInner(), deps());
    const textSession: TracedChatConfig = {
      clientSession: '01d574e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
    };
    const hugeText = 'x'.repeat(MAX_PROMPT_FINGERPRINT_BYTES + 1024);

    // Text exceeding 256 KiB: baseline -> huge -> huge + append must omit prefixPromptDiverged (never falsely 'none').
    await model.chatSessionStart([{ role: 'user', content: 'small' }], textSession);
    await model.chatSessionStart([{ role: 'user', content: hugeText }], textSession);
    await model.chatSessionStart(
      [
        { role: 'user', content: hugeText },
        { role: 'assistant', content: 'reply' },
      ],
      textSession,
    );

    // Tools exceeding 256 KiB: aborts early without walking/serializing entries past the budget and omits prefixPromptDiverged.
    let tailGetterTouched = false;
    const hugeTool = {
      type: 'function',
      function: { name: 'giant_tool', description: 'd'.repeat(MAX_PROMPT_FINGERPRINT_BYTES + 1024) },
    };
    const sentinelTool = {
      type: 'function',
      get function() {
        tailGetterTouched = true;
        return { name: 'never_reached' };
      },
    };
    const toolSession: TracedChatConfig = {
      clientSession: '01e674e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
      tools: [hugeTool, sentinelTool] as unknown as TracedChatConfig['tools'],
    };
    await model.chatSessionStart([{ role: 'user', content: 'hi' }], toolSession);
    await model.chatSessionStart(
      [
        { role: 'user', content: 'hi' },
        { role: 'assistant', content: 'ok' },
      ],
      toolSession,
    );

    // Wide malformed object (> MAX_JSON_OBJECT_KEYS) inside tool.function.parameters.required aborts early and omits prefixPromptDiverged.
    const wideRequired: Record<string, unknown> = {};
    for (let i = 0; i < Math.max(1000, MAX_JSON_OBJECT_KEYS + 100); i++) {
      wideRequired[`k${i}`] = i;
    }
    let wideTailKeyTouched = false;
    Object.defineProperty(wideRequired, 'k_tail', {
      enumerable: true,
      get() {
        wideTailKeyTouched = true;
        return 'never_reached';
      },
    });
    const wideToolSession: TracedChatConfig = {
      clientSession: '01f774e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
      tools: [
        {
          type: 'function',
          function: {
            name: 'wide_tool',
            parameters: { type: 'object', required: wideRequired },
          },
        },
      ] as unknown as TracedChatConfig['tools'],
    };
    await model.chatSessionStart([{ role: 'user', content: 'hi' }], wideToolSession);
    await model.chatSessionStart(
      [
        { role: 'user', content: 'hi' },
        { role: 'assistant', content: 'ok' },
      ],
      wideToolSession,
    );

    // Non-string entry inside `parameters.required` array also aborts immediately without touching the object.
    const wideArrayRequiredSession: TracedChatConfig = {
      clientSession: '01f874e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
      tools: [
        {
          type: 'function',
          function: {
            name: 'wide_array_tool',
            parameters: { type: 'object', required: ['valid', wideRequired] },
          },
        },
      ] as unknown as TracedChatConfig['tools'],
    };
    await model.chatSessionStart([{ role: 'user', content: 'hi' }], wideArrayRequiredSession);
    await model.chatSessionStart(
      [
        { role: 'user', content: 'hi' },
        { role: 'assistant', content: 'ok' },
      ],
      wideArrayRequiredSession,
    );

    expect(tailGetterTouched).toBe(false);
    expect(wideTailKeyTouched).toBe(false);
    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(9);
    for (const line of lines) {
      expect('prefixPromptDiverged' in line).toBe(false);
      expect('prefixDivergeMsgIndex' in line).toBe(false);
    }
  });

  it('fingerprints ToolDefinition parameters (type, required, properties) directly and detects tool schema drift', async () => {
    const model = new TurnTraceModel(makeInner(), deps());
    const baseTool = {
      type: 'function',
      function: {
        name: 'search',
        description: 'Search docs',
        parameters: {
          type: 'object',
          required: ['query'],
          properties: '{"query":{"type":"string"}}',
        },
      },
    };
    const requiredChangedTool = {
      ...baseTool,
      function: {
        ...baseTool.function,
        parameters: {
          ...baseTool.function.parameters,
          required: ['query', 'limit'],
        },
      },
    };
    const propsChangedTool = {
      ...baseTool,
      function: {
        ...baseTool.function,
        parameters: {
          ...baseTool.function.parameters,
          properties: '{"query":{"type":"string"},"limit":{"type":"number"}}',
        },
      },
    };
    const cfg = (tools: TracedChatConfig['tools']): TracedChatConfig => ({
      clientSession: '01f974e0-6d45-731e-902a-5de76c76e72d',
      clientCall: 'turn',
      tools,
    });
    const m0: ChatMessage = { role: 'user', content: 'hi' };
    const m1: ChatMessage = { role: 'assistant', content: 'ok' };
    const m2: ChatMessage = { role: 'user', content: 'next' };

    await model.chatSessionStart([m0], cfg([baseTool]));
    await model.chatSessionStart([m0, m1], cfg([baseTool]));
    await model.chatSessionStart([m0, m1, m2], cfg([requiredChangedTool]));
    await model.chatSessionStart([m0, m1, m2], cfg([propsChangedTool]));

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(4);
    expect('prefixPromptDiverged' in lines[0]!).toBe(false);
    expect(lines[1]!.prefixPromptDiverged).toBe('none');
    expect(lines[2]!.prefixPromptDiverged).toBe('tools');
    expect(lines[3]!.prefixPromptDiverged).toBe('tools');
  });
});

describe('SessionRegistry trace hook', () => {
  let dir: string;
  const savedEnv = process.env.MLX_AGENT_METRICS;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-reg-trace-'));
    delete process.env.MLX_AGENT_METRICS;
  });

  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
    if (savedEnv === undefined) delete process.env.MLX_AGENT_METRICS;
    else process.env.MLX_AGENT_METRICS = savedEnv;
  });

  it('allocates sessions that record through the injected sink, modelName, and procKey', async () => {
    const inner = makeInner();
    const reg = new SessionRegistry({
      model: inner,
      modelName: 'gemma4-26b',
      procKey: '1700000000000-9876',
      traceDeps: {
        trace: new MetricsTrace({ dir, now: () => FIXED_NOW }),
        now: () => FIXED_NOW,
        coldStats: () => coldStats(),
        sidecarStats: () => sidecarStats(),
        watermarks: { cold: {}, sidecar: {} },
      },
    });

    // The registry's session dispatches a turn through the wrapped model.
    const { session } = reg.getOrCreate(null, null);
    await session.send('hello');

    const lines = readTraceLines(dir);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatchObject({
      model: 'gemma4-26b',
      procKey: '1700000000000-9876',
      startTs: FIXED_NOW,
      finishReason: 'stop',
      outputTokens: 7,
      promptTokens: 100,
    });
    // ChatSession assigned a cache owner for the turn — it is the recorded
    // session id.
    expect(typeof lines[0].sessionId).toBe('string');
    expect((lines[0].sessionId as string).length).toBeGreaterThan(0);
  });
});
