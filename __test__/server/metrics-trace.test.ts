import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import {
  clientSessionId,
  MetricsTrace,
  PREFIX_MATCH_SOURCES,
  PREFIX_PROMPT_DIVERGED,
  procKeyOf,
  RESIDENCY_DELTA_FIELDS,
  type MetricsTraceRecord,
} from '../../packages/server/src/metrics-trace.js';

/** A fixed instant so `<YYYY-MM-DD>` is deterministic (UTC). */
const FIXED_NOW = Date.UTC(2026, 6, 21, 12, 34, 56); // 2026-07-21
const FIXED_DATE = '2026-07-21';

type RecordInput = Omit<MetricsTraceRecord, 'v' | 'pid'>;

function baseRecord(overrides: Partial<RecordInput> = {}): RecordInput {
  return {
    traceId: 'trace-1',
    ts: FIXED_NOW,
    sessionId: 'sess-a',
    model: 'qwen-small',
    outcome: 'ok',
    endpoint: 'messages',
    stream: true,
    dispatch: 'start',
    durationMs: 42,
    finishReason: 'stop',
    promptTokens: 100,
    cachedTokens: 60,
    outputTokens: 7,
    reasoningTokens: 0,
    toolCount: 0,
    imageCount: 0,
    concurrency: 1,
    concurrencyPeak: 1,
    ...overrides,
  };
}

function readLines(file: string): unknown[] {
  return readFileSync(file, 'utf8')
    .split('\n')
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line));
}

describe('MetricsTrace', () => {
  let dir: string;
  const savedEnv = process.env.MLX_AGENT_METRICS;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-metrics-'));
    delete process.env.MLX_AGENT_METRICS;
  });

  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
    if (savedEnv === undefined) delete process.env.MLX_AGENT_METRICS;
    else process.env.MLX_AGENT_METRICS = savedEnv;
  });

  it('is enabled by default and names the file <YYYY-MM-DD>-<pid>.jsonl', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    expect(trace.enabled).toBe(true);
    expect(basename(trace.currentFile())).toBe(`${FIXED_DATE}-${process.pid}.jsonl`);
    expect(trace.currentFile()).toBe(join(dir, `${FIXED_DATE}-${process.pid}.jsonl`));
  });

  it('appends exactly one JSON line per record to the dated file', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(baseRecord({ traceId: 'a' }));
    trace.record(baseRecord({ traceId: 'b' }));

    const lines = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(lines).toHaveLength(2);
    expect(lines.map((l) => l.traceId)).toEqual(['a', 'b']);
    expect(lines[0]).toMatchObject({
      v: 2,
      traceId: 'a',
      model: 'qwen-small',
      finishReason: 'stop',
      promptTokens: 100,
      cachedTokens: 60,
      outputTokens: 7,
      reasoningTokens: 0,
      durationMs: 42,
      sessionId: 'sess-a',
    });
  });

  it('writes a v2 record with every allowlisted field', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(
      baseRecord({
        modelId: 'Qwen3.6-35B-A3B',
        modelType: 'qwen3_5_moe',
        outcome: 'error',
        errorKind: 'exception',
        failPhase: 'decode',
        endpoint: 'responses',
        stream: false,
        dispatch: 'continue_tool',
        finishReason: 'error',
        queueMs: 3,
        loadWaitMs: 4,
        resolveMs: 5,
        preDispatchMs: 12,
        prefillDoneTokens: 40,
        ctxWindow: 262144,
        ttftMs: 125,
        nativeFirstTokenMs: 5350,
        startToFirstTokenMs: 5450,
        prefillMs: 90,
        prefillTokens: 40,
        decodeTps: 47.25,
        mtpCycles: 3,
        mtpMeanAccepted: 1.6,
        mtpMeanDrafts: 0.6,
        mtpMeanDepth: 2,
        mtpProposed: 6,
        mtpAcceptedDrafts: 2,
        mtpVerifyRows: 3,
        mtpAcceptByPos: [0.5, 0.25],
        toolCount: 4,
        toolCallCount: 2,
        imageCount: 1,
        concurrency: 2,
        concurrencyPeak: 3,
        memActiveBytes: 1000,
        memPeakBytes: 2000,
      }),
    );
    const [line] = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect(line).toEqual({
      v: 2,
      traceId: 'trace-1',
      ts: FIXED_NOW,
      pid: process.pid,
      sessionId: 'sess-a',
      model: 'qwen-small',
      modelId: 'Qwen3.6-35B-A3B',
      modelType: 'qwen3_5_moe',
      outcome: 'error',
      errorKind: 'exception',
      failPhase: 'decode',
      endpoint: 'responses',
      stream: false,
      dispatch: 'continue_tool',
      finishReason: 'error',
      durationMs: 42,
      queueMs: 3,
      loadWaitMs: 4,
      resolveMs: 5,
      preDispatchMs: 12,
      promptTokens: 100,
      cachedTokens: 60,
      outputTokens: 7,
      reasoningTokens: 0,
      prefillDoneTokens: 40,
      ctxWindow: 262144,
      ttftMs: 125,
      nativeFirstTokenMs: 5350,
      startToFirstTokenMs: 5450,
      decodeTps: 47.25,
      mtpCycles: 3,
      mtpMeanAccepted: 1.6,
      mtpMeanDrafts: 0.6,
      mtpMeanDepth: 2,
      mtpProposed: 6,
      mtpAcceptedDrafts: 2,
      mtpVerifyRows: 3,
      mtpAcceptByPos: [0.5, 0.25],
      toolCount: 4,
      toolCallCount: 2,
      imageCount: 1,
      concurrency: 2,
      concurrencyPeak: 3,
      memActiveBytes: 1000,
      memPeakBytes: 2000,
    });
  });

  it('drops unknown enum values and unsafe finish reasons', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(baseRecord({ traceId: 'bad-outcome', outcome: 'maybe' as never }));
    trace.record(baseRecord({ traceId: 'bad-endpoint', endpoint: 'chat' as never }));
    trace.record(baseRecord({ traceId: 'bad-dispatch', dispatch: 'resume' as never }));
    trace.record(baseRecord({ traceId: 'unsafe', finishReason: 'Stop: user said "secret"' }));
    trace.record(baseRecord({ traceId: 'long', finishReason: 'a'.repeat(33) }));
    trace.record(
      baseRecord({ traceId: 'ok-kind', errorKind: 'exception', failPhase: 'decode', finishReason: 'tool_calls' }),
    );
    trace.record(
      baseRecord({ traceId: 'bad-kind', outcome: 'error', errorKind: 'oom' as never, failPhase: 'x' as never }),
    );

    const lines = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(lines.map((l) => l.traceId)).toEqual(['unsafe', 'long', 'ok-kind', 'bad-kind']);
    expect(lines[0]!.finishReason).toBe('other');
    expect(lines[1]!.finishReason).toBe('other');
    // errorKind and failPhase belong to failed turns only.
    expect(lines[2]!.finishReason).toBe('tool_calls');
    expect('errorKind' in lines[2]!).toBe(false);
    expect('failPhase' in lines[2]!).toBe(false);
    expect('errorKind' in lines[3]!).toBe(false);
    expect('failPhase' in lines[3]!).toBe(false);
  });

  it('writes the agent session and its call only as an id with a known kind; the turn index on turn calls only', () => {
    const uuid = '019ad2b3-5c1e-7f00-8a1b-0123456789ab';
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const client = (traceId: string, over: Record<string, unknown>) =>
      trace.record(baseRecord({ traceId, ...over } as Partial<RecordInput>));
    client('turn', { clientSession: uuid, clientCall: 'turn', clientTurn: 7 });
    client('compact', { clientSession: uuid, clientCall: 'compact', clientTurn: 7 });
    client('side', { clientSession: uuid, clientCall: 'side' });
    client('bad-turn', { clientSession: uuid, clientCall: 'turn', clientTurn: -1 });
    client('bad-kind', { clientSession: uuid, clientCall: 'recap', clientTurn: 7 });
    client('no-kind', { clientSession: uuid });
    client('short', { clientSession: 'acp-1', clientCall: 'turn', clientTurn: 7 });
    client('long', { clientSession: 'a'.repeat(65), clientCall: 'side' });
    client('path', { clientSession: '../../etc/passwd', clientCall: 'side' });
    client('text', { clientSession: 'fix the parser please', clientCall: 'side' });
    client('number', { clientSession: 12345678, clientCall: 'side' });

    const lines = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(lines.map((l) => [l.traceId, l.clientSession, l.clientCall, l.clientTurn])).toEqual([
      ['turn', uuid, 'turn', 7],
      ['compact', uuid, 'compact', undefined],
      ['side', uuid, 'side', undefined],
      ['bad-turn', uuid, 'turn', undefined],
      ['bad-kind', undefined, undefined, undefined],
      ['no-kind', undefined, undefined, undefined],
      ['short', undefined, undefined, undefined],
      ['long', undefined, undefined, undefined],
      ['path', undefined, undefined, undefined],
      ['text', undefined, undefined, undefined],
      ['number', undefined, undefined, undefined],
    ]);
    const raw = readFileSync(trace.currentFile(), 'utf8');
    expect(raw).not.toContain('passwd');
    expect(raw).not.toContain('parser');
  });

  it('accepts an id of 8 to 64 letters, digits and hyphens, and nothing else', () => {
    for (const good of [
      'abcdefgh',
      'ABCDEFGH',
      '01234567',
      '--------',
      'a'.repeat(64),
      '019ad2b3-5c1e-7f00-8a1b-0123456789ab',
    ]) {
      expect(clientSessionId(good)).toBe(good);
    }
    for (const bad of [
      'abcdefg',
      'a'.repeat(65),
      '',
      'abcd efgh',
      'abcd_efgh',
      'abcd.efgh',
      'abcd/efgh',
      'abcd\\efgh',
      '../abcdef',
      'abcdéfgh',
      'abcd\u0000efgh',
    ]) {
      expect(clientSessionId(bad)).toBeUndefined();
    }
    for (const notText of [undefined, null, 12345678, ['abcdefgh'], { id: 'abcdefgh' }]) {
      expect(clientSessionId(notText)).toBeUndefined();
    }
  });

  it('caps mtpAcceptByPos at 16 rounded rates', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const rates = [0.123456, -0.5, 1.5, Number.NaN, ...Array.from({ length: 20 }, () => 0.5)];
    trace.record(baseRecord({ mtpAcceptByPos: rates }));
    const [line] = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(line!.mtpAcceptByPos).toHaveLength(16);
    expect(line!.mtpAcceptByPos!.slice(0, 4)).toEqual([0.1235, 0, 1, 0.5]);
  });

  it('never writes rootSessionId, rootSessionFile or resident', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record({
      ...baseRecord(),
      rootSessionId: 'root-7',
      rootSessionFile: '/sessions/root-7.jsonl',
      resident: true,
    } as unknown as RecordInput);
    const [line] = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect('rootSessionId' in line).toBe(false);
    expect('rootSessionFile' in line).toBe(false);
    expect('resident' in line).toBe(false);
  });

  it('re-creates the directory and retries once when the append fails', () => {
    const traceDir = join(dir, 'traces');
    const trace = new MetricsTrace({ dir: traceDir, now: () => FIXED_NOW });
    trace.record(baseRecord({ traceId: 'first' }));
    rmSync(traceDir, { recursive: true, force: true });
    expect(existsSync(traceDir)).toBe(false);
    trace.record(baseRecord({ traceId: 'second' }));
    const lines = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(lines.map((l) => l.traceId)).toEqual(['second']);
  });

  it('does not write a zero decodeTps', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(baseRecord({ decodeTps: 0, ttftMs: 0 }));
    const [line] = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect('decodeTps' in line).toBe(false);
    expect(line.ttftMs).toBe(0);
  });

  it('records optional throughput / mtp / cold-tier fields when present', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(
      baseRecord({
        ttftMs: 125,
        prefillMs: 90.5,
        prefillTokens: 40,
        decodeTps: 47.25,
        mtpCycles: 3,
        mtpMeanAccepted: 1.6,
        coldHits: 2,
        coldMisses: 1,
        coldBytesWritten: 4096,
        coldBytesRestored: 8192,
      }),
    );
    const [line] = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(line).toMatchObject({
      ttftMs: 125,
      prefillMs: 90.5,
      prefillTokens: 40,
      decodeTps: 47.25,
      mtpCycles: 3,
      mtpMeanAccepted: 1.6,
      coldHits: 2,
      coldMisses: 1,
      coldBytesWritten: 4096,
      coldBytesRestored: 8192,
    });
  });

  it('writes the three native timers and the pipeline pair, and drops invalid values', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(
      baseRecord({
        traceId: 'timed',
        waitMs: 75_070.25,
        slotMs: 0,
        prepareMs: 4_210.5,
        pipelinesCreated: 3,
        pipelineCreateMs: 812.5,
      }),
    );
    trace.record(
      baseRecord({
        traceId: 'cancelled-in-prepare',
        outcome: 'cancelled',
        failPhase: 'prepare',
        waitMs: 1,
        slotMs: 0,
        prepareMs: 800,
      }),
    );
    trace.record(baseRecord({ traceId: 'cancelled-in-slot', outcome: 'cancelled', failPhase: 'slot' }));
    trace.record(
      baseRecord({
        traceId: 'invalid',
        waitMs: -1,
        slotMs: Number.NaN,
        prepareMs: Number.POSITIVE_INFINITY,
        pipelinesCreated: 1.5,
        pipelineCreateMs: 10,
      }),
    );
    trace.record(baseRecord({ traceId: 'count-only', pipelinesCreated: 2 }));
    const [timed, prepare, slot, invalid, countOnly] = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect(timed).toMatchObject({
      waitMs: 75_070.25,
      slotMs: 0,
      prepareMs: 4_210.5,
      pipelinesCreated: 3,
      pipelineCreateMs: 812.5,
    });
    expect(prepare).toMatchObject({ failPhase: 'prepare', waitMs: 1, slotMs: 0, prepareMs: 800 });
    expect(slot).toMatchObject({ failPhase: 'slot' });
    for (const key of ['waitMs', 'slotMs', 'prepareMs', 'pipelinesCreated', 'pipelineCreateMs']) {
      expect(key in invalid!).toBe(false);
    }
    expect('pipelinesCreated' in countOnly!).toBe(false);
  });

  it('writes the prompt kinds only on an ok turn, as eight counts that sum to the prompt', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const parts = { system: 5, tools: 20, user: 30, thinking: 10, text: 15, toolCalls: 8, toolResults: 12, images: 0 };
    const cases: Array<[string, Partial<RecordInput>]> = [
      ['valid', { promptParts: parts }],
      ['short-sum', { promptParts: { ...parts, user: 29 } }],
      ['fraction', { promptParts: { ...parts, user: 29.5, images: 0.5 } }],
      ['negative', { promptParts: { ...parts, user: 31, images: -1 } }],
      ['no-total', { promptTokens: undefined, promptParts: parts }],
      ['error', { outcome: 'error', errorKind: 'exception', promptParts: parts }],
      ['cancelled', { outcome: 'cancelled', promptParts: parts }],
    ];
    for (const [traceId, fields] of cases) trace.record(baseRecord({ traceId, ...fields }));
    const { images: _dropped, ...missing } = parts;
    trace.record({ ...baseRecord({ traceId: 'missing-kind' }), promptParts: missing } as unknown as RecordInput);
    trace.record({
      ...baseRecord({ traceId: 'extra-key' }),
      promptParts: { ...parts, messages: [{ role: 'user', tokens: 30 }], label: 'free text' },
    } as unknown as RecordInput);
    const lines = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect(lines.map((l) => l.traceId)).toEqual([...cases.map(([id]) => id), 'missing-kind', 'extra-key']);
    expect(lines[0]!.promptParts).toEqual(parts);
    expect(lines.at(-1)!.promptParts).toEqual(parts);
    for (const line of lines.slice(1, -1)) expect('promptParts' in line).toBe(false);
    expect(readFileSync(trace.currentFile(), 'utf8')).not.toContain('free text');
  });

  it('writes the prefill window only as a valid pair on an ok turn', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const cases: Array<[string, Partial<RecordInput>]> = [
      ['valid', { prefillMs: 250, prefillTokens: 400 }],
      ['zero-ms', { prefillMs: 0, prefillTokens: 400 }],
      ['zero-tokens', { prefillMs: 250, prefillTokens: 0 }],
      ['negative', { prefillMs: -1, prefillTokens: 400 }],
      ['nan', { prefillMs: Number.NaN, prefillTokens: 400 }],
      ['infinite', { prefillMs: Number.POSITIVE_INFINITY, prefillTokens: 400 }],
      ['fractional', { prefillMs: 250, prefillTokens: 1.5 }],
      ['no-tokens', { prefillMs: 250 }],
      ['no-ms', { prefillTokens: 400 }],
      ['error', { outcome: 'error', errorKind: 'exception', prefillMs: 250, prefillTokens: 400 }],
      ['cancelled', { outcome: 'cancelled', prefillMs: 250, prefillTokens: 400 }],
    ];
    for (const [traceId, fields] of cases) trace.record(baseRecord({ traceId, ...fields }));
    trace.record({ ...baseRecord({ traceId: 'legacy' }), prefillTps: 900 } as unknown as RecordInput);
    const lines = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect(lines.map((l) => l.traceId)).toEqual([...cases.map(([id]) => id), 'legacy']);
    expect(lines[0]).toMatchObject({ prefillMs: 250, prefillTokens: 400 });
    for (const line of lines.slice(1)) {
      expect('prefillMs' in line).toBe(false);
      expect('prefillTokens' in line).toBe(false);
    }
    for (const line of lines) expect('prefillTps' in line).toBe(false);
  });

  it('allowlists prefillOwnMs when finite and non-negative, dropping malformed values', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const cases: Array<[string, Partial<RecordInput>]> = [
      ['pos', { prefillMs: 400, prefillOwnMs: 120.5, prefillTokens: 800 }],
      ['zero', { prefillOwnMs: 0 }],
      ['cancelled-pos', { outcome: 'cancelled', prefillOwnMs: 88.25 }],
      ['neg', { prefillOwnMs: -1 }],
      ['nan', { prefillOwnMs: Number.NaN }],
      ['inf', { prefillOwnMs: Number.POSITIVE_INFINITY }],
      ['str', { prefillOwnMs: '120' as unknown as number }],
    ];
    for (const [traceId, fields] of cases) trace.record(baseRecord({ traceId, ...fields }));
    const lines = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect(lines.map((l) => l.traceId)).toEqual(cases.map(([id]) => id));
    expect(lines[0]).toMatchObject({ prefillMs: 400, prefillOwnMs: 120.5, prefillTokens: 800 });
    expect(lines[1]!.prefillOwnMs).toBe(0);
    expect(lines[2]!.prefillOwnMs).toBe(88.25);
    for (const line of lines.slice(3)) {
      expect('prefillOwnMs' in line).toBe(false);
    }
  });

  /**
   * `record()` rebuilds the output field by field from an allowlist, so a
   * counter added to the interface and to the delta computation but NOT to the
   * rebuild is silently discarded — a green typecheck and an empty column. Four
   * counters `coldCacheStats()` has always exposed were dropped this way before
   * ever reaching the allowlist.
   */
  it('writes the cold-tier counters and cache identity the allowlist used to drop', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(
      baseRecord({
        coldRoot: '/private/tmp/cache/mlx-paged-v1',
        coldEnabled: true,
        coldEnqueued: 12,
        coldQueueDrops: 3,
        coldEvictions: 5,
        coldCorruptions: 1,
        coldCorruptionsTotal: 9,
        coldQueueDropsTotal: 7,
        // The one cumulative total NOT carried by `COLD_DELTA_FIELDS`: like
        // the two above it is spelled out by hand in the allowlist, which is
        // precisely the shape that gets forgotten. Without it an operator
        // whose cache root is refusing writes has no latch that survives the
        // errored turn the failure most likely lands in.
        coldWriteErrorsTotal: 11,
      }),
    );
    const [line] = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(line).toMatchObject({
      coldRoot: '/private/tmp/cache/mlx-paged-v1',
      coldEnabled: true,
      coldEnqueued: 12,
      coldQueueDrops: 3,
      coldEvictions: 5,
      coldCorruptions: 1,
      coldCorruptionsTotal: 9,
      coldQueueDropsTotal: 7,
      coldWriteErrorsTotal: 11,
    });
  });

  // A cache identity is only meaningful for a tier that was open. An empty root
  // (what the native struct reports while disabled) would create a bucket no
  // dashboard root can ever match, so it must be omitted — while `coldEnabled:
  // false` IS recorded, because "the tier was off" and "we do not know" are
  // different answers the Cache page reports differently.
  // MUTATION: remove the RESIDENCY_DELTA_FIELDS loop of `record()` -> the keys are missing -> red.
  it('writes every residency delta and the expert residency, and drops invalid values', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const deltas: Record<string, number> = {};
    RESIDENCY_DELTA_FIELDS.forEach((key, i) => {
      deltas[key] = i + 1;
    });
    trace.record({ ...baseRecord(), ...deltas, expertResidency: 'store-plan', expertSlots: 412 });
    trace.record({
      ...baseRecord({ traceId: 'trace-2' }),
      routeTries: 'many' as unknown as number,
      routeReplays: -1,
      slotMisses: Number.NaN,
      fillMicros: 2.5,
      expertResidency: 'partial' as unknown as MetricsTraceRecord['expertResidency'],
      expertSlots: 4.5,
    });

    const [full, invalid] = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(full).toMatchObject({ ...deltas, expertResidency: 'store-plan', expertSlots: 412 });
    for (const key of ['routeTries', 'routeReplays', 'slotMisses', 'expertResidency', 'expertSlots']) {
      expect(key in invalid!).toBe(false);
    }
    expect(invalid!.fillMicros).toBe(2.5);
  });

  it('omits an empty coldRoot but still records coldEnabled: false', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(baseRecord({ coldRoot: '', coldEnabled: false }));
    const [line] = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect('coldRoot' in line).toBe(false);
    expect(line.coldEnabled).toBe(false);
  });

  it('records poolGrow regardless of perfMetrics and drops invalid values', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const poolGrow = {
      count: 2,
      totalMs: 3.5,
      drainMs: 1.25,
      growMs: 2.0,
      allocMs: 1.0,
      copyMs: 0.5,
      syncMs: 0.25,
      oomRetries: 1,
    };
    trace.record(baseRecord({ traceId: 'grow-on', perfMetrics: true, poolGrow }));
    trace.record(baseRecord({ traceId: 'grow-off', poolGrow }));
    trace.record(
      baseRecord({
        traceId: 'grow-invalid',
        poolGrow: { ...poolGrow, count: -1 },
      }),
    );
    trace.record(
      baseRecord({
        traceId: 'grow-non-int',
        poolGrow: { ...poolGrow, oomRetries: 1.5 },
      }),
    );
    const [on, off, invalid, nonInt] = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(on!.poolGrow).toEqual(poolGrow);
    expect(off!.poolGrow).toEqual(poolGrow);
    expect('perfMetrics' in off!).toBe(false);
    expect('poolGrow' in invalid!).toBe(false);
    expect('poolGrow' in nonInt!).toBe(false);
  });

  it('writes cheap diagnostics always-on while gating perfMetrics and profilePhases', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const commonDiag: Partial<RecordInput> = {
      procKey: '1700000000000-4242',
      startTs: FIXED_NOW - 100,
      firstTokenTs: FIXED_NOW - 20,
      prefixMatchSource: 'ram_state',
      prefixPromptDiverged: 'message',
      prefixDivergeMsgIndex: 3,
      prevPromptTokens: 200,
      prevCachedTokens: 150,
      prevTurnGapMs: 450,
      prefixReuseLostTokens: 40,
      itlMs: {
        samples: 5,
        mean: 20,
        p50: 18,
        p95: 35,
        p99: 600,
        max: 600,
        stallsOver500Ms: 1,
        topStalls: [
          { tokenIndex: 2, ms: 600, offsetMs: 120.5 },
          { tokenIndex: 4, ms: 510 },
          { tokenIndex: 5, ms: 520, offsetMs: -1 },
        ],
      },
      ttftPartsMs: { ownPrefill: 50, claimWait: 5, decode: 2, otherPrefill: 3 },
      decodeGapCauses: {
        prefillUnit: 1,
        claimWait: 0,
        ssdRead: 0,
        poolRelease: 0,
        replan: 0,
        other: 0,
        prefillMs: 600,
      },
      turnMem: { physFootprint: 4_000_000_000, peakPhysFootprint: 4_500_000_000, diskReadBytesDelta: 1024 },
      turnGovDelta: {
        replans: 1,
        resourceSuspensions: 0,
        resourceTimeouts: 0,
        deniedReservations: 0,
        metalOutOfMemory: 0,
        publicationsRefused: 2,
      },
      profilePhases: [{ name: 'forward', totalMs: 100, avgUsPerToken: 20_000, count: 5 }],
    };

    trace.record(baseRecord({ traceId: 'always-on', ...commonDiag }));
    trace.record(baseRecord({ traceId: 'perf-on', perfMetrics: true, ...commonDiag }));

    const [off, on] = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect('perfMetrics' in off!).toBe(false);
    expect('profilePhases' in off!).toBe(false);
    expect(off).toMatchObject({
      procKey: '1700000000000-4242',
      startTs: FIXED_NOW - 100,
      firstTokenTs: FIXED_NOW - 20,
      prefixMatchSource: 'ram_state',
      prefixPromptDiverged: 'message',
      prefixDivergeMsgIndex: 3,
      prevPromptTokens: 200,
      prevCachedTokens: 150,
      prevTurnGapMs: 450,
      prefixReuseLostTokens: 40,
      itlMs: {
        samples: 5,
        mean: 20,
        p50: 18,
        p95: 35,
        p99: 600,
        max: 600,
        stallsOver500Ms: 1,
        topStalls: [
          { tokenIndex: 2, ms: 600, offsetMs: 120.5 },
          { tokenIndex: 4, ms: 510 },
          { tokenIndex: 5, ms: 520 },
        ],
      },
      ttftPartsMs: commonDiag.ttftPartsMs,
      decodeGapCauses: commonDiag.decodeGapCauses,
      turnMem: commonDiag.turnMem,
      turnGovDelta: commonDiag.turnGovDelta,
    });
    expect('offsetMs' in off!.itlMs!.topStalls![1]!).toBe(false);
    expect('offsetMs' in off!.itlMs!.topStalls![2]!).toBe(false);

    expect(on!.perfMetrics).toBe(true);
    expect(on!.profilePhases).toEqual(commonDiag.profilePhases);
  });

  it('validates procKey, startTs, firstTokenTs, prefixMatchSource, and prefixPromptDiverged/prefixDivergeMsgIndex', () => {
    for (const good of ['1-2', '1700000000000-12345', `${'1'.repeat(24)}-${'9'.repeat(23)}`]) {
      expect(procKeyOf(good)).toBe(good);
    }
    for (const bad of [
      '',
      '-',
      '1-',
      '-1',
      '12345',
      '1-2-3',
      '1a-2',
      '1-2b',
      '123-456 ',
      '../1-2',
      `${'1'.repeat(24)}-${'9'.repeat(24)}`,
      12345,
      null,
      undefined,
    ]) {
      expect(procKeyOf(bad)).toBeUndefined();
    }

    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    for (const source of PREFIX_MATCH_SOURCES) {
      trace.record(baseRecord({ traceId: `src-${source}`, prefixMatchSource: source }));
    }
    for (const diverged of PREFIX_PROMPT_DIVERGED) {
      trace.record(
        baseRecord({
          traceId: `div-${diverged}`,
          prefixPromptDiverged: diverged,
          prefixDivergeMsgIndex: 2,
        }),
      );
    }
    trace.record(
      baseRecord({
        traceId: 'invalid-fields',
        procKey: 'not-a-key',
        startTs: -1,
        firstTokenTs: 12.5,
        prefixMatchSource: 'disk' as never,
        prefixPromptDiverged: 'system' as never,
        prefixDivergeMsgIndex: 0,
      }),
    );
    trace.record(
      baseRecord({
        traceId: 'bad-diverge-index',
        prefixPromptDiverged: 'message',
        prefixDivergeMsgIndex: -3,
      }),
    );
    trace.record(
      baseRecord({
        traceId: 'orphan-diverge-index',
        prefixDivergeMsgIndex: 1,
      }),
    );

    const lines = readLines(trace.currentFile()) as MetricsTraceRecord[];
    expect(lines.slice(0, PREFIX_MATCH_SOURCES.length).map((l) => l.prefixMatchSource)).toEqual([
      ...PREFIX_MATCH_SOURCES,
    ]);
    const divLines = lines.slice(PREFIX_MATCH_SOURCES.length, PREFIX_MATCH_SOURCES.length + 3);
    expect(divLines[0]).toMatchObject({ traceId: 'div-none', prefixPromptDiverged: 'none' });
    expect('prefixDivergeMsgIndex' in divLines[0]!).toBe(false);
    expect(divLines[1]).toMatchObject({ traceId: 'div-tools', prefixPromptDiverged: 'tools' });
    expect('prefixDivergeMsgIndex' in divLines[1]!).toBe(false);
    expect(divLines[2]).toMatchObject({
      traceId: 'div-message',
      prefixPromptDiverged: 'message',
      prefixDivergeMsgIndex: 2,
    });

    const [invalid, badIdx, orphan] = lines.slice(-3);
    for (const key of [
      'procKey',
      'startTs',
      'firstTokenTs',
      'prefixMatchSource',
      'prefixPromptDiverged',
      'prefixDivergeMsgIndex',
    ]) {
      expect(key in invalid!).toBe(false);
    }
    expect(badIdx!.prefixPromptDiverged).toBe('message');
    expect('prefixDivergeMsgIndex' in badIdx!).toBe(false);
    expect('prefixDivergeMsgIndex' in orphan!).toBe(false);
  });

  it('writes state publication governor counters and drops invalid values', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(
      baseRecord({
        traceId: 'gov-valid',
        stateTier: 'persistent',
        statePublicationsRefused: 2,
        stateDiskPublications: 5,
        statePublicationsRefusedTotal: 9,
      }),
    );
    trace.record(
      baseRecord({
        traceId: 'gov-zero',
        statePublicationsRefused: 0,
        stateDiskPublications: 0,
        statePublicationsRefusedTotal: 0,
      }),
    );
    trace.record(
      baseRecord({
        traceId: 'gov-invalid',
        statePublicationsRefused: -1,
        stateDiskPublications: 1.5,
        statePublicationsRefusedTotal: Number.NaN,
      }),
    );
    const [valid, zero, invalid] = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect(valid).toMatchObject({
      stateTier: 'persistent',
      statePublicationsRefused: 2,
      stateDiskPublications: 5,
      statePublicationsRefusedTotal: 9,
    });
    expect(zero).toMatchObject({
      statePublicationsRefused: 0,
      stateDiskPublications: 0,
      statePublicationsRefusedTotal: 0,
    });
    for (const key of ['statePublicationsRefused', 'stateDiskPublications', 'statePublicationsRefusedTotal']) {
      expect(key in invalid!).toBe(false);
    }
  });

  it('omits absent optional fields rather than writing null', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    trace.record(baseRecord({ sessionId: undefined }));
    const [line] = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect('ttftMs' in line).toBe(false);
    expect('coldHits' in line).toBe(false);
    expect('sessionId' in line).toBe(false);
  });

  it('only writes allowlisted fields — free text passed by a caller never reaches disk', () => {
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    // A caller (or a future refactor) may hand extra props; they must be dropped.
    trace.record({
      ...baseRecord(),
      text: 'the model said something secret',
      content: [{ type: 'text', text: 'do not persist me' }],
      prompt: 'raw user prompt',
    } as unknown as RecordInput);

    const [line] = readLines(trace.currentFile()) as Record<string, unknown>[];
    expect('text' in line).toBe(false);
    expect('content' in line).toBe(false);
    expect('prompt' in line).toBe(false);
    // The legitimate telemetry still landed.
    expect(line.traceId).toBe('trace-1');
  });

  it('is disabled by MLX_AGENT_METRICS=0/false/off and writes nothing', () => {
    for (const value of ['0', 'false', 'off', 'OFF', 'False']) {
      process.env.MLX_AGENT_METRICS = value;
      const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
      expect(trace.enabled, `value=${value}`).toBe(false);
      trace.record(baseRecord());
      expect(() => readFileSync(trace.currentFile(), 'utf8'), `value=${value}`).toThrow();
    }
  });

  it('stays enabled for other MLX_AGENT_METRICS values (e.g. "1")', () => {
    process.env.MLX_AGENT_METRICS = '1';
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    expect(trace.enabled).toBe(true);
  });

  it('swallows fs errors instead of throwing (dir is actually a file)', () => {
    const filePath = join(dir, 'not-a-dir');
    writeFileSync(filePath, 'i am a file');
    const trace = new MetricsTrace({ dir: filePath, now: () => FIXED_NOW });
    expect(() => trace.record(baseRecord())).not.toThrow();
  });
});
