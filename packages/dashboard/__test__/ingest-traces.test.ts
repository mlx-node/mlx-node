import {
  appendFileSync,
  chmodSync,
  cpSync,
  mkdirSync,
  mkdtempSync,
  existsSync,
  renameSync,
  rmSync,
  symlinkSync,
  unlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { eq } from 'drizzle-orm';
import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import {
  EXPERT_RESIDENCIES as SERVER_EXPERT_RESIDENCIES,
  RESIDENCY_DELTA_FIELDS as SERVER_RESIDENCY_DELTA_FIELDS,
  TURN_SLOT_REASONS as SERVER_TURN_SLOT_REASONS,
} from '../../server/src/metrics-trace.js';
import { openDashboardDb, type DashboardDb } from '../src/db/open.js';
import { traceFiles, traces } from '../src/db/schema.js';
import { EXPERT_RESIDENCIES, ingestTraces, RESIDENCY_DELTA_FIELDS, SLOT_REASONS } from '../src/ingest/traces.js';

const FIXTURE_TRACES = fileURLToPath(new URL('./fixtures/traces', import.meta.url));
const DAY_MS = 86_400_000;

function traceLine(traceId: string): string {
  return `${JSON.stringify({
    v: 1,
    traceId,
    ts: 1782036002000,
    model: 'qwen3_5',
    durationMs: 100,
    finishReason: 'stop',
    promptTokens: 1,
    cachedTokens: 0,
    outputTokens: 1,
    reasoningTokens: 0,
  })}\n`;
}

let dash: DashboardDb;
let base: string;
let dir: string;

beforeEach(() => {
  dash = openDashboardDb(':memory:');
  base = mkdtempSync(join(tmpdir(), 'dash-traces-'));
  dir = join(base, 'traces');
});

afterEach(() => {
  dash.close();
  rmSync(base, { recursive: true, force: true });
});

describe('ingestTraces', () => {
  it('an index from the previous version is rebuilt; old rows and rows with the native timers both load', async () => {
    mkdirSync(dir, { recursive: true });
    const row = (traceId: string, extra: Record<string, unknown>) =>
      JSON.stringify({
        v: 2,
        traceId,
        ts: Date.now() - 60_000,
        pid: 7,
        model: 'Ornith-35B',
        outcome: 'ok',
        endpoint: 'messages',
        stream: true,
        dispatch: 'start',
        finishReason: 'stop',
        durationMs: 77_700,
        toolCount: 0,
        imageCount: 0,
        concurrency: 1,
        concurrencyPeak: 1,
        ...extra,
      });
    writeFileSync(
      join(dir, '2026-11-13-55843.jsonl'),
      [
        row('old', { ttftMs: 2_600 }),
        row('new', { ttftMs: 2_600, waitMs: 75_070, slotMs: 0, prepareMs: 2_100, pipelinesCreated: 0 }),
        row('cut', {
          outcome: 'cancelled',
          finishReason: 'cancelled',
          failPhase: 'prepare',
          waitMs: 1,
          slotMs: 0,
          prepareMs: 800,
          pipelinesCreated: 4,
          pipelineCreateMs: 9_000.5,
        }),
        row('bad', { outcome: 'cancelled', finishReason: 'cancelled', failPhase: 'warming' }),
      ].join('\n') + '\n',
    );
    const file = join(base, 'index.db');
    const first = openDashboardDb(file);
    await ingestTraces(first, dir);
    first.sqlite.exec('PRAGMA user_version = 11;');
    first.close();

    const rebuilt = openDashboardDb(file);
    try {
      expect(rebuilt.db.select().from(traces).all()).toHaveLength(0);
      await ingestTraces(rebuilt, dir);
      const rows = new Map(
        rebuilt.db
          .select()
          .from(traces)
          .all()
          .map((r) => [r.traceId, r]),
      );
      expect(rows.get('old')).toMatchObject({ waitMs: null, slotMs: null, prepareMs: null, pipelinesCreated: null });
      expect(rows.get('new')).toMatchObject({ waitMs: 75_070, slotMs: 0, prepareMs: 2_100, pipelinesCreated: 0 });
      expect(rows.get('cut')).toMatchObject({
        failPhase: 'prepare',
        prepareMs: 800,
        pipelinesCreated: 4,
        pipelineCreateMs: 9_000.5,
      });
      expect(rows.get('bad')?.failPhase).toBeNull();
    } finally {
      rebuilt.close();
    }
  });

  it('indexes trace records with numeric fields', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    const res = await ingestTraces(dash, dir);
    expect(res.files).toBe(1);
    expect(res.records).toBe(3);
    expect(res.pruned).toBe(0);

    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(3);

    const a = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-aaa')).all()[0];
    expect(a.sessionId).toBe('fix-1');
    expect(a.model).toBe('qwen3_5');
    expect(typeof a.ttftMs).toBe('number');
    expect(a.ttftMs).toBe(120.5);
    expect(a.decodeTps).toBe(95.4);
    expect(a.mtpCycles).toBe(3);
    expect(a.promptTokens).toBe(100);
    expect(a.durationMs).toBe(1234.5);
    expect(a.coldBytesRestored).toBe(2048);
  });

  it('maps every v2 field', async () => {
    mkdirSync(dir, { recursive: true });
    const v2 = {
      v: 2,
      traceId: 'trace-v2',
      ts: 1782036402000,
      pid: 4242,
      sessionId: 'sess-1',
      model: 'claude-haiku-4-5',
      modelId: 'Qwen3.6-35B-A3B-4bit',
      modelType: 'qwen3_5_moe',
      outcome: 'error',
      errorKind: 'finish_error',
      failPhase: 'decode',
      endpoint: 'messages',
      stream: true,
      dispatch: 'continue_tool',
      finishReason: 'error',
      durationMs: 900.5,
      queueMs: 12.25,
      loadWaitMs: 30.5,
      resolveMs: 4000.75,
      preDispatchMs: 4100.5,
      promptTokens: 2000,
      cachedTokens: 1500,
      outputTokens: 64,
      reasoningTokens: 8,
      prefillDoneTokens: 500,
      ctxWindow: 262144,
      ttftMs: 210.5,
      prefillMs: 160.25,
      prefillTokens: 500,
      decodeTps: 71.5,
      mtpCycles: 30,
      mtpMeanAccepted: 2.1,
      mtpMeanDrafts: 1.1,
      mtpMeanDepth: 3,
      mtpAcceptByPos: [0.9, 0.55, 0.2],
      toolCount: 12,
      toolCallCount: 2,
      imageCount: 1,
      concurrency: 2,
      concurrencyPeak: 3,
      memActiveBytes: 20_000_000_000,
      memPeakBytes: 24_000_000_000,
    };
    writeFileSync(join(dir, '2026-07-20-4242.jsonl'), `${JSON.stringify(v2)}\n`);
    await ingestTraces(dash, dir);
    const row = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-v2')).all()[0];
    expect(row).toMatchObject({
      sessionId: 'sess-1',
      ts: 1782036402000,
      pid: 4242,
      model: 'claude-haiku-4-5',
      modelId: 'Qwen3.6-35B-A3B-4bit',
      modelType: 'qwen3_5_moe',
      modelKey: 'Qwen3.6-35B-A3B-4bit',
      outcome: 'error',
      errorKind: 'finish_error',
      failPhase: 'decode',
      endpoint: 'messages',
      stream: 1,
      dispatch: 'continue_tool',
      finishReason: 'error',
      durationMs: 900.5,
      queueMs: 12.25,
      loadWaitMs: 30.5,
      resolveMs: 4000.75,
      preDispatchMs: 4100.5,
      promptTokens: 2000,
      cachedTokens: 1500,
      outputTokens: 64,
      reasoningTokens: 8,
      prefillDoneTokens: 500,
      ctxWindow: 262144,
      ttftMs: 210.5,
      prefillMs: 160.25,
      prefillTokens: 500,
      decodeTps: 71.5,
      mtpCycles: 30,
      mtpMeanAccepted: 2.1,
      mtpMeanDrafts: 1.1,
      mtpMeanDepth: 3,
      mtpAcceptByPos: '[0.9,0.55,0.2]',
      toolCount: 12,
      toolCallCount: 2,
      imageCount: 1,
      concurrency: 2,
      concurrencyPeak: 3,
      memActiveBytes: 20_000_000_000,
      memPeakBytes: 24_000_000_000,
      sourceFile: '2026-07-20-4242.jsonl',
    });
  });

  it('stores the agent session, call kind and turn index of a row, and nothing for a session that is not an id', async () => {
    mkdirSync(dir, { recursive: true });
    const session = '019ad2b3-5c1e-7f00-8a1b-0123456789ab';
    const line = (traceId: string, extra: Record<string, unknown>) =>
      JSON.stringify({ v: 2, traceId, ts: 1782036402000, model: 'm', outcome: 'ok', ...extra });
    writeFileSync(
      join(dir, '2026-11-30-77.jsonl'),
      [
        line('turn', { clientSession: session, clientCall: 'turn', clientTurn: 12 }),
        line('compact', { clientSession: session, clientCall: 'compact', clientTurn: 12 }),
        line('side', { clientSession: session, clientCall: 'side' }),
        line('bad-turn', { clientSession: session, clientCall: 'turn', clientTurn: 1.5 }),
        line('bad-kind', { clientSession: session, clientCall: 'recap' }),
        line('no-kind', { clientSession: session }),
        line('short', { clientSession: 'acp-1', clientCall: 'turn', clientTurn: 1 }),
        line('long', { clientSession: 'a'.repeat(65), clientCall: 'side' }),
        line('path', { clientSession: '../../etc/passwd', clientCall: 'side' }),
        line('old', {}),
      ].join('\n') + '\n',
    );
    await ingestTraces(dash, dir);
    const rows = new Map(
      dash.db
        .select()
        .from(traces)
        .all()
        .map((r) => [r.traceId, [r.clientSession, r.clientCall, r.clientTurn]]),
    );
    expect(Object.fromEntries(rows)).toEqual({
      turn: [session, 'turn', 12],
      compact: [session, 'compact', null],
      side: [session, 'side', null],
      'bad-turn': [session, 'turn', null],
      'bad-kind': [null, null, null],
      'no-kind': [null, null, null],
      short: [null, null, null],
      long: [null, null, null],
      path: [null, null, null],
      old: [null, null, null],
    });
  });

  it('stores the prompt kinds only when all eight are counts that sum to the prompt', async () => {
    mkdirSync(dir, { recursive: true });
    const parts = {
      system: 10,
      tools: 200,
      user: 30,
      thinking: 40,
      text: 50,
      toolCalls: 60,
      toolResults: 70,
      images: 0,
    };
    const line = (traceId: string, extra: Record<string, unknown>) =>
      JSON.stringify({ v: 2, traceId, ts: 1782036402000, model: 'm', outcome: 'ok', promptTokens: 460, ...extra });
    writeFileSync(
      join(dir, '2026-11-30-78.jsonl'),
      [
        line('whole', { promptParts: parts }),
        line('short-sum', { promptParts: { ...parts, user: 29 } }),
        line('missing-kind', { promptParts: { ...parts, images: undefined } }),
        line('negative', { promptParts: { ...parts, images: -1, user: 31 } }),
        line('fraction', { promptParts: { ...parts, images: 0.5, user: 29.5 } }),
        line('no-total', { promptTokens: undefined, promptParts: parts }),
        line('old', {}),
      ].join('\n') + '\n',
    );
    await ingestTraces(dash, dir);
    const rows = new Map(
      dash.db
        .select()
        .from(traces)
        .all()
        .map((r) => [
          r.traceId,
          [
            r.promptSystem,
            r.promptTools,
            r.promptUser,
            r.promptThinking,
            r.promptText,
            r.promptToolCalls,
            r.promptToolResults,
            r.promptImages,
          ],
        ]),
    );
    const none = [null, null, null, null, null, null, null, null];
    expect(Object.fromEntries(rows)).toEqual({
      whole: [10, 200, 30, 40, 50, 60, 70, 0],
      'short-sum': none,
      'missing-kind': none,
      negative: none,
      fraction: none,
      'no-total': none,
      old: none,
    });
  });

  it('fills the prefill window only from a valid measured pair', async () => {
    mkdirSync(dir, { recursive: true });
    const line = (traceId: string, extra: Record<string, unknown>) =>
      JSON.stringify({ v: 2, traceId, ts: 1782036402000, model: 'm', outcome: 'ok', ttftMs: 500, ...extra });
    writeFileSync(
      join(dir, '2026-07-20-2.jsonl'),
      [
        line('measured', { prefillMs: 250, prefillTokens: 400 }),
        line('legacy', { prefillTps: 900 }),
        line('no-tokens', { prefillMs: 250 }),
        line('no-ms', { prefillTokens: 400 }),
        line('zero-ms', { prefillMs: 0, prefillTokens: 400 }),
        line('zero-tokens', { prefillMs: 250, prefillTokens: 0 }),
      ].join('\n') + '\n',
    );
    await ingestTraces(dash, dir);
    const pairs = new Map(
      dash.db
        .select()
        .from(traces)
        .all()
        .map((r) => [r.traceId, [r.prefillMs, r.prefillTokens]]),
    );
    expect(pairs.get('measured')).toEqual([250, 400]);
    for (const id of ['legacy', 'no-tokens', 'no-ms', 'zero-ms', 'zero-tokens']) {
      expect(pairs.get(id)).toEqual([null, null]);
    }
  });

  it('drops unknown enum values and an oversized mtpAcceptByPos', async () => {
    mkdirSync(dir, { recursive: true });
    writeFileSync(
      join(dir, '2026-07-20-1.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 'trace-odd',
        ts: 1782036402000,
        model: 'm',
        outcome: 'ok',
        endpoint: 'chat',
        dispatch: 'resume',
        failPhase: 'later',
        mtpAcceptByPos: Array.from({ length: 17 }, () => 0.5),
      })}\n`,
    );
    await ingestTraces(dash, dir);
    const row = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-odd')).all()[0];
    expect(row.endpoint).toBeNull();
    expect(row.dispatch).toBeNull();
    expect(row.failPhase).toBeNull();
    expect(row.mtpAcceptByPos).toBeNull();
  });

  it('treats a line without outcome as ok', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    await ingestTraces(dash, dir);
    const outcomes = dash.db.select({ outcome: traces.outcome }).from(traces).all();
    expect(outcomes.map((r) => r.outcome)).toEqual(['ok', 'ok', 'ok']);
  });

  it('stores model_key from modelId, then model', async () => {
    mkdirSync(dir, { recursive: true });
    const base = { v: 2, ts: 1782036402000, outcome: 'ok', endpoint: 'other', dispatch: 'start' };
    writeFileSync(
      join(dir, '2026-07-20-2.jsonl'),
      [
        { ...base, traceId: 'with-id', model: 'alias', modelId: 'Checkpoint-A' },
        { ...base, traceId: 'empty-id', model: 'alias', modelId: '' },
        { ...base, traceId: 'model-only', model: 'plain' },
        { ...base, traceId: 'nothing' },
      ]
        .map((rec) => `${JSON.stringify(rec)}\n`)
        .join(''),
    );
    await ingestTraces(dash, dir);
    const keyOf = (id: string): string => dash.db.select().from(traces).where(eq(traces.traceId, id)).all()[0].modelKey;
    expect(keyOf('with-id')).toBe('Checkpoint-A');
    expect(keyOf('empty-id')).toBe('alias');
    expect(keyOf('model-only')).toBe('plain');
    expect(keyOf('nothing')).toBe('unknown');
  });

  /**
   * The ingest mapping is written one line per column, so a field the agent
   * emits and this list forgets is dropped in silence — which is what happened
   * to the `coldSidecar*` counters. `coldSidecarInstalled` is the one that cannot be re-derived from
   * anything else in the row: every `install_*_cold_sidecar` early-return falls
   * through to a full O(prefix) replay that produces CORRECT state, so a
   * regression from "restored and used" to "restored and silently re-derived"
   * leaves `cachedTokens`, `coldHits` and `coldCorruptions` untouched.
   *
   * Every value is DISTINCT, and the two object-scoped supersets
   * (`coldEnqueued` / `coldQueueDrops`) carry values far from their sidecar
   * subsets, so a column wired to its neighbour — or to the block counter that
   * shares its name — cannot round-trip.
   */
  it('stores every cold sidecar counter', async () => {
    mkdirSync(dir, { recursive: true });
    writeFileSync(
      join(dir, '2026-07-27-sidecar.jsonl'),
      `${JSON.stringify({
        v: 1,
        traceId: 'trace-sidecar',
        ts: 1782036502000,
        model: 'qwen3_5',
        durationMs: 100,
        finishReason: 'stop',
        promptTokens: 1,
        cachedTokens: 0,
        outputTokens: 1,
        reasoningTokens: 0,
        // Object-scoped: blocks AND sidecars share this queue, so these are the
        // SUPERSETS of the two sidecar counters below, never their peers.
        coldEnqueued: 90,
        coldQueueDrops: 91,
        coldSidecarCaptureReached: 11,
        coldSidecarChainEmpty: 12,
        coldSidecarBoundarySkips: 13,
        coldSidecarAlreadyPersisted: 14,
        coldSidecarEnqueued: 15,
        coldSidecarQueueDrops: 16,
        coldSidecarInstalled: 17,
      })}\n`,
    );
    await ingestTraces(dash, dir);
    const row = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-sidecar')).all()[0];
    expect(row.coldEnqueued).toBe(90);
    expect(row.coldQueueDrops).toBe(91);
    expect(row.coldSidecarCaptureReached).toBe(11);
    expect(row.coldSidecarChainEmpty).toBe(12);
    expect(row.coldSidecarBoundarySkips).toBe(13);
    expect(row.coldSidecarAlreadyPersisted).toBe(14);
    expect(row.coldSidecarEnqueued).toBe(15);
    expect(row.coldSidecarQueueDrops).toBe(16);
    expect(row.coldSidecarInstalled).toBe(17);
  });

  // A record from a build that predates the sidecar counters must ingest them as
  // NULL, not 0: `MAX(...) = 0` and "never recorded" are different answers, and
  // only NULL keeps them apart.
  it('leaves the cold sidecar counters NULL when a trace record omits them', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    await ingestTraces(dash, dir);
    const row = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-bbb')).all()[0];
    expect(row.coldSidecarCaptureReached).toBeNull();
    expect(row.coldSidecarInstalled).toBeNull();
  });

  // Older JSONL without the newer fields ingests them as NULL, not 0.
  it('leaves queueMs and the v2 fields NULL when a trace record omits them', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    await ingestTraces(dash, dir);
    const row = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-bbb')).all()[0];
    expect(row.queueMs).toBeNull();
    expect(row.ctxWindow).toBeNull();
    expect(row.endpoint).toBeNull();
    expect(row.stream).toBeNull();
  });

  it('is idempotent on duplicate traceId', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    await ingestTraces(dash, dir);
    // F2: the unchanged file is now skipped by its watermark, so the second pass
    // reads/parses nothing — yet the index still holds exactly the 3 rows (no
    // duplicates). The onConflict guard still covers a genuine re-read (see the
    // appended-file test below).
    const second = await ingestTraces(dash, dir);
    expect(second.files).toBe(0);
    expect(second.records).toBe(0);
    expect(dash.db.select().from(traces).all()).toHaveLength(3);
  });

  // F2: a fully-ingested file records a watermark; an unchanged file is skipped
  // on the next rescan (not re-read/re-parsed) so a 30s poll is O(new files).
  it('skips an unchanged file on the second ingest (watermark)', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    const first = await ingestTraces(dash, dir);
    expect(first.files).toBe(1);
    expect(first.records).toBe(3);

    // The watermark for the file was written.
    const wm = dash.db.select().from(traceFiles).all();
    expect(wm).toHaveLength(1);
    expect(wm[0].name).toBe('2026-07-01-99999.jsonl');
    expect(wm[0].lastIngestedSize).toBeGreaterThan(0);

    // Second pass: the file matches its watermark → not read (files === 0), not
    // re-parsed (records === 0), and the row set is unchanged.
    const second = await ingestTraces(dash, dir);
    expect(second.files).toBe(0);
    expect(second.records).toBe(0);
    expect(dash.db.select().from(traces).all()).toHaveLength(3);
  });

  it('appends only the new tail when a file grows', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(3);

    const file = join(dir, '2026-07-01-99999.jsonl');
    appendFileSync(file, traceLine('trace-appended'));
    // Bump mtime forward so the (mtime, size) watermark definitively mismatches.
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);

    const res = await ingestTraces(dash, dir);
    expect(res.files).toBe(1);
    expect(res.records).toBe(1);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-appended')).all()).toHaveLength(1);
    expect(dash.db.select().from(traces).all()).toHaveLength(4);
    const mark = dash.db.select().from(traceFiles).all()[0];
    expect(mark.consumed).toBe(mark.lastIngestedSize);
  });

  it('falls back to replace when the bytes before the offset changed', async () => {
    mkdirSync(dir, { recursive: true });
    const file = join(dir, '2026-07-05-rewritten.jsonl');
    writeFileSync(file, `${traceLine('trace-A')}${traceLine('trace-B')}`);
    await ingestTraces(dash, dir);

    // Grown, but the bytes just before the old offset differ (the id is the last
    // key): an append from the old offset would keep A and B.
    const idLast = (traceId: string): string =>
      `${JSON.stringify({ v: 1, ts: 1782036002000, model: 'qwen3_5', durationMs: 100, finishReason: 'stop', promptTokens: 100, outputTokens: 20, traceId })}\n`;
    const rewritten = `${idLast('trace-X')}${idLast('trace-Y')}${idLast('trace-Z')}`;
    expect(Buffer.byteLength(rewritten)).toBeGreaterThan(Buffer.byteLength(traceLine('trace-A')) * 2);
    writeFileSync(file, rewritten);
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);
    const res = await ingestTraces(dash, dir);
    expect(res.records).toBe(3);
    const ids = dash.db
      .select({ id: traces.traceId })
      .from(traces)
      .all()
      .map((r) => r.id)
      .sort();
    expect(ids).toEqual(['trace-X', 'trace-Y', 'trace-Z']);
  });

  it('leaves a partial last line for the next pass', async () => {
    mkdirSync(dir, { recursive: true });
    const file = join(dir, '2026-07-05-torn.jsonl');
    const whole = traceLine('trace-torn');
    writeFileSync(file, `${traceLine('trace-first')}${whole.slice(0, 20)}`);
    const first = await ingestTraces(dash, dir);
    expect(first.records).toBe(1);
    expect(dash.db.select().from(traceFiles).all()[0].consumed).toBe(Buffer.byteLength(traceLine('trace-first')));

    appendFileSync(file, whole.slice(20));
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);
    const second = await ingestTraces(dash, dir);
    expect(second.records).toBe(1);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-torn')).all()).toHaveLength(1);
    expect(dash.db.select().from(traces).all()).toHaveLength(2);
  });

  // The token history reads every trace ever written, so age alone never removes a file or its rows.
  it('keeps a file older than 30 days and its rows', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    const oldFile = join(dir, '2026-05-01-11111.jsonl');
    writeFileSync(oldFile, traceLine('trace-old'));
    const oldSec = (Date.now() - 60 * DAY_MS) / 1000;
    utimesSync(oldFile, oldSec, oldSec);

    const res = await ingestTraces(dash, dir);
    expect(res.pruned).toBe(0);
    expect(res.files).toBe(2);
    expect(existsSync(oldFile)).toBe(true);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-old')).all()).toHaveLength(1);
    expect(dash.db.select().from(traces).all()).toHaveLength(4);

    // A later pass over the same aged file still keeps it.
    const again = await ingestTraces(dash, dir);
    expect(again.pruned).toBe(0);
    expect(existsSync(oldFile)).toBe(true);
    expect(dash.db.select().from(traces).all()).toHaveLength(4);
  });

  // Finding 8: rows whose source file vanished by other means are reconciled.
  it('reconciles rows when a source file is manually deleted', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(3);

    // Delete the source file out from under the index, then re-ingest.
    unlinkSync(join(dir, '2026-07-01-99999.jsonl'));
    const res = await ingestTraces(dash, dir);
    expect(res.files).toBe(0);
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
  });

  // Finding 6: a `null` JSONL line is valid JSON but not an object. Field access
  // on it throws; that throw must be contained per-line, not abort the whole pass
  // (which would skip every later valid record and the reconciliation forever).
  it('skips a null line and still ingests a following valid trace', async () => {
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, '2026-07-01-nullline.jsonl'), `null\n${traceLine('trace-after-null')}`);

    const res = await ingestTraces(dash, dir);
    expect(res.files).toBe(1);
    expect(res.records).toBe(1);

    const row = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-after-null')).all()[0];
    expect(row).toBeDefined();
    expect(row.traceId).toBe('trace-after-null');
  });

  // Finding 6 (precision): other non-object scalars/arrays are also skipped, and a
  // valid record on the same line-loop still lands — one bad line never wins.
  it('skips scalar and array lines without aborting the file', async () => {
    mkdirSync(dir, { recursive: true });
    writeFileSync(
      join(dir, '2026-07-01-mixed.jsonl'),
      `42\n"a string"\n[1,2,3]\n{"not":"a trace"}\n${traceLine('trace-survivor')}`,
    );

    const res = await ingestTraces(dash, dir);
    expect(res.files).toBe(1);
    expect(res.records).toBe(1);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-survivor')).all()).toHaveLength(1);
  });

  // G3: a changed file is the authoritative snapshot of its own rows. When its
  // records are REPLACED ([A,B] → [C]), re-ingest must leave C only — insert-only
  // ingest would retain the stale A and B.
  it('replaces a changed file rows from the current snapshot ([A,B] → [C])', async () => {
    mkdirSync(dir, { recursive: true });
    const file = join(dir, '2026-07-05-replace.jsonl');
    writeFileSync(file, `${traceLine('trace-A')}${traceLine('trace-B')}`);
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(2);

    // Rewrite the file down to a single, different record; bump mtime forward.
    writeFileSync(file, traceLine('trace-C'));
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);

    await ingestTraces(dash, dir);
    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].traceId).toBe('trace-C');
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-A')).all()).toHaveLength(0);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-B')).all()).toHaveLength(0);
  });

  // G3: rewriting a record in place (a corrected field, same trace_id) must be
  // reflected — the insert-only + onConflictDoNothing path keeps the OLD value.
  it('reflects a corrected field when a record is rewritten in place', async () => {
    mkdirSync(dir, { recursive: true });
    const file = join(dir, '2026-07-05-rewrite.jsonl');
    writeFileSync(
      file,
      `${JSON.stringify({ v: 1, traceId: 'trace-fix', ts: 1782036002000, model: 'qwen3_5', durationMs: 100 })}\n`,
    );
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-fix')).all()[0].durationMs).toBe(100);

    // Rewrite the SAME trace_id with a corrected durationMs; bump mtime.
    writeFileSync(
      file,
      `${JSON.stringify({ v: 1, traceId: 'trace-fix', ts: 1782036002000, model: 'qwen3_5', durationMs: 777 })}\n`,
    );
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);

    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-fix')).all()[0].durationMs).toBe(777);
  });

  it('replaces a two-record file rewritten at the same size that keeps its last record', async () => {
    mkdirSync(dir, { recursive: true });
    const file = join(dir, '2026-07-05-samesize.jsonl');
    const first = (durationMs: number): string =>
      `${JSON.stringify({ v: 1, traceId: 'trace-first', ts: 1782036002000, model: 'qwen3_5', durationMs })}\n`;
    writeFileSync(file, `${first(100)}${traceLine('trace-last')}`);
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-first')).all()[0].durationMs).toBe(100);

    writeFileSync(file, `${first(777)}${traceLine('trace-last')}`);
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);

    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-first')).all()[0].durationMs).toBe(777);
    expect(dash.db.select().from(traces).all()).toHaveLength(2);
  });

  it('replaces a file that shrank into its torn last line', async () => {
    mkdirSync(dir, { recursive: true });
    const file = join(dir, '2026-07-05-shrunk.jsonl');
    const torn = traceLine('trace-torn');
    writeFileSync(file, `${traceLine('trace-A')}${torn.slice(0, 40)}`);
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(1);

    writeFileSync(file, `${traceLine('trace-B')}${torn.slice(0, 20)}`);
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);

    await ingestTraces(dash, dir);
    const ids = dash.db
      .select({ id: traces.traceId })
      .from(traces)
      .all()
      .map((r) => r.id);
    expect(ids).toEqual(['trace-B']);
  });

  // G3: an APPEND ([A] → [A,B]) still ends with both records after the
  // delete-then-reinsert snapshot replace (no rows are lost).
  it('keeps both records when a file is appended ([A] → [A,B])', async () => {
    mkdirSync(dir, { recursive: true });
    const file = join(dir, '2026-07-05-append.jsonl');
    writeFileSync(file, traceLine('trace-A'));
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(1);

    appendFileSync(file, traceLine('trace-B'));
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);

    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(2);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-A')).all()).toHaveLength(1);
    expect(dash.db.select().from(traces).where(eq(traces.traceId, 'trace-B')).all()).toHaveLength(1);
  });

  // F2: the scan must never follow a SYMLINKED trace root. `readdirSync`, `statSync`
  // and `openSync` follow symlinks, so a relocated-metrics symlink pointing at an
  // external dir would index (and reconcile against) the external *.jsonl. The
  // no-follow root guard skips the whole pass (ingests nothing) rather than reaching
  // through the link.
  it('skips a symlinked trace root: nothing is read through the link and the target is untouched', async () => {
    // An external dir OUTSIDE any managed root, holding an old trace file.
    const external = join(base, 'external-target');
    mkdirSync(external, { recursive: true });
    const victim = join(external, '2026-01-01-victim.jsonl');
    writeFileSync(victim, traceLine('trace-victim'));
    const oldSec = (Date.now() - 60 * DAY_MS) / 1000;
    utimesSync(victim, oldSec, oldSec);

    // The trace ROOT is a symlink to that external dir (a user relocating metrics
    // onto another volume via `ln -s`).
    const linkRoot = join(base, 'traces-link');
    symlinkSync(external, linkRoot);

    const res = await ingestTraces(dash, linkRoot);

    // The external file survives untouched and nothing was ingested.
    expect(existsSync(victim)).toBe(true);
    expect(res.pruned).toBe(0);
    expect(res.files).toBe(0);
    expect(res.records).toBe(0);
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
  });

  // Finding #7: a trace_id is globally UNIQUE (independent of source_file). When a
  // trace file is renamed (a.jsonl → b.jsonl), ingesting b cannot insert the trace
  // while a.jsonl still owns the unique row, so the vanished-file reconciliation of
  // a.jsonl must run BEFORE the ingest loop — otherwise a's row is deleted after b
  // was skipped by onConflict, and the trace is lost from every row forever.
  it('re-indexes a trace whose file was renamed (moved), not dropping its row', async () => {
    mkdirSync(dir, { recursive: true });
    const aFile = join(dir, 'a.jsonl');
    writeFileSync(aFile, traceLine('trace-moved'));
    await ingestTraces(dash, dir);
    const before = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-moved')).all();
    expect(before).toHaveLength(1);
    expect(before[0].sourceFile).toBe('a.jsonl');

    // Rename the file on disk; the trace_id inside is unchanged.
    renameSync(aFile, join(dir, 'b.jsonl'));

    await ingestTraces(dash, dir);
    // The moved trace is still indexed — now owned by b.jsonl, not dropped.
    const after = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-moved')).all();
    expect(after).toHaveLength(1);
    expect(after[0].sourceFile).toBe('b.jsonl');
    // No orphaned row left behind under the old name.
    expect(dash.db.select().from(traces).where(eq(traces.sourceFile, 'a.jsonl')).all()).toHaveLength(0);
  });

  // Finding J: deleting the WHOLE trace dir must still reconcile tracked rows,
  // not short-circuit before reconciliation and leave them visible forever.
  it('reconciles all tracked rows when the entire trace dir is deleted', async () => {
    cpSync(FIXTURE_TRACES, dir, { recursive: true });
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(3);

    rmSync(dir, { recursive: true, force: true });
    const res = await ingestTraces(dash, dir);
    expect(res.files).toBe(0);
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
    expect(res.warnings).toEqual([]);
  });

  // chmod 000 is a no-op for root, so the unreadable dir would still list — skip.
  const canTestUnreadable = (process.getuid?.() ?? 0) !== 0;
  (canTestUnreadable ? it : it.skip)('skips the pass when the trace root is unreadable, keeping rows', async () => {
    // A root that exists but cannot be listed (chmod/ACL drift, an external volume
    // returning EACCES, fd exhaustion) is UNKNOWN, not empty. Throwing would abort
    // the whole ingest pass; listing it as empty would let the reconciliation above
    // delete every tracked source file. Warn, skip, touch nothing.
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'a.jsonl'), traceLine('trace-keep'));
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(1);
    expect(dash.db.select().from(traceFiles).all()).toHaveLength(1);

    chmodSync(dir, 0o000);
    try {
      const res = await ingestTraces(dash, dir);
      expect(res.files).toBe(0);
      expect(res.records).toBe(0);
      expect(res.pruned).toBe(0);
      expect(res.warnings.some((w) => w.includes('scan skipped'))).toBe(true);
      expect(dash.db.select().from(traces).all()).toHaveLength(1);
      expect(dash.db.select().from(traceFiles).all()).toHaveLength(1);
    } finally {
      chmodSync(dir, 0o755); // restore so afterEach cleanup can remove it
    }
  });

  // The live-source set decides which tracked rows survive reconciliation, so it
  // must be decided from what an entry IS, not from what it is named. A DIRECTORY
  // named `*.jsonl` judged by suffix alone reads as live: its rows and watermark are
  // kept while the ingest loop fails EISDIR and continues, and because the metrics
  // queries are unwindowed by default that stale telemetry keeps counting in the
  // all-time aggregates for as long as the directory sits there.
  it('reconciles rows when a trace file is replaced by a directory of the same name', async () => {
    mkdirSync(dir, { recursive: true });
    const file = join(dir, 'a.jsonl');
    writeFileSync(file, traceLine('trace-A'));
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(1);
    expect(dash.db.select().from(traceFiles).all()).toHaveLength(1);

    unlinkSync(file);
    mkdirSync(file); // a DIRECTORY now shadows the indexed name

    const res = await ingestTraces(dash, dir);
    expect(res.files).toBe(0);
    expect(res.pruned).toBe(0);
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
    expect(dash.db.select().from(traceFiles).all()).toHaveLength(0);
  });

  // The kind check FOLLOWS symlinks on purpose: a
  // symlinked trace entry ingests today and must keep ingesting: an `lstat().isFile()`
  // check is false for a symlink, so a no-follow fix would silently stop reading it
  // and reconcile its rows away.
  it('ingests a trace entry that is a symlink to a real jsonl file', async () => {
    const external = join(base, 'external');
    mkdirSync(external, { recursive: true });
    const target = join(external, 'real.jsonl');
    writeFileSync(target, traceLine('trace-sym'));

    mkdirSync(dir, { recursive: true });
    symlinkSync(target, join(dir, 'b.jsonl'));

    const res = await ingestTraces(dash, dir);
    expect(res.files).toBe(1);
    expect(res.records).toBe(1);
    const rows = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-sym')).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].sourceFile).toBe('b.jsonl');
    expect(dash.db.select().from(traceFiles).all()).toHaveLength(1);
  });

  // Over-correction guard: excluding non-regular entries must not cost the regular
  // ones sharing the root. Green before and after the kind check by design.
  it('keeps ingesting a regular trace file beside a *.jsonl directory', async () => {
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'good.jsonl'), traceLine('trace-good'));
    mkdirSync(join(dir, 'bogus.jsonl'));

    const res = await ingestTraces(dash, dir);
    expect(res.files).toBe(1);
    expect(res.records).toBe(1);
    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].sourceFile).toBe('good.jsonl');
    expect(
      dash.db
        .select()
        .from(traceFiles)
        .all()
        .map((w) => w.name),
    ).toEqual(['good.jsonl']);
  });

  it('pins dashboard residency allowlists to @mlx-node/server and ingests all residency + extra turn fields', async () => {
    expect([...RESIDENCY_DELTA_FIELDS]).toEqual([...SERVER_RESIDENCY_DELTA_FIELDS]);
    expect([...EXPERT_RESIDENCIES]).toEqual([...SERVER_EXPERT_RESIDENCIES]);

    mkdirSync(dir, { recursive: true });
    const deltas: Record<string, number> = {};
    RESIDENCY_DELTA_FIELDS.forEach((field, idx) => {
      deltas[field] = 100 + idx;
    });
    const extras = {
      statePublicationsRefused: 2,
      stateDiskPublications: 3,
      statePublicationsRefusedTotal: 7,
      mtpProposed: 45,
      mtpAcceptedDrafts: 31,
      mtpVerifyRows: 2.75,
      reasoningClose: 'cycle',
      reasoningCutAt: 4096,
      reasoningCyclePeriod: 12,
      reasoningStrayCloses: 1,
      thinkingBudget: 8192,
      thinkingBudgetFrom: 'request',
      thinkingGuard: true,
      outputCap: 16384,
    };
    const record = {
      v: 2,
      traceId: 'trace-residency',
      ts: 1782036402000,
      pid: 7777,
      model: 'Qwen4-35B-A3B',
      outcome: 'ok',
      expertResidency: 'host-gate',
      expertSlots: 128,
      coldRoot: '/Users/secret/cache',
      freeTextLeak: 'should never be stored',
      ...deltas,
      ...extras,
    };
    const invalid = {
      v: 2,
      traceId: 'trace-residency-invalid',
      ts: 1782036403000,
      pid: 7777,
      model: 'Qwen4-35B-A3B',
      outcome: 'ok',
      expertResidency: 'custom-unlisted',
      expertSlots: -4,
      slotMisses: -1,
      fillMicros: 'not-a-number',
      reasoningClose: 'unknown-close',
      reasoningCyclePeriod: 0,
      thinkingBudgetFrom: 'client',
      thinkingGuard: 'yes',
      mtpProposed: 1.5,
      outputCap: -10,
      coldRoot: '/Users/secret/cache',
    };
    const plain = {
      v: 2,
      traceId: 'trace-plain',
      ts: 1782036404000,
      pid: 7777,
      model: 'qwen3_5',
      outcome: 'ok',
    };
    writeFileSync(
      join(dir, '2026-12-06-7777.jsonl'),
      `${JSON.stringify(record)}\n${JSON.stringify(invalid)}\n${JSON.stringify(plain)}\n`,
    );
    await ingestTraces(dash, dir);

    const good = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-residency')).all()[0];
    expect(good.expertResidency).toBe('host-gate');
    expect(good.expertSlots).toBe(128);
    expect(good.residencyDeltas).not.toBeNull();
    const stored = JSON.parse(good.residencyDeltas!) as Record<string, unknown>;
    expect(stored).toEqual({ ...deltas, ...extras });
    expect(stored).not.toHaveProperty('coldRoot');
    expect(stored).not.toHaveProperty('freeTextLeak');

    const bad = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-residency-invalid')).all()[0];
    expect(bad.expertResidency).toBeNull();
    expect(bad.expertSlots).toBeNull();
    expect(bad.residencyDeltas).toBeNull();

    const nonMoe = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-plain')).all()[0];
    expect(nonMoe.expertResidency).toBeNull();
    expect(nonMoe.expertSlots).toBeNull();
    expect(nonMoe.residencyDeltas).toBeNull();
  });

  it('ingests v18 turn telemetry, turnConfig, and opt-in perf detail while sanitizing invalid inputs', async () => {
    expect([...SLOT_REASONS]).toEqual([...SERVER_TURN_SLOT_REASONS]);
    mkdirSync(dir, { recursive: true });
    const full = {
      v: 2,
      traceId: 'trace-perf-full',
      ts: 1782036500000,
      pid: 8888,
      model: 'Qwen4-35B-A3B',
      outcome: 'error',
      errorKind: 'finish_error',
      errorCode: 'E_METAL_OOM-1.2',
      failPhase: 'decode',
      slotReason: 'prefill_order',
      preflightMs: 11.25,
      serverPrepMs: 27.5,
      nativeFirstTokenMs: 320.5,
      startToFirstTokenMs: 365.25,
      setupMs: 14.25,
      prefillOwnMs: 95.25,
      decodeElapsedMs: 1850.5,
      memCacheBytes: 2_500_000_000,
      perfMetrics: true,
      prevPromptTokens: 139_715,
      prevCachedTokens: 126_240,
      prevTurnGapMs: 4_512.5,
      prefixReuseLostTokens: 78_403,
      turnConfig: {
        kvFormat: 'int8',
        kvQuant: 'symmetric_int8',
        paged: true,
        pagedPrefillChunk: 2048,
        nativePrefillChunk: 4096,
        pagedPrefillEvalInterval: 4,
        pagedDecodeCacheClearInterval: 16,
        maxConcurrent: 4,
        modelVariant: 'Qwen4-35B-A3B:4bit',
        modelFormat: 'mlx',
        enableMtp: true,
        mtpDepth: 3,
        mtpAdaptiveDepth: false,
        reuseCache: true,
        reasoningEffort: 'high',
        temperature: 0.7,
        topP: 0.95,
        topK: 40,
        secretPath: '/Users/alice/private',
      },
      itlMs: {
        samples: 32,
        mean: 18.4,
        p50: 16.0,
        p95: 25.0,
        p99: 42.5,
        max: 612.0,
        stallsOver500Ms: 1,
        topStalls: [{ tokenIndex: 17, ms: 612.0 }],
      },
      ttftPartsMs: { ownPrefill: 120.5, claimWait: 5.2, decode: 18.1, otherPrefill: 2.0 },
      decodeGapCauses: {
        prefillUnit: 1,
        claimWait: 2,
        ssdRead: 3,
        poolRelease: 0,
        replan: 1,
        other: 0,
        prefillMs: 44.5,
      },
      poolGrow: {
        count: 2,
        totalMs: 6.5,
        drainMs: 1.5,
        growMs: 4.0,
        allocMs: 2.25,
        copyMs: 1.0,
        syncMs: 0.5,
        oomRetries: 1,
      },
      profilePhases: [
        { name: 'attn_qkv', totalMs: 88.2, avgUsPerToken: 2756.25, count: 32 },
        { name: 'bad path/name', totalMs: 10, count: 1 },
      ],
      turnMem: {
        physFootprint: 18_000_000_000,
        peakPhysFootprint: 21_000_000_000,
        swapUsed: 128_000_000,
        diskReadBytesDelta: 8_388_608,
        memorystatusLevel: 58,
      },
      turnGovDelta: {
        replans: 1,
        resourceSuspensions: 0,
        resourceTimeouts: 0,
        deniedReservations: 2,
        metalOutOfMemory: 1,
        publicationsRefused: 3,
      },
    };
    const malformed = {
      v: 2,
      traceId: 'trace-perf-bad',
      ts: 1782036501000,
      pid: 8888,
      model: 'Qwen4-35B-A3B',
      outcome: 'error',
      errorCode: 'bad error with spaces / slash',
      slotReason: 'unknown_reason',
      preflightMs: -2,
      serverPrepMs: 'fast',
      nativeFirstTokenMs: Number.NaN,
      startToFirstTokenMs: -0.1,
      setupMs: -5,
      prefillOwnMs: -5,
      decodeElapsedMs: Number.NaN,
      memCacheBytes: -100,
      perfMetrics: 'yes',
      prevPromptTokens: 12.5,
      prevCachedTokens: -1,
      prevTurnGapMs: -5,
      prefixReuseLostTokens: 'lots',
      turnConfig: { kvFormat: 'fp4', modelVariant: '../etc/passwd', temperature: -1 },
      itlMs: { samples: -1 },
      ttftPartsMs: { ownPrefill: 1 },
      decodeGapCauses: { prefillUnit: 1.5 },
      poolGrow: { count: 1.5, totalMs: -1 },
      profilePhases: [{ name: 'has spaces', totalMs: 1, count: 1 }],
      turnMem: { physFootprint: -10 },
      turnGovDelta: { replans: 'one' },
    };
    const legacy = {
      v: 2,
      traceId: 'trace-perf-legacy',
      ts: 1782036502000,
      pid: 8888,
      model: 'Qwen4-35B-A3B',
      outcome: 'ok',
      // Legacy traces lack `prefillOwnMs` and must NOT copy `ttftPartsMs.ownPrefill` into `own_prefill_ms`.
      ttftPartsMs: { ownPrefill: 120.5, claimWait: 5.2, decode: 18.1, otherPrefill: 2.0 },
    };
    writeFileSync(
      join(dir, '2026-12-14-8888.jsonl'),
      `${JSON.stringify(full)}\n${JSON.stringify(malformed)}\n${JSON.stringify(legacy)}\n`,
    );

    await ingestTraces(dash, dir);

    const good = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-perf-full')).all()[0];
    expect(good).toMatchObject({
      errorCode: 'E_METAL_OOM-1.2',
      slotReason: 'prefill_order',
      ownPrefillMs: 95.25,
      preflightMs: 11.25,
      serverPrepMs: 27.5,
      nativeFirstTokenMs: 320.5,
      startToFirstTokenMs: 365.25,
      setupMs: 14.25,
      decodeElapsedMs: 1850.5,
      memCacheBytes: 2_500_000_000,
      perfMetrics: 1,
    });
    expect(JSON.parse(good.turnConfigJson!)).toEqual({
      kvFormat: 'int8',
      kvQuant: 'symmetric_int8',
      paged: true,
      pagedPrefillChunk: 2048,
      nativePrefillChunk: 4096,
      pagedPrefillEvalInterval: 4,
      pagedDecodeCacheClearInterval: 16,
      maxConcurrent: 4,
      modelVariant: 'Qwen4-35B-A3B:4bit',
      modelFormat: 'mlx',
      enableMtp: true,
      mtpDepth: 3,
      mtpAdaptiveDepth: false,
      reuseCache: true,
      reasoningEffort: 'high',
      temperature: 0.7,
      topP: 0.95,
      topK: 40,
    });
    expect(JSON.parse(good.perfDetailJson!)).toEqual({
      itlMs: full.itlMs,
      ttftPartsMs: full.ttftPartsMs,
      decodeGapCauses: full.decodeGapCauses,
      poolGrow: full.poolGrow,
      profilePhases: [{ name: 'attn_qkv', totalMs: 88.2, avgUsPerToken: 2756.25, count: 32 }],
      turnMem: full.turnMem,
      turnGovDelta: full.turnGovDelta,
      prevPromptTokens: 139_715,
      prevCachedTokens: 126_240,
      prevTurnGapMs: 4_512.5,
      prefixReuseLostTokens: 78_403,
    });

    const badRow = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-perf-bad')).all()[0];
    expect(badRow).toMatchObject({
      errorCode: null,
      slotReason: null,
      ownPrefillMs: null,
      preflightMs: null,
      serverPrepMs: null,
      nativeFirstTokenMs: null,
      startToFirstTokenMs: null,
      setupMs: null,
      decodeElapsedMs: null,
      memCacheBytes: null,
      perfMetrics: null,
      turnConfigJson: null,
      perfDetailJson: null,
    });
    const legacyRow = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-perf-legacy')).all()[0];
    expect(legacyRow).toMatchObject({
      errorCode: null,
      slotReason: null,
      ownPrefillMs: null,
      preflightMs: null,
      serverPrepMs: null,
      nativeFirstTokenMs: null,
      startToFirstTokenMs: null,
      setupMs: null,
      decodeElapsedMs: null,
      memCacheBytes: null,
      perfMetrics: null,
      turnConfigJson: null,
    });
    expect(JSON.parse(legacyRow.perfDetailJson!)).toEqual({
      ttftPartsMs: legacy.ttftPartsMs,
    });
  });

  it('ingests always-on v20 trace columns, topStalls offsetMs, and cheap perfDetail when perfMetrics is absent/false', async () => {
    mkdirSync(dir, { recursive: true });
    const alwaysOn = {
      v: 2,
      traceId: 'trace-v20-always-on',
      ts: 1782036605000,
      startTs: 1782036601000,
      firstTokenTs: 1782036601420,
      pid: 4242,
      procKey: '1782036500000-4242',
      model: 'Qwen4-35B-A3B',
      outcome: 'ok',
      prefixMatchSource: 'ssd_state',
      prefixPromptDiverged: 'message',
      prefixDivergeMsgIndex: 3,
      prevPromptTokens: 20_000,
      prevCachedTokens: 18_500,
      prevTurnGapMs: 1_250.5,
      prefixReuseLostTokens: 1_500,
      // No `perfMetrics` field (always-on cheap telemetry without `/perf-metrics on`).
      itlMs: {
        samples: 24,
        mean: 22.4,
        p50: 19.0,
        p95: 48.0,
        p99: 610.0,
        max: 610.0,
        stallsOver500Ms: 1,
        topStalls: [
          { tokenIndex: 10, ms: 610.0, offsetMs: 1245.5 },
          { tokenIndex: 18, ms: 120.0, offsetMs: -5 }, // negative offsetMs stripped, stall kept
          { tokenIndex: 20, ms: 90.0 }, // omitted offsetMs stays absent
        ],
      },
      ttftPartsMs: { ownPrefill: 380, claimWait: 20, decode: 10, otherPrefill: 10 },
      decodeGapCauses: { prefillUnit: 1, claimWait: 0, ssdRead: 2, poolRelease: 0, replan: 0, other: 0, prefillMs: 15 },
      poolGrow: { count: 1, totalMs: 4, drainMs: 1, growMs: 2, allocMs: 1, copyMs: 0.5, syncMs: 0.5, oomRetries: 0 },
      turnMem: { physFootprint: 16_000_000_000, swapUsed: 0 },
      turnGovDelta: {
        replans: 1,
        resourceSuspensions: 0,
        resourceTimeouts: 0,
        deniedReservations: 0,
        metalOutOfMemory: 0,
        publicationsRefused: 0,
      },
    };
    const toolsDiverged = {
      v: 2,
      traceId: 'trace-v20-tools-diverge',
      ts: 1782036610000,
      startTs: 1782036609000,
      firstTokenTs: 1782036609200,
      pid: 4242,
      procKey: '1-2',
      model: 'Qwen4-35B-A3B',
      outcome: 'ok',
      perfMetrics: false,
      prefixMatchSource: 'warm_live',
      prefixPromptDiverged: 'tools',
      // Must be ignored when `prefixPromptDiverged !== 'message'`.
      prefixDivergeMsgIndex: 2,
      itlMs: {
        samples: 8,
        mean: 15,
        p50: 14,
        p95: 20,
        p99: 21,
        max: 21,
        stallsOver500Ms: 0,
        topStalls: [{ tokenIndex: 0, ms: 21, offsetMs: 0 }],
      },
    };
    const invalidFields = {
      v: 2,
      traceId: 'trace-v20-invalid',
      ts: 1782036620000,
      startTs: -1,
      firstTokenTs: 1234.5,
      procKey: '1782036500000-abc',
      model: 'Qwen4-35B-A3B',
      outcome: 'ok',
      prefixMatchSource: 'magic_cache',
      prefixPromptDiverged: 'system',
      prefixDivergeMsgIndex: 1,
    };
    const badProcKeys = [
      { v: 2, traceId: 'trace-pk-short', ts: 1782036621000, procKey: '1-', model: 'm', outcome: 'ok' },
      { v: 2, traceId: 'trace-pk-nodash', ts: 1782036622000, procKey: '12345', model: 'm', outcome: 'ok' },
      { v: 2, traceId: 'trace-pk-twodash', ts: 1782036623000, procKey: '1-2-3', model: 'm', outcome: 'ok' },
      {
        v: 2,
        traceId: 'trace-pk-long',
        ts: 1782036624000,
        procKey: `${'1'.repeat(25)}-${'2'.repeat(25)}`,
        model: 'm',
        outcome: 'ok',
      },
      {
        v: 2,
        traceId: 'trace-diverge-bad-idx',
        ts: 1782036625000,
        model: 'm',
        outcome: 'ok',
        prefixPromptDiverged: 'message',
        prefixDivergeMsgIndex: -3,
      },
    ];
    writeFileSync(
      join(dir, '2026-12-15-4242.jsonl'),
      `${[alwaysOn, toolsDiverged, invalidFields, ...badProcKeys].map((r) => JSON.stringify(r)).join('\n')}\n`,
    );

    await ingestTraces(dash, dir);

    const rowAlways = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-v20-always-on')).all()[0];
    expect(rowAlways).toMatchObject({
      procKey: '1782036500000-4242',
      startTs: 1782036601000,
      firstTokenTs: 1782036601420,
      prefixMatchSource: 'ssd_state',
      prefixPromptDiverged: 'message',
      prefixDivergeMsgIndex: 3,
      perfMetrics: null,
    });
    expect(JSON.parse(rowAlways.perfDetailJson!)).toEqual({
      itlMs: {
        samples: 24,
        mean: 22.4,
        p50: 19.0,
        p95: 48.0,
        p99: 610.0,
        max: 610.0,
        stallsOver500Ms: 1,
        topStalls: [
          { tokenIndex: 10, ms: 610.0, offsetMs: 1245.5 },
          { tokenIndex: 18, ms: 120.0 },
          { tokenIndex: 20, ms: 90.0 },
        ],
      },
      ttftPartsMs: alwaysOn.ttftPartsMs,
      decodeGapCauses: alwaysOn.decodeGapCauses,
      poolGrow: alwaysOn.poolGrow,
      turnMem: alwaysOn.turnMem,
      turnGovDelta: alwaysOn.turnGovDelta,
      prevPromptTokens: 20_000,
      prevCachedTokens: 18_500,
      prevTurnGapMs: 1_250.5,
      prefixReuseLostTokens: 1_500,
    });

    const rowTools = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-v20-tools-diverge')).all()[0];
    expect(rowTools).toMatchObject({
      procKey: '1-2',
      startTs: 1782036609000,
      firstTokenTs: 1782036609200,
      prefixMatchSource: 'warm_live',
      prefixPromptDiverged: 'tools',
      prefixDivergeMsgIndex: null,
      perfMetrics: 0,
    });
    expect(JSON.parse(rowTools.perfDetailJson!)).toEqual({
      itlMs: {
        samples: 8,
        mean: 15,
        p50: 14,
        p95: 20,
        p99: 21,
        max: 21,
        stallsOver500Ms: 0,
        topStalls: [{ tokenIndex: 0, ms: 21, offsetMs: 0 }],
      },
    });

    const rowBad = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-v20-invalid')).all()[0];
    expect(rowBad).toMatchObject({
      procKey: null,
      startTs: null,
      firstTokenTs: null,
      prefixMatchSource: null,
      prefixPromptDiverged: null,
      prefixDivergeMsgIndex: null,
    });

    for (const id of ['trace-pk-short', 'trace-pk-nodash', 'trace-pk-twodash', 'trace-pk-long']) {
      expect(dash.db.select().from(traces).where(eq(traces.traceId, id)).all()[0]?.procKey).toBeNull();
    }
    const rowBadIdx = dash.db.select().from(traces).where(eq(traces.traceId, 'trace-diverge-bad-idx')).all()[0];
    expect(rowBadIdx).toMatchObject({
      prefixPromptDiverged: 'message',
      prefixDivergeMsgIndex: null,
    });
  });

  // A stat FAILURE is not a deletion. A trace root that is readable but not
  // searchable (mode 0600) lists its entries and then gives EACCES on every child;
  // reading an unstattable entry as "not a regular file" would delete its rows and
  // watermark on a fault that says nothing at all about the file — the same
  // wipe-on-fault trap the unreadable-root guard above closes.
  (canTestUnreadable ? it : it.skip)('keeps rows when a trace entry cannot be stat-ed', async () => {
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'a.jsonl'), traceLine('trace-keep'));
    await ingestTraces(dash, dir);
    expect(dash.db.select().from(traces).all()).toHaveLength(1);
    expect(dash.db.select().from(traceFiles).all()).toHaveLength(1);

    chmodSync(dir, 0o600); // readable, NOT searchable: readdir lists, child stat EACCES
    try {
      const res = await ingestTraces(dash, dir);
      expect(res.files).toBe(0);
      expect(res.pruned).toBe(0);
      expect(dash.db.select().from(traces).all()).toHaveLength(1);
      expect(dash.db.select().from(traceFiles).all()).toHaveLength(1);
    } finally {
      chmodSync(dir, 0o755); // restore so afterEach cleanup can remove it
    }
  });
});
