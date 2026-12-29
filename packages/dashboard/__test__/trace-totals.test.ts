import { createHash } from 'node:crypto';
import { appendFileSync, mkdirSync, mkdtempSync, readdirSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { ApiRequest, WorkerApiContext } from '../src/api/context.js';
import { dispatchWorker } from '../src/api/dispatch.js';
import type { ApiResponse } from '../src/api/errors.js';
import { handleCacheGet } from '../src/api/handlers/cache.js';
import {
  handleMetricsDistributions,
  handleMetricsModels,
  handleMetricsSpeculative,
  handleMetricsSummary,
  handleMetricsTimeseries,
  handleMetricsTurns,
} from '../src/api/handlers/metrics.js';
import { handleTokenActivity } from '../src/api/handlers/token-activity.js';
import { localDayText, tokenActivity } from '../src/api/token-activity-rules.js';
import { openDashboardDb, type DashboardDb } from '../src/db/open.js';
import { traces } from '../src/db/schema.js';
import { ingestTraces } from '../src/ingest/traces.js';
import { Bins, BinLog, BIN_METRICS, HISTOGRAM_EDGES } from '../src/trace-totals/bins.js';
import { TotalsFill } from '../src/trace-totals/fill.js';
import { FILLING } from '../src/trace-totals/reason.js';
import {
  foldedId,
  foldTraces,
  pendingRows,
  prepareTraceTotals,
  REVISION,
  TOTALS_VERSION,
} from '../src/trace-totals/store.js';
import {
  rawCacheNumbers,
  rawMetricsDistributions,
  rawMetricsModels,
  rawMetricsSpeculative,
  rawMetricsSummary,
  rawMetricsTimeseries,
  rawTokenDays,
} from './helpers/raw-metrics.js';

const MINUTE = 60_000;
const HOUR = 3_600_000;
const DAY = 86_400_000;

type TraceRow = typeof traces.$inferInsert;

function random(seed: number): () => number {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0;
    return state / 2 ** 32;
  };
}

const STATE_ROOTS = ['a', 'b'].map((digit) => digit.repeat(32));

/** Rows with every mix of missing, zero and real values, spread over `[from, from + spanMs)`. */
function syntheticRows(count: number, from: number, spanMs: number, home: string, seed = 7): TraceRow[] {
  const next = random(seed);
  const pick = <T>(...values: T[]): T => values[Math.floor(next() * values.length)];
  /** A missing value, a zero, or a skewed positive one in steps of 1/1024: the last bit of `Math.exp` depends on the CPU. */
  const real = (scale: number): number | null => {
    const kind = next();
    return kind < 0.15 ? null : kind < 0.3 ? 0 : Math.round(scale * Math.exp(3 * next() - 1.5) * 1024) / 1024;
  };
  const whole = (scale: number): number | null => {
    const value = real(scale);
    return value === null ? null : Math.round(value);
  };
  const roots = [join(home, 'cold'), ...STATE_ROOTS.map((name) => join(home, 'prefix', name)), '/elsewhere', null];
  return Array.from({ length: count }, (_, i): TraceRow => {
    const outcome = pick('ok', 'ok', 'ok', 'ok', 'error', 'cancelled');
    const model = pick('alpha', 'beta', 'gamma', 'delta-only-errors');
    const mtp = next() < 0.4;
    return {
      traceId: `t${String(i)}-${String(seed)}`,
      ts: Math.floor(from + next() * spanMs),
      model: pick(model, 'alias', null),
      modelId: pick(model, null),
      modelType: pick('type-a', 'type-b', null),
      modelKey: model,
      outcome: model === 'delta-only-errors' ? 'error' : outcome,
      errorKind: pick('finish_error', 'exception', null),
      failPhase: pick('queued', 'decode', null),
      finishReason: pick('stop', 'tool_use', 'odd|reason', null),
      endpoint: pick('messages', 'responses', null),
      stream: pick(0, 1, null),
      dispatch: pick('start', 'continue', null),
      ttftMs: real(400),
      prefillMs: real(300),
      ownPrefillMs: real(250),
      prefillTokens: whole(900),
      decodeTps: real(60),
      mtpCycles: mtp ? whole(40) : null,
      mtpMeanAccepted: mtp ? real(2) : null,
      mtpMeanDrafts: mtp ? real(3) : null,
      mtpMeanDepth: mtp ? real(4) : null,
      mtpAcceptByPos: mtp ? pick('[0.9,0.5,0.25]', '[0.8]', '[]', 'broken', null) : null,
      durationMs: real(3000),
      queueMs: real(20),
      loadWaitMs: real(10),
      resolveMs: real(5),
      preDispatchMs: real(40),
      waitMs: real(30),
      slotMs: real(30),
      prepareMs: real(15),
      promptTokens: whole(9000),
      cachedTokens: whole(5000),
      outputTokens: whole(150),
      reasoningTokens: whole(60),
      ctxWindow: pick(0, 32_768, 262_144, null),
      concurrencyPeak: pick(1, 2, 5, null),
      coldHits: whole(40),
      coldMisses: whole(40),
      coldBytesWritten: whole(4000),
      coldBytesRestored: whole(4000),
      coldRoot: pick(...roots),
      coldEnabled: pick(0, 1, null),
      stateTier: pick('persistent', 'temp', 'off', null),
      coldEnqueued: whole(4),
      coldQueueDrops: whole(2),
      coldEvictions: whole(2),
      coldCorruptions: whole(2),
      coldCorruptionsTotal: whole(9),
      coldQueueDropsTotal: whole(9),
      coldWriteErrors: whole(2),
      coldWriteErrorsTotal: whole(9),
      coldRestoreDeclines: whole(3),
      coldSidecarCaptureReached: whole(3),
      coldSidecarChainEmpty: whole(3),
      coldSidecarBoundarySkips: whole(3),
      coldSidecarAlreadyPersisted: whole(3),
      coldSidecarEnqueued: whole(3),
      coldSidecarQueueDrops: whole(3),
      coldSidecarInstalled: whole(3),
      sourceFile: pick('one.jsonl', 'two.jsonl', 'three.jsonl', null),
    };
  });
}

function insert(dash: DashboardDb, rows: TraceRow[]): void {
  dash.sqlite.exec('BEGIN');
  for (const row of rows) dash.db.insert(traces).values(row).run();
  dash.sqlite.exec('COMMIT');
}

function foldAll(dash: DashboardDb): void {
  while (foldTraces(dash.sqlite, 500) > 0) {
    // Goes on.
  }
}

/**
 * The same numbers: whole ones exactly, sums of floats within 1e-9, percentiles within 1 %. `scale` is the largest
 * number near a small difference of large sums (`otherWallMs`).
 */
function expectSame(actual: unknown, expected: unknown, path: string, scale = 0): void {
  // `expect` only on a difference: it is slow, and a scope has thousands of numbers.
  if (typeof expected === 'number' && typeof actual === 'number') {
    const percentile = path.endsWith('.p05') || path.endsWith('.p50') || path.endsWith('.p95');
    const allowed = percentile
      ? 0.01 * Math.abs(expected)
      : Number.isInteger(expected) && scale === 0
        ? 0
        : 1e-9 * Math.max(Math.abs(expected), scale);
    if (!(Math.abs(actual - expected) <= allowed)) expect(actual, path).toBe(expected);
    return;
  }
  if (typeof expected !== 'object' || expected === null || typeof actual !== 'object' || actual === null) {
    if (actual !== expected) expect(actual, path).toEqual(expected);
    return;
  }
  const [keys, wanted] = [Object.keys(actual).sort(), Object.keys(expected).sort()];
  if (keys.join() !== wanted.join()) expect(keys, path).toEqual(wanted);
  const total = (expected as { totalWallMs?: number }).totalWallMs ?? 0;
  for (const [key, value] of Object.entries(expected)) {
    const near = key.endsWith('Ms') || key === 'rate' || key === 'ms' ? Math.max(total, 1e-3) : 0;
    expectSame((actual as Record<string, unknown>)[key], value, `${path}.${key}`, near);
  }
}

/** Lists that SQL orders by turns only: equal counts have no order. */
function ordered<T extends object>(body: T, keys: readonly string[]): T {
  const copy: Record<string, unknown> = Object.fromEntries(Object.entries(body));
  for (const key of keys) {
    const list = copy[key] as Array<{ turns: number }>;
    expect(list.map((item) => item.turns)).toEqual(list.map((item) => item.turns).sort((a, b) => b - a));
    const text = (item: object): string => JSON.stringify(Object.entries(item).sort(([a], [b]) => (a < b ? -1 : 1)));
    copy[key] = [...list].sort((a, b) => (text(a) < text(b) ? -1 : 1));
  }
  return copy as T;
}

let base: string;
let home: string;
let dash: DashboardDb;
const savedZone = process.env.TZ;

beforeEach(() => {
  base = realpathSync(mkdtempSync(join(tmpdir(), 'trace-totals-')));
  home = join(base, 'caches');
  for (const folder of ['cold', ...STATE_ROOTS.map((name) => join('prefix', name))]) {
    mkdirSync(join(home, folder), { recursive: true });
  }
  dash = openDashboardDb(':memory:');
});

afterEach(() => {
  dash.close();
  rmSync(base, { recursive: true, force: true });
  if (savedZone === undefined) delete process.env.TZ;
  else process.env.TZ = savedZone;
});

function contextOf(db: DashboardDb): WorkerApiContext {
  return {
    dash: db,
    cacheRoot: join(home, 'cold'),
    prefixCacheRoot: join(home, 'prefix'),
    runtimeDir: join(home, 'runtime'),
  } as unknown as WorkerApiContext;
}

function request(params: Record<string, string | number | null>): ApiRequest {
  const query = new URLSearchParams();
  for (const [name, value] of Object.entries(params)) if (value !== null) query.set(name, String(value));
  return { query } as unknown as ApiRequest;
}

interface Scope {
  from: number | null;
  to: number | null;
  model: string | null;
}

type RawHandler = (sqlite: DatabaseSync, req: ApiRequest) => object;

/**
 * Every handler over one scope, against a scan of the rows. `scans` keeps the scans for a caller that asks again over
 * the same rows.
 */
function expectScope(db: DashboardDb, scope: Scope, name: string, scans = new Map<string, object>()): void {
  const ctx = contextOf(db);
  const { sqlite } = db;
  const scan = (raw: RawHandler, req: ApiRequest): object => {
    const key = `${raw.name} ${req.query.toString()}`;
    const answer = scans.get(key) ?? raw(sqlite, req);
    scans.set(key, answer);
    return answer;
  };
  expect(sqlite.prepare('SELECT id FROM trace_failures ORDER BY id').all(), `${name} failures`).toEqual(
    sqlite.prepare(`SELECT id FROM traces WHERE id <= ? AND outcome <> 'ok' ORDER BY id`).all(foldedId(sqlite)),
  );
  const params = { ...scope };
  const lists = ['finishReasons', 'failures', 'endpoints', 'dispatches'];
  expectSame(
    ordered(handleMetricsSummary(ctx, request(params)), lists),
    ordered(scan(rawMetricsSummary, request(params)), lists),
    `${name} summary`,
  );
  const short = scope.from !== null && scope.to !== null && scope.to - scope.from < 2000 * 5 * MINUTE;
  for (const bucket of short ? ['5m', 'hour', 'day'] : ['hour', 'day']) {
    for (const groupBy of ['model', 'none']) {
      const series = request({ ...params, bucket, groupBy });
      expectSame(
        handleMetricsTimeseries(ctx, series),
        scan(rawMetricsTimeseries, series),
        `${name} timeseries ${bucket} ${groupBy}`,
      );
    }
    const speculative = request({ ...params, bucket });
    expectSame(
      handleMetricsSpeculative(ctx, speculative),
      scan(rawMetricsSpeculative, speculative),
      `${name} speculative ${bucket}`,
    );
  }
  for (const groupBy of ['model', 'none']) {
    const split = request({ ...params, groupBy });
    // Histograms are exact: no tolerance.
    expect(handleMetricsDistributions(ctx, split), `${name} distributions`).toEqual(
      scan(rawMetricsDistributions, split),
    );
  }
  for (const outcome of [null, 'ok', 'error', 'cancelled']) {
    const where = [
      'ts >= ? AND ts <= ?',
      ...(scope.model === null ? [] : [`model_key = '${scope.model}'`]),
      ...(outcome === null ? [] : [`outcome = '${outcome}'`]),
    ];
    const counted = sqlite
      .prepare(`SELECT COUNT(*) AS n FROM traces WHERE ${where.join(' AND ')}`)
      .get(scope.from ?? 0, scope.to ?? 1e15);
    expect(handleMetricsTurns(ctx, request({ ...params, outcome, limit: 1 })).total, `${name} turns`).toBe(counted?.n);
    if (outcome !== 'error' && outcome !== 'cancelled') continue;
    const listed = sqlite
      .prepare(`SELECT trace_id FROM traces WHERE ${where.join(' AND ')} ORDER BY ts DESC, trace_id DESC`)
      .all(scope.from ?? 0, scope.to ?? 1e15);
    const paged = pagesOf(db, { ...params, outcome }, 25);
    expect(paged.flat(), `${name} ${outcome} list`).toEqual(listed.map((row) => row.trace_id));
    expect(paged.length, `${name} ${outcome} pages`).toBe(Math.max(1, Math.ceil(listed.length / 25)));
  }
}

/** The trace ids of the turns list, page by page through its cursor. */
function pagesOf(db: DashboardDb, params: Record<string, string | number | null>, limit: number): string[][] {
  const pages: string[][] = [];
  let next: { beforeTs: number; beforeTraceId: string } | null = null;
  do {
    const page = handleMetricsTurns(contextOf(db), request({ ...params, limit, ...next }));
    pages.push(page.rows.map((row) => row.traceId));
    next = page.next;
  } while (next !== null);
  return pages;
}

/** The handlers without a range. */
function expectHistory(db: DashboardDb, name: string): void {
  const ctx = contextOf(db);
  expectSame(handleMetricsModels(ctx), rawMetricsModels(db.sqlite), `${name} models`);
  expectSame(
    handleTokenActivity(ctx),
    tokenActivity(rawTokenDays(db.sqlite), localDayText(Date.now())),
    `${name} token activity`,
  );
}

function expectCache(db: DashboardDb, name: string): void {
  const now = new Date();
  const since = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 29).getTime();
  const roots = STATE_ROOTS.map((digits) => join(home, 'prefix', digits));
  const expected = rawCacheNumbers(db.sqlite, since, join(home, 'cold'), roots);
  const body = handleCacheGet(contextOf(db)) as {
    trend: unknown;
    health: unknown;
    scope: Record<string, unknown>;
    stateTiers: Array<{ root: string; model: string | null; trend: unknown; health: unknown }>;
  };
  expect(body.trend, `${name} trend`).toEqual(expected.trend);
  expect(body.health, `${name} health`).toEqual(expected.health);
  expect(body.scope, `${name} scope`).toMatchObject(expected.scope);
  expect(body.stateTiers).toHaveLength(roots.length);
  roots.forEach((root, i) => {
    const tier = body.stateTiers.find((item) => item.root === root);
    expect({ trend: tier?.trend, health: tier?.health }, `${name} ${root}`).toEqual(expected.tiers[i]);
    const last = db.sqlite
      .prepare(`SELECT COALESCE(model_id, model) AS model FROM traces WHERE cold_root = ? ORDER BY ts DESC LIMIT 1`)
      .get(root);
    expect(tier?.model, `${name} model of ${root}`).toBe(last?.model);
  });
}

/** Starts the fill over, as after an update. */
function forgetTotals(db: DashboardDb): void {
  db.sqlite.exec(`UPDATE trace_totals_state SET version = 'other'`);
  prepareTraceTotals(db.sqlite);
}

describe('answers from totals equal a scan of the rows', () => {
  // Each zone's clock change, or half-hour offset, lies in the rows' days.
  for (const [zone, from] of [
    ['America/New_York', Date.UTC(2026, 9, 30, 7)],
    ['Asia/Kolkata', Date.UTC(2026, 9, 30, 7)],
    ['Australia/Lord_Howe', Date.UTC(2026, 9, 2, 7)],
    ['Asia/Shanghai', Date.UTC(2026, 9, 30, 7)],
  ] as const) {
    it(zone, () => {
      process.env.TZ = zone;
      const midnight = (days: number): number => {
        const day = new Date(from + days * DAY);
        return new Date(day.getFullYear(), day.getMonth(), day.getDate()).getTime();
      };
      const scopes: Array<[string, Scope]> = [
        ['no bounds', { from: null, to: null, model: null }],
        ['local days', { from: midnight(1), to: midnight(4), model: null }],
        ['local days, one model', { from: midnight(1), to: midnight(4), model: 'beta' }],
        ['off a slot', { from: from + 7 * HOUR + 123_457, to: from + 3 * DAY + 98_765, model: null }],
        ['one bound', { from: from + 2 * DAY + 1, to: null, model: 'alpha' }],
        ['inside one slot', { from: midnight(2) + 1000, to: midnight(2) + 200_000, model: null }],
        ['two half slots', { from: midnight(2) + 200_000, to: midnight(2) + 500_000, model: null }],
        ['all but the last ms of a slot', { from: midnight(1), to: midnight(3) - 2, model: null }],
      ];
      const rows = syntheticRows(500, from, 5 * DAY, home);
      // Rows on both sides of every bound and of the edges of its slot: random ones seldom fall there.
      const bounds = scopes.flatMap(([, scope]) => [scope.from, scope.to]).filter((ts) => ts !== null);
      const edges = bounds.flatMap((ts) => {
        const slot = Math.floor(ts / (5 * MINUTE)) * 5 * MINUTE;
        return [slot - 1, slot, ts - 1, ts, ts + 1, slot + 5 * MINUTE - 1, slot + 5 * MINUTE];
      });
      edges.forEach((ts, i) => {
        rows[i * 5].ts = ts;
      });
      insert(dash, rows);
      const scans = new Map<string, object>();
      const check = (state: string): void => {
        for (const [name, scope] of scopes) expectScope(dash, scope, `${state}, ${name}`, scans);
        expectHistory(dash, state);
      };
      // The first fill at three moments. The numbers may not depend on it.
      expect(pendingRows(dash.sqlite)).toBe(500);
      check('no step');
      foldTraces(dash.sqlite, 200);
      foldTraces(dash.sqlite, 130);
      expect(pendingRows(dash.sqlite)).toBe(170);
      check('two steps');
      foldAll(dash);
      expect(pendingRows(dash.sqlite)).toBe(0);
      check('all steps');
    });
  }

  it('the Cache page', () => {
    insert(dash, syntheticRows(900, Date.now() - 36 * DAY, 36 * DAY, home));
    expectCache(dash, 'no step');
    foldTraces(dash.sqlite, 400);
    expectCache(dash, 'one step');
    foldAll(dash);
    expectCache(dash, 'all steps');
  });
});

describe('value bins', () => {
  const metric = BIN_METRICS.indexOf('ttftMs');

  it('a percentile is within 1 % of the nearest rank, and exact for a bin with one value', () => {
    const next = random(3);
    for (const count of [1, 2, 3, 20, 21, 500, 3000]) {
      const values = Array.from({ length: count }, () => (next() < 0.1 ? 0 : 0.001 * Math.exp(18 * next())));
      const log = new BinLog();
      for (const value of values) log.add(metric, value);
      const bins = new Bins();
      bins.load(log.encode());
      values.sort((a, b) => a - b);
      const found = bins.quantiles('ttftMs');
      expect(found.n).toBe(count);
      for (const [p, value] of [
        [5, found.p05],
        [50, found.p50],
        [95, found.p95],
      ] as const) {
        const exact = values[Math.max(1, Math.ceil((count * p) / 100)) - 1];
        if (count <= 3) expect(value).toBe(exact);
        else expect(Math.abs((value ?? NaN) - exact)).toBeLessThanOrEqual(0.01 * exact);
      }
    }
  });

  it('a value on a histogram edge counts in the bar it opens', () => {
    const edges = HISTOGRAM_EDGES.ttftMs;
    const log = new BinLog();
    for (const edge of edges) for (const value of [edge - 1e-9, edge]) log.add(metric, value);
    const bins = new Bins();
    log.addTo(bins);
    // Every bar holds its own edge and the value just below the next one; the first also what is under 0.
    expect(bins.histogram('ttftMs').counts).toEqual(
      edges.map((_, i) => (i === 0 ? 3 : i === edges.length - 1 ? 1 : 2)),
    );
  });
});

describe('a step is all or nothing', () => {
  it('a failure inside a step and a stop between steps count nothing twice and miss nothing', () => {
    const path = join(base, 'index.db');
    const rows = syntheticRows(600, Date.UTC(2026, 9, 30), 2 * DAY, home);
    let db = openDashboardDb(path);
    insert(db, rows);
    foldTraces(db.sqlite, 200);
    // The step writes its totals and then fails to move the mark.
    db.sqlite.exec(
      `CREATE TEMP TRIGGER cut BEFORE UPDATE ON main.trace_totals_state BEGIN SELECT RAISE(ABORT, 'cut'); END`,
    );
    expect(() => foldTraces(db.sqlite, 200)).toThrow('cut');
    db.close();

    db = openDashboardDb(path);
    try {
      expect(pendingRows(db.sqlite)).toBe(400);
      expectScope(db, { from: null, to: null, model: null }, 'after the cut');
      foldAll(db);
      expectScope(db, { from: null, to: null, model: null }, 'after the fill');
    } finally {
      db.close();
    }
  });
});

describe('trace files', () => {
  const T = Date.UTC(2026, 9, 30, 12);
  let dir: string;

  const line = (id: string, more: Record<string, unknown> = {}): string =>
    `${JSON.stringify({
      v: 2,
      traceId: id,
      ts: T + id.length * 1000,
      model: 'alpha',
      outcome: 'ok',
      endpoint: 'messages',
      stream: true,
      dispatch: 'start',
      finishReason: 'stop',
      ttftMs: 100 + id.length,
      durationMs: 1000 + id.length,
      decodeTps: 40,
      promptTokens: 1000,
      cachedTokens: 100,
      outputTokens: 50,
      concurrencyPeak: id.length,
      coldHits: 1,
      ...more,
    })}\n`;

  async function pass(turns: number): Promise<void> {
    const result = await ingestTraces(dash, dir);
    expect(result.warnings).toEqual([]);
    // An ordinary pass leaves nothing to the fill.
    expect(pendingRows(dash.sqlite)).toBe(0);
    expect(handleMetricsSummary(contextOf(dash), request({})).totals.turns).toBe(turns);
    expectScope(dash, { from: null, to: null, model: null }, `${String(turns)} turns`);
    expectHistory(dash, `${String(turns)} turns`);
  }

  beforeEach(() => {
    dir = join(base, 'traces');
    mkdirSync(dir);
  });

  it('appended, twice, replaced, moved and gone', async () => {
    writeFileSync(join(dir, 'a.jsonl'), line('a') + line('aa', { model: 'beta', concurrencyPeak: 99 }) + line('a'));
    writeFileSync(join(dir, 'b.jsonl'), line('bbb', { outcome: 'cancelled' }) + line('bbbb', { outcome: 'error' }));
    await pass(4);

    appendFileSync(join(dir, 'a.jsonl'), line('aaaaa', { outcome: 'error' }) + line('bbb'));
    await pass(5);

    writeFileSync(join(dir, 'a.jsonl'), line('replaced', { model: 'gamma' }));
    await pass(3);

    // b's rows go to another file: they are deleted under the old name and added under the new one.
    rmSync(join(dir, 'b.jsonl'));
    writeFileSync(join(dir, 'c.jsonl'), line('bbb', { outcome: 'cancelled' }) + line('bbbb', { outcome: 'error' }));
    await pass(3);

    rmSync(join(dir, 'c.jsonl'));
    await pass(1);

    rmSync(dir, { recursive: true });
    await pass(0);
  });

  it('rows and totals of a file go together or not at all', async () => {
    writeFileSync(join(dir, 'a.jsonl'), line('a'));
    writeFileSync(join(dir, 'b.jsonl'), line('bbb', { outcome: 'error' }));
    await pass(2);
    rmSync(join(dir, 'b.jsonl'));
    dash.sqlite.exec(
      `CREATE TEMP TRIGGER cut BEFORE DELETE ON main.trace_totals BEGIN SELECT RAISE(ABORT, 'cut'); END`,
    );
    await expect(ingestTraces(dash, dir)).rejects.toThrow('cut');
    expectScope(dash, { from: null, to: null, model: null }, 'after the cut');
    dash.sqlite.exec('DROP TRIGGER cut');
    await pass(1);
  });

  it('a file that goes away in the middle of the first fill', async () => {
    for (const file of ['a', 'b']) {
      const ids = Array.from({ length: 30 }, (_, i) => `${file}${'x'.repeat(i)}`);
      writeFileSync(
        join(dir, `${file}.jsonl`),
        ids.map((id, i) => line(id, { outcome: i % 3 === 0 ? 'error' : 'ok' })).join(''),
      );
    }
    await ingestTraces(dash, dir);
    forgetTotals(dash);
    foldTraces(dash.sqlite, 45);
    rmSync(join(dir, 'b.jsonl'));
    await pass(30);
  });

  it('rows without a file stay when the folder goes away', async () => {
    writeFileSync(join(dir, 'a.jsonl'), line('a'));
    insert(
      dash,
      syntheticRows(20, T, DAY, home).map((row) => ({ ...row, sourceFile: null })),
    );
    await pass(21);
    rmSync(dir, { recursive: true });
    await pass(20);
  });
});

describe('opening an index', () => {
  const path = (): string => join(base, 'index.db');
  const rowsOf = (db: DatabaseSync): unknown => db.prepare('SELECT COUNT(*) AS n, MAX(id) AS last FROM traces').get();

  function written(): unknown {
    const db = openDashboardDb(path());
    insert(db, syntheticRows(300, Date.UTC(2026, 9, 30), DAY, home));
    foldAll(db);
    const rows = rowsOf(db.sqlite);
    db.close();
    return rows;
  }

  function edit(sql: string): void {
    const db = new DatabaseSync(path());
    db.exec(sql);
    db.close();
  }

  for (const [name, sql] of [
    ['another totals version', `UPDATE trace_totals_state SET version = 'older'`],
    ['no totals tables, as an older app wrote it', 'DROP TABLE trace_totals; DROP TABLE trace_totals_state'],
    ['a totals table of another shape', 'DROP TABLE trace_totals; CREATE TABLE trace_totals (old TEXT)'],
  ] as const) {
    it(`${name}: only the totals are built again`, () => {
      const rows = written();
      edit(sql);
      const db = openDashboardDb(path());
      try {
        expect(rowsOf(db.sqlite)).toEqual(rows);
        expect(readdirSync(base).filter((file) => file.includes('corrupt'))).toEqual([]);
        expect(pendingRows(db.sqlite)).toBe(300);
        expect(db.sqlite.prepare('SELECT version FROM trace_totals_state').get()?.version).toBe(TOTALS_VERSION);
        foldAll(db);
        expectScope(db, { from: null, to: null, model: null }, name);
      } finally {
        db.close();
      }
    });
  }

  it('current totals are kept', () => {
    written();
    const db = openDashboardDb(path());
    try {
      expect(pendingRows(db.sqlite)).toBe(0);
      expectScope(db, { from: null, to: null, model: null }, 'kept');
    } finally {
      db.close();
    }
  });

  it('rows an older app deleted take the totals with them', () => {
    written();
    edit(`DELETE FROM traces WHERE source_file = 'two.jsonl'`);
    const db = openDashboardDb(path());
    try {
      expectScope(db, { from: null, to: null, model: null }, 'before the fill');
      foldAll(db);
      expectScope(db, { from: null, to: null, model: null }, 'after the fill');
    } finally {
      db.close();
    }
  });
});

describe('the fill', () => {
  /** More rows than a handler reads raw. */
  const ROWS = 12_000;

  /** Values spread over many bins, so that the first step already needs a new page. */
  function insertPlain(count: number, name = 'r', from = Date.UTC(2026, 9, 30)): void {
    const add = dash.sqlite.prepare(
      `INSERT INTO traces (trace_id, ts, model_key, outcome, output_tokens) VALUES (?, ?, 'alpha', 'ok', ?)`,
    );
    dash.sqlite.exec('BEGIN');
    for (let i = 0; i < count; i++) add.run(`${name}${String(i)}`, from + i * 1000, i * 7);
    dash.sqlite.exec('COMMIT');
  }

  const turnOfLoop = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

  it('stands still while a call runs, and goes on for a call that waits for it', async () => {
    insertPlain(ROWS);
    const fill = new TotalsFill(dash.sqlite);
    fill.start();
    await fill.during(async () => {
      const before = pendingRows(dash.sqlite);
      for (let i = 0; i < 5; i++) await turnOfLoop();
      expect(pendingRows(dash.sqlite)).toBe(before);
      await fill.settled();
      expect(pendingRows(dash.sqlite)).toBeLessThanOrEqual(2000);
    });
    while (pendingRows(dash.sqlite) > 0) await turnOfLoop();
    fill.stop();
    expect(handleMetricsModels(contextOf(dash)).models[0]?.turns).toBe(ROWS);
  });

  /** No page is left for a write, as on a full disk; `false` gives the space back. */
  function fillDisk(full: boolean): void {
    const { page_count: pages } = dash.sqlite.prepare('PRAGMA page_count').get() as { page_count: number };
    dash.sqlite.exec(`PRAGMA max_page_count = ${String(full ? pages : 1_000_000)}`);
  }

  /** Runs `test` with a clock of its own; `setImmediate` stays real. */
  async function withClock(test: () => Promise<void>): Promise<void> {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    try {
      await test();
    } finally {
      vi.useRealTimers();
    }
  }

  async function turnsOfLoop(count: number): Promise<void> {
    for (let i = 0; i < count; i++) await turnOfLoop();
  }

  const turnsOnModelsPage = (): number | undefined => handleMetricsModels(contextOf(dash)).models[0]?.turns;

  it('tries again after 1, 5, 30 and 60 s while the disk is full, whatever calls run, and after 1 s once a step worked', async () => {
    insertPlain(ROWS);
    fillDisk(true);
    const begin = vi.spyOn(dash.sqlite, 'exec');
    const steps = (): number => begin.mock.calls.filter(([sql]) => sql === 'BEGIN IMMEDIATE').length;
    await withClock(async () => {
      const fill = new TotalsFill(dash.sqlite);
      fill.start();
      await turnsOfLoop(3);
      expect(steps()).toBe(1);
      for (let i = 0; i < 80; i++) {
        await fill.during(async () => {});
        await turnOfLoop();
      }
      expect([steps(), vi.getTimerCount()]).toEqual([1, 1]);
      let expected = 1;
      for (const wait of [1000, 5000, 30_000, 60_000, 60_000]) {
        vi.advanceTimersByTime(wait - 1);
        await turnsOfLoop(3);
        expect(steps()).toBe(expected);
        vi.advanceTimersByTime(1);
        await turnsOfLoop(3);
        expect([steps(), vi.getTimerCount()]).toEqual([++expected, 1]);
      }

      fillDisk(false);
      vi.advanceTimersByTime(60_000);
      while (pendingRows(dash.sqlite) > 0) await turnOfLoop();
      insertPlain(ROWS, 'later', Date.UTC(2026, 10, 30));
      fillDisk(true);
      fill.start();
      await turnsOfLoop(20);
      const failed = steps();
      expect(vi.getTimerCount()).toBe(1);
      vi.advanceTimersByTime(1000);
      await turnsOfLoop(3);
      expect(steps()).toBe(failed + 1);
      fill.stop();
      expect(vi.getTimerCount()).toBe(0);
    });
  });

  it('two failed steps let the waiting calls read the rows raw', async () => {
    insertPlain(ROWS);
    fillDisk(true);
    await withClock(async () => {
      const fill = new TotalsFill(dash.sqlite);
      let seen: number | undefined;
      const call = fill.during(async () => {
        await fill.settled();
        seen = turnsOnModelsPage();
      });
      await turnsOfLoop(3);
      expect(seen).toBeUndefined();
      vi.advanceTimersByTime(1000);
      await turnsOfLoop(3);
      expect(seen).toBe(ROWS);
      await call;
      expect(pendingRows(dash.sqlite)).toBe(ROWS);
      // The next call does not wait at all.
      await fill.during(() => fill.settled());

      fillDisk(false);
      vi.advanceTimersByTime(5000);
      while (pendingRows(dash.sqlite) > 0) await turnOfLoop();
      expect(turnsOnModelsPage()).toBe(ROWS);
      fill.stop();
    });
  });

  it('more rows than a call may read raw: the call says why, and the Cache page answers without the turns', async () => {
    insertPlain(ROWS);
    dash.sqlite.exec(
      `INSERT INTO traces (id, trace_id, ts, model_key, outcome) VALUES (300000, 'far', 1, 'alpha', 'ok')`,
    );
    for (const name of STATE_ROOTS) writeFileSync(join(home, 'prefix', name, 'lock'), '');
    fillDisk(true);
    await withClock(async () => {
      const fill = new TotalsFill(dash.sqlite);
      const ctx = { ...contextOf(dash), traceTotalsSettled: () => fill.settled() };
      const get = (pathname: string): Promise<ApiResponse> =>
        fill.during(() => dispatchWorker(ctx, { method: 'GET', pathname, query: new URLSearchParams() }));
      const answers = Promise.all([get('/api/metrics/models'), get('/api/cache')]);
      await turnsOfLoop(3);
      vi.advanceTimersByTime(1000);
      const [models, cache] = await Promise.race([answers, turnsOfLoop(50).then((): ApiResponse[] => [])]);
      expect(models).toMatchObject({ ok: false, code: 'E_UNAVAILABLE' });
      expect(models).toHaveProperty('message', expect.stringContaining('disk is full'));
      expect(models).not.toHaveProperty('reason');
      expect(cache).toMatchObject({
        ok: true,
        body: { disk: { root: join(home, 'cold') }, trend: [], turnsMissing: expect.stringContaining('disk is full') },
      });
      expect((cache as { body: { stateTiers: unknown[] } }).body.stateTiers).toHaveLength(STATE_ROOTS.length);
      fill.stop();
    });
  });

  it('a lock of another process fails no call that is done, throws from no timer, and does not stop the fill', async () => {
    const path = join(base, 'locked.db');
    dash.close();
    dash = openDashboardDb(path);
    insertPlain(ROWS);
    const other = new DatabaseSync(path);
    const uncaught: unknown[] = [];
    const note = (err: unknown): void => void uncaught.push(err);
    process.on('uncaughtException', note);
    try {
      await withClock(async () => {
        const fill = new TotalsFill(dash.sqlite);
        other.exec('BEGIN EXCLUSIVE');
        await expect(fill.during(async () => 'done')).resolves.toBe('done');
        // A wide call that meets the lock waits for the fill like any other.
        const wide = fill.during(() => fill.settled());
        await turnsOfLoop(3);
        other.exec('ROLLBACK');
        vi.advanceTimersByTime(1000);
        await wide;
        insertPlain(ROWS, 'later', Date.UTC(2026, 10, 30));
        other.exec('BEGIN EXCLUSIVE');
        await expect(fill.during(async () => 'done')).resolves.toBe('done');
        await turnsOfLoop(3);
        vi.advanceTimersByTime(1000);
        await turnsOfLoop(3);
        await expect(fill.during(async () => 'done')).resolves.toBe('done');
        expect(handleCacheGet(contextOf(dash))).toMatchObject({ turnsMissing: 'database is locked' });
        other.exec('ROLLBACK');
        vi.advanceTimersByTime(5000);
        while (pendingRows(dash.sqlite) > 0) await turnOfLoop();
        fill.stop();
      });
      expect(uncaught).toEqual([]);
    } finally {
      process.off('uncaughtException', note);
      other.close();
    }
  });

  it('tells a call it could not serve in time to ask again', async () => {
    insertPlain(ROWS);
    await withClock(async () => {
      const fill = new TotalsFill(dash.sqlite);
      let release = (): void => {};
      const long = fill.during(() => new Promise<void>((resolve) => (release = resolve)));
      const waiting = expect(fill.during(() => fill.settled())).rejects.toMatchObject({ reason: FILLING });
      vi.advanceTimersByTime(25_000);
      await waiting;
      release();
      await long;
      fill.stop();
    });
  });

  it('a stop ends it after the step it is in, and a waiting call does not read the rest', async () => {
    insertPlain(ROWS);
    const fill = new TotalsFill(dash.sqlite);
    const waiting = fill.during(() => fill.settled());
    fill.stop();
    await expect(waiting).rejects.toThrow('closed');
    const left = pendingRows(dash.sqlite);
    for (let i = 0; i < 5; i++) await turnOfLoop();
    expect(pendingRows(dash.sqlite)).toBe(left);
  });
});

it('the longest turn is the newest of equally long ones, in any order', () => {
  const day = Date.UTC(2026, 9, 30);
  const row = (id: string, ts: number, durationMs: number, file: string): TraceRow => ({
    traceId: id,
    ts,
    modelKey: 'alpha',
    outcome: 'ok',
    durationMs,
    sourceFile: file,
  });
  insert(dash, [
    row('newest', day + 2 * HOUR, 500, 'one.jsonl'),
    row('older', day, 500, 'one.jsonl'),
    row('short', day + 3 * HOUR, 10, 'two.jsonl'),
  ]);
  const longest = { ms: 500, ts: day + 2 * HOUR };
  expect(handleTokenActivity(contextOf(dash)).stats.longestTurn).toMatchObject(longest);
  foldAll(dash);
  expect(handleTokenActivity(contextOf(dash)).stats.longestTurn).toMatchObject(longest);
});

it('the revision goes up when the stored numbers change', () => {
  insert(dash, syntheticRows(1500, Date.UTC(2026, 9, 1), 3 * DAY, '/caches'));
  foldAll(dash);
  const digest = createHash('sha256');
  for (const table of ['trace_totals', 'trace_cold_totals']) {
    const rows = dash.sqlite.prepare(`SELECT * FROM ${table} WHERE span = 1 ORDER BY slot, 3, file`).all();
    expect(rows.length).toBeGreaterThan(100);
    for (const row of rows) {
      const cells = Object.entries(row).map(([name, value]) => [
        name,
        typeof value === 'number' ? Number(value.toPrecision(10)) : value instanceof Uint8Array ? [...value] : value,
      ]);
      digest.update(JSON.stringify(cells));
    }
  }
  // When this fails: old totals no longer mean what the code reads. Raise REVISION in `store.ts`, then both values here.
  expect([REVISION, digest.digest('hex').slice(0, 16)]).toEqual([1, 'e948577c4761d15a']);
});

it('a failure is read from its small table, and its row from `traces`', () => {
  insert(dash, syntheticRows(400, Date.UTC(2026, 9, 1), 3 * DAY, '/caches'));
  foldAll(dash);
  const failed = dash.sqlite.prepare(`SELECT id, outcome FROM traces WHERE outcome <> 'ok' ORDER BY id`).all();
  expect(failed.length).toBeGreaterThan(50);
  expect(dash.sqlite.prepare('SELECT id, outcome FROM trace_failures ORDER BY id').all()).toEqual(failed);
  const [row] = handleMetricsTurns(contextOf(dash), request({ outcome: 'error', limit: 1 })).rows;
  expect([row]).toEqual(handleMetricsTurns(contextOf(dash), request({ traceId: row.traceId })).rows);
});
