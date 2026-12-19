import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import { getTableColumns, getTableName } from 'drizzle-orm';
import type { SQLiteTable } from 'drizzle-orm/sqlite-core';
import { describe, expect, it } from 'vite-plus/test';

import { EXPECTED_COLUMNS, openDashboardDb, SCHEMA_VERSION } from '../src/db/open.js';
import {
  ALL_TABLES,
  runtimeGov,
  runtimeLoads,
  runtimeProcs,
  runtimeSamples,
  runtimeSched,
  traceFiles,
  traces,
} from '../src/db/schema.js';

/** Every table `assertSchemaSignature` checks, in the order it checks them. */
const SCHEMA_TABLES: Array<[string, SQLiteTable]> = ALL_TABLES.map((table) => [getTableName(table), table]);

/** A minimal valid `traces` insert. */
function traceRow(traceId: string, extra: Partial<typeof traces.$inferInsert> = {}): typeof traces.$inferInsert {
  return { traceId, ts: 1, model: 'qwen3_5', modelKey: 'qwen3_5', outcome: 'ok', ...extra };
}

/** DB column names the live drizzle schema declares for a table. */
function columnNames(table: SQLiteTable): string[] {
  return Object.values(getTableColumns(table)).map((c) => c.name);
}

/**
 * A `CREATE TABLE` for `name` carrying every column the live drizzle schema
 * declares, minus `omit`.
 *
 * Derived rather than hand-listed on purpose. `assertSchemaSignature` throws on
 * the FIRST gap it finds and walks the tables in a fixed order, so a fixture
 * whose hand-written DDL falls behind a newly added schema column starts
 * quarantining for THAT column instead of the gap its test names — the test
 * keeps passing while the thing it guards stops being guarded. Deriving the DDL
 * makes every fixture track `schema.ts` automatically, so the only gap is the
 * one the caller asks for. An `omit` naming a column that does not exist throws
 * rather than silently producing a complete fixture.
 */
function fixtureTable(name: string, table: SQLiteTable, omit: string[] = []): string {
  const columns = Object.values(getTableColumns(table));
  for (const col of omit) {
    if (!columns.some((c) => c.name === col)) throw new Error(`fixtureTable(${name}): no such column "${col}"`);
  }
  const dropped = new Set(omit);
  const defs = columns
    .filter((c) => !dropped.has(c.name))
    .map((c) => {
      const parts = [c.name, c.getSQLType().toUpperCase()];
      if (c.primary) parts.push('PRIMARY KEY');
      else if (c.isUnique) parts.push('UNIQUE');
      if (c.notNull && !c.primary) parts.push('NOT NULL');
      if (typeof c.default === 'number' || typeof c.default === 'string') {
        parts.push(`DEFAULT ${typeof c.default === 'number' ? c.default : `'${c.default}'`}`);
      }
      return parts.join(' ');
    });
  return `CREATE TABLE ${name} (${defs.join(', ')});`;
}

/**
 * Every table of the live schema as `CREATE TABLE` statements, except the
 * tables in `missing` and the columns in `omit` (keyed by table name).
 */
function fixtureSchema(missing: string[] = [], omit: Record<string, string[]> = {}): string {
  return SCHEMA_TABLES.filter(([name]) => !missing.includes(name))
    .map(([name, table]) => fixtureTable(name, table, omit[name] ?? []))
    .join('\n');
}

/**
 * Assert the fixture on disk departs from the live schema in exactly the listed
 * places (`"trace_files"` for a whole table, `"traces.source_file"` for a single
 * column), reported in probe order.
 *
 * This is what keeps each quarantine test honest. The probe stops at the first
 * gap, so any EXTRA drift short-circuits it and the test below still sees a
 * quarantine — passing for a reason it never claimed. Asserting the gap set up
 * front turns that silent meaning-change into a failure.
 */
function expectFixtureGaps(file: string, expected: string[]): void {
  const raw = new DatabaseSync(file);
  const gaps: string[] = [];
  try {
    for (const [name, table] of SCHEMA_TABLES) {
      const meta = raw.prepare(`PRAGMA table_list(${name})`).get() as { type?: unknown } | undefined;
      if (meta?.type !== 'table') {
        gaps.push(name);
        continue;
      }
      const rows = raw.prepare(`PRAGMA table_info(${name})`).all() as Array<{ name?: unknown }>;
      const present = new Set(rows.map((r) => (typeof r.name === 'string' ? r.name : '')));
      for (const col of columnNames(table)) if (!present.has(col)) gaps.push(`${name}.${col}`);
    }
  } finally {
    raw.close();
  }
  expect(gaps).toEqual(expected);
}

describe('dashboard db', () => {
  it('bootstraps schema and round-trips a trace row', () => {
    const { db, close } = openDashboardDb(':memory:');
    db.insert(traces).values(traceRow('t1')).run();
    const rows = db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].model).toBe('qwen3_5');
    close();
  });
  it('bootstraps idempotently on an existing db file', () => {
    const file = join(tmpdir(), `dash-${process.pid}-${Date.now()}.db`);
    const first = openDashboardDb(file);
    first.db.insert(traces).values(traceRow('t1')).run();
    first.close();
    const second = openDashboardDb(file);
    expect(second.db.select().from(traces).all()).toHaveLength(1);
    second.close();
    rmSync(file, { force: true });
  });

  // Finding 10: a corrupt disposable index must not block startup.
  it('quarantines a corrupt db and boots a fresh empty schema', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-corrupt-'));
    const file = join(d, 'index.db');
    writeFileSync(file, 'this is not a sqlite database, just junk bytes '.repeat(20));

    const dash = openDashboardDb(file);
    // Fresh, empty, usable schema.
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
    dash.db.insert(traces).values(traceRow('t1')).run();
    expect(dash.db.select().from(traces).all()).toHaveLength(1);
    dash.close();

    // The junk is quarantined aside (not silently lost); the path is now a real db.
    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    expect(readFileSync(file).subarray(0, 15).toString('utf-8')).toContain('SQLite format 3');

    rmSync(d, { recursive: true, force: true });
  });

  // Finding D: an existing db with an older/incompatible schema (created before
  // the traces.model_key column existed) must not wedge startup — the current
  // DDL's CREATE INDEX on the missing column would otherwise throw.
  it('quarantines an old-schema traces db (missing model_key) and rebuilds', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-oldschema-'));
    const file = join(d, 'index.db');
    // Build the OLD traces schema by hand: no model_key column, unstamped.
    const raw = new DatabaseSync(file);
    raw.exec(
      `CREATE TABLE traces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trace_id TEXT NOT NULL UNIQUE,
        session_id TEXT,
        ts INTEGER NOT NULL
      );`,
    );
    raw.close();

    const dash = openDashboardDb(file);
    // Current schema is live: an insert using model_key round-trips.
    dash.db
      .insert(traces)
      .values(traceRow('t1', { sessionId: 's1', modelKey: 'k1' }))
      .run();
    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].modelKey).toBe('k1');
    dash.close();

    // The old db is quarantined aside, not silently lost.
    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  // Finding 8: a NEWER on-disk schema (a future build's index, stamped one
  // version ahead) is as unusable as an older one — an exact-match check must
  // reject it and rebuild, not open it blind.
  it('stores the measured prefill window and rebuilds an index stamped 9', () => {
    expect(SCHEMA_VERSION).toBe(22);
    const d = mkdtempSync(join(tmpdir(), 'dash-prefill-'));
    const file = join(d, 'index.db');
    const seed = openDashboardDb(file);
    seed.db.insert(traces).values(traceRow('old')).run();
    seed.close();
    const stamp = new DatabaseSync(file);
    stamp.exec('PRAGMA user_version = 9;');
    stamp.close();

    const dash = openDashboardDb(file);
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    const names = (dash.sqlite.prepare('PRAGMA table_info(traces)').all() as Array<{ name: string }>).map(
      (c) => c.name,
    );
    expect(names).toContain('prefill_ms');
    expect(names).toContain('prefill_tokens');
    expect(names).not.toContain('prefill_tps');
    dash.db
      .insert(traces)
      .values(traceRow('t1', { prefillMs: 250.5, prefillTokens: 400 }))
      .run();
    expect(dash.db.select().from(traces).all()[0]).toMatchObject({ prefillMs: 250.5, prefillTokens: 400 });
    dash.close();
    rmSync(d, { recursive: true, force: true });
  });

  it('quarantines a newer-schema db (user_version above this build) and rebuilds', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-newer-'));
    const file = join(d, 'index.db');
    const seed = openDashboardDb(file);
    seed.close();
    const bump = new DatabaseSync(file);
    bump.exec(`PRAGMA user_version = ${SCHEMA_VERSION + 1};`);
    bump.close();

    const dash = openDashboardDb(file);
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
    dash.db.insert(traces).values(traceRow('t1')).run();
    expect(dash.db.select().from(traces).all()).toHaveLength(1);
    dash.close();

    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  // Finding 8: a DDL change that drops/renames a column WITHOUT bumping
  // user_version passes the version check and no-ops under CREATE TABLE IF NOT
  // EXISTS. The signature probe must catch the missing column and rebuild.
  it('quarantines a column-drifted db (matching version) via the signature probe and rebuilds', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-drift-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    // Everything complete except the single dropped column under test.
    raw.exec(fixtureSchema([], { traces: ['source_file'] }));
    raw.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`); // matches SCHEMA_VERSION → version check passes
    raw.close();
    expectFixtureGaps(file, ['traces.source_file']);

    const dash = openDashboardDb(file);
    // Rebuilt schema carries source_file; an insert using it round-trips.
    dash.db
      .insert(traces)
      .values(traceRow('t1', { sessionId: 's1', sourceFile: 'f.jsonl' }))
      .run();
    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].sourceFile).toBe('f.jsonl');
    dash.close();

    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  // Finding 6: a pre-existing db missing a WHOLE table (matching version) must be
  // quarantined+rebuilt, not silently recreated empty. `CREATE TABLE IF NOT
  // EXISTS` would fabricate an empty `traces` that the watermark-gated ingest
  // never re-populates → per-turn metrics silently vanish. The signature check
  // must run BEFORE the DDL and catch the missing table.
  it('quarantines a db missing a whole table (traces) and rebuilds', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-notable-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    // Every other table complete; NO traces table at all.
    raw.exec(fixtureSchema(['traces']));
    raw.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`); // matches SCHEMA_VERSION → version check passes
    raw.close();
    expectFixtureGaps(file, ['traces']);

    const dash = openDashboardDb(file);
    // Rebuilt schema carries a real `traces` table; an insert round-trips.
    dash.db.insert(traces).values(traceRow('t1')).run();
    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].model).toBe('qwen3_5');
    dash.close();

    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  // Finding 6: a pre-existing db missing a SINGLE column (matching version) must
  // rebuild — the signature check must catch it rather than letting CREATE TABLE
  // IF NOT EXISTS no-op over the gap.
  it('quarantines a db missing a single column (traces.model) and rebuilds', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-nocol-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    // traces is missing the `model` column; every other table is complete.
    raw.exec(fixtureSchema([], { traces: ['model'] }));
    raw.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`); // matches SCHEMA_VERSION → version check passes
    raw.close();
    expectFixtureGaps(file, ['traces.model']);

    const dash = openDashboardDb(file);
    // Rebuilt traces carries `model`; an insert using it round-trips.
    dash.db.insert(traces).values(traceRow('t1')).run();
    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].model).toBe('qwen3_5');
    dash.close();

    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  // Finding C: a pre-existing db whose `traces` object is a VIEW (not a table)
  // exposing the expected columns must be quarantined+rebuilt. PRAGMA table_info
  // reports a view's columns, so the column check alone would pass — then
  // CREATE INDEX ON traces throws "views may not be indexed", an error outside
  // the rebuildable set that would wedge startup. The type guard must rebuild.
  it('quarantines a db whose traces object is a VIEW (not a table) and rebuilds', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-view-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    // Every other table is real and complete; `traces` is a VIEW over a backing
    // table that projects exactly the expected `traces` columns.
    raw.exec(
      [
        fixtureSchema(['traces']),
        fixtureTable('traces_backing', traces),
        `CREATE VIEW traces AS SELECT ${columnNames(traces).join(', ')} FROM traces_backing;`,
      ].join('\n'),
    );
    raw.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`); // matches SCHEMA_VERSION → version check passes
    raw.close();
    expectFixtureGaps(file, ['traces']);

    const dash = openDashboardDb(file);
    // Rebuilt schema carries a real `traces` table; an insert round-trips.
    dash.db.insert(traces).values(traceRow('t1')).run();
    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].model).toBe('qwen3_5');
    dash.close();

    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  // Finding 5: a pre-existing db whose `traces` object is an FTS5 VIRTUAL table
  // exposing the expected columns must be quarantined+rebuilt. `sqlite_schema`
  // reports a virtual table as type='table', so the earlier type probe passed it;
  // PRAGMA table_info reports its columns, so the column check passed too — then
  // CREATE INDEX ON traces throws "virtual tables may not be indexed", an error
  // outside the rebuildable set that would wedge startup. The table_list type
  // guard (type='virtual' for FTS5) must rebuild instead.
  it('quarantines a db whose traces object is an FTS5 VIRTUAL table and rebuilds', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-fts5-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    // Every other table is real and complete; `traces` is an FTS5 virtual table
    // whose declared columns are exactly the expected `traces` column set.
    raw.exec(
      [fixtureSchema(['traces']), `CREATE VIRTUAL TABLE traces USING fts5(${columnNames(traces).join(', ')});`].join(
        '\n',
      ),
    );
    raw.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`); // matches SCHEMA_VERSION → version check passes
    raw.close();
    expectFixtureGaps(file, ['traces']);

    const dash = openDashboardDb(file);
    // Rebuilt schema carries a real `traces` table; an insert round-trips.
    dash.db.insert(traces).values(traceRow('t1')).run();
    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].model).toBe('qwen3_5');
    dash.close();

    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  // A db predating the traces.model_key + traces.outcome columns
  // (but matching version) must be caught by the signature probe and rebuilt.
  // The auto-derived EXPECTED_COLUMNS must include the new columns, and the
  // rebuilt DDL must carry them — a divergence would either wedge startup or
  // re-quarantine on every open. This asserts both: the rebuilt db round-trips
  // the new columns AND re-validates in place on a second open (no wedge).
  it('quarantines a traces db missing model_key/outcome and rebuilds, then re-validates without wedging', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-metrics-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    // Every table complete; traces omits ONLY model_key + outcome.
    raw.exec(fixtureSchema([], { traces: ['model_key', 'outcome'] }));
    raw.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`); // matches SCHEMA_VERSION → version check passes
    raw.close();
    expectFixtureGaps(file, ['traces.model_key', 'traces.outcome']);

    // First open: signature probe finds model_key/outcome missing → quarantine+rebuild.
    const first = openDashboardDb(file);
    first.db
      .insert(traces)
      .values(traceRow('t1', { modelKey: 'k1', outcome: 'error' }))
      .run();
    const rows = first.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].modelKey).toBe('k1');
    expect(rows[0].outcome).toBe('error');
    first.close();

    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);

    // Second open of the freshly-rebuilt db: DDL and EXPECTED_COLUMNS agree, so it
    // validates in place — the seeded row survives and nothing new is quarantined.
    const second = openDashboardDb(file);
    expect(second.db.select().from(traces).all()).toHaveLength(1);
    second.close();
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);

    rmSync(d, { recursive: true, force: true });
  });

  // F2: a db predating the trace_files watermark table (matching version, the
  // other table complete) must be quarantined+rebuilt. The auto-derived
  // EXPECTED_COLUMNS includes trace_files, so its absence is caught by the
  // signature probe (it iterates last, after traces passes). The rebuilt db
  // round-trips a trace_files row AND re-validates on a second open — proving
  // the SCHEMA_VERSION bump + DDL + validation all agree (no startup wedge, no
  // re-quarantine loop).
  //
  // trace_files being checked LAST is exactly why the fixture must be derived
  // from the live schema: while its traces DDL was hand-written it fell behind
  // live columns, the probe threw on an unrelated traces gap and never reached
  // trace_files, and this test passed with the guard it exists for dead.
  it('quarantines a db missing the trace_files table and rebuilds, then re-validates without wedging', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-notracefiles-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    // Every table but the trace_files watermark table.
    raw.exec(fixtureSchema(['trace_files']));
    raw.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`); // matches SCHEMA_VERSION → version check passes
    raw.close();
    expectFixtureGaps(file, ['trace_files']);

    // First open: signature probe finds trace_files missing → quarantine+rebuild.
    const first = openDashboardDb(file);
    first.db
      .insert(traceFiles)
      .values({ name: 'f.jsonl', lastIngestedMtime: 5, lastIngestedSize: 9, consumed: 9, tail: '' })
      .run();
    const rows = first.db.select().from(traceFiles).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].name).toBe('f.jsonl');
    expect(rows[0].lastIngestedMtime).toBe(5);
    first.close();

    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);

    // Second open of the freshly-rebuilt db: DDL and EXPECTED_COLUMNS agree, so
    // it validates in place — the seeded row survives, nothing new is quarantined.
    const second = openDashboardDb(file);
    expect(second.db.select().from(traceFiles).all()).toHaveLength(1);
    second.close();
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);

    rmSync(d, { recursive: true, force: true });
  });

  // F1 migration: the cold-attribution columns (cold_root / cold_enabled) and the
  // later cold-tier counters are a DDL change, so an old index — complete and
  // valid for the build that wrote it — must be quarantined ASIDE (never
  // deleted) and rebuilt carrying them, and the rebuilt file must then
  // re-validate in place instead of re-quarantining on every subsequent open.
  it('quarantines an old-schema db lacking the cold-attribution columns, rebuilds with them, and re-validates', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-coldcols-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    // The traces + trace_files schema an early build shipped: every then-known
    // column present. The ONLY gap is the newer cold-attribution set.
    raw.exec(
      `CREATE TABLE traces (
        id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT NOT NULL UNIQUE,
        session_id TEXT, root_session_id TEXT, ts INTEGER NOT NULL, model TEXT,
        ttft_ms REAL, prefill_tps REAL, decode_tps REAL, mtp_cycles INTEGER,
        mtp_mean_accepted REAL, duration_ms REAL, queue_ms INTEGER, finish_reason TEXT,
        resident INTEGER, prompt_tokens INTEGER, cached_tokens INTEGER, output_tokens INTEGER,
        reasoning_tokens INTEGER, cold_hits INTEGER, cold_misses INTEGER,
        cold_bytes_written INTEGER, cold_bytes_restored INTEGER, source_file TEXT
      );
      CREATE TABLE trace_files (
        name TEXT PRIMARY KEY, last_ingested_mtime INTEGER NOT NULL, last_ingested_size INTEGER NOT NULL
      );`,
    );
    raw.exec("INSERT INTO traces (trace_id, ts, cold_hits) VALUES ('legacy-1', 1, 7);");
    raw.exec('PRAGMA user_version = 2;'); // six SCHEMA_VERSIONs back
    raw.close();

    // Opening does not throw and does not wedge: quarantine + rebuild.
    const first = openDashboardDb(file);
    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    // The user's old index is preserved on disk, not discarded.
    expect(readFileSync(join(d, quarantined[0])).subarray(0, 15).toString('utf-8')).toContain('SQLite format 3');

    // Every new column is live and round-trips through drizzle.
    first.db
      .insert(traces)
      .values({
        ...traceRow('t1'),
        coldRoot: '/canonical/cache/root',
        coldEnabled: 1,
        coldEnqueued: 4,
        coldQueueDrops: 1,
        coldEvictions: 2,
        coldCorruptions: 0,
        coldCorruptionsTotal: 0,
        coldQueueDropsTotal: 3,
        // The two silent failure modes. Distinct values so a column wired to
        // its neighbour in `schema.ts` cannot round-trip.
        coldWriteErrors: 5,
        coldWriteErrorsTotal: 6,
        coldRestoreDeclines: 7,
        // The sidecar counters. Distinct values again, and distinct from the
        // object-scoped `coldEnqueued` (4) and `coldQueueDrops` (1) they are a
        // subset of — so a column wired to its block-level namesake cannot
        // round-trip.
        coldSidecarCaptureReached: 9,
        coldSidecarChainEmpty: 10,
        coldSidecarBoundarySkips: 11,
        coldSidecarAlreadyPersisted: 12,
        coldSidecarEnqueued: 13,
        coldSidecarQueueDrops: 14,
        coldSidecarInstalled: 15,
      })
      .run();
    const rows = first.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].coldRoot).toBe('/canonical/cache/root');
    expect(rows[0].coldEnabled).toBe(1);
    expect(rows[0].coldEnqueued).toBe(4);
    expect(rows[0].coldQueueDrops).toBe(1);
    expect(rows[0].coldEvictions).toBe(2);
    expect(rows[0].coldCorruptions).toBe(0);
    expect(rows[0].coldCorruptionsTotal).toBe(0);
    expect(rows[0].coldQueueDropsTotal).toBe(3);
    expect(rows[0].coldWriteErrors).toBe(5);
    expect(rows[0].coldWriteErrorsTotal).toBe(6);
    expect(rows[0].coldRestoreDeclines).toBe(7);
    expect(rows[0].coldSidecarCaptureReached).toBe(9);
    expect(rows[0].coldSidecarChainEmpty).toBe(10);
    expect(rows[0].coldSidecarBoundarySkips).toBe(11);
    expect(rows[0].coldSidecarAlreadyPersisted).toBe(12);
    expect(rows[0].coldSidecarEnqueued).toBe(13);
    expect(rows[0].coldSidecarQueueDrops).toBe(14);
    expect(rows[0].coldSidecarInstalled).toBe(15);

    // The DDL change came WITH a version bump. Without one, the next build to
    // touch the schema would open a drifted db on the version check alone.
    // If this number needs changing, every `PRAGMA user_version` fixture above
    // must be restamped in the same commit — otherwise the version check
    // short-circuits and their signature probes silently stop running. Their
    // COLUMNS need no such maintenance: those fixtures build their DDL from the
    // live schema via `fixtureTable`, so a new column lands in all of them at
    // once and each keeps exactly the one gap `expectFixtureGaps` pins.
    const uv = first.sqlite.prepare('PRAGMA user_version').get() as { user_version: number };
    expect(uv.user_version).toBe(22);
    first.close();

    // Reopening the rebuilt file validates in place: no second quarantine.
    const second = openDashboardDb(file);
    expect(second.db.select().from(traces).all()).toHaveLength(1);
    second.close();
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);

    rmSync(d, { recursive: true, force: true });
  });

  it('rebuilds a version 8 database', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-v8-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    raw.exec(
      `CREATE TABLE traces (
        id INTEGER PRIMARY KEY AUTOINCREMENT, trace_id TEXT NOT NULL UNIQUE, session_id TEXT,
        root_session_id TEXT, ts INTEGER NOT NULL, model TEXT, queue_ms INTEGER, resident INTEGER,
        source_file TEXT
      );
      CREATE TABLE trace_files (
        name TEXT PRIMARY KEY, last_ingested_mtime INTEGER NOT NULL, last_ingested_size INTEGER NOT NULL
      );
      INSERT INTO traces (trace_id, ts, model) VALUES ('old', 1, 'qwen3_5');
      PRAGMA user_version = 8;`,
    );
    raw.close();

    const dash = openDashboardDb(file);
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
    const columns = (dash.sqlite.prepare('PRAGMA table_info(traces)').all() as Array<{ name: string }>).map(
      (c) => c.name,
    );
    expect(columns).toContain('model_key');
    expect(columns).not.toContain('root_session_id');
    expect(columns).not.toContain('resident');
    dash.close();
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  it('rebuilds an index stamped 10 and keeps the turn count of a scheduler snapshot, null when absent', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-turns-'));
    const file = join(d, 'index.db');
    const seed = openDashboardDb(file);
    seed.db.insert(traces).values(traceRow('old')).run();
    seed.close();
    const stamp = new DatabaseSync(file);
    stamp.exec('PRAGMA user_version = 10;');
    stamp.close();

    const dash = openDashboardDb(file);
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    dash.db
      .insert(runtimeSched)
      .values([
        { procKey: '1-2', ts: 3, model: 'm', turns: 9, sourceFile: 'f.jsonl' },
        { procKey: '1-2', ts: 4, model: 'm', sourceFile: 'f.jsonl' },
      ])
      .run();
    expect(
      dash.db
        .select()
        .from(runtimeSched)
        .all()
        .map((row) => row.turns),
    ).toEqual([9, null]);
    dash.close();
    rmSync(d, { recursive: true, force: true });
  });

  it('rebuilds a version 14 index with the agent session columns and finds a session turn by the index', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-v14-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    raw.exec(fixtureSchema([], { traces: ['client_session', 'client_call', 'client_turn'] }));
    raw.exec("INSERT INTO traces (trace_id, ts, model, model_key, outcome) VALUES ('old', 1, 'm', 'm', 'ok');");
    raw.exec('PRAGMA user_version = 14;');
    raw.close();
    expectFixtureGaps(file, ['traces.client_session', 'traces.client_call', 'traces.client_turn']);

    const dash = openDashboardDb(file);
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    const session = '019ad2b3-5c1e-7f00-8a1b-0123456789ab';
    dash.db
      .insert(traces)
      .values([
        traceRow('a', { ts: 10, clientSession: session, clientCall: 'turn', clientTurn: 1 }),
        traceRow('b', { ts: 20, clientSession: session, clientCall: 'side' }),
        traceRow('c', { ts: 30, clientSession: session, clientCall: 'turn', clientTurn: 2 }),
        traceRow('d', { ts: 40 }),
      ])
      .run();
    const newest = dash.sqlite.prepare(
      "SELECT trace_id, client_turn FROM traces WHERE client_session = ? AND client_call = 'turn' ORDER BY ts DESC LIMIT 1",
    );
    expect(newest.get(session)).toEqual({ trace_id: 'c', client_turn: 2 });
    const plan = (
      dash.sqlite
        .prepare(
          "EXPLAIN QUERY PLAN SELECT trace_id FROM traces WHERE client_session = ? AND client_call = 'turn' ORDER BY ts DESC LIMIT 1",
        )
        .all(session) as Array<{ detail: string }>
    )
      .map((row) => row.detail)
      .join(' | ');
    expect(plan).toContain('idx_traces_client_session_ts');
    expect(plan).not.toContain('TEMP B-TREE');
    dash.close();

    const reopened = openDashboardDb(file);
    expect(reopened.db.select().from(traces).all()).toHaveLength(4);
    reopened.close();
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  it('creates the runtime tables', () => {
    const { db, sqlite, close } = openDashboardDb(':memory:');
    db.insert(runtimeProcs).values({ procKey: '1-2', pid: 2, startedAt: 1, firstTs: 1, lastTs: 3 }).run();
    db.insert(runtimeSamples).values({ procKey: '1-2', ts: 3, busy: 1, busyMs: 900, sourceFile: 'f.jsonl' }).run();
    db.insert(runtimeSched)
      .values({ procKey: '1-2', ts: 3, model: 'm', occHist: '[[1,2]]', sourceFile: 'f.jsonl' })
      .run();
    db.insert(runtimeLoads).values({ procKey: '1-2', ts: 2, model: 'm', ms: 12.5, ok: 1, sourceFile: 'f.jsonl' }).run();
    expect(db.select().from(runtimeSamples).all()[0].busyMs).toBe(900);
    expect(db.select().from(runtimeSched).all()[0].occHist).toBe('[[1,2]]');
    expect(db.select().from(runtimeLoads).all()[0].ms).toBe(12.5);
    const indexes = (
      sqlite.prepare("SELECT name FROM sqlite_schema WHERE type = 'index'").all() as Array<{
        name: string;
      }>
    ).map((r) => r.name);
    for (const name of [
      'idx_traces_ts',
      'idx_traces_model_ts',
      'idx_traces_client_session_ts',
      'idx_traces_source_file',
      'idx_runtime_samples_ts',
      'idx_runtime_samples_source_file',
      'idx_runtime_sched_ts',
      'idx_runtime_loads_ts',
      'idx_runtime_gov_proc_ts',
      'idx_runtime_gov_source_file',
    ]) {
      expect(indexes).toContain(name);
    }
    close();
  });

  it('EXPECTED_COLUMNS covers all eight tables', () => {
    expect(Object.keys(EXPECTED_COLUMNS).sort()).toEqual([
      'runtime_files',
      'runtime_gov',
      'runtime_loads',
      'runtime_procs',
      'runtime_samples',
      'runtime_sched',
      'trace_files',
      'traces',
    ]);
    for (const [name, table] of SCHEMA_TABLES) expect(EXPECTED_COLUMNS[name]).toEqual(columnNames(table));
  });

  it('quarantines a db missing the runtime_samples table and rebuilds', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-noruntime-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    raw.exec(fixtureSchema(['runtime_samples']));
    raw.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`);
    raw.close();
    expectFixtureGaps(file, ['runtime_samples']);

    const dash = openDashboardDb(file);
    expect(dash.db.select().from(runtimeSamples).all()).toHaveLength(0);
    dash.close();
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  // Finding 6: a complete current-schema db must open WITHOUT rebuilding — the
  // full signature check must not false-positive on a matching schema.
  it('opens a complete current-schema db without rebuilding', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-complete-'));
    const file = join(d, 'index.db');
    const seed = openDashboardDb(file);
    seed.db
      .insert(traces)
      .values(traceRow('t1', { model: 'keep' }))
      .run();
    seed.close();

    const dash = openDashboardDb(file);
    // No rebuild: the seeded row survives (a rebuild would quarantine to an empty db).
    const rows = dash.db.select().from(traces).all();
    expect(rows).toHaveLength(1);
    expect(rows[0].model).toBe('keep');
    dash.close();

    // Nothing was quarantined.
    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(0);
    rmSync(d, { recursive: true, force: true });
  });

  // Finding E: page-level damage OUTSIDE the schema pages passes round-1's
  // DDL-only open but fails later at query time. quick_check must catch it up
  // front and quarantine+rebuild.
  it('quarantines a db with a corrupt data page and rebuilds a working schema', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-pagecorrupt-'));
    const file = join(d, 'index.db');
    // Grow the file past the header page so real data leaf pages exist.
    const seed = openDashboardDb(file);
    for (let i = 0; i < 500; i++) {
      seed.db
        .insert(traces)
        .values(traceRow(`t${i}`, { ts: i, model: 'x'.repeat(40) }))
        .run();
    }
    seed.close();

    // Overwrite every page after page 1 with garbage: sqlite_master (page 1)
    // stays valid so CREATE TABLE IF NOT EXISTS still no-ops, but the b-tree
    // data pages are corrupt — exactly the case round-1 accepted.
    const buf = readFileSync(file);
    const pageSize = 4096;
    expect(buf.length).toBeGreaterThan(pageSize * 2);
    buf.fill(0xdd, pageSize);
    writeFileSync(file, buf);

    const dash = openDashboardDb(file);
    // Rebuilt empty schema that actually works (SELECT does not throw malformed).
    expect(dash.db.select().from(traces).all()).toHaveLength(0);
    dash.db.insert(traces).values(traceRow('t1')).run();
    expect(dash.db.select().from(traces).all()).toHaveLength(1);
    dash.close();

    // Corrupt file preserved (not silently lost).
    const quarantined = readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'));
    expect(quarantined).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  it('rethrows a non-corruption open error instead of discarding data', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-noopen-'));
    const blocker = join(d, 'blocker');
    writeFileSync(blocker, 'x');
    // Parent path is a file → SQLite cannot open the db (ENOTDIR), a non-corruption error.
    expect(() => openDashboardDb(join(blocker, 'index.db'))).toThrow();
    rmSync(d, { recursive: true, force: true });
  });

  it('rebuilds a version 16 index with residency columns on traces and runtime_loads', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-v16-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    raw.exec(
      fixtureSchema([], {
        traces: ['expert_residency', 'expert_slots', 'residency_deltas'],
        runtime_loads: [
          'residency',
          'expert_slots',
          'expert_count',
          'bank_budget_bytes',
          'live_non_reclaimable_bytes',
          'host_wired_bytes',
          'host_compressor_bytes',
          'host_anonymous_bytes',
          'host_purgeable_bytes',
          'anonymous_need_bytes',
          'self_mlx_bytes',
          'warmup_ms',
          'warmup_steps',
          'warmup_skipped',
          'warmup_reset',
          'warmup_pipelines',
          'warmup_compile_ms',
          'warmup_peak_bytes',
        ],
      }),
    );
    raw.exec('PRAGMA user_version = 16;');
    raw.close();

    const dash = openDashboardDb(file);
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    dash.db
      .insert(traces)
      .values(
        traceRow('t-res', {
          expertResidency: 'host-gate',
          expertSlots: 128,
          residencyDeltas: JSON.stringify({ slotMisses: 12, fillMicros: 4500 }),
        }),
      )
      .run();
    dash.db
      .insert(runtimeLoads)
      .values({
        procKey: '1-2',
        ts: 10,
        model: 'Qwen4-35B-A3B',
        residency: 'host-gate',
        expertSlots: 128,
        expertCount: 256,
        bankBudgetBytes: 12_000_000_000,
        liveNonReclaimableBytes: 18_000_000_000,
        hostWiredBytes: 8_000_000_000,
        hostCompressorBytes: 2_000_000_000,
        hostAnonymousBytes: 9_000_000_000,
        hostPurgeableBytes: 1_000_000_000,
        anonymousNeedBytes: 6_000_000_000,
        selfMlxBytes: 4_000_000_000,
        warmupMs: 1250.5,
        warmupSteps: 4,
        warmupSkipped: 1,
        warmupReset: 0,
        warmupPipelines: 32,
        warmupCompileMs: 900.25,
        warmupPeakBytes: 22_000_000_000,
        sourceFile: 'f.jsonl',
      })
      .run();
    expect(dash.db.select().from(traces).all()[0]).toMatchObject({
      expertResidency: 'host-gate',
      expertSlots: 128,
      residencyDeltas: JSON.stringify({ slotMisses: 12, fillMicros: 4500 }),
    });
    expect(dash.db.select().from(runtimeLoads).all()[0]).toMatchObject({
      residency: 'host-gate',
      expertSlots: 128,
      expertCount: 256,
      bankBudgetBytes: 12_000_000_000,
      warmupCompileMs: 900.25,
      warmupPeakBytes: 22_000_000_000,
    });
    dash.close();
    rmSync(d, { recursive: true, force: true });
  });

  it('rebuilds a version 17 index with v18 telemetry columns and runtime_gov table', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-v17-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    raw.exec(
      fixtureSchema(['runtime_gov'], {
        traces: [
          'slot_reason',
          'setup_ms',
          'decode_elapsed_ms',
          'mem_cache_bytes',
          'error_code',
          'perf_metrics',
          'turn_config_json',
          'perf_detail_json',
        ],
        runtime_procs: [
          'backend',
          'gpu_name',
          'gpu_core_count',
          'apple_gpu_gen',
          'metal_nax',
          'cuda_sm_major',
          'cuda_sm_minor',
          'is_unified_memory',
          'mlx_version',
          'uptime_ms',
        ],
        runtime_samples: [
          'phys_footprint',
          'peak_phys_footprint',
          'swap_used',
          'swap_total',
          'disk_read_bytes',
          'memorystatus_level',
          'free_vram_bytes',
          'dropped',
          'pipelines_created_while_serving',
        ],
        runtime_sched: ['prefill_tokens', 'prefill_micros', 'replans'],
      }),
    );
    raw.exec('PRAGMA user_version = 17;');
    raw.close();

    const dash = openDashboardDb(file);
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);

    dash.db
      .insert(traces)
      .values(
        traceRow('t-v18', {
          slotReason: 'memory',
          setupMs: 12.5,
          decodeElapsedMs: 432.1,
          memCacheBytes: 1_048_576,
          errorCode: 'E_METAL_OOM',
          perfMetrics: 1,
          turnConfigJson: JSON.stringify({ kvFormat: 'int8', paged: true }),
          perfDetailJson: JSON.stringify({
            itlMs: { samples: 4, mean: 12.5, p50: 12, p95: 15, p99: 16, max: 16, stallsOver500Ms: 0 },
          }),
        }),
      )
      .run();
    dash.db
      .insert(runtimeProcs)
      .values({
        procKey: '100-42',
        pid: 42,
        startedAt: 100,
        backend: 'metal',
        gpuName: 'Apple M5 Max',
        gpuCoreCount: 40,
        appleGpuGen: 16,
        metalNax: 1,
        cudaSmMajor: 0,
        cudaSmMinor: 0,
        isUnifiedMemory: 1,
        mlxVersion: '0.30.1',
        firstTs: 100,
        lastTs: 200,
        exitTs: 200,
        uptimeMs: 100,
      })
      .run();
    dash.db
      .insert(runtimeSamples)
      .values({
        procKey: '100-42',
        ts: 150,
        busy: 1,
        physFootprint: 10_000,
        peakPhysFootprint: 12_000,
        swapUsed: 100,
        swapTotal: 1000,
        diskReadBytes: 4096,
        memorystatusLevel: 65,
        freeVramBytes: 0,
        dropped: 2,
        pipelinesCreatedWhileServing: 7,
        sourceFile: 'f.jsonl',
      })
      .run();
    dash.db
      .insert(runtimeSched)
      .values({
        procKey: '100-42',
        ts: 160,
        model: 'm',
        prefillTokens: 2048,
        prefillMicros: 55_000,
        replans: 3,
        sourceFile: 'f.jsonl',
      })
      .run();
    dash.db
      .insert(runtimeGov)
      .values({
        procKey: '100-42',
        ts: 170,
        pressure: 'warning',
        hostPressure: 'normal',
        growthAllowed: 0,
        limitBytes: 100_000,
        chargedBytes: 80_000,
        headroomBytes: 20_000,
        replans: 2,
        resourceSuspensions: 1,
        resourceResumptions: 1,
        resourceTimeouts: 0,
        capacityExhausted: 0,
        metalOutOfMemory: 0,
        publicationsRefused: 3,
        deniedReservations: 4,
        detailJson: JSON.stringify({ decisions: ['shrink_pool'] }),
        sourceFile: 'f.jsonl',
      })
      .run();

    expect(dash.db.select().from(traces).all()[0]).toMatchObject({
      slotReason: 'memory',
      setupMs: 12.5,
      decodeElapsedMs: 432.1,
      memCacheBytes: 1_048_576,
      errorCode: 'E_METAL_OOM',
      perfMetrics: 1,
    });
    expect(dash.db.select().from(runtimeProcs).all()[0]).toMatchObject({
      backend: 'metal',
      gpuName: 'Apple M5 Max',
      gpuCoreCount: 40,
      appleGpuGen: 16,
      metalNax: 1,
      isUnifiedMemory: 1,
      mlxVersion: '0.30.1',
      uptimeMs: 100,
    });
    expect(dash.db.select().from(runtimeSamples).all()[0]).toMatchObject({
      physFootprint: 10_000,
      peakPhysFootprint: 12_000,
      swapUsed: 100,
      swapTotal: 1000,
      diskReadBytes: 4096,
      memorystatusLevel: 65,
      freeVramBytes: 0,
      dropped: 2,
      pipelinesCreatedWhileServing: 7,
    });
    expect(dash.db.select().from(runtimeSched).all()[0]).toMatchObject({
      prefillTokens: 2048,
      prefillMicros: 55_000,
      replans: 3,
    });
    expect(dash.db.select().from(runtimeGov).all()[0]).toMatchObject({
      procKey: '100-42',
      pressure: 'warning',
      hostPressure: 'normal',
      growthAllowed: 0,
      limitBytes: 100_000,
      chargedBytes: 80_000,
      headroomBytes: 20_000,
      publicationsRefused: 3,
      deniedReservations: 4,
      detailJson: JSON.stringify({ decisions: ['shrink_pool'] }),
    });

    const plan = (
      dash.sqlite
        .prepare('EXPLAIN QUERY PLAN SELECT ts FROM runtime_gov WHERE proc_key = ? ORDER BY ts DESC LIMIT 1')
        .all('100-42') as Array<{ detail: string }>
    )
      .map((r) => r.detail)
      .join(' | ');
    expect(plan).toContain('idx_runtime_gov_proc_ts');

    dash.close();

    // Reopening validates in place without a second quarantine.
    const second = openDashboardDb(file);
    expect(second.db.select().from(runtimeGov).all()).toHaveLength(1);
    second.close();
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });

  it('rebuilds a version 18 index with v19 timing columns', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-v18-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    raw.exec(
      fixtureSchema([], {
        traces: ['preflight_ms', 'server_prep_ms', 'native_first_token_ms', 'start_to_first_token_ms'],
      }),
    );
    raw.exec('PRAGMA user_version = 18;');
    raw.close();

    const dash = openDashboardDb(file);
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);

    dash.db
      .insert(traces)
      .values(
        traceRow('t-v19', {
          preflightMs: 12.5,
          serverPrepMs: 34.25,
          nativeFirstTokenMs: 210.5,
          startToFirstTokenMs: 269.75,
        }),
      )
      .run();

    expect(dash.db.select().from(traces).all()[0]).toMatchObject({
      preflightMs: 12.5,
      serverPrepMs: 34.25,
      nativeFirstTokenMs: 210.5,
      startToFirstTokenMs: 269.75,
    });
    dash.close();
    rmSync(d, { recursive: true, force: true });
  });

  it('rebuilds a version 19 index with v20 always-on telemetry columns on traces, runtime_procs, and runtime_samples', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-v19-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    raw.exec(
      fixtureSchema([], {
        traces: [
          'proc_key',
          'start_ts',
          'first_token_ts',
          'prefix_match_source',
          'prefix_prompt_diverged',
          'prefix_diverge_msg_index',
        ],
        runtime_procs: ['git_sha', 'env_flags_json'],
        runtime_samples: [
          'host_available_bytes',
          'host_wired_bytes',
          'host_compressor_bytes',
          'thermal_state',
          'low_power_mode',
        ],
      }),
    );
    raw.exec('PRAGMA user_version = 19;');
    raw.close();

    const dash = openDashboardDb(file);
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);

    dash.db
      .insert(traces)
      .values(
        traceRow('t-v20', {
          procKey: '1700000000000-4242',
          startTs: 1700000001000,
          firstTokenTs: 1700000001320,
          prefixMatchSource: 'ram_state',
          prefixPromptDiverged: 'message',
          prefixDivergeMsgIndex: 4,
        }),
      )
      .run();
    dash.db
      .insert(runtimeProcs)
      .values({
        procKey: '1700000000000-4242',
        pid: 4242,
        startedAt: 1700000000000,
        gitSha: 'abcdef0123456789',
        envFlagsJson: JSON.stringify({ MLX_KV_FORMAT: 'int8', MLX_PAGED_PREFILL_CHUNK: 2048 }),
        firstTs: 1700000000000,
        lastTs: 1700000005000,
      })
      .run();
    dash.db
      .insert(runtimeSamples)
      .values({
        procKey: '1700000000000-4242',
        ts: 1700000002000,
        busy: 1,
        hostAvailableBytes: 32_000_000_000,
        hostWiredBytes: 18_000_000_000,
        hostCompressorBytes: 4_000_000_000,
        thermalState: 'fair',
        lowPowerMode: 1,
        sourceFile: 'f.jsonl',
      })
      .run();

    expect(dash.db.select().from(traces).all()[0]).toMatchObject({
      procKey: '1700000000000-4242',
      startTs: 1700000001000,
      firstTokenTs: 1700000001320,
      prefixMatchSource: 'ram_state',
      prefixPromptDiverged: 'message',
      prefixDivergeMsgIndex: 4,
    });
    expect(dash.db.select().from(runtimeProcs).all()[0]).toMatchObject({
      gitSha: 'abcdef0123456789',
      envFlagsJson: JSON.stringify({ MLX_KV_FORMAT: 'int8', MLX_PAGED_PREFILL_CHUNK: 2048 }),
    });
    expect(dash.db.select().from(runtimeSamples).all()[0]).toMatchObject({
      hostAvailableBytes: 32_000_000_000,
      hostWiredBytes: 18_000_000_000,
      hostCompressorBytes: 4_000_000_000,
      thermalState: 'fair',
      lowPowerMode: 1,
    });
    dash.close();
    rmSync(d, { recursive: true, force: true });
  });

  it('rebuilds a version 20 database and persists own_prefill_ms on traces', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-v20-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    raw.exec(fixtureSchema([], { traces: ['own_prefill_ms'] }));
    raw.exec('PRAGMA user_version = 20;');
    raw.close();

    const dash = openDashboardDb(file);
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    const cols = (dash.sqlite.prepare('PRAGMA table_info(traces)').all() as Array<{ name: string }>).map((c) => c.name);
    expect(cols).toContain('own_prefill_ms');

    dash.db
      .insert(traces)
      .values(traceRow('t-v21-gpu', { prefillMs: 2000, ownPrefillMs: 420.5, prefillTokens: 4096 }))
      .run();
    dash.db
      .insert(traces)
      .values(traceRow('t-v21-wall', { prefillMs: 1200, ownPrefillMs: null, prefillTokens: 2048 }))
      .run();

    const rows = dash.db.select().from(traces).all();
    expect(rows.find((r) => r.traceId === 't-v21-gpu')).toMatchObject({
      prefillMs: 2000,
      ownPrefillMs: 420.5,
      prefillTokens: 4096,
    });
    expect(rows.find((r) => r.traceId === 't-v21-wall')).toMatchObject({
      prefillMs: 1200,
      ownPrefillMs: null,
      prefillTokens: 2048,
    });
    dash.close();
    rmSync(d, { recursive: true, force: true });
  });

  it('rebuilds a version 21 database and persists mem_kv_pool on runtime_samples', () => {
    const d = mkdtempSync(join(tmpdir(), 'dash-v21-'));
    const file = join(d, 'index.db');
    const raw = new DatabaseSync(file);
    raw.exec(fixtureSchema([], { runtime_samples: ['mem_kv_pool'] }));
    raw.exec('PRAGMA user_version = 21;');
    raw.close();

    const dash = openDashboardDb(file);
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    const cols = (dash.sqlite.prepare('PRAGMA table_info(runtime_samples)').all() as Array<{ name: string }>).map(
      (c) => c.name,
    );
    expect(cols).toContain('mem_kv_pool');

    dash.db
      .insert(runtimeSamples)
      .values([
        { procKey: '100-42', ts: 1, busy: 1, memActive: 10, memKvPool: 25_000_000_000, sourceFile: 'f.jsonl' },
        { procKey: '100-42', ts: 2, busy: 0, memActive: 10, memKvPool: 0, sourceFile: 'f.jsonl' },
        { procKey: '100-42', ts: 3, busy: 0, memActive: 10, sourceFile: 'f.jsonl' },
      ])
      .run();

    expect(
      dash.db
        .select()
        .from(runtimeSamples)
        .all()
        .map((row) => [row.ts, row.memKvPool]),
    ).toEqual([
      [1, 25_000_000_000],
      [2, 0],
      [3, null],
    ]);
    dash.close();

    // Reopening validates in place without a second quarantine.
    const reopened = openDashboardDb(file);
    expect(reopened.db.select().from(runtimeSamples).all()).toHaveLength(3);
    reopened.close();
    expect(readdirSync(d).filter((n) => n.startsWith('index.db.corrupt-'))).toHaveLength(1);
    rmSync(d, { recursive: true, force: true });
  });
});
