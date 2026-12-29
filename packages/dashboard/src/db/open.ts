import { existsSync, renameSync, rmSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';

import { getTableColumns, getTableName } from 'drizzle-orm';
import { drizzle, type NodeSQLiteDatabase } from 'drizzle-orm/node-sqlite';

import { prepareTraceTotals } from '../trace-totals/store.js';
import { ALL_TABLES } from './schema.js';

export interface DashboardDb {
  db: NodeSQLiteDatabase;
  sqlite: DatabaseSync;
  close: () => void;
}

/**
 * On-disk schema revision. Bump on every DDL change: an existing db stamped
 * with an older version (or never stamped, i.e. 0) is quarantined+rebuilt
 * rather than migrated in place. The index is disposable and repopulated from
 * JSONL on boot, so a rebuild never loses source-of-truth data.
 *
 * The totals tables (`trace-totals/store.ts`) are not part of it: they have a
 * version of their own and are filled again from `traces`, not from JSONL.
 */
export const SCHEMA_VERSION = 22;

const DDL = `
CREATE TABLE IF NOT EXISTS traces (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  trace_id TEXT NOT NULL UNIQUE,
  session_id TEXT,
  client_session TEXT,
  client_call TEXT,
  client_turn INTEGER,
  ts INTEGER NOT NULL,
  start_ts INTEGER,
  first_token_ts INTEGER,
  pid INTEGER,
  proc_key TEXT,
  model TEXT,
  model_id TEXT,
  model_type TEXT,
  model_key TEXT NOT NULL,
  outcome TEXT NOT NULL,
  error_kind TEXT,
  error_code TEXT,
  fail_phase TEXT,
  endpoint TEXT,
  stream INTEGER,
  dispatch TEXT,
  ttft_ms REAL,
  native_first_token_ms REAL,
  start_to_first_token_ms REAL,
  prefill_ms REAL,
  own_prefill_ms REAL,
  prefill_tokens INTEGER,
  decode_tps REAL,
  mtp_cycles INTEGER,
  mtp_mean_accepted REAL,
  mtp_mean_drafts REAL,
  mtp_mean_depth REAL,
  mtp_accept_by_pos TEXT,
  duration_ms REAL,
  queue_ms REAL,
  load_wait_ms REAL,
  resolve_ms REAL,
  pre_dispatch_ms REAL,
  preflight_ms REAL,
  server_prep_ms REAL,
  wait_ms REAL,
  slot_ms REAL,
  slot_reason TEXT,
  prepare_ms REAL,
  setup_ms REAL,
  decode_elapsed_ms REAL,
  finish_reason TEXT,
  prompt_tokens INTEGER,
  prompt_system INTEGER,
  prompt_tools INTEGER,
  prompt_user INTEGER,
  prompt_thinking INTEGER,
  prompt_text INTEGER,
  prompt_tool_calls INTEGER,
  prompt_tool_results INTEGER,
  prompt_images INTEGER,
  cached_tokens INTEGER,
  prefix_match_source TEXT,
  prefix_prompt_diverged TEXT,
  prefix_diverge_msg_index INTEGER,
  output_tokens INTEGER,
  reasoning_tokens INTEGER,
  prefill_done_tokens INTEGER,
  ctx_window INTEGER,
  tool_count INTEGER,
  tool_call_count INTEGER,
  image_count INTEGER,
  concurrency INTEGER,
  concurrency_peak INTEGER,
  mem_active_bytes INTEGER,
  mem_peak_bytes INTEGER,
  mem_cache_bytes INTEGER,
  pipelines_created INTEGER,
  pipeline_create_ms REAL,
  cold_hits INTEGER,
  cold_misses INTEGER,
  cold_bytes_written INTEGER,
  cold_bytes_restored INTEGER,
  cold_root TEXT,
  cold_enabled INTEGER,
  state_tier TEXT,
  cold_enqueued INTEGER,
  cold_queue_drops INTEGER,
  cold_evictions INTEGER,
  cold_corruptions INTEGER,
  cold_corruptions_total INTEGER,
  cold_queue_drops_total INTEGER,
  cold_write_errors INTEGER,
  cold_write_errors_total INTEGER,
  cold_restore_declines INTEGER,
  cold_sidecar_capture_reached INTEGER,
  cold_sidecar_chain_empty INTEGER,
  cold_sidecar_boundary_skips INTEGER,
  cold_sidecar_already_persisted INTEGER,
  cold_sidecar_enqueued INTEGER,
  cold_sidecar_queue_drops INTEGER,
  cold_sidecar_installed INTEGER,
  expert_residency TEXT,
  expert_slots INTEGER,
  residency_deltas TEXT,
  perf_metrics INTEGER,
  turn_config_json TEXT,
  perf_detail_json TEXT,
  source_file TEXT
);

CREATE TABLE IF NOT EXISTS trace_files (
  name TEXT PRIMARY KEY,
  last_ingested_mtime INTEGER NOT NULL,
  last_ingested_size INTEGER NOT NULL,
  consumed INTEGER NOT NULL,
  tail TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_files (
  name TEXT PRIMARY KEY,
  last_ingested_mtime INTEGER NOT NULL,
  last_ingested_size INTEGER NOT NULL,
  consumed INTEGER NOT NULL,
  tail TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_procs (
  proc_key TEXT PRIMARY KEY,
  pid INTEGER NOT NULL,
  started_at INTEGER NOT NULL,
  host TEXT,
  version TEXT,
  port INTEGER,
  chip TEXT,
  wired_limit_bytes INTEGER,
  total_mem_bytes INTEGER,
  backend TEXT,
  gpu_name TEXT,
  gpu_core_count INTEGER,
  apple_gpu_gen INTEGER,
  metal_nax INTEGER,
  cuda_sm_major INTEGER,
  cuda_sm_minor INTEGER,
  is_unified_memory INTEGER,
  mlx_version TEXT,
  git_sha TEXT,
  env_flags_json TEXT,
  first_ts INTEGER NOT NULL,
  last_ts INTEGER NOT NULL,
  exit_ts INTEGER,
  uptime_ms INTEGER
);

CREATE TABLE IF NOT EXISTS runtime_samples (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  proc_key TEXT NOT NULL,
  ts INTEGER NOT NULL,
  dt_ms INTEGER,
  busy INTEGER NOT NULL,
  busy_ms INTEGER,
  health TEXT,
  mem_active INTEGER,
  mem_peak INTEGER,
  mem_cache INTEGER,
  mem_kv_pool INTEGER,
  rss INTEGER,
  phys_footprint INTEGER,
  peak_phys_footprint INTEGER,
  swap_used INTEGER,
  swap_total INTEGER,
  disk_read_bytes INTEGER,
  memorystatus_level INTEGER,
  free_vram_bytes INTEGER,
  host_available_bytes INTEGER,
  host_wired_bytes INTEGER,
  host_compressor_bytes INTEGER,
  thermal_state TEXT,
  low_power_mode INTEGER,
  in_flight INTEGER,
  queued INTEGER,
  resident INTEGER,
  d_ok INTEGER,
  d_error INTEGER,
  d_cancelled INTEGER,
  d_out_tokens INTEGER,
  d_rejected INTEGER,
  dropped INTEGER,
  pipelines_created_while_serving INTEGER,
  loading_ms INTEGER,
  waiting_ms INTEGER,
  prepare_ms INTEGER,
  prefill_ms INTEGER,
  decode_ms INTEGER,
  running_ms INTEGER,
  rate_out_tokens INTEGER,
  rate_out_ms INTEGER,
  rate_prefill_tokens INTEGER,
  rate_prefill_ms INTEGER,
  source_file TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_sched (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  proc_key TEXT NOT NULL,
  ts INTEGER NOT NULL,
  model TEXT NOT NULL,
  block_capacity INTEGER,
  allocated_blocks INTEGER,
  free_blocks INTEGER,
  reclaimable_blocks INTEGER,
  watermark_blocks INTEGER,
  reserved_blocks INTEGER,
  memory_capacity_bytes INTEGER,
  memory_watermark_bytes INTEGER,
  reserved_block_bytes INTEGER,
  reserved_state_bytes INTEGER,
  global_steps INTEGER,
  admitted INTEGER,
  completed INTEGER,
  max_batch_occupancy INTEGER,
  fused_greedy_epilogue_steps INTEGER,
  admission_deferred_blocks INTEGER,
  admission_deferred_state INTEGER,
  rows_alloc_evicted INTEGER,
  preemptions INTEGER,
  preemptions_recompute INTEGER,
  preemptions_ssd INTEGER,
  ssd_restore_waiting INTEGER,
  ssd_restore_bytes INTEGER,
  ssd_restore_wait_ms REAL,
  prefill_tokens INTEGER,
  prefill_micros INTEGER,
  replans INTEGER,
  turns INTEGER,
  occ_hist TEXT,
  source_file TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_loads (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  proc_key TEXT NOT NULL,
  ts INTEGER NOT NULL,
  model TEXT NOT NULL,
  model_type TEXT,
  capability TEXT,
  ms REAL,
  ok INTEGER,
  residency TEXT,
  expert_slots INTEGER,
  expert_count INTEGER,
  bank_budget_bytes INTEGER,
  live_non_reclaimable_bytes INTEGER,
  host_wired_bytes INTEGER,
  host_compressor_bytes INTEGER,
  host_anonymous_bytes INTEGER,
  host_purgeable_bytes INTEGER,
  anonymous_need_bytes INTEGER,
  self_mlx_bytes INTEGER,
  warmup_ms REAL,
  warmup_steps INTEGER,
  warmup_skipped INTEGER,
  warmup_reset INTEGER,
  warmup_pipelines INTEGER,
  warmup_compile_ms REAL,
  warmup_peak_bytes INTEGER,
  source_file TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_gov (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  proc_key TEXT NOT NULL,
  ts INTEGER NOT NULL,
  pressure TEXT NOT NULL,
  host_pressure TEXT NOT NULL,
  growth_allowed INTEGER NOT NULL,
  limit_bytes INTEGER NOT NULL,
  charged_bytes INTEGER NOT NULL,
  headroom_bytes INTEGER NOT NULL,
  replans INTEGER NOT NULL,
  resource_suspensions INTEGER NOT NULL,
  resource_resumptions INTEGER NOT NULL,
  resource_timeouts INTEGER NOT NULL,
  capacity_exhausted INTEGER NOT NULL,
  metal_out_of_memory INTEGER NOT NULL,
  publications_refused INTEGER NOT NULL,
  denied_reservations INTEGER NOT NULL,
  detail_json TEXT,
  source_file TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces (ts);
CREATE INDEX IF NOT EXISTS idx_traces_model_ts ON traces (model_key, ts);
CREATE INDEX IF NOT EXISTS idx_traces_session_id ON traces (session_id);
CREATE INDEX IF NOT EXISTS idx_traces_client_session_ts ON traces (client_session, ts);
CREATE INDEX IF NOT EXISTS idx_traces_cold_root ON traces (cold_root);
CREATE INDEX IF NOT EXISTS idx_traces_source_file ON traces (source_file);
CREATE INDEX IF NOT EXISTS idx_runtime_samples_ts ON runtime_samples (ts);
CREATE INDEX IF NOT EXISTS idx_runtime_samples_source_file ON runtime_samples (source_file);
CREATE INDEX IF NOT EXISTS idx_runtime_sched_ts ON runtime_sched (ts);
CREATE INDEX IF NOT EXISTS idx_runtime_loads_ts ON runtime_loads (ts);
CREATE INDEX IF NOT EXISTS idx_runtime_gov_proc_ts ON runtime_gov (proc_key, ts);
CREATE INDEX IF NOT EXISTS idx_runtime_gov_source_file ON runtime_gov (source_file);
`;

/** Lower-cased fragments of SQLite errors that mean the file on disk is not a usable database. */
const CORRUPTION_TEXT = ['not a database', 'malformed', 'disk image', 'corrupt'];

/** Lower-cased fragments of SQLite DDL errors that mean the on-disk schema predates this build. */
const SCHEMA_MISMATCH_TEXT = ['no such table', 'no such column', 'has no column named'];

function errorTextHasAny(err: unknown, fragments: readonly string[]): boolean {
  const text = (err instanceof Error ? err.message : String(err)).toLowerCase();
  return fragments.some((fragment) => text.includes(fragment));
}

function isCorruptionError(err: unknown): boolean {
  return errorTextHasAny(err, CORRUPTION_TEXT);
}

function isSchemaMismatchError(err: unknown): boolean {
  return errorTextHasAny(err, SCHEMA_MISMATCH_TEXT);
}

/** An existing db whose pages are damaged or whose schema is older than this
 * build expects. Both are unrecoverable for a disposable index → rebuild. */
class RebuildRequiredError extends Error {}

/**
 * Reject an existing db this build cannot safely use:
 *  - `quick_check` catches page-level damage OUTSIDE the schema pages. The DDL
 *    only no-ops on an existing schema and never walks data leaf pages, so such
 *    damage would otherwise slip past open and throw later at query time.
 *  - `user_version` other than SCHEMA_VERSION means a foreign schema — older
 *    (e.g. a `traces` table predating model_key) OR newer (a future schema
 *    this build predates). The index is disposable and rebuilt from JSONL, so an
 *    exact match is required; anything else is rebuilt rather than opened blind.
 * A non-database file makes `quick_check` throw "file is not a database", which
 * the caller treats as corruption; both routes lead to quarantine+rebuild.
 */
function assertUsableSchema(sqlite: DatabaseSync): void {
  const check = sqlite.prepare('PRAGMA quick_check').get() as { quick_check?: unknown } | undefined;
  const status = typeof check?.quick_check === 'string' ? check.quick_check : '';
  if (status.toLowerCase() !== 'ok') {
    throw new RebuildRequiredError(`quick_check failed: ${status || 'no result'}`);
  }
  const uv = sqlite.prepare('PRAGMA user_version').get() as { user_version?: unknown } | undefined;
  const version = typeof uv?.user_version === 'number' ? uv.user_version : 0;
  if (version !== SCHEMA_VERSION) {
    throw new RebuildRequiredError(`schema version ${version} != ${SCHEMA_VERSION}`);
  }
}

/**
 * Complete expected column set per table, derived straight from the drizzle
 * schema so a column added to `schema.ts` (without a matching SCHEMA_VERSION
 * bump) is automatically part of this open-time contract. Keys are the SQLite
 * table names; values the full set of DB column names each must carry.
 */
export const EXPECTED_COLUMNS: Record<string, string[]> = Object.fromEntries(
  ALL_TABLES.map((table) => [getTableName(table), Object.values(getTableColumns(table)).map((c) => c.name)]),
);

/**
 * Verify every expected table carries every expected column on the UNTOUCHED
 * pre-existing db — this MUST run BEFORE the DDL. A matching `user_version` alone
 * does not prove the schema: `CREATE TABLE IF NOT EXISTS` recreates a dropped
 * table EMPTY and no-ops over a table missing a newer column, so a signature
 * check run after the DDL would inspect a state the DDL just fabricated (and the
 * watermark-gated ingest would never re-populate a silently recreated table).
 * `PRAGMA table_info` touches only the schema, never data; a missing table
 * returns zero rows (every column absent). Any gap → quarantine+rebuild.
 */
function assertSchemaSignature(sqlite: DatabaseSync): void {
  for (const [table, expected] of Object.entries(EXPECTED_COLUMNS)) {
    // `PRAGMA table_info` reports the columns of a VIEW and of an FTS5 VIRTUAL
    // table too, so either could clear the column check and then wedge startup
    // (`CREATE INDEX` throws "views may not be indexed" / "virtual tables may not
    // be indexed", both outside the rebuildable set). `sqlite_schema.type` cannot
    // tell them apart — it reports a virtual table as `'table'`. `PRAGMA
    // table_list` exposes a distinct `type` (ordinary → `'table'`, FTS5 →
    // `'virtual'`, its shadow tables → `'shadow'`, view → `'view'`), so requiring
    // `'table'` rejects virtual/shadow/view in one check; a missing object returns
    // undefined → rebuild (same path as before). Table names are fixed internal
    // constants, never user input — safe to inline.
    const meta = sqlite.prepare(`PRAGMA table_list(${table})`).get() as { type?: unknown } | undefined;
    if (meta?.type !== 'table') {
      const actualType = typeof meta?.type === 'string' ? meta.type : 'missing';
      throw new RebuildRequiredError(`schema signature mismatch: ${table} is ${actualType}, expected a table`);
    }
    // Table names are fixed internal constants, never user input — safe to inline.
    const rows = sqlite.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name?: unknown }>;
    const actual = new Set(rows.map((r) => (typeof r.name === 'string' ? r.name : '')));
    for (const col of expected) {
      if (!actual.has(col)) {
        throw new RebuildRequiredError(`schema signature mismatch: ${table}.${col} missing`);
      }
    }
  }
}

function openWithSchema(path: string): DatabaseSync {
  // Only validate a file that already existed; a fresh (or quarantined-then-
  // reopened) path starts empty and is bootstrapped below.
  const preExisting = path !== ':memory:' && existsSync(path);
  const sqlite = new DatabaseSync(path);
  try {
    // Validate the UNTOUCHED pre-existing db BEFORE any DDL: `CREATE TABLE IF NOT
    // EXISTS` would recreate a dropped table empty (masking data loss) or no-op
    // over a table missing a newer column, so a post-DDL probe inspects a
    // fabricated state. A fresh or just-rebuilt path (preExisting === false)
    // carries no drift and skips straight to DDL bootstrap.
    if (preExisting) {
      assertUsableSchema(sqlite);
      assertSchemaSignature(sqlite);
    }
    sqlite.exec(DDL);
    sqlite.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`);
    prepareTraceTotals(sqlite);
  } catch (err) {
    try {
      sqlite.close();
    } catch {
      // Already unusable; nothing to salvage.
    }
    throw err;
  }
  return sqlite;
}

/**
 * Rename the corrupt db and its `-wal`/`-shm` sidecars aside (never silently
 * lost) so a fresh empty database can take the path. A sidecar we cannot rename
 * is removed instead — leaving a stale WAL beside a new db would re-corrupt it.
 */
function quarantineDbFiles(path: string): void {
  const stamp = Date.now();
  for (const suffix of ['', '-wal', '-shm']) {
    const p = path + suffix;
    if (!existsSync(p)) continue;
    try {
      renameSync(p, `${p}.corrupt-${stamp}`);
    } catch {
      try {
        rmSync(p, { force: true });
      } catch {
        // Best effort: fall through and let the reopen surface any real error.
      }
    }
  }
}

/**
 * Open (and bootstrap) the disposable SQLite index used by the dashboard.
 *
 * The schema is created idempotently via CREATE TABLE IF NOT EXISTS, so deleting
 * the file loses nothing — it is rebuilt from JSONL on next open. Pass ':memory:'
 * for an ephemeral in-process index.
 *
 * The index is disposable, so a file that cannot back the current schema must
 * not block startup. Three cases quarantine the file aside and recreate an
 * empty schema for boot ingest to repopulate: non-SQLite bytes / a malformed db
 * (corruption), page-level damage a `quick_check` flags on open, and an
 * older/incompatible on-disk schema (`user_version` below SCHEMA_VERSION, or a
 * DDL that references a column an earlier build never created). Non-recoverable
 * errors (permission, unrelated I/O) are rethrown — not a reason to discard data.
 */
export function openDashboardDb(path: string): DashboardDb {
  let sqlite: DatabaseSync;
  try {
    sqlite = openWithSchema(path);
  } catch (err) {
    const rebuildable = err instanceof RebuildRequiredError || isCorruptionError(err) || isSchemaMismatchError(err);
    if (path === ':memory:' || !rebuildable) throw err;
    quarantineDbFiles(path);
    sqlite = openWithSchema(path);
  }
  const db = drizzle({ client: sqlite });
  return {
    db,
    sqlite,
    close: () => sqlite.close(),
  };
}
