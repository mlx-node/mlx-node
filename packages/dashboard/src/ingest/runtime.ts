/**
 * Ingest of the inference runtime series (`metrics/runtime/<date>-<pid>.jsonl`)
 * into the `runtime_*` tables. Same root guards, retention prune and
 * tail-incremental read as the trace ingest. `live-*.json` heartbeats are not
 * sources here; the live watcher reads them.
 */

import { existsSync, lstatSync, readdirSync, unlinkSync, type Stats } from 'node:fs';
import { join } from 'node:path';
import type { StatementSync } from 'node:sqlite';

import { eq } from 'drizzle-orm';

import type { DashboardDb } from '../db/open.js';
import { runtimeFiles, runtimeGov, runtimeLoads, runtimeProcs, runtimeSamples, runtimeSched } from '../db/schema.js';
import { metricsRuntimeDir } from '../paths.js';
import {
  liveSourceNames,
  parseJsonObjectLine,
  readJsonlIncrement,
  statJsonlEntries,
  type JsonlMark,
} from './jsonl-tail.js';
import { EXPERT_RESIDENCIES } from './traces.js';

export interface RuntimeIngestResult {
  files: number;
  records: number;
  pruned: number;
  warnings: string[];
}

export const RUNTIME_RETENTION_DAYS = 14;
const DAY_MS = 86_400_000;
const OCC_HIST_MAX = 512;
const GOV_ACCOUNTS_MAX = 32;
const GOV_SCHEDULERS_MAX = 16;
const GOV_WIDTHS_MAX = 64;
const GOV_DECISIONS_MAX = 32;
const GOV_DECISION_LEN_MAX = 240;
const GOV_DETAIL_MAX_BYTES = 32 * 1024;
const GIT_SHA_MIN = 7;
const GIT_SHA_MAX = 40;
const ENV_FLAGS_MAX_BYTES = 1024;

export type EnvFlagSpec = 'boolean' | 'number' | readonly string[];

export const ALLOWLISTED_PERF_ENV_SCHEMA: Readonly<Record<string, EnvFlagSpec>> = {
  MLX_QWEN4_METAL_PREFILL_PASS_MS: 'number',
  MLX_QWEN4_CUDA_PREFILL_PASS_MS: 'number',
  MLX_QWEN4_KV_FORMAT: ['bf16', 'int8', 'nvfp4', 'auto'],
  MLX_QWEN4_MAX_LANES: 'number',
  MLX_QWEN4_PAGED: 'boolean',
  MLX_QWEN4_CUDA_FAST: 'boolean',
  MLX_QWEN4_SSD_KV: 'boolean',
  MLX_QWEN4_SSD_KV_LAYER_PREFILL: 'boolean',
  MLX_QWEN4_SSD_KV_HOT_SLOTS: 'number',
  MLX_QWEN4_SSD_KV_EVICT: ['lru', 'clock'],
  MLX_QWEN4_SSD_KV_PREFETCH: ['auto', '1', 'true', 'yes', 'on', 'step_ahead', '0', 'false', 'no', 'off'],
  MLX_QWEN4_PREFILL_CHUNK: 'number',
  MLX_QWEN4_PREFIX_STATE_FP32: 'boolean',
  MLX_QWEN4_TREE: 'boolean',
  MLX_QWEN4_GPU_TREE: 'boolean',
  MLX_QWEN4_MULTI_LANE_TREE: 'boolean',
  MLX_QWEN4_TREE_MAX_NODES: 'number',
  MLX_QWEN4_TREE_MIN_NODES: 'number',
  MLX_QWEN4_PREFILL_MOE_LEGACY: 'boolean',
  MLX_DFLASH2_DRAFT_LM_HEAD_Q4: 'boolean',
  MLX_SCHED_MAX_NUM_SEQS: 'number',
  MLX_SCHED_WATERMARK_FRACTION: 'number',
  MLX_SCHED_LONG_PREFILL_TOKENS: 'number',
  MLX_SERVE_FORCE_SERIAL: 'boolean',
  MLX_PAGED_PER_SEQ_CTX: 'boolean',
  MLX_PERSIST_PAGED_CACHE: 'boolean',
  MLX_ENABLE_TF32: 'boolean',
  MLX_MTP_ADAPTIVE_DEPTH_MODE: ['throughput', 'expected-value', 'expected_value', 'ev'],
  MLX_MTP_CHAINED_CYCLES: 'boolean',
  MLX_GOVERNOR_PHYS_FOOTPRINT_GATE: 'boolean',
  MLX_PROFILE_DECODE: 'boolean',
  MLX_AGENT_METRICS: 'boolean',
  MLX_PIPELINE_COUNTER: 'boolean',
};

const SORTED_PERF_ENV_KEYS: readonly string[] = Object.keys(ALLOWLISTED_PERF_ENV_SCHEMA).sort();

const HEALTH = ['ok', 'loading', 'degraded', 'error'];
const HOSTS = ['serve', 'launch', 'desktop', 'embedded'];
const CAPABILITIES = ['chat', 'audio', 'rerank', 'decision', 'image'];
const GOVERNOR_PRESSURES = ['normal', 'warning', 'critical'];
export const THERMAL_STATES = ['nominal', 'fair', 'serious', 'critical'] as const;

type Rec = Record<string, unknown>;
type Bind = number | string | null;

function num(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function nonNeg(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

function nonNegInt(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function str(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function nonEmpty(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null;
}

function member(value: unknown, allowed: readonly string[]): string | null {
  return typeof value === 'string' && allowed.includes(value) ? value : null;
}

function flag(value: unknown): number | null {
  return typeof value === 'boolean' ? (value ? 1 : 0) : null;
}

function isObj(value: unknown): value is Rec {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Validate a 7..=40 char lowercase ASCII hex git commit hash. */
export function gitShaOrNull(value: unknown): string | null {
  if (typeof value !== 'string' || value.length < GIT_SHA_MIN || value.length > GIT_SHA_MAX) return null;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const digit = c >= 48 && c <= 57;
    const lowerHex = c >= 97 && c <= 102;
    if (!digit && !lowerHex) return null;
  }
  return value;
}

/** Extract allowlisted `MLX_*` perf-tuning env flags strictly validated per key, sorted deterministically. */
export function pickEnvFlags(value: unknown): Record<string, string | number | boolean> | null {
  if (!isObj(value)) return null;
  const out: Record<string, string | number | boolean> = {};
  let count = 0;
  for (const key of SORTED_PERF_ENV_KEYS) {
    if (!Object.hasOwn(ALLOWLISTED_PERF_ENV_SCHEMA, key) || !Object.hasOwn(value, key)) continue;
    const spec = ALLOWLISTED_PERF_ENV_SCHEMA[key];
    const raw = value[key];
    if (spec === 'boolean') {
      if (typeof raw === 'boolean') {
        out[key] = raw;
        count++;
      }
    } else if (spec === 'number') {
      if (typeof raw === 'number' && Number.isFinite(raw)) {
        out[key] = raw === 0 ? 0 : raw;
        count++;
      }
    } else if (Array.isArray(spec)) {
      if (typeof raw === 'string') {
        const normalized = raw.trim().toLowerCase();
        if (spec.includes(normalized)) {
          out[key] = normalized;
          count++;
        }
      }
    }
  }
  return count > 0 ? out : null;
}

/** Validate and serialize `envFlags` in sorted key order, capped at <= 1024 bytes; returns null when empty/oversized. */
export function envFlagsJsonOrNull(value: unknown): string | null {
  const picked = pickEnvFlags(value);
  if (picked === null) return null;
  const json = JSON.stringify(picked);
  return Buffer.byteLength(json) <= ENV_FLAGS_MAX_BYTES ? json : null;
}

/** Parse and re-validate a stored `env_flags_json` string; returns null when absent, oversized, or invalid. */
export function parseEnvFlags(text: unknown): Record<string, string | number | boolean> | null {
  if (typeof text !== 'string' || Buffer.byteLength(text) > ENV_FLAGS_MAX_BYTES) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  const picked = pickEnvFlags(parsed);
  if (picked === null) return null;
  return Buffer.byteLength(JSON.stringify(picked)) <= ENV_FLAGS_MAX_BYTES ? picked : null;
}

function shortText(value: unknown, maxLen: number): string | null {
  if (typeof value !== 'string') return null;
  const cleaned = value.replace(/[\r\n]+/g, ' ').trim();
  if (cleaned.length === 0 || cleaned.length > maxLen) return null;
  return cleaned;
}

function pickGapCause(value: unknown): { gaps: number; ms: number } | null {
  if (!isObj(value)) return null;
  const gaps = nonNegInt(value.gaps);
  const ms = nonNeg(value.ms);
  return gaps !== null && ms !== null ? { gaps, ms } : null;
}

const DFLASH2_NUMERIC_FIELDS = [
  'entries',
  'bytes',
  'checkpointEntries',
  'checkpointBytes',
  'inUse',
  'evictions',
  'checkpointEvictions',
  'diskEntries',
  'diskBytes',
  'offloads',
  'offloadFailures',
  'invalidations',
  'diskPromotions',
  'diskPromotionsSkipped',
  'diskStatePublications',
  'checkpointPublications',
  'replayStatePublications',
  'junctionMaterializations',
  'checkpointPublicationFailures',
  'replayStatePublicationFailures',
  'junctionMaterializationFailures',
  'deduplicatedStatePublications',
  'recycledStatePublications',
  'checkpointRetirements',
  'lazyJunctions',
] as const;

const SCHED_SNAP_INT_FIELDS = [
  'modelId',
  'queued',
  'waitingResources',
  'waitingPrefix',
  'prefilling',
  'decoding',
  'prefillBatches',
  'prefillRows',
  'decodeBatches',
  'prefillUnits',
  'boundCuts',
  'replans',
] as const;

function pickGovScheduler(value: unknown): Rec | null {
  if (!isObj(value)) return null;
  const out: Rec = {};
  const model = shortText(value.model, 128);
  if (model !== null) out.model = model;
  for (const key of SCHED_SNAP_INT_FIELDS) {
    const n = nonNegInt(value[key]);
    if (n === null) return null;
    out[key] = n;
  }
  const decodeGapTargetMs = nonNeg(value.decodeGapTargetMs);
  if (decodeGapTargetMs === null) return null;
  out.decodeGapTargetMs = decodeGapTargetMs;
  if (!isObj(value.decodeBatchesByWidth)) return null;
  const byWidth: Record<string, number> = {};
  let widthCount = 0;
  for (const [k, v] of Object.entries(value.decodeBatchesByWidth)) {
    if (widthCount >= GOV_WIDTHS_MAX) break;
    const safeKey = shortText(k, 16);
    const n = nonNegInt(v);
    if (safeKey !== null && n !== null) {
      byWidth[safeKey] = n;
      widthCount++;
    }
  }
  out.decodeBatchesByWidth = byWidth;
  if (!isObj(value.contendedPrefillMs)) return null;
  const cp = value.contendedPrefillMs;
  const p50 = nonNeg(cp.p50);
  const p95 = nonNeg(cp.p95);
  const p99 = nonNeg(cp.p99);
  const max = nonNeg(cp.max);
  const total = nonNeg(cp.total);
  const samples = nonNegInt(cp.samples);
  if (p50 === null || p95 === null || p99 === null || max === null || total === null || samples === null) return null;
  out.contendedPrefillMs = { p50, p95, p99, max, total, samples };
  return out;
}

function pickGovDFlash2(value: unknown): Rec | null {
  if (!isObj(value) || !isObj(value.disk) || !isObj(value.disk.writeBehind)) return null;
  const out: Rec = {};
  for (const key of DFLASH2_NUMERIC_FIELDS) {
    const n = nonNeg(value[key]);
    if (n === null) return null;
    out[key] = n;
  }
  const mode = shortText(value.disk.mode, 32);
  const limitBytes = nonNeg(value.disk.limitBytes);
  const heldBytes = nonNeg(value.disk.heldBytes);
  const takenBack = nonNegInt(value.disk.takenBack);
  const wb = value.disk.writeBehind;
  const waiting = nonNegInt(wb.waiting);
  const durable = nonNegInt(wb.durable);
  const unneeded = nonNegInt(wb.unneeded);
  const refused = nonNegInt(wb.refused);
  if (
    mode === null ||
    limitBytes === null ||
    heldBytes === null ||
    takenBack === null ||
    waiting === null ||
    durable === null ||
    unneeded === null ||
    refused === null
  ) {
    return null;
  }
  out.disk = {
    mode,
    limitBytes,
    heldBytes,
    takenBack,
    writeBehind: { waiting, durable, unneeded, refused },
  };
  return out;
}

function govDetailJson(rec: Rec): string | null {
  const detail: Rec = {};
  let hasAny = false;
  if (isObj(rec.ttftPartsMs)) {
    const t = rec.ttftPartsMs;
    const ownPrefill = nonNeg(t.ownPrefill);
    const claimWait = nonNeg(t.claimWait);
    const decode = nonNeg(t.decode);
    const otherPrefill = nonNeg(t.otherPrefill);
    if (ownPrefill !== null && claimWait !== null && decode !== null && otherPrefill !== null) {
      detail.ttftPartsMs = { ownPrefill, claimWait, decode, otherPrefill };
      hasAny = true;
    }
  }
  if (isObj(rec.decodeGapMs)) {
    const g = rec.decodeGapMs;
    const p50 = nonNeg(g.p50);
    const p99 = nonNeg(g.p99);
    const max = nonNeg(g.max);
    if (p50 !== null && p99 !== null && max !== null) {
      detail.decodeGapMs = { p50, p99, max };
      hasAny = true;
    }
  }
  if (isObj(rec.decodeGapCauses)) {
    const c = rec.decodeGapCauses;
    const prefillUnit = pickGapCause(c.prefillUnit);
    const claimWait = pickGapCause(c.claimWait);
    const ssdRead = pickGapCause(c.ssdRead);
    const poolRelease = pickGapCause(c.poolRelease);
    const replan = pickGapCause(c.replan);
    const other = pickGapCause(c.other);
    const prefillMs = nonNeg(c.prefillMs);
    if (
      prefillUnit !== null &&
      claimWait !== null &&
      ssdRead !== null &&
      poolRelease !== null &&
      replan !== null &&
      other !== null &&
      prefillMs !== null
    ) {
      detail.decodeGapCauses = { prefillUnit, claimWait, ssdRead, poolRelease, replan, other, prefillMs };
      hasAny = true;
    }
  }
  if (isObj(rec.claims)) {
    const waiting = nonNegInt(rec.claims.waiting);
    const bytes = nonNeg(rec.claims.bytes);
    const oldestMs = nonNeg(rec.claims.oldestMs);
    if (waiting !== null && bytes !== null && oldestMs !== null) {
      detail.claims = { waiting, bytes, oldestMs };
      hasAny = true;
    }
  }
  if (isObj(rec.resourceWaits)) {
    const w = rec.resourceWaits;
    const memory = nonNegInt(w.memory);
    const concurrency = nonNegInt(w.concurrency);
    const suspended = nonNegInt(w.suspended);
    const heldBehindRefusal = nonNegInt(w.heldBehindRefusal);
    const oldestMs = nonNeg(w.oldestMs);
    if (
      memory !== null &&
      concurrency !== null &&
      suspended !== null &&
      typeof w.draining === 'boolean' &&
      heldBehindRefusal !== null &&
      oldestMs !== null
    ) {
      detail.resourceWaits = {
        memory,
        concurrency,
        suspended,
        draining: w.draining,
        heldBehindRefusal,
        oldestMs,
      };
      hasAny = true;
    }
  }
  if (Array.isArray(rec.accounts)) {
    const accounts: Array<{ name: string; current: number }> = [];
    for (const item of rec.accounts) {
      if (accounts.length >= GOV_ACCOUNTS_MAX) break;
      if (!isObj(item)) continue;
      const name = shortText(item.name, 64);
      const current = nonNeg(item.current);
      if (name !== null && current !== null) accounts.push({ name, current });
    }
    if (accounts.length > 0) {
      detail.accounts = accounts;
      hasAny = true;
    }
  }
  if (Array.isArray(rec.scheduler)) {
    const schedulers: Rec[] = [];
    for (const item of rec.scheduler) {
      if (schedulers.length >= GOV_SCHEDULERS_MAX) break;
      const snap = pickGovScheduler(item);
      if (snap !== null) schedulers.push(snap);
    }
    if (schedulers.length > 0) {
      detail.scheduler = schedulers;
      hasAny = true;
    }
  }
  const dflash2States = pickGovDFlash2(rec.dflash2States);
  if (dflash2States !== null) {
    detail.dflash2States = dflash2States;
    hasAny = true;
  }
  if (Array.isArray(rec.decisions)) {
    const decisions: string[] = [];
    for (const item of rec.decisions) {
      if (decisions.length >= GOV_DECISIONS_MAX) break;
      if (typeof item !== 'string') continue;
      const cleaned = item.replace(/[\r\n]+/g, ' ').trim();
      if (cleaned.length > 0) decisions.push(cleaned.slice(0, GOV_DECISION_LEN_MAX));
    }
    if (decisions.length > 0) {
      detail.decisions = decisions;
      hasAny = true;
    }
  }
  if (!hasAny) return null;
  const json = JSON.stringify(detail);
  if (Buffer.byteLength(json) <= GOV_DETAIL_MAX_BYTES) return json;
  if ('decisions' in detail) {
    delete detail.decisions;
    if (Object.keys(detail).length === 0) return null;
    const trimmed = JSON.stringify(detail);
    if (Buffer.byteLength(trimmed) <= GOV_DETAIL_MAX_BYTES) return trimmed;
  }
  return null;
}

/** JSON text of `[[occupancy, steps], …]` pairs of finite numbers, else null. */
function occHistText(value: unknown): string | null {
  if (!Array.isArray(value) || value.length > OCC_HIST_MAX) return null;
  for (const pair of value) {
    if (!Array.isArray(pair) || pair.length !== 2) return null;
    if (num(pair[0]) === null || num(pair[1]) === null) return null;
  }
  return JSON.stringify(value);
}

const SCHED_NUMERIC = [
  'blockCapacity',
  'allocatedBlocks',
  'freeBlocks',
  'reclaimableBlocks',
  'watermarkBlocks',
  'reservedBlocks',
  'memoryCapacityBytes',
  'memoryWatermarkBytes',
  'reservedBlockBytes',
  'reservedStateBytes',
  'globalSteps',
  'admitted',
  'completed',
  'maxBatchOccupancy',
  'fusedGreedyEpilogueSteps',
  'admissionDeferredBlocks',
  'admissionDeferredState',
  'rowsAllocEvicted',
  'preemptions',
  'preemptionsRecompute',
  'preemptionsSsd',
  'ssdRestoreWaiting',
  'ssdRestoreBytes',
  'ssdRestoreWaitMs',
  'turns',
] as const;

/** The work deltas of a `sample` record, in column order; absent in a record that predates them (NULL). */
const SAMPLE_WORK = [
  'loadingMs',
  'waitingMs',
  'prepareMs',
  'prefillMs',
  'decodeMs',
  'runningMs',
  'rateOutTokens',
  'rateOutMs',
  'ratePrefillTokens',
  'ratePrefillMs',
] as const;

interface Statements {
  upsertProc: StatementSync;
  procInfo: StatementSync;
  procExit: StatementSync;
  sample: StatementSync;
  sched: StatementSync;
  load: StatementSync;
  gov: StatementSync;
  fileProcKeys: StatementSync;
  pruneProc: StatementSync;
}

function prepare(dash: DashboardDb): Statements {
  const { sqlite } = dash;
  return {
    upsertProc: sqlite.prepare(
      `INSERT INTO runtime_procs (proc_key, pid, started_at, first_ts, last_ts) VALUES (?, ?, ?, ?, ?)
       ON CONFLICT(proc_key) DO UPDATE SET
         first_ts = MIN(first_ts, excluded.first_ts),
         last_ts = MAX(last_ts, excluded.last_ts)`,
    ),
    procInfo: sqlite.prepare(
      `UPDATE runtime_procs
       SET host = ?, version = ?, port = ?, chip = ?, wired_limit_bytes = ?, total_mem_bytes = ?,
           backend = ?, gpu_name = ?, gpu_core_count = ?, apple_gpu_gen = ?, metal_nax = ?,
           cuda_sm_major = ?, cuda_sm_minor = ?, is_unified_memory = ?, mlx_version = ?,
           git_sha = ?, env_flags_json = ?
       WHERE proc_key = ?`,
    ),
    procExit: sqlite.prepare(
      `UPDATE runtime_procs
       SET exit_ts = MAX(COALESCE(exit_ts, 0), ?1),
           uptime_ms = CASE WHEN ?2 IS NOT NULL THEN MAX(COALESCE(uptime_ms, 0), ?2) ELSE uptime_ms END
       WHERE proc_key = ?3`,
    ),
    sample: sqlite.prepare(
      `INSERT INTO runtime_samples (proc_key, ts, dt_ms, busy, busy_ms, health, mem_active, mem_peak, mem_cache,
         mem_kv_pool, rss, phys_footprint, peak_phys_footprint, swap_used, swap_total, disk_read_bytes,
         memorystatus_level, free_vram_bytes, host_available_bytes, host_wired_bytes, host_compressor_bytes,
         thermal_state, low_power_mode, in_flight, queued, resident, d_ok, d_error, d_cancelled, d_out_tokens,
         d_rejected, dropped, pipelines_created_while_serving, loading_ms, waiting_ms, prepare_ms, prefill_ms,
         decode_ms, running_ms, rate_out_tokens, rate_out_ms, rate_prefill_tokens, rate_prefill_ms, source_file)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ),
    sched: sqlite.prepare(
      `INSERT INTO runtime_sched (proc_key, ts, model, block_capacity, allocated_blocks, free_blocks,
         reclaimable_blocks, watermark_blocks, reserved_blocks, memory_capacity_bytes, memory_watermark_bytes,
         reserved_block_bytes, reserved_state_bytes, global_steps, admitted, completed, max_batch_occupancy,
         fused_greedy_epilogue_steps, admission_deferred_blocks, admission_deferred_state, rows_alloc_evicted,
         preemptions, preemptions_recompute, preemptions_ssd, ssd_restore_waiting, ssd_restore_bytes,
         ssd_restore_wait_ms, turns, prefill_tokens, prefill_micros, replans, occ_hist, source_file)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ),
    load: sqlite.prepare(
      `INSERT INTO runtime_loads (proc_key, ts, model, model_type, capability, ms, ok, residency, expert_slots,
         expert_count, bank_budget_bytes, live_non_reclaimable_bytes, host_wired_bytes, host_compressor_bytes,
         host_anonymous_bytes, host_purgeable_bytes, anonymous_need_bytes, self_mlx_bytes, warmup_ms, warmup_steps,
         warmup_skipped, warmup_reset, warmup_pipelines, warmup_compile_ms, warmup_peak_bytes, source_file)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ),
    gov: sqlite.prepare(
      `INSERT INTO runtime_gov (proc_key, ts, pressure, host_pressure, growth_allowed, limit_bytes, charged_bytes,
         headroom_bytes, replans, resource_suspensions, resource_resumptions, resource_timeouts, capacity_exhausted,
         metal_out_of_memory, publications_refused, denied_reservations, detail_json, source_file)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ),
    fileProcKeys: sqlite.prepare(
      `SELECT proc_key FROM runtime_samples WHERE source_file = ?1
       UNION SELECT proc_key FROM runtime_sched WHERE source_file = ?1
       UNION SELECT proc_key FROM runtime_loads WHERE source_file = ?1
       UNION SELECT proc_key FROM runtime_gov WHERE source_file = ?1`,
    ),
    pruneProc: sqlite.prepare(
      `DELETE FROM runtime_procs WHERE proc_key = ?1
         AND NOT EXISTS (SELECT 1 FROM runtime_samples WHERE proc_key = ?1)
         AND NOT EXISTS (SELECT 1 FROM runtime_sched WHERE proc_key = ?1)
         AND NOT EXISTS (SELECT 1 FROM runtime_loads WHERE proc_key = ?1)
         AND NOT EXISTS (SELECT 1 FROM runtime_gov WHERE proc_key = ?1)`,
    ),
  };
}

/** Insert one record's rows. Returns its process key, or null for a line that is not a runtime record. */
function ingestRecord(st: Statements, rec: Rec, sourceFile: string): string | null {
  const ts = num(rec.ts);
  const pid = num(rec.pid);
  const startedAt = num(rec.startedAt);
  if (ts === null || pid === null || startedAt === null) return null;
  const procKey = `${startedAt}-${pid}`;
  const run = (statement: StatementSync, ...values: Bind[]): void => {
    statement.run(...values);
  };
  switch (rec.k) {
    case 'proc':
      run(st.upsertProc, procKey, pid, startedAt, ts, ts);
      run(
        st.procInfo,
        member(rec.host, HOSTS),
        str(rec.version),
        num(rec.port),
        str(rec.chip),
        num(rec.wiredLimitBytes),
        num(rec.totalMemBytes),
        shortText(rec.backend, 64),
        shortText(rec.gpuName, 128),
        nonNegInt(rec.gpuCoreCount),
        nonNegInt(rec.appleGpuGen),
        flag(rec.metalNax),
        nonNegInt(rec.cudaSmMajor),
        nonNegInt(rec.cudaSmMinor),
        flag(rec.isUnifiedMemory),
        shortText(rec.mlxVersion, 64),
        gitShaOrNull(rec.gitSha),
        envFlagsJsonOrNull(rec.envFlags),
        procKey,
      );
      return procKey;
    case 'sample': {
      const busy = flag(rec.busy);
      if (busy === null) return null;
      run(st.upsertProc, procKey, pid, startedAt, ts, ts);
      run(
        st.sample,
        procKey,
        ts,
        num(rec.dtMs),
        busy,
        num(rec.busyMs),
        member(rec.health, HEALTH),
        num(rec.memActive),
        num(rec.memPeak),
        num(rec.memCache),
        nonNeg(rec.memKvPool),
        num(rec.rss),
        nonNeg(rec.physFootprint),
        nonNeg(rec.peakPhysFootprint),
        nonNeg(rec.swapUsed),
        nonNeg(rec.swapTotal),
        nonNeg(rec.diskReadBytes),
        nonNeg(rec.memorystatusLevel),
        nonNeg(rec.freeVramBytes),
        nonNegInt(rec.hostAvailableBytes),
        nonNegInt(rec.hostWiredBytes),
        nonNegInt(rec.hostCompressorBytes),
        member(rec.thermalState, THERMAL_STATES),
        flag(rec.lowPowerMode),
        num(rec.inFlight),
        num(rec.queued),
        num(rec.resident),
        num(rec.dOk),
        num(rec.dError),
        num(rec.dCancelled),
        num(rec.dOutTokens),
        num(rec.dRejected),
        nonNegInt(rec.dropped),
        nonNegInt(rec.pipelinesCreatedWhileServing),
        ...SAMPLE_WORK.map((field) => num(rec[field])),
        sourceFile,
      );
      return procKey;
    }
    case 'sched': {
      const model = nonEmpty(rec.model);
      if (model === null) return null;
      run(st.upsertProc, procKey, pid, startedAt, ts, ts);
      run(
        st.sched,
        procKey,
        ts,
        model,
        ...SCHED_NUMERIC.map((field) => num(rec[field])),
        nonNegInt(rec.prefillTokens),
        nonNegInt(rec.prefillMicros),
        nonNegInt(rec.replans),
        occHistText(rec.occHist),
        sourceFile,
      );
      return procKey;
    }
    case 'load': {
      const model = nonEmpty(rec.model);
      if (model === null) return null;
      run(st.upsertProc, procKey, pid, startedAt, ts, ts);
      run(
        st.load,
        procKey,
        ts,
        model,
        nonEmpty(rec.modelType),
        member(rec.capability, CAPABILITIES),
        num(rec.ms),
        flag(rec.ok),
        member(rec.residency, EXPERT_RESIDENCIES),
        nonNegInt(rec.expertSlots),
        nonNegInt(rec.expertCount),
        nonNeg(rec.bankBudgetBytes),
        nonNeg(rec.liveNonReclaimableBytes),
        nonNeg(rec.hostWiredBytes),
        nonNeg(rec.hostCompressorBytes),
        nonNeg(rec.hostAnonymousBytes),
        nonNeg(rec.hostPurgeableBytes),
        nonNeg(rec.anonymousNeedBytes),
        nonNeg(rec.selfMlxBytes),
        nonNeg(rec.warmupMs),
        nonNegInt(rec.warmupSteps),
        nonNegInt(rec.warmupSkipped),
        nonNegInt(rec.warmupReset),
        nonNegInt(rec.warmupPipelines),
        nonNeg(rec.warmupCompileMs),
        nonNegInt(rec.warmupPeakBytes),
        sourceFile,
      );
      return procKey;
    }
    case 'gov': {
      const pressure = member(rec.pressure, GOVERNOR_PRESSURES);
      const hostPressure = member(rec.hostPressure, GOVERNOR_PRESSURES);
      const growthAllowed = flag(rec.growthAllowed);
      const limitBytes = nonNeg(rec.limitBytes);
      const chargedBytes = nonNeg(rec.chargedBytes);
      const headroomBytes = nonNeg(rec.headroomBytes);
      const replans = nonNegInt(rec.replans);
      const resourceSuspensions = nonNegInt(rec.resourceSuspensions);
      const resourceResumptions = nonNegInt(rec.resourceResumptions);
      const resourceTimeouts = nonNegInt(rec.resourceTimeouts);
      const capacityExhausted = nonNegInt(rec.capacityExhausted);
      const metalOutOfMemory = nonNegInt(rec.metalOutOfMemory);
      const publicationsRefused = nonNegInt(rec.publicationsRefused);
      const deniedReservations = nonNegInt(rec.deniedReservations);
      if (
        pressure === null ||
        hostPressure === null ||
        growthAllowed === null ||
        limitBytes === null ||
        chargedBytes === null ||
        headroomBytes === null ||
        replans === null ||
        resourceSuspensions === null ||
        resourceResumptions === null ||
        resourceTimeouts === null ||
        capacityExhausted === null ||
        metalOutOfMemory === null ||
        publicationsRefused === null ||
        deniedReservations === null
      ) {
        return null;
      }
      run(st.upsertProc, procKey, pid, startedAt, ts, ts);
      run(
        st.gov,
        procKey,
        ts,
        pressure,
        hostPressure,
        growthAllowed,
        limitBytes,
        chargedBytes,
        headroomBytes,
        replans,
        resourceSuspensions,
        resourceResumptions,
        resourceTimeouts,
        capacityExhausted,
        metalOutOfMemory,
        publicationsRefused,
        deniedReservations,
        govDetailJson(rec),
        sourceFile,
      );
      return procKey;
    }
    case 'exit':
      run(st.upsertProc, procKey, pid, startedAt, ts, ts);
      run(st.procExit, ts, nonNegInt(rec.uptimeMs), procKey);
      return procKey;
    default:
      return null;
  }
}

/** Delete one source file's data rows, adding the process keys they held to `procKeys`. */
function deleteFileRows(dash: DashboardDb, st: Statements, name: string, procKeys: Set<string>): void {
  const { db } = dash;
  for (const row of st.fileProcKeys.all(name)) procKeys.add(String(row.proc_key));
  db.delete(runtimeSamples).where(eq(runtimeSamples.sourceFile, name)).run();
  db.delete(runtimeSched).where(eq(runtimeSched.sourceFile, name)).run();
  db.delete(runtimeLoads).where(eq(runtimeLoads.sourceFile, name)).run();
  db.delete(runtimeGov).where(eq(runtimeGov.sourceFile, name)).run();
}

function clearAll(dash: DashboardDb): void {
  const { db } = dash;
  db.delete(runtimeSamples).run();
  db.delete(runtimeSched).run();
  db.delete(runtimeLoads).run();
  db.delete(runtimeGov).run();
  db.delete(runtimeProcs).run();
  db.delete(runtimeFiles).run();
}

/**
 * Ingest every runtime series file under `dir`. Never throws for a file-level
 * fault: a file that cannot be read is retried next pass, an unreadable root
 * skips the pass with a warning.
 */
export async function ingestRuntime(
  dash: DashboardDb,
  dir?: string,
  opts?: { retentionDays?: number; now?: number },
): Promise<RuntimeIngestResult> {
  const { db, sqlite } = dash;
  const runtimeDir = dir ?? metricsRuntimeDir();
  const cutoff = (opts?.now ?? Date.now()) - (opts?.retentionDays ?? RUNTIME_RETENTION_DAYS) * DAY_MS;
  let files = 0;
  let records = 0;
  let pruned = 0;
  const warnings: string[] = [];

  if (!existsSync(runtimeDir)) {
    clearAll(dash);
    return { files, records, pruned, warnings };
  }
  // A symlinked or non-directory root would redirect the retention prune onto
  // an external target: skip the whole pass instead.
  let rootStat: Stats;
  try {
    rootStat = lstatSync(runtimeDir);
  } catch (err) {
    warnings.push(`${runtimeDir}: runtime root could not be read; scan skipped (${String(err)})`);
    return { files, records, pruned, warnings };
  }
  if (rootStat.isSymbolicLink() || !rootStat.isDirectory()) return { files, records, pruned, warnings };
  // An empty listing taken on a fault would read as "every file is gone".
  let entries: string[];
  try {
    entries = readdirSync(runtimeDir);
  } catch (err) {
    warnings.push(`${runtimeDir}: runtime root could not be listed; scan skipped (${String(err)})`);
    return { files, records, pruned, warnings };
  }

  const kinds = statJsonlEntries(runtimeDir, entries);
  const liveFiles = liveSourceNames(kinds);
  const st = prepare(dash);
  // Process keys whose data rows this pass deleted, and keys a record of this
  // pass wrote: a proc header alone writes no data row, so its process must
  // survive the prune even when its file was replaced.
  const removedKeys = new Set<string>();
  const writtenKeys = new Set<string>();
  const marks = new Map<string, JsonlMark>();
  for (const row of db.select().from(runtimeFiles).all()) {
    if (!liveFiles.has(row.name)) {
      deleteFileRows(dash, st, row.name, removedKeys);
      db.delete(runtimeFiles).where(eq(runtimeFiles.name, row.name)).run();
      continue;
    }
    marks.set(row.name, {
      mtime: row.lastIngestedMtime,
      size: row.lastIngestedSize,
      consumed: row.consumed,
      tail: row.tail,
    });
  }

  for (const [name, stat] of kinds) {
    if (stat === null || !stat.isFile()) continue;
    const filePath = join(runtimeDir, name);
    if (stat.mtimeMs < cutoff) {
      try {
        unlinkSync(filePath);
      } catch {
        continue;
      }
      pruned++;
      deleteFileRows(dash, st, name, removedKeys);
      db.delete(runtimeFiles).where(eq(runtimeFiles.name, name)).run();
      continue;
    }
    let increment;
    try {
      increment = readJsonlIncrement(filePath, stat, marks.get(name));
    } catch {
      continue;
    }
    if (increment.mode === 'skip') continue;
    files++;
    sqlite.exec('BEGIN');
    let fileRecords = 0;
    try {
      if (increment.mode === 'replace') deleteFileRows(dash, st, name, removedKeys);
      for (const line of increment.lines) {
        const rec = parseJsonObjectLine(line);
        const procKey = rec === null ? null : ingestRecord(st, rec, name);
        if (procKey === null) continue;
        fileRecords++;
        writtenKeys.add(procKey);
      }
      const { mark } = increment;
      const set = {
        lastIngestedMtime: mark.mtime,
        lastIngestedSize: mark.size,
        consumed: mark.consumed,
        tail: mark.tail,
      };
      db.insert(runtimeFiles)
        .values({ name, ...set })
        .onConflictDoUpdate({ target: runtimeFiles.name, set })
        .run();
      sqlite.exec('COMMIT');
      records += fileRecords;
    } catch {
      sqlite.exec('ROLLBACK');
      continue;
    }
  }

  for (const procKey of removedKeys) {
    if (!writtenKeys.has(procKey)) st.pruneProc.run(procKey);
  }
  return { files, records, pruned, warnings };
}
