import { existsSync, lstatSync, readdirSync, type Stats } from 'node:fs';
import { join } from 'node:path';

import { eq, isNotNull } from 'drizzle-orm';

import type { DashboardDb } from '../db/open.js';
import { traceFiles, traces } from '../db/schema.js';
import { metricsTraceDir } from '../paths.js';
import { dropFileTotals, foldTraces, pendingRows, transaction } from '../trace-totals/store.js';
import {
  liveSourceNames,
  parseJsonObjectLine,
  readJsonlIncrement,
  statJsonlEntries,
  type JsonlMark,
} from './jsonl-tail.js';

export interface TraceIngestResult {
  files: number;
  records: number;
  pruned: number;
  /** Human-readable notes for a pass that was skipped (unreadable trace root). */
  warnings: string[];
}

/** Rows a pass adds to the totals; more are left to the worker's fill, which works in short steps. */
const FOLD_ROWS = 5000;

/** Structural view of a `MetricsTraceRecord` line (v1 or v2). Read defensively. */
type ParsedTrace = Record<string, unknown>;

const OUTCOMES = ['ok', 'error', 'cancelled'];
const ERROR_KINDS = ['finish_error', 'exception'];
const FAIL_PHASES = ['queued', 'slot', 'prepare', 'prefill', 'decode'];
export const SLOT_REASONS = ['exclusive', 'coalesce', 'prefill_order', 'memory', 'lane'] as const;
export const PREFIX_MATCH_SOURCES = ['warm_live', 'ram_state', 'ssd_state', 'cold_cache', 'none'] as const;
export const PREFIX_PROMPT_DIVERGED = ['none', 'tools', 'message'] as const;
const ENDPOINTS = ['messages', 'responses', 'systemone', 'other'];
const DISPATCHES = ['start', 'continue', 'continue_tool'];
const STATE_TIER_MODES = ['persistent', 'temp', 'off'];
const CLIENT_CALLS = ['turn', 'compact', 'side'];
export const EXPERT_RESIDENCIES = ['direct', 'host-gate', 'store-plan', 'rows', 'mmap', 'streamed'] as const;
const REASONING_CLOSES = ['model', 'budget', 'cycle', 'open'] as const;
const THINKING_BUDGET_FROM = ['request', 'server'] as const;
const KV_FORMATS = ['int8', 'bf16'] as const;
const KV_QUANTS = ['symmetric_int8', 'none'] as const;
const MODEL_FORMATS = ['gguf', 'mlx'] as const;
const REASONING_EFFORTS = ['none', 'off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const;
/** Per-turn SSD-streaming & residency delta counters (matches `RESIDENCY_DELTA_FIELDS` in `@mlx-node/server`). */
export const RESIDENCY_DELTA_FIELDS = [
  'slotHits',
  'slotMisses',
  'checkpointBytesRead',
  'decodedRowLookups',
  'decodedRowMisses',
  'routeTries',
  'routeMissTokens',
  'routeReplays',
  'replayedLayers',
  'hostTailLayers',
  'routeGuardTrips',
  'fillCalls',
  'fillMicros',
  'fillReadBytes',
  'groupPasses',
  'groupWindows',
  'prefillFillCalls',
  'prefillFillMicros',
  'prefillFillReadBytes',
  'prefillSlotMisses',
  'prefillCheckpointBytesRead',
  'prefillRouteReplays',
  'prefixPublished',
  'prefixRestored',
  'prefixRefusedRoom',
  'prefixRefusedLive',
  'prefixRefusedRegister',
  'prefixRefusedOffGrid',
  'prefixRefusedDraft',
  'prefixSkippedReuseOff',
  'prefixSkippedNoPoints',
  'prefixMissedReplay',
  'prefixDroppedKv',
  'prefixDroppedMemory',
  'prefixStaleKvStates',
  'prefixStatesRamDropped',
  'prefixCacheEvictedBlocks',
  'prefixDiskReadBusy',
  'prefixDiskReadFailed',
  'residencyPromotions',
  'residencyPromotionRefusals',
  'draftOneRowCycles',
  'laneSteps',
  'prefetchedRows',
  'lateRows',
  'decodedRowEvictions',
  'decodedRowEvictedBytes',
  'prefixDiskDurable',
  'prefixDiskUnneeded',
  'prefixDiskRefused',
  'prefixDiskRestored',
  'prefixDiskDroppedChain',
  'prefixDiskStateBytesWritten',
  'engramBytesRead',
  'bankSwitches',
  'treeSoloCycles',
  'treeSoloNodes',
  'treeSoloProposeMicros',
  'treeSoloVerifyMicros',
  'treeSoloVerifyForwardMicros',
  'treeSoloVerifyEvalMicros',
  'treeSoloCommitMicros',
  'treeMultiCycles',
  'treeMultiLanes',
  'treeMultiNodes',
  'treeMultiProposeMicros',
  'treeMultiVerifyMicros',
  'treeMultiCommitMicros',
  'treeMultiAccepted',
  'treeCommitWaitCalls',
  'treeCommitWaitMicros',
  'treePleCalls',
  'treePleMicros',
  'treeMulti2Cycles',
  'treeMulti2Nodes',
  'treeMulti2VerifyMicros',
  'treeMulti2Accepted',
  'treeMulti3Cycles',
  'treeMulti3Nodes',
  'treeMulti3VerifyMicros',
  'treeMulti3Accepted',
  'treeMulti4Cycles',
  'treeMulti4Nodes',
  'treeMulti4VerifyMicros',
  'treeMulti4Accepted',
  'treeMultiWideCycles',
  'treeMultiWideNodes',
  'treeMultiWideVerifyMicros',
  'treeMultiWideAccepted',
  'treeMultiVerifyForwardMicros',
  'treeMultiVerifyEvalMicros',
] as const;
const EXTRA_NONNEG_INT_FIELDS = [
  'statePublicationsRefused',
  'stateDiskPublications',
  'statePublicationsRefusedTotal',
  'mtpProposed',
  'mtpAcceptedDrafts',
  'reasoningCutAt',
  'reasoningStrayCloses',
  'thinkingBudget',
  'outputCap',
] as const;
const CLIENT_SESSION_MIN = 8;
const CLIENT_SESSION_MAX = 64;
const PROC_KEY_MIN = 3;
const PROC_KEY_MAX = 48;
const MTP_ACCEPT_BY_POS_MAX = 16;
const SAFE_ERROR_CODE_MAX = 64;
const SAFE_IDENT_MAX = 64;
const PROFILE_PHASES_MAX = 64;
const ITL_TOP_STALLS_MAX = 8;
const TURN_CONFIG_MAX_BYTES = 4096;
const PERF_DETAIL_MAX_BYTES = 16 * 1024;

function numOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function nonNegOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

function nonNegIntOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

/** Validate a `<digits>-<digits>` process key (length 3..=48, non-empty ASCII digits on both sides). */
export function procKeyOrNull(value: unknown): string | null {
  if (typeof value !== 'string' || value.length < PROC_KEY_MIN || value.length > PROC_KEY_MAX) return null;
  let dashIdx = -1;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c === 45) {
      if (dashIdx !== -1) return null;
      dashIdx = i;
    } else if (c < 48 || c > 57) {
      return null;
    }
  }
  if (dashIdx <= 0 || dashIdx >= value.length - 1) return null;
  return value;
}

function strOrNull(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function safeErrorCodeOrNull(value: unknown): string | null {
  if (typeof value !== 'string' || value.length === 0 || value.length > SAFE_ERROR_CODE_MAX) return null;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const digit = c >= 48 && c <= 57;
    const upper = c >= 65 && c <= 90;
    const lower = c >= 97 && c <= 122;
    if (!digit && !upper && !lower && c !== 95 && c !== 46 && c !== 45) return null;
  }
  return value;
}

function safeIdentifierOrUndefined(value: unknown, maxLen = SAFE_IDENT_MAX): string | undefined {
  if (typeof value !== 'string' || value.length === 0 || value.length > maxLen) return undefined;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const digit = c >= 48 && c <= 57;
    const upper = c >= 65 && c <= 90;
    const lower = c >= 97 && c <= 122;
    if (!digit && !upper && !lower && c !== 95 && c !== 46 && c !== 58 && c !== 43 && c !== 45) return undefined;
  }
  return value;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Encode a JSONL boolean into the SQLite 0/1 column; non-booleans → null. */
function boolToInt(value: unknown): number | null {
  return typeof value === 'boolean' ? (value ? 1 : 0) : null;
}

function nonEmptyOrNull(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null;
}

function enumOrNull(value: unknown, allowed: readonly string[]): string | null {
  return typeof value === 'string' && allowed.includes(value) ? value : null;
}

/** The writer's id check (`clientSessionId` in `packages/server/src/metrics-trace.ts`); keep the two equal. */
function clientSessionOrNull(value: unknown): string | null {
  if (typeof value !== 'string' || value.length < CLIENT_SESSION_MIN || value.length > CLIENT_SESSION_MAX) return null;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const digit = c >= 48 && c <= 57;
    const upper = c >= 65 && c <= 90;
    const lower = c >= 97 && c <= 122;
    if (!digit && !upper && !lower && c !== 45) return null;
  }
  return value;
}

/** The call kind and turn index ride only with a valid session; the index only on a `turn` call. */
function clientOf(trace: ParsedTrace): Pick<typeof traces.$inferInsert, 'clientSession' | 'clientCall' | 'clientTurn'> {
  const clientSession = clientSessionOrNull(trace.clientSession);
  const clientCall = enumOrNull(trace.clientCall, CLIENT_CALLS);
  if (clientSession === null || clientCall === null) return { clientSession: null, clientCall: null, clientTurn: null };
  const turn = trace.clientTurn;
  const clientTurn =
    clientCall === 'turn' && typeof turn === 'number' && Number.isSafeInteger(turn) && turn >= 0 ? turn : null;
  return { clientSession, clientCall, clientTurn };
}

type PromptPartColumns = Pick<
  typeof traces.$inferInsert,
  | 'promptSystem'
  | 'promptTools'
  | 'promptUser'
  | 'promptThinking'
  | 'promptText'
  | 'promptToolCalls'
  | 'promptToolResults'
  | 'promptImages'
>;

const NO_PROMPT_PARTS: PromptPartColumns = {
  promptSystem: null,
  promptTools: null,
  promptUser: null,
  promptThinking: null,
  promptText: null,
  promptToolCalls: null,
  promptToolResults: null,
  promptImages: null,
};

function countOrUndefined(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

function nonNegOrUndefined(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined;
}

/**
 * Extract only allowlisted residency delta counters and extra numeric/enum/bool turn fields.
 * Returns null when none are present so non-MoE rows keep `residency_deltas = NULL`.
 * Never copies `coldRoot` or any unvalidated / free-text keys.
 */
export function pickResidencyDeltas(raw: Record<string, unknown>): Record<string, number | string | boolean> | null {
  const out: Record<string, number | string | boolean> = {};
  let hasAny = false;
  for (const key of RESIDENCY_DELTA_FIELDS) {
    const val = nonNegOrUndefined(raw[key]);
    if (val !== undefined) {
      out[key] = val;
      hasAny = true;
    }
  }
  for (const key of EXTRA_NONNEG_INT_FIELDS) {
    const val = countOrUndefined(raw[key]);
    if (val !== undefined) {
      out[key] = val;
      hasAny = true;
    }
  }
  const mtpVerifyRows = nonNegOrUndefined(raw.mtpVerifyRows);
  if (mtpVerifyRows !== undefined) {
    out.mtpVerifyRows = mtpVerifyRows;
    hasAny = true;
  }
  const reasoningClose = enumOrNull(raw.reasoningClose, REASONING_CLOSES);
  if (reasoningClose !== null) {
    out.reasoningClose = reasoningClose;
    hasAny = true;
  }
  const reasoningCyclePeriod = countOrUndefined(raw.reasoningCyclePeriod);
  if (reasoningCyclePeriod !== undefined && reasoningCyclePeriod > 0) {
    out.reasoningCyclePeriod = reasoningCyclePeriod;
    hasAny = true;
  }
  const thinkingBudgetFrom = enumOrNull(raw.thinkingBudgetFrom, THINKING_BUDGET_FROM);
  if (thinkingBudgetFrom !== null) {
    out.thinkingBudgetFrom = thinkingBudgetFrom;
    hasAny = true;
  }
  if (typeof raw.thinkingGuard === 'boolean') {
    out.thinkingGuard = raw.thinkingGuard;
    hasAny = true;
  }
  return hasAny ? out : null;
}

/** Parse and re-validate a stored `residency_deltas` JSON string; returns null when absent or invalid. */
export function parseResidencyDeltas(text: unknown): Record<string, number | string | boolean> | null {
  if (typeof text !== 'string') return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  if (!isPlainObject(parsed)) return null;
  return pickResidencyDeltas(parsed);
}

/** Allowlisted `turnConfig` object (never paths, secrets, or free text); returns null when empty/invalid. */
export function pickTurnConfig(value: unknown): Record<string, number | string | boolean> | null {
  if (!isPlainObject(value)) return null;
  const out: Record<string, number | string | boolean> = {};
  let hasAny = false;
  const kvFormat = enumOrNull(value.kvFormat, KV_FORMATS);
  if (kvFormat !== null) {
    out.kvFormat = kvFormat;
    hasAny = true;
  }
  const kvQuant = enumOrNull(value.kvQuant, KV_QUANTS);
  if (kvQuant !== null) {
    out.kvQuant = kvQuant;
    hasAny = true;
  }
  if (typeof value.paged === 'boolean') {
    out.paged = value.paged;
    hasAny = true;
  }
  for (const key of [
    'pagedPrefillChunk',
    'pagedPrefillEvalInterval',
    'pagedDecodeCacheClearInterval',
    'nativePrefillChunk',
    'maxConcurrent',
    'mtpDepth',
    'topK',
  ] as const) {
    const n = countOrUndefined(value[key]);
    if (n !== undefined) {
      out[key] = n;
      hasAny = true;
    }
  }
  const modelVariant = safeIdentifierOrUndefined(value.modelVariant);
  if (modelVariant !== undefined) {
    out.modelVariant = modelVariant;
    hasAny = true;
  }
  const modelFormat = enumOrNull(value.modelFormat, MODEL_FORMATS);
  if (modelFormat !== null) {
    out.modelFormat = modelFormat;
    hasAny = true;
  }
  for (const key of ['enableMtp', 'mtpAdaptiveDepth', 'reuseCache'] as const) {
    if (typeof value[key] === 'boolean') {
      out[key] = value[key];
      hasAny = true;
    }
  }
  const reasoningEffort = enumOrNull(value.reasoningEffort, REASONING_EFFORTS);
  if (reasoningEffort !== null) {
    out.reasoningEffort = reasoningEffort;
    hasAny = true;
  }
  for (const key of ['temperature', 'topP'] as const) {
    const n = nonNegOrUndefined(value[key]);
    if (n !== undefined) {
      out[key] = n;
      hasAny = true;
    }
  }
  return hasAny ? out : null;
}

function pickItlStats(value: unknown): Record<string, unknown> | undefined {
  if (!isPlainObject(value)) return undefined;
  const samples = countOrUndefined(value.samples);
  const mean = nonNegOrUndefined(value.mean);
  const p50 = nonNegOrUndefined(value.p50);
  const p95 = nonNegOrUndefined(value.p95);
  const p99 = nonNegOrUndefined(value.p99);
  const max = nonNegOrUndefined(value.max);
  const stallsOver500Ms = countOrUndefined(value.stallsOver500Ms);
  if (
    samples === undefined ||
    mean === undefined ||
    p50 === undefined ||
    p95 === undefined ||
    p99 === undefined ||
    max === undefined ||
    stallsOver500Ms === undefined
  ) {
    return undefined;
  }
  const out: Record<string, unknown> = { samples, mean, p50, p95, p99, max, stallsOver500Ms };
  if (Array.isArray(value.topStalls)) {
    const stalls: Array<{ tokenIndex: number; ms: number; offsetMs?: number }> = [];
    for (const item of value.topStalls as unknown[]) {
      if (stalls.length >= ITL_TOP_STALLS_MAX) break;
      if (!isPlainObject(item)) continue;
      const tokenIndex = countOrUndefined(item.tokenIndex);
      const ms = nonNegOrUndefined(item.ms);
      if (tokenIndex !== undefined && ms !== undefined) {
        const offsetMs = nonNegOrNull(item.offsetMs);
        stalls.push(offsetMs !== null ? { tokenIndex, ms, offsetMs } : { tokenIndex, ms });
      }
    }
    if (stalls.length > 0) out.topStalls = stalls;
  }
  return out;
}

function pickTtftParts(
  value: unknown,
): { ownPrefill: number; claimWait: number; decode: number; otherPrefill: number } | undefined {
  if (!isPlainObject(value)) return undefined;
  const ownPrefill = nonNegOrUndefined(value.ownPrefill);
  const claimWait = nonNegOrUndefined(value.claimWait);
  const decode = nonNegOrUndefined(value.decode);
  const otherPrefill = nonNegOrUndefined(value.otherPrefill);
  if (ownPrefill === undefined || claimWait === undefined || decode === undefined || otherPrefill === undefined) {
    return undefined;
  }
  return { ownPrefill, claimWait, decode, otherPrefill };
}

function pickDecodeGapCauses(value: unknown): Record<string, number> | undefined {
  if (!isPlainObject(value)) return undefined;
  const prefillUnit = countOrUndefined(value.prefillUnit);
  const claimWait = countOrUndefined(value.claimWait);
  const ssdRead = countOrUndefined(value.ssdRead);
  const poolRelease = countOrUndefined(value.poolRelease);
  const replan = countOrUndefined(value.replan);
  const other = countOrUndefined(value.other);
  const prefillMs = nonNegOrUndefined(value.prefillMs);
  if (
    prefillUnit === undefined ||
    claimWait === undefined ||
    ssdRead === undefined ||
    poolRelease === undefined ||
    replan === undefined ||
    other === undefined ||
    prefillMs === undefined
  ) {
    return undefined;
  }
  return { prefillUnit, claimWait, ssdRead, poolRelease, replan, other, prefillMs };
}

function pickPoolGrow(value: unknown): Record<string, number> | undefined {
  if (!isPlainObject(value)) return undefined;
  const count = countOrUndefined(value.count);
  const totalMs = nonNegOrUndefined(value.totalMs);
  const drainMs = nonNegOrUndefined(value.drainMs);
  const growMs = nonNegOrUndefined(value.growMs);
  const allocMs = nonNegOrUndefined(value.allocMs);
  const copyMs = nonNegOrUndefined(value.copyMs);
  const syncMs = nonNegOrUndefined(value.syncMs);
  const oomRetries = countOrUndefined(value.oomRetries);
  if (
    count === undefined ||
    totalMs === undefined ||
    drainMs === undefined ||
    growMs === undefined ||
    allocMs === undefined ||
    copyMs === undefined ||
    syncMs === undefined ||
    oomRetries === undefined
  ) {
    return undefined;
  }
  return { count, totalMs, drainMs, growMs, allocMs, copyMs, syncMs, oomRetries };
}

function pickProfilePhases(value: unknown): Array<Record<string, number | string>> | undefined {
  if (!Array.isArray(value)) return undefined;
  const out: Array<Record<string, number | string>> = [];
  for (const item of value as unknown[]) {
    if (out.length >= PROFILE_PHASES_MAX) break;
    if (!isPlainObject(item)) continue;
    const name = safeIdentifierOrUndefined(item.name);
    const totalMs = nonNegOrUndefined(item.totalMs);
    const count = countOrUndefined(item.count);
    if (name === undefined || totalMs === undefined || count === undefined) continue;
    const avgUsPerToken = nonNegOrUndefined(item.avgUsPerToken);
    out.push(avgUsPerToken !== undefined ? { name, totalMs, avgUsPerToken, count } : { name, totalMs, count });
  }
  return out.length > 0 ? out : undefined;
}

function pickTurnMem(value: unknown): Record<string, number> | undefined {
  if (!isPlainObject(value)) return undefined;
  const out: Record<string, number> = {};
  let hasAny = false;
  for (const key of [
    'physFootprint',
    'peakPhysFootprint',
    'swapUsed',
    'diskReadBytesDelta',
    'memorystatusLevel',
  ] as const) {
    const n = nonNegOrUndefined(value[key]);
    if (n !== undefined) {
      out[key] = n;
      hasAny = true;
    }
  }
  return hasAny ? out : undefined;
}

function pickTurnGovDelta(value: unknown): Record<string, number> | undefined {
  if (!isPlainObject(value)) return undefined;
  const replans = countOrUndefined(value.replans);
  const resourceSuspensions = countOrUndefined(value.resourceSuspensions);
  const resourceTimeouts = countOrUndefined(value.resourceTimeouts);
  const deniedReservations = countOrUndefined(value.deniedReservations);
  const metalOutOfMemory = countOrUndefined(value.metalOutOfMemory);
  const publicationsRefused = countOrUndefined(value.publicationsRefused);
  if (
    replans === undefined ||
    resourceSuspensions === undefined ||
    resourceTimeouts === undefined ||
    deniedReservations === undefined ||
    metalOutOfMemory === undefined ||
    publicationsRefused === undefined
  ) {
    return undefined;
  }
  return {
    replans,
    resourceSuspensions,
    resourceTimeouts,
    deniedReservations,
    metalOutOfMemory,
    publicationsRefused,
  };
}

/** Extract allowlisted per-turn perf diagnostics (always-on cheap fields + opt-in `profilePhases`); returns null when none are valid. */
export function pickPerfDetail(raw: Record<string, unknown>): Record<string, unknown> | null {
  const out: Record<string, unknown> = {};
  let hasAny = false;
  const itlMs = pickItlStats(raw.itlMs);
  if (itlMs !== undefined) {
    out.itlMs = itlMs;
    hasAny = true;
  }
  const ttftPartsMs = pickTtftParts(raw.ttftPartsMs);
  if (ttftPartsMs !== undefined) {
    out.ttftPartsMs = ttftPartsMs;
    hasAny = true;
  }
  const decodeGapCauses = pickDecodeGapCauses(raw.decodeGapCauses);
  if (decodeGapCauses !== undefined) {
    out.decodeGapCauses = decodeGapCauses;
    hasAny = true;
  }
  const poolGrow = pickPoolGrow(raw.poolGrow);
  if (poolGrow !== undefined) {
    out.poolGrow = poolGrow;
    hasAny = true;
  }
  const profilePhases = pickProfilePhases(raw.profilePhases);
  if (profilePhases !== undefined) {
    out.profilePhases = profilePhases;
    hasAny = true;
  }
  const turnMem = pickTurnMem(raw.turnMem);
  if (turnMem !== undefined) {
    out.turnMem = turnMem;
    hasAny = true;
  }
  const turnGovDelta = pickTurnGovDelta(raw.turnGovDelta);
  if (turnGovDelta !== undefined) {
    out.turnGovDelta = turnGovDelta;
    hasAny = true;
  }
  for (const key of ['prevPromptTokens', 'prevCachedTokens', 'prefixReuseLostTokens'] as const) {
    const val = countOrUndefined(raw[key]);
    if (val !== undefined) {
      out[key] = val;
      hasAny = true;
    }
  }
  const prevTurnGapMs = nonNegOrUndefined(raw.prevTurnGapMs);
  if (prevTurnGapMs !== undefined) {
    out.prevTurnGapMs = prevTurnGapMs;
    hasAny = true;
  }
  return hasAny ? out : null;
}

function serializeCapped(obj: Record<string, unknown> | null, maxBytes: number): string | null {
  if (obj === null) return null;
  const json = JSON.stringify(obj);
  return Buffer.byteLength(json) <= maxBytes ? json : null;
}

/** The eight kinds when each is a count and they sum to the row's prompt tokens, else all NULL. */
function promptPartsOf(trace: ParsedTrace): PromptPartColumns {
  const raw = trace.promptParts;
  const total = countOrUndefined(trace.promptTokens);
  if (total === undefined || typeof raw !== 'object' || raw === null) return NO_PROMPT_PARTS;
  const parts = raw as Record<string, unknown>;
  const cols: PromptPartColumns = {
    promptSystem: countOrUndefined(parts.system),
    promptTools: countOrUndefined(parts.tools),
    promptUser: countOrUndefined(parts.user),
    promptThinking: countOrUndefined(parts.thinking),
    promptText: countOrUndefined(parts.text),
    promptToolCalls: countOrUndefined(parts.toolCalls),
    promptToolResults: countOrUndefined(parts.toolResults),
    promptImages: countOrUndefined(parts.images),
  };
  let sum = 0;
  for (const n of Object.values(cols)) {
    if (typeof n !== 'number') return NO_PROMPT_PARTS;
    sum += n;
  }
  return sum === total ? cols : NO_PROMPT_PARTS;
}

/** JSON text of an array of at most 16 finite numbers, else null. */
function rateListText(value: unknown): string | null {
  if (!Array.isArray(value) || value.length > MTP_ACCEPT_BY_POS_MAX) return null;
  for (const item of value) if (typeof item !== 'number' || !Number.isFinite(item)) return null;
  return JSON.stringify(value);
}

/** Both measured fields, or neither. */
function measuredPrefill(trace: ParsedTrace): { ms: number; tokens: number } | null {
  const ms = trace.prefillMs;
  const tokens = trace.prefillTokens;
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms <= 0) return null;
  if (typeof tokens !== 'number' || !Number.isInteger(tokens) || tokens <= 0) return null;
  return { ms, tokens };
}

/** The `traces` row of one parsed line, or null when the line carries no trace id. */
function traceRow(trace: ParsedTrace, sourceFile: string): typeof traces.$inferInsert | null {
  if (typeof trace.traceId !== 'string') return null;
  const model = strOrNull(trace.model);
  const measured = measuredPrefill(trace);
  const ownPrefillMs =
    typeof trace.prefillOwnMs === 'number' && Number.isFinite(trace.prefillOwnMs) && trace.prefillOwnMs > 0
      ? trace.prefillOwnMs
      : null;
  const modelId = nonEmptyOrNull(trace.modelId);
  const deltas = pickResidencyDeltas(trace);
  const prefixPromptDiverged = enumOrNull(trace.prefixPromptDiverged, PREFIX_PROMPT_DIVERGED);
  const prefixDivergeMsgIndex =
    prefixPromptDiverged === 'message' ? nonNegIntOrNull(trace.prefixDivergeMsgIndex) : null;
  return {
    traceId: trace.traceId,
    sessionId: strOrNull(trace.sessionId),
    ...clientOf(trace),
    ts: numOrNull(trace.ts) ?? 0,
    startTs: nonNegIntOrNull(trace.startTs),
    firstTokenTs: nonNegIntOrNull(trace.firstTokenTs),
    pid: numOrNull(trace.pid),
    procKey: procKeyOrNull(trace.procKey),
    model,
    modelId,
    modelType: nonEmptyOrNull(trace.modelType),
    modelKey: modelId ?? model ?? 'unknown',
    // v1 wrote successful turns only, and has no outcome field.
    outcome: trace.outcome === undefined ? 'ok' : (enumOrNull(trace.outcome, OUTCOMES) ?? 'ok'),
    errorKind: enumOrNull(trace.errorKind, ERROR_KINDS),
    errorCode: safeErrorCodeOrNull(trace.errorCode),
    failPhase: enumOrNull(trace.failPhase, FAIL_PHASES),
    endpoint: enumOrNull(trace.endpoint, ENDPOINTS),
    stream: boolToInt(trace.stream),
    dispatch: enumOrNull(trace.dispatch, DISPATCHES),
    ttftMs: numOrNull(trace.ttftMs),
    nativeFirstTokenMs: nonNegOrNull(trace.nativeFirstTokenMs),
    startToFirstTokenMs: nonNegOrNull(trace.startToFirstTokenMs),
    prefillMs: measured?.ms ?? null,
    ownPrefillMs,
    prefillTokens: measured?.tokens ?? null,
    decodeTps: numOrNull(trace.decodeTps),
    mtpCycles: numOrNull(trace.mtpCycles),
    mtpMeanAccepted: numOrNull(trace.mtpMeanAccepted),
    mtpMeanDrafts: numOrNull(trace.mtpMeanDrafts),
    mtpMeanDepth: numOrNull(trace.mtpMeanDepth),
    mtpAcceptByPos: rateListText(trace.mtpAcceptByPos),
    durationMs: numOrNull(trace.durationMs),
    queueMs: numOrNull(trace.queueMs),
    loadWaitMs: numOrNull(trace.loadWaitMs),
    resolveMs: numOrNull(trace.resolveMs),
    preDispatchMs: numOrNull(trace.preDispatchMs),
    preflightMs: nonNegOrNull(trace.preflightMs),
    serverPrepMs: nonNegOrNull(trace.serverPrepMs),
    waitMs: numOrNull(trace.waitMs),
    slotMs: numOrNull(trace.slotMs),
    slotReason: enumOrNull(trace.slotReason, SLOT_REASONS),
    prepareMs: numOrNull(trace.prepareMs),
    setupMs: nonNegOrNull(trace.setupMs),
    decodeElapsedMs: nonNegOrNull(trace.decodeElapsedMs),
    finishReason: strOrNull(trace.finishReason),
    promptTokens: numOrNull(trace.promptTokens),
    ...promptPartsOf(trace),
    cachedTokens: numOrNull(trace.cachedTokens),
    prefixMatchSource: enumOrNull(trace.prefixMatchSource, PREFIX_MATCH_SOURCES),
    prefixPromptDiverged,
    prefixDivergeMsgIndex,
    outputTokens: numOrNull(trace.outputTokens),
    reasoningTokens: numOrNull(trace.reasoningTokens),
    prefillDoneTokens: numOrNull(trace.prefillDoneTokens),
    ctxWindow: numOrNull(trace.ctxWindow),
    toolCount: numOrNull(trace.toolCount),
    toolCallCount: numOrNull(trace.toolCallCount),
    imageCount: numOrNull(trace.imageCount),
    concurrency: numOrNull(trace.concurrency),
    concurrencyPeak: numOrNull(trace.concurrencyPeak),
    memActiveBytes: numOrNull(trace.memActiveBytes),
    memPeakBytes: numOrNull(trace.memPeakBytes),
    memCacheBytes: nonNegOrNull(trace.memCacheBytes),
    pipelinesCreated: numOrNull(trace.pipelinesCreated),
    pipelineCreateMs: numOrNull(trace.pipelineCreateMs),
    coldHits: numOrNull(trace.coldHits),
    coldMisses: numOrNull(trace.coldMisses),
    coldBytesWritten: numOrNull(trace.coldBytesWritten),
    coldBytesRestored: numOrNull(trace.coldBytesRestored),
    // The writer only emits `coldRoot` for a tier that was actually open, so an
    // absent value stays NULL: the "unattributed" bucket of the Cache page.
    coldRoot: strOrNull(trace.coldRoot),
    coldEnabled: boolToInt(trace.coldEnabled),
    stateTier: enumOrNull(trace.stateTier, STATE_TIER_MODES),
    coldEnqueued: numOrNull(trace.coldEnqueued),
    coldQueueDrops: numOrNull(trace.coldQueueDrops),
    coldEvictions: numOrNull(trace.coldEvictions),
    coldCorruptions: numOrNull(trace.coldCorruptions),
    coldCorruptionsTotal: numOrNull(trace.coldCorruptionsTotal),
    coldQueueDropsTotal: numOrNull(trace.coldQueueDropsTotal),
    coldWriteErrors: numOrNull(trace.coldWriteErrors),
    coldWriteErrorsTotal: numOrNull(trace.coldWriteErrorsTotal),
    coldRestoreDeclines: numOrNull(trace.coldRestoreDeclines),
    // One line per column: a sidecar counter this list forgets is dropped in
    // silence, and `coldSidecarInstalled` is the one nothing else can stand in for.
    coldSidecarCaptureReached: numOrNull(trace.coldSidecarCaptureReached),
    coldSidecarChainEmpty: numOrNull(trace.coldSidecarChainEmpty),
    coldSidecarBoundarySkips: numOrNull(trace.coldSidecarBoundarySkips),
    coldSidecarAlreadyPersisted: numOrNull(trace.coldSidecarAlreadyPersisted),
    coldSidecarEnqueued: numOrNull(trace.coldSidecarEnqueued),
    coldSidecarQueueDrops: numOrNull(trace.coldSidecarQueueDrops),
    coldSidecarInstalled: numOrNull(trace.coldSidecarInstalled),
    expertResidency: enumOrNull(trace.expertResidency, EXPERT_RESIDENCIES),
    expertSlots: countOrUndefined(trace.expertSlots) ?? null,
    residencyDeltas: deltas === null ? null : JSON.stringify(deltas),
    perfMetrics: boolToInt(trace.perfMetrics),
    turnConfigJson: serializeCapped(pickTurnConfig(trace.turnConfig), TURN_CONFIG_MAX_BYTES),
    perfDetailJson: serializeCapped(pickPerfDetail(trace), PERF_DETAIL_MAX_BYTES),
    sourceFile,
  };
}

/**
 * Ingest every trace JSONL under `dir` into the SQLite index. Each line is an
 * independent `MetricsTraceRecord`; malformed lines are skipped. Inserts are
 * idempotent on `trace_id`. Trace files are never deleted here, whatever their
 * age: JSONL is the source of truth and the token history reads all of it. Rows
 * whose backing file no longer exists are reconciled away, so the index never
 * holds a row the files do not. `pruned` is always 0.
 */
export async function ingestTraces(dash: DashboardDb, dir?: string): Promise<TraceIngestResult> {
  const { db, sqlite } = dash;
  const traceDir = dir ?? metricsTraceDir();

  let files = 0;
  let records = 0;
  const warnings: string[] = [];
  if (!existsSync(traceDir)) {
    // A vanished trace directory means zero live source files: run the same
    // reconciliation the non-empty path does, against an empty live set, so
    // deleting the dir never leaves ingested rows visible forever. Rows with a
    // NULL source_file predate tracking and are left untouched.
    transaction(sqlite, 'BEGIN', () => {
      db.delete(traces).where(isNotNull(traces.sourceFile)).run();
      dropFileTotals(sqlite, null);
      // No live files means no valid watermarks; clear them so a recreated dir is
      // re-ingested from scratch and the table never tracks vanished files.
      db.delete(traceFiles).run();
    });
    return { files, records, pruned: 0, warnings };
  }

  // No-follow root guard (same lstat stance as `download.ts` `assertRealDirOrAbsent`):
  // the scan below lists with `readdirSync` and stats and opens entries with
  // `statSync` / `openSync`, all of which FOLLOW symlinks. If `traceDir` itself is a
  // symlink (or any non-directory), a relocated-metrics link would make the index
  // read, and reconcile against, the files of an EXTERNAL target. This is
  // best-effort background work, so rather than throw we skip the whole pass (ingest
  // nothing, reconcile nothing) and leave everything untouched; a real directory
  // behaves exactly as before.
  //
  // The stat itself can still fail after `existsSync` said yes — another process
  // removing `~/.mlx-node/metrics` mid-pass, or the parent turning unsearchable —
  // so it is guarded too, and skips the pass rather than throwing out of the
  // caller's combined ingest.
  let rootStat: Stats;
  try {
    rootStat = lstatSync(traceDir);
  } catch (err) {
    warnings.push(`${traceDir}: trace root could not be read; scan skipped (${String(err)})`);
    return { files, records, pruned: 0, warnings };
  }
  if (rootStat.isSymbolicLink() || !rootStat.isDirectory()) {
    return { files, records, pruned: 0, warnings };
  }

  // Reconcile rows whose backing file has vanished (renamed or manually deleted)
  // BEFORE the per-file ingest loop. `traces.trace_id` is globally UNIQUE and
  // independent of source_file, so a trace moved from a.jsonl to b.jsonl cannot be
  // inserted under b while a.jsonl still owns its unique row (`onConflictDoNothing`
  // skips it); if a.jsonl's row were only reconciled AFTER the loop, that skipped
  // trace would end up in NO row and never re-insert (the next scan skips b by its
  // watermark). Deleting a.jsonl's rows up front lets b's insert find no conflict.
  // Rows with a NULL source_file predate source tracking and are left untouched.
  //
  // That reconciliation is exactly why an unreadable root (chmod/ACL drift, an
  // external volume returning EACCES, fd exhaustion, a vanish racing another
  // process) must skip the pass instead of falling back to an empty listing: an
  // empty live set reads as "every source file is gone" and deletes the whole
  // index on a fault that says nothing about the files.
  let entries: string[];
  try {
    entries = readdirSync(traceDir);
  } catch (err) {
    warnings.push(`${traceDir}: trace root could not be listed; scan skipped (${String(err)})`);
    return { files, records, pruned: 0, warnings };
  }

  const kinds = statJsonlEntries(traceDir, entries);
  const liveFiles = liveSourceNames(kinds);
  // The tracked set comes from the one-row-per-file mark table: a DISTINCT scan
  // of `traces.source_file` is a full table scan, and a pass can run every 2 s.
  const marks = new Map<string, JsonlMark>();
  for (const row of db.select().from(traceFiles).all()) {
    if (!liveFiles.has(row.name)) {
      transaction(sqlite, 'BEGIN', () => {
        db.delete(traces).where(eq(traces.sourceFile, row.name)).run();
        dropFileTotals(sqlite, row.name);
        db.delete(traceFiles).where(eq(traceFiles.name, row.name)).run();
      });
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
    // An entry that is not a regular file was left out of `liveFiles` above and
    // must never reach the read. An unstattable one stays live and is retried
    // next pass.
    if (stat === null || !stat.isFile()) continue;
    const filePath = join(traceDir, name);

    let increment;
    try {
      increment = readJsonlIncrement(filePath, stat, marks.get(name));
    } catch {
      continue;
    }
    if (increment.mode === 'skip') continue;
    files++;

    // `replace` deletes the file's rows first; both modes stamp the mark in the
    // same transaction as the inserts, so a crash re-reads instead of double-inserting.
    sqlite.exec('BEGIN');
    let fileRecords = 0;
    try {
      if (increment.mode === 'replace') {
        db.delete(traces).where(eq(traces.sourceFile, name)).run();
        dropFileTotals(sqlite, name);
      }
      for (const line of increment.lines) {
        const parsed = parseJsonObjectLine(line);
        if (parsed === null) continue;
        const row = traceRow(parsed, name);
        if (row === null) continue;
        db.insert(traces).values(row).onConflictDoNothing().run();
        fileRecords++;
      }
      const { mark } = increment;
      const set = {
        lastIngestedMtime: mark.mtime,
        lastIngestedSize: mark.size,
        consumed: mark.consumed,
        tail: mark.tail,
      };
      db.insert(traceFiles)
        .values({ name, ...set })
        .onConflictDoUpdate({ target: traceFiles.name, set })
        .run();
      sqlite.exec('COMMIT');
      records += fileRecords;
    } catch {
      sqlite.exec('ROLLBACK');
      continue;
    }
  }

  // A row in no total yet is still read as a raw row, so a failed step (another process holds the database) costs time
  // and no numbers.
  try {
    if (pendingRows(sqlite) <= FOLD_ROWS) foldTraces(sqlite, FOLD_ROWS);
  } catch (err) {
    warnings.push(`trace totals: ${String(err)}`);
  }

  return { files, records, pruned: 0, warnings };
}
