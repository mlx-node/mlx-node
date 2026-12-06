import { existsSync, lstatSync, readdirSync, type Stats } from 'node:fs';
import { join } from 'node:path';

import { eq, isNotNull } from 'drizzle-orm';

import type { DashboardDb } from '../db/open.js';
import { traceFiles, traces } from '../db/schema.js';
import { metricsTraceDir } from '../paths.js';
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

/** Structural view of a `MetricsTraceRecord` line (v1 or v2). Read defensively. */
type ParsedTrace = Record<string, unknown>;

const OUTCOMES = ['ok', 'error', 'cancelled'];
const ERROR_KINDS = ['finish_error', 'exception'];
const FAIL_PHASES = ['queued', 'slot', 'prepare', 'prefill', 'decode'];
const ENDPOINTS = ['messages', 'responses', 'systemone', 'other'];
const DISPATCHES = ['start', 'continue', 'continue_tool'];
const STATE_TIER_MODES = ['persistent', 'temp', 'off'];
const CLIENT_CALLS = ['turn', 'compact', 'side'];
export const EXPERT_RESIDENCIES = ['direct', 'host-gate', 'store-plan', 'rows', 'mmap', 'streamed'] as const;
const REASONING_CLOSES = ['model', 'budget', 'cycle', 'open'] as const;
const THINKING_BUDGET_FROM = ['request', 'server'] as const;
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
  'residencyPromotions',
  'residencyPromotionRefusals',
  'draftOneRowCycles',
  'laneSteps',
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
const MTP_ACCEPT_BY_POS_MAX = 16;

function numOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function strOrNull(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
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
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  return pickResidencyDeltas(parsed as Record<string, unknown>);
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
  const modelId = nonEmptyOrNull(trace.modelId);
  const deltas = pickResidencyDeltas(trace);
  return {
    traceId: trace.traceId,
    sessionId: strOrNull(trace.sessionId),
    ...clientOf(trace),
    ts: numOrNull(trace.ts) ?? 0,
    pid: numOrNull(trace.pid),
    model,
    modelId,
    modelType: nonEmptyOrNull(trace.modelType),
    modelKey: modelId ?? model ?? 'unknown',
    // v1 wrote successful turns only, and has no outcome field.
    outcome: trace.outcome === undefined ? 'ok' : (enumOrNull(trace.outcome, OUTCOMES) ?? 'ok'),
    errorKind: enumOrNull(trace.errorKind, ERROR_KINDS),
    failPhase: enumOrNull(trace.failPhase, FAIL_PHASES),
    endpoint: enumOrNull(trace.endpoint, ENDPOINTS),
    stream: boolToInt(trace.stream),
    dispatch: enumOrNull(trace.dispatch, DISPATCHES),
    ttftMs: numOrNull(trace.ttftMs),
    prefillMs: measured?.ms ?? null,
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
    waitMs: numOrNull(trace.waitMs),
    slotMs: numOrNull(trace.slotMs),
    prepareMs: numOrNull(trace.prepareMs),
    finishReason: strOrNull(trace.finishReason),
    promptTokens: numOrNull(trace.promptTokens),
    ...promptPartsOf(trace),
    cachedTokens: numOrNull(trace.cachedTokens),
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
    db.delete(traces).where(isNotNull(traces.sourceFile)).run();
    // No live files means no valid watermarks; clear them so a recreated dir is
    // re-ingested from scratch and the table never tracks vanished files.
    db.delete(traceFiles).run();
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
      db.delete(traces).where(eq(traces.sourceFile, row.name)).run();
      db.delete(traceFiles).where(eq(traceFiles.name, row.name)).run();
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
      if (increment.mode === 'replace') db.delete(traces).where(eq(traces.sourceFile, name)).run();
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

  return { files, records, pruned: 0, warnings };
}
