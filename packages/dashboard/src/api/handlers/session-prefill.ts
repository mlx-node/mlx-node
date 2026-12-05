/**
 * SQLite `traces` prefill fallback for `GET /api/sessions/:id`.
 *
 * Older `mlx-agent` builds omit `prefill_tokens` and `prefill_calls` from
 * `turn_completed.perf` in `updates.jsonl`, even though the inference server
 * already wrote per-call measured prefill (`prefill_ms`, `prefill_tokens`) to
 * the `traces` table tagged with `client_session = <session id>`.
 *
 * Each turn's precision-aware timestamp interval is matched against `traces`
 * in one indexed range scan (`idx_traces_client_session_ts`) using candidate
 * ownership across surviving turns, trailing open turns, and discarded rewind
 * intervals so ambiguous overlaps leave prefill unset rather than
 * misattributing or double-counting. Cached `SessionDetailResponse` /
 * `TurnMetric` objects from `AgentSessionsReader` are never mutated.
 */

import type { DatabaseSync } from 'node:sqlite';

import { turnWindows } from '../../agent-sessions/timeline.js';
import { turnTimingOf } from '../../agent-sessions/transcript.js';
import type { SessionDetailResponse, TranscriptEntry, TurnMetric } from '../../agent-sessions/types.js';
import { toNum } from '../context.js';

/** Maximum sub-second truncation lost by whole-second envelope timestamps. */
const FLOOR_SLACK_MS = 999;

const MAX_SAFE = String(Number.MAX_SAFE_INTEGER);

const TRACE_PREFILL_SQL = `
  SELECT ts,
         CASE WHEN typeof(duration_ms) IN ('integer', 'real') AND duration_ms >= 0
              THEN CAST(duration_ms AS REAL) ELSE NULL END AS durationMs,
         CAST(prefill_ms AS REAL) AS prefillMs,
         prefill_tokens AS prefillTokens,
         client_turn AS clientTurn
  FROM traces
  WHERE client_session = ?
    AND client_call = 'turn'
    AND outcome = 'ok'
    AND typeof(ts) IN ('integer', 'real')
    AND ts >= ? AND ts <= ?
    AND ts <= ${MAX_SAFE}
    AND typeof(prefill_ms) IN ('integer', 'real')
    AND prefill_ms > 0
    AND typeof(prefill_tokens) = 'integer'
    AND prefill_tokens > 0
    AND prefill_tokens <= ${MAX_SAFE}
    AND (client_turn IS NULL OR (typeof(client_turn) = 'integer' AND client_turn >= 0 AND client_turn <= ${MAX_SAFE}))
  ORDER BY ts ASC, id ASC
`;

interface TurnInterval {
  minStartMs: number;
  endMs: number;
  maxEndMs: number;
  /** Earliest timed prompt or work entry in the turn window, or `null` when derived only from `elapsedMs`. */
  entryStartMs: number | null;
  startFloored: boolean;
  endFloored: boolean;
  /** Expected 1-based `client_turn` (`promptIndex + 1`), or `null` when unknown. */
  expectedClientTurn: number | null;
  /** True when the turn window holds >1 prompt entry or conflicting prompt indices (e.g. an unfinished prompt before a completed one). */
  conflictingPrompt: boolean;
}

type Candidate =
  | {
      kind: 'turn';
      index: number;
      minStartMs: number;
      maxEndMs: number;
      expectedClientTurn: number | null;
    }
  | {
      kind: 'open';
      minStartMs: number;
      maxEndMs: number;
      expectedClientTurn: number | null;
    }
  | {
      kind: 'rewound';
      minStartMs: number;
      maxEndMs: number;
      clientTurns: ReadonlySet<number> | null;
    };

interface TracePrefillRow {
  ts: number;
  durationMs: number | null;
  prefillMs: number;
  prefillTokens: number;
  clientTurn: number | null;
}

interface TurnEntriesInfo {
  /** Earliest timed prompt (`user` excluding interjections/notes, or `wake`), or `null`. */
  promptMs: number | null;
  /** Earliest timed turn-work entry (never `subagent`), or `null`. */
  workMs: number | null;
  /** Unique `promptIndex` of non-interjection, non-note `user` entries (even if untimed), or `null`. */
  promptIndex: number | null;
  /** True when the window holds >1 prompt entry (`user` excluding interjections/notes, or `wake`) or conflicting `promptIndex` values. */
  conflictingPrompt: boolean;
}

interface OpenEntriesInfo {
  hasWork: boolean;
  startMs: number | null;
  promptIndex: number | null;
  conflictingPrompt: boolean;
}

function isTurnWork(entry: TranscriptEntry): boolean {
  return (
    entry.kind === 'user' ||
    entry.kind === 'assistant' ||
    entry.kind === 'thinking' ||
    entry.kind === 'tool' ||
    entry.kind === 'plan'
  );
}

/**
 * Extracts earliest timed prompt (`user` excluding interjections/notes, or `wake`),
 * earliest timed turn-work entry (never `subagent`), `promptIndex`, and prompt-conflict state from `entries`.
 */
function readTurnEntries(entries: readonly TranscriptEntry[] | undefined): TurnEntriesInfo {
  if (entries === undefined || entries.length === 0) {
    return { promptMs: null, workMs: null, promptIndex: null, conflictingPrompt: false };
  }
  let promptMs: number | null = null;
  let workMs: number | null = null;
  let promptCount = 0;
  let promptIndex: number | null = null;
  let promptIndexConflict = false;
  for (const e of entries) {
    const isTypedUser = e.kind === 'user' && e.interjection !== true && e.note !== true;
    const isPrompt = isTypedUser || e.kind === 'wake';
    if (isPrompt) {
      promptCount += 1;
      if (isTypedUser && e.promptIndex !== null && Number.isSafeInteger(e.promptIndex) && e.promptIndex >= 0) {
        if (promptIndex === null) promptIndex = e.promptIndex;
        else if (promptIndex !== e.promptIndex) promptIndexConflict = true;
      }
    }
    if (!Number.isFinite(e.ts) || e.ts <= 0) continue;
    if (isPrompt) {
      if (promptMs === null || e.ts < promptMs) promptMs = e.ts;
    }
    if (isTurnWork(e)) {
      if (workMs === null || e.ts < workMs) workMs = e.ts;
    }
  }
  const conflictingPrompt = promptCount > 1 || promptIndexConflict;
  return { promptMs, workMs, promptIndex: conflictingPrompt ? null : promptIndex, conflictingPrompt };
}

/** Extracts work presence, earliest timed prompt/work entry, `promptIndex`, and prompt-conflict state from the trailing open window. */
function readOpenEntries(entries: readonly TranscriptEntry[] | undefined): OpenEntriesInfo {
  if (entries === undefined || entries.length === 0) {
    return { hasWork: false, startMs: null, promptIndex: null, conflictingPrompt: false };
  }
  let hasWork = false;
  let startMs: number | null = null;
  let promptCount = 0;
  let promptIndex: number | null = null;
  let promptIndexConflict = false;
  for (const e of entries) {
    const isTypedUser = e.kind === 'user' && e.interjection !== true && e.note !== true;
    const isPrompt = isTypedUser || e.kind === 'wake';
    if (isPrompt) {
      promptCount += 1;
      if (isTypedUser && e.promptIndex !== null && Number.isSafeInteger(e.promptIndex) && e.promptIndex >= 0) {
        if (promptIndex === null) promptIndex = e.promptIndex;
        else if (promptIndex !== e.promptIndex) promptIndexConflict = true;
      }
    }
    if (e.kind === 'wake' || isTurnWork(e)) {
      hasWork = true;
      if (Number.isFinite(e.ts) && e.ts > 0 && (startMs === null || e.ts < startMs)) {
        startMs = e.ts;
      }
    }
  }
  const conflictingPrompt = promptCount > 1 || promptIndexConflict;
  return { hasWork, startMs, promptIndex: conflictingPrompt ? null : promptIndex, conflictingPrompt };
}

function candidateOwns(c: Candidate, r: TracePrefillRow, rStart: number | null): boolean {
  if (r.ts < c.minStartMs || r.ts > c.maxEndMs) return false;
  if (rStart !== null && (rStart < c.minStartMs || rStart > c.maxEndMs)) return false;
  if (c.kind === 'rewound') {
    return c.clientTurns === null || r.clientTurn === null || c.clientTurns.has(r.clientTurn);
  }
  return c.expectedClientTurn === null || r.clientTurn === null || r.clientTurn === c.expectedClientTurn;
}

/**
 * Enrich turns missing `prefillMs` / `prefillTokens` from SQLite `traces`.
 * Returns `detail` unchanged when no turn needs fallback, no traces match, or
 * SQLite lookup fails; never mutates `detail`, `detail.turns`, or any `TurnMetric`.
 */
export function withTracePrefill(sqlite: DatabaseSync, detail: SessionDetailResponse): SessionDetailResponse {
  const turnCount = detail.turns.length;
  if (turnCount === 0) return detail;

  const timing = turnTimingOf(detail.turns);
  const windows = turnWindows(detail.transcript);
  const closed = windows.filter((w) => w.end !== null);
  const open = windows.find((w) => w.end === null && w.number === turnCount + 1);

  const intervals: Array<TurnInterval | null> = Array.from({ length: turnCount }, () => null);
  let prevMinEnd: number | null = null;
  for (let k = 0; k < turnCount; k += 1) {
    const metric = detail.turns[k]!;
    const endMs = metric.ts;
    if (!Number.isFinite(endMs) || endMs <= 0) continue;

    const endFloored = timing?.endFloored[k] ?? false;
    const startFloored = timing?.startFloored[k] ?? false;
    const maxEndMs = endFloored ? endMs + FLOOR_SLACK_MS : endMs;
    const info = readTurnEntries(closed[k]?.entries);
    const entryStartMs = info.promptMs ?? info.workMs;
    const measuredStartMin =
      metric.elapsedMs !== null && Number.isFinite(metric.elapsedMs) && metric.elapsedMs > 0
        ? Math.floor(endMs - metric.elapsedMs)
        : null;
    // When `turn_completed` is whole-second floored and a timed prompt exists, avoid pulling `minStartMs` up to
    // 999 ms backward into the preceding second via `endMs - elapsedMs`.
    const rawStartMin =
      endFloored && info.promptMs !== null
        ? info.promptMs
        : entryStartMs !== null && measuredStartMin !== null
          ? Math.min(entryStartMs, measuredStartMin)
          : (entryStartMs ?? measuredStartMin);
    if (rawStartMin === null) {
      prevMinEnd = endMs;
      continue;
    }

    const minStartMs =
      prevMinEnd !== null && rawStartMin < prevMinEnd && prevMinEnd <= maxEndMs ? prevMinEnd : rawStartMin;
    if (maxEndMs < minStartMs) {
      prevMinEnd = endMs;
      continue;
    }

    const timingConflict = timing?.turnPromptConflicts[k];
    const conflictingPrompt =
      timingConflict !== undefined ? timingConflict || info.conflictingPrompt : info.conflictingPrompt;
    const rawPromptIndex =
      timing !== undefined && k < timing.turnPromptIndices.length ? timing.turnPromptIndices[k]! : info.promptIndex;
    const promptIndex = conflictingPrompt ? null : rawPromptIndex;
    const expectedClientTurn = promptIndex !== null ? promptIndex + 1 : null;
    intervals[k] = {
      minStartMs,
      endMs,
      maxEndMs,
      entryStartMs,
      startFloored,
      endFloored,
      expectedClientTurn,
      conflictingPrompt,
    };
    prevMinEnd = endMs;
  }

  const openInfo = readOpenEntries(open?.entries);
  const openStartMs = openInfo.startMs;
  const openStartFloored = timing?.openStartFloored ?? false;
  const openConflictingPrompt =
    timing !== undefined ? timing.openPromptConflict || openInfo.conflictingPrompt : openInfo.conflictingPrompt;
  const openPromptIndex = openConflictingPrompt
    ? null
    : timing !== undefined
      ? timing.openPromptIndex
      : openInfo.promptIndex;
  const openExpectedClientTurn = openPromptIndex !== null ? openPromptIndex + 1 : null;

  // Cap floored-end slack at an exact-ms next turn start, or disable slack before an untimed/invalid neighbor.
  for (let k = 0; k < turnCount; k += 1) {
    const iv = intervals[k];
    if (iv === null || !iv.endFloored) continue;
    if (k + 1 < turnCount) {
      const next = intervals[k + 1];
      if (next === null) {
        iv.maxEndMs = iv.endMs;
      } else if (next.entryStartMs !== null && !next.startFloored) {
        iv.maxEndMs = Math.max(iv.endMs, Math.min(iv.maxEndMs, next.entryStartMs));
      }
    } else if (openInfo.hasWork) {
      if (openStartMs === null) {
        iv.maxEndMs = iv.endMs;
      } else if (!openStartFloored) {
        iv.maxEndMs = Math.max(iv.endMs, Math.min(iv.maxEndMs, openStartMs));
      }
    }
  }

  const needs: boolean[] = Array.from({ length: turnCount }, () => false);
  let anyNeeded = false;
  let minNeededStart = Number.POSITIVE_INFINITY;
  let maxNeededEnd = Number.NEGATIVE_INFINITY;
  const candidates: Candidate[] = [];

  for (let k = 0; k < turnCount; k += 1) {
    const turn = detail.turns[k]!;
    const iv = intervals[k];
    if (turn.copied === true || iv === null) continue;
    candidates.push({
      kind: 'turn',
      index: k,
      minStartMs: iv.minStartMs,
      maxEndMs: iv.maxEndMs,
      expectedClientTurn: iv.expectedClientTurn,
    });
    if (!iv.conflictingPrompt && (turn.prefillMs === null || turn.prefillTokens === null)) {
      needs[k] = true;
      anyNeeded = true;
      if (iv.minStartMs < minNeededStart) minNeededStart = iv.minStartMs;
      if (iv.maxEndMs > maxNeededEnd) maxNeededEnd = iv.maxEndMs;
    }
  }
  if (!anyNeeded) return detail;

  if (openStartMs !== null) {
    candidates.push({
      kind: 'open',
      minStartMs: openStartMs,
      maxEndMs: Number.POSITIVE_INFINITY,
      expectedClientTurn: openExpectedClientTurn,
    });
  }
  for (const r of timing?.rewound ?? []) {
    candidates.push({
      kind: 'rewound',
      minStartMs: r.minStartMs,
      maxEndMs: r.maxEndMs,
      clientTurns: r.clientTurns,
    });
  }

  const minQueryTs = Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Math.floor(minNeededStart)));
  const maxQueryTs = Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Math.ceil(maxNeededEnd)));
  if (minQueryTs > maxQueryTs) return detail;

  let rawRows: Array<Record<string, unknown>>;
  try {
    rawRows = sqlite.prepare(TRACE_PREFILL_SQL).all(detail.session.id, minQueryTs, maxQueryTs) as Array<
      Record<string, unknown>
    >;
  } catch (err) {
    console.warn('[dashboard] session trace prefill lookup failed:', err);
    return detail;
  }
  if (rawRows.length === 0) return detail;

  const rows: TracePrefillRow[] = [];
  for (const raw of rawRows) {
    const ts = toNum(raw.ts);
    const prefillMs = toNum(raw.prefillMs);
    const prefillTokens = toNum(raw.prefillTokens);
    if (
      ts === null ||
      ts < 0 ||
      prefillMs === null ||
      prefillMs <= 0 ||
      prefillTokens === null ||
      !Number.isSafeInteger(prefillTokens) ||
      prefillTokens <= 0
    ) {
      continue;
    }
    const durationMs = toNum(raw.durationMs);
    const clientTurn = toNum(raw.clientTurn);
    rows.push({
      ts,
      durationMs: durationMs !== null && durationMs >= 0 ? durationMs : null,
      prefillMs,
      prefillTokens,
      clientTurn: clientTurn !== null && Number.isSafeInteger(clientTurn) && clientTurn >= 0 ? clientTurn : null,
    });
  }
  if (rows.length === 0) return detail;

  const buckets: TracePrefillRow[][] = Array.from({ length: turnCount }, () => []);
  const ambiguous = new Uint8Array(turnCount);

  candidates.sort((a, b) => a.minStartMs - b.minStartMs);
  const active: Candidate[] = [];
  let nextCand = 0;

  for (const r of rows) {
    let write = 0;
    for (let i = 0; i < active.length; i += 1) {
      const c = active[i]!;
      if (c.maxEndMs >= r.ts) {
        active[write] = c;
        write += 1;
      }
    }
    active.length = write;

    while (nextCand < candidates.length && candidates[nextCand]!.minStartMs <= r.ts) {
      const c = candidates[nextCand]!;
      nextCand += 1;
      if (c.maxEndMs >= r.ts) active.push(c);
    }

    if (active.length === 0) continue;

    const rStart = r.durationMs !== null ? r.ts - r.durationMs : null;
    let owner: Candidate | null = null;
    let multiple = false;
    let multipleOwners: Candidate[] | null = null;
    for (let i = 0; i < active.length; i += 1) {
      const c = active[i]!;
      if (!candidateOwns(c, r, rStart)) continue;
      if (owner === null) {
        owner = c;
      } else {
        if (!multiple) {
          multiple = true;
          multipleOwners = [owner, c];
        } else {
          multipleOwners!.push(c);
        }
      }
    }
    if (owner === null) continue;
    if (multiple) {
      for (const o of multipleOwners!) {
        if (o.kind === 'turn') ambiguous[o.index] = 1;
      }
    } else if (owner.kind === 'turn') {
      buckets[owner.index]!.push(r);
    }
  }

  let nextTurns: TurnMetric[] | null = null;
  for (let k = 0; k < turnCount; k += 1) {
    if (!needs[k] || ambiguous[k] === 1) continue;
    const matched = buckets[k]!;
    if (matched.length === 0) continue;

    let seenClientTurn: number | null = null;
    let mixedClientTurn = false;
    for (const r of matched) {
      if (r.clientTurn === null) continue;
      if (seenClientTurn === null) seenClientTurn = r.clientTurn;
      else if (seenClientTurn !== r.clientTurn) {
        mixedClientTurn = true;
        break;
      }
    }
    if (mixedClientTurn) continue;

    const turn = detail.turns[k]!;
    if (turn.modelCalls !== null && matched.length > turn.modelCalls) continue;

    let sumMs = 0;
    let sumTokens = 0;
    for (const r of matched) {
      sumMs += r.prefillMs;
      sumTokens += r.prefillTokens;
    }
    if (!Number.isFinite(sumMs) || sumMs <= 0 || !Number.isSafeInteger(sumTokens) || sumTokens <= 0) continue;

    nextTurns ??= detail.turns.slice();
    nextTurns[k] = {
      ...turn,
      prefillMs: sumMs,
      prefillTokens: sumTokens,
      prefillCalls: matched.length,
    };
  }

  return nextTurns === null ? detail : { ...detail, turns: nextTurns };
}
