/** The times and speeds of one turn, from the numbers its trace row stores. */

import { PREFILL_MIN_TOKENS } from '../prefill-rule.js';

/** Null: the record has no such number. */
export interface StoredTurn {
  ttftMs: number | null;
  /** Measured prefill window (wall-clock). */
  prefillMs: number | null;
  /** The GPU's own part of that window. */
  ownPrefillMs: number | null;
  prefillTokens: number | null;
  /** Native reports 0 for a rate it could not measure. */
  decodeTps: number | null;
  durationMs: number | null;
  queueMs: number | null;
  loadWaitMs: number | null;
  resolveMs: number | null;
  preDispatchMs: number | null;
  waitMs: number | null;
  slotMs: number | null;
  prepareMs: number | null;
  promptTokens: number | null;
  cachedTokens: number | null;
  outputTokens: number | null;
  ctxWindow: number | null;
}

/** The prefill that a speed is taken from: long enough, and timed by the GPU's own part where the record has it. */
export function ratedPrefill(turn: StoredTurn): { tokens: number; ms: number } | null {
  const { ownPrefillMs, prefillMs, prefillTokens } = turn;
  const ms = ownPrefillMs !== null && ownPrefillMs > 0 ? ownPrefillMs : prefillMs;
  if (ms === null || ms <= 0 || prefillTokens === null || prefillTokens < PREFILL_MIN_TOKENS) return null;
  return { tokens: prefillTokens, ms };
}

export function prefillTps(turn: StoredTurn): number | null {
  const rated = ratedPrefill(turn);
  return rated === null ? null : (rated.tokens * 1000) / rated.ms;
}

/** Output tokens after the first and their wall ms, derived exactly the way native computes `decodeTps`. */
export function ratedDecode({ decodeTps, outputTokens }: StoredTurn): { tokens: number; ms: number } | null {
  if (decodeTps === null || decodeTps <= 0 || outputTokens === null || outputTokens <= 1) return null;
  return { tokens: outputTokens - 1, ms: ((outputTokens - 1) * 1000) / decodeTps };
}

/** Handler start to the end of the dispatch. */
export function totalMs({ preDispatchMs, durationMs }: StoredTurn): number | null {
  return durationMs === null ? null : (preDispatchMs ?? 0) + durationMs;
}

/** Percent of the context window in use at turn end. */
export function ctxFillPct({ ctxWindow, promptTokens, outputTokens }: StoredTurn): number | null {
  if (ctxWindow === null || ctxWindow <= 0) return null;
  return (100 * ((promptTokens ?? 0) + (outputTokens ?? 0))) / ctxWindow;
}

/** Prompt tokens net of the cached prefix. */
export function netInput({ promptTokens, cachedTokens }: StoredTurn): number {
  return Math.max((promptTokens ?? 0) - (cachedTokens ?? 0), 0);
}

export interface PhaseTimes {
  /** The row carries a measured prefill window. */
  measured: boolean;
  queue: number;
  loadWait: number;
  resolve: number;
  wait: number;
  slot: number;
  prepare: number;
  /** Time to first token of a row without a prefill window. */
  firstToken: number;
  /** Time to first token outside the window, slot and prepare. */
  setup: number;
  prefill: number;
  decode: number;
  /** Pre-dispatch time plus duration. */
  total: number;
}

const atLeastZero = (value: number | null): number => (value !== null && value > 0 ? value : 0);

/**
 * A turn's phases bounded as `turnPhases` of the UI bounds them: admission phases within the pre-dispatch time, the
 * rest within the duration. Their sum never passes `total`, so a summed bar never passes 100 %.
 */
export function phaseTimes(turn: StoredTurn): PhaseTimes {
  const pre = atLeastZero(turn.preDispatchMs);
  const duration = atLeastZero(turn.durationMs);
  const queue = Math.min(atLeastZero(turn.queueMs), pre);
  const loadWait = Math.min(atLeastZero(turn.loadWaitMs), pre - queue);
  const resolve = Math.min(atLeastZero(turn.resolveMs), pre - queue - loadWait);

  const window = atLeastZero(turn.prefillMs);
  const measured = window > 0 && atLeastZero(turn.prefillTokens) > 0;
  const ttft = atLeastZero(turn.ttftMs);
  const lead = Math.min(ttft > 0 ? ttft : measured ? window : 0, duration);
  const prefill = measured ? Math.min(window, lead) : 0;
  const wait = Math.min(atLeastZero(turn.waitMs), duration - lead);
  const decode = Math.min(ratedDecode(turn)?.ms ?? 0, duration - lead - wait);
  // Slot and prepare lie in the time to first token; a turn that never had one keeps them in the rest of its duration.
  const room = lead > 0 ? lead - prefill : duration - wait - decode;
  const slot = Math.min(atLeastZero(turn.slotMs), room);
  const prepare = Math.min(atLeastZero(turn.prepareMs), room - slot);
  const rest = lead - prefill - (lead > 0 ? slot + prepare : 0);
  return {
    measured,
    queue,
    loadWait,
    resolve,
    wait,
    slot,
    prepare,
    firstToken: measured ? 0 : rest,
    setup: measured ? rest : 0,
    prefill,
    decode,
    total: pre + duration,
  };
}

/** The setup phase of a turn that has both a prefill window and a first token. */
export function setupMs(turn: StoredTurn, phases: PhaseTimes): number | null {
  return phases.measured && turn.ttftMs !== null ? phases.setup : null;
}
