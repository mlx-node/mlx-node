// The engine scale of the woff-build Work session (record-portato-run.ts, patch 5). The session ran on 2026-11-26,
// before PR #456 ("perf(inkling2): faster real-world inference", merged 2026-12-01). Its measured before -> after on an
// M5 Max, Inkling-2-Mini Q4_K_XL with its DFlash2 draft:
//   decode at 3.6K context, T=1.0: 92.6 -> 150.2 tok/s (x1.62)
//   prefill at 3.6K: 1,318 -> 2,882 tok/s (x2.19); at 42.8K: 1,613 -> 2,201 tok/s (x1.36)
// The rule, per model call (the engine's trace line of the call):
// 1. Decode: the recorded speed x1.62 (the session sampled, the PR's T=1.0 row), but never above the cap: 150 tok/s at
//    3.6K tokens of prompt or less, falling linearly to 24 % less at 120K (the depth fall of Inkling-2-Mini in
//    make-control-panel-mock.ts). Decode time = (output - 1) / speed, as the engine and the agent count it.
// 2. Prefill: the recorded prefill time / the PR's ratio at the call's prompt size: x2.19 at 3.6K tokens or less, x1.36
//    at 42.8K or more, linear in log(tokens) between. The first token comes that much sooner; the rest of the first
//    token time (queue, setup) stays as recorded.
// 3. Tool time, the time between calls and every token count stay as recorded. The time map below moves every later
//    moment of the session earlier by the time the calls before it saved, so the order of events never changes.
// check-portato-mock.mjs holds the same rule and checks shown = rule(recorded) for every call and turn.

export const ENGINE_PR = 456;
export const DECODE_FACTOR = 1.62;
export const DECODE_CAP = 150;
const CAP_FROM = 3_600;
const CAP_TO = 120_000;
const CAP_FALL = 0.24;
const PREFILL_LOW = { tokens: 3_600, ratio: 2.19 } as const;
const PREFILL_HIGH = { tokens: 42_800, ratio: 1.36 } as const;

/** The decode cap at a prompt of `tokens`. */
export function decodeCap(tokens: number): number {
  const depth = Math.min(Math.max(tokens - CAP_FROM, 0), CAP_TO - CAP_FROM) / (CAP_TO - CAP_FROM);
  return DECODE_CAP * (1 - CAP_FALL * depth);
}

/** The PR's prefill speed ratio at a prompt of `tokens`. */
export function prefillRatio(tokens: number): number {
  if (tokens <= PREFILL_LOW.tokens) return PREFILL_LOW.ratio;
  if (tokens >= PREFILL_HIGH.tokens) return PREFILL_HIGH.ratio;
  const at = Math.log(tokens / PREFILL_LOW.tokens) / Math.log(PREFILL_HIGH.tokens / PREFILL_LOW.tokens);
  return PREFILL_LOW.ratio + (PREFILL_HIGH.ratio - PREFILL_LOW.ratio) * at;
}

/** The recorded figures of one model call that the rule reads. */
export interface RecordedCall {
  promptTokens: number;
  outputTokens: number;
  ttftMs: number;
  prefillMs: number;
  decodeTps: number;
  durationMs: number;
}

export interface ScaledCall {
  prefillMs: number;
  ttftMs: number;
  decodeTps: number;
  durationMs: number;
  /** How much sooner the first token comes, and how much shorter the decode is, in ms. */
  prefillSavedMs: number;
  decodeSavedMs: number;
}

const decodeMs = (output: number, tps: number): number => (Math.max(output - 1, 0) * 1000) / tps;

export function scaleCall(call: RecordedCall): ScaledCall {
  const prefillMs = call.prefillMs / prefillRatio(call.promptTokens);
  const decodeTps = Math.min(call.decodeTps * DECODE_FACTOR, decodeCap(call.promptTokens));
  const prefillSavedMs = call.prefillMs - prefillMs;
  const decodeSavedMs = decodeMs(call.outputTokens, call.decodeTps) - decodeMs(call.outputTokens, decodeTps);
  return {
    prefillMs,
    ttftMs: call.ttftMs - prefillSavedMs,
    decodeTps,
    durationMs: call.durationMs - prefillSavedMs - decodeSavedMs,
    prefillSavedMs,
    decodeSavedMs,
  };
}

/** The agent's decode speed of a turn over its calls: rated tokens over decode time (mlx-agent's `perf`). */
export function turnDecodeTps(calls: ReadonlyArray<{ outputTokens: number; decodeTps: number }>): number {
  let tokens = 0;
  let ms = 0;
  for (const call of calls) {
    tokens += Math.max(call.outputTokens - 1, 0);
    ms += decodeMs(call.outputTokens, call.decodeTps);
  }
  return (tokens * 1000) / ms;
}

/** A recorded stretch of time [from, to] that now takes `length` ms. */
export interface Piece {
  from: number;
  to: number;
  length: number;
}

/**
 * Recorded time -> shown time. Inside a piece the time is stretched linearly; elsewhere it moves earlier by what the
 * pieces before it saved. Monotone, so the order of events holds.
 */
export class TimeMap {
  private readonly pieces: Piece[];

  constructor(pieces: readonly Piece[]) {
    this.pieces = [...pieces].sort((a, b) => a.from - b.from);
    let end = -Infinity;
    for (const piece of this.pieces) {
      if (piece.from < end) throw new Error(`time pieces overlap at ${piece.from}`);
      if (piece.to < piece.from || piece.length < 0 || piece.length > piece.to - piece.from)
        throw new Error(`a bad time piece at ${piece.from}`);
      end = piece.to;
    }
  }

  at(t: number): number {
    let saved = 0;
    for (const piece of this.pieces) {
      if (t >= piece.to) {
        saved += piece.to - piece.from - piece.length;
        continue;
      }
      if (t > piece.from) return piece.from - saved + ((t - piece.from) * piece.length) / (piece.to - piece.from);
      break;
    }
    return t - saved;
  }

  /** The whole time the pieces saved. */
  saved(): number {
    return this.pieces.reduce((sum, piece) => sum + piece.to - piece.from - piece.length, 0);
  }
}
