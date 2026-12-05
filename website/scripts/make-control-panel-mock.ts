// Writes src/data/control-panel.json: the answers the site's Control Panel views draw (Overview; Metrics on its Summary,
// Speed and Speculation tabs; one session and one turn's timeline; Models; Engine). Every row is made by this script
// from a fixed seed, except the session: it is the owner's recorded Work session (src/data/work-session.json, written
// by record-portato-run.ts --work).
//
//   TZ=UTC oxnode scripts/make-control-panel-mock.ts      (in website/; it runs `vp fmt` on the file it writes)
//
// The seed is fixed, so a second run writes the same bytes.
//
// How the numbers stay true to each other:
// 1. The unit is one model call (a trace row, what the app's Metrics pages call a turn). The script simulates
//    conversations call by call and writes each call as a `MetricsTraceRecord` line.
// 2. The lines of the last 14 days go through the app's own ingest and the app's own route handlers
//    (`ingestTraces`, `handleMetricsSummary`, `handleMetricsTimeseries`, `handleMetricsTurns`), so every total,
//    quantile, phase share and "vs previous" value is the app's arithmetic, not this script's.
// 3. The year of token activity is those 14 days (summed with the app's day rule) plus older day rows made here,
//    passed through the app's `tokenActivity`.
// 4. Every call decodes with its model's DFlash2 draft, as the app runs these two models. Its speculation figures
//    (cycles, tokens per cycle, drafts kept at each position) follow from its decode speed and the measured cycle
//    time (see `speculation`); the session's calls keep the figures their trace lines recorded.
// 5. The Engine page's last hour is engine runtime records (`proc`, `load`, `sample`, `sched` lines) made from the same
//    calls, through the app's `ingestRuntime` and `handleRuntimeSeries`. The Models page's catalog is the app's
//    `catalogWithState`, read on an empty folder, with the two models marked installed (see `catalog`).
// 6. The session page and its timeline are the recorded session's, as the app's handlers answered them, its speeds
//    and times scaled to the current engine (PR #456, scripts/engine-scale.ts). Its 55 model calls are trace lines
//    here too, with the recorded token counts and the scaled times, at their recorded times (2026-11-26), so the
//    7-day totals count the same rows the session page does.
//
// Times are written as UTC wall-clock ms (the script must run with TZ=UTC). The site shifts every one of them into the
// visitor's zone, so the pictures read the same everywhere: see src/portato/cp/clock.ts.
// Model names come from the catalog: only entries `visibleCatalog` offers a 128 GB Mac are accepted.
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { catalogBuildSlug, catalogDraftSlug, visibleCatalog } from '../../packages/agent/src/catalog.ts';
import type { ApiRequest, WorkerApiContext } from '../../packages/dashboard/src/api/context.ts';
import {
  handleMetricsDistributions,
  handleMetricsModels,
  handleMetricsSpeculative,
  handleMetricsSummary,
  handleMetricsTimeseries,
  handleMetricsTurns,
} from '../../packages/dashboard/src/api/handlers/metrics.ts';
import { handleRuntimeSeries } from '../../packages/dashboard/src/api/handlers/runtime.ts';
import { bucketSql } from '../../packages/dashboard/src/api/sql.ts';
import { dayText, tokenActivity, type TokenDay } from '../../packages/dashboard/src/api/token-activity-rules.ts';
import { catalogWithState } from '../../packages/dashboard/src/catalog.ts';
import { openDashboardDb } from '../../packages/dashboard/src/db/open.ts';
import { ingestRuntime } from '../../packages/dashboard/src/ingest/runtime.ts';
import { ingestTraces } from '../../packages/dashboard/src/ingest/traces.ts';
import type { RuntimeLive } from '../../packages/dashboard/src/live.ts';
import { formatCount, formatTps } from '../../packages/dashboard/ui/src/lib/format.ts';
import { LANE_HOLD_SECONDS, RATE_WINDOW_SECONDS } from '../../packages/dashboard/ui/src/lib/metric-strings.ts';
import { decodeSpeed, prefillSpeed, ratedSpeed } from '../../packages/dashboard/ui/src/lib/metrics-view.ts';
import { DECODE_FACTOR } from './engine-scale.ts';

const OUT = fileURLToPath(new URL('../src/data/control-panel.json', import.meta.url));

if (new Date().getTimezoneOffset() !== 0) throw new Error('run with TZ=UTC: times are written as UTC wall-clock ms');

const SEED = 20261130;
const MIN = 60_000;
const HOUR = 3_600_000;
const DAY = 86_400_000;
const GIB = 1024 ** 3;
/** The frozen clock of every picture: Monday 2026-11-30 21:30:00. */
const NOW = Date.UTC(2026, 10, 30, 21, 30, 0);
const TODAY = Date.UTC(2026, 10, 30);
const TRACE_DAYS = 14;
const FIRST_DAY = Date.UTC(2026, 3, 13);
const PID = 4821;
const PORT = 55011;
const ENGINE_STARTED = Date.UTC(2026, 10, 30, 8, 52, 14);
/**
 * The engine's loads of today, as long as the engine's `load` records of this M5 Max took (metrics/runtime, 2026-11-24
 * to 2026-11-30, warmup included): Qwen3.8-27B 44.9 to 70.4 s over six loads (51.4 s on 2026-11-30, the one used
 * here), Inkling-2-Mini 33.8 and 35.6 s (their mean here). Inkling-2-Mini is loaded for the evening's Chat block.
 */
const QWEN_LOAD = { start: ENGINE_STARTED + 1_900, ms: 51_421 };
const INKLING_LOAD = { start: Date.UTC(2026, 10, 30, 20, 33, 21), ms: 34_730 };
/**
 * Memory, from the same records: MLX active memory of a process with Qwen3.8-27B and its draft loaded, 29.4 GiB
 * (median of its samples); with Inkling-2-Mini and its draft, 16.6 GiB; RSS 2 to 6 GiB, the MLX cache about 0.1 GiB.
 * The engine's wired limit and the Mac's memory are what its `proc` record states on this 128 GB M5 Max.
 */
const ACTIVE = { qwen: 29.4 * GIB, inkling: 16.6 * GIB };
const WIRED_LIMIT = 115_448_725_504;
const TOTAL_MEM = 137_438_953_472;
/** KV bytes per token held beyond what the active figure above already counts (the flat cache of a long prompt). */
const KV_BYTES = 2_600;
/** The recorded session's folder, as the pictures show it (record-portato-run.ts, patch 4). */
const FOLDER = '~/workspace/github/woff-build';
/** Its one remote, on the owner's public GitHub account (shown with the owner's approval). */
const REMOTE = 'git@github.com:Brooooooklyn/woff-build.git';
const MODELS_DIR = '/path/to/models';
const CACHE_ROOT = '/path/to/cache';

// ---------------------------------------------------------------------------------------------------------------------
// Models: catalog entries only.

interface Model {
  id: string;
  label: string;
  build: string;
  type: string;
  ctx: number;
  /** Tokens of the system prompt and tool list a Work conversation starts with, and a Chat one. */
  workPrefix: number;
  chatPrefix: number;
}

const catalog = visibleCatalog(128 * GIB, 'darwin');

function catalogModel(label: string, build: string, type: string, ctx: number): Model {
  const entry = catalog.find((item) => item.label === label);
  if (entry === undefined) throw new Error(`${label} is not a visible catalog entry on a 128 GB Mac`);
  if (!entry.builds.some((item) => item.id === build)) throw new Error(`${label} has no build ${build} on macOS`);
  return { id: `${label}-${build}`, label, build, type, ctx, workPrefix: 10_416, chatPrefix: 1_504 };
}

const QWEN = catalogModel('Qwen3.8-27B', 'UD-Q4_K_XL', 'qwen3_5', 262_144);
/** The build the recorded session ran: the Inkling rows of every view are this build. */
const INKLING = catalogModel('Inkling-2-Mini', 'UD-Q4_K_M', 'inkling2', 1_048_576);
const MODELS = [QWEN, INKLING];

// ---------------------------------------------------------------------------------------------------------------------
// Seeded numbers.

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const rnd = mulberry32(SEED);
const between = (lo: number, hi: number): number => lo + (hi - lo) * rnd();
const int = (lo: number, hi: number): number => Math.floor(between(lo, hi + 1));
const clamp = (value: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, value));
function normal(mean: number, sd: number): number {
  const u = Math.max(rnd(), 1e-12);
  const v = rnd();
  return mean + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
const logn = (median: number, sigma: number): number => median * Math.exp(normal(0, sigma));
const round1 = (value: number): number => Math.round(value * 10) / 10;
const round3 = (value: number): number => Math.round(value * 1000) / 1000;

let idCounter = 0;
/** A UUID-shaped id from the seed. */
function uuid(): string {
  idCounter += 1;
  const hex = (n: number): string => {
    let out = '';
    for (let i = 0; i < n; i += 1) out += Math.floor(rnd() * 16).toString(16);
    return out;
  };
  return `019ad${hex(3)}-${hex(4)}-7${hex(3)}-9${hex(3)}-${hex(12)}`;
}

// ---------------------------------------------------------------------------------------------------------------------
// Speeds. Every constant is a published M5 Max 128 GB measurement (sources in DESIGN.md, part 3).

/** Lanes that decode at once on Qwen3.8-27B: the sum over lanes is 86.75 / 98.12 / 115.03 tok/s at 2 / 3 / 4. */
const LANE_SHARE = [1, 1, 0.52, 0.39, 0.345];

/** A call's decode speed as its lane's speed on a short prompt (`base`) times the fall of a deep prompt (`depth`). */
function decodeParts(model: Model, lanes: number, ctx: number): { base: number; depth: number } {
  if (model === QWEN) {
    // Alone, with its DFlash2 draft: 76.6 to 96.3 tok/s in the app's own captures; deep prompts are slower.
    const alone = clamp(normal(85, 6.5), 62, 99);
    return { base: alone * LANE_SHARE[Math.min(lanes, 4)]!, depth: 1 - (0.2 * Math.min(ctx, 120_000)) / 120_000 };
  }
  // Inkling-2-Mini with its DFlash2 draft: 139.9 to 150.2 tok/s at 3.6K; one turn at a time.
  return { base: clamp(normal(131, 10), 94, 152), depth: 1 - (0.24 * Math.min(ctx, 120_000)) / 120_000 };
}

function decodeTps(model: Model, lanes: number, ctx: number): number {
  const { base, depth } = decodeParts(model, lanes, ctx);
  return base * depth;
}

function prefillTps(model: Model, ctx: number): number {
  if (model === QWEN) {
    // 810.5 tok/s at 6.2K, 778.2 at 18.8K, 546.4 at 32.5K.
    const depth = ctx < 18_754 ? 1 - (0.04 * ctx) / 18_754 : Math.max(0.6, 0.96 - (0.29 * (ctx - 18_754)) / 13_734);
    return clamp(normal(815, 38), 700, 880) * depth;
  }
  // 2,882 tok/s at 3.6K, 2,201 at 42.8K.
  return clamp(normal(2_860, 120), 2_500, 3_050) * Math.max(0.7, 1 - (0.24 * ctx) / 42_800);
}

/** A day runs a little faster or slower as a whole (what else the machine does, how warm it is): within 4 %. */
const driftRnd = mulberry32(SEED + 7);
const DRIFT = Array.from({ length: 32 }, () => 1 + (driftRnd() - 0.5) * 0.08);
const dayDrift = (t: number): number => DRIFT[Math.floor((TODAY + DAY - t) / DAY) % DRIFT.length]!;

// ---------------------------------------------------------------------------------------------------------------------
// Speculation. Every call drafts with its model's DFlash2 companion: each cycle verifies the anchor and 7 proposals
// (docs/models.md, "Qwen3.8 DFlash2"). A cycle takes a measured time, so the tokens a cycle commits follow from the
// call's decode speed: tokens per cycle = speed x cycle time.
// - Qwen3.8-27B: one lane alone 61.6, 63.7 and 63.4 ms per cycle (62.9 here); a step of two, three and four lanes
//   83.4, 110.5 and 130.7 ms (docs/concurrent-inference.md, "DFlash2 lanes", M5 Max 128 GB, 2026-11-17). There a pair
//   of lanes kept 3.72 tokens per cycle; LANE_SHARE gives a lane of a pair 44 tok/s here, 3.7 tokens per cycle.
// - Inkling-2-Mini: the recorded session's cycle (its 55 trace lines: committed tokens per cycle over the recorded
//   speed, the median), shortened by PR #456's decode factor (scripts/engine-scale.ts).
// A deep prompt or a slow day lengthens the cycle; it does not change how many drafts are kept.
// The share kept at each draft position falls as in the engine's trace lines of these models: each position keeps
// about the same fraction of the one before, so the shares are q, q^2 ... q^7 with q set so they sum to the drafts
// kept per cycle (the engine's position shares sum to that mean).

interface Mtp {
  cycles: number;
  /** Committed tokens per cycle, the anchor included: output / cycles. */
  meanAccepted: number;
  meanDrafts: number;
  meanDepth: number;
  acceptByPos: number[];
}

const DRAFT_DEPTH = 7;
const QWEN_CYCLE_MS = [62.9, 62.9, 83.4, 110.5, 130.7];

interface RecordedCallLine {
  turn: number;
  recorded: {
    preDispatchMs: number;
    slotMs: number;
    prepareMs: number;
    promptTokens: number;
    cachedTokens: number;
    outputTokens: number;
    reasoningTokens: number;
    decodeTps: number;
    mtpCycles: number;
    mtpMeanAccepted: number;
    mtpMeanDrafts: number;
    mtpMeanDepth: number;
    mtpAcceptByPos: number[];
  };
  shown: { start: number; prefillMs: number; ttftMs: number; decodeTps: number; durationMs: number };
}

const recordedSession = JSON.parse(
  readFileSync(fileURLToPath(new URL('../src/data/work-session.json', import.meta.url)), 'utf8'),
) as {
  timelineTurn: number;
  detail: { session: { id: string; createdAt: string; lastActiveAt: string } & Record<string, unknown> } & Record<
    string,
    unknown
  > & { turns: Array<{ decodeTps: number; outputTokens: number; modelCalls: number }> };
  timeline: Record<string, unknown>;
  calls: RecordedCallLine[];
};

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}
const INKLING_CYCLE_MS =
  median(recordedSession.calls.map((line) => (1000 * line.recorded.mtpMeanAccepted) / line.recorded.decodeTps)) /
  DECODE_FACTOR;

/** The shares q, q^2 ... q^7 that sum to `drafts`: q by bisection. */
function positionShares(drafts: number): number[] {
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 60; i += 1) {
    const q = (lo + hi) / 2;
    let total = 0;
    for (let k = 1; k <= DRAFT_DEPTH; k += 1) total += q ** k;
    if (total < drafts) lo = q;
    else hi = q;
  }
  const q = (lo + hi) / 2;
  return Array.from({ length: DRAFT_DEPTH }, (_, k) => Math.round(q ** (k + 1) * 10_000) / 10_000);
}

function speculation(model: Model, lanes: number, base: number, output: number): Mtp {
  const cycleMs = model === QWEN ? QWEN_CYCLE_MS[Math.min(lanes, 4)]! : INKLING_CYCLE_MS;
  const perCycle = clamp((base * cycleMs) / 1000, 1, DRAFT_DEPTH + 1);
  const cycles = Math.max(1, Math.round(output / perCycle), Math.ceil(output / (DRAFT_DEPTH + 1)));
  const meanAccepted = output / cycles;
  return {
    cycles,
    meanAccepted,
    meanDrafts: meanAccepted - 1,
    meanDepth: DRAFT_DEPTH,
    acceptByPos: positionShares(meanAccepted - 1),
  };
}

// ---------------------------------------------------------------------------------------------------------------------
// One model call = one trace line.

interface Call {
  traceId: string;
  model: Model;
  start: number;
  /** End of the dispatch: the trace line's `ts`. */
  end: number;
  lanes: number;
  dispatch: 'start' | 'continue' | 'continue_tool';
  outcome: 'ok' | 'cancelled';
  prompt: number;
  cached: number;
  output: number;
  reasoning: number;
  preMs: number;
  slotMs: number;
  prepareMs: number;
  prefillMs: number;
  ttftMs: number;
  decodeTps: number;
  durationMs: number;
  /** Ends in a tool call: another call of the same answer follows. */
  toolStep: boolean;
  session: string | null;
  turn: number | null;
  coldHit: boolean | null;
  /** The DFlash2 figures of an answered call; a cancelled call writes none. */
  mtp: Mtp | null;
}

const calls: Call[] = [];

interface CallInput {
  model: Model;
  start: number;
  lanes: number;
  dispatch: Call['dispatch'];
  prompt: number;
  cached: number;
  output: number;
  toolStep: boolean;
  session: string | null;
  turn: number | null;
  cancelled?: boolean;
  slotMs?: number;
}

function makeCall(input: CallInput): Call {
  const fresh = input.prompt - input.cached;
  const restore = input.dispatch === 'start' && input.cached > 0;
  const preMs = round3(between(1.2, 4.5));
  const slotMs = round3(input.slotMs ?? 0);
  const prepareMs = round3(between(16, 52) + (restore ? between(96, 164) : 0));
  const prefillMs = round3((fresh * 1000) / prefillTps(input.model, input.prompt));
  const setupMs = between(105, 240);
  const ttftMs = round3(slotMs + prepareMs + prefillMs + setupMs);
  const parts = decodeParts(input.model, input.lanes, input.prompt);
  const tps = round3(parts.base * parts.depth * dayDrift(input.start));
  const output = input.cancelled === true ? Math.max(2, Math.round(input.output * between(0.15, 0.6))) : input.output;
  const durationMs = round3(ttftMs + ((output - 1) * 1000) / tps + between(6, 34));
  const call: Call = {
    traceId: uuid(),
    model: input.model,
    start: input.start,
    end: Math.round(input.start + preMs + durationMs),
    lanes: input.lanes,
    dispatch: input.dispatch,
    outcome: input.cancelled === true ? 'cancelled' : 'ok',
    prompt: input.prompt,
    cached: input.cached,
    output,
    reasoning: Math.round(output * between(0.22, 0.58)),
    preMs,
    slotMs,
    prepareMs,
    prefillMs,
    ttftMs,
    decodeTps: tps,
    durationMs,
    toolStep: input.toolStep,
    session: input.session,
    turn: input.turn,
    coldHit: restore ? true : input.dispatch === 'start' ? false : null,
    mtp: input.cancelled === true ? null : speculation(input.model, input.lanes, parts.base, output),
  };
  calls.push(call);
  return call;
}

/** Cached tokens are whole 16-token blocks of what the model already holds. */
const blocks = (tokens: number): number => Math.floor(tokens / 16) * 16;

interface Conversation {
  model: Model;
  kind: 'work' | 'chat';
  /** Tokens the model holds after the last call (its prompt and its answer). */
  held: number;
  session: string | null;
  turnIndex: number;
  started: boolean;
}

function newConversation(model: Model, kind: 'work' | 'chat', session: string | null = null): Conversation {
  return { model, kind, held: 0, session, turnIndex: 0, started: false };
}

const toolGap = (): number => clamp(logn(2_300, 1.05), 160, 95_000);
const toolResult = (): number => Math.round(clamp(logn(430, 1.0), 28, 6_400));
const stepOutput = (): number => Math.round(clamp(logn(150, 0.7), 22, 1_400));
const answerOutput = (kind: 'work' | 'chat'): number =>
  Math.round(clamp(logn(kind === 'chat' ? 520 : 400, 0.65), 48, 3_200));

interface TurnResult {
  calls: Call[];
  start: number;
  end: number;
}

/**
 * One answer: `steps` model calls with a tool run after each but the last. `lanesAt` says how many lanes decode at a
 * time. `coldStart`: the first call of the conversation finds no stored prefix.
 */
function runTurn(
  conv: Conversation,
  start: number,
  steps: number,
  options: { message?: number; lanesAt?: (t: number) => number; coldStart?: boolean; cancelLast?: boolean } = {},
): TurnResult {
  const lanesAt = options.lanesAt ?? ((): number => 1);
  const out: Call[] = [];
  let t = start;
  conv.turnIndex += 1;
  for (let step = 0; step < steps; step += 1) {
    const last = step === steps - 1;
    let prompt: number;
    let cached: number;
    let dispatch: Call['dispatch'];
    if (!conv.started) {
      const prefix = conv.kind === 'work' ? conv.model.workPrefix : conv.model.chatPrefix;
      prompt = prefix + (options.message ?? int(18, 240));
      cached = options.coldStart === true ? 0 : blocks(prefix);
      dispatch = 'start';
      conv.started = true;
    } else if (step === 0) {
      prompt = conv.held + (options.message ?? int(12, 260));
      cached = blocks(conv.held);
      dispatch = 'continue';
    } else {
      prompt = conv.held + toolResult();
      cached = blocks(conv.held);
      dispatch = 'continue_tool';
    }
    const call = makeCall({
      model: conv.model,
      start: t,
      lanes: lanesAt(t),
      dispatch,
      prompt,
      cached,
      output: last ? answerOutput(conv.kind) : stepOutput(),
      toolStep: !last,
      session: conv.session,
      turn: conv.session === null ? null : conv.turnIndex - 1,
      cancelled: last && options.cancelLast === true,
    });
    out.push(call);
    conv.held = call.prompt + call.output;
    t = call.end + (last ? 0 : toolGap());
  }
  return { calls: out, start, end: out[out.length - 1]!.end };
}

/** A person at work in one conversation from `from` until `to`: answers with pauses between them. */
function runBlock(model: Model, kind: 'work' | 'chat', from: number, to: number, pause: number): void {
  let conv = newConversation(model, kind);
  let t = from + between(0, 4 * MIN);
  let first = true;
  while (t < to) {
    // A new conversation after about 14 answers, or when the context is deep.
    if (conv.turnIndex >= int(4, 9) || conv.held > 48_000) conv = newConversation(model, kind);
    const steps = kind === 'chat' ? (rnd() < 0.8 ? 1 : int(2, 3)) : Math.round(clamp(logn(5, 0.6), 1, 22));
    const turn = runTurn(conv, t, steps, {
      // A conversation whose first prompt has no stored prefix: the first of a block more often than a later one.
      coldStart: !conv.started && rnd() < (first ? 0.3 : 0.1),
      cancelLast: rnd() < 0.012,
    });
    first = false;
    t = turn.end + clamp(logn(pause, 0.75), 9_000, 14 * MIN);
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// The days. Day 0 is today.

const at = (day: number, hour: number, minute = 0): number => TODAY - day * DAY + hour * HOUR + minute * MIN;

/** Blocks of one day before today: [start hour, end hour, model, kind]. */
function ordinaryDay(day: number): void {
  const weekday = new Date(TODAY - day * DAY).getUTCDay();
  const weekend = weekday === 0 || weekday === 6;
  const jitter = (): number => between(-0.3, 0.3);
  if (weekend) {
    runBlock(QWEN, 'work', at(day, 10.3 + jitter()), at(day, 12.7 + jitter()), 200_000);
    runBlock(QWEN, 'work', at(day, 14.5 + jitter()), at(day, 17.2 + jitter()), 210_000);
    runBlock(INKLING, 'chat', at(day, 20.3 + jitter()), at(day, 21.8 + jitter()), 100_000);
    return;
  }
  runBlock(QWEN, 'work', at(day, 9.2 + jitter()), at(day, 12.1 + jitter()), 200_000);
  runBlock(QWEN, 'work', at(day, 13.4 + jitter()), at(day, 15.6 + jitter()), 210_000);
  if (day % 3 === 1) runBlock(INKLING, 'work', at(day, 15.9 + jitter()), at(day, 18.2 + jitter()), 190_000);
  else runBlock(QWEN, 'work', at(day, 16 + jitter()), at(day, 18.1 + jitter()), 220_000);
  runBlock(INKLING, 'chat', at(day, 20.2 + jitter()), at(day, 21.4 + jitter()), 110_000);
}

// A workflow on two of the earlier days: three or four subagents of Qwen3.8-27B decode at once.
function workflowBlock(day: number, hour: number, width: number, minutes: number): void {
  const from = at(day, hour);
  for (let lane = 0; lane < width; lane += 1) {
    const conv = newConversation(QWEN, 'work');
    let t = from + lane * 900;
    while (t < from + minutes * MIN) {
      const turn = runTurn(conv, t, int(8, 18), { lanesAt: () => width });
      t = turn.end + between(1_500, 6_000);
    }
  }
}

/** A day off in the week before: the streak that ends today starts after it. */
const DAY_OFF = 8;
for (let day = TRACE_DAYS - 1; day >= 1; day -= 1) if (day !== DAY_OFF) ordinaryDay(day);
workflowBlock(11, 12.4, 2, 5);
workflowBlock(9, 15.7, 3, 7);
workflowBlock(4, 12.9, 3, 2.5);
workflowBlock(1, 17.5, 3, 4);
runBlock(QWEN, 'work', at(1, 18, 20), at(1, 19, 40), 200_000);

// Today.
runBlock(QWEN, 'work', at(0, 9, 6), at(0, 12, 8), 200_000);
runBlock(QWEN, 'work', at(0, 13, 18), at(0, 15, 30), 210_000);
runBlock(INKLING, 'chat', at(0, 20, 34), at(0, 21, 24), 100_000);

// ---------------------------------------------------------------------------------------------------------------------
// The recorded session: its model calls as trace lines, at their recorded times.

const SESSION_ID = recordedSession.detail.session.id;
recordedSession.calls.forEach((line, index) => {
  const next = recordedSession.calls[index + 1];
  const call: Call = {
    traceId: uuid(),
    model: INKLING,
    start: line.shown.start,
    end: Math.round(line.shown.start + line.recorded.preDispatchMs + line.shown.durationMs),
    lanes: 1,
    dispatch: 'start',
    outcome: 'ok',
    prompt: line.recorded.promptTokens,
    cached: line.recorded.cachedTokens,
    output: line.recorded.outputTokens,
    reasoning: line.recorded.reasoningTokens,
    preMs: line.recorded.preDispatchMs,
    slotMs: line.recorded.slotMs,
    prepareMs: line.recorded.prepareMs,
    prefillMs: line.shown.prefillMs,
    ttftMs: line.shown.ttftMs,
    decodeTps: line.shown.decodeTps,
    durationMs: line.shown.durationMs,
    // Every call of a turn but its last ends in a tool call.
    toolStep: next !== undefined && next.turn === line.turn,
    session: SESSION_ID,
    turn: line.turn - 1,
    coldHit: null,
    mtp: {
      cycles: line.recorded.mtpCycles,
      meanAccepted: line.recorded.mtpMeanAccepted,
      meanDrafts: line.recorded.mtpMeanDrafts,
      meanDepth: line.recorded.mtpMeanDepth,
      acceptByPos: line.recorded.mtpAcceptByPos,
    },
  };
  calls.push(call);
});

// One Chat answer is still being written at the frozen clock (the Engine card of Overview).
const liveConv = newConversation(QWEN, 'chat', uuid());
runTurn(liveConv, at(0, 21, 26) + 8_000, 1);
runTurn(liveConv, at(0, 21, 27) + 41_000, 1);
const lastFinished = runTurn(liveConv, at(0, 21, 28) + 52_000, 1);
const LIVE_STARTED = NOW - 7_400;
const livePrompt = liveConv.held + 38;
const liveTps = round1(clamp(decodeTps(QWEN, 1, livePrompt), 78, 90));
const liveTtft = 412;
const liveGenerated = Math.round(((NOW - LIVE_STARTED - liveTtft) / 1000) * liveTps);

calls.sort((a, b) => a.end - b.end);
for (const call of calls) {
  if (call.end > NOW) throw new Error(`a call ends after the frozen clock: ${new Date(call.end).toISOString()}`);
}
if (lastFinished.end > LIVE_STARTED) throw new Error('the live turn starts before the last finished one ends');

// ---------------------------------------------------------------------------------------------------------------------
// Trace lines -> the app's ingest -> the app's handlers.

/**
 * MLX active memory of the engine at `t` with no prompt held: the models loaded then. Before today the engine of a call
 * is taken to hold only that call's model; today Qwen3.8-27B is loaded from the start and Inkling-2-Mini from its load.
 */
function residentAt(t: number, model: Model | null): number {
  if (t < ENGINE_STARTED) return model === INKLING ? ACTIVE.inkling : ACTIVE.qwen;
  const qwen = t >= QWEN_LOAD.start + QWEN_LOAD.ms ? ACTIVE.qwen : 0;
  const inkling = t >= INKLING_LOAD.start + INKLING_LOAD.ms ? ACTIVE.inkling : 0;
  return qwen + inkling;
}

function traceLine(call: Call): string {
  const fresh = call.prompt - call.cached;
  const record: Record<string, unknown> = {
    v: 2,
    traceId: call.traceId,
    ts: call.end,
    pid: PID,
    model: call.model.id,
    modelId: call.model.id,
    modelType: call.model.type,
    outcome: call.outcome,
    endpoint: 'responses',
    stream: true,
    dispatch: call.dispatch,
    finishReason: call.outcome === 'cancelled' ? 'cancelled' : call.toolStep ? 'tool_calls' : 'stop',
    durationMs: call.durationMs,
    queueMs: 0,
    preDispatchMs: call.preMs,
    waitMs: 0,
    slotMs: call.slotMs,
    prepareMs: call.prepareMs,
    promptTokens: call.prompt,
    cachedTokens: call.cached,
    outputTokens: call.output,
    reasoningTokens: call.reasoning,
    ctxWindow: call.model.ctx,
    ttftMs: call.ttftMs,
    decodeTps: call.decodeTps,
    toolCount: call.session === null && call.prompt < 4_000 ? 0 : 20,
    toolCallCount: call.toolStep ? 1 : 0,
    imageCount: 0,
    concurrency: call.lanes,
    concurrencyPeak: call.lanes,
    memActiveBytes: Math.round(residentAt(call.end, call.model) + call.prompt * KV_BYTES),
  };
  if (call.mtp !== null) {
    record.mtpCycles = call.mtp.cycles;
    record.mtpMeanAccepted = call.mtp.meanAccepted;
    record.mtpMeanDrafts = call.mtp.meanDrafts;
    record.mtpMeanDepth = call.mtp.meanDepth;
    record.mtpAcceptByPos = call.mtp.acceptByPos;
  }
  if (call.outcome === 'cancelled') record.failPhase = 'decode';
  if (call.outcome === 'ok' && fresh > 0) {
    record.prefillMs = call.prefillMs;
    record.prefillTokens = fresh;
  }
  if (call.session !== null && call.turn !== null) {
    record.clientSession = call.session;
    record.clientCall = 'turn';
    record.clientTurn = call.turn;
  }
  if (call.model === QWEN && call.coldHit !== null) {
    record.coldEnabled = true;
    record.coldRoot = CACHE_ROOT;
    record.coldHits = call.coldHit ? 1 : 0;
    record.coldMisses = call.coldHit ? 0 : 1;
    record.coldBytesRestored = call.coldHit ? call.cached * 7_300 : 0;
    record.coldBytesWritten = call.coldHit ? 0 : call.prompt * 7_300;
  }
  return JSON.stringify(record);
}

const scratch = mkdtempSync(join(tmpdir(), 'cp-mock-'));
const tracesDir = join(scratch, 'traces');
mkdirSync(tracesDir);
writeFileSync(join(tracesDir, 'traces.jsonl'), `${calls.map(traceLine).join('\n')}\n`);
const dash = openDashboardDb(':memory:');
const ingested = await ingestTraces(dash, tracesDir);
rmSync(scratch, { recursive: true, force: true });
if (ingested.records !== calls.length) throw new Error(`ingested ${ingested.records} of ${calls.length} lines`);

const ctx = { dash } as unknown as WorkerApiContext;
const request = (path: string, query: Record<string, string | number>): ApiRequest => ({
  method: 'GET',
  path,
  query: new URLSearchParams(Object.entries(query).map(([key, value]) => [key, String(value)])),
  params: {},
  body: null,
});

// The windows the pages ask for at the frozen clock (`alignedRange`, lib/range.ts).
const hourTo = Math.floor(NOW / HOUR) * HOUR + HOUR;
const range24 = { from: hourTo - 24 * HOUR, to: hourTo };
const range7 = { from: TODAY - 6 * DAY, to: TODAY + DAY };
const range30 = { from: TODAY - 29 * DAY, to: TODAY + DAY };

const summary24h = handleMetricsSummary(ctx, request('/metrics/summary', range24));
const summary7d = handleMetricsSummary(ctx, request('/metrics/summary', range7));
const hourlyByModel = handleMetricsTimeseries(
  ctx,
  request('/metrics/timeseries', { ...range24, bucket: 'hour', groupBy: 'model' }),
);
const dailyByModel = handleMetricsTimeseries(
  ctx,
  request('/metrics/timeseries', { ...range7, bucket: 'day', groupBy: 'model' }),
);
const dailyAll = handleMetricsTimeseries(
  ctx,
  request('/metrics/timeseries', { ...range7, bucket: 'day', groupBy: 'none' }),
);
const latestTurns = handleMetricsTurns(ctx, request('/metrics/turns', { limit: 6 }));
const metricsModels = handleMetricsModels(ctx);

// The Speed tab (7 days): its histograms, and the newest 1,000 answered calls of its scatter. A scatter row keeps the
// fields the tab reads (SpeedTab, `scatterView`); the turn drawer, which reads the rest, is not drawn.
const distributions7d = handleMetricsDistributions(
  ctx,
  request('/metrics/distributions', { ...range7, groupBy: 'none' }),
);
const SCATTER_FIELDS = [
  'traceId',
  'model',
  'prefillMs',
  'prefillTokens',
  'prefillTps',
  'setupMs',
  'concurrencyPeak',
] as const;
const scatterAnswer = handleMetricsTurns(ctx, request('/metrics/turns', { ...range7, outcome: 'ok', limit: 1000 }));
const scatter7d = {
  ...scatterAnswer,
  rows: scatterAnswer.rows.map((row) => Object.fromEntries(SCATTER_FIELDS.map((key) => [key, row[key]]))),
};
// The Speculation tab (7 days, by day).
const speculative7d = handleMetricsSpeculative(ctx, request('/metrics/speculative', { ...range7, bucket: 'day' }));
// The Models page reads 30 days of use per model.
const summary30d = handleMetricsSummary(ctx, request('/metrics/summary', range30));
const dailyByModel30d = handleMetricsTimeseries(
  ctx,
  request('/metrics/timeseries', { ...range30, bucket: 'day', groupBy: 'model' }),
);

// ---------------------------------------------------------------------------------------------------------------------
// The year of token activity.

const recentDays = new Map<string, TokenDay>();
for (const call of calls) {
  const day = dayText(Math.floor(call.end / DAY));
  let row = recentDays.get(day);
  if (row === undefined) {
    row = { day, tokens: 0, cached: 0, input: 0, output: 0, reasoning: 0, turns: 0, longestMs: null, longestTs: null };
    recentDays.set(day, row);
  }
  row.cached += call.cached;
  row.input += Math.max(call.prompt - call.cached, 0);
  row.output += call.output;
  row.reasoning += call.reasoning;
  row.turns += 1;
  row.tokens = row.cached + row.input + row.output;
  const wall = Math.round(call.durationMs);
  if (call.outcome === 'ok' && (row.longestMs === null || wall > row.longestMs)) {
    row.longestMs = wall;
    row.longestTs = call.end;
  }
}
const recentMean = [...recentDays.values()].reduce((sum, row) => sum + row.tokens, 0) / Math.max(1, recentDays.size);

const olderDays: TokenDay[] = [];
const firstTraceDay = TODAY - (TRACE_DAYS - 1) * DAY;
const VACATION = [Date.UTC(2026, 7, 8), Date.UTC(2026, 7, 23)] as const;
for (let day = FIRST_DAY; day < firstTraceDay; day += DAY) {
  const weekday = new Date(day).getUTCDay();
  const weekend = weekday === 0 || weekday === 6;
  if (day >= VACATION[0] && day <= VACATION[1]) continue;
  // The first weeks are light and patchy; use grows until it levels off in September.
  const progress = clamp((day - FIRST_DAY) / (150 * DAY), 0, 1);
  if (rnd() > (weekend ? 0.34 : 0.82) * (0.62 + 0.38 * progress) + (day === FIRST_DAY ? 1 : 0)) continue;
  const level = (0.1 + 0.9 * progress ** 1.6) * (weekend ? 0.55 : 1);
  const tokens = Math.round(clamp(logn(recentMean * level, 0.5), 38_000, recentMean * 1.7));
  const output = Math.round(tokens * between(0.006, 0.013));
  const input = Math.round(tokens * between(0.04, 0.085));
  const longestMs = Math.round(clamp(logn(34_000, 0.45), 9_000, 118_000));
  olderDays.push({
    day: dayText(day / DAY),
    tokens,
    cached: tokens - output - input,
    input,
    output,
    reasoning: Math.round(output * between(0.3, 0.5)),
    turns: Math.max(1, Math.round(tokens / between(19_000, 27_000))),
    longestMs,
    longestTs: day + int(9, 21) * HOUR + int(0, 59) * MIN + int(0, 59) * 1000,
  });
}
const tokenActivityBody = tokenActivity([...olderDays, ...recentDays.values()], dayText(TODAY / DAY));

// ---------------------------------------------------------------------------------------------------------------------
// Models, cache, downloads, live.

function localModel(model: Model, fileCount: number) {
  const entry = catalog.find((item) => item.label === model.label)!;
  const build = entry.builds.find((item) => item.id === model.build)!;
  const slug = catalogBuildSlug(build, 'darwin');
  return {
    local: {
      name: slug,
      path: `${MODELS_DIR}/${slug}`,
      modelType: model.type,
      // A GGUF folder's quant is the build its file name states (`ggufBuildLabel`, packages/dashboard/src/models.ts).
      quant: model.build,
      contextWindow: model.ctx,
      sizeBytes: Math.round(build.sizeGb * 1e9),
      fileCount,
      servedIds: [model.id],
      located: null,
      link: false,
    },
    companion:
      entry.draft === undefined
        ? null
        : {
            name: catalogDraftSlug(entry.draft),
            path: `${MODELS_DIR}/${catalogDraftSlug(entry.draft)}`,
            sizeBytes: Math.round(entry.draft.sizeGb * 1e9),
            fileCount: 3,
          },
  };
}
const locals = [localModel(QWEN, 6), localModel(INKLING, 7)];
const models = {
  models: locals.map((item) => item.local),
  companions: locals.flatMap((item) => (item.companion === null ? [] : [item.companion])),
  warnings: [],
  dir: MODELS_DIR,
};

/**
 * The Models page's `/catalog`: the app's `catalogWithState` (handleCatalog) read on an empty folder, so every entry
 * comes as not on disk, then the two builds of `models` and their DFlash2 drafts marked as installed by the app's own
 * downloads. The app reads that from their folders (a completion marker and GGUF headers), which this script does not
 * write. No revision is known, so no card offers an update (`hasUpdate` needs one).
 */
const emptyModels = mkdtempSync(join(tmpdir(), 'cp-models-'));
const catalogItems = catalogWithState(emptyModels, 'darwin').map((item) => {
  const mine = MODELS.find((model) => model.label === item.label);
  if (mine === undefined) return item;
  return {
    ...item,
    builds: item.builds.map((build) =>
      build.id === mine.build ? { ...build, present: true, installed: true, listed: true } : build,
    ),
    draft: item.draft === undefined ? undefined : { ...item.draft, present: true, installed: true },
  };
});
rmSync(emptyModels, { recursive: true, force: true });
for (const model of MODELS) {
  const item = catalogItems.find((entry) => entry.label === model.label);
  if (item?.builds.some((build) => build.id === model.build && build.installed) !== true || item.draft === undefined)
    throw new Error(`the catalog has no ${model.id} with a DFlash2 draft`);
}
/** `/host`: the Mac. Its free disk is not stated (null), so the page's "On disk" tile says no free figure. */
const host = { totalMemBytes: TOTAL_MEM, diskFreeBytes: null, platform: 'darwin' };

const trendSince = TODAY - 29 * DAY;
const trend = dash.sqlite
  .prepare(
    `SELECT ${bucketSql('day')} AS t, COALESCE(SUM(cold_hits), 0) AS hits, COALESCE(SUM(cold_misses), 0) AS misses,
            COALESCE(SUM(cold_bytes_written), 0) AS bytesWritten, COALESCE(SUM(cold_bytes_restored), 0) AS bytesRestored
     FROM traces WHERE ts >= ? AND cold_root = ? GROUP BY t ORDER BY t`,
  )
  .all(trendSince, CACHE_ROOT)
  .map((row) => ({
    t: Number(row.t),
    hits: Number(row.hits),
    misses: Number(row.misses),
    bytesWritten: Number(row.bytesWritten),
    bytesRestored: Number(row.bytesRestored),
  }));
const coldTurns = calls.filter((call) => call.model === QWEN && call.coldHit !== null).length;
const cache = {
  disk: {
    root: CACHE_ROOT,
    exists: true,
    entryCount: 3_412,
    sidecarCount: 148,
    totalBytes: Math.round(9.74 * GIB),
    sidecarBytes: Math.round(0.61 * GIB),
    quotaBytes: 32 * GIB,
    oldestMtime: TODAY - 19 * DAY + 10 * HOUR,
    newestMtime: lastFinished.end,
    ageHistogram: [
      { label: '< 1 day', count: 402, bytes: Math.round(1.18 * GIB) },
      { label: '1-7 days', count: 1_655, bytes: Math.round(4.71 * GIB) },
      { label: '7-30 days', count: 1_355, bytes: Math.round(3.85 * GIB) },
      { label: '> 30 days', count: 0, bytes: 0 },
    ],
  },
  trend,
  scope: {
    root: CACHE_ROOT,
    trendWindowDays: 30,
    legacy: { turns: 0, hits: 0, misses: 0 },
    otherRoots: { turns: 0, hits: 0, misses: 0 },
    unattributed: { turns: 0, hits: 0, misses: 0 },
    disabledTurns: 0,
    enabledTurns: coldTurns,
    unrootedSidecarCaptures: 0,
  },
  health: {
    enqueued: 0,
    queueDrops: 0,
    evictions: 0,
    corruptions: 0,
    corruptionsTotal: 0,
    queueDropsTotal: 0,
    writeErrors: 0,
    writeErrorsTotal: 0,
    restoreDeclines: 0,
    sidecarCaptureReached: 0,
    sidecarChainEmpty: 0,
    sidecarBoundarySkips: 0,
    sidecarAlreadyPersisted: 0,
    sidecarEnqueued: 0,
    sidecarQueueDrops: 0,
    sidecarInstalled: 0,
  },
  restoreFamilies: ['qwen3_5'],
};

// The KV block pool of Qwen3.8-27B (a paged model) at each idle moment since its load, as the engine's `sched` records
// state it. The shape is the latest real record of this model on this Mac (metrics/runtime, 2026-11-30: 1,533 blocks
// of 1,064,960 bytes, 91 free after 13 turns): at rest the pool holds the last conversation's blocks for its next turn
// and keeps the Work system prompt's blocks to reuse; it grows to fit and does not shrink while the model is loaded.
// One decode step is one DFlash2 cycle; every call of today ran alone on its lane.

const BLOCK_TOKENS = 16;
const BLOCK_BYTES = 1_064_960;
const POOL_FREE_MIN = 91;
const REAL_POOL_BYTES = 1_533 * BLOCK_BYTES;
const qwenCalls = calls.filter((call) => call.model === QWEN && call.end >= QWEN_LOAD.start + QWEN_LOAD.ms);
interface PoolSnapshot {
  ts: number;
  turns: number;
  blockCapacity: number;
  allocatedBlocks: number;
  freeBlocks: number;
  reclaimableBlocks: number;
  globalSteps: number;
}
const poolSnapshots: PoolSnapshot[] = [];
{
  let capacity = 0;
  let steps = 0;
  qwenCalls.forEach((call, index) => {
    steps += call.mtp?.cycles ?? 0;
    const after = call.end + 250;
    if (qwenCalls.some((other) => other.start + other.preMs <= after && other.end > after)) return;
    const inUse = Math.ceil((call.prompt + call.output) / BLOCK_TOKENS);
    const reclaimable = Math.floor(QWEN.workPrefix / BLOCK_TOKENS);
    capacity = Math.max(capacity, inUse + reclaimable + POOL_FREE_MIN);
    poolSnapshots.push({
      ts: after,
      turns: index + 1,
      blockCapacity: capacity,
      allocatedBlocks: inUse + reclaimable,
      freeBlocks: capacity - inUse - reclaimable,
      reclaimableBlocks: reclaimable,
      globalSteps: steps,
    });
  });
}
const lastPool = poolSnapshots.at(-1)!;
if (lastPool.ts > LIVE_STARTED) throw new Error('the last idle pool reading is after the live turn started');
const poolBytesAt = (t: number): number => {
  let latest: PoolSnapshot | undefined;
  for (const snapshot of poolSnapshots) if (snapshot.ts <= t) latest = snapshot;
  return latest === undefined ? REAL_POOL_BYTES : latest.blockCapacity * BLOCK_BYTES;
};

/** MLX memory of the engine at `t`: the loaded models (a load fills in as it runs), the pool, flat KV in flight. */
function memActiveAt(t: number): number {
  const ramp = (load: { start: number; ms: number }): number => clamp((t - load.start) / load.ms, 0, 1);
  let bytes = ramp(QWEN_LOAD) * (ACTIVE.qwen - REAL_POOL_BYTES + poolBytesAt(t)) + ramp(INKLING_LOAD) * ACTIVE.inkling;
  for (const call of calls)
    if (call.model === INKLING && call.start + call.preMs <= t && call.end > t) bytes += call.prompt * KV_BYTES;
  return bytes;
}
/** The highest MLX memory since the engine started, sampled at every call's end and at `t`. */
function memPeakUntil(t: number): number {
  let peak = memActiveAt(t);
  for (const call of sinceStartCalls()) if (call.end <= t) peak = Math.max(peak, memActiveAt(call.end - 1));
  return peak;
}
function sinceStartCalls(): Call[] {
  return calls.filter((call) => call.end >= ENGINE_STARTED);
}
const MEM_CACHE = Math.round(0.2 * GIB);
/** Resident set: about 2.4 GiB with Qwen3.8-27B, 1.2 GiB more with Inkling-2-Mini (MLX memory is not in it). */
const rssAt = (t: number): number =>
  Math.round((t >= QWEN_LOAD.start ? 2.4 : 0.2) * GIB + (t >= INKLING_LOAD.start + INKLING_LOAD.ms ? 1.2 * GIB : 0));
// The engine writes its live file every second while a turn runs (`runtime-sampler.ts` `HEARTBEAT_BUSY_MS`).
const LIVE_INTERVAL_MS = 1000;
// The engine's spare reserve on a 128 GB Mac: 7% of its memory, at most 7 GiB (`governor/host.rs` `spare_reserve_bytes`).
const HOST_SPARE_RESERVE = 7 * GIB;
// Spare host memory beside the engine's MLX memory and resident set, with about 14 GiB held by macOS and other apps.
const HOST_SPARE = Math.round(128 * GIB - memActiveAt(NOW) - rssAt(NOW) - 14 * GIB);

// The engine process of today: its counters are the calls it served since it started, and its lane time includes the
// turn in flight.
const sinceStart = calls.filter((call) => call.end >= ENGINE_STARTED);
const sum = (values: number[]): number => values.reduce((a, b) => a + b, 0);
const LIVE_PREPARE_MS = 31;
const workMs = {
  loading: QWEN_LOAD.ms + INKLING_LOAD.ms,
  waiting: Math.round(sum(sinceStart.map((call) => call.slotMs))),
  prepare: Math.round(sum(sinceStart.map((call) => call.prepareMs)) + LIVE_PREPARE_MS),
  prefill: Math.round(sum(sinceStart.map((call) => call.ttftMs - call.prepareMs)) + liveTtft - LIVE_PREPARE_MS),
  decode: Math.round(sum(sinceStart.map((call) => call.durationMs - call.ttftMs)) + NOW - LIVE_STARTED - liveTtft),
  running: 0,
};
const liveTurn = {
  traceId: uuid(),
  model: QWEN.id,
  modelId: QWEN.id,
  ctxWindow: QWEN.ctx,
  startedAt: LIVE_STARTED,
  stream: true,
  dispatch: 'continue' as const,
  phase: 'decode' as const,
  waitMs: 0,
  slotMs: 0,
  slotReason: null,
  prepareMs: LIVE_PREPARE_MS,
  prefillElapsedMs: liveTtft - LIVE_PREPARE_MS,
  decodeElapsedMs: NOW - LIVE_STARTED - liveTtft,
  promptTokens: livePrompt,
  cachedTokens: blocks(liveConv.held),
  prefillTotal: livePrompt - blocks(liveConv.held),
  prefillDone: livePrompt - blocks(liveConv.held),
  generatedTokens: liveGenerated,
  clientSession: liveConv.session,
};
const live = {
  now: NOW,
  status: 'running',
  supervisor: {
    state: 'running',
    pid: PID,
    generation: 1,
    streak: 0,
    shortLivedFailures: 0,
    lastExit: null,
    healthStatus: 'ok',
    nativeErrorCount: 0,
    nativeErrorsCapped: false,
    lastNativeErrorContext: null,
    lastNativeErrorAt: null,
    failureReason: null,
    writtenAt: NOW - 800,
  },
  processes: [
    {
      status: 'running',
      ageMs: 400,
      pid: PID,
      startedAt: ENGINE_STARTED,
      ts: NOW - 400,
      intervalMs: LIVE_INTERVAL_MS,
      host: 'desktop',
      version: '0.0.26',
      port: PORT,
      persistPagedCache: true,
      formFactor: 'laptop',
      coldCapture: null,
      health: 'ok',
      mem: {
        active: Math.round(memActiveAt(NOW)),
        peak: Math.round(memPeakUntil(NOW)),
        cache: MEM_CACHE,
        wiredLimit: WIRED_LIMIT,
        rss: rssAt(NOW),
      },
      governor: {
        pressure: 'normal',
        hostPressure: 'normal',
        growthAllowed: true,
        hostSpareBytes: HOST_SPARE,
        hostSpareReserveBytes: HOST_SPARE_RESERVE,
        hostHeadroomBytes: HOST_SPARE - HOST_SPARE_RESERVE,
        publicationsRefused: 0,
        diskStatePublications: 0,
        deniedReservations: 0,
        metalOutOfMemory: 0,
      },
      work: { ms: workMs },
      rates: { windowMs: 10_000, outputTps: liveTps, prefillTps: null },
      loading: [],
      counters: {
        ok: sinceStart.filter((call) => call.outcome === 'ok').length,
        error: 0,
        cancelled: sinceStart.filter((call) => call.outcome === 'cancelled').length,
        outputTokens: sum(sinceStart.map((call) => call.output)),
        loads: 2,
        rejected: 0,
      },
      models: [
        {
          name: QWEN.id,
          modelType: QWEN.type,
          ctxWindow: QWEN.ctx,
          paged: true,
          maxConcurrent: 4,
          loadedAt: QWEN_LOAD.start + QWEN_LOAD.ms,
          loadMs: QWEN_LOAD.ms,
          inFlight: 1,
          queued: 0,
          queueLimit: null,
          pool: {
            at: lastPool.ts,
            blockCapacity: lastPool.blockCapacity,
            allocatedBlocks: lastPool.allocatedBlocks,
            freeBlocks: lastPool.freeBlocks,
            reclaimableBlocks: lastPool.reclaimableBlocks,
          },
          experts: null,
          images: null,
        },
        {
          name: INKLING.id,
          modelType: INKLING.type,
          ctxWindow: INKLING.ctx,
          paged: false,
          maxConcurrent: 1,
          loadedAt: INKLING_LOAD.start + INKLING_LOAD.ms,
          loadMs: INKLING_LOAD.ms,
          inFlight: 0,
          queued: 0,
          queueLimit: null,
          pool: null,
          experts: null,
          images: null,
        },
      ],
      turns: [liveTurn],
    },
  ],
} satisfies RuntimeLive;

/**
 * The two minutes before the frozen clock, one sample every 3 s: lanes by phase, for the Engine card's strip. A lane
 * is in `decode` between a call's first token and its end, in `prefill` for its prefill window.
 */
function laneMsBetween(from: number, to: number): { decode: number; prefill: number; prepare: number } {
  const acc = { decode: 0, prefill: 0, prepare: 0 };
  const overlap = (a: number, b: number): number => Math.max(0, Math.min(b, to) - Math.max(a, from));
  const spans = calls.map((call) => ({ start: call.start + call.preMs, call, end: call.end }));
  for (const { start, call, end } of spans) {
    if (end < from || start > to) continue;
    const prefillFrom = start + call.prepareMs;
    const first = start + call.ttftMs;
    acc.prepare += overlap(start, prefillFrom);
    acc.prefill += overlap(prefillFrom, first);
    acc.decode += overlap(first, end);
  }
  acc.prepare += overlap(LIVE_STARTED, LIVE_STARTED + LIVE_PREPARE_MS);
  acc.prefill += overlap(LIVE_STARTED + LIVE_PREPARE_MS, LIVE_STARTED + liveTtft);
  acc.decode += overlap(LIVE_STARTED + liveTtft, NOW);
  return acc;
}
const liveHistory: Array<{ t: number; work: typeof workMs; outputTps: number | null; inFlight: number }> = [];
{
  const steps = 40;
  const stepMs = 3_000;
  // Walk back from the final counters so the last sample equals `live`.
  const samples: Array<{ t: number; work: typeof workMs }> = [{ t: NOW, work: { ...workMs } }];
  for (let i = 1; i <= steps; i += 1) {
    const to = NOW - (i - 1) * stepMs;
    const from = to - stepMs;
    const delta = laneMsBetween(from, to);
    const next = samples[samples.length - 1]!.work;
    samples.push({
      t: from,
      work: {
        ...next,
        decode: Math.round(next.decode - delta.decode),
        prefill: Math.round(next.prefill - delta.prefill),
        prepare: Math.round(next.prepare - delta.prepare),
      },
    });
  }
  samples.reverse();
  for (const sample of samples) {
    const busy = laneMsBetween(sample.t - stepMs, sample.t).decode > 0;
    liveHistory.push({ t: sample.t, work: sample.work, outputTps: busy ? liveTps : null, inFlight: busy ? 1 : 0 });
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// The Engine page's history: the engine's runtime records of the last hour (one `sample` every 5 s, as the engine
// writes them while busy), its two `load` records and the pool's `sched` records, through the app's ingest and the
// app's `/runtime/series` handler for the page's default range (`engineRange('1h')`: 60 buckets of a minute).

const SAMPLE_MS = 5_000;
const seriesTo = Math.floor(NOW / MIN) * MIN + MIN;
const seriesRange = { from: seriesTo - 60 * MIN, to: seriesTo, bucketMs: MIN };
const runtimeLines: string[] = [];
const recordHead = (kind: string, ts: number): Record<string, unknown> => ({
  v: 1,
  k: kind,
  ts,
  pid: PID,
  startedAt: ENGINE_STARTED,
});
runtimeLines.push(
  JSON.stringify({
    ...recordHead('proc', ENGINE_STARTED),
    host: 'desktop',
    version: '0.0.26',
    port: PORT,
    wiredLimitBytes: WIRED_LIMIT,
    totalMemBytes: TOTAL_MEM,
    chip: 'Apple M5 Max',
  }),
);
for (const [model, load] of [
  [QWEN, QWEN_LOAD],
  [INKLING, INKLING_LOAD],
] as const) {
  runtimeLines.push(
    JSON.stringify({
      ...recordHead('load', load.start + load.ms),
      model: model.id,
      modelType: model.type,
      capability: 'chat',
      ms: load.ms,
      ok: true,
    }),
  );
}
for (const snapshot of poolSnapshots) {
  runtimeLines.push(
    JSON.stringify({
      ...recordHead('sched', snapshot.ts),
      model: QWEN.id,
      turns: snapshot.turns,
      blockCapacity: snapshot.blockCapacity,
      allocatedBlocks: snapshot.allocatedBlocks,
      freeBlocks: snapshot.freeBlocks,
      reclaimableBlocks: snapshot.reclaimableBlocks,
      watermarkBlocks: 0,
      reservedBlocks: 0,
      memoryCapacityBytes: snapshot.blockCapacity * BLOCK_BYTES,
      memoryWatermarkBytes: 0,
      reservedBlockBytes: 0,
      reservedStateBytes: 0,
      globalSteps: snapshot.globalSteps,
      admitted: snapshot.turns,
      completed: snapshot.turns,
      maxBatchOccupancy: 1,
      fusedGreedyEpilogueSteps: 0,
      admissionDeferredBlocks: 0,
      admissionDeferredState: 0,
      rowsAllocEvicted: 0,
      preemptions: 0,
      preemptionsRecompute: 0,
      preemptionsSsd: 0,
      ssdRestoreWaiting: 0,
      ssdRestoreBytes: 0,
      ssdRestoreWaitMs: 0,
      occHist: [[1, snapshot.globalSteps]],
    }),
  );
}
{
  const overlap = (a: number, b: number, from: number, to: number): number =>
    Math.max(0, Math.min(b, to) - Math.max(a, from));
  const today = sinceStartCalls();
  let peak = memPeakUntil(seriesRange.from - SAMPLE_MS);
  for (let t = seriesRange.from; t <= NOW; t += SAMPLE_MS) {
    const from = t - SAMPLE_MS;
    const lanes = laneMsBetween(from, t);
    const loading =
      overlap(QWEN_LOAD.start, QWEN_LOAD.start + QWEN_LOAD.ms, from, t) +
      overlap(INKLING_LOAD.start, INKLING_LOAD.start + INKLING_LOAD.ms, from, t);
    const busyMs = Math.min(SAMPLE_MS, Math.round(lanes.decode + lanes.prefill + lanes.prepare + loading));
    const ended = today.filter((call) => call.end > from && call.end <= t);
    let rateOutTokens = 0;
    let ratePrefillTokens = 0;
    let ratePrefillMs = 0;
    for (const call of today) {
      const begin = call.start + call.preMs;
      if (call.end <= from || begin >= t) continue;
      rateOutTokens += (overlap(begin + call.ttftMs, call.end, from, t) * call.decodeTps) / 1000;
      const fresh = call.prompt - call.cached;
      if (fresh >= 256) {
        const prefillFrom = begin + call.prepareMs;
        const ms = overlap(prefillFrom, prefillFrom + call.prefillMs, from, t);
        ratePrefillMs += ms;
        ratePrefillTokens += (ms / call.prefillMs) * fresh;
      }
    }
    rateOutTokens += (overlap(LIVE_STARTED + liveTtft, NOW, from, t) * liveTps) / 1000;
    const inFlight =
      today.filter((call) => call.start + call.preMs <= t && call.end > t).length + (t >= LIVE_STARTED ? 1 : 0);
    const active = memActiveAt(t);
    peak = Math.max(peak, active);
    const loadingNow = [QWEN_LOAD, INKLING_LOAD].some((load) => t > load.start && t < load.start + load.ms);
    runtimeLines.push(
      JSON.stringify({
        ...recordHead('sample', t),
        dtMs: SAMPLE_MS,
        busy: busyMs > 0,
        busyMs,
        health: loadingNow ? 'loading' : 'ok',
        memActive: Math.round(active),
        memPeak: Math.round(peak),
        memCache: MEM_CACHE,
        rss: rssAt(t),
        inFlight,
        queued: 0,
        resident: (t >= QWEN_LOAD.start + QWEN_LOAD.ms ? 1 : 0) + (t >= INKLING_LOAD.start + INKLING_LOAD.ms ? 1 : 0),
        dOk: ended.filter((call) => call.outcome === 'ok').length,
        dError: 0,
        dCancelled: ended.filter((call) => call.outcome === 'cancelled').length,
        dOutTokens: sum(ended.map((call) => call.output)),
        dRejected: 0,
        loadingMs: Math.round(loading),
        waitingMs: 0,
        prepareMs: Math.round(lanes.prepare),
        prefillMs: Math.round(lanes.prefill),
        decodeMs: Math.round(lanes.decode),
        runningMs: 0,
        rateOutTokens: Math.round(rateOutTokens),
        rateOutMs: Math.round(lanes.decode),
        ratePrefillTokens: Math.round(ratePrefillTokens),
        ratePrefillMs: Math.round(ratePrefillMs),
      }),
    );
  }
}
const runtimeDir = mkdtempSync(join(tmpdir(), 'cp-runtime-'));
writeFileSync(join(runtimeDir, `${dayText(TODAY / DAY)}-${String(PID)}.jsonl`), `${runtimeLines.join('\n')}\n`);
const runtimeIngested = await ingestRuntime(dash, runtimeDir, { now: NOW });
rmSync(runtimeDir, { recursive: true, force: true });
if (runtimeIngested.records !== runtimeLines.length)
  throw new Error(`ingested ${runtimeIngested.records} of ${runtimeLines.length} runtime lines`);
const runtimeSeries = handleRuntimeSeries(ctx, request('/runtime/series', seriesRange));

// ---------------------------------------------------------------------------------------------------------------------
// The session page and the timeline of its turn, as recorded. The site moves a time into the visitor's zone only in
// the 24-character ISO form (src/portato/cp/answers.ts): the agent's microsecond stamp is written in that form.

const iso = (text: string): string => new Date(Date.parse(text)).toISOString();
const sessionBody = {
  ...recordedSession.detail,
  session: {
    ...recordedSession.detail.session,
    createdAt: iso(recordedSession.detail.session.createdAt),
    lastActiveAt: iso(recordedSession.detail.session.lastActiveAt),
  },
};
const turnMetrics = recordedSession.detail.turns;
const timeline = { ...recordedSession.timeline, asOfMs: NOW - 1_000 };

// ---------------------------------------------------------------------------------------------------------------------
// The live feed: what the engine's live channel pushes after the frozen clock, one snapshot a second, as one loop the
// frame replays (src/portato/cp/live.mock.ts). The Chat answer in flight at the clock ends. The person then starts a
// new conversation: its first three answers are the three the conversation of that answer had today (the same prompts,
// cached prefixes, outputs and speeds, from `calls`), and its fourth answer is the one in flight at the clock again,
// so the loop has no seam. Only the pauses between answers are shorter than that conversation's (7 to 13 s, not a
// minute), so the picture is not idle most of the time.
// The feed has its own generator and is made last: nothing above depends on it.

const feedRnd = mulberry32(SEED + 11);
const feedBetween = (lo: number, hi: number): number => lo + (hi - lo) * feedRnd();
function feedUuid(): string {
  const hex = (n: number): string => {
    let out = '';
    for (let i = 0; i < n; i += 1) out += Math.floor(feedRnd() * 16).toString(16);
    return out;
  };
  return `019ad${hex(3)}-${hex(4)}-7${hex(3)}-9${hex(3)}-${hex(12)}`;
}

/** The answer in flight at the clock, whole: 16.9 s of decode at its speed. */
const LIVE_OUTPUT = 1_480;
const earlier = calls.filter((call) => call.session === liveConv.session).sort((a, b) => a.start - b.start);
if (earlier.length !== 3 || earlier[2]!.prompt + earlier[2]!.output !== liveConv.held)
  throw new Error('the live conversation is not three answers that end at the live prompt');
const liveCall: Call = {
  traceId: liveTurn.traceId,
  model: QWEN,
  start: LIVE_STARTED,
  end: Math.round(LIVE_STARTED + liveTtft + (LIVE_OUTPUT * 1000) / liveTps),
  lanes: 1,
  dispatch: 'continue',
  outcome: 'ok',
  prompt: livePrompt,
  cached: liveTurn.cachedTokens,
  output: LIVE_OUTPUT,
  reasoning: Math.round(LIVE_OUTPUT * 0.38),
  preMs: 0,
  slotMs: 0,
  prepareMs: LIVE_PREPARE_MS,
  prefillMs: round3((liveTurn.prefillTotal * 1000) / 806),
  ttftMs: liveTtft,
  decodeTps: liveTps,
  durationMs: round3(liveTtft + (LIVE_OUTPUT * 1000) / liveTps),
  toolStep: false,
  session: liveConv.session,
  turn: liveConv.turnIndex,
  coldHit: null,
  mtp: speculation(QWEN, 1, liveTps, LIVE_OUTPUT),
};
const feedSession = feedUuid();
const feedCalls: Call[] = [liveCall];
for (const [index, source] of earlier.entries()) {
  // A session's row stays in the live lists for LANE_HOLD_SECONDS after its call. The new conversation starts after
  // the old one's row has left (the lists are empty for a moment, as in the app); its own answers follow each other
  // inside the hold, so its row stays and reads Idle between them.
  const pause = index === 0 ? feedBetween(11_500, 13_000) : feedBetween(6_500, 9_000);
  const start = Math.round(feedCalls.at(-1)!.end + pause);
  feedCalls.push({
    ...source,
    traceId: feedUuid(),
    start,
    end: Math.round(start + source.preMs + source.durationMs),
    session: feedSession,
    turn: index,
  });
}
/** Whole seconds, with 7 to 8 s of pause before the answer in flight starts again. */
const FEED_SECONDS = Math.ceil((feedCalls.at(-1)!.end - LIVE_STARTED + 7_000) / 1000);
const FEED_MS = FEED_SECONDS * 1000;
const RATE_WINDOW_MS = RATE_WINDOW_SECONDS * 1000;
if (LANE_HOLD_SECONDS !== 10) throw new Error("the feed's pauses were set for a lane hold of 10 s");
// The frozen snapshot's rate is the answer in flight alone: the loop's last answer has to be out of the rate window
// by the loop's first frame. Then the frame after the last one is the first again.
if (feedCalls.at(-1)!.end > NOW + FEED_MS - RATE_WINDOW_MS)
  throw new Error("the loop's last answer is inside the rate window of its first frame");

/** One answer of the feed as the live channel sees it; `loop` 1 is the answer in flight of the next loop. */
interface FeedSpan {
  turn: number;
  loop: 0 | 1;
  call: Call;
  startedAt: number;
  prefillFrom: number;
  first: number;
  end: number;
}
const feedSpan = (turn: number, loop: 0 | 1): FeedSpan => {
  const call = feedCalls[turn]!;
  const startedAt = Math.round(call.start + call.preMs) + loop * FEED_MS;
  return {
    turn,
    loop,
    call,
    startedAt,
    prefillFrom: startedAt + call.prepareMs,
    first: startedAt + call.ttftMs,
    end: call.end + loop * FEED_MS,
  };
};
const feedSpans = [...feedCalls.map((_, turn) => feedSpan(turn, 0)), feedSpan(0, 1)];

/**
 * Tokens out of an answer at second `k` after the clock: its speed, and a few tokens more or less at each snapshot
 * (a DFlash2 cycle commits 1 to 8 tokens). The wander is the same in every loop and none at the clock itself, where
 * the count is the frozen snapshot's.
 */
const feedWander = feedCalls.map(() => Array.from({ length: FEED_SECONDS }, () => Math.round(feedBetween(-5, 5))));
feedWander[0]![0] = 0;
function steadyOut(span: FeedSpan, k: number): number {
  const t = NOW + k * 1000;
  if (t <= span.first) return 0;
  if (t >= span.end) return span.call.output;
  return (span.call.output * (t - span.first)) / (span.end - span.first);
}
function tokensOut(span: FeedSpan, k: number): number {
  const t = NOW + k * 1000;
  if (t <= span.first || t >= span.end) return steadyOut(span, k);
  const wander =
    feedWander[span.turn]![(((k - span.loop * FEED_SECONDS) % FEED_SECONDS) + FEED_SECONDS) % FEED_SECONDS]!;
  return clamp(steadyOut(span, k) + wander, 1, span.call.output - 1);
}
const overlapMs = (a: number, b: number, from: number, to: number): number =>
  Math.max(0, Math.min(b, to) - Math.max(a, from));

interface FeedFrame {
  turns: Array<{
    turn: number;
    loop: 0 | 1;
    phase: 'prepare' | 'prefill' | 'decode';
    prepareMs: number;
    prefillElapsedMs: number | null;
    decodeElapsedMs: number | null;
    prefillDone: number;
    generatedTokens: number | null;
  }>;
  outputTps: number | null;
  /** Lane-ms since the clock, on top of `live`'s. */
  work: { prepare: number; prefill: number; decode: number };
  /** Answers ended since the clock, and their output tokens. */
  ok: number;
  outputTokens: number;
}
function feedFrame(k: number): FeedFrame {
  const t = NOW + k * 1000;
  const shown: FeedFrame['turns'] = [];
  const work = { prepare: 0, prefill: 0, decode: 0 };
  let tokens = 0;
  let decodeMs = 0;
  let ok = 0;
  let outputTokens = 0;
  for (const span of feedSpans) {
    work.prepare += overlapMs(span.startedAt, span.prefillFrom, NOW, t);
    work.prefill += overlapMs(span.prefillFrom, span.first, NOW, t);
    work.decode += overlapMs(span.first, span.end, NOW, t);
    // The window's far edge is the steady count: the rate wanders with the newest snapshot only, and holds still
    // once the answer has ended.
    tokens += tokensOut(span, k) - steadyOut(span, k - RATE_WINDOW_MS / 1000);
    decodeMs += overlapMs(span.first, span.end, t - RATE_WINDOW_MS, t);
    if (span.end <= t) {
      ok += 1;
      outputTokens += span.call.output;
    }
    if (t < span.startedAt || t >= span.end) continue;
    const fresh = span.call.prompt - span.call.cached;
    const phase = t < span.prefillFrom ? 'prepare' : t < span.first ? 'prefill' : 'decode';
    shown.push({
      turn: span.turn,
      loop: span.loop,
      phase,
      prepareMs: Math.round(Math.min(t, span.prefillFrom) - span.startedAt),
      prefillElapsedMs: phase === 'prepare' ? null : Math.round(Math.min(t, span.first) - span.prefillFrom),
      decodeElapsedMs: phase === 'decode' ? Math.round(t - span.first) : null,
      prefillDone:
        phase === 'prepare'
          ? 0
          : phase === 'decode'
            ? fresh
            : Math.floor((fresh * (t - span.prefillFrom)) / (span.first - span.prefillFrom)),
      generatedTokens: phase === 'decode' ? Math.round(tokensOut(span, k)) : null,
    });
  }
  return {
    turns: shown,
    outputTps: decodeMs > 0 ? round1((tokens * 1000) / decodeMs) : null,
    work: { prepare: Math.round(work.prepare), prefill: Math.round(work.prefill), decode: Math.round(work.decode) },
    ok,
    outputTokens,
  };
}
const feedFrames = Array.from({ length: FEED_SECONDS }, (_, k) => feedFrame(k));
const feedLoop = feedFrame(FEED_SECONDS);
{
  // The first frame is the frozen snapshot, and the frame after the last one is the first again.
  const first = feedFrames[0]!;
  const again = feedLoop.turns[0];
  const now = first.turns[0];
  if (
    first.turns.length !== 1 ||
    now === undefined ||
    now.generatedTokens !== liveTurn.generatedTokens ||
    now.decodeElapsedMs !== liveTurn.decodeElapsedMs ||
    now.prefillElapsedMs !== liveTurn.prefillElapsedMs ||
    first.outputTps !== liveTps ||
    first.ok !== 0
  )
    throw new Error("the feed's first frame is not the frozen snapshot");
  if (
    feedLoop.turns.length !== 1 ||
    again === undefined ||
    again.loop !== 1 ||
    again.generatedTokens !== now.generatedTokens ||
    again.decodeElapsedMs !== now.decodeElapsedMs ||
    feedLoop.outputTps !== first.outputTps ||
    feedLoop.ok !== feedCalls.length
  )
    throw new Error('the feed does not loop: the frame after its last is not its first');
  for (const [index, frame] of feedFrames.entries()) {
    const before = feedFrames[index - 1];
    for (const turn of frame.turns) {
      const was = before?.turns.find((item) => item.turn === turn.turn && item.loop === turn.loop);
      if (was != null && (was.generatedTokens ?? 0) > (turn.generatedTokens ?? 0))
        throw new Error(`the feed takes tokens back at second ${String(index)}`);
    }
  }
}

// The rows the finished answers add to the app's turn list: the feed's calls as trace lines, through the app's ingest
// and its `/metrics/turns` handler. Ingested after every other answer was read, so no total above counts them.
const feedDir = mkdtempSync(join(tmpdir(), 'cp-feed-'));
writeFileSync(join(feedDir, 'feed.jsonl'), `${feedCalls.map(traceLine).join('\n')}\n`);
const feedIngested = await ingestTraces(dash, feedDir);
rmSync(feedDir, { recursive: true, force: true });
if (feedIngested.records !== feedCalls.length) throw new Error(`ingested ${feedIngested.records} feed lines`);
const feedRows = handleMetricsTurns(ctx, request('/metrics/turns', { limit: feedCalls.length })).rows.toReversed();
if (feedRows.some((row, index) => row.traceId !== feedCalls[index]!.traceId))
  throw new Error('the newest turns are not the feed');

const liveFeed = {
  /** One loop, in seconds. Frame k is the snapshot k seconds after the clock, and k seconds into every later loop. */
  seconds: FEED_SECONDS,
  /** The conversation of the answer in flight at the clock, and the one started in the loop. */
  sessions: [liveConv.session, feedSession],
  turns: feedCalls.map((call, turn) => ({
    traceId: call.traceId,
    session: turn === 0 ? 0 : 1,
    startedAt: feedSpans[turn]!.startedAt,
    dispatch: call.dispatch,
    promptTokens: call.prompt,
    cachedTokens: call.cached,
    outputTokens: call.output,
  })),
  frames: feedFrames,
  /** What one whole loop adds to the counters. */
  loop: { work: feedLoop.work, ok: feedLoop.ok, outputTokens: feedLoop.outputTokens },
  /** The finished answers as rows of the turn list, in the order of `turns`. */
  rows: feedRows,
};

// ---------------------------------------------------------------------------------------------------------------------
// Checks, then the file.

const body = {
  meta: {
    note: 'Made by scripts/make-control-panel-mock.ts. Not a recording. Do not edit by hand.',
    seed: SEED,
    machine: 'Apple M5 Max, 128 GB',
    /** UTC wall-clock ms: the site shifts every time into the visitor's zone. */
    now: NOW,
    today: dayText(TODAY / DAY),
    models: MODELS.map((model) => ({ id: model.id, label: model.label, build: model.build })),
    sessionId: SESSION_ID,
    timelineTurn: recordedSession.timelineTurn,
    folder: FOLDER,
    paths: [FOLDER, MODELS_DIR, CACHE_ROOT],
    /** The tok/s headline values the pictures print: invented, so the site's text must never quote one. */
    speedsInPictures: [] as string[],
  },
  live,
  liveHistory,
  liveFeed,
  tokenActivity: tokenActivityBody,
  summary24h,
  hourlyByModel,
  latestTurns,
  models,
  cache,
  downloads: { jobs: [] },
  metricsModels,
  summary7d,
  dailyByModel,
  dailyAll,
  distributions7d,
  scatter7d,
  speculative7d,
  summary30d,
  dailyByModel30d,
  host,
  /** Every entry of the app's catalog, other models included: the Models page lists the catalog as the app does. */
  catalog: { items: catalogItems },
  catalogUpdates: { items: [] },
  runtimeSeries,
  session: sessionBody,
  timeline,
};

/** The session page's decode: `decodeAverage` of lib/sessions.ts (that module needs a browser). */
function sessionDecode(list: ReadonlyArray<{ decodeTps: number; outputTokens: number; modelCalls: number }>): number {
  const rated = sum(list.map((turn) => turn.outputTokens - turn.modelCalls));
  return (rated * 1000) / sum(list.map((turn) => ((turn.outputTokens - turn.modelCalls) * 1000) / turn.decodeTps));
}

// The tok/s values a picture prints as a headline, formatted as the app prints them (check-numbers rule 4).
body.meta.speedsInPictures = [
  ...new Set([
    ...[
      decodeSpeed(summary24h.totals),
      decodeSpeed(summary7d.totals),
      ...summary7d.byModel.map((row) => decodeSpeed(row.totals)),
      ...summary30d.byModel.map((row) => decodeSpeed(row.totals)),
      ...speculative7d.models.map((row) => ratedSpeed(row.decodeWith)),
      sessionDecode(turnMetrics),
      turnMetrics[recordedSession.timelineTurn - 1]!.decodeTps,
      liveTps,
      // The rates the replay prints, and the speeds of the answers it ends.
      ...feedFrames.flatMap((frame) => (frame.outputTps === null ? [] : [frame.outputTps])),
      ...feedRows.map((row) => row.decodeTps),
    ].map((value) => formatTps(value)),
    // Prefill speeds print as whole numbers (formatCount): the Speed tab's tile and the Summary's per-model rows.
    ...[prefillSpeed(summary7d.totals), ...summary7d.byModel.map((row) => prefillSpeed(row.totals))].map((value) =>
      formatCount(value),
    ),
  ]),
];

// The catalog is the app's list of models to offer, so it names others; it is checked on its own below.
const text = JSON.stringify({ ...body, catalog: null });
for (const item of catalogItems) {
  const mine = MODELS.find((model) => model.label === item.label);
  for (const build of item.builds) {
    if (build.present !== (mine?.build === build.id)) throw new Error(`${item.label} ${build.id} is on disk`);
  }
  if (item.draft !== undefined && item.draft.present !== (mine !== undefined))
    throw new Error(`the draft of ${item.label} is on disk`);
}
const allowed = new Set(MODELS.map((model) => model.id));
for (const row of [
  ...summary24h.byModel,
  ...summary7d.byModel,
  ...summary30d.byModel,
  ...metricsModels.models,
  ...speculative7d.models,
]) {
  if (!allowed.has(row.model)) throw new Error(`a model outside the list: ${row.model}`);
}
// The session's folder and remote are the only home path and remote it may hold.
const strayText = text.split(FOLDER).join('').split(REMOTE).join('');
for (const word of ['/Users/', '/home/', '/private/', '~/', 'git@']) {
  if (strayText.includes(word)) throw new Error(`the output holds ${word}`);
}
if (summary24h.totals.error !== 0 || summary7d.totals.error !== 0) throw new Error('no turn may fail');
/** A number of epoch-ms size must be a time near the frozen clock: the site shifts every such number. */
function checkNumbers(value: unknown, path: string): void {
  if (typeof value === 'number') {
    if (value > 1.5e12 && value < 2e12 && (value < FIRST_DAY || value > NOW + 2 * DAY)) {
      throw new Error(`${path} = ${value} has the size of a time but is not one`);
    }
    return;
  }
  if (Array.isArray(value)) value.forEach((item, index) => checkNumbers(item, `${path}[${String(index)}]`));
  else if (typeof value === 'object' && value !== null) {
    for (const [key, item] of Object.entries(value)) checkNumbers(item, `${path}.${key}`);
  }
}
checkNumbers(body, 'body');

writeFileSync(OUT, `${JSON.stringify(body, null, 2)}\n`);
// The repository formatter's layout, so `vp fmt --check` passes and a second run gives the same bytes.
execFileSync('vp', ['fmt', OUT], { cwd: fileURLToPath(new URL('..', import.meta.url)), stdio: 'inherit' });

// A report for the person who runs it.
const tps = (t: { decodeRatedTokens: number; decodeRatedMs: number }): string =>
  ((t.decodeRatedTokens * 1000) / t.decodeRatedMs).toFixed(1);
const pre = (t: { prefillRatedTokens: number; prefillRatedMs: number }): string =>
  ((t.prefillRatedTokens * 1000) / t.prefillRatedMs).toFixed(0);
const line = (name: string, s: typeof summary24h): void => {
  const t = s.totals;
  const p = s.previous!.totals;
  console.log(
    `${name}: turns ${t.turns} (ok ${t.ok}, cancelled ${t.cancelled}; prev ${p.turns}) out ${t.outputTokens} (prev ${p.outputTokens}) new ${t.inputTokens} cached ${t.cachedTokens} decode ${tps(t)} (prev ${tps(p)}) prefill ${pre(t)} ttft p50 ${s.latency.ttftMs.p50?.toFixed(0)} p95 ${s.latency.ttftMs.p95?.toFixed(0)} (prev p50 ${s.previous!.latency.ttftMs.p50?.toFixed(0)}) decode p05 ${s.latency.decodeTps.p05?.toFixed(1)} p95 ${s.latency.decodeTps.p95?.toFixed(1)} wall ${(t.totalWallMs / 60000).toFixed(1)} min`,
  );
  for (const m of s.byModel)
    console.log(`   ${m.model}: turns ${m.totals.turns} decode ${tps(m.totals)} prefill ${pre(m.totals)}`);
};
line('24h', summary24h);
line('7d ', summary7d);
for (const point of dailyByModel.points) {
  console.log(
    `   ${new Date(point.t).toISOString().slice(0, 10)} ${point.model} turns ${point.totals.turns} decode ${tps(point.totals)}`,
  );
}
const stats = tokenActivityBody.stats;
console.log(
  `year: lifetime ${stats.lifetime.tokens} tokens, ${stats.lifetime.turns} turns, ${stats.lifetime.activeDays} days; peak ${JSON.stringify(stats.peak)}; longest ${JSON.stringify(stats.longestTurn)}; streaks ${JSON.stringify(stats.longestStreak)} ${JSON.stringify(stats.currentStreak)}`,
);
console.log(`session ${SESSION_ID}: ${turnMetrics.length} turns; live ${liveTps} tok/s, ${liveGenerated} tokens`);
for (const row of speculative7d.models) {
  console.log(
    `speculation ${row.model}: ${row.mtpTurns} of ${row.turns} turns, ${row.cycles} cycles, tokens/cycle ${row.meanAccepted?.toFixed(2)}, drafts/cycle ${row.meanDrafts?.toFixed(2)}, with ${ratedSpeed(row.decodeWith)?.toFixed(1)} tok/s, by position ${row.acceptByPos.map((pos) => pos.rate.toFixed(3)).join(' ')}`,
  );
}
console.log(
  `Inkling-2-Mini cycle ${INKLING_CYCLE_MS.toFixed(1)} ms; scatter ${scatter7d.rows.length} of ${scatter7d.total}`,
);
const memText = (bytes: number): string => `${(bytes / GIB).toFixed(1)} GiB`;
const engineNow = live.processes[0]!;
console.log(
  `engine: active ${memText(engineNow.mem.active)} peak ${memText(engineNow.mem.peak)} wired ${memText(WIRED_LIMIT)}; pool ${lastPool.allocatedBlocks}/${lastPool.blockCapacity} blocks (${lastPool.reclaimableBlocks} reusable) after ${lastPool.turns} turns; ${runtimeLines.length} runtime lines, ${runtimeSeries.points.length} points`,
);
console.log(`${calls.length} calls, ${text.length} bytes of JSON -> ${OUT}`);
