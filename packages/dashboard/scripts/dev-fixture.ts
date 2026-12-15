/**
 * A seeded, disposable `~/.mlx-node`-shaped home for the dev harness and its screenshots: model folders, 30 days of
 * v2 traces, runtime series, a live heartbeat, a cold cache, agent sessions and coding-agent files. Deterministic for
 * a seed and a `now`. Never point it at the real home: it writes seeded traces, and the ingest keeps every trace file.
 */

import {
  cpSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  symlinkSync,
  truncateSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { crc32, deflateSync } from 'node:zlib';

import { canonicalCacheRoot } from '@mlx-node/agent/catalog';

import type { SupervisorStateFile } from '../../desktop/src/main/supervisor-state-file.js';
import type { MetricsTraceRecord } from '../../server/src/metrics-trace.js';
import type {
  RuntimeLiveFile,
  RuntimeLiveLoad,
  RuntimeLiveTurn,
  RuntimeSampleRecord,
  RuntimeTraceRecord,
} from '../../server/src/runtime-trace.js';
import { readWorkIndexSync, workIds } from '../src/chat/index-file.js';
import { managedBlock } from '../src/coding-agents.js';

export const DEFAULT_SEED = 0x4d4c58;
const DAY_MS = 86_400_000;
const HOUR_MS = 3_600_000;
const MIB = 1024 * 1024;
const GIB = 1024 * MIB;

/** The app command the harness hands the Coding Agents page; `.claude/CLAUDE.md` is installed for it. */
export const FIXTURE_COMMAND = '/Applications/Portato.app/Contents/Resources/bin/mlx';
const OLD_COMMAND = '/usr/local/bin/mlx-old';

/** The file that marks a directory as written by this generator; only such a directory is ever deleted. */
export const FIXTURE_MARKER = '.mlx-node-dev-fixture';

const GROK_FIXTURE = join(import.meta.dirname, '../__test__/fixtures/grok-sessions/home');
const RICH_SESSION = '01a20000-0000-7000-8000-00000000000a';
const RICH_SESSION_CWD = '/Users/dev/proj';

export interface FixtureOptions {
  seed?: number;
  now?: number;
  /** Load the extra Engine models of {@link LiveProcess.engineStates}. */
  engineStates?: boolean;
}

export interface FixturePaths {
  dbPath: string;
  modelsDir: string;
  tracesDir: string;
  runtimeDir: string;
  supervisorPath: string;
  inferenceSettingsPath: string;
  cacheRoot: string;
  prefixCacheRoot: string;
  agentHome: string;
}

/** The home layout the runtime options point at. */
export function fixturePaths(home: string): FixturePaths {
  return {
    dbPath: join(home, 'dashboard.db'),
    modelsDir: join(home, 'models'),
    tracesDir: join(home, 'metrics', 'traces'),
    runtimeDir: join(home, 'metrics', 'runtime'),
    supervisorPath: join(home, 'desktop', 'supervisor.json'),
    inferenceSettingsPath: join(home, 'desktop', 'inference-settings.json'),
    cacheRoot: join(home, 'cold'),
    prefixCacheRoot: join(home, 'prefix-cache'),
    agentHome: join(home, '.mlx-agent'),
  };
}

type Random = () => number;

function mulberry32(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function between(random: Random, low: number, high: number): number {
  return low + random() * (high - low);
}

function int(random: Random, low: number, high: number): number {
  return Math.floor(between(random, low, high + 1));
}

/** Log-normal around `median`; `spread` is the sigma of the underlying normal. */
function logNormal(random: Random, median: number, spread: number): number {
  const u = Math.max(random(), 1e-9);
  const v = random();
  const normal = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  return median * Math.exp(spread * normal);
}

function pick<T>(random: Random, items: readonly T[]): T {
  return items[Math.min(items.length - 1, Math.floor(random() * items.length))]!;
}

function round(value: number, digits = 1): number {
  const scale = 10 ** digits;
  return Math.round(value * scale) / scale;
}

function hex(random: Random, length: number): string {
  let out = '';
  for (let i = 0; i < length; i += 1) out += '0123456789abcdef'[Math.floor(random() * 16)];
  return out;
}

function utcDay(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10);
}

function writeJson(path: string, value: unknown): void {
  writeFileSync(path, `${JSON.stringify(value, null, 2)}\n`);
}

function writeLines(path: string, records: readonly unknown[]): void {
  writeFileSync(path, records.map((record) => `${JSON.stringify(record)}\n`).join(''));
}

interface FixtureModel {
  name: string;
  modelType: string;
  installed: boolean;
  ctxWindow: number;
  decodeTps: number;
  prefillTps: number;
  mtp: boolean;
  weight: number;
  sizeGb: number;
  bits: number | null;
}

/** 6 installed and 4 gone, so the 9th and 10th model exercise the second color encoding. */
export const FIXTURE_MODELS: readonly FixtureModel[] = [
  {
    name: 'Qwen3.5-27B-4bit',
    modelType: 'qwen3_5',
    installed: true,
    ctxWindow: 131072,
    decodeTps: 38,
    prefillTps: 1350,
    mtp: true,
    weight: 6,
    sizeGb: 15,
    bits: 4,
  },
  {
    name: 'Qwen3-8B-4bit',
    modelType: 'qwen3',
    installed: true,
    ctxWindow: 40960,
    decodeTps: 92,
    prefillTps: 3900,
    mtp: false,
    weight: 4,
    sizeGb: 4.6,
    bits: 4,
  },
  {
    name: 'gemma-4-e4b-it-4bit',
    modelType: 'gemma4',
    installed: true,
    ctxWindow: 131072,
    decodeTps: 74,
    prefillTps: 2800,
    mtp: false,
    weight: 3,
    sizeGb: 5.2,
    bits: 4,
  },
  {
    name: 'LFM2.5-1.2B-Instruct-8bit',
    modelType: 'lfm2',
    installed: true,
    ctxWindow: 32768,
    decodeTps: 210,
    prefillTps: 9800,
    mtp: false,
    weight: 2,
    sizeGb: 2,
    bits: 8,
  },
  {
    name: 'Nemotron-3.5-Lightning-4bit',
    modelType: 'nemotron_h',
    installed: true,
    ctxWindow: 262144,
    decodeTps: 55,
    prefillTps: 2100,
    mtp: true,
    weight: 2,
    sizeGb: 18,
    bits: 4,
  },
  {
    name: 'Qwen3.5-4B-bf16',
    modelType: 'qwen3_5',
    installed: true,
    ctxWindow: 131072,
    decodeTps: 64,
    prefillTps: 4700,
    mtp: true,
    weight: 2,
    sizeGb: 8.4,
    bits: null,
  },
  {
    name: 'Qwen3-30B-A3B-4bit',
    modelType: 'qwen3_moe',
    installed: false,
    ctxWindow: 40960,
    decodeTps: 81,
    prefillTps: 2500,
    mtp: false,
    weight: 3,
    sizeGb: 17,
    bits: 4,
  },
  {
    name: 'gemma-3-12b-it-4bit',
    modelType: 'gemma3',
    installed: false,
    ctxWindow: 131072,
    decodeTps: 41,
    prefillTps: 1700,
    mtp: false,
    weight: 2,
    sizeGb: 7,
    bits: 4,
  },
  {
    name: 'Llama-3.2-3B-Instruct-4bit',
    modelType: 'llama',
    installed: false,
    ctxWindow: 131072,
    decodeTps: 120,
    prefillTps: 6100,
    mtp: false,
    weight: 1,
    sizeGb: 1.8,
    bits: 4,
  },
  {
    name: 'Mistral-Small-24B-4bit',
    modelType: 'mistral',
    installed: false,
    ctxWindow: 32768,
    decodeTps: 33,
    prefillTps: 1150,
    mtp: false,
    weight: 0,
    sizeGb: 13,
    bits: 4,
  },
];

/** Silent for whole weeks (gaps in every trend). */
const GAP_DAYS: ReadonlyMap<string, (day: number) => boolean> = new Map([
  ['Qwen3-30B-A3B-4bit', (day: number) => (day >= 7 && day <= 13) || (day >= 21 && day <= 27)],
  ['gemma-3-12b-it-4bit', (day: number) => day >= 14 && day <= 20],
]);
/** 1–3 turns on odd days only (low sample). */
const LOW_SAMPLE_MODEL = 'Mistral-Small-24B-4bit';
/** The day (days ago) with cold-tier corruption and queue drops. */
const TROUBLE_DAY = 3;

function writeModels(home: string, random: Random): void {
  const { modelsDir } = fixturePaths(home);
  mkdirSync(modelsDir, { recursive: true });
  for (const model of FIXTURE_MODELS.filter((entry) => entry.installed)) {
    const dir = join(modelsDir, model.name);
    mkdirSync(dir, { recursive: true });
    const config: Record<string, unknown> = {
      model_type: model.modelType,
      max_position_embeddings: model.ctxWindow,
    };
    if (model.bits !== null) config.quantization = { group_size: 64, bits: model.bits };
    writeJson(join(dir, 'config.json'), config);
    writeJson(join(dir, 'tokenizer_config.json'), { model_max_length: model.ctxWindow });
    const weights = join(dir, 'model.safetensors');
    writeFileSync(weights, '');
    truncateSync(weights, Math.round(model.sizeGb * GIB));
  }
  for (const name of ['Qwen3.5-27B-DFlash2-draft', 'Qwen3.5-4B-DFlash2-draft']) {
    const dir = join(modelsDir, name);
    mkdirSync(dir, { recursive: true });
    writeJson(join(dir, 'config.json'), { model_type: 'qwen3', architectures: ['DFlash2DraftModel'] });
    const weights = join(dir, 'model.safetensors');
    writeFileSync(weights, '');
    truncateSync(weights, int(random, 300, 900) * MIB);
  }
  const broken = join(modelsDir, 'partial-download');
  mkdirSync(broken, { recursive: true });
  writeFileSync(join(broken, 'model-00001-of-00004.safetensors'), '');
}

/** A line the server wrote before it measured prefill: it still carries the TTFT-derived `prefillTps`. */
type FixtureTraceRecord = MetricsTraceRecord & { prefillTps?: number };

/** Every turn of this model is non-streamed, so it never gets a prefill measurement. */
const UNMEASURED_MODEL = 'Llama-3.2-3B-Instruct-4bit';

function traceFor(
  random: Random,
  model: FixtureModel,
  ts: number,
  pid: number,
  index: number,
  coldRoot: string,
  stateTier: boolean,
  trouble: boolean,
  coldTotals: { corruptions: number; drops: number },
  legacy: boolean,
): FixtureTraceRecord {
  const roll = random();
  const outcome: MetricsTraceRecord['outcome'] = roll < 0.94 ? 'ok' : roll < 0.98 ? 'error' : 'cancelled';
  const endpointRoll = random();
  const endpoint: MetricsTraceRecord['endpoint'] =
    endpointRoll < 0.7 ? 'messages' : endpointRoll < 0.95 ? 'responses' : 'other';
  const dispatchRoll = random();
  const dispatch: MetricsTraceRecord['dispatch'] =
    dispatchRoll < 0.4 ? 'start' : dispatchRoll < 0.75 ? 'continue' : 'continue_tool';
  const stream = model.name !== UNMEASURED_MODEL && random() < 0.85;
  const promptTokens = Math.round(Math.min(model.ctxWindow * 0.9, logNormal(random, 6000, 0.9)));
  const cachedTokens = dispatch === 'start' ? 0 : Math.round(promptTokens * between(random, 0.4, 0.95));
  const outputTokens = Math.max(1, Math.round(logNormal(random, 380, 0.8)));
  const reasoningTokens = random() < 0.5 ? Math.round(outputTokens * between(random, 0.1, 0.6)) : 0;
  const prefillTokens = Math.max(1, promptTokens - cachedTokens);
  const prefillRate = Math.max(1, logNormal(random, model.prefillTps, 0.15));
  const prefillMs = round((prefillTokens * 1000) / prefillRate + between(random, 8, 30));
  const setupMs = random() < 0.05 ? between(random, 500, 3000) : logNormal(random, 60, 0.5);
  const ttftMs = round(setupMs + prefillMs);
  const decodeTps = round(Math.max(1, logNormal(random, model.decodeTps, 0.12)), 2);
  const queueMs = random() < 0.15 ? round(between(random, 5, 900)) : round(between(random, 0, 3));
  const loadWaitMs = random() < 0.03 ? round(between(random, 800, 6000)) : undefined;
  const concurrency = int(random, 1, 3);
  const record: FixtureTraceRecord = {
    v: 2,
    traceId: `fx-${ts.toString(36)}-${index.toString(36)}`,
    ts,
    pid,
    sessionId: `fixture-session-${int(random, 1, 40)}`,
    model: random() < 0.1 ? 'claude-haiku-4-5' : model.name,
    modelId: model.name,
    modelType: model.modelType,
    outcome,
    endpoint,
    stream,
    dispatch,
    finishReason: outcome === 'ok' ? pick(random, ['stop', 'stop', 'stop', 'tool_calls', 'length']) : outcome,
    durationMs: round(queueMs + (loadWaitMs ?? 0) + ttftMs + (outputTokens / decodeTps) * 1000),
    queueMs,
    preDispatchMs: round(queueMs + (loadWaitMs ?? 0) + between(random, 0.2, 2)),
    promptTokens,
    cachedTokens,
    ctxWindow: model.ctxWindow,
    toolCount: int(random, 0, 14),
    toolCallCount: dispatch === 'continue_tool' ? int(random, 1, 4) : 0,
    imageCount: random() < 0.05 ? 1 : 0,
    concurrency,
    concurrencyPeak: concurrency + (random() < 0.2 ? 1 : 0),
    memActiveBytes: Math.round(model.sizeGb * GIB + between(random, 0.5, 3) * GIB),
    memPeakBytes: Math.round(model.sizeGb * GIB + between(random, 3, 6) * GIB),
  };
  if (loadWaitMs !== undefined) record.loadWaitMs = loadWaitMs;
  if (outcome === 'ok') {
    record.outputTokens = outputTokens;
    record.reasoningTokens = reasoningTokens;
    record.ttftMs = ttftMs;
    record.decodeTps = decodeTps;
    if (legacy) {
      record.prefillTps = round(((promptTokens - cachedTokens) * 1000) / ttftMs, 2);
    } else if (stream) {
      record.prefillMs = prefillMs;
      record.prefillTokens = prefillTokens;
    }
    if (model.mtp) {
      const accepted = round(between(random, 1.6, 2.7), 3);
      record.mtpCycles = Math.max(1, Math.round(outputTokens / accepted));
      record.mtpMeanAccepted = accepted;
      record.mtpMeanDrafts = round(accepted - 1, 3);
      record.mtpMeanDepth = 3;
      record.mtpAcceptByPos = [
        round(between(random, 0.7, 0.9), 4),
        round(between(random, 0.45, 0.7), 4),
        round(between(random, 0.2, 0.45), 4),
      ];
    }
    if (random() < 0.8) {
      record.coldRoot = coldRoot;
      record.coldEnabled = true;
      if (stateTier) record.stateTier = 'persistent';
      record.coldHits = int(random, 0, 24);
      record.coldMisses = int(random, 0, 6);
      record.coldBytesRestored = (record.coldHits ?? 0) * 2 * MIB;
      record.coldBytesWritten = int(random, 0, 8) * 2 * MIB;
      record.coldEnqueued = int(random, 0, 8);
      if (stateTier && index % 17 === 0) record.coldEvictions = 1;
      if (trouble && random() < 0.3) {
        coldTotals.corruptions += 1;
        coldTotals.drops += int(random, 2, 5);
        record.coldCorruptions = 1;
        record.coldQueueDrops = int(random, 2, 5);
      }
      record.coldCorruptionsTotal = coldTotals.corruptions;
      record.coldQueueDropsTotal = coldTotals.drops;
    } else {
      record.coldEnabled = false;
      if (stateTier) record.stateTier = 'off';
    }
  } else {
    if (outcome === 'error') record.errorKind = random() < 0.7 ? 'finish_error' : 'exception';
    if (stream) {
      record.failPhase = random() < 0.5 ? 'decode' : 'prefill';
      record.prefillDoneTokens = Math.round(promptTokens * between(random, 0.2, 1));
      if (record.failPhase === 'decode') record.outputTokens = Math.round(outputTokens * between(random, 0.1, 0.8));
    }
  }
  return record;
}

const TRACE_PIDS = [41001, 41002] as const;

function writeTraces(home: string, random: Random, now: number, seed: number): number {
  const { tracesDir, cacheRoot, prefixCacheRoot } = fixturePaths(home);
  const canonicalColdRoot = canonicalCacheRoot(cacheRoot);
  const liveStateRoot = canonicalCacheRoot(join(prefixCacheRoot, fixturePrefixNamespaces(seed)[0]!));
  mkdirSync(tracesDir, { recursive: true });
  const weighted = FIXTURE_MODELS.filter((model) => model.weight > 0);
  const totalWeight = weighted.reduce((sum, model) => sum + model.weight, 0);
  const low = FIXTURE_MODELS.find((model) => model.name === LOW_SAMPLE_MODEL)!;
  const files = new Map<string, FixtureTraceRecord[]>();
  const coldTotals = { corruptions: 0, drops: 0 };
  let index = 0;
  for (let day = 29; day >= 0; day -= 1) {
    const pid = day >= 15 ? TRACE_PIDS[0] : TRACE_PIDS[1];
    const dayEnd = now - day * DAY_MS;
    const stamps: Array<{ ts: number; model: FixtureModel }> = [];
    const turns = int(random, 100, 140);
    for (let i = 0; i < turns; i += 1) {
      let target = random() * totalWeight;
      let model = weighted[0]!;
      for (const candidate of weighted) {
        target -= candidate.weight;
        if (target <= 0) {
          model = candidate;
          break;
        }
      }
      if (GAP_DAYS.get(model.name)?.(day) === true) continue;
      stamps.push({ ts: Math.round(dayEnd - random() * DAY_MS), model });
    }
    if (day % 2 === 1) {
      const count = int(random, 1, 3);
      for (let i = 0; i < count; i += 1) stamps.push({ ts: Math.round(dayEnd - random() * DAY_MS), model: low });
    }
    stamps.sort((a, b) => a.ts - b.ts);
    for (const stamp of stamps) {
      index += 1;
      const isLiveState = stamp.model.name === LIVE_MODELS[0];
      const record = traceFor(
        random,
        stamp.model,
        stamp.ts,
        pid,
        index,
        isLiveState ? liveStateRoot : canonicalColdRoot,
        isLiveState,
        day === TROUBLE_DAY,
        coldTotals,
        day >= 15,
      );
      const name = `${utcDay(stamp.ts)}-${pid}.jsonl`;
      const list = files.get(name);
      if (list === undefined) files.set(name, [record]);
      else list.push(record);
    }
  }
  const oldest = now - 29 * DAY_MS;
  for (const [name, records] of files) {
    const path = join(tracesDir, name);
    writeLines(path, records);
    const last = records[records.length - 1]!.ts;
    const mtime = new Date(Math.min(now, Math.max(oldest, last)));
    utimesSync(path, mtime, mtime);
  }
  return index;
}

/** The session of a request no fixture conversation sent. */
export const OTHER_SESSION = 'dev-other-session';
const CHAT_PROMPT_TOKENS = 121_300;

/**
 * Requests the Chat wait line reads, over a 40 s cycle. 0-10 s: the model is busy: each Work conversation's request
 * waits unlisted in the server's queue (`queued` counts them) while one of {@link OTHER_SESSION} reads its prompt for
 * 6 s, then generates. 10-40 s: each conversation's request (its id as the session) is queued for 10 s, then a 15 s
 * prefill, then 5 s of decode that writes 640 tokens a second, beside the other one in decode. None without a chat
 * model. A Work prompt with "compact" shows the compaction line over the same requests.
 */
export function chatWaitTurns(
  home: string,
  live: LiveProcess,
  now: number,
): { turns: RuntimeLiveTurn[]; queued: number } {
  const model = live.chatModels?.[0];
  if (model === undefined) return { turns: [], queued: 0 };
  const ids = [...workIds(readWorkIndexSync(join(home, 'chat', 'conversations.json')))].slice(0, 8);
  const second = Math.floor(now / 1000) % 40;
  const turn = (
    traceId: string,
    session: string,
    at: number,
    state: RuntimeLiveTurn['phase'],
    done: number | null,
    clocks: { prefill: number | null; decode: number | null },
    generated = 12,
  ): RuntimeLiveTurn => ({
    traceId,
    model,
    modelId: model,
    ctxWindow: 262_144,
    startedAt: at,
    stream: true,
    dispatch: 'continue_tool',
    phase: state,
    waitMs: null,
    slotMs: null,
    slotReason: null,
    prepareMs: null,
    prefillElapsedMs: clocks.prefill,
    decodeElapsedMs: clocks.decode,
    promptTokens: state === 'queued' ? null : CHAT_PROMPT_TOKENS,
    cachedTokens: state === 'queued' ? null : 0,
    prefillTotal: state === 'queued' ? null : CHAT_PROMPT_TOKENS,
    prefillDone: state === 'queued' ? null : done,
    generatedTokens: state === 'decode' ? generated : null,
    clientSession: session,
  });
  if (second < 10) {
    const reading = second < 6;
    const read = reading ? Math.round((CHAT_PROMPT_TOKENS * (second + 1)) / 7) : CHAT_PROMPT_TOKENS;
    const clocks = reading
      ? { prefill: (second + 1) * 1000, decode: null }
      : { prefill: 6_000, decode: (second - 5) * 1000 };
    return {
      turns: [turn('fx-chat-other', OTHER_SESSION, now - second * 1000, reading ? 'prefill' : 'decode', read, clocks)],
      queued: ids.length,
    };
  }
  const ours = second - 10;
  const phase = ours < 10 ? 'queued' : ours < 25 ? 'prefill' : 'decode';
  const done = phase === 'queued' ? null : Math.round((CHAT_PROMPT_TOKENS * Math.min(ours - 9, 15)) / 15);
  const clocks =
    phase === 'queued'
      ? { prefill: null, decode: null }
      : { prefill: Math.min(ours - 9, 15) * 1000, decode: phase === 'decode' ? (ours - 24) * 1000 : null };
  return {
    turns: [
      turn('fx-chat-other', OTHER_SESSION, now - 90_000, 'decode', CHAT_PROMPT_TOKENS, {
        prefill: 6_000,
        decode: 84_000,
      }),
      ...ids.map((id, n) =>
        turn(`fx-chat-${String(n)}`, id, now - ours * 1000, phase, done, clocks, (ours - 24) * 640),
      ),
    ],
    queued: 0,
  };
}

/** Three turns before their prefill, one per waiting phase. */
function phaseTurns(model: string, now: number): RuntimeLiveTurn[] {
  const turn = (traceId: string, startedAgo: number, patch: Partial<RuntimeLiveTurn>): RuntimeLiveTurn => ({
    traceId,
    model,
    modelId: model,
    ctxWindow: 131072,
    startedAt: now - startedAgo,
    stream: true,
    dispatch: 'continue',
    phase: 'queued',
    waitMs: null,
    slotMs: null,
    slotReason: null,
    prepareMs: null,
    prefillElapsedMs: null,
    decodeElapsedMs: null,
    promptTokens: null,
    cachedTokens: null,
    prefillTotal: null,
    prefillDone: null,
    generatedTokens: null,
    clientSession: null,
    ...patch,
  });
  return [
    turn('fx-live-busy', 1200, { phase: 'queued', waitMs: 1200 }),
    turn('fx-live-slot', 9000, { phase: 'slot', waitMs: 3, slotMs: 8900, prepareMs: 0 }),
    turn('fx-live-prepare', 4100, {
      phase: 'prepare',
      waitMs: 2,
      slotMs: 0,
      prepareMs: 4000,
      cachedTokens: 19_456,
    }),
  ];
}

export interface LiveProcess {
  pid: number;
  startedAt: number;
  /** The loads the harness engine runs now. */
  loading?: RuntimeLiveLoad[];
  /** Chat models the harness engine holds, after the two fixture models. */
  chatModels?: readonly string[];
  /**
   * Four more loaded models, one per state of the Engine pool section: turns that ran alone with 0 blocks held (the
   * owner's case), alone with blocks held, a flat-cache model, a paged model before its first snapshot, and a model
   * whose turns all ran before the last hour.
   */
  engineStates?: boolean;
  /** Fixed Now values instead of the moving output rate; an output rate of 0 or less writes none (null). */
  ticker?: { outputTps: number; memActive: number };
  /**
   * The turns in flight. 'two-models' (default): one turn on each fixture model, the big one asked through an alias.
   * 'one-model': two turns on the big model, one of them asked through the alias `mlx-local`.
   * 'phases': three more turns on the big model before their prefill: model busy, waiting for a slot, preparing.
   * 'chat': on the first of `chatModels`, a request of another session, then one more per Work conversation of the
   * home named with the conversation's id ({@link chatWaitTurns}).
   */
  flight?: 'two-models' | 'one-model' | 'phases' | 'chat';
  /**
   * The disk cache the heartbeat reports. 'whole-prompt' (default): on, the whole prompt per turn. 'native': on, the
   * native 128 blocks. 'off': off. 'older': neither field, as an engine from before them writes.
   */
  diskCache?: 'whole-prompt' | 'native' | 'off' | 'older';
}

/** A paged model whose turns never went through the batch scheduler. */
interface SerialModel {
  name: string;
  modelType: string;
  ctxWindow: number;
  held: number;
  /** ms before the end of the series: the load, then one snapshot per entry of `turns`. */
  loadedAgo: number;
  snapshots: ReadonlyArray<{ ago: number; turns: number }>;
  inFlight: number;
}

const SERIAL_MODELS: readonly SerialModel[] = [
  {
    name: 'Qwen3.8-27B-UD-Q4_K_XL',
    modelType: 'qwen3_5',
    ctxWindow: 266_000,
    held: 0,
    loadedAgo: 6 * 60_000,
    snapshots: [
      { ago: 6 * 60_000 - 1000, turns: 0 },
      { ago: 5 * 60_000 + 15_000, turns: 1 },
      { ago: 4 * 60_000, turns: 9 },
    ],
    inFlight: 1,
  },
  {
    name: 'Qwen3.5-4B-bf16',
    modelType: 'qwen3_5',
    ctxWindow: 262_144,
    held: 1200,
    loadedAgo: 30 * 60_000,
    snapshots: [
      { ago: 30 * 60_000 - 1000, turns: 0 },
      { ago: 12 * 60_000, turns: 12 },
    ],
    inFlight: 0,
  },
  {
    name: 'LFM2.5-1.2B-Instruct-8bit',
    modelType: 'lfm2',
    ctxWindow: 32_768,
    held: 0,
    loadedAgo: 4 * HOUR_MS,
    snapshots: [
      { ago: 4 * HOUR_MS - 1000, turns: 0 },
      { ago: 3 * HOUR_MS, turns: 5 },
    ],
    inFlight: 0,
  },
];
const FLAT_MODEL = { name: 'Mistral-Small-24B-4bit', modelType: 'mistral', ctxWindow: 32_768 };
const UNREAD_MODEL = { name: 'Nemotron-3.5-Lightning-4bit', modelType: 'nemotron_h', ctxWindow: 262_144 };
const STREAMING_MODEL = { name: 'qwen3.8-flash-next-gguf', modelType: 'qwen4_exp', ctxWindow: 262_144 };
const SERIAL_CAPACITY = 16_384;

function serialSched(
  base: { v: 1; ts: number; pid: number; startedAt: number },
  model: SerialModel,
  turns: number,
): RuntimeTraceRecord {
  return {
    ...base,
    k: 'sched',
    model: model.name,
    turns,
    blockCapacity: SERIAL_CAPACITY,
    allocatedBlocks: model.held,
    freeBlocks: SERIAL_CAPACITY - model.held,
    reclaimableBlocks: 0,
    watermarkBlocks: 0,
    reservedBlocks: 0,
    memoryCapacityBytes: 16 * GIB,
    memoryWatermarkBytes: 0,
    reservedBlockBytes: 0,
    reservedStateBytes: 0,
    globalSteps: 0,
    admitted: 0,
    completed: 0,
    maxBatchOccupancy: 0,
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
    occHist: [],
  };
}

/** Load and snapshot records of the {@link SERIAL_MODELS}, ending at `to`. */
function serialRecords(base: (ts: number) => { v: 1; ts: number; pid: number; startedAt: number }, to: number) {
  const records: RuntimeTraceRecord[] = [];
  for (const model of SERIAL_MODELS) {
    records.push({
      ...base(to - model.loadedAgo),
      k: 'load',
      model: model.name,
      modelType: model.modelType,
      capability: 'chat',
      ms: 36_980,
      ok: true,
    });
    for (const snap of model.snapshots) records.push(serialSched(base(to - snap.ago), model, snap.turns));
  }
  return records;
}

const LIVE_MODELS = ['Qwen3.5-27B-4bit', 'Qwen3-8B-4bit'] as const;
const LIVE_PORT = 52114;
const FAILED_LOAD_MODEL = 'gemma-4-e4b-it-4bit';
/** A 60-character name: the Engine tables must hold it on one line at every card width. */
export const LONG_MODEL_NAME = 'qwen3.6-35b-a3b-agentworld-instruct-ud-q4-k-xl-mlx-dwq-8bits';
const DECODE_WAVE_MS = 9_000;
const PREFILL_TOTAL = 7_168;

function schedRecord(
  base: { v: 1; ts: number; pid: number; startedAt: number },
  model: string,
  step: number,
  random: Random,
): RuntimeTraceRecord {
  const capacity = 4096;
  const allocated = int(random, 200, 1400);
  const reclaimable = int(random, 100, 600);
  return {
    ...base,
    k: 'sched',
    model,
    turns: step * 16,
    blockCapacity: capacity,
    allocatedBlocks: allocated,
    freeBlocks: capacity - allocated,
    reclaimableBlocks: reclaimable,
    watermarkBlocks: 64,
    reservedBlocks: 32,
    memoryCapacityBytes: 6 * GIB,
    memoryWatermarkBytes: 96 * MIB,
    reservedBlockBytes: 48 * MIB,
    reservedStateBytes: 12 * MIB,
    globalSteps: step * 900,
    admitted: step * 14,
    completed: step * 14 - 1,
    maxBatchOccupancy: Math.min(4, 1 + Math.floor(step / 6)),
    fusedGreedyEpilogueSteps: step * 300,
    admissionDeferredBlocks: Math.floor(step / 5),
    admissionDeferredState: 0,
    rowsAllocEvicted: Math.floor(step / 8),
    preemptions: Math.floor(step / 7),
    preemptionsRecompute: Math.floor(step / 9),
    preemptionsSsd: Math.floor(step / 21),
    ssdRestoreWaiting: 0,
    ssdRestoreBytes: Math.floor(step / 21) * 64 * MIB,
    ssdRestoreWaitMs: Math.floor(step / 21) * 40,
    occHist: [
      [1, step * 500],
      [2, step * 280],
      [3, step * 90],
      [4, step * 30],
    ],
  };
}

function seriesFor(
  process: LiveProcess,
  from: number,
  to: number,
  random: Random,
  exit: boolean,
  failedLoadAt: number | null = null,
): RuntimeTraceRecord[] {
  const base = (ts: number) => ({ v: 1 as const, ts, pid: process.pid, startedAt: process.startedAt });
  const records: RuntimeTraceRecord[] = [
    {
      ...base(from),
      k: 'proc',
      host: 'desktop',
      version: '0.0.21',
      port: LIVE_PORT,
      wiredLimitBytes: 96 * GIB,
      totalMemBytes: 128 * GIB,
      chip: 'Apple M5 Max',
    },
  ];
  for (const [i, model] of LIVE_MODELS.entries()) {
    const info = FIXTURE_MODELS.find((entry) => entry.name === model)!;
    records.push({
      ...base(from + 1000 * (i + 1)),
      k: 'load',
      model,
      modelType: info.modelType,
      capability: 'chat',
      ms: int(random, 1800, 9000),
      ok: true,
    });
  }
  let previous = from;
  let step = 0;
  let failedLoad = failedLoadAt;
  for (let ts = from + 60_000; ts <= to;) {
    if (failedLoad !== null && ts >= failedLoad) {
      records.push({
        ...base(failedLoad),
        k: 'load',
        model: FAILED_LOAD_MODEL,
        modelType: 'gemma4',
        capability: 'chat',
        ms: 4200,
        ok: false,
      });
      records.push({
        ...base(failedLoad + 1000),
        k: 'load',
        model: LONG_MODEL_NAME,
        modelType: 'qwen3_5',
        capability: 'chat',
        ms: 204_000,
        ok: true,
      });
      failedLoad = null;
    }
    const busy = random() < 0.35;
    const dtMs = ts - previous;
    const busyMs = busy ? Math.round(dtMs * between(random, 0.3, 1)) : Math.round(dtMs * between(random, 0, 0.1));
    const ok = busy ? int(random, 1, 6) : 0;
    const inFlight = busy ? int(random, 1, 3) : 0;
    records.push({
      ...base(ts),
      k: 'sample',
      dtMs,
      busy,
      busyMs,
      health: 'ok',
      memActive: Math.round(between(random, 22, 30) * GIB),
      memPeak: Math.round(between(random, 31, 34) * GIB),
      memCache: Math.round(between(random, 1, 4) * GIB),
      rss: Math.round(between(random, 1.2, 1.8) * GIB),
      inFlight,
      queued: busy && random() < 0.1 ? 1 : 0,
      resident: LIVE_MODELS.length,
      dOk: ok,
      dError: busy && random() < 0.05 ? 1 : 0,
      dCancelled: 0,
      dOutTokens: ok * int(random, 120, 900),
      dRejected: busy && step % 13 === 5 ? 2 : 0,
      ...workDeltas(random, busy, busyMs, dtMs, inFlight),
    });
    if (!busy && step % 10 === 0) {
      for (const model of LIVE_MODELS) records.push(schedRecord(base(ts + 1), model, step / 10 + 1, random));
    }
    step += 1;
    previous = ts;
    ts += busy ? 5_000 : 60_000;
  }
  if (process.engineStates === true) {
    records.push(...serialRecords(base, to));
    records.sort((a, b) => a.ts - b.ts);
  }
  if (exit) records.push({ ...base(to + 1000), k: 'exit', uptimeMs: to + 1000 - process.startedAt });
  return records;
}

/** The work deltas of one sample: lane-ms per phase stay within lanes x interval, a rate pair appears only where tokens moved. */
function workDeltas(
  random: Random,
  busy: boolean,
  busyMs: number,
  dtMs: number,
  lanes: number,
): Pick<
  RuntimeSampleRecord,
  | 'loadingMs'
  | 'waitingMs'
  | 'prepareMs'
  | 'prefillMs'
  | 'decodeMs'
  | 'runningMs'
  | 'rateOutTokens'
  | 'rateOutMs'
  | 'ratePrefillTokens'
  | 'ratePrefillMs'
> {
  const none = {
    loadingMs: 0,
    waitingMs: 0,
    prepareMs: 0,
    prefillMs: 0,
    decodeMs: 0,
    runningMs: 0,
    rateOutTokens: 0,
    rateOutMs: 0,
    ratePrefillTokens: 0,
    ratePrefillMs: 0,
  };
  if (!busy) return none;
  const laneMs = Math.min(lanes * busyMs, lanes * dtMs);
  const prefillMs = Math.round(laneMs * between(random, 0.05, 0.25));
  const decodeMs = Math.round(laneMs * between(random, 0.4, 0.65));
  const prepareMs = Math.round(laneMs * between(random, 0.02, 0.06));
  const runningMs = Math.round(laneMs * between(random, 0.02, 0.06));
  const waitingMs = Math.max(
    0,
    Math.min(
      Math.round(laneMs * between(random, 0, 0.15)),
      lanes * dtMs - prefillMs - decodeMs - prepareMs - runningMs,
    ),
  );
  const rateOutMs = Math.min(Math.round(decodeMs / lanes), busyMs);
  const rateOutTokens = Math.round((rateOutMs / 1000) * between(random, 40, 80));
  const prefilled = prefillMs > 0 && random() < 0.6;
  const ratePrefillMs = prefilled ? prefillMs : 0;
  const ratePrefillTokens = prefilled ? Math.round((prefillMs / 1000) * between(random, 800, 1500)) : 0;
  return {
    ...none,
    waitingMs,
    prepareMs,
    prefillMs,
    decodeMs,
    runningMs,
    rateOutTokens,
    rateOutMs: rateOutTokens > 0 ? rateOutMs : 0,
    ratePrefillTokens,
    ratePrefillMs: ratePrefillTokens > 0 ? ratePrefillMs : 0,
  };
}

function writeSeries(dir: string, process: LiveProcess, records: readonly RuntimeTraceRecord[]): void {
  const byDay = new Map<string, RuntimeTraceRecord[]>();
  for (const record of records) {
    const name = `${utcDay(record.ts)}-${process.pid}.jsonl`;
    const list = byDay.get(name);
    if (list === undefined) byDay.set(name, [record]);
    else list.push(record);
  }
  for (const [name, list] of byDay) {
    const proc = records[0]!;
    const withHeader = list[0] === proc ? list : [{ ...proc, ts: list[0]!.ts }, ...list];
    const path = join(dir, name);
    writeLines(path, withHeader);
    const mtime = new Date(list[list.length - 1]!.ts);
    utimesSync(path, mtime, mtime);
  }
}

function writeRuntime(home: string, random: Random, now: number, live: LiveProcess): void {
  const { runtimeDir } = fixturePaths(home);
  mkdirSync(runtimeDir, { recursive: true });
  const old: LiveProcess = { pid: 41002, startedAt: now - 2 * DAY_MS };
  writeSeries(runtimeDir, old, seriesFor(old, old.startedAt, now - 7 * HOUR_MS, random, true));
  writeSeries(runtimeDir, live, seriesFor(live, live.startedAt, now - 30_000, random, false, now - 40 * 60_000));
}

/**
 * The heartbeat's lane-ms per state since `startedAt`. Decode and prefill lanes swing against each other in step with
 * the output rate's wave, as integrals of `share × (1 ± sin(t / DECODE_WAVE_MS))`, so each rewrite moves the stack and
 * no counter ever goes down.
 */
function fixtureWork(startedAt: number, now: number): RuntimeLiveFile['work'] {
  const up = Math.max(0, now - startedAt);
  const swing = DECODE_WAVE_MS * (Math.cos(startedAt / DECODE_WAVE_MS) - Math.cos(now / DECODE_WAVE_MS));
  return {
    ms: {
      loading: 8_300,
      waiting: Math.round(0.04 * up),
      prepare: Math.round(0.03 * up),
      prefill: Math.round(0.4 * (up - swing)),
      decode: Math.round(0.6 * (up + swing)),
      running: Math.round(0.01 * up),
    },
  };
}

/**
 * The heartbeat of one running process with 2 models and 2 turns in flight, one decoding and one in prefill. The
 * rates, the lane time and the prefill progress follow `now`, so each rewrite moves them. Rewrite it to keep it fresh.
 */
export function writeLiveFile(home: string, live: LiveProcess, now: number = Date.now()): void {
  const { runtimeDir } = fixturePaths(home);
  const path = join(runtimeDir, `live-${live.pid}.json`);
  assertInsideHome(home, `${path}.tmp`);
  mkdirSync(runtimeDir, { recursive: true });
  const [big, small] = LIVE_MODELS;
  const oneModel = live.flight === 'one-model';
  const diskCache = live.diskCache ?? 'whole-prompt';
  const coldCapture: RuntimeLiveFile['coldCapture'] =
    diskCache === 'whole-prompt'
      ? { blocks: 63_125, ms: 10_000 }
      : diskCache === 'native'
        ? { blocks: 128, ms: 250 }
        : null;
  const chat = live.flight === 'chat' ? chatWaitTurns(home, live, now) : { turns: [], queued: 0 };
  const fixedRate = live.ticker?.outputTps;
  const file: RuntimeLiveFile = {
    v: 3,
    pid: live.pid,
    startedAt: live.startedAt,
    ts: now,
    intervalMs: 5000,
    host: 'desktop',
    version: '0.0.21',
    port: LIVE_PORT,
    formFactor: 'laptop',
    persistPagedCache: diskCache !== 'off',
    coldCapture,
    stateCache: { dir: null, limitBytes: 32 * GIB },
    health: 'ok',
    mem: {
      active: live.ticker?.memActive ?? 27 * GIB,
      peak: 33 * GIB,
      cache: 2 * GIB,
      wiredLimit: 96 * GIB,
      rss: Math.round(1.4 * GIB),
    },
    governor: null,
    work: fixtureWork(live.startedAt, now),
    rates: {
      windowMs: 10_000,
      outputTps:
        fixedRate === undefined
          ? round(37.5 + 6 * Math.sin(now / DECODE_WAVE_MS), 1)
          : fixedRate > 0
            ? fixedRate
            : null,
      prefillTps: round(1_140 + 90 * Math.cos(now / DECODE_WAVE_MS), 1),
    },
    loading: live.loading ?? [],
    counters: { ok: 412, error: 6, cancelled: 3, outputTokens: 389_120, loads: 3, rejected: 5 },
    models: [
      {
        name: big,
        modelType: 'qwen3_5',
        ctxWindow: 131072,
        paged: true,
        maxConcurrent: 4,
        loadedAt: live.startedAt + 1000,
        loadMs: 6200,
        inFlight: oneModel ? 2 : 1,
        queued: 0,
        queueLimit: 32,
        pool: {
          at: now - 40_000,
          blockCapacity: 4096,
          allocatedBlocks: 1180,
          freeBlocks: 2916,
          reclaimableBlocks: 420,
        },
        stateNamespace: fixturePrefixNamespaces()[0]!,
        experts: null,
        images: false,
      },
      {
        name: small,
        modelType: 'qwen3',
        ctxWindow: 40960,
        paged: true,
        maxConcurrent: 4,
        loadedAt: live.startedAt + 2000,
        loadMs: 2100,
        inFlight: oneModel ? 0 : 1,
        queued: 0,
        queueLimit: 32,
        pool: { at: now - 40_000, blockCapacity: 2048, allocatedBlocks: 310, freeBlocks: 1738, reclaimableBlocks: 120 },
        stateNamespace: null,
        experts: null,
        images: false,
      },
      ...(live.chatModels ?? []).map((name) => ({
        name,
        modelType: 'qwen3_5',
        ctxWindow: 32768,
        paged: true,
        maxConcurrent: 4,
        loadedAt: now - 1000,
        loadMs: 4000,
        inFlight: 0,
        queued: name === live.chatModels?.[0] ? chat.queued : 0,
        queueLimit: 32,
        pool: null,
        stateNamespace: null,
        experts: null,
        // Null so the host reads the harness endpoint's row, which says which of these models see images.
        images: null,
      })),
      ...(live.engineStates === true ? engineStateModels(live, now) : []),
    ],
    turns: [
      {
        traceId: 'fx-live-turn',
        model: oneModel ? big : 'claude-sonnet-4-5',
        modelId: big,
        ctxWindow: 131072,
        startedAt: now - 6400,
        stream: true,
        dispatch: 'continue_tool',
        phase: 'decode',
        waitMs: 4,
        slotMs: 0,
        slotReason: null,
        prepareMs: 310,
        prefillElapsedMs: 1_290,
        decodeElapsedMs: 4_796,
        promptTokens: 18_432,
        cachedTokens: 16_896,
        prefillTotal: 1536,
        prefillDone: 1536,
        generatedTokens: 214,
        clientSession: null,
      },
      {
        traceId: 'fx-live-prefill',
        model: oneModel ? 'mlx-local' : small,
        modelId: oneModel ? big : small,
        ctxWindow: oneModel ? 131072 : 40960,
        startedAt: now - 1800,
        stream: true,
        dispatch: 'start',
        phase: 'prefill',
        waitMs: 2,
        slotMs: 0,
        slotReason: null,
        prepareMs: 40,
        prefillElapsedMs: 1_758,
        decodeElapsedMs: null,
        promptTokens: 9_216,
        cachedTokens: 2_048,
        prefillTotal: PREFILL_TOTAL,
        prefillDone: Math.floor((PREFILL_TOTAL * ((Math.floor(now / 1000) % 10) + 1)) / 12),
        generatedTokens: null,
        clientSession: null,
      },
      ...(live.flight === 'phases' ? phaseTurns(big, now) : []),
      ...chat.turns,
    ],
  };
  if (diskCache === 'older') {
    const { persistPagedCache: _switch, coldCapture: _capture, stateCache: _state, governor: _gov, ...older } = file;
    writeFileSync(`${path}.tmp`, JSON.stringify(older));
  } else {
    writeFileSync(`${path}.tmp`, JSON.stringify(file));
  }
  renameSync(`${path}.tmp`, path);
}

/** The live entries of the {@link LiveProcess.engineStates} models. */
function engineStateModels(live: LiveProcess, now: number): RuntimeLiveFile['models'] {
  const end = now - 30_000;
  const serial = SERIAL_MODELS.map((model) => {
    const last = model.snapshots[model.snapshots.length - 1]!;
    return {
      name: model.name,
      modelType: model.modelType,
      ctxWindow: model.ctxWindow,
      paged: true,
      maxConcurrent: 1,
      loadedAt: end - model.loadedAgo,
      loadMs: 36_980,
      inFlight: model.inFlight,
      queued: 0,
      queueLimit: 16,
      pool: {
        at: end - last.ago,
        blockCapacity: SERIAL_CAPACITY,
        allocatedBlocks: model.held,
        freeBlocks: SERIAL_CAPACITY - model.held,
        reclaimableBlocks: 0,
      },
      stateNamespace: null,
      experts: null,
      images: false,
    };
  });
  const loadedAt = live.startedAt + 3000;
  return [
    ...serial,
    {
      ...FLAT_MODEL,
      paged: false,
      maxConcurrent: 1,
      loadedAt,
      loadMs: 5100,
      inFlight: 0,
      queued: 0,
      queueLimit: 16,
      pool: null,
      stateNamespace: null,
      experts: null,
      images: false,
    },
    {
      ...UNREAD_MODEL,
      paged: true,
      maxConcurrent: 8,
      loadedAt: now - 20_000,
      loadMs: 9800,
      inFlight: 0,
      queued: 0,
      queueLimit: 32,
      pool: null,
      stateNamespace: null,
      experts: null,
      images: false,
    },
    {
      ...STREAMING_MODEL,
      paged: true,
      maxConcurrent: 1,
      loadedAt: now - 90_000,
      loadMs: 41_000,
      inFlight: 0,
      queued: 0,
      queueLimit: 16,
      pool: null,
      stateNamespace: null,
      experts: { inMemory: 409, total: 512, streaming: true },
      images: false,
    },
  ];
}

/** The desktop supervisor's state file, with `mainPid` alive so the reader trusts it. */
export function writeSupervisorFile(home: string, mainPid: number, sidecarPid: number, now: number = Date.now()): void {
  const { supervisorPath } = fixturePaths(home);
  assertInsideHome(home, supervisorPath);
  mkdirSync(join(home, 'desktop'), { recursive: true });
  const state: SupervisorStateFile = {
    version: 1,
    writtenAt: now,
    mainPid,
    state: 'running',
    pid: sidecarPid,
    generation: 2,
    streak: 0,
    shortLivedFailures: 0,
    lastExit: { verdict: 'clean', code: 0, signal: null, atMs: now - 7 * HOUR_MS },
    healthStatus: 'ok',
    nativeErrorCount: 0,
    nativeErrorsCapped: false,
    lastNativeErrorContext: null,
    lastNativeErrorAt: null,
    failureReason: null,
  };
  writeJson(supervisorPath, state);
}

function writeColdCache(home: string, random: Random, now: number): void {
  const { cacheRoot } = fixturePaths(home);
  mkdirSync(cacheRoot, { recursive: true });
  const ages = [0.1, 0.5, 2, 5, 10, 20, 28];
  for (let i = 0; i < 140; i += 1) {
    const key = hex(random, 64);
    const sidecar = i % 9 === 0;
    const name = sidecar ? `${key}.${i % 2 === 0 ? 'conv_state' : 'sliding_window'}.safetensors` : `${key}.safetensors`;
    const path = join(cacheRoot, name);
    writeFileSync(path, '');
    truncateSync(path, int(random, 4, 64) * MIB);
    const age = pick(random, ages) * DAY_MS * between(random, 0.6, 1);
    const mtime = new Date(now - age);
    utimesSync(path, mtime, mtime);
  }
}

/** The seeded model caches: last used 2 minutes, 3 days and 12 days ago; files of each, and their apparent size. */
const PREFIX_CACHES = [
  { ageMs: 2 * 60_000, files: 8, bytes: 1536 * MIB },
  { ageMs: 3 * DAY_MS, files: 4, bytes: 1536 * MIB },
  { ageMs: 12 * DAY_MS, files: 14, bytes: 8 * MIB },
] as const;

/** The names of the seeded model caches, from their own random stream so every other fixture file stays the same. */
export function fixturePrefixNamespaces(seed: number = DEFAULT_SEED): string[] {
  const random = mulberry32(seed ^ 0x70726566);
  return PREFIX_CACHES.map(() => hex(random, 32));
}

function writePrefixCache(home: string, seed: number, now: number): void {
  const { prefixCacheRoot } = fixturePaths(home);
  const names = fixturePrefixNamespaces(seed);
  const random = mulberry32(seed ^ 0x6f626a73);
  PREFIX_CACHES.forEach((cache, index) => {
    const dir = join(prefixCacheRoot, names[index]!);
    assertInsideHome(home, dir);
    mkdirSync(dir, { recursive: true });
    const at = new Date(now - cache.ageMs);
    for (let i = 0; i < cache.files; i += 1) {
      const name = i % 4 === 3 ? `${hex(random, 64)}.dflash2_state.safetensors` : `seg-${hex(random, 16)}.coldseg`;
      const path = join(dir, name);
      assertInsideHome(home, path);
      writeFileSync(path, '');
      truncateSync(path, cache.bytes);
      utimesSync(path, at, at);
    }
    const lock = join(dir, 'lock');
    assertInsideHome(home, lock);
    writeFileSync(lock, '');
    utimesSync(lock, at, at);
  });
}

function cloneId(n: number): string {
  return `01a20001-0000-7000-8000-${(n + 1).toString(16).padStart(12, '0')}`;
}

/** The newest cloned session: the Session detail screenshot opens it. */
export const FIRST_SESSION_ID = cloneId(0);

/** The last two sit under the real home folder, as text only, so the window shows them as `~/…`. */
const SESSION_CWDS = [
  '/Users/dev/proj',
  '/Users/dev/other',
  '/Users/dev/api',
  '/tmp/scratch',
  '/Users/dev/site',
  join(homedir(), 'workspace', 'github', 'mlx-node'),
  join(homedir(), 'workspace', 'notes'),
];

function shiftUpdates(text: string, oldId: string, newId: string, offsetMs: number): string {
  const out: string[] = [];
  for (const line of text.split('\n')) {
    if (line.trim().length === 0) continue;
    let parsed: { timestamp?: unknown; params?: { _meta?: { agentTimestampMs?: unknown } } };
    try {
      parsed = JSON.parse(line.split(oldId).join(newId)) as typeof parsed;
    } catch {
      continue;
    }
    if (typeof parsed.timestamp === 'number') parsed.timestamp = Math.round(parsed.timestamp + offsetMs / 1000);
    const meta = parsed.params?._meta;
    if (meta !== undefined && typeof meta.agentTimestampMs === 'number') meta.agentTimestampMs += offsetMs;
    out.push(JSON.stringify(parsed));
  }
  return `${out.join('\n')}\n`;
}

function writeSessions(home: string, random: Random, now: number): number {
  const { agentHome } = fixturePaths(home);
  cpSync(GROK_FIXTURE, agentHome, { recursive: true });
  const sourceDir = join(agentHome, 'sessions', encodeURIComponent(RICH_SESSION_CWD), RICH_SESSION);
  const summary = JSON.parse(readFileSync(join(sourceDir, 'summary.json'), 'utf8')) as Record<string, unknown>;
  const updates = readFileSync(join(sourceDir, 'updates.jsonl'), 'utf8');
  const lastActive = Date.parse(String(summary.last_active_at));
  const installed = FIXTURE_MODELS.filter((model) => model.installed).map((model) => model.name);
  const titles = [
    'Research the project layout',
    'Fix the flaky cache test',
    'Add a CSV export',
    'Review the parser',
    'Tidy the release script',
    'Explain the scheduler',
  ];
  const count = 240;
  for (let n = 0; n < count; n += 1) {
    const id = cloneId(n);
    const cwd = SESSION_CWDS[n % SESSION_CWDS.length]!;
    const active = now - n * 3 * HOUR_MS - int(random, 0, 50) * 60_000;
    const offset = active - lastActive;
    const dir = join(agentHome, 'sessions', encodeURIComponent(cwd), id);
    mkdirSync(dir, { recursive: true });
    const clone = {
      ...summary,
      info: { id, cwd },
      created_at: new Date(Date.parse(String(summary.created_at)) + offset).toISOString(),
      updated_at: new Date(active).toISOString(),
      last_active_at: new Date(active).toISOString(),
      current_model_id: installed[n % installed.length],
      generated_title: `${titles[n % titles.length]} #${n + 1}`,
      git_root_dir: `${cwd}/`,
    };
    writeJson(join(dir, 'summary.json'), clone);
    writeFileSync(join(dir, 'updates.jsonl'), shiftUpdates(updates, RICH_SESSION, id, offset));
  }
  return count;
}

/** A long finished session (with subagents), and a live one whose last turn is still running. */
export const LONG_SESSION_ID = '01a20002-0000-7000-8000-000000000001';
export const LIVE_SESSION_ID = '01a20002-0000-7000-8000-000000000002';
const LONG_SESSION_CWD = '/Users/dev/proj';
const LONG_TURNS = 48;
const MAIN_MODEL = 'Qwen3.5-27B-4bit';

/** A subagent run the parent spawns inside a turn. */
interface ChildPlan {
  id: string;
  type: string;
  description: string;
  model: string;
  /** foreground: the parent waits for the return; background: the parent goes on. */
  mode: 'foreground' | 'background';
  status: 'completed' | 'failed';
  /** ms after the previous spawn (the first: after the parent's last step). */
  startAfterMs: number;
  /** missing: no session folder; empty: a folder whose event file is empty; open-tool: ends in a tool in progress. */
  steps: 'normal' | 'failed-tool' | 'open-tool' | 'empty' | 'missing';
  /** false: no finish line (still running). */
  finish: boolean;
  /** tool: a `task` call, then the spawn line; lines: the spawn and finish lines only. */
  spawn: 'tool' | 'lines';
  /** Tool calls of the child's own run. Default 3. */
  tools?: number;
}

function childId(n: number): string {
  return `01a20002-0000-7000-8000-0000000000${String(n).padStart(2, '0')}`;
}

function childPlan(n: number, description: string, type: string, overrides: Partial<ChildPlan> = {}): ChildPlan {
  return {
    id: childId(n),
    type,
    description,
    model: MAIN_MODEL,
    mode: 'foreground',
    status: 'completed',
    startAfterMs: 40,
    steps: 'normal',
    finish: true,
    spawn: 'tool',
    ...overrides,
  };
}

const MAP_QUEUES = childPlan(11, 'Map the scheduler queues', 'explore');

/** Subagents of the long session, by 0-based turn index. */
const TURN_CHILDREN: ReadonlyMap<number, readonly ChildPlan[]> = new Map([
  [
    5,
    [
      MAP_QUEUES,
      childPlan(12, 'Write the planner tests', 'general-purpose', { model: 'Qwen3-8B-4bit' }),
      childPlan(13, 'Bisect the cache regression', 'codex:codex-rescue', { status: 'failed', steps: 'failed-tool' }),
      childPlan(14, 'Check the docs', 'explore', { steps: 'missing' }),
    ],
  ],
  [7, [childPlan(15, 'Trace the loader', 'explore', { spawn: 'lines' })]],
  [17, [childPlan(16, 'Watch the nightly build', 'general-purpose', { mode: 'background', tools: 4 })]],
  [
    29,
    Array.from({ length: 10 }, (_, i) => childPlan(17 + i, `Survey crate ${String(i + 1)}`, 'explore', { tools: 1 })),
  ],
  [41, [MAP_QUEUES, childPlan(27, 'Collect the benchmark logs', 'general-purpose', { steps: 'empty' })]],
]);

/** Turn 26 starts a background workflow; its children run on after the turn; its stop wakes the agent for turn 27. */
const WORKFLOW_TURN = 25;
const WORKFLOW_RUN = 'wf_dev_0001';
const WORKFLOW_NAME = 'deep-research';
const WORKFLOW_CHILDREN = [
  childPlan(34, 'Survey the prior art', 'explore', { mode: 'background', spawn: 'lines', tools: 5 }),
  childPlan(35, 'Verify the sources', 'explore', { mode: 'background', spawn: 'lines', tools: 2 }),
  childPlan(36, 'Write the report', 'general-purpose', { mode: 'background', spawn: 'lines', tools: 1 }),
] as const;
/** The prompt the agent writes to itself when a background workflow stops (grok `run_loop.rs`). */
const WORKFLOW_WAKE_TEXT =
  'A background workflow stopped. Review the workflow completion reminder, report the result to the user, and take any appropriate next action.';

/** The live session's open turn: one child back, one failed, one still running. */
const LIVE_CHILDREN: readonly ChildPlan[] = [
  childPlan(31, 'Read the upload client', 'explore', { tools: 1 }),
  childPlan(32, 'Find the retry helper', 'explore', { status: 'failed', steps: 'failed-tool', tools: 1 }),
  childPlan(33, 'Run the upload tests', 'general-purpose', { steps: 'open-tool', finish: false, tools: 2 }),
];

const PROMPTS = [
  'Split the planner into three modules and keep the public API unchanged.',
  'Run the cache tests and fix whatever fails.',
  'Why does the scheduler stall when two sessions share a prefix?',
  'Add a CSV export to the metrics page.',
  'Review the diff and list anything risky.',
  'Summarise what changed for the release notes.',
];
const THOUGHTS = [
  'The planner mixes parsing, scheduling and IO. ',
  'I should read the module first, then move one piece at a time so the tests stay green. ',
  'The failing test reads a stale snapshot; the fix belongs in the loader, not in the test. ',
];
const ANSWERS = [
  'Done. The planner is now split into **three** modules:\n\n- `parse.rs` reads the request\n- `plan.rs` orders the work\n- `io.rs` talks to the disk\n\nThe public API is unchanged and `cargo test -p mlx-core` passes.',
  'Two tests failed because the loader cached a body across a reconnect. I now drop the cache on reconnect; all **42** tests pass.',
  'The stall comes from both sessions waiting on the same prefix block. The fix releases the block when the first prefill finishes.',
];
/** A plan file's edit, as the agent's search_replace result carries it: a diff block with the match's place. */
function planEdit(n: number): unknown[] {
  const oldString = 'order(parsed)';
  const newString = 'order(parsed)\n        .validated()';
  const details = [
    {
      old_string: oldString,
      old_line: 3,
      new_string: newString,
      new_line: 3,
      context_before: 'pub fn plan(request: &Request) -> Plan {\n    let parsed = parse(request);\n',
      context_after: '}\n',
      line_prefix: '    ',
    },
  ];
  const path = `/Users/dev/proj/src/planner/plan${n % 3}.rs`;
  return [{ type: 'diff', path, oldText: oldString, newText: newString, _meta: { details } }];
}

const TOOLS: ReadonlyArray<{
  name: string;
  kind: string;
  input: (n: number) => unknown;
  output: string;
  /** The result's content in place of `output` as one text block. */
  result?: (n: number) => unknown[];
}> = [
  {
    name: 'read_file',
    kind: 'read',
    input: (n) => ({ target_file: `/Users/dev/proj/src/planner/mod${n % 4}.rs` }),
    output: 'pub fn plan(request: &Request) -> Plan {\n    let parsed = parse(request);\n    order(parsed)\n}\n',
  },
  {
    name: 'grep',
    kind: 'search',
    input: (n) => ({ pattern: 'prefix_block', path: 'src', head_limit: 20 + n }),
    output: 'src/sched.rs:212: let block = prefix_block(&key);\nsrc/sched.rs:340: release(prefix_block(&key));\n',
  },
  {
    name: 'run_terminal_command',
    kind: 'execute',
    input: () => ({ command: 'cargo test -p mlx-core planner' }),
    // Colored as a terminal prints it: the thread shows plain text, never `[binary · …]`.
    output: 'running 42 tests\n........................................ \u001b[32m42 passed\u001b[0m\n',
  },
  {
    name: 'search_replace',
    kind: 'edit',
    input: (n) => ({
      file_path: `src/planner/plan${n % 3}.rs`,
      old_string: 'order(parsed)',
      new_string: 'order(parsed)\n        .validated()',
    }),
    output: 'The file was edited.',
    result: planEdit,
  },
];

/** A plain RGB PNG as base64, drawn by `pixel` (x, y) → [r, g, b]. */
function pngBase64(width: number, height: number, pixel: (x: number, y: number) => [number, number, number]): string {
  const chunk = (type: string, data: Buffer): Buffer => {
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(body));
    return Buffer.concat([length, body, crc]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = 2;
  const rows: Buffer[] = [];
  for (let y = 0; y < height; y += 1) {
    const row = Buffer.alloc(1 + width * 3);
    for (let x = 0; x < width; x += 1) row.set(pixel(x, y), 1 + x * 3);
    rows.push(row);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(Buffer.concat(rows))),
    chunk('IEND', Buffer.alloc(0)),
  ]).toString('base64');
}

/** A screenshot-like picture: a title bar, a side list and a panel. */
function screenshotPng(): string {
  return pngBase64(240, 150, (x, y) => {
    if (y < 14) return [44, 46, 54];
    if (x < 56) return y % 18 < 10 && x > 8 && x < 48 ? [120, 124, 136] : [232, 233, 236];
    if (y > 30 && y < 120 && x > 72 && x < 224) return y % 12 < 3 ? [70, 120, 200] : [250, 250, 252];
    return [244, 244, 246];
  });
}

/** A rendered PDF page: white with a heading and text lines; `n` moves the heading so pages differ. */
function pagePng(n: number): string {
  return pngBase64(120, 156, (x, y) => {
    if (y > 12 && y < 22 && x > 12 && x < 60 + n * 6) return [36, 36, 44];
    if (y > 34 && y < 144 && (y - 34) % 8 < 2 && x > 12 && x < 108 - ((y * 5 + n) % 23)) return [150, 150, 158];
    return [252, 252, 250];
  });
}

/** The agent's `read_file` tool, as its lines name it. */
const READ_TOOL = {
  version: 1,
  name: 'read_file',
  kind: 'read',
  namespace: 'grok_build',
  label: 'Read',
  read_only: true,
} as const;

interface SessionWriter {
  lines: string[];
  seq: number;
  /** Lines due at a later time (a background child's return): written before the first line at or after it. */
  pending: Array<{ at: number; write: () => void }>;
  /** Lines carry no time: `timestamp` 0 and no `agentTimestampMs`. */
  untimed: boolean;
}

function newWriter(): SessionWriter {
  return { lines: [], seq: 0, pending: [], untimed: false };
}

function flushPending(writer: SessionWriter, upTo: number): void {
  for (;;) {
    let best = -1;
    for (let i = 0; i < writer.pending.length; i += 1) {
      const item = writer.pending[i]!;
      if (item.at <= upTo && (best === -1 || item.at < writer.pending[best]!.at)) best = i;
    }
    if (best === -1) return;
    const [item] = writer.pending.splice(best, 1);
    item!.write();
  }
}

function sessionEvent(
  writer: SessionWriter,
  id: string,
  ms: number,
  method: string,
  update: Record<string, unknown>,
  meta: Record<string, unknown> = {},
): void {
  flushPending(writer, ms);
  writer.seq += 1;
  const time = writer.untimed ? {} : { agentTimestampMs: ms };
  writer.lines.push(
    JSON.stringify({
      timestamp: writer.untimed ? 0 : Math.floor(ms / 1000),
      method,
      params: { sessionId: id, update, _meta: { eventId: `${id}-${writer.seq}`, ...time, ...meta } },
    }),
  );
}

interface TurnPlan {
  start: number;
  prompt: string;
  promptIndex: number;
  model: string;
  tools: number;
  failTool: boolean;
  plan: boolean;
  children: readonly ChildPlan[];
  /** Leave the turn running: no answer, no end, the last tool (or the last spawn call) in progress. */
  open: boolean;
  cancelled: boolean;
  /**
   * `first-call`: the `perf` block today's agent writes (the first model call only). `measured`: also the summed
   * prefill window of every call. `partial`: the sums cover one call fewer than the turn made.
   */
  perf: 'first-call' | 'measured' | 'partial';
  /** Overlapping read_file calls in place of the sequential tools. */
  parallel?: number;
  /** A model request retry this many ms after the first reasoning chunk. */
  retryAt?: number;
  /** The first tool call gets no completed update. */
  noEndTool?: boolean;
  /** Every line of the turn has no time. */
  untimed?: boolean;
  /** The answer does not start before this time (a background child returns first). */
  holdUntil?: number;
  /** Background work the turn starts after its tools; returns the time the turn goes on. */
  background?: (at: number) => number;
  /** A background event woke the agent: the prompt id it recorded; the prompt is hidden and nothing is typed. */
  wake?: string;
  /** After the tools, a command the user denied with this note: the agent skips it, stores the note twice, goes on. */
  deniedNote?: { command: string; note: string };
  /**
   * After the tools, a command a `pre_tool_use` hook denied, stored as the agent stores it: the hook's line before the
   * call, the agent's words on the verdict before the call's failed update.
   */
  hookDenied?: { command: string; hook: string; reason: string };
  /** A stop hook that fails before the turn ends (the same hook and error each turn: one row, counted). */
  stopHookFails?: true;
  /** The session's `session_start` hook failed: its batch is stored before the first prompt's chunk. */
  sessionStartFails?: true;
  /** After the answer, a hook's note (`hook_annotation`). */
  hookNote?: string;
  /** After the tools, a message the user sent with Send now, stored when the model read it (`interjection.rs`). */
  steer?: string;
  /** After the tools, a question call and the sentence the agent stored for its answer. */
  asked?: {
    questions: Array<{
      question: string;
      options: Array<{ label: string; description: string; preview?: string }>;
      multi?: boolean;
    }>;
    result: string;
  };
  /** The prompt's `_meta.mode` moved the agent's mode: the agent stores the mode line before the prompt's chunk. */
  mode?: 'plan' | 'default';
  /** The context after the turn, as `_meta.totalTokens` on its chunks: the ring and the Context panel read it. */
  context?: number;
  /**
   * The prompt's first picture was made smaller and its second left out: the agent's two one-shots, stored after the
   * prompt's chunk (`turn.rs` writes the chunks, then runs `normalize_images_with_notices`).
   */
  pictures?: true;
  /** 20 s after the turn's end, a recap the user asked for (`session_recap`), stored as the agent stores it. */
  recap?: string;
  /** After the tools, a read of a screenshot and of three pages of a 12-page PDF, stored as the agent stores them. */
  pictureReads?: true;
}

interface ChildRecord {
  plan: ChildPlan;
  writer: SessionWriter;
  /** Order of the first spawn among the session's children. */
  order: number;
  runs: Array<{ spawn: number; finish: number | null; end: number }>;
}

type ChildRegistry = Map<string, ChildRecord>;

/** One run of a child on the parent's clock: its own steps from the spawn; returns the finish time, null if still running. */
function runChild(kids: ChildRegistry, child: ChildPlan, spawn: number, random: Random): number | null {
  let record = kids.get(child.id);
  if (record === undefined) {
    record = { plan: child, writer: newWriter(), order: kids.size, runs: [] };
    kids.set(child.id, record);
  }
  const end =
    child.steps === 'missing' || child.steps === 'empty'
      ? spawn + int(random, 6_000, 20_000)
      : writeTurn(record.writer, child.id, random, {
          start: spawn + 5,
          prompt: child.description,
          promptIndex: record.runs.length,
          model: child.model,
          tools: child.tools ?? 3,
          failTool: child.steps === 'failed-tool',
          plan: false,
          children: [],
          open: child.steps === 'open-tool',
          cancelled: false,
          perf: record.order % 2 === 0 ? 'first-call' : 'partial',
        });
  const finish = child.finish ? end + 20 : null;
  record.runs.push({ spawn, finish, end });
  return finish;
}

const SPAWN_TOOL = {
  version: 1,
  name: 'task',
  kind: 'other',
  namespace: 'grok_build',
  label: 'task',
  read_only: false,
};

/** One agent turn as grok records it; returns the ms it ended at. */
function writeTurn(
  writer: SessionWriter,
  id: string,
  random: Random,
  turn: TurnPlan,
  kids: ChildRegistry = new Map(),
): number {
  writer.untimed = turn.untimed === true;
  const update = 'session/update';
  const custom = '_x.ai/session/update';
  const promptId = turn.wake ?? `${id.slice(-6)}-p${turn.promptIndex}`;
  let at = turn.start;
  if (turn.wake !== undefined) {
    sessionEvent(writer, id, at, custom, {
      sessionUpdate: 'hook_execution',
      event_name: 'user_prompt_submit',
      prompt_id: turn.wake,
      runs: [],
    });
  }
  if (turn.sessionStartFails === true) {
    sessionEvent(writer, id, at, custom, {
      sessionUpdate: 'hook_execution',
      event_name: 'session_start',
      runs: [
        {
          name: 'global/env:session_start[0].hooks[0]',
          status: { status: 'failed', error: 'exit code 1: no .env here', elapsed_ms: 12 },
        },
      ],
    });
  }
  if (turn.mode !== undefined) {
    sessionEvent(writer, id, at, update, { sessionUpdate: 'current_mode_update', currentModeId: turn.mode });
  }
  sessionEvent(writer, id, at, update, {
    sessionUpdate: 'user_message_chunk',
    content: { type: 'text', text: turn.wake === undefined ? turn.prompt : WORKFLOW_WAKE_TEXT },
    _meta: {
      modelId: turn.model,
      promptIndex: turn.promptIndex,
      ...(turn.wake === undefined ? {} : { hideFromScrollback: true }),
    },
  });
  if (turn.pictures === true) {
    sessionEvent(writer, id, at, custom, {
      sessionUpdate: 'image_compressed',
      images: [
        {
          index: 1,
          original_bytes: 2_202_010,
          compressed_bytes: 943_718,
          original_width: 4032,
          original_height: 3024,
          compressed_width: 2000,
          compressed_height: 1500,
        },
      ],
      message: 'Downscaled Image 1: 2.1 MB (4032x3024) → 921.6 KB (2000x1500)',
    });
    sessionEvent(writer, id, at, custom, {
      sessionUpdate: 'image_dropped',
      notes: ['Image 2 was dropped before send: below dimension floor (4x4).'],
    });
  }
  const ttft = int(random, 300, 2_400);
  at += ttft;
  const chunk = {
    promptId,
    turnStartMs: turn.start,
    streamStartMs: at,
    updateType: 'AgentMessageChunk',
    ...(turn.context === undefined ? {} : { totalTokens: turn.context }),
  };
  if (turn.retryAt !== undefined) {
    const retryAt = at + turn.retryAt;
    writer.pending.push({
      at: retryAt,
      write: () =>
        sessionEvent(writer, id, retryAt, custom, {
          sessionUpdate: 'retry_state',
          type: 'retrying',
          attempt: 1,
          max_retries: 3,
          reason: 'Response stalled; retrying request',
          error_type: 'idle_timeout',
        }),
    });
  }
  for (const text of [pick(random, THOUGHTS), pick(random, THOUGHTS)]) {
    sessionEvent(
      writer,
      id,
      at,
      update,
      { sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text } },
      chunk,
    );
    at += int(random, 400, 1_600);
  }
  if (turn.plan) {
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'plan',
      entries: [
        { content: 'Read the planner module', priority: 'high', status: 'completed' },
        { content: 'Move parsing into parse.rs', priority: 'medium', status: turn.open ? 'in_progress' : 'completed' },
        { content: 'Run the tests', priority: 'medium', status: turn.open ? 'pending' : 'completed' },
      ],
    });
    at += 200;
  }
  if (turn.parallel !== undefined) {
    const read = TOOLS[0]!;
    let latest = at;
    for (let n = 0; n < turn.parallel; n += 1) {
      const callAt = at + n * 40;
      const callId = `toolu_${turn.promptIndex}_p${n}`;
      sessionEvent(writer, id, callAt, update, {
        sessionUpdate: 'tool_call',
        toolCallId: callId,
        title: read.name,
        rawInput: read.input(turn.promptIndex + n),
        _meta: {
          'x.ai/tool': {
            version: 1,
            name: read.name,
            kind: read.kind,
            namespace: 'grok_build',
            label: read.name,
            read_only: true,
          },
        },
      });
      const doneAt = callAt + int(random, 200, 700);
      latest = Math.max(latest, doneAt);
      writer.pending.push({
        at: doneAt,
        write: () =>
          sessionEvent(writer, id, doneAt, update, {
            sessionUpdate: 'tool_call_update',
            toolCallId: callId,
            status: 'completed',
            content: [{ type: 'content', content: { type: 'text', text: read.output } }],
          }),
      });
    }
    flushPending(writer, latest);
    at = latest + int(random, 300, 1_800);
  }
  for (let n = 0; n < turn.tools; n += 1) {
    const tool = TOOLS[(turn.promptIndex + n) % TOOLS.length]!;
    const callId = `toolu_${turn.promptIndex}_${n}`;
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'tool_call',
      toolCallId: callId,
      title: tool.name,
      rawInput: tool.input(turn.promptIndex + n),
      _meta: {
        'x.ai/tool': {
          version: 1,
          name: tool.name,
          kind: tool.kind,
          namespace: 'grok_build',
          label: tool.name,
          read_only: tool.kind === 'read',
        },
      },
    });
    const last = n === turn.tools - 1;
    if (turn.open && last && turn.children.length === 0) {
      sessionEvent(writer, id, at + 50, update, {
        sessionUpdate: 'tool_call_update',
        toolCallId: callId,
        status: 'in_progress',
      });
      return at;
    }
    at += tool.kind === 'execute' ? int(random, 8_000, 40_000) : int(random, 80, 900);
    const failed = turn.failTool && last;
    if (turn.noEndTool === true && n === 0) {
      at += int(random, 300, 1_800);
      continue;
    }
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'tool_call_update',
      toolCallId: callId,
      status: failed ? 'failed' : 'completed',
      content:
        !failed && tool.result !== undefined
          ? tool.result(turn.promptIndex + n)
          : [
              {
                type: 'content',
                content: {
                  type: 'text',
                  text: failed
                    ? 'error[E0425]: cannot find value `prefix` in this scope\n --> src/sched.rs:214:9'
                    : tool.output,
                },
              },
            ],
    });
    at += int(random, 300, 1_800);
  }
  if (turn.hookDenied !== undefined) {
    const callId = `toolu_${turn.promptIndex}_hooked`;
    const { command, hook, reason } = turn.hookDenied;
    sessionEvent(writer, id, at, custom, {
      sessionUpdate: 'hook_execution',
      event_name: 'pre_tool_use',
      tool_name: 'run_terminal_command',
      runs: [
        { name: hook, status: { status: 'failed', error: `denied: ${reason}`, elapsed_ms: 1_400, blocked: true } },
      ],
    });
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'tool_call',
      toolCallId: callId,
      title: 'run_terminal_command',
      rawInput: { command },
      _meta: {
        'x.ai/tool': {
          version: 1,
          name: 'run_terminal_command',
          kind: 'execute',
          namespace: 'grok_build',
          label: 'run_terminal_command',
          read_only: false,
        },
      },
    });
    at += 1_400;
    const shown = hook.slice(0, hook.lastIndexOf(':'));
    sessionEvent(writer, id, at, custom, {
      sessionUpdate: 'hook_annotation',
      message: `\`run_terminal_command\` blocked by ${shown}: ${reason}`,
      kind: 'tool_outcome',
    });
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'tool_call_update',
      toolCallId: callId,
      status: 'failed',
      content: [{ type: 'content', content: { type: 'text', text: `Hook denied: ${reason}` } }],
    });
    at += 600;
  }
  if (turn.pictureReads === true) {
    const shot = screenshotPng();
    const pages = [4, 5, 6].map((page) => ({ page, data: pagePng(page) }));
    const reads = [
      {
        path: 'docs/screenshot.png',
        asked: {},
        content: [{ data: shot, mimeType: 'image/png' }],
        rawOutput: { type: 'ReadFile', ImageContent: { data: shot, mime_type: 'image/png' } },
      },
      {
        path: 'docs/api-spec.pdf',
        asked: { pages: '4-6' },
        content: pages.map(({ data }) => ({ data, mimeType: 'image/jpeg' })),
        rawOutput: {
          type: 'ReadFile',
          PdfPageImages: {
            pages: pages.map(({ page, data }) => ({ data, mime_type: 'image/jpeg', page_number: page })),
            total_pages: 12,
            file_size: 1_468_006,
          },
        },
      },
    ];
    for (const [n, read] of reads.entries()) {
      const callId = `toolu_${turn.promptIndex}_pictures${n}`;
      sessionEvent(writer, id, at, update, {
        sessionUpdate: 'tool_call',
        toolCallId: callId,
        title: 'read_file',
        rawInput: { target_file: read.path, ...read.asked },
        _meta: { 'x.ai/tool': READ_TOOL },
      });
      sessionEvent(writer, id, at, update, {
        sessionUpdate: 'tool_call_update',
        toolCallId: callId,
        kind: 'read',
        title: `Read \`${read.path}\``,
        locations: [{ path: read.path }],
        rawInput: { variant: 'ReadFile', target_file: read.path, ...read.asked },
        _meta: { 'x.ai/tool': { ...READ_TOOL, input: { path: read.path } } },
      });
      at += int(random, 300, 2_100);
      sessionEvent(writer, id, at, update, {
        sessionUpdate: 'tool_call_update',
        toolCallId: callId,
        status: 'completed',
        content: read.content.map((image) => ({ type: 'content', content: { type: 'image', ...image } })),
        rawOutput: read.rawOutput,
      });
      at += int(random, 300, 1_200);
    }
  }
  if (turn.deniedNote !== undefined) {
    const callId = `toolu_${turn.promptIndex}_denied`;
    const tool = { name: 'run_terminal_command', kind: 'execute', namespace: 'grok_build', read_only: false };
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'tool_call',
      toolCallId: callId,
      title: tool.name,
      rawInput: { command: turn.deniedNote.command },
      _meta: { 'x.ai/tool': { version: 1, label: tool.name, ...tool } },
    });
    at += 4_000;
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'tool_call_update',
      toolCallId: callId,
      status: 'failed',
      content: [
        {
          type: 'content',
          content: {
            type: 'text',
            text: `The user elected to avoid running the ${tool.name} tool. The tool was not executed. Please refer to the user's message for next steps.`,
          },
        },
      ],
    });
    for (let copy = 0; copy < 2; copy += 1) {
      sessionEvent(writer, id, at, update, {
        sessionUpdate: 'user_message_chunk',
        content: { type: 'text', text: turn.deniedNote.note },
        _meta: { modelId: turn.model },
      });
    }
    at += 600;
  }
  if (turn.steer !== undefined) {
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'user_message_chunk',
      content: {
        type: 'text',
        text: `The user sent a message while you were working:\n<user_query>\n${turn.steer}\n</user_query>\nIf the user is asking for a response, address the user first. After replying, complete any unfinished tasks from previous turns.`,
        _meta: { displayText: turn.steer },
      },
      _meta: { modelId: turn.model, interjection: true },
    });
    at += 600;
  }
  if (turn.asked !== undefined) {
    const callId = `toolu_${turn.promptIndex}_ask`;
    const meta = {
      'x.ai/tool': {
        version: 1,
        name: 'ask_user_question',
        kind: 'ask_user',
        namespace: 'grok_build',
        label: 'Ask User',
        read_only: true,
      },
    };
    const questions = turn.asked.questions;
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'tool_call',
      toolCallId: callId,
      title: 'ask_user_question',
      rawInput: {
        questions: questions.map((q) => ({
          question: q.question,
          options: q.options,
          ...(q.multi === true ? { multi_select: true } : {}),
        })),
      },
      _meta: meta,
    });
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'tool_call_update',
      toolCallId: callId,
      kind: 'other',
      title: questions.length === 1 ? `Ask: ${questions[0]!.question}` : `Ask ${questions.length} questions`,
      locations: [],
      rawInput: {
        variant: 'AskUserQuestion',
        questions: questions.map((q) => ({
          question: q.question,
          options: q.options,
          multiSelect: q.multi === true ? true : null,
        })),
      },
      _meta: meta,
    });
    at += 45_000;
    sessionEvent(writer, id, at, update, {
      sessionUpdate: 'tool_call_update',
      toolCallId: callId,
      status: 'completed',
      content: [{ type: 'content', content: { type: 'text', text: turn.asked.result } }],
      rawOutput: { type: 'AskUserQuestion', UserAnswered: { message: turn.asked.result } },
    });
    at += 600;
  }
  if (turn.background !== undefined) at = turn.background(at);
  if (turn.children.length > 0) {
    let spawnAt = at;
    let waitUntil = at;
    let running: string | null = null;
    for (const [index, child] of turn.children.entries()) {
      spawnAt += child.startAfterMs;
      const callId = `task_${turn.promptIndex}_${index}`;
      if (child.spawn === 'tool') {
        sessionEvent(writer, id, spawnAt, update, {
          sessionUpdate: 'tool_call',
          toolCallId: callId,
          title: 'task',
          rawInput: { subagent_type: child.type, run_in_background: child.mode === 'background' },
          _meta: { 'x.ai/tool': SPAWN_TOOL },
        });
      }
      const spawn = spawnAt + (child.spawn === 'tool' ? 10 : 0);
      sessionEvent(writer, id, spawn, custom, {
        sessionUpdate: 'subagent_spawned',
        subagent_id: child.id,
        attempt_id: 'at1.1',
        parent_session_id: id,
        parent_prompt_id: promptId,
        child_session_id: child.id,
        subagent_type: child.type,
        description: child.description,
        effective_context_source: 'new',
        model: child.model,
      });
      const finish = runChild(kids, child, spawn, random);
      if (finish !== null) {
        const toolCalls = int(random, 2, 9);
        const context = int(random, 4_000, 30_000);
        const finished = {
          sessionUpdate: 'subagent_finished',
          subagent_id: child.id,
          attempt_id: 'at1.1',
          child_session_id: child.id,
          status: child.status,
          tool_calls: toolCalls,
          turns: 1,
          duration_ms: finish - spawn,
          tokens_used: context,
          total_tokens_used: context * (toolCalls + 1),
          will_wake: child.mode === 'background',
          ...(child.status === 'failed' ? { error: 'The subagent stopped after its tool budget.' } : {}),
        };
        writer.pending.push({ at: finish, write: () => sessionEvent(writer, id, finish, custom, finished) });
      }
      if (child.spawn === 'tool') {
        const done = child.mode === 'background' ? spawn + 80 : finish === null ? null : finish + 10;
        if (done === null) {
          running = callId;
          sessionEvent(writer, id, spawn + 50, update, {
            sessionUpdate: 'tool_call_update',
            toolCallId: callId,
            status: 'in_progress',
          });
        } else {
          writer.pending.push({
            at: done,
            write: () =>
              sessionEvent(writer, id, done, update, {
                sessionUpdate: 'tool_call_update',
                toolCallId: callId,
                status: 'completed',
                content: [{ type: 'content', content: { type: 'text', text: 'Subagent finished.' } }],
              }),
          });
          waitUntil = Math.max(waitUntil, done);
        }
      } else if (child.mode === 'foreground' && finish !== null) {
        waitUntil = Math.max(waitUntil, finish);
      }
    }
    if (turn.open && running !== null) {
      flushPending(writer, waitUntil);
      return Math.max(spawnAt, waitUntil);
    }
    flushPending(writer, waitUntil);
    at = Math.max(spawnAt, waitUntil) + 400;
  }
  if (turn.holdUntil !== undefined) at = Math.max(at, turn.holdUntil);
  const answer = pick(random, ANSWERS);
  const half = Math.floor(answer.length / 2);
  for (const text of [answer.slice(0, half), answer.slice(half)]) {
    sessionEvent(
      writer,
      id,
      at,
      update,
      { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text } },
      chunk,
    );
    at += int(random, 600, 3_000);
  }
  if (turn.hookNote !== undefined) {
    sessionEvent(writer, id, at, custom, { sessionUpdate: 'hook_annotation', message: turn.hookNote });
  }
  if (turn.stopHookFails === true) {
    sessionEvent(writer, id, at, custom, {
      sessionUpdate: 'hook_execution',
      event_name: 'stop',
      prompt_id: promptId,
      runs: [
        {
          name: 'global/lint:stop[0].hooks[0]',
          status: { status: 'failed', error: 'exit code 127: sh: eslint: command not found', elapsed_ms: 38 },
        },
      ],
    });
  }
  const input = int(random, 12_000, 90_000);
  const cached = Math.round(input * between(random, 0.55, 0.95));
  const output = int(random, 300, 4_000);
  const decode = between(random, 28, 64);
  const modelCalls = turn.tools + 1;
  const firstCallTokens = int(random, 200, 900);
  const prefillTokens = Math.max(1, input - cached);
  const prefillCalls = turn.perf === 'partial' ? Math.max(1, modelCalls - 1) : modelCalls;
  const prefillMs = round(
    Math.min(
      (prefillTokens / between(random, 500, 1_400)) * 1000 + prefillCalls * between(random, 8, 30),
      (at - turn.start) * 0.5,
    ),
  );
  const measured =
    turn.perf === 'first-call'
      ? {}
      : { prefill_ms: prefillMs, prefill_tokens: prefillTokens, prefill_calls: prefillCalls };
  sessionEvent(writer, id, at, custom, {
    sessionUpdate: 'turn_completed',
    prompt_id: promptId,
    stop_reason: turn.cancelled ? 'cancelled' : 'end_turn',
    usage: {
      inputTokens: input,
      outputTokens: output,
      totalTokens: input + output,
      cachedReadTokens: cached,
      cacheCreationTokens: 0,
      reasoningTokens: int(random, 40, 600),
      modelCalls,
      apiDurationMs: at - turn.start,
      numTurns: turn.tools + 1,
    },
    elapsed_ms: at - turn.start,
    perf: {
      ttft_ms: ttft,
      prefill_tokens_per_second: (firstCallTokens * 1000) / ttft,
      decode_tokens_per_second: decode,
      prefill_input_tokens: firstCallTokens,
      cached_prefix_tokens: cached,
      ...measured,
    },
  });
  if (turn.recap !== undefined) {
    const recapAt = at + 20_000;
    const summary = turn.recap;
    writer.pending.push({
      at: recapAt,
      write: () => sessionEvent(writer, id, recapAt, custom, { sessionUpdate: 'session_recap', summary, auto: false }),
    });
  }
  return at;
}

function writeSessionSummary(
  dir: string,
  id: string,
  cwd: string,
  title: string,
  model: string,
  created: number,
  active: number,
  extra: Record<string, unknown> = {},
): void {
  writeJson(join(dir, 'summary.json'), {
    info: { id, cwd },
    agent_id: id,
    attempt_id: 'at1.0000',
    session_summary: title,
    created_at: new Date(created).toISOString(),
    updated_at: new Date(active).toISOString(),
    num_messages: 2,
    num_chat_messages: 2,
    current_model_id: model,
    next_trace_turn: 1,
    chat_format_version: 1,
    grok_home: '/Users/dev/.mlx-agent',
    generated_title: title,
    last_active_at: new Date(active).toISOString(),
    ...extra,
  });
}

/** The long session, its subagents, and the live session registered under `pid`. */
/** Session folder, summary and meta.json of every child a parent ran; a `missing` child gets meta.json only. */
function writeChildren(home: string, parentDir: string, parentId: string, cwd: string, kids: ChildRegistry): void {
  const { agentHome } = fixturePaths(home);
  for (const record of kids.values()) {
    const { plan, runs } = record;
    const first = runs[0]!;
    const last = runs[runs.length - 1]!;
    const metaDir = join(parentDir, 'subagents', plan.id);
    mkdirSync(metaDir, { recursive: true });
    writeJson(join(metaDir, 'meta.json'), {
      subagent_id: plan.id,
      attempt_id: 'at1.1',
      parent_session_id: parentId,
      child_session_id: plan.id,
      subagent_type: plan.type,
      description: plan.description,
      prompt: plan.description,
      status: last.finish === null ? 'running' : plan.status,
      started_at: new Date(first.spawn).toISOString(),
      effective_context_source: 'new',
      child_cwd: cwd,
      effective_model_id: plan.model,
      ...(last.finish === null
        ? {}
        : { completed_at: new Date(last.finish).toISOString(), duration_ms: last.finish - last.spawn }),
      tool_calls: plan.tools ?? 3,
      turns: runs.length,
      error: plan.status === 'failed' ? 'The subagent stopped after its tool budget.' : null,
    });
    // A missing child's folder is gone, so the page shows it unlinked.
    if (plan.steps === 'missing') continue;
    const childDir = join(agentHome, 'sessions', encodeURIComponent(cwd), plan.id);
    mkdirSync(childDir, { recursive: true });
    flushPending(record.writer, Number.POSITIVE_INFINITY);
    const lines = record.writer.lines;
    writeFileSync(join(childDir, 'updates.jsonl'), lines.length === 0 ? '' : `${lines.join('\n')}\n`);
    writeSessionSummary(childDir, plan.id, cwd, plan.description, plan.model, first.spawn, last.end, {
      session_kind: 'subagent',
      agent_name: plan.type,
    });
  }
}

/**
 * The background workflow of turn 26: `start` writes the workflow call and spawns its first child inside the turn;
 * `finish` writes, after the turn's end, that child's return, two more children and the stop. Returns the stop time.
 * Its own random stream keeps every other turn of the fixture as it was.
 */
function backgroundWorkflow(
  writer: SessionWriter,
  kids: ChildRegistry,
): { start: (at: number) => number; finish: (turnEnd: number) => number } {
  const random = mulberry32(0x77ac);
  const update = 'session/update';
  const custom = '_x.ai/session/update';
  const [first, second, third] = WORKFLOW_CHILDREN;
  let carried: { spawn: number; finish: number | null } | null = null;
  const status = (ms: number, value: string, revision: number): void =>
    sessionEvent(writer, LONG_SESSION_ID, ms, custom, {
      sessionUpdate: 'workflow_updated',
      run_id: WORKFLOW_RUN,
      name: WORKFLOW_NAME,
      status: value,
      revision,
      foreground: false,
      ...(value === 'complete' ? { result_summary: 'Three sources agree; the report is written.' } : {}),
    });
  const spawn = (child: ChildPlan, ms: number): number | null => {
    sessionEvent(writer, LONG_SESSION_ID, ms, custom, {
      sessionUpdate: 'subagent_spawned',
      subagent_id: child.id,
      attempt_id: 'at1.1',
      parent_session_id: LONG_SESSION_ID,
      child_session_id: child.id,
      subagent_type: child.type,
      description: child.description,
      effective_context_source: 'new',
      model: child.model,
      workflow_run_id: WORKFLOW_RUN,
    });
    return runChild(kids, child, ms, random);
  };
  const finished = (child: ChildPlan, spawned: number, ms: number): void => {
    const runs = kids.get(child.id)!.runs;
    runs[runs.length - 1]!.finish = ms;
    const toolCalls = child.tools ?? 3;
    const context = int(random, 4_000, 30_000);
    sessionEvent(writer, LONG_SESSION_ID, ms, custom, {
      sessionUpdate: 'subagent_finished',
      subagent_id: child.id,
      attempt_id: 'at1.1',
      child_session_id: child.id,
      status: child.status,
      tool_calls: toolCalls,
      turns: 1,
      duration_ms: ms - spawned,
      tokens_used: context,
      total_tokens_used: context * (toolCalls + 1),
      will_wake: false,
    });
  };
  return {
    start: (at) => {
      const callId = 'workflow_25';
      sessionEvent(writer, LONG_SESSION_ID, at, update, {
        sessionUpdate: 'tool_call',
        toolCallId: callId,
        title: 'workflow',
        rawInput: { name: WORKFLOW_NAME, background: true },
        _meta: { 'x.ai/tool': { ...SPAWN_TOOL, name: 'workflow', label: 'workflow' } },
      });
      sessionEvent(writer, LONG_SESSION_ID, at + 60, update, {
        sessionUpdate: 'tool_call_update',
        toolCallId: callId,
        status: 'completed',
        content: [{ type: 'content', content: { type: 'text', text: 'Workflow started in the background.' } }],
      });
      status(at + 65, 'active', 1);
      carried = { spawn: at + 70, finish: spawn(first, at + 70) };
      return at + 400;
    },
    finish: (turnEnd) => {
      const back = Math.max(carried!.finish ?? 0, turnEnd + 20_000);
      finished(first, carried!.spawn, back);
      status(back + 20, 'active', 5);
      const runs = [second, third].map((child, i) => {
        const at = back + 40 + i * 5;
        return { child, at, finish: spawn(child, at) ?? at };
      });
      for (const run of [...runs].sort((a, b) => a.finish - b.finish)) finished(run.child, run.at, run.finish);
      const stop = Math.max(...runs.map((run) => run.finish)) + 30;
      status(stop, 'complete', 9);
      return stop;
    },
  };
}

/** The long session, its subagents, and the live session registered under `pid`. */
function writeAgentWork(home: string, random: Random, now: number, pid: number): void {
  const { agentHome } = fixturePaths(home);
  const model = MAIN_MODEL;
  const longDir = join(agentHome, 'sessions', encodeURIComponent(LONG_SESSION_CWD), LONG_SESSION_ID);
  mkdirSync(longDir, { recursive: true });
  const writer = newWriter();
  const kids: ChildRegistry = new Map();
  const created = now - 26 * HOUR_MS;
  let at = created;
  const workflow = backgroundWorkflow(writer, kids);
  let wokenAt: number | null = null;
  for (let n = 0; n < LONG_TURNS; n += 1) {
    // A background child still out: the next turn starts before it returns and waits for it.
    let due = 0;
    for (const item of writer.pending) due = Math.max(due, item.at);
    const typedStart =
      due > at ? at + Math.min(1_000, Math.floor((due - at) / 2)) : at + int(random, 60_000, 25 * 60_000);
    // The woken turn starts right after the workflow stops; the draw above still runs, so later turns stay as they were.
    const start = wokenAt ?? typedStart;
    const tools = int(random, 0, 5);
    at = writeTurn(
      writer,
      LONG_SESSION_ID,
      random,
      {
        start,
        prompt: PROMPTS[n % PROMPTS.length]!,
        promptIndex: n,
        model: n >= 30 ? 'Qwen3-8B-4bit' : model,
        tools: n === 6 ? 0 : n === 11 ? Math.max(2, tools) : tools,
        failTool: n % 7 === 3,
        plan: n % 9 === 0,
        children: TURN_CHILDREN.get(n) ?? [],
        open: false,
        cancelled: n === 41,
        perf: 'measured',
        ...(n === 6 ? { parallel: 3 } : {}),
        ...(n === 8 ? { retryAt: 100 } : {}),
        ...(n === 11 ? { noEndTool: true } : {}),
        ...(n === 19 ? { untimed: true } : {}),
        ...(due > at ? { holdUntil: due + 1_500 } : {}),
        ...(n === WORKFLOW_TURN ? { background: workflow.start } : {}),
        ...(wokenAt !== null ? { wake: `workflow-completed-${WORKFLOW_RUN}-9` } : {}),
      },
      kids,
    );
    wokenAt = n === WORKFLOW_TURN ? workflow.finish(at) + 66 : null;
    if (n === 29) {
      sessionEvent(writer, LONG_SESSION_ID, at + 1_000, '_x.ai/session/update', {
        sessionUpdate: 'model_changed',
        model_id: 'Qwen3-8B-4bit',
      });
    }
  }
  writer.untimed = false;
  flushPending(writer, Number.POSITIVE_INFINITY);
  writeFileSync(join(longDir, 'updates.jsonl'), `${writer.lines.join('\n')}\n`);
  writeSessionSummary(
    longDir,
    LONG_SESSION_ID,
    LONG_SESSION_CWD,
    'Port the planner to three modules',
    model,
    created,
    at,
    {
      num_messages: 96,
      num_chat_messages: 96,
      git_root_dir: `${LONG_SESSION_CWD}/`,
      git_remotes: ['git@example.com:dev/proj.git', 'git@example.com:fork/proj.git'],
      head_commit: '3f2a91c0d6b54e1aa2c7d9e8f0b1c2d3e4f5a6b7',
      head_branch: 'planner-split',
      agent_name: 'grok-build-plan',
      reasoning_effort: 'high',
      last_turn_summary:
        'Split the planner into three modules, moved the tests next to them, and checked that the public API did not change. Two flaky cache tests were fixed by dropping the cached body on reconnect.',
    },
  );
  writeChildren(home, longDir, LONG_SESSION_ID, LONG_SESSION_CWD, kids);

  const liveCwd = '/Users/dev/api';
  const liveDir = join(agentHome, 'sessions', encodeURIComponent(liveCwd), LIVE_SESSION_ID);
  mkdirSync(liveDir, { recursive: true });
  const live = newWriter();
  const liveKids: ChildRegistry = new Map();
  const liveStart = now - 40 * 60_000;
  let liveAt = liveStart;
  for (let n = 0; n < 5; n += 1) {
    liveAt = writeTurn(live, LIVE_SESSION_ID, random, {
      start: liveAt + int(random, 60_000, 4 * 60_000),
      prompt: PROMPTS[(n + 2) % PROMPTS.length]!,
      promptIndex: n,
      model,
      tools: int(random, 1, 4),
      failTool: n === 2,
      plan: n === 0,
      children: [],
      open: false,
      cancelled: false,
      perf: 'first-call',
      ...(n === 3 ? { deniedNote: { command: 'npm install left-pad', note: 'use pnpm, not npm' } } : {}),
      ...(n === 0
        ? {
            hookDenied: {
              command: 'rm -rf build',
              hook: 'global/no-rm:pre_tool_use[0].hooks[0]',
              reason: 'deleting build output is not allowed here',
            },
          }
        : {}),
      ...(n === 2 ? { hookNote: '\u21a9 Stop blocked by hook `global/tests-green`, continuing: 2 tests fail' } : {}),
      stopHookFails: true,
      ...(n === 0 ? { sessionStartFails: true as const } : {}),
      ...(n === 0
        ? {
            asked: {
              questions: [
                {
                  question: 'Which layout should the API docs use?',
                  options: [
                    {
                      label: 'Sidebar layout',
                      description: 'Endpoints on the left.',
                      preview:
                        '┌──────────┬──────────────┐\n│ /users   │ GET /users   │\n│ /orders  │              │\n└──────────┴──────────────┘',
                    },
                    {
                      label: 'One page',
                      description: 'Every endpoint on one long page.',
                      preview:
                        '┌─────────────────────────┐\n│ GET /users              │\n│ GET /orders             │\n└─────────────────────────┘',
                    },
                  ],
                },
              ],
              result:
                'The user wants to clarify these questions.\n' +
                '    This means they may have additional information, context or questions for you.\n' +
                '    Take their response into account and then reformulate the questions if appropriate.\n' +
                '    Start by asking them what they would like to clarify.\n\n' +
                '    Questions asked:\n' +
                '- "Which layout should the API docs use?"\n  Answer: Sidebar layout',
            },
          }
        : {}),
      ...(n === 2 ? { steer: 'also update the changelog' } : {}),
      ...(n === 1 ? { pictures: true as const, pictureReads: true as const } : {}),
      ...(n === 3
        ? {
            recap:
              'We split the upload client into three files and its tests pass; next, add retries and update the docs.',
          }
        : {}),
      ...(n === 4
        ? {
            asked: {
              questions: [
                {
                  question: 'Which database should the cart use?',
                  options: [
                    { label: 'Postgres (Recommended)', description: 'Relational. Already used by the orders service.' },
                    { label: 'Redis', description: 'In memory. Fast, but the cart is lost on restart.' },
                  ],
                },
                {
                  question: 'Which checks should run before a merge?',
                  options: [
                    { label: 'Unit tests', description: 'Fast. Under a minute.' },
                    { label: 'Type check', description: 'tsc over all packages.' },
                    { label: 'Lint', description: '' },
                  ],
                  multi: true,
                },
              ],
              result:
                'User has answered your questions: "Which database should the cart use?"="Postgres (Recommended)", ' +
                '"Which checks should run before a merge?"="Unit tests, Lint" user notes: also run the e2e smoke test. ' +
                "You can now continue with the user's answers in mind.",
            },
          }
        : {}),
      ...(n === 0 ? { mode: 'plan' as const } : n === 1 ? { mode: 'default' as const } : {}),
      context: 18_000 + n * 9_000,
    });
  }
  writeTurn(
    live,
    LIVE_SESSION_ID,
    random,
    {
      start: now - 60_000,
      prompt: 'Add retries to the upload client and run its tests.',
      promptIndex: 5,
      model,
      tools: 1,
      failTool: false,
      plan: true,
      children: LIVE_CHILDREN,
      open: true,
      cancelled: false,
      perf: 'first-call',
      context: 61_000,
    },
    liveKids,
  );
  flushPending(live, Number.POSITIVE_INFINITY);
  writeFileSync(join(liveDir, 'updates.jsonl'), `${live.lines.join('\n')}\n`);
  writeSessionSummary(
    liveDir,
    LIVE_SESSION_ID,
    liveCwd,
    'Add retries to the upload client',
    model,
    liveStart,
    now - 5_000,
    {
      num_messages: 11,
      num_chat_messages: 11,
      git_root_dir: `${liveCwd}/`,
      head_branch: 'upload-retries',
      head_commit: '9b8a7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b',
    },
  );
  writeChildren(home, liveDir, LIVE_SESSION_ID, liveCwd, liveKids);
  writeActiveSessions(home, pid);
}

/** grok's registry of running sessions: the live session, held by `pid` (this process). */
function writeActiveSessions(home: string, pid: number): void {
  const { agentHome } = fixturePaths(home);
  const path = join(agentHome, 'active_sessions.json');
  assertInsideHome(home, path);
  writeJson(path, [{ session_id: LIVE_SESSION_ID, pid }]);
}

/** One state per agent: Claude Code current, Codex on an old command, Grok with a broken block. */
function writeCodingAgents(home: string): void {
  mkdirSync(join(home, '.claude'), { recursive: true });
  writeFileSync(join(home, '.claude', 'CLAUDE.md'), `# Personal notes\n\n${managedBlock(FIXTURE_COMMAND)}\n`);
  mkdirSync(join(home, '.codex'), { recursive: true });
  writeFileSync(join(home, '.codex', 'AGENTS.md'), `${managedBlock(OLD_COMMAND)}\n`);
  mkdirSync(join(home, '.grok'), { recursive: true });
  const broken = managedBlock(FIXTURE_COMMAND).split('\n').slice(0, -1).join('\n');
  writeFileSync(join(home, '.grok', 'AGENTS.md'), `# Team rules\n\n${broken}\n`);
}

/**
 * The first build of a catalog model (Qwen3.8-27B UD-Q4_K_XL) installed by the app, from before the build named its
 * tokenizer source: it reads as installed with an update, with no network.
 */
export const CATALOG_INSTALL = {
  repo: 'unsloth/Qwen3.8-27B-GGUF',
  slug: 'qwen3.8-27b-gguf',
  build: 'UD-Q4_K_XL',
  file: 'Qwen3.8-27B-UD-Q4_K_XL.gguf',
  sizeGb: 16.4,
} as const;

function writeCatalogInstall(home: string, now: number): void {
  const dir = join(fixturePaths(home).modelsDir, CATALOG_INSTALL.slug);
  mkdirSync(dir, { recursive: true });
  writeJson(join(dir, 'config.json'), { model_type: 'qwen3_5', max_position_embeddings: 262144 });
  const weights = join(dir, CATALOG_INSTALL.file);
  writeFileSync(weights, '');
  truncateSync(weights, Math.round(CATALOG_INSTALL.sizeGb * GIB));
  writeJson(join(dir, '.mlx-download-complete.json'), {
    repo: CATALOG_INSTALL.repo,
    revision: '5d1c0e2a9b7f4c3d2e1f0a9b8c7d6e5f4a3b2c1d',
    completedAt: new Date(now - 9 * DAY_MS).toISOString(),
    files: ['config.json', CATALOG_INSTALL.file],
    scope: 'full',
  });
}

/**
 * The second build of the same catalog model (Qwen3.8-27B UD-Q4_K_M) in its own folder, installed by the app at the
 * build's current tokenizer source: it reads as installed with no update, so the card's switch marks two builds.
 */
export const CATALOG_SECOND_BUILD = {
  repo: 'unsloth/Qwen3.8-27B-GGUF',
  slug: 'qwen3.8-27b-gguf-ud-q4_k_m',
  build: 'UD-Q4_K_M',
  file: 'Qwen3.8-27B-UD-Q4_K_M.gguf',
  sizeGb: 15.4,
  assetsRepo: 'Qwen/Qwen3.8-27B',
} as const;

function writeCatalogSecondBuild(home: string, now: number): void {
  const dir = join(fixturePaths(home).modelsDir, CATALOG_SECOND_BUILD.slug);
  mkdirSync(dir, { recursive: true });
  writeJson(join(dir, 'config.json'), { model_type: 'qwen3_5', max_position_embeddings: 262144 });
  const weights = join(dir, CATALOG_SECOND_BUILD.file);
  writeFileSync(weights, '');
  truncateSync(weights, Math.round(CATALOG_SECOND_BUILD.sizeGb * GIB));
  writeJson(join(dir, '.mlx-download-complete.json'), {
    repo: CATALOG_SECOND_BUILD.repo,
    revision: '5d1c0e2a9b7f4c3d2e1f0a9b8c7d6e5f4a3b2c1d',
    completedAt: new Date(now - 2 * DAY_MS).toISOString(),
    files: ['config.json', CATALOG_SECOND_BUILD.file],
    scope: 'full',
    assetsRepo: CATALOG_SECOND_BUILD.assetsRepo,
    assetsRevision: '8e7d6c5b4a39281706f5e4d3c2b1a0f9e8d7c6b5',
  });
}

/**
 * A catalog slug held by a leftover the app did not create (one companion file, no config.json): the card shows
 * "Needs cleanup" with Clean up & update, which sends the folder to the Trash.
 */
export const CATALOG_BLOCKED = {
  slug: 'inkling-2-mini-gguf',
  file: 'imatrix_unsloth.gguf_file',
  sizeBytes: 192_223_904,
} as const;

function writeCatalogBlocked(home: string): void {
  const dir = join(fixturePaths(home).modelsDir, CATALOG_BLOCKED.slug);
  mkdirSync(dir, { recursive: true });
  const file = join(dir, CATALOG_BLOCKED.file);
  writeFileSync(file, '');
  truncateSync(file, CATALOG_BLOCKED.sizeBytes);
}

/**
 * A catalog slug (Qwen3.8-Flash-Next) that is a link the user made to a folder of model files: the first of the four
 * shards, so no model is there to load. The card shows "Needs cleanup" with Clean up & update, which removes only the
 * link. The folder stays inside the fixture home.
 */
export const CATALOG_LINK = {
  slug: 'qwen3.8-flash-next-gguf',
  target: 'external/Qwen3.8-Flash-Next-GGUF',
  shard: 'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf',
  shardBytes: 2 * MIB,
} as const;

function writeCatalogLink(home: string): void {
  const target = join(home, CATALOG_LINK.target);
  const shard = join(target, CATALOG_LINK.shard);
  mkdirSync(dirname(shard), { recursive: true });
  writeFileSync(shard, '');
  truncateSync(shard, CATALOG_LINK.shardBytes);
  const link = join(fixturePaths(home).modelsDir, CATALOG_LINK.slug);
  rmSync(link, { force: true });
  symlinkSync(realpathSync(target), link);
}

/**
 * A catalog slug holding a Clairic GGUF folder that the app did not create (weights, the two head files and a README,
 * no marker): the card shows "Needs update" with Update. The files are small, so a plan against Hugging Face refuses
 * the GGUF for its size; the fixture is for the idle card.
 */
export const CATALOG_UPDATE = {
  slug: 'clairic-flash-gguf-ud-q6_k',
  weights: 'Clairic-Flash-UD-Q6_K.gguf',
  weightsBytes: 4 * MIB,
  head: 'clair_head.safetensors',
  headBytes: MIB,
} as const;

function writeCatalogUpdate(home: string): void {
  const dir = join(fixturePaths(home).modelsDir, CATALOG_UPDATE.slug);
  mkdirSync(dir, { recursive: true });
  for (const [name, bytes] of [
    [CATALOG_UPDATE.weights, CATALOG_UPDATE.weightsBytes],
    [CATALOG_UPDATE.head, CATALOG_UPDATE.headBytes],
  ] as const) {
    const file = join(dir, name);
    writeFileSync(file, '');
    truncateSync(file, bytes);
  }
  writeJson(join(dir, 'clair_head_config.json'), {});
  writeFileSync(join(dir, 'README.md'), '# Clairic Flash\n\nCopied from another Mac.\n');
}

/**
 * A catalog model (Clairic (27B)) that Locate made from a folder on another disk: the app's folder links to the weight
 * files in {@link CATALOG_LOCATED.source} and holds its own copies of the small files. The card reads as installed with
 * the folder it uses, and Local models shows the Linked badge. The links stay inside the fixture home.
 */
export const CATALOG_LOCATED = {
  repo: 'Brooooooklyn/Clairic-GGUF',
  slug: 'clairic-gguf-ud-q6_k',
  /** Under the fixture home: the folder the harness's Locate dialog answers with. */
  picked: 'lmstudio/models',
  source: 'lmstudio/models/Brooooooklyn/Clairic-GGUF',
  weights: ['Clairic-UD-Q6_K.gguf', 'mmproj-BF16.gguf', 'clair_head.safetensors'],
  weightsBytes: [22 * GIB, 876 * MIB, 24 * MIB],
  small: ['config.json', 'clair_head_config.json', 'preprocessor_config.json'],
  assetsRepo: 'Cloudflare/clairic',
} as const;

function writeCatalogLocated(home: string, now: number): void {
  const source = join(home, CATALOG_LOCATED.source);
  mkdirSync(source, { recursive: true });
  const dir = join(fixturePaths(home).modelsDir, CATALOG_LOCATED.slug);
  mkdirSync(dir, { recursive: true });
  CATALOG_LOCATED.weights.forEach((name, index) => {
    const file = join(source, name);
    writeFileSync(file, '');
    truncateSync(file, CATALOG_LOCATED.weightsBytes[index]!);
    const link = join(dir, name);
    rmSync(link, { force: true });
    symlinkSync(realpathSync(file), link);
  });
  for (const name of CATALOG_LOCATED.small) {
    const value = name === 'config.json' ? { model_type: 'qwen3_5', max_position_embeddings: 262144 } : {};
    writeJson(join(source, name), value);
    writeJson(join(dir, name), value);
  }
  writeJson(join(dir, '.mlx-download-complete.json'), {
    repo: CATALOG_LOCATED.repo,
    revision: '3f0b1c2d4e5f60718293a4b5c6d7e8f901234567',
    completedAt: new Date(now - 4 * DAY_MS).toISOString(),
    files: [...CATALOG_LOCATED.small, ...CATALOG_LOCATED.weights].sort(),
    scope: 'full',
    assetsRepo: CATALOG_LOCATED.assetsRepo,
    assetsRevision: '0a1b2c3d4e5f60718293a4b5c6d7e8f9a0b1c2d3',
    located: { from: realpathSync(source), mode: 'linked' },
  });
}

export interface FixtureSummary {
  traces: number;
  sessions: number;
  live: LiveProcess;
}

/**
 * Write the whole fixture into `home` (created when missing; safe on an empty dir). The live file and the supervisor
 * file name this process, so they read as alive for as long as it runs.
 */
export function writeFixtureHome(home: string, options: FixtureOptions = {}): FixtureSummary {
  const now = options.now ?? Date.now();
  const random = mulberry32(options.seed ?? DEFAULT_SEED);
  if (!disposable(home)) throw new Error(`${home} holds files that are not a dev fixture; pick an empty --home`);
  assertFixtureTree(home);
  mkdirSync(home, { recursive: true });
  writeFileSync(join(home, FIXTURE_MARKER), 'mlx-node dev fixture\n');
  const live: LiveProcess = { pid: process.pid, startedAt: now - 6 * HOUR_MS, engineStates: options.engineStates };
  const seed = options.seed ?? DEFAULT_SEED;
  writeModels(home, random);
  const traces = writeTraces(home, random, now, seed);
  writeRuntime(home, random, now, live);
  writeLiveFile(home, live, now);
  writeSupervisorFile(home, process.pid, process.pid, now);
  writeColdCache(home, random, now);
  writePrefixCache(home, seed, now);
  const sessions = writeSessions(home, random, now);
  writeAgentWork(home, random, now, process.pid);
  writeCatalogInstall(home, now);
  writeCatalogSecondBuild(home, now);
  writeCatalogBlocked(home);
  writeCatalogLink(home);
  writeCatalogUpdate(home);
  writeCatalogLocated(home, now);
  writeCodingAgents(home);
  return { traces, sessions, live };
}

/**
 * Rewrite the runtime folder of an existing fixture home for `live`: the series, the live file and the supervisor file
 * all name this pid and start, ending at `now`. The runtime ingest drops the rows of the files removed here.
 */
export function refreshRuntime(home: string, live: LiveProcess, now: number = Date.now(), seed = DEFAULT_SEED): void {
  assertFixtureTree(home);
  const { runtimeDir } = fixturePaths(home);
  let names: string[];
  try {
    names = readdirSync(runtimeDir);
  } catch {
    names = [];
  }
  for (const name of names) {
    if (!name.endsWith('.jsonl') && !name.startsWith('live-')) continue;
    const path = join(runtimeDir, name);
    assertInsideHome(home, path);
    rmSync(path, { force: true });
  }
  writeRuntime(home, mulberry32(seed), now, live);
  writeLiveFile(home, live, now);
  writeSupervisorFile(home, live.pid, live.pid, now);
  writeActiveSessions(home, live.pid);
}

/** `--home <dir>` and `--fresh`, parsed by hand. */
export function fixtureArgs(
  argv: readonly string[],
  fallbackHome: string,
): { home: string; fresh: boolean; port: number } {
  let home = fallbackHome;
  let fresh = false;
  let port = 5179;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--fresh') fresh = true;
    else if (arg === '--home' && argv[i + 1] !== undefined) home = resolve(argv[(i += 1)]!);
    else if (arg === '--port' && argv[i + 1] !== undefined) {
      const value = Number(argv[(i += 1)]);
      if (Number.isInteger(value) && value > 0 && value < 65536) port = value;
    }
  }
  assertFixtureHome(home);
  return { home, fresh, port };
}

function contains(parent: string, child: string): boolean {
  const path = relative(parent, child);
  return path === '' || (!isAbsolute(path) && path !== '..' && !path.startsWith(`..${sep}`));
}

function isSymbolicLink(path: string): boolean {
  try {
    return lstatSync(path).isSymbolicLink();
  } catch {
    return false;
  }
}

/**
 * `path` with every symbolic link resolved: the real path of its nearest existing ancestor plus the missing tail.
 * Throws on a broken link, since a write through it would create the file wherever the link points.
 */
function canonical(path: string): string {
  let head = resolve(path);
  const tail: string[] = [];
  for (;;) {
    try {
      return join(realpathSync(head), ...tail);
    } catch {
      if (isSymbolicLink(head)) throw new Error(`refusing ${path}: ${head} is a broken symbolic link`);
    }
    const parent = dirname(head);
    if (parent === head) return resolve(path);
    tail.unshift(basename(head));
    head = parent;
  }
}

/** Throws for the user's home, the real `~/.mlx-node`, anything inside `~/.mlx-node`, and every ancestor of them. */
export function assertFixtureHome(home: string, userHome: string = homedir()): void {
  const target = resolve(home);
  const realHome = join(userHome, '.mlx-node');
  const canonicalTarget = canonical(target);
  const canonicalUser = canonical(userHome);
  const canonicalReal = canonical(realHome);
  if (
    contains(target, userHome) ||
    contains(realHome, target) ||
    contains(canonicalTarget, canonicalUser) ||
    contains(canonicalReal, canonicalTarget)
  ) {
    throw new Error(`refusing fixture home ${target}: it is or holds ${userHome} or ${realHome}`);
  }
}

function assertInsideHome(home: string, path: string): void {
  const root = canonical(home);
  const target = canonical(path);
  if (!contains(root, target)) throw new Error(`refusing to write ${path}: it resolves to ${target}, outside ${root}`);
}

/**
 * Throws when anything in the existing tree under `home` would carry a write outside its real path: a symbolic link
 * that leaves it or is broken, or a file with a second hard link (truncating it truncates the other name too).
 */
export function assertFixtureTree(home: string): void {
  if (!existsSync(home)) {
    assertInsideHome(dirname(resolve(home)), home);
    return;
  }
  const root = realpathSync(home);
  const pending = [root];
  while (pending.length > 0) {
    const dir = pending.pop()!;
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isSymbolicLink()) {
        let target: string;
        try {
          target = realpathSync(path);
        } catch {
          throw new Error(`refusing fixture home ${home}: ${path} is a broken symbolic link`);
        }
        if (!contains(root, target)) {
          throw new Error(`refusing fixture home ${home}: ${path} links outside it to ${target}`);
        }
      } else if (entry.isDirectory()) {
        pending.push(path);
      } else if (lstatSync(path).nlink > 1) {
        throw new Error(`refusing fixture home ${home}: ${path} has another hard link`);
      }
    }
  }
}

function disposable(home: string): boolean {
  return !existsSync(home) || readdirSync(home).length === 0 || existsSync(join(home, FIXTURE_MARKER));
}

/** The default fixture home: `packages/dashboard/.dev-home` (gitignored). */
export const DEFAULT_HOME = join(import.meta.dirname, '../.dev-home');

/** A home is complete when the generator finished: it writes the coding-agent files last. */
export function fixtureExists(home: string): boolean {
  const traces = join(home, 'metrics', 'traces');
  return (
    existsSync(join(home, FIXTURE_MARKER)) &&
    existsSync(join(home, '.codex', 'AGENTS.md')) &&
    existsSync(traces) &&
    readdirSync(traces).length > 0
  );
}

/** Deletes `home` only when it is absent, empty, or carries the fixture marker. */
export function resetHome(home: string, userHome: string = homedir()): void {
  assertFixtureHome(home, userHome);
  if (!disposable(home)) throw new Error(`refusing to delete ${home}: it is not a dev fixture home`);
  rmSync(home, { recursive: true, force: true });
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { home, fresh } = fixtureArgs(process.argv.slice(2), DEFAULT_HOME);
  if (fresh) resetHome(home);
  const summary = writeFixtureHome(home);
  process.stdout.write(`fixture home ${home}: ${summary.traces} turns, ${summary.sessions} cloned sessions\n`);
}
