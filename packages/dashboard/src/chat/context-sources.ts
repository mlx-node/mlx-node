/**
 * Cold sources of the Context panel beside the context record: the count the newest stored turn end carries, the
 * engine's own count of a conversation's newest turn, found in the trace rows and accepted only when it checks itself,
 * and the agent's compaction threshold from the session's `signals.json`, else its default when nothing on disk can
 * override it.
 */

import type { Stats } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';

import type { ContextKinds, MessageLabel, WireMessage } from '../agent-sessions/context-parts.js';
import type { TranscriptEntry, TurnMetric } from '../agent-sessions/types.js';
import { recordMatches } from './context-record.js';

/** The engine's split of one prompt by kind; the eight sum to the prompt. */
export interface PromptKinds {
  system: number;
  tools: number;
  user: number;
  thinking: number;
  text: number;
  toolCalls: number;
  toolResults: number;
  images: number;
}

/** One engine call of a model, as the trace rows keep it. */
export interface TraceCall {
  traceId: string;
  ts: number;
  promptTokens: number;
  outputTokens: number;
  /** Null on rows that do not tell it. */
  reasoningTokens: number | null;
  /** Null when the engine did not count the render (a family without the count, or a row before it). */
  promptParts: PromptKinds | null;
  toolCount: number | null;
  /** The agent session the request named; null on rows that predate it or named none. */
  clientSession: string | null;
  clientCall: string | null;
  /** The agent's turn index the request named; one turn's calls share it. */
  clientTurn: number | null;
}

/** What the rows of a turn are looked up by: its model and a time window around it. */
export interface TurnQuery {
  model: string;
  from: number;
  to: number;
}

/** The newest turn of a conversation as its stored end tells it. */
export interface TurnFacts {
  promptId: string;
  model: string;
  query: TurnQuery;
  inputTokens: number;
  outputTokens: number;
  modelCalls: number | null;
}

/** Stop reasons after which the last model call is the turn's own final answer. */
const ANSWER_ENDS: ReadonlySet<string> = new Set(['end_turn', 'max_tokens', 'refusal']);
const BEFORE_MS = 1_000;
const AFTER_MS = 3_000;

/**
 * The newest turn when its end is stored and it ended on the model's answer; null otherwise. The window starts at the
 * first entry after the turn before it.
 */
export function newestTurn(entries: readonly TranscriptEntry[], turns: readonly TurnMetric[]): TurnFacts | null {
  const metric = turns.at(-1);
  if (metric === undefined || metric.copied === true || metric.model === null || metric.promptId === '') return null;
  let end = -1;
  for (let i = entries.length - 1; i >= 0; i--) {
    if (entries[i]!.kind === 'turn-end') {
      end = i;
      break;
    }
  }
  if (end === -1) return null;
  const last = entries[end]!;
  if (last.kind !== 'turn-end' || !ANSWER_ENDS.has(last.stopReason) || last.agentStopped === true) return null;
  let first = 0;
  for (let i = end - 1; i >= 0; i--) {
    if (entries[i]!.kind === 'turn-end') {
      first = i + 1;
      break;
    }
  }
  const start = first < end ? entries[first]!.ts : metric.ts - (metric.elapsedMs ?? 0);
  return {
    promptId: metric.promptId,
    model: metric.model,
    query: { model: metric.model, from: Math.min(start, metric.ts) - BEFORE_MS, to: metric.ts + AFTER_MS },
    inputTokens: metric.inputTokens,
    outputTokens: metric.outputTokens,
    modelCalls: metric.modelCalls,
  };
}

/**
 * The count the newest stored turn end carries (`endUsed`, mlx-agent v0.3.9+) when it still is the conversation's: that
 * turn ended on the model's answer ({@link newestTurn}), on the conversation's model (case aside), and no prompt,
 * answer step or finished compaction came after its end. Null otherwise.
 */
export function endCount(
  endUsed: number | null,
  entries: readonly TranscriptEntry[],
  turns: readonly TurnMetric[],
  modelId: string,
): number | null {
  const turn = newestTurn(entries, turns);
  if (
    endUsed === null ||
    endUsed === 0 ||
    turn === null ||
    (turn.modelCalls ?? 0) <= 0 ||
    turn.model.toLowerCase() !== modelId.toLowerCase()
  ) {
    return null;
  }
  const probe = { v: 1 as const, promptId: turn.promptId, used: endUsed, model: modelId, at: 0, parts: null };
  return recordMatches(probe, entries, turns, modelId) ? endUsed : null;
}

/** The summary size the newest finished compaction stored (mlx-agent v0.3.9+); null when it gave none. */
export function compactedSummary(entries: readonly TranscriptEntry[]): number | null {
  for (let i = entries.length - 1; i >= 0; i--) {
    const entry = entries[i]!;
    if (entry.kind === 'compaction' && entry.outcome === 'done') return entry.summaryTokens ?? null;
  }
  return null;
}

/**
 * The context after the turn's final answer, its prompt plus its output, from the engine's own rows, taken only when
 * the rows are the turn's calls: as many as the turn made, with the same prompt and output sums. Rows that name the
 * session: its newest turn calls, all of one turn index (a call of the turn before, or of a turn a rewind removed, can
 * sit in the window). Rows that name none: those with
 * the turn's tool count, all of them.
 */
export function joinTurn(
  rows: readonly TraceCall[],
  sessionId: string,
  turn: TurnFacts,
  tools: number | null,
): number | null {
  const final = turnCall(rows, sessionId, turn, tools);
  return final === null ? null : final.promptTokens + final.outputTokens;
}

/** The turn's final call, by the rules of {@link joinTurn}; `tools` null: only rows that name the session. */
export function turnCall(
  rows: readonly TraceCall[],
  sessionId: string,
  turn: TurnFacts,
  tools: number | null,
): TraceCall | null {
  if (turn.modelCalls === null || turn.modelCalls <= 0) return null;
  const named = rows
    .filter((row) => row.clientSession === sessionId && row.clientCall === 'turn')
    .sort((a, b) => a.ts - b.ts);
  const own =
    named.length > 0
      ? named.slice(-turn.modelCalls)
      : tools === null
        ? []
        : rows.filter((row) => row.clientSession === null && row.toolCount === tools).sort((a, b) => a.ts - b.ts);
  if (own.length !== turn.modelCalls) return null;
  if (named.length > 0 && own.some((row) => row.clientTurn !== own[0]!.clientTurn)) return null;
  let prompt = 0;
  let output = 0;
  for (const row of own) {
    prompt += row.promptTokens;
    output += row.outputTokens;
  }
  if (prompt !== turn.inputTokens || output !== turn.outputTokens) return null;
  return own.at(-1)!;
}

/** One message of the engine's render: `n` holds its markup, thinking, tool calls and pictures. */
export interface SizedMessage {
  r: 's' | 'u' | 'a' | 't';
  n: number;
  th: number;
  tc: number;
  im: number;
}

/** The server's size file of a session's newest main turn call (`packages/server/src/context-sizes.ts`). */
export interface ContextSizes {
  traceId: string;
  promptTokens: number;
  outputTokens: number;
  tools: number;
  open: number;
  messages: SizedMessage[];
}

function whole(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function part(value: unknown): number | null {
  return value === undefined ? 0 : whole(value);
}

const ROLES: ReadonlySet<string> = new Set(['s', 'u', 'a', 't']);

/** The file's sizes; null when any field does not read or the sizes do not sum to the prompt. */
export function readContextSizes(text: string): ContextSizes | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  const f = parsed as Record<string, unknown>;
  const promptTokens = whole(f.promptTokens);
  const outputTokens = whole(f.outputTokens);
  const tools = whole(f.tools);
  const open = whole(f.open);
  if (f.v !== 1 || typeof f.traceId !== 'string' || f.traceId === '' || !Array.isArray(f.messages)) return null;
  if (promptTokens === null || outputTokens === null || tools === null || open === null) return null;
  let sum = tools + open;
  const messages: SizedMessage[] = [];
  for (const entry of f.messages as unknown[]) {
    if (typeof entry !== 'object' || entry === null) return null;
    const m = entry as Record<string, unknown>;
    const n = whole(m.n);
    const th = part(m.th);
    const tc = part(m.tc);
    const im = part(m.im);
    if (typeof m.r !== 'string' || !ROLES.has(m.r) || n === null || th === null || tc === null || im === null) {
      return null;
    }
    if (th + tc + im > n) return null;
    messages.push({ r: m.r as SizedMessage['r'], n, th, tc, im });
    sum += n;
  }
  return sum === promptTokens ? { traceId: f.traceId, promptTokens, outputTokens, tools, open, messages } : null;
}

/** The engine's exact parts laid over the history's labels. */
export interface ExactParts {
  used: number;
  system: number;
  tools: number;
  /** The tools the request sent; null on a row that does not tell it. */
  toolCount: number | null;
  files: { rules: number; skills: number; mcp: number };
  /** Null when no message is the compaction's summary. */
  summary: number | null;
  kinds: ContextKinds;
  /** A typed prompt was split between its words and the blocks it brought, by bytes. */
  bytesSplit: boolean;
}

/** The eight kinds the engine reports, as the size file's messages give them. */
function kindsOf(sizes: ContextSizes): PromptKinds {
  const k: PromptKinds = {
    system: 0,
    tools: sizes.tools,
    user: 0,
    thinking: 0,
    text: sizes.open,
    toolCalls: 0,
    toolResults: 0,
    images: 0,
  };
  for (const m of sizes.messages) {
    const rest = m.n - m.th - m.tc - m.im;
    k.thinking += m.th;
    k.toolCalls += m.tc;
    k.images += m.im;
    if (m.r === 's') k.system += rest;
    else if (m.r === 'u') k.user += rest;
    else if (m.r === 'a') k.text += rest;
    else k.toolResults += rest;
  }
  return k;
}

function samePrompt(a: PromptKinds, b: PromptKinds): boolean {
  return (
    a.system === b.system &&
    a.tools === b.tools &&
    a.user === b.user &&
    a.thinking === b.thinking &&
    a.text === b.text &&
    a.toolCalls === b.toolCalls &&
    a.toolResults === b.toolResults &&
    a.images === b.images
  );
}

/**
 * The context after `call`, its prompt plus its output, by kind, exact: the engine sized each message of the prompt
 * (`sizes`, the same call) and the history names what each message is (`wire`, the request's messages and then the
 * call's answer). Null when the file is another call's, the row's kinds disagree with the file, the history's messages
 * do not line up one to one with the engine's, or the answer's thinking is not told. A typed prompt's own words and
 * the blocks it brought along share its message's size in proportion to their bytes.
 */
export function exactParts(
  call: TraceCall,
  sizes: ContextSizes,
  wire: readonly WireMessage[] | null,
): ExactParts | null {
  if (wire === null || call.promptParts === null || call.reasoningTokens === null) return null;
  if (sizes.traceId !== call.traceId || sizes.promptTokens !== call.promptTokens) return null;
  if (sizes.outputTokens !== call.outputTokens || call.reasoningTokens > call.outputTokens) return null;
  if (!samePrompt(kindsOf(sizes), call.promptParts)) return null;
  const sent = wire.at(-1)?.role === 'a' ? wire.slice(0, -1) : wire;
  if (sent.length !== sizes.messages.length) return null;
  const out: ExactParts = {
    used: call.promptTokens + call.outputTokens,
    system: 0,
    tools: sizes.tools,
    toolCount: call.toolCount,
    files: { rules: 0, skills: 0, mcp: 0 },
    summary: null,
    kinds: {
      user: 0,
      attachments: 0,
      pictures: 0,
      replies: sizes.open + call.outputTokens - call.reasoningTokens,
      thinking: call.reasoningTokens,
      toolCalls: 0,
      toolResults: 0,
      background: 0,
    },
    bytesSplit: false,
  };
  for (let i = 0; i < sent.length; i++) {
    const want = sent[i]!;
    const m = sizes.messages[i]!;
    if (want.role !== m.r) return null;
    const rest = m.n - m.th - m.tc - m.im;
    out.kinds.thinking += m.th;
    out.kinds.toolCalls += m.tc;
    out.kinds.pictures += m.im;
    if (want.role === 's') out.system += rest;
    else if (want.role === 'a') out.kinds.replies += rest;
    else if (want.role === 't') out.kinds.toolResults += rest;
    else addLabelled(out, want.label, rest, want.bytes, want.attached);
  }
  return out;
}

function addLabelled(out: ExactParts, label: MessageLabel, n: number, bytes: number, attached: number): void {
  switch (label) {
    case 'rules':
    case 'skills':
    case 'mcp':
      out.files[label] += n;
      break;
    case 'summary':
      out.summary = (out.summary ?? 0) + n;
      break;
    case 'background':
      out.kinds.background += n;
      break;
    case 'typed': {
      const brought = bytes > 0 ? Math.round((n * attached) / bytes) : 0;
      out.kinds.attachments += brought;
      out.kinds.user += n - brought;
      if (brought > 0 && brought < n) out.bytesSplit = true;
      break;
    }
  }
}

/** The agent's default when no source sets the threshold. */
export const DEFAULT_THRESHOLD = 85;
/** The session's signals file and its key for the threshold the agent resolved (mlx-agent v0.3.9+). */
const SIGNALS_FILE = 'signals.json';
const SIGNALS_KEY = 'autoCompactThresholdPercent';
const SIGNALS_MAX_BYTES = 1024 * 1024;
const THRESHOLD_ENV = 'GROK_AUTO_COMPACT_THRESHOLD_PERCENT';
const THRESHOLD_KEY = 'auto_compact_threshold_percent';
/** The agent's inline config overlay: it can carry the threshold too. */
const OVERLAY_ENV = 'GROK_CONFIG';
const SOURCE_MAX_BYTES = 4 * 1024 * 1024;
/** The agent home's files that can set the threshold. */
const HOME_FILES = ['config.toml', 'managed_config.toml', 'requirements.toml', 'models_cache.json'];
/** The system layers the agent merges on a Unix host. */
const SYSTEM_DIR = '/etc/grok';
const SYSTEM_FILES = ['managed_config.toml', 'requirements.toml'];

function hasValue(value: unknown, depth: number): boolean {
  if (depth > 8 || typeof value !== 'object' || value === null) return false;
  if (Array.isArray(value)) return value.some((item) => hasValue(item, depth + 1));
  for (const [key, inner] of Object.entries(value)) {
    if (key === THRESHOLD_KEY && inner !== null) return true;
    if (hasValue(inner, depth + 1)) return true;
  }
  return false;
}

/** Whether a source file's text may set the threshold; a file that does not read may. */
function overrides(path: string, text: string): boolean {
  if (!path.endsWith('.json')) return text.includes(THRESHOLD_KEY);
  try {
    return hasValue(JSON.parse(text), 0);
  } catch {
    return true;
  }
}

interface SourceMemo {
  mtimeMs: number;
  size: number;
  sets: boolean;
}

/** The threshold a session's `signals.json` text names; null when it names none or does not read. */
export function signalsThreshold(text: string): number | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  const value = whole((parsed as Record<string, unknown>)[SIGNALS_KEY]);
  return value !== null && value <= 100 ? value : null;
}

async function readSignals(sessionDir: string): Promise<number | null> {
  try {
    const path = join(sessionDir, SIGNALS_FILE);
    const st = await stat(path);
    if (!st.isFile() || st.size > SIGNALS_MAX_BYTES) return null;
    return signalsThreshold(await readFile(path, 'utf8'));
  } catch {
    return null;
  }
}

/**
 * The agent's threshold where no record kept it: the one the agent resolved for the session at its last turn, from
 * the session's `signals.json`; for a session with none there (written before mlx-agent v0.3.9), its default, unless
 * the agent's environment, a file of its home or a system layer could set another one (then null: no line is drawn).
 */
export class ThresholdReader {
  private readonly memo = new Map<string, SourceMemo>();

  /** `systemDir` null: the host has no system layer (Windows). */
  constructor(private readonly systemDir: string | null = process.platform === 'win32' ? null : SYSTEM_DIR) {}

  /** `env`: what the agent process gets of it, never the app's own when the agent does not inherit it. */
  async read(
    home: string,
    env: Readonly<Record<string, string | undefined>>,
    sessionDir: string | null = null,
  ): Promise<number | null> {
    const resolved = sessionDir === null ? null : await readSignals(sessionDir);
    if (resolved !== null) return resolved;
    if (env[THRESHOLD_ENV] !== undefined || env[OVERLAY_ENV]?.includes(THRESHOLD_KEY) === true) return null;
    const system = this.systemDir;
    const paths = HOME_FILES.map((name) => join(home, name));
    if (system !== null) paths.push(...SYSTEM_FILES.map((name) => join(system, name)));
    const sets = await Promise.all(paths.map((path) => this.sets(path)));
    return sets.includes(true) ? null : DEFAULT_THRESHOLD;
  }

  private async sets(path: string): Promise<boolean> {
    let st: Stats;
    try {
      st = await stat(path);
    } catch (error) {
      return (error as NodeJS.ErrnoException).code !== 'ENOENT';
    }
    if (!st.isFile() || st.size > SOURCE_MAX_BYTES) return true;
    const kept = this.memo.get(path);
    if (kept !== undefined && kept.mtimeMs === st.mtimeMs && kept.size === st.size) return kept.sets;
    let sets: boolean;
    try {
      sets = overrides(path, await readFile(path, 'utf8'));
    } catch {
      sets = true;
    }
    this.memo.set(path, { mtimeMs: st.mtimeMs, size: st.size, sets });
    return sets;
  }
}
