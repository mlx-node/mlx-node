/**
 * `context/<id>.json`: the agent's count and split at the end of the conversation's last user turn. Numbers, ids and
 * the agent's fixed row labels only, never text; removed with the conversation.
 */

import { chmod, lstat, mkdir, readFile, unlink } from 'node:fs/promises';
import { join } from 'node:path';

import type { TranscriptEntry, TurnMetric } from '../agent-sessions/types.js';
import type { SessionInfoFacts } from './acp/messages.js';
import { writeFileAtomic } from './paths.js';
import { safeId } from './permission-log.js';
import type { ContextParts } from './types.js';

const RECORD_READ_MAX = 64 * 1024;
const MODEL_ID_MAX = 256;
const DETAIL_MAX = 32;

/** The agent's own rows (`TokenUsageCategory`), each with the noun its detail counts. */
const CATEGORY_NOUNS: ReadonlyMap<string, string> = new Map([
  ['Skills', 'skill'],
  ['Workflows', 'workflow'],
  ['MCP servers', 'server'],
  ['AGENTS.md', 'file'],
]);

export interface ContextCategory {
  label: string;
  tokens: number;
  /** `{n} {noun}`, as the agent writes it. */
  detail: string;
}

/** The agent's estimates from `_x.ai/session/info` (bytes / 4) and its compaction threshold in percent. */
export interface ContextRecordParts {
  system: number;
  toolCount: number;
  tools: number;
  threshold: number;
  categories: ContextCategory[];
}

export interface ContextRecord {
  v: 1;
  /** The prompt of the user's turn the count ends: the `prompt_id` of its `turn_completed`. */
  promptId: string;
  used: number;
  /** The conversation's model when it was written. */
  model: string;
  at: number;
  /** Null when the agent gave no split at that turn's end. */
  parts: ContextRecordParts | null;
}

function count(value: unknown): number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function digits(text: string): boolean {
  if (text === '') return false;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 0x30 || c > 0x39) return false;
  }
  return true;
}

/** `{n} {noun}` or `{n} {noun}s` for the row's own noun; anything else is no detail. */
function detailOf(label: string, detail: string): string {
  const noun = CATEGORY_NOUNS.get(label);
  const space = detail.indexOf(' ');
  if (noun === undefined || detail.length > DETAIL_MAX || space === -1) return '';
  const word = detail.slice(space + 1);
  return digits(detail.slice(0, space)) && (word === noun || word === `${noun}s`) ? detail : '';
}

function categoriesOf(rows: readonly { label: string; detail: string; tokens: number | null }[]): ContextCategory[] {
  const out: ContextCategory[] = [];
  for (const row of rows) {
    if (!CATEGORY_NOUNS.has(row.label) || row.tokens === null || out.some((c) => c.label === row.label)) continue;
    out.push({ label: row.label, tokens: row.tokens, detail: detailOf(row.label, row.detail) });
  }
  return out;
}

/** The split an answer of `_x.ai/session/info` gives: null unless it has every number and a window. */
export function recordParts(info: SessionInfoFacts | null): ContextRecordParts | null {
  if (
    info === null ||
    info.total === null ||
    info.total === 0 ||
    info.systemPromptTokens === null ||
    info.toolDefinitionsCount === null ||
    info.toolDefinitionsTokens === null ||
    info.autoCompactThresholdPercent === null
  ) {
    return null;
  }
  return {
    system: info.systemPromptTokens,
    toolCount: info.toolDefinitionsCount,
    tools: info.toolDefinitionsTokens,
    threshold: info.autoCompactThresholdPercent,
    categories: categoriesOf(info.usageCategories),
  };
}

/** The parts the agent itself gives; the rest come from its session folder. */
export type AgentParts = Pick<ContextParts, 'systemTokens' | 'toolCount' | 'toolTokens' | 'autoCompactPercent'>;

export function wireParts(parts: ContextRecordParts): AgentParts {
  return {
    systemTokens: parts.system,
    toolCount: parts.toolCount,
    toolTokens: parts.tools,
    autoCompactPercent: parts.threshold,
  };
}

function sameParts(a: ContextRecordParts | null, b: ContextRecordParts): boolean {
  return a !== null && JSON.stringify(a) === JSON.stringify(b);
}

/**
 * The count a `session/prompt` reply ends with, when it is that answer's own: the agent sets the turn's total and the
 * last call's prompt and output from the same model response, so they add up unless a later estimate moved the total.
 */
export function measuredReply(reply: {
  promptId?: string;
  totalTokens?: number;
  inputTokens?: number;
  outputTokens?: number;
}): { promptId: string; used: number } | null {
  const { promptId, totalTokens, inputTokens, outputTokens } = reply;
  if (promptId === undefined || !safeId(promptId)) return null;
  if (totalTokens === undefined || inputTokens === undefined || outputTokens === undefined || totalTokens === 0) {
    return null;
  }
  return totalTokens === inputTokens + outputTokens ? { promptId, used: totalTokens } : null;
}

/** Entries that reach the model: one after the newest turn end is a turn with no stored end (the agent died, a wake). */
const ANSWER_STEPS: ReadonlySet<TranscriptEntry['kind']> = new Set(['user', 'wake', 'assistant', 'thinking', 'tool']);

/**
 * The record still holds the conversation's count: its prompt ended the newest turn, the model is the same, and no
 * prompt, answer step or finished compaction came after that turn's end.
 */
export function recordMatches(
  record: ContextRecord,
  entries: readonly TranscriptEntry[],
  turns: readonly TurnMetric[],
  modelId: string,
): boolean {
  if (turns.at(-1)?.promptId !== record.promptId || record.model !== modelId) return false;
  for (let i = entries.length - 1; i >= 0; i--) {
    const entry = entries[i]!;
    if (entry.kind === 'turn-end') return true;
    if (ANSWER_STEPS.has(entry.kind) || (entry.kind === 'compaction' && entry.outcome === 'done')) return false;
  }
  return false;
}

function partsFromJson(value: unknown): ContextRecordParts | null | undefined {
  if (value === null) return null;
  if (typeof value !== 'object' || Array.isArray(value)) return undefined;
  const p = value as Record<string, unknown>;
  const system = count(p.system);
  const toolCount = count(p.toolCount);
  const tools = count(p.tools);
  const threshold = count(p.threshold);
  if (system === null || toolCount === null || tools === null || threshold === null || threshold > 100) {
    return undefined;
  }
  if (!Array.isArray(p.categories)) return undefined;
  const rows: { label: string; detail: string; tokens: number | null }[] = [];
  for (const row of p.categories) {
    if (typeof row !== 'object' || row === null) continue;
    const r = row as Record<string, unknown>;
    if (typeof r.label === 'string' && typeof r.detail === 'string') {
      rows.push({ label: r.label, detail: r.detail, tokens: count(r.tokens) });
    }
  }
  return { system, toolCount, tools, threshold, categories: categoriesOf(rows) };
}

/** The record a file's text holds; null when any field does not read. */
export function readContextRecord(text: string): ContextRecord | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  const r = parsed as Record<string, unknown>;
  const used = count(r.used);
  const at = count(r.at);
  const parts = partsFromJson(r.parts);
  if (r.v !== 1 || typeof r.promptId !== 'string' || !safeId(r.promptId) || used === null || used === 0) return null;
  if (typeof r.model !== 'string' || r.model === '' || r.model.length > MODEL_ID_MAX) return null;
  if (at === null || parts === undefined) return null;
  return { v: 1, promptId: r.promptId, used, model: r.model, at, parts };
}

/** One file per conversation; reads, writes and removes of one conversation run in the order they were asked for. */
export class ContextStore {
  readonly dir: string;
  private readonly chains = new Map<string, Promise<void>>();
  /** Conversations whose file was removed: a write queued after the delete must not make it again. */
  private readonly removed = new Set<string>();

  constructor(dir: string) {
    this.dir = dir;
  }

  private path(id: string): string {
    if (!safeId(id)) throw new Error('bad conversation id');
    return join(this.dir, `${id}.json`);
  }

  private serial<T>(id: string, run: () => Promise<T>): Promise<T> {
    const next = (this.chains.get(id) ?? Promise.resolve()).then(run, run);
    const tail = next.then(
      () => {},
      () => {},
    );
    this.chains.set(id, tail);
    void tail.then(() => {
      if (this.chains.get(id) === tail) this.chains.delete(id);
    });
    return next;
  }

  /** Resolves once every read, write and remove asked for so far has ended. */
  async settled(): Promise<void> {
    await Promise.all(this.chains.values());
  }

  /** The record of a conversation; null when the file is missing, a link, too large or does not read. */
  read(id: string): Promise<ContextRecord | null> {
    return this.serial(id, () => this.readNow(id));
  }

  private async readNow(id: string): Promise<ContextRecord | null> {
    try {
      const path = this.path(id);
      const info = await lstat(path);
      if (!info.isFile() || info.size > RECORD_READ_MAX) return null;
      return readContextRecord(await readFile(path, 'utf8'));
    } catch {
      return null;
    }
  }

  /** Writes the record once it is known; a read asked for meanwhile waits for it. Rejects when it was not written. */
  write(id: string, record: Promise<ContextRecord>): Promise<void> {
    return this.serial(id, async () => this.writeNow(id, await record));
  }

  /** New parts for the record whose prompt is `promptId`; nothing when the file holds another one or none. */
  refresh(id: string, promptId: string, parts: ContextRecordParts): Promise<void> {
    return this.serial(id, async () => {
      const record = await this.readNow(id);
      if (record === null || record.promptId !== promptId || sameParts(record.parts, parts)) return;
      await this.writeNow(id, { ...record, parts });
    });
  }

  private async writeNow(id: string, record: ContextRecord): Promise<void> {
    const path = this.path(id);
    if (this.removed.has(id)) throw new Error('conversation deleted');
    await mkdir(this.dir, { recursive: true, mode: 0o700 });
    await chmod(this.dir, 0o700);
    await writeFileAtomic(path, `${JSON.stringify(record)}\n`);
  }

  /** Deletes the file; every later write of this conversation is refused for the rest of the run. */
  remove(id: string): Promise<void> {
    return this.serial(id, async () => {
      this.removed.add(id);
      try {
        await unlink(this.path(id));
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      }
    });
  }
}
