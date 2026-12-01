/**
 * The context's parts from a session folder: `chat_history.jsonl` (the items the agent loads and sends) and
 * `tool_definitions.json` (the tools of its last request), sized by the agent's own bytes / 4 rule. Numbers only.
 */

import type { Stats } from 'node:fs';
import { lstat, readFile } from 'node:fs/promises';
import { join } from 'node:path';

const HISTORY_FILE = 'chat_history.jsonl';
const TOOLS_FILE = 'tool_definitions.json';
const HISTORY_MAX_BYTES = 32 * 1024 * 1024;
const TOOLS_MAX_BYTES = 4 * 1024 * 1024;
const BYTES_PER_TOKEN = 4;
/** The agent's flat estimate for one picture. */
const PICTURE_TOKENS = 765;
const MEMO_ENTRIES = 32;

const REMINDER_OPEN = '<system-reminder>';
const PREFIX_OPEN = '<user_info>';
const QUERY_OPEN = '<user_query>';
const QUERY_CLOSE = '</user_query>';
const SUMMARY_START = 'This session is being continued';
const SKILLS_STARTS = ['The following skills are available', 'The following workflows are available'];
const MCP_STARTS = ['MCP server connected', 'MCP servers connected', 'MCP servers currently connecting'];
/** Blocks the agent wraps around what a prompt brought along: everything else in a typed prompt is the user's. */
const ATTACHMENT_TAGS = ['system-reminder', 'attached_files', 'file_contents', 'image_files'];
/** Typed by a person, or relayed as such: their text splits into the prompt and what it brought along. */
const TYPED_REASONS: ReadonlySet<string> = new Set([
  'human',
  'interjection',
  'agent_message',
  'parent_agent_message',
  'parent_human_message',
  'direct_bash',
  'goal_setup',
]);

export interface ContextFiles {
  /** The session prefix (`<user_info>`, rules) and AGENTS.md instructions. */
  rules: number;
  /** The skills and workflows listing. */
  skills: number;
  /** The MCP servers reminders. */
  mcp: number;
}

export interface ContextKinds {
  user: number;
  attachments: number;
  pictures: number;
  replies: number;
  thinking: number;
  toolCalls: number;
  toolResults: number;
  background: number;
}

export interface ContextCounts {
  pictures: number;
  toolCalls: number;
  toolResults: number;
}

/** What a typed prompt's or a setup item's words count as once the engine sized its message. */
export type MessageLabel = 'rules' | 'skills' | 'mcp' | 'summary' | 'background' | 'typed';

/**
 * One message of the request the agent builds from the history, in order: system items fold into one leading system
 * message, a user item is one message, adjacent answer items one assistant message, and each tool result its own
 * message after the engine splits them.
 */
export type WireMessage =
  | { role: 's' }
  | { role: 'a' }
  | { role: 't' }
  | { role: 'u'; label: MessageLabel; bytes: number; attached: number };

export interface DiskContextParts {
  /** The first system item; null when the history holds none. */
  system: number | null;
  /** Null when the file is missing or does not read. */
  tools: { count: number; tokens: number } | null;
  files: ContextFiles;
  /** Null when no compaction summary is in the history. */
  summary: number | null;
  kinds: ContextKinds;
  counts: ContextCounts;
  /** Null when an item is of a kind the request mapping is not known for, or a line did not read. */
  wire: WireMessage[] | null;
}

type Json = Record<string, unknown>;

function isRecord(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function bytes(text: string): number {
  return Buffer.byteLength(text, 'utf8');
}

function tokens(text: string): number {
  return Math.floor(bytes(text) / BYTES_PER_TOKEN);
}

function str(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

function textOf(content: unknown): { text: string; pictures: number } {
  if (typeof content === 'string') return { text: content, pictures: 0 };
  if (!Array.isArray(content)) return { text: '', pictures: 0 };
  let text = '';
  let pictures = 0;
  for (const part of content) {
    if (!isRecord(part)) continue;
    if (part.type === 'text') text += str(part.text);
    else if (part.type === 'image') pictures += 1;
  }
  return { text, pictures };
}

/** The text after leading white space and one opening reminder tag. */
function reminderBody(text: string): string {
  const trimmed = text.trimStart();
  return trimmed.startsWith(REMINDER_OPEN) ? trimmed.slice(REMINDER_OPEN.length).trimStart() : trimmed;
}

function startsWithAny(text: string, starts: readonly string[]): boolean {
  return starts.some((start) => text.startsWith(start));
}

/** The bytes of a typed prompt's text that sit in the blocks it brought along; the rest is the person's. */
function attachedBytes(text: string): number {
  let attached = 0;
  let i = 0;
  while (i < text.length) {
    const open = text.indexOf('<', i);
    if (open === -1) break;
    if (text.startsWith(QUERY_OPEN, open)) {
      const close = text.indexOf(QUERY_CLOSE, open + QUERY_OPEN.length);
      if (close === -1) break;
      i = close + QUERY_CLOSE.length;
      continue;
    }
    const tag = ATTACHMENT_TAGS.find((name) => text.startsWith(`<${name}>`, open));
    if (tag === undefined) {
      i = open + 1;
      continue;
    }
    const closeTag = `</${tag}>`;
    const close = text.indexOf(closeTag, open + tag.length + 2);
    if (close === -1) break;
    const end = close + closeTag.length;
    attached += bytes(text.slice(open, end));
    i = end;
  }
  return attached;
}

function reasoningText(item: Json): string {
  const parts: string[] = [];
  if (Array.isArray(item.summary)) for (const part of item.summary) if (isRecord(part)) parts.push(str(part.text));
  if (Array.isArray(item.content)) for (const part of item.content) if (isRecord(part)) parts.push(str(part.text));
  return parts.join('\n');
}

function reasoningBytes(item: Json): number {
  const text = bytes(reasoningText(item));
  const encrypted = str(item.encrypted_content).length;
  return Math.max(text, Math.floor((encrypted * 3) / 4));
}

function emptyKinds(): ContextKinds {
  return { user: 0, attachments: 0, pictures: 0, replies: 0, thinking: 0, toolCalls: 0, toolResults: 0, background: 0 };
}

/** The parts of the items in `history` (one JSON item per line; a line that does not read is skipped). */
export function historyParts(history: string): Omit<DiskContextParts, 'tools'> {
  let system: number | null = null;
  const files: ContextFiles = { rules: 0, skills: 0, mcp: 0 };
  let summary: number | null = null;
  const kinds = emptyKinds();
  const counts: ContextCounts = { pictures: 0, toolCalls: 0, toolResults: 0 };
  let wire: WireMessage[] | null = [];
  let hasSystem = false;
  let answer = false;
  let results = 0;
  const flushAnswer = () => {
    if (answer) wire?.push({ role: 'a' });
    answer = false;
  };
  const flushResults = () => {
    for (; results > 0; results--) wire?.push({ role: 't' });
  };
  let start = 0;
  while (start < history.length) {
    let end = history.indexOf('\n', start);
    if (end === -1) end = history.length;
    const line = history.slice(start, end);
    start = end + 1;
    if (line.trim() === '') continue;
    let item: unknown;
    try {
      item = JSON.parse(line);
    } catch {
      wire = null;
      continue;
    }
    if (!isRecord(item)) {
      wire = null;
      continue;
    }
    switch (item.type) {
      case 'system':
        system ??= tokens(str(item.content));
        hasSystem = true;
        flushAnswer();
        flushResults();
        break;
      case 'user': {
        flushAnswer();
        flushResults();
        const { text, pictures } = textOf(item.content);
        const reason = typeof item.synthetic_reason === 'string' ? item.synthetic_reason : 'human';
        const prompted = item.prompt_index !== undefined;
        counts.pictures += pictures;
        kinds.pictures += pictures * PICTURE_TOKENS;
        const size = tokens(text);
        let label: MessageLabel;
        let attached = 0;
        if (reason === 'session_prefix' || reason === 'project_instructions') {
          files.rules += size;
          label = 'rules';
        } else if (reason === 'system_reminder') {
          const body = reminderBody(text);
          if (startsWithAny(body, SKILLS_STARTS)) {
            files.skills += size;
            label = 'skills';
          } else if (startsWithAny(body, MCP_STARTS)) {
            files.mcp += size;
            label = 'mcp';
          } else {
            kinds.background += size;
            label = 'background';
          }
        } else if (reason === 'compaction_meta') {
          const body = text.trimStart();
          if (body.startsWith(SUMMARY_START)) {
            summary = (summary ?? 0) + size;
            label = 'summary';
          } else if (body.startsWith(PREFIX_OPEN)) {
            files.rules += size;
            label = 'rules';
          } else {
            kinds.background += size;
            label = 'background';
          }
        } else if (reason === 'human' && !prompted && text.trimStart().startsWith(PREFIX_OPEN)) {
          files.rules += size;
          label = 'rules';
        } else if (TYPED_REASONS.has(reason)) {
          attached = attachedBytes(text);
          kinds.attachments += Math.floor(attached / BYTES_PER_TOKEN);
          kinds.user += Math.floor((bytes(text) - attached) / BYTES_PER_TOKEN);
          label = 'typed';
        } else {
          kinds.background += size;
          label = 'background';
        }
        wire?.push({ role: 'u', label, bytes: bytes(text), attached });
        break;
      }
      case 'assistant': {
        flushResults();
        const content = str(item.content);
        kinds.replies += tokens(content);
        const calls = Array.isArray(item.tool_calls) ? item.tool_calls : [];
        for (const call of calls) {
          if (!isRecord(call)) continue;
          counts.toolCalls += 1;
          kinds.toolCalls += tokens(str(call.arguments));
        }
        if (content !== '' || calls.length > 0) answer = true;
        break;
      }
      case 'tool_result': {
        flushAnswer();
        results += 1;
        counts.toolResults += 1;
        kinds.toolResults += tokens(str(item.content));
        const pictures = Array.isArray(item.images) ? item.images.length : 0;
        counts.pictures += pictures;
        kinds.pictures += pictures * PICTURE_TOKENS;
        break;
      }
      case 'reasoning':
        flushResults();
        kinds.thinking += Math.floor(reasoningBytes(item) / BYTES_PER_TOKEN);
        if (reasoningText(item) !== '' || str(item.encrypted_content) !== '') answer = true;
        break;
      default:
        wire = null;
        break;
    }
  }
  flushAnswer();
  flushResults();
  if (wire !== null && hasSystem) wire.unshift({ role: 's' });
  return { system, files, summary, kinds, counts, wire };
}

/** The tools of `tool_definitions.json`: name, description and the parameters as compact JSON, bytes / 4 each. */
export function toolParts(text: string): { count: number; tokens: number } | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  if (!Array.isArray(parsed)) return null;
  let total = 0;
  let count = 0;
  for (const tool of parsed) {
    if (!isRecord(tool)) continue;
    const fn = isRecord(tool.function) ? tool.function : tool;
    const params = fn.parameters === undefined ? 'null' : (JSON.stringify(fn.parameters) ?? 'null');
    count += 1;
    total += Math.floor((bytes(str(fn.name)) + bytes(str(fn.description)) + bytes(params)) / BYTES_PER_TOKEN);
  }
  return { count, tokens: total };
}

interface Stamp {
  mtimeMs: number;
  size: number;
}

interface Memo {
  history: Stamp;
  tools: Stamp | null;
  value: DiskContextParts;
}

async function fileStat(path: string, max: number): Promise<Stats | null> {
  try {
    const st = await lstat(path);
    return st.isFile() && st.size <= max ? st : null;
  } catch {
    return null;
  }
}

function same(stamp: Stamp | null, st: Stats | null): boolean {
  if (stamp === null || st === null) return stamp === null && st === null;
  return stamp.mtimeMs === st.mtimeMs && stamp.size === st.size;
}

/** Reads a session folder's parts, again only when either file's (mtime, size) changed. */
export class ContextPartsReader {
  private readonly memo = new Map<string, Memo>();

  /** Null when the folder has no readable history. */
  async read(dir: string): Promise<DiskContextParts | null> {
    const historyPath = join(dir, HISTORY_FILE);
    const toolsPath = join(dir, TOOLS_FILE);
    const [historyStat, toolsStat] = await Promise.all([
      fileStat(historyPath, HISTORY_MAX_BYTES),
      fileStat(toolsPath, TOOLS_MAX_BYTES),
    ]);
    if (historyStat === null) {
      this.memo.delete(dir);
      return null;
    }
    const kept = this.memo.get(dir);
    if (kept !== undefined && same(kept.history, historyStat) && same(kept.tools, toolsStat)) return kept.value;
    let history: string;
    let tools: string | null;
    try {
      [history, tools] = await Promise.all([
        readFile(historyPath, 'utf8'),
        toolsStat === null ? Promise.resolve(null) : readFile(toolsPath, 'utf8').catch(() => null),
      ]);
    } catch {
      return null;
    }
    const value: DiskContextParts = { ...historyParts(history), tools: tools === null ? null : toolParts(tools) };
    this.memo.delete(dir);
    this.memo.set(dir, {
      history: { mtimeMs: historyStat.mtimeMs, size: historyStat.size },
      tools: toolsStat === null ? null : { mtimeMs: toolsStat.mtimeMs, size: toolsStat.size },
      value,
    });
    while (this.memo.size > MEMO_ENTRIES) this.memo.delete(this.memo.keys().next().value!);
    return value;
  }
}
