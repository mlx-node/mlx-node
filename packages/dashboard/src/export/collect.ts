/**
 * The snapshot of one session an export is made from, read on the database worker with synchronous fs: the
 * session's files, its subagents' files, the turn metrics, the engine trace rows of its turns (numbers and names, no
 * text) and the setup the host passes in. Taken once, when the sheet opens: what happens after is not in it.
 */

import { createHash } from 'node:crypto';
import { lstatSync, openSync, readdirSync, readSync, closeSync } from 'node:fs';
import { join } from 'node:path';

import type { AgentSessionsReader, SessionIndex, SessionRef } from '../agent-sessions/reader.js';
import { subagentDescendants } from '../agent-sessions/reader.js';
import type { TranscriptEntry, TurnMetric } from '../agent-sessions/types.js';
import { readBrowserShot } from '../chat/browser-shots.js';
import { parseBrowserResultText } from '../chat/browser/result-text.js';
import type { DashboardDb } from '../db/open.js';
import { parseResidencyDeltas } from '../ingest/traces.js';
import type { FileFormat, SnapFile } from './process.js';
import { dropRewoundLines, inSpans, rewindCut, rewindTime, type RewindCut } from './rewind.js';
import type { ExportGroup } from './types.js';

/** One whole file read is cut here; a session's `updates.jsonl` is about 3 MB as a rule. */
const FILE_MAX_BYTES = 64 * 1024 * 1024;
/** A command log longer than this keeps its head and its tail. */
export const LOG_KEEP_BYTES = 256 * 1024;
/** Everything read for one snapshot. */
export const SNAPSHOT_MAX_BYTES = 200 * 1024 * 1024;
/** Separate, deduplicated memory cap for optional sidecar browser screenshots during export scan. */
export const SIDECAR_SHOTS_MAX_BYTES = 64 * 1024 * 1024;
const TRACE_ROWS_MAX = 20_000;

/** The snapshot is past {@link SNAPSHOT_MAX_BYTES}. */
export class SnapshotTooLargeError extends Error {
  constructor() {
    super('This session is too large to export.');
  }
}

interface SessionFileSpec {
  name: string;
  to: string;
  group: ExportGroup;
  format: FileFormat;
}

/** The session files an export takes, and where each goes. Lock files and every other file stay out. */
const SESSION_FILES: readonly SessionFileSpec[] = [
  { name: 'updates.jsonl', to: 'conversation/updates.jsonl', group: 'conversation', format: 'updates' },
  { name: 'chat_history.jsonl', to: 'conversation/chat_history.jsonl', group: 'conversation', format: 'jsonl' },
  { name: 'system_prompt.txt', to: 'agent/system_prompt.txt', group: 'agent', format: 'text' },
  { name: 'prompt_context.json', to: 'agent/prompt_context.json', group: 'agent', format: 'json' },
  { name: 'events.jsonl', to: 'agent/events.jsonl', group: 'agent', format: 'jsonl' },
  { name: 'summary.json', to: 'agent/summary.json', group: 'agent', format: 'json' },
  { name: 'rewind_points.jsonl', to: 'agent/rewind_points.jsonl', group: 'agent', format: 'jsonl' },
  { name: 'signals.json', to: 'agent/signals.json', group: 'agent', format: 'json' },
];

/** A regular file (no link, no FIFO) of at most `max` bytes, as text; null when it is not one. */
function readRegular(path: string, max: number): string | null {
  try {
    const st = lstatSync(path);
    if (!st.isFile() || st.size > max) return null;
    return readHeadTail(path, st.size, st.size);
  } catch {
    return null;
  }
}

function readRange(fd: number, from: number, length: number): Buffer {
  const buffer = Buffer.alloc(length);
  let read = 0;
  while (read < length) {
    const n = readSync(fd, buffer, read, length - read, from + read);
    if (n === 0) break;
    read += n;
  }
  return buffer.subarray(0, read);
}

/** The whole file when it fits `keep`, else its head and tail cut at line ends, with a line that says so. */
function readHeadTail(path: string, size: number, keep: number): string {
  const fd = openSync(path, 'r');
  try {
    if (size <= keep) return readRange(fd, 0, size).toString('utf8');
    const half = Math.floor(keep / 2);
    let head = readRange(fd, 0, half).toString('utf8');
    let tail = readRange(fd, size - half, half).toString('utf8');
    const headEnd = head.lastIndexOf('\n');
    if (headEnd > 0) head = head.slice(0, headEnd + 1);
    const tailStart = tail.indexOf('\n');
    if (tailStart !== -1) tail = tail.slice(tailStart + 1);
    const cut = size - Buffer.byteLength(head) - Buffer.byteLength(tail);
    return `${head}\n[Portato cut ${cut} bytes from the middle of this log]\n\n${tail}`;
  } finally {
    closeSync(fd);
  }
}

function terminalLogs(dir: string): string[] {
  try {
    return readdirSync(join(dir, 'terminal'), { withFileTypes: true })
      .filter((e) => e.isFile() && e.name.endsWith('.log'))
      .map((e) => e.name)
      .sort();
  } catch {
    return [];
  }
}

function readLog(path: string): string | null {
  try {
    const st = lstatSync(path);
    if (!st.isFile()) return null;
    return readHeadTail(path, st.size, LOG_KEEP_BYTES);
  } catch {
    return null;
  }
}

/** One readable transcript in markdown: the user's messages numbered from 1, then what the agent did and said. */
export function transcriptMarkdown(title: string, entries: readonly TranscriptEntry[]): string {
  const out: string[] = [`# ${title === '' ? 'Conversation' : title}`, ''];
  let message = 0;
  for (const entry of entries) {
    switch (entry.kind) {
      case 'user':
        if (entry.continued === true) {
          out.push('_Continued after a length end._', '');
          break;
        }
        if (entry.interjection !== true) message++;
        out.push(entry.interjection === true ? '## User (added during the answer)' : `## Message ${message}`, '');
        out.push(entry.text, '');
        if (entry.attachments !== undefined && entry.attachments.length > 0) {
          out.push(`_${entry.attachments.length} attachments._`, '');
        }
        break;
      case 'assistant':
        out.push('### Agent', '', entry.text, '');
        break;
      case 'thinking':
        out.push('### Thinking', '', entry.text, '');
        break;
      case 'tool': {
        const status = entry.exitCode === undefined ? entry.status : `${entry.status}, exit ${entry.exitCode}`;
        out.push(`### Tool: ${entry.title} (${status})`, '');
        if (entry.input !== undefined && entry.input !== '') out.push('```', entry.input, '```', '');
        if (entry.output !== undefined && entry.output !== '') out.push('```', entry.output, '```', '');
        break;
      }
      case 'turn-end':
        out.push('---', '');
        break;
      default:
        out.push(`_${entry.kind}_`, '');
    }
  }
  return `${out.join('\n')}\n`;
}

/** The engine trace rows of the turns of `sessions`: every column but the trace file's name and the cache folder. */
function traceRows(db: DashboardDb, sessions: readonly string[]): Map<string, string> {
  const out = new Map<string, string>();
  const statement = db.sqlite.prepare(
    `SELECT * FROM traces WHERE client_session = ? ORDER BY ts LIMIT ${String(TRACE_ROWS_MAX)}`,
  );
  for (const id of sessions) {
    const lines: string[] = [];
    for (const row of statement.all(id)) {
      const record: Record<string, unknown> = {};
      for (const [key, value] of Object.entries(row)) {
        if (key === 'id' || key === 'source_file' || key === 'cold_root' || key === 'residency_deltas') continue;
        record[key] = typeof value === 'bigint' ? Number(value) : value;
      }
      const deltas = parseResidencyDeltas(row.residency_deltas);
      if (deltas !== null) Object.assign(record, deltas);
      lines.push(JSON.stringify(record));
    }
    if (lines.length > 0) out.set(id, `${lines.join('\n')}\n`);
  }
  return out;
}

export interface SessionSource {
  reader: AgentSessionsReader;
  ref: SessionRef;
  /** Read on demand: a detail parse is the heaviest step. */
  detail: () => { title: string; transcript: TranscriptEntry[]; turns: TurnMetric[] } | null;
}

/** Time fields of the append-only files a rewind leaves in place. */
const REWIND_TIME_FIELDS: Readonly<Record<string, string>> = {
  'events.jsonl': 'ts',
  'rewind_points.jsonl': 'created_at',
};

/**
 * The files of one session, without what Rewind took out: the parent at the zip root, a child under
 * `subagents/<id>/`.
 */
/** What is left of {@link SNAPSHOT_MAX_BYTES}: checked at every file, so a large session stops reading early. */
interface Budget {
  left: number;
}

function take(budget: Budget, files: SnapFile[], file: SnapFile): void {
  budget.left -= Buffer.byteLength(file.raw, 'utf8');
  if (budget.left < 0) throw new SnapshotTooLargeError();
  files.push(file);
}

const SHOT_SEPARATE_LINE = '[image content will be provided separately]';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Reads sidecar `use_tool` browser screenshots referenced by non-rewound lines of `updates.jsonl` into the snapshot,
 * charging their decoded bytes against `budget` so scan and save see an immutable snapshot.
 */
interface ShotBudget {
  left: number;
  byHash: Map<string, Buffer>;
}

function collectBrowserShots(
  browserShotsDir: string | undefined,
  sessionId: string,
  updatesRaw: string,
  shotBudget: ShotBudget,
): Map<string, Buffer> | undefined {
  if (browserShotsDir === undefined || !updatesRaw.includes(SHOT_SEPARATE_LINE)) return undefined;
  const shots = new Map<string, Buffer>();
  for (const line of updatesRaw.split('\n')) {
    if (!line.includes(SHOT_SEPARATE_LINE)) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch {
      continue;
    }
    if (!isRecord(parsed)) continue;
    const params = isRecord(parsed.params) ? parsed.params : parsed;
    const update = isRecord(params.update) ? params.update : null;
    if (update === null) continue;
    if (update.sessionUpdate !== 'tool_call' && update.sessionUpdate !== 'tool_call_update') continue;
    const callId = update.toolCallId;
    if (typeof callId !== 'string' || callId === '' || shots.has(callId)) continue;
    const rawOutput = update.rawOutput;
    if (
      !isRecord(rawOutput) ||
      rawOutput.type !== 'MCP' ||
      rawOutput.server_name !== 'mlx_browser' ||
      rawOutput.tool_name !== 'browser_screenshot' ||
      !isRecord(rawOutput.output) ||
      typeof rawOutput.output.OkayOutput !== 'string'
    ) {
      continue;
    }
    const lines = rawOutput.output.OkayOutput.split('\n');
    if (lines.length < 6) continue;
    if (parseBrowserResultText(lines.slice(0, 5).join('\n'))?.kind !== 'shot') continue;
    const rawLine = lines[5]!;
    const stripped = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
    if (stripped !== SHOT_SEPARATE_LINE) continue;
    const buf = readBrowserShot(browserShotsDir, sessionId, callId);
    if (buf === null) continue;
    const hash = createHash('sha256').update(buf).digest('hex');
    const existing = shotBudget.byHash.get(hash);
    if (existing !== undefined) {
      shots.set(callId, existing);
      continue;
    }
    // Optional screenshots use their own deduplicated cap and never abort a text-only export with 413.
    if (buf.length > shotBudget.left) continue;
    shotBudget.left -= buf.length;
    shotBudget.byHash.set(hash, buf);
    shots.set(callId, buf);
  }
  return shots.size > 0 ? shots : undefined;
}

function sessionFiles(
  source: SessionSource,
  prefix: string,
  child: boolean,
  label: string,
  budget: Budget,
  shotBudget: ShotBudget,
): { files: SnapFile[]; cut: RewindCut | null } {
  const files: SnapFile[] = [];
  const groups = (group: ExportGroup): ExportGroup[] => (child ? ['subagents', group] : [group]);
  const updates = readRegular(join(source.ref.dir, 'updates.jsonl'), FILE_MAX_BYTES);
  const cut = updates === null ? null : rewindCut(updates);
  for (const spec of SESSION_FILES) {
    let raw = spec.name === 'updates.jsonl' ? updates : readRegular(join(source.ref.dir, spec.name), FILE_MAX_BYTES);
    if (raw === null) continue;
    if (cut !== null) {
      const field = REWIND_TIME_FIELDS[spec.name];
      if (spec.name === 'updates.jsonl') raw = cut.updates;
      else if (field !== undefined) raw = dropRewoundLines(raw, field, cut.spans);
    }
    const browserShots =
      spec.name === 'updates.jsonl'
        ? collectBrowserShots(source.reader.browserShotsDir, source.ref.id, raw, shotBudget)
        : undefined;
    take(budget, files, {
      path: `${prefix}${spec.to}`,
      groups: groups(spec.group),
      format: spec.format,
      raw,
      label: spec.format === 'updates' ? label : `${label === '' ? '' : `${label}, `}${spec.to}`,
      messages: spec.format === 'updates',
      ...(browserShots === undefined ? {} : { browserShots }),
    });
  }
  const logs = terminalLogs(source.ref.dir).filter((name) => cut === null || !cut.calls.has(name.slice(0, -4)));
  logs.forEach((name, n) => {
    const raw = readLog(join(source.ref.dir, 'terminal', name));
    if (raw === null) return;
    take(budget, files, {
      path: `${prefix}terminal/${name}`,
      groups: groups('terminal'),
      format: 'text',
      raw,
      label: label === '' ? `Command ${n + 1}` : `${label}, command ${n + 1}`,
      messages: false,
    });
  });
  const detail = source.detail();
  if (detail !== null) {
    take(budget, files, {
      path: `${prefix}conversation/transcript.md`,
      groups: groups('conversation'),
      format: 'text',
      raw: transcriptMarkdown(detail.title, detail.transcript),
      label: label === '' ? 'Transcript' : `${label}, transcript`,
      messages: false,
    });
    take(budget, files, {
      path: `${prefix}metrics/turns.json`,
      groups: groups('metrics'),
      format: 'json',
      raw: JSON.stringify(detail.turns),
      label: `${prefix}metrics/turns.json`,
      messages: false,
    });
  }
  return { files, cut };
}

/** The subagents a rewind took out: started in a rewound span or named by a rewound line, and their own subagents. */
function rewoundChildren(index: SessionIndex, parentId: string, cut: RewindCut | null, out: Set<string>): void {
  if (cut === null) return;
  for (const link of index.childrenOf.get(parentId) ?? []) {
    if (inSpans(rewindTime(link.meta.startedAt), cut.spans) || cut.text.includes(link.childId)) out.add(link.childId);
  }
}

/** The session an export is taken from, found in one of the two agent homes. */
export interface SessionPick {
  reader: AgentSessionsReader;
  index: SessionIndex;
  ref: SessionRef;
}

export interface CollectedSession {
  files: SnapFile[];
  model: string | null;
  subagents: number;
  /** The parent session id and every non-rewound subagent session id included in the snapshot. */
  sessionIds: string[];
}

function shortId(id: string): string {
  let out = '';
  for (const ch of id) {
    if (ch === '-') continue;
    out += ch;
    if (out.length === 8) break;
  }
  return out;
}

/** Every file of the session and of its subagents, the trace rows of all of them; over the cap it throws. */
export function collectSession(
  pick: SessionPick,
  db: DashboardDb,
  maxBytes = SNAPSHOT_MAX_BYTES,
  maxShotBytes = SIDECAR_SHOTS_MAX_BYTES,
): CollectedSession {
  const { reader, index, ref } = pick;
  const detailOf = (id: string): ReturnType<SessionSource['detail']> => {
    const detail = reader.detail(id);
    return detail === null ? null : { title: detail.session.title, transcript: detail.transcript, turns: detail.turns };
  };
  const parentDetail = reader.detail(ref.id);
  const budget: Budget = { left: maxBytes };
  const shotBudget: ShotBudget = { left: maxShotBytes, byHash: new Map() };
  const parent = sessionFiles({ reader, ref, detail: () => detailOf(ref.id) }, '', false, '', budget, shotBudget);
  const files = parent.files;
  const rewound = new Set<string>();
  rewoundChildren(index, ref.id, parent.cut, rewound);
  const children = subagentDescendants(index, ref.id);
  const traces = traceRows(db, [ref.id, ...children.map((c) => c.id)]);
  const parentTraces = traces.get(ref.id);
  if (parentTraces !== undefined) {
    take(budget, files, {
      path: 'metrics/traces.jsonl',
      groups: ['trace'],
      format: 'jsonl',
      raw: parentTraces,
      label: 'metrics/traces.jsonl',
      messages: false,
    });
  }
  let kept = 0;
  const sessionIds = [ref.id];
  for (const child of children) {
    const parentId = index.parentOf.get(child.id)?.parentId;
    if (rewound.has(child.id) || (parentId !== undefined && rewound.has(parentId))) {
      rewound.add(child.id);
      continue;
    }
    kept++;
    sessionIds.push(child.id);
    const prefix = `subagents/${child.id}/`;
    const label = `Subagent ${shortId(child.id)}`;
    const own = sessionFiles(
      { reader, ref: child, detail: () => detailOf(child.id) },
      prefix,
      true,
      label,
      budget,
      shotBudget,
    );
    files.push(...own.files);
    rewoundChildren(index, child.id, own.cut, rewound);
    const rows = traces.get(child.id);
    if (rows !== undefined) {
      take(budget, files, {
        path: `${prefix}metrics/traces.jsonl`,
        groups: ['subagents', 'trace'],
        format: 'jsonl',
        raw: rows,
        label: `${label}, metrics/traces.jsonl`,
        messages: false,
      });
    }
  }
  for (const link of index.childrenOf.get(ref.id) ?? []) {
    if (rewound.has(link.childId)) continue;
    const raw = readRegular(join(ref.dir, 'subagents', link.childId, 'meta.json'), FILE_MAX_BYTES);
    if (raw === null) continue;
    take(budget, files, {
      path: `subagents/${link.childId}/meta.json`,
      groups: ['subagents', 'agent'],
      format: 'json',
      raw,
      label: `Subagent ${shortId(link.childId)}, meta.json`,
      messages: false,
    });
  }
  return {
    files,
    model: parentDetail?.session.model ?? null,
    subagents: kept,
    sessionIds,
  };
}
