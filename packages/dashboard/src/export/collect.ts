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
import { withTracePrefill } from '../api/handlers/session-prefill.js';
import { readBrowserShot } from '../chat/browser-shots.js';
import { parseBrowserResultText } from '../chat/browser/result-text.js';
import type { DashboardDb } from '../db/open.js';
import { parseResidencyDeltas, pickPerfDetail, pickTurnConfig } from '../ingest/traces.js';
import type { FileFormat, SnapFile } from './process.js';
import { dropRewoundLines, inSpans, isRewoundTrace, rewindCut, rewindTime, type RewindCut } from './rewind.js';
import type { ExportGroup } from './types.js';

/** One file or table that was skipped, truncated, or row-capped during collection. */
export interface ExportOmission {
  path: string;
  reason: string;
  bytes?: number;
  limit?: number;
}

/** An omission tagged with the export groups that control whether it applies to a saved zip. */
export interface ScopedOmission extends ExportOmission {
  groups?: readonly ExportGroup[];
}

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
  { name: 'tool_definitions.json', to: 'agent/tool_definitions.json', group: 'agent', format: 'json' },
  { name: 'events.jsonl', to: 'agent/events.jsonl', group: 'agent', format: 'jsonl' },
  { name: 'summary.json', to: 'agent/summary.json', group: 'agent', format: 'json' },
  { name: 'rewind_points.jsonl', to: 'agent/rewind_points.jsonl', group: 'agent', format: 'jsonl' },
  { name: 'signals.json', to: 'agent/signals.json', group: 'agent', format: 'json' },
];

/** A regular file (no link, no FIFO) of at most `max` bytes, as text; null when it is not one. */
function readRegular(
  path: string,
  max: number,
  omission?: { path: string; groups: readonly ExportGroup[]; list: ScopedOmission[] },
): string | null {
  try {
    const st = lstatSync(path);
    if (!st.isFile()) return null;
    if (st.size > max) {
      omission?.list.push({
        path: omission.path,
        reason: 'file_too_large',
        bytes: st.size,
        limit: max,
        groups: omission.groups,
      });
      return null;
    }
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

function readLog(
  path: string,
  omission: { path: string; groups: readonly ExportGroup[]; list: ScopedOmission[] },
): string | null {
  try {
    const st = lstatSync(path);
    if (!st.isFile()) return null;
    if (st.size > LOG_KEEP_BYTES) {
      omission.list.push({
        path: omission.path,
        reason: 'truncated',
        bytes: st.size,
        limit: LOG_KEEP_BYTES,
        groups: omission.groups,
      });
    }
    return readHeadTail(path, st.size, LOG_KEEP_BYTES);
  } catch {
    return null;
  }
}

function isValidRunId(name: string): boolean {
  if (name === '' || name === '.' || name === '..') return false;
  for (let i = 0; i < name.length; i++) {
    const c = name.charCodeAt(i);
    if (c === 0x2f || c === 0x5c || c === 0) return false;
  }
  return true;
}

function workflowRunIds(dir: string): string[] {
  const root = join(dir, 'workflows');
  try {
    const st = lstatSync(root);
    if (!st.isDirectory() || st.isSymbolicLink()) return [];
    const out: string[] = [];
    for (const entry of readdirSync(root, { withFileTypes: true })) {
      if (!isValidRunId(entry.name) || entry.isSymbolicLink() || !entry.isDirectory()) continue;
      out.push(entry.name);
    }
    return out.sort();
  } catch {
    return [];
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

function parseAllowlistedJson(
  text: unknown,
  picker: (raw: Record<string, unknown>) => Record<string, unknown> | null,
): Record<string, unknown> | null {
  if (typeof text !== 'string') return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  if (!isRecord(parsed)) return null;
  return picker(parsed);
}

export interface CollectedTraceRecord {
  sessionId: string;
  isSubagent: boolean;
  row: Record<string, unknown>;
}

interface TraceCollection {
  bySession: Map<string, string>;
  records: CollectedTraceRecord[];
}

/** The engine trace rows of the turns of `sessions`: every column but internal/path columns, with rewound turns dropped. */
function traceRows(
  db: DashboardDb,
  rootId: string,
  sessions: readonly string[],
  rewindCuts: ReadonlyMap<string, RewindCut>,
  omissions: ScopedOmission[],
): TraceCollection {
  const bySession = new Map<string, string>();
  const records: CollectedTraceRecord[] = [];
  const statement = db.sqlite.prepare(`SELECT * FROM traces WHERE client_session = ? ORDER BY ts ASC, id ASC`);
  for (const id of sessions) {
    const isSubagent = id !== rootId;
    const cut = rewindCuts.get(id) ?? null;
    const lines: string[] = [];
    let capped = false;
    for (const rawRow of statement.iterate(id) as Iterable<Record<string, unknown>>) {
      const ts = typeof rawRow.ts === 'bigint' ? Number(rawRow.ts) : typeof rawRow.ts === 'number' ? rawRow.ts : null;
      const durationMs =
        typeof rawRow.duration_ms === 'bigint'
          ? Number(rawRow.duration_ms)
          : typeof rawRow.duration_ms === 'number'
            ? rawRow.duration_ms
            : null;
      if (ts !== null && isRewoundTrace(ts, durationMs, cut)) continue;
      if (lines.length >= TRACE_ROWS_MAX) {
        capped = true;
        break;
      }
      const record: Record<string, unknown> = {};
      for (const [key, value] of Object.entries(rawRow)) {
        if (
          key === 'id' ||
          key === 'source_file' ||
          key === 'cold_root' ||
          key === 'residency_deltas' ||
          key === 'turn_config_json' ||
          key === 'perf_detail_json'
        ) {
          continue;
        }
        record[key] = typeof value === 'bigint' ? Number(value) : value;
      }
      const deltas = parseResidencyDeltas(rawRow.residency_deltas);
      if (deltas !== null) Object.assign(record, deltas);
      const turnConfig = parseAllowlistedJson(rawRow.turn_config_json, pickTurnConfig);
      if (turnConfig !== null) record.turnConfig = turnConfig;
      const perfDetail = parseAllowlistedJson(rawRow.perf_detail_json, pickPerfDetail);
      if (perfDetail !== null) record.perfDetail = perfDetail;
      lines.push(JSON.stringify(record));
      records.push({ sessionId: id, isSubagent, row: record });
    }
    if (capped) {
      const path = isSubagent ? `subagents/${id}/metrics/traces.jsonl` : 'metrics/traces.jsonl';
      omissions.push({
        path,
        reason: 'row_limit',
        limit: TRACE_ROWS_MAX,
        groups: isSubagent ? ['subagents', 'trace'] : ['trace'],
      });
    }
    if (lines.length > 0) bySession.set(id, `${lines.join('\n')}\n`);
  }
  return { bySession, records };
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
  max: number;
  byHash: Map<string, Buffer>;
}

function collectBrowserShots(
  browserShotsDir: string | undefined,
  sessionId: string,
  updatesRaw: string,
  shotBudget: ShotBudget,
  prefix: string,
  child: boolean,
  omissions: ScopedOmission[],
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
    if (buf.length > shotBudget.left) {
      omissions.push({
        path: `${prefix}pictures (sidecar ${callId})`,
        reason: 'shot_budget_exceeded',
        bytes: buf.length,
        limit: shotBudget.max,
        groups: child ? ['subagents', 'pictures'] : ['pictures'],
      });
      continue;
    }
    shotBudget.left -= buf.length;
    shotBudget.byHash.set(hash, buf);
    shots.set(callId, buf);
  }
  return shots.size > 0 ? shots : undefined;
}

export interface CollectedTurnSummary {
  sessionId: string;
  isSubagent: boolean;
  turns: TurnMetric[];
  transcript: TranscriptEntry[];
}

function sessionFiles(
  source: SessionSource,
  prefix: string,
  child: boolean,
  label: string,
  budget: Budget,
  shotBudget: ShotBudget,
  omissions: ScopedOmission[],
  contextSizesDir?: string,
): { files: SnapFile[]; cut: RewindCut | null; turnSummary: CollectedTurnSummary | null } {
  const files: SnapFile[] = [];
  const groups = (group: ExportGroup): ExportGroup[] => (child ? ['subagents', group] : [group]);
  const updatesPath = `${prefix}conversation/updates.jsonl`;
  const updates = readRegular(join(source.ref.dir, 'updates.jsonl'), FILE_MAX_BYTES, {
    path: updatesPath,
    groups: groups('conversation'),
    list: omissions,
  });
  const cut = updates === null ? null : rewindCut(updates);
  for (const spec of SESSION_FILES) {
    const outPath = `${prefix}${spec.to}`;
    const fileGroups = groups(spec.group);
    let raw =
      spec.name === 'updates.jsonl'
        ? updates
        : readRegular(join(source.ref.dir, spec.name), FILE_MAX_BYTES, {
            path: outPath,
            groups: fileGroups,
            list: omissions,
          });
    if (raw === null) continue;
    if (cut !== null) {
      const field = REWIND_TIME_FIELDS[spec.name];
      if (spec.name === 'updates.jsonl') raw = cut.updates;
      else if (field !== undefined) raw = dropRewoundLines(raw, field, cut.spans);
    }
    const browserShots =
      spec.name === 'updates.jsonl'
        ? collectBrowserShots(source.reader.browserShotsDir, source.ref.id, raw, shotBudget, prefix, child, omissions)
        : undefined;
    take(budget, files, {
      path: outPath,
      groups: fileGroups,
      format: spec.format,
      raw,
      label: spec.format === 'updates' ? label : `${label === '' ? '' : `${label}, `}${spec.to}`,
      messages: spec.format === 'updates',
      ...(browserShots === undefined ? {} : { browserShots }),
    });
  }
  if (contextSizesDir !== undefined) {
    const outPath = `${prefix}agent/context_sizes.json`;
    const fileGroups = groups('agent');
    const raw = readRegular(join(contextSizesDir, `${source.ref.id}.json`), FILE_MAX_BYTES, {
      path: outPath,
      groups: fileGroups,
      list: omissions,
    });
    if (raw !== null) {
      take(budget, files, {
        path: outPath,
        groups: fileGroups,
        format: 'json',
        raw,
        label: label === '' ? 'agent/context_sizes.json' : `${label}, agent/context_sizes.json`,
        messages: false,
      });
    }
  }
  let workflowNum = 0;
  for (const runId of workflowRunIds(source.ref.dir)) {
    if (cut !== null && cut.text.includes(runId) && !cut.updates.includes(runId)) continue;
    const nextNum = workflowNum + 1;
    const safeName = `workflow-${nextNum}.json`;
    const outPath = `${prefix}agent/workflows/${safeName}`;
    const fileGroups = groups('agent');
    const prevOmissions = omissions.length;
    const raw = readRegular(join(source.ref.dir, 'workflows', runId, 'state.json'), FILE_MAX_BYTES, {
      path: outPath,
      groups: fileGroups,
      list: omissions,
    });
    if (raw === null) {
      if (omissions.length > prevOmissions) workflowNum = nextNum;
      continue;
    }
    workflowNum = nextNum;
    let content = raw;
    try {
      const parsed: unknown = JSON.parse(raw);
      if (isRecord(parsed)) {
        const stateObj = isRecord(parsed.state) ? parsed.state : null;
        const hasRunId =
          typeof parsed.runId === 'string' ||
          typeof parsed.run_id === 'string' ||
          typeof parsed.id === 'string' ||
          (stateObj !== null && (typeof stateObj.run_id === 'string' || typeof stateObj.runId === 'string'));
        if (!hasRunId) {
          content = JSON.stringify({ runId, ...parsed });
        }
      }
    } catch {
      // Leave non-JSON raw text untouched; processFile redacts it safely.
    }
    take(budget, files, {
      path: outPath,
      groups: fileGroups,
      format: 'json',
      raw: content,
      label: label === '' ? `agent/workflows/${safeName}` : `${label}, agent/workflows/${safeName}`,
      messages: false,
    });
  }
  const logs = terminalLogs(source.ref.dir).filter((name) => cut === null || !cut.calls.has(name.slice(0, -4)));
  logs.forEach((name, n) => {
    const outPath = `${prefix}terminal/${name}`;
    const fileGroups = groups('terminal');
    const raw = readLog(join(source.ref.dir, 'terminal', name), {
      path: outPath,
      groups: fileGroups,
      list: omissions,
    });
    if (raw === null) return;
    take(budget, files, {
      path: outPath,
      groups: fileGroups,
      format: 'text',
      raw,
      label: label === '' ? `Command ${n + 1}` : `${label}, command ${n + 1}`,
      messages: false,
    });
  });
  const detail = source.detail();
  let turnSummary: CollectedTurnSummary | null = null;
  if (detail !== null) {
    turnSummary = {
      sessionId: source.ref.id,
      isSubagent: child,
      turns: detail.turns,
      transcript: detail.transcript,
    };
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
  return { files, cut, turnSummary };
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
  /** Rewind cuts by session id (for filtering rewound traces and runtime windows). */
  rewindCuts: ReadonlyMap<string, RewindCut>;
  /** Exported (non-rewound) trace records across parent and subagents. */
  traceRecords: CollectedTraceRecord[];
  /** Enriched turns and transcripts for parent and subagents. */
  turnSummaries: CollectedTurnSummary[];
  contextUsed?: number;
  endUsed?: number;
  transcriptError?: string;
  omissions: ScopedOmission[];
  rewoundChildIds: string[];
}

export interface CollectSessionOptions {
  contextSizesDir?: string;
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
  options?: CollectSessionOptions,
): CollectedSession {
  const { reader, index, ref } = pick;
  const parentDetailRef: { current: ReturnType<AgentSessionsReader['detail']> } = { current: null };
  const enrichedDetailOf = (id: string) => {
    const raw = reader.detail(id);
    if (raw === null) return null;
    try {
      return withTracePrefill(db.sqlite, raw);
    } catch {
      return raw;
    }
  };
  const detailOf = (id: string): ReturnType<SessionSource['detail']> => {
    const detail = enrichedDetailOf(id);
    if (id === ref.id) parentDetailRef.current = detail;
    return detail === null ? null : { title: detail.session.title, transcript: detail.transcript, turns: detail.turns };
  };
  const budget: Budget = { left: maxBytes };
  const shotBudget: ShotBudget = { left: maxShotBytes, max: maxShotBytes, byHash: new Map() };
  const omissions: ScopedOmission[] = [];
  const rewindCuts = new Map<string, RewindCut>();
  const turnSummaries: CollectedTurnSummary[] = [];
  const parent = sessionFiles(
    { reader, ref, detail: () => detailOf(ref.id) },
    '',
    false,
    '',
    budget,
    shotBudget,
    omissions,
    options?.contextSizesDir,
  );
  if (parent.cut !== null) rewindCuts.set(ref.id, parent.cut);
  if (parent.turnSummary !== null) turnSummaries.push(parent.turnSummary);
  const files = parent.files;
  const rewound = new Set<string>();
  rewoundChildren(index, ref.id, parent.cut, rewound);
  const children = subagentDescendants(index, ref.id);
  let kept = 0;
  const sessionIds = [ref.id];
  const keptChildren: SessionRef[] = [];
  for (const child of children) {
    const parentId = index.parentOf.get(child.id)?.parentId;
    if (rewound.has(child.id) || (parentId !== undefined && rewound.has(parentId))) {
      rewound.add(child.id);
      continue;
    }
    kept++;
    sessionIds.push(child.id);
    keptChildren.push(child);
    const prefix = `subagents/${child.id}/`;
    const label = `Subagent ${shortId(child.id)}`;
    const own = sessionFiles(
      { reader, ref: child, detail: () => detailOf(child.id) },
      prefix,
      true,
      label,
      budget,
      shotBudget,
      omissions,
      options?.contextSizesDir,
    );
    files.push(...own.files);
    if (own.cut !== null) rewindCuts.set(child.id, own.cut);
    if (own.turnSummary !== null) turnSummaries.push(own.turnSummary);
    rewoundChildren(index, child.id, own.cut, rewound);
  }
  const traces = traceRows(db, ref.id, sessionIds, rewindCuts, omissions);
  const parentTraces = traces.bySession.get(ref.id);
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
  for (const child of keptChildren) {
    const rows = traces.bySession.get(child.id);
    if (rows !== undefined) {
      const prefix = `subagents/${child.id}/`;
      const label = `Subagent ${shortId(child.id)}`;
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
  // Collect `meta.json` for every surviving descendant subagent (depth 1, 2, ...).
  const seenMeta = new Set<string>();
  for (const owner of [ref, ...keptChildren]) {
    for (const link of index.childrenOf.get(owner.id) ?? []) {
      if (rewound.has(link.childId) || seenMeta.has(link.childId)) continue;
      seenMeta.add(link.childId);
      const outPath = `subagents/${link.childId}/meta.json`;
      const raw = readRegular(join(owner.dir, 'subagents', link.childId, 'meta.json'), FILE_MAX_BYTES, {
        path: outPath,
        groups: ['subagents', 'agent'],
        list: omissions,
      });
      if (raw === null) continue;
      take(budget, files, {
        path: outPath,
        groups: ['subagents', 'agent'],
        format: 'json',
        raw,
        label: `Subagent ${shortId(link.childId)}, meta.json`,
        messages: false,
      });
    }
  }
  const parentDetail = parentDetailRef.current;
  return {
    files,
    model: parentDetail?.session.model ?? null,
    subagents: kept,
    sessionIds,
    rewindCuts,
    traceRecords: traces.records,
    turnSummaries,
    ...(parentDetail?.contextUsed !== undefined ? { contextUsed: parentDetail.contextUsed } : {}),
    ...(parentDetail?.endUsed !== undefined ? { endUsed: parentDetail.endUsed } : {}),
    ...(parentDetail?.transcriptError !== undefined ? { transcriptError: parentDetail.transcriptError } : {}),
    omissions,
    rewoundChildIds: [...rewound],
  };
}
