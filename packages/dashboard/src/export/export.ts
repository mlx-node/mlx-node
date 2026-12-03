/**
 * Export for debug on the database worker: the snapshot of a session, its scan, and the zip saved from it.
 */

import { createHash, randomUUID } from 'node:crypto';
import { closeSync, existsSync, linkSync, mkdirSync, openSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, sep } from 'node:path';

import type { AgentSessionsReader, SessionRef } from '../agent-sessions/reader.js';
import type { DashboardDb } from '../db/open.js';
import { collectSession, type SessionPick } from './collect.js';
import {
  AGENT_KINDS,
  isCredentialSpan,
  ruleSpans,
  type AgentKind,
  type FindingKind,
  type RuleNames,
} from './detect.js';
import { FindingTable, type Finding, type RedactContext } from './findings.js';
import { PictureBox, processFile, type SnapFile } from './process.js';
import { scrubOf, type ScrubSystem } from './scrub.js';
import {
  EXPORT_GROUPS,
  FINDINGS_SHOWN_MAX,
  type ExportCheckRun,
  type ExportExtra,
  type ExportFinding,
  type ExportGroup,
  type ExportGroupInfo,
  type ExportScanResponse,
  type ExportSaveResponse,
  type PersonalScan,
} from './types.js';
import { writeZip, type ZipEntry } from './zip.js';

/** What only the transport thread knows: the app's secrets, this computer's names, and the setup facts. */
export interface ExportHostInput {
  needles: string[];
  /** False when a key store did not answer in time or failed: `needles` may miss a key. */
  keysComplete: boolean;
  names: ScrubSystem;
  setup: SetupFacts;
  /** The engine's supervisor as the app sees it, free text already scrubbed; null when it does not answer. */
  engine: EngineFacts | null;
}

export interface EngineFacts {
  status: string;
  supervisor: {
    state: string;
    generation: number;
    streak: number;
    shortLivedFailures: number;
    health: string | null;
    lastExit: { verdict: string; code: number | null; signal: string | null; ageMs: number } | null;
    /** `3`, or `20+` at the supervisor's cap. */
    nativeErrors: string;
    lastNativeError: string | null;
    lastNativeErrorAgeMs: number | null;
    startFailure: string | null;
  } | null;
}

/** The keys the transport thread read again for a save. */
export interface ExportKeys {
  needles: string[];
  complete: boolean;
}

export interface SetupFacts {
  portato: string;
  platform: string;
  release: string;
  arch: string;
  chip: string | null;
  memoryBytes: number | null;
  agent: string | null;
  models: Array<{
    id: string;
    format: string;
    variant: string;
    family: string | null;
    contextTokens: number | null;
  }>;
}

export interface Snapshot {
  id: string;
  sessionId: string;
  takenAt: number;
  files: SnapFile[];
  subagents: number;
  host: ExportHostInput;
  /** The scan's findings: a kept id names one of these. */
  table: FindingTable;
  /** The privacy-filter layer's state at the scan; null before it. */
  personal: PersonalScan | null;
  /** The session's own ids: never taken for a token. */
  knownIds: ReadonlySet<string>;
  /** The session's model, from its files. */
  model: string | null;
}

const SNAPSHOTS_KEPT = 2;
const SNAPSHOT_TTL_MS = 30 * 60 * 1000;

/** The worker's snapshots: the two newest, each for half an hour. */
export class SnapshotStore {
  private readonly snapshots = new Map<string, Snapshot>();

  private readonly now: () => number;

  constructor(now: () => number = Date.now) {
    this.now = now;
  }

  put(snapshot: Snapshot): void {
    this.prune();
    this.snapshots.set(snapshot.id, snapshot);
    while (this.snapshots.size > SNAPSHOTS_KEPT) {
      const oldest = this.snapshots.keys().next().value;
      if (oldest === undefined) break;
      this.snapshots.delete(oldest);
    }
  }

  get(id: string): Snapshot | null {
    this.prune();
    return this.snapshots.get(id) ?? null;
  }

  private prune(): void {
    const now = this.now();
    for (const [id, snapshot] of this.snapshots) {
      if (now - snapshot.takenAt > SNAPSHOT_TTL_MS) this.snapshots.delete(id);
    }
  }
}

function ruleNames(names: ScrubSystem): RedactContext['names'] {
  const scrub = scrubOf(names, []);
  return { homes: scrub.homes, user: scrub.user, hosts: scrub.host };
}

const ENGINE_ERRORS_SHOWN = 10;

/** The newest failed engine requests of any session: what failed and where, no text of a request. */
function engineErrors(db: DashboardDb): Array<Record<string, unknown>> {
  const rows = db.sqlite
    .prepare(
      `SELECT ts, model_key, error_kind, fail_phase, endpoint, dispatch, duration_ms FROM traces WHERE outcome = 'error' ORDER BY ts DESC LIMIT ${String(ENGINE_ERRORS_SHOWN)}`,
    )
    .all() as Array<Record<string, unknown>>;
  return rows.map((row) => ({
    at: typeof row.ts === 'number' ? new Date(row.ts).toISOString() : null,
    model: row.model_key ?? null,
    kind: row.error_kind ?? null,
    phase: row.fail_phase ?? null,
    endpoint: row.endpoint ?? null,
    dispatch: row.dispatch ?? null,
    durationMs: typeof row.duration_ms === 'number' ? Math.round(row.duration_ms) : null,
  }));
}

function setupFile(
  host: ExportHostInput,
  origin: string,
  model: string | null,
  errors: Array<Record<string, unknown>>,
): SnapFile {
  const s = host.setup;
  const known = model === null ? undefined : s.models.find((m) => m.id === model);
  const setup = {
    portato: s.portato,
    os: { platform: s.platform, release: s.release, arch: s.arch },
    chip: s.chip,
    memoryBytes: s.memoryBytes,
    agent: s.agent,
    session: { mode: origin, model },
    model:
      known === undefined
        ? null
        : {
            id: known.id,
            format: known.format,
            variant: known.variant,
            family: known.family,
            contextWindow: known.contextTokens,
          },
    engine: host.engine === null ? null : { ...host.engine, recentErrors: errors },
  };
  return {
    path: 'setup.json',
    groups: ['setup'],
    format: 'json',
    raw: JSON.stringify(setup),
    label: 'setup.json',
    messages: false,
  };
}

export interface SnapshotSources {
  agentSessions: AgentSessionsReader;
  chatSessions: AgentSessionsReader;
  dash: DashboardDb;
  /** The Work conversations of the user's agent home. */
  workIds: ReadonlySet<string>;
  now?: () => number;
}

/** The session's snapshot, or null when neither agent home holds it. */
export function takeSnapshot(sources: SnapshotSources, sessionId: string, host: ExportHostInput): Snapshot | null {
  let pick: SessionPick | null = null;
  let origin = 'agent';
  for (const reader of [sources.agentSessions, sources.chatSessions]) {
    const index = reader.scan();
    const ref: SessionRef | undefined = index.sessions.get(sessionId);
    if (ref !== undefined) {
      pick = { reader, index, ref };
      origin = reader === sources.chatSessions ? 'chat' : sources.workIds.has(sessionId) ? 'work' : 'agent';
      break;
    }
  }
  if (pick === null) return null;
  const collected = collectSession(pick, sources.dash);
  const files = [...collected.files, setupFile(host, origin, collected.model, engineErrors(sources.dash))];
  const snapshot: Snapshot = {
    id: randomUUID(),
    sessionId,
    takenAt: (sources.now ?? Date.now)(),
    files,
    subagents: collected.subagents,
    host,
    table: new FindingTable(),
    personal: null,
    knownIds: knownIds(files, sessionId, ruleNames(host.names)),
    model: collected.model,
  };
  return snapshot;
}

const KNOWN_IDS_MAX = 100_000;

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function addId(value: unknown, out: Set<string>): void {
  if (typeof value === 'string' && value.length > 0 && out.size < KNOWN_IDS_MAX) out.add(value);
}

function parseLine(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/** The tool call ids of one record, from the places the agent's own schema puts them; never from a tool's output. */
function recordIds(file: SnapFile, record: unknown, out: Set<string>): void {
  if (!isObject(record)) return;
  if (file.format === 'updates') {
    const params = isObject(record.params) ? record.params : record;
    if (isObject(params.update)) addId(params.update.toolCallId, out);
    return;
  }
  const name = file.path.split('/').at(-1);
  if (name === 'chat_history.jsonl') {
    addId(record.tool_call_id, out);
    if (Array.isArray(record.tool_calls)) for (const call of record.tool_calls) if (isObject(call)) addId(call.id, out);
  } else if (name === 'events.jsonl') {
    addId(record.tool_call_id, out);
  } else if (name === 'traces.jsonl') {
    addId(record.trace_id, out);
  }
}

/**
 * The ids the session itself names, from known places only: its id and its subagents' (their folders), the tool call
 * ids of its records (`toolCallId` of an update, `tool_calls[].id` and `tool_call_id` of the chat history,
 * `tool_call_id` of an event), its command logs' names (one per tool call), its trace ids, and the temp folder. A value
 * also seen where a credential sits (a secret field, an auth header, a login in a link, a known token prefix) is left
 * out: it is never exempt.
 */
export function knownIds(files: readonly SnapFile[], sessionId: string, names: RuleNames): Set<string> {
  const out = new Set<string>([sessionId]);
  // The per-user temp folder (`/var/folders/n9/<id>/T` on macOS): Work's commands name it often.
  for (const part of tmpdir().split(sep)) if (part.length > 0) out.add(part);
  for (const file of files) {
    const parts = file.path.split('/');
    for (let i = 0; i + 1 < parts.length; i++) if (parts[i] === 'subagents') out.add(parts[i + 1]!);
    const name = parts.at(-1) ?? '';
    if (parts.at(-2) === 'terminal' && name.endsWith('.log')) out.add(name.slice(0, -'.log'.length));
    if (file.format === 'text' || file.format === 'json') continue;
    for (const text of file.raw.split('\n')) {
      if (out.size >= KNOWN_IDS_MAX) break;
      if (text.trim() !== '') recordIds(file, parseLine(text), out);
    }
  }
  for (const file of files) {
    for (const span of ruleSpans(file.raw, names, { shapes: true })) {
      if (out.has(span.value) && isCredentialSpan(span)) out.delete(span.value);
    }
  }
  return out;
}

function context(
  snapshot: Snapshot,
  table: FindingTable,
  extras: readonly ExportExtra[],
  redacted: RedactContext['redacted'],
  needles: readonly string[] = snapshot.host.needles,
): RedactContext {
  return {
    needles,
    names: ruleNames(snapshot.host.names),
    extras: extras.map((e) => ({ text: e.text, kind: e.kind })),
    table,
    redacted,
    counts: new Map(),
    known: snapshot.knownIds,
  };
}

/** The privacy-filter layer's state: a checkpoint in the models folder cannot run here either. */
export function personalScan(modelsDir: string): PersonalScan {
  return existsSync(join(modelsDir, 'privacy-filter', 'config.json'))
    ? { status: 'not-available' }
    : { status: 'not-installed' };
}

function bytesOf(text: string): number {
  return Buffer.byteLength(text, 'utf8');
}

/** Lets the worker answer other requests between two files of a long scan or save. */
function turn(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

/**
 * Every file searched once; the findings, the group sizes and the pictures counted. A file counts in every content it
 * needs (a subagent's command log in Subagents and in Command output), as the save picks it only when all are on.
 */
export async function scanSnapshot(
  snapshot: Snapshot,
  personal: PersonalScan,
): Promise<Omit<ExportScanResponse, 'check'>> {
  snapshot.personal = personal;
  const ctx = context(snapshot, snapshot.table, [], null);
  const pictures = new PictureBox(false);
  const sizes = new Map<ExportGroup, ExportGroupInfo>(EXPORT_GROUPS.map((id) => [id, { id, bytes: 0, files: 0 }]));
  for (const file of snapshot.files) {
    processFile(file, { ctx, pictures });
    for (const group of file.groups) {
      const info = sizes.get(group as ExportGroup);
      if (info === undefined) continue;
      info.bytes += bytesOf(file.raw);
      info.files += 1;
    }
    await turn();
  }
  const box = sizes.get('pictures')!;
  box.files = pictures.count();
  box.bytes = pictures.bytes();
  const all = snapshot.table.list();
  const findings: ExportFinding[] = all.slice(0, FINDINGS_SHOWN_MAX).map((f) => ({
    id: f.id,
    kind: f.kind,
    where: f.where,
    preview: f.preview,
    count: f.count,
    groups: [...f.groups].map((g) => g.split('+') as ExportGroup[]),
    locked: f.kind === 'secret',
  }));
  return {
    snapshot: snapshot.id,
    sessionId: snapshot.sessionId,
    groups: [...sizes.values()],
    subagents: snapshot.subagents,
    pictures: pictures.count(),
    findings,
    moreFindings: Math.max(0, all.length - FINDINGS_SHOWN_MAX),
    personal,
    model: snapshot.model,
    keys: { complete: snapshot.host.keysComplete },
  };
}

const CHECK_TEXT_MAX = 4 * 1024 * 1024;

/**
 * The text "Ask the model to check" reads: the session's readable transcripts with every finding of the scan replaced
 * (the app's keys too), so no secret reaches the model; at most 4 MiB of it. `total`: the length of all of them, so the
 * share read is told against the whole. The raw records, the agent files and the command output are never sent.
 */
export async function checkText(snapshot: Snapshot): Promise<{ text: string; total: number }> {
  const ctx = context(snapshot, new FindingTable(), [], () => true);
  const pictures = new PictureBox(false);
  const parts: string[] = [];
  let size = 0;
  let total = 0;
  for (const file of snapshot.files) {
    if (!file.path.endsWith('transcript.md')) continue;
    const body = processFile(file, { ctx, pictures });
    const text = file.path === 'conversation/transcript.md' ? body : `# ${file.label}\n\n${body}`;
    total += text.length + (total > 0 ? 2 : 0);
    if (size < CHECK_TEXT_MAX) {
      parts.push(text);
      size += text.length;
    }
    await turn();
  }
  return { text: parts.join('\n\n').slice(0, CHECK_TEXT_MAX), total };
}

function picked(file: SnapFile, contents: ReadonlySet<ExportGroup>): boolean {
  return file.groups.every((group) => contents.has(group as ExportGroup));
}

/** `portato-debug-<YYYYMMDD-HHMM>-<8 of the id>.zip`, local time. */
export function exportName(sessionId: string, now: number, n = 1): string {
  const d = new Date(now);
  const two = (v: number): string => String(v).padStart(2, '0');
  const stamp = `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}-${two(d.getHours())}${two(d.getMinutes())}`;
  let short = '';
  for (const ch of sessionId) {
    const code = ch.charCodeAt(0);
    if ((code >= 48 && code <= 57) || (code >= 97 && code <= 122) || (code >= 65 && code <= 90)) short += ch;
    if (short.length === 8) break;
  }
  return `portato-debug-${stamp}-${short}${n > 1 ? `-${n}` : ''}.zip`;
}

const PERSONAL_WHY: Record<PersonalScan['status'], string> = {
  'not-installed': 'The privacy filter model is not in the models folder.',
  'not-available':
    'The privacy filter model is in the models folder, but it needs the native addon, which the Control Panel process does not load.',
};

const KIND_WORDS: Record<FindingKind, string> = {
  secret: 'keys and tokens the app holds',
  token: 'token-shaped values',
  secret_field: 'values of secret-named fields',
  email: 'emails',
  url_credentials: 'credentials in urls',
  home: 'home folder (written as ~)',
  user: 'user name (written as <user>)',
  host: 'computer name (written as <host>)',
  path: 'paths outside the home folder',
  name: 'names the model found',
  codename: 'code names the model found',
  hostname: 'host names the model found',
  code: 'code the model found',
  other: 'other text the model found',
};

function readme(
  snapshot: Snapshot,
  files: readonly string[],
  counts: ReadonlyMap<FindingKind, number>,
  kept: number,
  check: ExportCheckRun | null,
  keysComplete: boolean,
): string {
  const lines = [
    '# Portato debug export',
    '',
    'Read every file before you share this zip. It holds the conversation you picked, as the app stored it.',
    'The checks below cannot find everything. Only you can tell what is private.',
    '',
    `Session: ${snapshot.sessionId}`,
    `Taken: ${new Date(snapshot.takenAt).toISOString()}`,
    `Portato: ${snapshot.host.setup.portato}`,
    '',
    '## Redacted',
    '',
  ];
  const kinds = [...counts.entries()].filter(([, n]) => n > 0);
  if (kinds.length === 0) lines.push('Nothing.');
  for (const [kind, n] of kinds) lines.push(`- ${KIND_WORDS[kind]}: ${n}`);
  lines.push('', `Kept as they are, by your choice: ${kept}.`, '', '## Checks', '');
  lines.push(
    keysComplete
      ? '- Keys and tokens the app holds: always redacted.'
      : '- Keys and tokens the app holds: the app could not read all of them, so some may still be here. Check the files for keys before you share them.',
  );
  lines.push(
    '- Rules (token shapes, secret fields, emails, credentials in urls, home, user and computer names, private paths): run.',
  );
  lines.push(
    `- Personal data scan (people, emails, phones, addresses; never keys or tokens): not run. ${PERSONAL_WHY[snapshot.personal?.status ?? 'not-installed']}`,
  );
  lines.push(
    check === null
      ? '- Model check: not run.'
      : `- Model check: ${check.model} read ${Math.floor(check.share * 100)}% of the readable transcripts. It did not read the raw records, the agent files or the command output. What it named was redacted unless you kept it.`,
  );
  lines.push('', '## Files', '');
  for (const file of files) lines.push(`- ${file}`);
  lines.push('');
  return lines.join('\n');
}

function isAgentKind(value: string): value is AgentKind {
  return (AGENT_KINDS as readonly string[]).includes(value);
}

/**
 * The zip of a snapshot with the user's choices, written into `dir` under a name that is not taken. The keys read again
 * for the save join the scan's: a key the scan could not read is still taken out.
 */
export async function saveExport(
  snapshot: Snapshot,
  choice: {
    contents: readonly ExportGroup[];
    keep: readonly string[];
    extra: readonly ExportExtra[];
    check: ExportCheckRun | null;
  },
  keys: ExportKeys,
  dir: string,
  now: number,
): Promise<Omit<ExportSaveResponse, 'canReveal'>> {
  const needles = [...new Set([...snapshot.host.needles, ...keys.needles])];
  const keysComplete = keys.complete || snapshot.host.keysComplete;
  const contents = new Set(choice.contents);
  const keepIds = new Set(choice.keep);
  const kept = new Set<string>();
  for (const f of snapshot.table.list()) if (keepIds.has(f.id) && f.kind !== 'secret') kept.add(keyOf(f));
  const extras = choice.extra.filter((e) => isAgentKind(e.kind));
  const table = new FindingTable();
  const ctx = context(snapshot, table, extras, (f) => f.kind === 'secret' || !kept.has(keyOf(f)), needles);
  const pictures = new PictureBox(contents.has('pictures'));
  const entries: ZipEntry[] = [];
  for (const file of snapshot.files) {
    if (!picked(file, contents)) continue;
    entries.push({ name: file.path, data: Buffer.from(processFile(file, { ctx, pictures }), 'utf8') });
    await turn();
  }
  for (const picture of pictures.list()) entries.push({ name: picture.path, data: picture.bytes });
  const redactions: Partial<Record<FindingKind, number>> = {};
  for (const [kind, n] of ctx.counts) redactions[kind] = n;
  const manifest = {
    exportedAt: new Date(now).toISOString(),
    takenAt: new Date(snapshot.takenAt).toISOString(),
    portato: snapshot.host.setup.portato,
    sessionId: snapshot.sessionId,
    contents: EXPORT_GROUPS.filter((g) => contents.has(g)),
    files: entries.map((e) => ({
      path: e.name,
      bytes: e.data.length,
      sha256: createHash('sha256').update(e.data).digest('hex'),
    })),
    redactions,
  };
  const listed = entries.map((e) => e.name);
  const head: ZipEntry[] = [
    {
      name: 'README.md',
      data: Buffer.from(readme(snapshot, listed, ctx.counts, kept.size, choice.check, keysComplete), 'utf8'),
    },
    { name: 'manifest.json', data: Buffer.from(`${JSON.stringify(manifest, null, 2)}\n`, 'utf8') },
  ];
  const zip = writeZip([...head, ...entries], now);
  const saved = saveFile(dir, zip, (n) => exportName(snapshot.sessionId, now, n));
  return { ...saved, bytes: zip.length, redactions, keysComplete };
}

function errCode(err: unknown): string | undefined {
  return (err as NodeJS.ErrnoException).code;
}

function removeQuietly(path: string): void {
  try {
    unlinkSync(path);
  } catch {
    // Already gone.
  }
}

/**
 * Writes `data` whole under the first free name `nameOf(1)`, `nameOf(2)`, …: first into a hidden temp file in the same
 * folder (no `portato-debug-*.zip` name, so nothing lists or reveals it), then linked to the name, which never replaces
 * a file there. A failed write leaves neither file. Where the folder takes no hard links, the name is claimed with an
 * empty file first and the temp file renamed over it. `write` is for tests.
 */
export function saveFile(
  dir: string,
  data: Buffer,
  nameOf: (n: number) => string,
  write: (path: string, data: Buffer) => void = (path, bytes) => writeFileSync(path, bytes, { flag: 'wx' }),
): { path: string; name: string } {
  mkdirSync(dir, { recursive: true });
  const temp = join(dir, `.portato-export-${randomUUID()}.part`);
  try {
    write(temp, data);
    for (let n = 1; n < 1000; n++) {
      const name = nameOf(n);
      const path = join(dir, name);
      try {
        linkSync(temp, path);
        return { path, name };
      } catch (err) {
        if (errCode(err) === 'EEXIST') continue;
        if (errCode(err) !== 'EPERM' && errCode(err) !== 'ENOTSUP' && errCode(err) !== 'EXDEV') throw err;
      }
      try {
        closeSync(openSync(path, 'wx'));
      } catch (err) {
        if (errCode(err) === 'EEXIST') continue;
        throw err;
      }
      try {
        renameSync(temp, path);
      } catch (err) {
        removeQuietly(path);
        throw err;
      }
      return { path, name };
    }
    throw new Error('No free file name.');
  } finally {
    removeQuietly(temp);
  }
}

function keyOf(f: Finding): string {
  return `${f.kind}\u0000${f.value}`;
}
