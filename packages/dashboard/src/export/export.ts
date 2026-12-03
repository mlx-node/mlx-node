/**
 * Export for debug on the database worker: the snapshot of a session, its scan, and the zip saved from it.
 */

import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import type { AgentSessionsReader, SessionRef } from '../agent-sessions/reader.js';
import type { DashboardDb } from '../db/open.js';
import { collectSession, type SessionPick } from './collect.js';
import { AGENT_KINDS, type AgentKind, type FindingKind } from './detect.js';
import { FindingTable, type Finding, type RedactContext } from './findings.js';
import { PictureBox, processFile, type SnapFile } from './process.js';
import { scrubOf, type ScrubSystem } from './scrub.js';
import {
  EXPORT_GROUPS,
  FINDINGS_SHOWN_MAX,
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
  names: ScrubSystem;
  setup: SetupFacts;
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

function setupFile(host: ExportHostInput, origin: string, model: string | null): SnapFile {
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
  const files = [...collected.files, setupFile(host, origin, collected.model)];
  const snapshot: Snapshot = {
    id: randomUUID(),
    sessionId,
    takenAt: (sources.now ?? Date.now)(),
    files,
    subagents: collected.subagents,
    host,
    table: new FindingTable(),
    personal: null,
  };
  return snapshot;
}

function context(
  snapshot: Snapshot,
  table: FindingTable,
  extras: readonly ExportExtra[],
  redacted: RedactContext['redacted'],
): RedactContext {
  return {
    needles: snapshot.host.needles,
    names: ruleNames(snapshot.host.names),
    extras: extras.map((e) => ({ text: e.text, kind: e.kind })),
    table,
    redacted,
    counts: new Map(),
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

/** Every file searched once; the findings, the group sizes and the pictures counted. */
export function scanSnapshot(snapshot: Snapshot, personal: PersonalScan): Omit<ExportScanResponse, 'agent'> {
  snapshot.personal = personal;
  const ctx = context(snapshot, snapshot.table, [], null);
  const pictures = new PictureBox(false);
  const sizes = new Map<ExportGroup, ExportGroupInfo>(EXPORT_GROUPS.map((id) => [id, { id, bytes: 0, files: 0 }]));
  for (const file of snapshot.files) {
    processFile(file, { ctx, pictures });
    const info = sizes.get(file.groups[0] as ExportGroup);
    if (info !== undefined) {
      info.bytes += bytesOf(file.raw);
      info.files += 1;
    }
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
  };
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
  name: 'names the agent found',
  codename: 'code names the agent found',
  hostname: 'host names the agent found',
  code: 'code the agent found',
  other: 'other text the agent found',
};

function readme(
  snapshot: Snapshot,
  files: readonly string[],
  counts: ReadonlyMap<FindingKind, number>,
  kept: number,
  asked: boolean,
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
  lines.push('- Keys and tokens the app holds: always redacted.');
  lines.push(
    '- Rules (token shapes, secret fields, emails, credentials in urls, home, user and computer names, private paths): run.',
  );
  lines.push(
    `- Personal data scan (people, emails, phones, addresses; never keys or tokens): not run. ${PERSONAL_WHY[snapshot.personal?.status ?? 'not-installed']}`,
  );
  lines.push(`- Agent check: ${asked ? 'run; the rows it named were redacted unless you kept them.' : 'not run.'}`);
  lines.push('', '## Files', '');
  for (const file of files) lines.push(`- ${file}`);
  lines.push('');
  return lines.join('\n');
}

function isAgentKind(value: string): value is AgentKind {
  return (AGENT_KINDS as readonly string[]).includes(value);
}

/** The zip of a snapshot with the user's choices, written into `dir` under a name that is not taken. */
export function saveExport(
  snapshot: Snapshot,
  choice: { contents: readonly ExportGroup[]; keep: readonly string[]; extra: readonly ExportExtra[] },
  dir: string,
  now: number,
): Omit<ExportSaveResponse, 'canReveal'> {
  const contents = new Set(choice.contents);
  const keepIds = new Set(choice.keep);
  const kept = new Set<string>();
  for (const f of snapshot.table.list()) if (keepIds.has(f.id) && f.kind !== 'secret') kept.add(keyOf(f));
  const extras = choice.extra.filter((e) => isAgentKind(e.kind));
  const table = new FindingTable();
  const ctx = context(snapshot, table, extras, (f) => f.kind === 'secret' || !kept.has(keyOf(f)));
  const pictures = new PictureBox(contents.has('pictures'));
  const entries: ZipEntry[] = [];
  for (const file of snapshot.files) {
    if (!picked(file, contents)) continue;
    entries.push({ name: file.path, data: Buffer.from(processFile(file, { ctx, pictures }), 'utf8') });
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
      data: Buffer.from(readme(snapshot, listed, ctx.counts, kept.size, extras.length > 0), 'utf8'),
    },
    { name: 'manifest.json', data: Buffer.from(`${JSON.stringify(manifest, null, 2)}\n`, 'utf8') },
  ];
  const zip = writeZip([...head, ...entries], now);
  mkdirSync(dir, { recursive: true });
  for (let n = 1; n < 1000; n++) {
    const name = exportName(snapshot.sessionId, now, n);
    const path = join(dir, name);
    try {
      writeFileSync(path, zip, { flag: 'wx' });
      return { path, name, bytes: zip.length, redactions };
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw err;
    }
  }
  throw new Error('No free file name.');
}

function keyOf(f: Finding): string {
  return `${f.kind}\u0000${f.value}`;
}
