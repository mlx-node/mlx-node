// Writes src/data/portato-run.json: the three conversations the site's Portato mocks draw, read with the app's own
// session reader from the session files of a capture run, plus the catalog entry of the model the run used.
//
//   oxnode scripts/record-portato-run.ts --home <capture home> --manifest <manifest.json> [--texts <texts folder>]
//
// `--home` is the scratch home the capture's Portato ran with (it holds `.mlx-node/chat` and `.mlx-agent`),
// `--manifest` the capture manifest (conversation ids, capture times, the stats lines and thought rows the pictures
// showed), `--texts` the folder with the capture's page text (the Work thought rows are checked against it).
//
// Patches, and nothing else (entry text, tool input and output, token counts and times stay as recorded, except for
// the folder in 4):
// 1. Thought times. The reader marks a thought as timed only from live lines; on disk the time is lost. Each thought
//    gets `timed: true` and `endTs = ts + n`, n from the capture's page text (THOUGHT_MS below).
// 2. A `card` on the Work "allowed" mark. The card lived in memory only; it draws the file line above the diff.
// 3. Only what the mocks draw is written: no session folder (`cwd`), no summary, no resume command; thought text is
//    blanked (the mocks draw thoughts closed, by their time only); the Work run starts at the answer "Found a bug.",
//    the slice its mocks draw, with only the edit's "allowed" mark. A tool entry keeps the fields of TOOL_FIELDS, and
//    its `output` only on the row the mocks draw open (the edit): a closed row never shows its output.
// 4. The Work folder. The capture ran in `/private/var/tmp/todo-lib` (WORK_FOLDER), a temp folder outside the scratch
//    home, and the app showed that path as is. Every string written (the folder field, tool titles, inputs, outputs,
//    edit paths, the mark's card) has WORK_FOLDER replaced with the placeholder `/path/to/todo-lib` (SHOWN_FOLDER).
//    Nothing else in those strings changes. The placeholder stays absolute because the app names a file inside the
//    folder relative to it only when both are absolute (`relativeTo`, work-tools.ts): the Edited row keeps reading
//    `src/slugify.js`. A `~/` form would turn that row into the full path, and a home path would hold a user name.
//
// The script fails when a stats line or a thought row differs from the capture, when a tool entry holds a field it
// does not know, or when the output holds a home path, the user's name or e-mail, or a scratch path.
import { execFileSync } from 'node:child_process';
import { readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { homedir, userInfo } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { catalogBuildSlug, catalogDraftSlug, MODEL_CATALOG } from '../../packages/agent/src/catalog.ts';
import { AgentSessionsReader } from '../../packages/dashboard/src/agent-sessions/reader.ts';
import type { TranscriptEntry, TurnMetric } from '../../packages/dashboard/src/agent-sessions/types.ts';
import { markOf, readPermissionLines } from '../../packages/dashboard/src/chat/permission-log.ts';
import type { PermissionMark } from '../../packages/dashboard/src/chat/types.ts';
import { thoughtDuration, turnStats } from '../../packages/dashboard/ui/src/lib/chat-turns.ts';
import { formatDuration } from '../../packages/dashboard/ui/src/lib/format.ts';
import type { CatalogBuildItem, CatalogItem } from '../../packages/dashboard/ui/src/lib/types.ts';

const OUT = fileURLToPath(new URL('../src/data/portato-run.json', import.meta.url));
const WORK_FOLDER = '/private/var/tmp/todo-lib';
/** What the mocks show for WORK_FOLDER (patch 4). check-portato-mock holds the same pair. */
const SHOWN_FOLDER = '/path/to/todo-lib';
const MODEL_LABEL = 'Qwen3.8-27B';

/** Thought times in ms, in order, read off the capture's page text ("Thought for 857 ms"). */
const THOUGHT_MS = {
  typescript: [857],
  python: [3150],
  work: [484, 127, 5000, 2650, 884, 119],
} as const;

/** Capture name in the manifest, agent home under `--home`, reader origin. */
const SOURCES = {
  typescript: { capture: 'chat', agentHome: '.mlx-node/chat/chat-agent', origin: 'chat', mode: 'chat' },
  python: { capture: 'chat-python', agentHome: '.mlx-node/chat/chat-agent', origin: 'chat', mode: 'chat' },
  work: { capture: 'work', agentHome: '.mlx-agent', origin: undefined, mode: 'work' },
} as const;

type Name = keyof typeof SOURCES;

interface Capture {
  name: string;
  url: string;
  capturedAt: { light: string };
  state: { stats: string | null; thought: string | null };
}

function fail(message: string): never {
  console.error(`record-portato-run: ${message}`);
  process.exit(1);
}

function args(): { home: string; manifest: string; texts: string | null } {
  const out: Record<string, string> = {};
  const list = process.argv.slice(2);
  for (let i = 0; i < list.length; i += 2) {
    const key = list[i];
    const value = list[i + 1];
    if (key === undefined || !key.startsWith('--') || value === undefined) fail(`bad arguments: ${list.join(' ')}`);
    out[key.slice(2)] = value;
  }
  if (out.home === undefined || out.manifest === undefined) fail('--home and --manifest are required');
  return { home: out.home, manifest: out.manifest, texts: out.texts ?? null };
}

/** The `c` parameter of a capture url (`/chat?c=<id>`), read by hand. */
function conversationId(url: string): string {
  const query = url.indexOf('?');
  if (query === -1) fail(`no query in ${url}`);
  for (const part of url.slice(query + 1).split('&')) {
    const eq = part.indexOf('=');
    if (eq !== -1 && part.slice(0, eq) === 'c') return decodeURIComponent(part.slice(eq + 1));
  }
  fail(`no conversation id in ${url}`);
}

function quiet(command: string, list: string[]): string | null {
  try {
    const text = execFileSync(command, list, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    return text === '' ? null : text;
  } catch {
    return null;
  }
}

/** Words no recorded file may hold: this machine's home, user and git identity, and scratch-path markers. */
function bannedWords(home: string): string[] {
  const words = new Set<string>(['/Users/', '/home/', '/private/tmp/', 'scratchpad', 'live-home', 'Volumes/']);
  const add = (word: string | null | undefined): void => {
    if (word !== null && word !== undefined && word.length >= 3) words.add(word);
  };
  add(homedir());
  add(userInfo().username);
  add(quiet('git', ['config', 'user.name']));
  add(quiet('git', ['config', 'user.email']));
  add(home);
  try {
    add(realpathSync(home));
  } catch {
    // The home is read below; a missing one fails there.
  }
  if (typeof process.getuid === 'function') add(`claude-${process.getuid()}`);
  return [...words];
}

type Thinking = Extract<TranscriptEntry, { kind: 'thinking' }>;

/**
 * The tool entry fields the mocks draw (the app's WorkRow reads them). A field outside this list and `output` fails the
 * run: the mocks might draw it, so add it here only after checking the picture. check-portato-mock holds the same list.
 */
const TOOL_FIELDS = new Set(['kind', 'ts', 'id', 'name', 'title', 'status', 'endTs', 'input', 'edits']);

/** An entry as the mocks draw it: a thought without its text, a tool call without the fields no mock reads. */
function drawnEntry(entry: TranscriptEntry, openCall: string | null): TranscriptEntry {
  if (entry.kind === 'thinking') return { ...entry, text: '' };
  if (entry.kind !== 'tool') return entry;
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(entry)) {
    if (TOOL_FIELDS.has(key) || (key === 'output' && entry.id === openCall)) out[key] = value;
    else if (key !== 'output') fail(`tool call ${entry.id} has a field the recorder does not know: ${key}`);
  }
  return out as TranscriptEntry;
}

const isNameChar = (ch: string | undefined): boolean =>
  ch !== undefined &&
  ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || '_.-'.includes(ch));

/** Patch 4: every string with WORK_FOLDER (as a whole path segment) replaced with SHOWN_FOLDER. */
function showFolder(value: unknown): unknown {
  if (typeof value === 'string') {
    const parts = value.split(WORK_FOLDER);
    for (const part of parts.slice(1)) {
      if (isNameChar(part[0])) fail(`a string holds ${WORK_FOLDER} followed by "${part[0]}"`);
    }
    return parts.join(SHOWN_FOLDER);
  }
  if (Array.isArray(value)) return value.map(showFolder);
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, showFolder(item)]));
  }
  return value;
}

function patchThoughts(name: Name, entries: TranscriptEntry[]): TranscriptEntry[] {
  const times = THOUGHT_MS[name];
  const thoughts = entries.filter((entry): entry is Thinking => entry.kind === 'thinking');
  if (thoughts.length !== times.length) fail(`${name}: ${thoughts.length} thoughts, ${times.length} recorded times`);
  let n = 0;
  return entries.map((entry) => {
    if (entry.kind !== 'thinking') return entry;
    const ms = times[n];
    n += 1;
    if (ms === undefined) fail(`${name}: thought ${n} has no time`);
    return { ...entry, timed: true, endTs: entry.ts + ms };
  });
}

/** The "for 484 ms" rows of the capture's Work page text, in order. */
function workThoughtRows(texts: string): string[] {
  const text = readFileSync(join(texts, 'work-t1-light.txt'), 'utf8');
  const lines = text.split('\n');
  const out: string[] = [];
  for (let i = 0; i + 1 < lines.length; i += 1) {
    if (lines[i] === 'Thought' && lines[i + 1]!.startsWith(' for ')) out.push(lines[i + 1]!.slice(' for '.length));
  }
  return out;
}

function stats(entries: readonly TranscriptEntry[], turns: readonly TurnMetric[]): string {
  const end = entries.find((entry) => entry.kind === 'turn-end') ?? null;
  const metric = turns[0] ?? null;
  // turnStats reads the end's elapsed time only when the metric has none.
  return turnStats(metric, end as Parameters<typeof turnStats>[1]).join(' · ');
}

function catalogEntry(): CatalogItem {
  const entry = MODEL_CATALOG.find((item) => item.label === MODEL_LABEL);
  if (entry === undefined) fail(`${MODEL_LABEL} is not in MODEL_CATALOG`);
  const builds: CatalogBuildItem[] = entry.builds.map((build, index) => {
    // The capture's Models page: the first build installed ("UD-Q4_K_XL installed"), the second not.
    const installed = index === 0;
    const item: CatalogBuildItem = {
      id: build.id,
      hfRepo: build.hfRepo,
      sizeGb: build.sizeGb,
      source: build.source,
      slug: catalogBuildSlug(build, 'darwin'),
      installed,
      present: installed,
      heldBy: null,
      blockedByForeignDir: false,
      blocker: null,
      localRevision: null,
      localAssetsRepo: null,
      localAssetsRevision: null,
      located: null,
      listed: installed,
    };
    if (build.note !== undefined) item.note = build.note;
    if (build.included !== undefined) item.included = build.included;
    if (build.assetsRepo !== undefined) item.assetsRepo = build.assetsRepo;
    return item;
  });
  const out: CatalogItem = { label: entry.label, description: entry.description, builds };
  if (entry.isDefault === true) out.isDefault = true;
  if (entry.draft !== undefined) {
    // "DFlash2 · added": the draft is installed beside the build.
    out.draft = {
      label: entry.draft.label,
      hfRepo: entry.draft.hfRepo,
      sizeGb: entry.draft.sizeGb,
      slug: catalogDraftSlug(entry.draft),
      installed: true,
      present: true,
      blockedByForeignDir: false,
      blocker: null,
      localRevision: null,
      ...(entry.draft.autoInstall === true ? { autoInstall: true } : {}),
    };
  }
  return out;
}

function main(): void {
  const { home, manifest: manifestPath, texts } = args();
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as { date: string; captures: Capture[] };
  const conversations: Record<string, unknown> = {};
  const report: string[] = [];

  for (const name of Object.keys(SOURCES) as Name[]) {
    const source = SOURCES[name];
    const capture = manifest.captures.find((item) => item.name === source.capture);
    if (capture === undefined) fail(`no capture ${source.capture} in the manifest`);
    const id = conversationId(capture.url);
    const reader = new AgentSessionsReader({
      agentHome: join(home, source.agentHome),
      origin: source.origin,
      isPidAlive: () => false,
    });
    const detail = reader.detail(id);
    if (detail === null) fail(`${name}: session ${id} not found`);
    const entries = patchThoughts(name, detail.transcript);
    const turns = detail.turns;

    const line = stats(entries, turns);
    if (line !== capture.state.stats) fail(`${name}: stats "${line}", the capture showed "${capture.state.stats}"`);
    const rows = entries
      .filter((entry): entry is Thinking => entry.kind === 'thinking')
      .map((entry) => formatDuration(thoughtDuration(entry)));
    if (capture.state.thought !== null && `Thought for ${rows[0]}` !== capture.state.thought) {
      fail(`${name}: "Thought for ${rows[0]}", the capture showed "${capture.state.thought}"`);
    }
    if (name === 'work' && texts !== null) {
      const shown = workThoughtRows(texts);
      if (shown.join('|') !== rows.join('|'))
        fail(`work thoughts ${rows.join(', ')}, the page showed ${shown.join(', ')}`);
    }
    report.push(`${name}: ${line} | thoughts ${rows.join(', ')}`);

    let kept: TranscriptEntry[] = entries;
    let openCall: string | null = null;
    const conversation: Record<string, unknown> = {
      id,
      title: detail.session.title,
      mode: source.mode,
      entries: null,
      turns,
      contextUsed: detail.contextUsed ?? null,
      updatedAt: Date.parse(detail.session.lastActiveAt),
      now: Date.parse(capture.capturedAt.light),
    };

    if (name === 'work') {
      if (detail.session.cwd !== WORK_FOLDER) fail(`work folder is ${detail.session.cwd}, not ${WORK_FOLDER}`);
      const text = readFileSync(join(home, '.mlx-node/chat/permission', `${id}.jsonl`), 'utf8');
      const place = { home, agentHome: join(home, source.agentHome), cwd: WORK_FOLDER };
      const marks: PermissionMark[] = readPermissionLines(text).map((record) => markOf(record, place));
      const allowed = marks.filter((mark) => mark.kind === 'allowed');
      if (allowed.length !== 1) fail(`work: ${allowed.length} allowed marks, expected 1`);
      const mark = allowed[0]!;
      const edit = entries.find((entry) => entry.kind === 'tool' && entry.id === mark.toolCallId);
      if (edit === undefined || edit.kind !== 'tool' || edit.edits === undefined || edit.edits.length !== 1) {
        fail('work: the allowed mark matches no tool entry with one edit');
      }
      const path = edit.edits[0]!.path;
      const patched = {
        ...mark,
        card: {
          kind: 'permission',
          id: mark.toolCallId,
          toolCallId: mark.toolCallId,
          openedAt: mark.at,
          toolName: edit.name,
          access: 'edit',
          title: edit.title,
          input: edit.input,
          command: null,
          path,
          resolvedPath: null,
          options: [],
          flags: [],
        },
      };
      const tailFrom = entries.findIndex(
        (entry) => entry.kind === 'assistant' && entry.text.trimStart().startsWith('Found a bug.'),
      );
      if (tailFrom === -1) fail('work: no answer starts with "Found a bug."');
      if (entries.indexOf(edit) < tailFrom) fail('work: the edit call comes before the answer "Found a bug."');
      kept = entries.slice(tailFrom);
      openCall = mark.toolCallId;
      conversation.folder = WORK_FOLDER;
      conversation.marks = [patched];
      conversation.editCallId = mark.toolCallId;
    }
    conversation.entries = kept.map((entry) => drawnEntry(entry, openCall));
    conversations[name] = showFolder(conversation);
  }

  const out = {
    recorded: `By scripts/record-portato-run.ts from the session files of the capture of ${manifest.date}.`,
    date: manifest.date,
    conversations,
    catalog: catalogEntry(),
  };
  const json = JSON.stringify(out, null, 2) + '\n';
  const hits = bannedWords(home).filter((word) => json.includes(word));
  if (hits.length > 0) fail(`the output holds ${hits.length} banned word(s); nothing written`);
  if (json.includes(WORK_FOLDER) || json.includes('/var/tmp/'))
    fail('the output holds the capture folder; nothing written');
  writeFileSync(OUT, json);
  for (const line of report) console.log(line);
  console.log(`wrote ${json.length} bytes`);
}

main();
