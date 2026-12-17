// Writes src/data/portato-run.json: the conversations the site's Portato mocks draw, read with the app's own session
// reader from the session files of real runs, plus the app's catalog entry of the model the Chat runs used.
//
//   oxnode scripts/record-portato-run.ts --home <capture home> --manifest <manifest.json>
//   oxnode scripts/record-portato-run.ts --only <name> --home <capture home> --page <page text .txt>
//   oxnode scripts/record-portato-run.ts --work <session id> --home <home>
//
// The first form records SOURCES from one capture. `--home` is the scratch home the capture's
// Portato ran with (it holds `.mlx-node/chat` and `.mlx-agent`), `--manifest` the capture manifest (conversation ids,
// capture times, the stats lines and thought rows the pictures showed).
// The second form records the one conversation `<name>` of SOURCES from a later capture and keeps every other part of
// the current JSON as it is. `--page` is that capture's page text of the conversation, and `<page>.meta.json` beside it
// gives the page's url and capture time. The stats line must be a line of the page text, the thought rows must equal
// its "Thought" / " for n" rows, and the user's text and each attachment chip (its name, then "1 page · 144 KB") must
// be lines of it. `dates` in the JSON names the capture of each part.
// The third form records the Work conversation (`work`) from a history session of the owner's machine, not a capture:
// `--home` is the home that holds `.mlx-agent`, `.mlx-node/chat` and `.mlx-node/metrics/traces`. It keeps every other
// part of portato-run.json, and also writes src/data/work-session.json: the same session as the Control Panel's
// session page draws it (the app's session handlers' answers), and the session's model calls from the engine's trace
// lines, which make-control-panel-mock.ts reads. Run `vp fmt` on the JSON files after any form.
// letter and pdf were recorded with the second form from captures of 2026-12-16, whose page texts a script wrote with
// the app's own formatters from the live events. work was recorded with the third form from the woff-build session of 2026-11-26.
//
// Patches, and nothing else (entry text, tool input and output and token counts stay as recorded; the folder changes
// as 4 says, the times of the Work session as 5 says):
// 1. Thought times. The reader marks a thought as timed only from live lines; on disk the time is lost. A capture's
//    thought gets `timed: true` and `endTs = ts + n`, n from the capture's page text (THOUGHT_MS below). A thought of
//    the Work session gets `timed: true` and the span of its reasoning chunks: `ts` the first and `endTs` the last
//    `streaming_reasoning` phase of the session's events.jsonl, the stamps the live app gives a thought.
// 2. Only what the mocks draw is written: no session folder (`cwd`), no summary, no resume command; thought text is
//    blanked (the mocks draw thoughts closed, by their time only); the Work run keeps only WORK_SLICE (one whole turn,
//    and the one call the bento draws open) and the "allowed" marks of those calls. A tool entry keeps the fields of
//    TOOL_FIELDS, and its `output` only on the row the mocks draw open (WORK_SLICE.open): a closed row never shows it. A
//    user entry keeps the fields of USER_FIELDS, and each attachment only what its chip draws (CHIP_FIELDS): a PDF's
//    name, pages, way and size; a picture's type and size. The pages the PDF was sent as (pictures) and a sent picture
//    itself never reach the JSON: the reader gives sizes only, and `chars`, `block` and `picturesRef` are dropped. The
//    site draws a sent picture's tile from its own copy (src/portato/picture-strip.site.ts). The session page (work-session.json) draws no tool text and no answer text: tool entries keep their kind,
//    name, status and times, thoughts and answers their times; prompts and wakes keep their text (the turn titles).
//    The agent's name and the resume command are dropped (the page draws neither for a Work conversation).
// 3. The catalog entry is the one MODEL_LABEL names, with its macOS builds. It is no recording: every form writes it
//    again from the app's catalog, with the first build and the draft installed. The draft goes by its short name
//    ("DFlash2"): with the model's name before it, the card of the bento cuts the draft's size off.
// 4. The Work folder. Every string written has the session's folder (`<home>/workspace/github/woff-build`) replaced
//    with its `~/` form, `~/workspace/github/woff-build` (SHOWN_FOLDER), with or without a trailing slash. Nothing else
//    in those strings changes. The session edits files only through shell commands (no edit, read or list call), so
//    no row names a file relative to the folder (`relativeTo`, work-tools.ts, reads only absolute paths): every row
//    shows its command as the agent wrote it.
// 5. Engine speed. The session ran before PR #456 made Inkling-2-Mini faster. Each model call's prefill and decode
//    are scaled to the current engine by the rule of scripts/engine-scale.ts, and every time of the session is moved
//    by that file's time map: thought spans, entry times, turn ends and lengths, first token times, decode speeds,
//    the turn timeline. Tool time, the time between calls and the token counts stay as recorded. work-session.json
//    keeps each call's recorded figures beside the shown ones, and the turns as recorded, so check-portato-mock can
//    redo the rule.
//
// The script fails when a stats line, a thought row or a chip differs from the capture, when an entry or attachment
// holds a field it does not know, when the session's calls do not match the engine's trace lines, or when the output
// holds a home path, the user's name or e-mail, or a scratch path.
import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { homedir, userInfo } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { catalogBuildSlug, catalogDraftSlug, MODEL_CATALOG } from '../../packages/agent/src/catalog.ts';
import { AgentSessionsReader } from '../../packages/dashboard/src/agent-sessions/reader.ts';
import type { TranscriptEntry, TurnMetric } from '../../packages/dashboard/src/agent-sessions/types.ts';
import type { ApiRequest, WorkerApiContext } from '../../packages/dashboard/src/api/context.ts';
import { handleSessionDetail, handleSessionTimeline } from '../../packages/dashboard/src/api/handlers/sessions.ts';
import { readWorkIndexSync } from '../../packages/dashboard/src/chat/index-file.ts';
import { markOf, readPermissionLines } from '../../packages/dashboard/src/chat/permission-log.ts';
import type { PermissionMark } from '../../packages/dashboard/src/chat/types.ts';
import { openDashboardDb } from '../../packages/dashboard/src/db/open.ts';
import { CHAT, fill } from '../../packages/dashboard/ui/src/lib/chat-strings.ts';
import { thoughtDuration, turnStats } from '../../packages/dashboard/ui/src/lib/chat-turns.ts';
import { formatBytes, formatDuration } from '../../packages/dashboard/ui/src/lib/format.ts';
import type { CatalogBuildItem, CatalogItem } from '../../packages/dashboard/ui/src/lib/types.ts';
import { ENGINE_PR, type Piece, scaleCall, TimeMap, turnDecodeTps } from './engine-scale.ts';

const OUT = fileURLToPath(new URL('../src/data/portato-run.json', import.meta.url));
const MODEL_LABEL = 'Qwen4-35B-A3B';

/** Thought times in ms, in order, read off the capture's page text ("Thought for 857 ms"). */
const THOUGHT_MS = {
  pdf: [19628],
  letter: [4358],
} as const;

/** Capture name in the manifest, agent home under `--home`, reader origin. */
const SOURCES = {
  pdf: { capture: 'chat-pdf', agentHome: '.mlx-node/chat/chat-agent', origin: 'chat', mode: 'chat' },
  letter: { capture: 'chat-letter', agentHome: '.mlx-node/chat/chat-agent', origin: 'chat', mode: 'chat' },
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
  // The site's tsconfig also loads the Workers types, which declare `process` as `any`, so `exit` is not `never` here.
  return process.exit(1) as never;
}

interface Args {
  home: string;
  manifest: string | null;
  only: Name | null;
  page: string | null;
  work: string | null;
}

function args(): Args {
  const out: Record<string, string> = {};
  const list = process.argv.slice(2);
  for (let i = 0; i < list.length; i += 2) {
    const key = list[i];
    const value = list[i + 1];
    if (key === undefined || !key.startsWith('--') || value === undefined) fail(`bad arguments: ${list.join(' ')}`);
    out[key.slice(2)] = value;
  }
  if (out.home === undefined) fail('--home is required');
  if (out.work !== undefined) {
    if (Object.keys(out).length !== 2) fail('--work takes only --home');
    return { home: out.home, manifest: null, only: null, page: null, work: out.work };
  }
  if (out.only === undefined) {
    if (out.manifest === undefined) fail('--manifest is required (or --only <name> --page <page text>)');
    return { home: out.home, manifest: out.manifest, only: null, page: null, work: null };
  }
  if (!Object.hasOwn(SOURCES, out.only)) fail(`--only takes one of ${Object.keys(SOURCES).join(', ')}`);
  if (out.page === undefined) fail('--only needs --page <page text>');
  if (out.manifest !== undefined) fail('--only takes no --manifest');
  return { home: out.home, manifest: null, only: out.only as Name, page: out.page, work: null };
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
const TOOL_FIELDS = new Set([
  'kind',
  'ts',
  'id',
  'name',
  'title',
  'status',
  'endTs',
  'input',
  'edits',
  'task',
  'exitCode',
]);

/** The user entry fields the mocks draw. `picturesRef` is dropped: it names a route a still picture never reads. */
const USER_FIELDS = new Set(['kind', 'ts', 'text', 'promptIndex', 'attachments']);

/** What an attachment chip draws (`sentChips`, attachment-strip.tsx). check-portato-mock holds the same lists. */
const CHIP_FIELDS: Readonly<Record<string, readonly string[]>> = {
  pdf: ['kind', 'name', 'pages', 'way', 'bytes'],
  file: ['kind', 'name', 'bytes'],
  image: ['kind', 'mediaType', 'bytes'],
};

function drawnUser(entry: Extract<TranscriptEntry, { kind: 'user' }>): TranscriptEntry {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(entry)) {
    if (key === 'picturesRef') continue;
    if (!USER_FIELDS.has(key)) fail(`a user entry has a field the recorder does not know: ${key}`);
    out[key] = value;
  }
  if (entry.attachments !== undefined) {
    out.attachments = entry.attachments.map((item) => {
      const fields = CHIP_FIELDS[item.kind];
      if (fields === undefined) fail(`an attachment of kind ${item.kind}, which the recorder does not know`);
      if (item.kind === 'pdf' && item.way !== 'message') fail(`a PDF sent by the ${item.way} way`);
      const chip: Record<string, unknown> = {};
      for (const key of fields) chip[key] = (item as Record<string, unknown>)[key];
      return chip;
    });
  }
  return out as TranscriptEntry;
}

/** An entry as the mocks draw it: a thought without its text, a call or a message without the fields no mock reads. */
function drawnEntry(entry: TranscriptEntry, openCall: string | null): TranscriptEntry {
  if (entry.kind === 'thinking') return { ...entry, text: '' };
  if (entry.kind === 'user') return drawnUser(entry);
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

/** The "for 484 ms" rows of a capture's page text, in order. */
function thoughtRows(text: string): string[] {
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
  const offered = entry.builds.filter((build) => build.platforms === undefined || build.platforms.includes('darwin'));
  const builds: CatalogBuildItem[] = offered.map((build, index) => {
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
    out.draft = {
      label: entry.draft.label.slice(entry.draft.label.lastIndexOf(' ') + 1),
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

/** What a capture showed of one conversation: the manifest's lines, or the whole page text (`--only`). */
interface Shown {
  stats: string | null;
  thought: string | null;
  /** The conversation's page text (`--only`): stats line, thought rows, user text and chips are checked against it. */
  page: string | null;
}

function reader(home: string, source: { agentHome: string; origin: 'chat' | undefined }): AgentSessionsReader {
  return new AgentSessionsReader({
    agentHome: join(home, source.agentHome),
    origin: source.origin,
    isPidAlive: () => false,
  });
}

/** The page text holds each line of the user's text, and each chip's name line followed by its size line. */
function checkUserLines(name: Name, entries: readonly TranscriptEntry[], lines: readonly string[]): void {
  for (const entry of entries) {
    if (entry.kind !== 'user') continue;
    for (const line of entry.text.split('\n')) {
      if (line.trim() !== '' && !lines.includes(line)) fail(`${name}: the page has no line "${line}"`);
    }
    for (const item of entry.attachments ?? []) {
      // A picture's tile draws no text.
      if (item.kind !== 'pdf' && item.kind !== 'file') continue;
      const size = formatBytes(item.bytes);
      const pages = item.kind === 'pdf' ? item.pages : 0;
      const meta =
        item.kind === 'file'
          ? size
          : pages === 1
            ? fill(CHAT.attach.pdfPage, { size })
            : fill(CHAT.attach.pdfPages, { n: pages, size });
      let found = false;
      for (let i = 0; i + 1 < lines.length; i += 1) if (lines[i] === item.name && lines[i + 1] === meta) found = true;
      if (!found) fail(`${name}: the page has no chip "${item.name}" / "${meta}"`);
    }
  }
}

function recordConversation(
  name: Name,
  home: string,
  id: string,
  capturedAt: string,
  shown: Shown,
): { conversation: unknown; report: string } {
  const source = SOURCES[name];
  const detail = reader(home, source).detail(id);
  if (detail === null) fail(`${name}: session ${id} not found`);
  const entries = patchThoughts(name, detail.transcript);
  const turns = detail.turns;

  const line = stats(entries, turns);
  if (shown.stats !== null && line !== shown.stats)
    fail(`${name}: stats "${line}", the capture showed "${shown.stats}"`);
  const rows = entries
    .filter((entry): entry is Thinking => entry.kind === 'thinking')
    .map((entry) => formatDuration(thoughtDuration(entry)));
  if (shown.thought !== null && `Thought for ${rows[0]}` !== shown.thought) {
    fail(`${name}: "Thought for ${rows[0]}", the capture showed "${shown.thought}"`);
  }
  if (shown.page !== null) {
    const page = thoughtRows(shown.page);
    if (page.join('|') !== rows.join('|'))
      fail(`${name}: thoughts ${rows.join(', ')}, the page showed ${page.join(', ')}`);
    const lines = shown.page.split('\n');
    if (!lines.includes(line)) fail(`${name}: stats "${line}" is no line of the page`);
    checkUserLines(name, entries, lines);
  }

  const conversation: Record<string, unknown> = {
    id,
    title: detail.session.title,
    mode: source.mode,
    entries: null,
    turns,
    contextUsed: detail.contextUsed ?? null,
    updatedAt: Date.parse(detail.session.lastActiveAt),
    now: Date.parse(capturedAt),
  };

  conversation.entries = entries.map((entry) => drawnEntry(entry, null));
  return { conversation, report: `${name}: ${line} | thoughts ${rows.join(', ')}` };
}

interface Recorded {
  dates: Record<string, string>;
  conversations: Record<string, unknown>;
  catalog: CatalogItem;
}

type Current = Partial<Recorded> & { date?: string; conversations: Record<string, unknown> };

const readCurrent = (): Current => JSON.parse(readFileSync(OUT, 'utf8')) as Current;

function dateIn(current: Current, part: string): string {
  const date = current.dates?.[part] ?? current.date;
  if (date === undefined) fail(`the current JSON has no date for ${part}`);
  return date;
}

/** The Work conversation of the current JSON, which only the `--work` form records. */
function keepWork(out: Recorded, current: Current): void {
  const kept = current.conversations.work;
  if (kept === undefined) fail('the current JSON has no work to keep');
  out.conversations.work = kept;
  out.dates.work = dateIn(current, 'work');
}

/** The full form: SOURCES from one capture. */
function recordAll(home: string, manifestPath: string): { out: Recorded; report: string[] } {
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as { date: string; captures: Capture[] };
  const captureOf = (name: string): Capture => {
    const capture = manifest.captures.find((item) => item.name === name);
    if (capture === undefined) fail(`no capture ${name} in the manifest`);
    return capture;
  };
  const out: Recorded = { dates: {}, conversations: {}, catalog: catalogEntry() };
  const report: string[] = [];
  for (const name of Object.keys(SOURCES) as Name[]) {
    const capture = captureOf(SOURCES[name].capture);
    const shown: Shown = { stats: capture.state.stats, thought: capture.state.thought, page: null };
    const done = recordConversation(name, home, conversationId(capture.url), capture.capturedAt.light, shown);
    out.conversations[name] = done.conversation;
    out.dates[name] = manifest.date;
    report.push(done.report);
  }
  keepWork(out, readCurrent());
  return { out, report };
}

/** Every part of the current JSON but the ones `fresh` holds. */
function keepRest(current: Current, fresh: Partial<Record<Name | 'work', { conversation: unknown; date: string }>>) {
  const out: Recorded = { dates: {}, conversations: {}, catalog: catalogEntry() };
  for (const part of Object.keys(SOURCES) as Name[]) {
    const done = fresh[part];
    if (done !== undefined) {
      out.conversations[part] = done.conversation;
      out.dates[part] = done.date;
      continue;
    }
    const kept = current.conversations[part];
    if (kept === undefined) fail(`the current JSON has no ${part} to keep`);
    out.conversations[part] = kept;
    out.dates[part] = dateIn(current, part);
  }
  if (fresh.work !== undefined) {
    out.conversations.work = fresh.work.conversation;
    out.dates.work = fresh.work.date;
  } else keepWork(out, current);
  return out;
}

/** The `--only` form: one conversation from a later capture, every other part kept from the current JSON. */
function recordOne(home: string, name: Name, pagePath: string): { out: Recorded; report: string[] } {
  if (!pagePath.endsWith('.txt')) fail('--page is a .txt page text');
  const page = readFileSync(pagePath, 'utf8');
  const meta = JSON.parse(readFileSync(`${pagePath.slice(0, -'.txt'.length)}.meta.json`, 'utf8')) as {
    url: string;
    capturedAt: string;
  };
  const shown: Shown = { stats: null, thought: null, page };
  const done = recordConversation(name, home, conversationId(meta.url), meta.capturedAt, shown);
  const date = meta.capturedAt.slice(0, 'yyyy-mm-dd'.length);
  return { out: keepRest(readCurrent(), { [name]: { conversation: done.conversation, date } }), report: [done.report] };
}

// ---------------------------------------------------------------------------------------------------------------------
// The `--work` form: a history session of the owner's machine.

const WORK_OUT = fileURLToPath(new URL('../src/data/work-session.json', import.meta.url));
/** The session's folder under the home, and the form the pictures show it in (patch 4). check-portato-mock holds it. */
const WORK_SUBPATH = 'workspace/github/woff-build';
const SHOWN_FOLDER = `~/${WORK_SUBPATH}`;
/**
 * The part of the run the Work pictures draw (patch 2): the whole of turn `turn` (the prompt that asks for the
 * merge, the commands, the answer), and the one call `open` names by the end of its command (the `git diff` that shows
 * the change, from turn 1), which the bento draws open with its output.
 */
const WORK_SLICE: { turn: number; open: string } = { turn: 7, open: 'git status --short && git diff' };
/** The turn whose timeline the Control Panel's session page shows. */
const TIMELINE_TURN = 1;
/** The Work picture's clock for its list row: the frozen clock of the Control Panel pictures (2026-11-30 21:30). */
const WORK_NOW = Date.UTC(2026, 10, 30, 21, 30, 0);
/** An engine call and the agent's wait for it start and get their first token within this many ms of each other. */
const MATCH_MS = 1_500;

/** The figures of an engine trace line the rule and the Control Panel's trace rows read; numbers only. */
const CALL_FIELDS = [
  'ts',
  'durationMs',
  'preDispatchMs',
  'slotMs',
  'prepareMs',
  'ttftMs',
  'prefillMs',
  'prefillTokens',
  'promptTokens',
  'cachedTokens',
  'outputTokens',
  'reasoningTokens',
  'decodeTps',
] as const;
/**
 * The speculation figures of the line (the session decoded with the DFlash2 draft): cycles, committed tokens per cycle,
 * drafts kept per cycle, drafts per cycle, and the share of drafts kept at each position. The Control Panel's
 * Speculation tab reads them from the trace rows; tokens are not scaled, so they stay as recorded.
 */
const MTP_FIELDS = ['mtpCycles', 'mtpMeanAccepted', 'mtpMeanDrafts', 'mtpMeanDepth'] as const;
type EngineCall = Record<(typeof CALL_FIELDS)[number] | (typeof MTP_FIELDS)[number], number> & {
  mtpAcceptByPos: number[];
};

const isoOf = (ms: number): string => new Date(ms).toISOString();
const round3 = (value: number): number => Math.round(value * 1000) / 1000;

/** Patch 4: every string with `folder` (as a whole path) in its `~/` form. */
function showFolder(value: unknown, folder: string): unknown {
  if (typeof value === 'string') {
    const parts = value.split(folder);
    for (const part of parts.slice(1)) {
      if (isNameChar(part[0])) fail(`a string holds the folder followed by "${part[0]}"`);
    }
    return parts.join(SHOWN_FOLDER);
  }
  if (Array.isArray(value)) return value.map((item) => showFolder(item, folder));
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, showFolder(item, folder)]));
  }
  return value;
}

function jsonLines(path: string): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [];
  for (const line of readFileSync(path, 'utf8').split('\n')) {
    if (line.trim() === '') continue;
    try {
      out.push(JSON.parse(line) as Record<string, unknown>);
    } catch {
      // A torn last line of a live file.
    }
  }
  return out;
}

/** The reasoning spans of events.jsonl: runs of `streaming_reasoning` phases, first and last stamp. */
function reasoningRuns(path: string): Array<{ from: number; to: number }> {
  const runs: Array<{ from: number; to: number }> = [];
  let open: { from: number; to: number } | null = null;
  for (const event of jsonLines(path)) {
    if (event.type !== 'phase_changed') continue;
    const at = Date.parse(String(event.ts));
    if (event.phase === 'streaming_reasoning') {
      if (open === null) open = { from: at, to: at };
      else open.to = at;
    } else if (open !== null) {
      runs.push(open);
      open = null;
    }
  }
  if (open !== null) runs.push(open);
  return runs;
}

/** The engine's trace lines of `model` from `from` to `to`, read from the day files of those dates. */
function engineCalls(dir: string, model: string, from: number, to: number): EngineCall[] {
  const days = new Set([isoOf(from).slice(0, 10), isoOf(to).slice(0, 10)]);
  const out: EngineCall[] = [];
  for (const name of readdirSync(dir).sort()) {
    if (!days.has(name.slice(0, 10)) || !name.endsWith('.jsonl')) continue;
    for (const line of jsonLines(join(dir, name))) {
      if (line.modelId !== model || typeof line.ts !== 'number' || line.outcome !== 'ok') continue;
      const call = {} as EngineCall;
      for (const key of [...CALL_FIELDS, ...MTP_FIELDS]) {
        const value = line[key];
        if (typeof value !== 'number' || !Number.isFinite(value)) fail(`a trace line has no number ${key}`);
        call[key] = value;
      }
      const byPos = line.mtpAcceptByPos;
      if (!Array.isArray(byPos) || byPos.some((rate) => typeof rate !== 'number' || !Number.isFinite(rate)))
        fail('a trace line has no mtpAcceptByPos list');
      call.mtpAcceptByPos = byPos as number[];
      const start = call.ts - call.durationMs;
      if (start >= from && call.ts <= to) out.push(call);
    }
  }
  return out.sort((a, b) => a.ts - b.ts);
}

type Span = Record<string, unknown> & { kind: string; startMs: number; endMs: number; lane: string };
interface Timeline {
  range: { startMs: number; turnStartMs: number; endMs: number; lastEventMs: number | null };
  lanes: Array<Record<string, unknown> & { id: string; tokenReports?: Array<{ atMs: number; tokens: number }> }>;
  spans: Span[];
  [key: string]: unknown;
}

/** One model call as the agent saw it: its wait for the first token and the spans it generated. */
interface AgentCall {
  turn: number;
  from: number;
  first: number;
  generate: Array<{ from: number; to: number }>;
}

function agentCalls(timelines: readonly Timeline[]): AgentCall[] {
  const out: AgentCall[] = [];
  timelines.forEach((timeline, index) => {
    const base = timeline.range.startMs;
    let current: AgentCall | null = null;
    for (const span of timeline.spans) {
      if (span.lane !== 'main') fail('a turn of the Work session has a subagent lane');
      if (span.kind === 'wait' && span.reason === 'model') {
        current = { turn: index + 1, from: base + span.startMs, first: base + span.endMs, generate: [] };
        out.push(current);
      } else if (span.kind === 'generate') {
        if (current === null) fail(`turn ${index + 1}: a generate span before any model wait`);
        current.generate.push({ from: base + span.startMs, to: base + span.endMs });
      }
    }
  });
  return out;
}

/** Each agent call's engine trace line: the one whose start and first token are nearest. */
function matchCalls(agent: readonly AgentCall[], engine: readonly EngineCall[]): EngineCall[] {
  const used = new Set<EngineCall>();
  return agent.map((call, index) => {
    let best: EngineCall | null = null;
    let bestScore = Infinity;
    for (const row of engine) {
      if (used.has(row)) continue;
      const start = row.ts - row.durationMs;
      const score = Math.abs(start - call.from) + Math.abs(start + row.ttftMs - call.first);
      if (score < bestScore) {
        best = row;
        bestScore = score;
      }
    }
    if (best === null || bestScore > 2 * MATCH_MS) fail(`model call ${index + 1} matches no engine trace line`);
    used.add(best);
    return best;
  });
}

const near = (a: number, b: number, within: number): boolean => Math.abs(a - b) <= within;

/** A session page entry: no tool or answer text (patch 2). */
function pageEntry(entry: TranscriptEntry): TranscriptEntry {
  switch (entry.kind) {
    case 'user':
      return { kind: 'user', ts: entry.ts, text: entry.text, promptIndex: entry.promptIndex } as TranscriptEntry;
    case 'wake':
    case 'turn-end':
      return entry;
    case 'thinking':
    case 'assistant':
      return { ...entry, text: '' };
    case 'tool':
      return {
        kind: 'tool',
        ts: entry.ts,
        id: entry.id,
        name: entry.name,
        title: '',
        status: entry.status,
        ...(entry.endTs === undefined ? {} : { endTs: entry.endTs }),
      } as TranscriptEntry;
    default:
      fail(`the Work session has an entry of kind ${entry.kind}, which the recorder does not know`);
  }
}

function recordWork(home: string, id: string): { out: Recorded; session: unknown; report: string[] } {
  const agentHome = join(home, '.mlx-agent');
  // The session handler adds prefill figures from the app's trace table. The pictures take theirs from the engine's
  // trace lines below, so it gets an empty database.
  const ctx = {
    dash: openDashboardDb(':memory:'),
    agentSessions: new AgentSessionsReader({ agentHome, origin: undefined, isPidAlive: () => false }),
    chatSessions: reader(home, { agentHome: '.mlx-node/chat/chat-agent', origin: 'chat' }),
    chatIndex: () => readWorkIndexSync(join(home, '.mlx-node/chat/conversations.json')),
  } as unknown as WorkerApiContext;
  const request = (path: string, query: Record<string, string> = {}): ApiRequest =>
    ({ method: 'GET', path, query: new URLSearchParams(query), params: { id }, body: null }) as ApiRequest;
  const detail = handleSessionDetail(ctx, request(`/sessions/${id}`));
  const session = detail.session;
  if (session.origin !== 'work') fail(`session ${id} is not a Work conversation of the app`);
  const folder = join(home, WORK_SUBPATH);
  if (session.cwd !== folder) fail(`the session's folder is not <home>/${WORK_SUBPATH}`);
  if (session.model === null) fail('the session names no model');
  const known = new Set(['session', 'transcript', 'turns', 'contextUsed', 'endUsed', 'resumeCommand']);
  for (const key of Object.keys(detail)) if (!known.has(key)) fail(`the session detail has a field ${key}`);
  const turns = detail.turns;
  const timelines = turns.map(
    (_, index) =>
      handleSessionTimeline(ctx, request(`/sessions/${id}/timeline`, { turn: String(index + 1) })) as Timeline,
  );

  // The calls: the agent's waits and generate spans, each matched to the engine's trace line of the call.
  const agent = agentCalls(timelines);
  const created = Date.parse(session.createdAt);
  const last = Date.parse(session.lastActiveAt);
  const engine = engineCalls(join(home, '.mlx-node/metrics/traces'), session.model, created, last + 5_000);
  const rows = matchCalls(agent, engine);
  const scaled = rows.map((row) => scaleCall(row));
  turns.forEach((turn, index) => {
    const mine = rows.filter((_, n) => agent[n]!.turn === index + 1);
    if (mine.length !== turn.modelCalls)
      fail(`turn ${index + 1}: ${mine.length} calls, the agent counted ${turn.modelCalls}`);
    if (turn.decodeTps === null || !near(turnDecodeTps(mine), turn.decodeTps, 0.01))
      fail(`turn ${index + 1}: the calls decode at ${turnDecodeTps(mine)}, the agent says ${turn.decodeTps}`);
    if (turn.ttftMs === null || !near(mine[0]!.ttftMs, turn.ttftMs, 1))
      fail(`turn ${index + 1}: first token ${mine[0]!.ttftMs}, the agent says ${turn.ttftMs}`);
  });

  // Patch 5: the time map. A wait ends sooner by the prefill the call saves; its generate spans run at the new speed.
  const pieces: Piece[] = [];
  agent.forEach((call, n) => {
    const row = rows[n]!;
    const shown = scaled[n]!;
    const wait = call.first - call.from;
    if (shown.prefillSavedMs > wait) fail(`model call ${n + 1}: its prefill saves more than the agent waited`);
    pieces.push({ from: call.from, to: call.first, length: wait - shown.prefillSavedMs });
    for (const span of call.generate) {
      pieces.push({ from: span.from, to: span.to, length: ((span.to - span.from) * row.decodeTps) / shown.decodeTps });
    }
  });
  const map = new TimeMap(pieces);
  const at = (t: number): number => Math.round(map.at(t));
  /** The time a stretch ending at `end` and lasting `length` ms takes now. */
  const shorter = (end: number, length: number): number =>
    length - (end - map.at(end)) + (end - length - map.at(end - length));

  // Patch 1: thought spans from the events; then every time through the map.
  const runs = reasoningRuns(join(agentHome, 'sessions', encodeURIComponent(folder), id, 'events.jsonl'));
  const thoughts = detail.transcript.filter((entry) => entry.kind === 'thinking');
  if (runs.length !== thoughts.length) fail(`${runs.length} reasoning spans for ${thoughts.length} thoughts`);
  let thought = 0;
  const transcript = detail.transcript.map((entry): TranscriptEntry => {
    if (entry.kind === 'thinking') {
      const run = runs[thought]!;
      thought += 1;
      if (!near(run.to, entry.ts, MATCH_MS)) fail(`thought ${thought} is not where its reasoning span ends`);
      return { ...entry, ts: at(run.from), endTs: at(run.to), timed: true };
    }
    const out: Record<string, unknown> = { ...entry, ts: at(entry.ts) };
    if ('endTs' in entry && typeof entry.endTs === 'number') out.endTs = at(entry.endTs);
    if (entry.kind === 'tool' && entry.task?.endTs !== undefined)
      out.task = { ...entry.task, endTs: at(entry.task.endTs) };
    if (entry.kind === 'turn-end' && entry.elapsedMs !== undefined)
      out.elapsedMs = Math.round(shorter(entry.ts, entry.elapsedMs));
    return out as TranscriptEntry;
  });
  const shownTurns: TurnMetric[] = turns.map((turn, index) => {
    const mine = scaled.filter((_, n) => agent[n]!.turn === index + 1);
    const recordedRows = rows.filter((_, n) => agent[n]!.turn === index + 1);
    return {
      ...turn,
      ts: at(turn.ts),
      elapsedMs: turn.elapsedMs === null ? null : Math.round(shorter(turn.ts, turn.elapsedMs)),
      ttftMs: round3(turn.ttftMs! - mine[0]!.prefillSavedMs),
      decodeTps: turnDecodeTps(
        recordedRows.map((row, n) => ({ outputTokens: row.outputTokens, decodeTps: mine[n]!.decodeTps })),
      ),
    };
  });
  const lastShown = isoOf(at(last));

  // The session page's answer (work-session.json).
  const page = {
    session: { ...session, lastActiveAt: lastShown, agentName: null },
    transcript: transcript.map(pageEntry),
    turns: shownTurns,
    contextUsed: detail.contextUsed,
    resumeCommand: null,
  };
  const timeline = timelines[TIMELINE_TURN - 1]!;
  const base = timeline.range.startMs;
  const rel = (ms: number): number => at(base + ms) - at(base);
  const { asOfMs: _asOf, ...timelineRest } = timeline;
  const shownTimeline = {
    ...timelineRest,
    range: {
      ...timeline.range,
      startMs: at(base),
      turnStartMs: at(timeline.range.turnStartMs),
      endMs: at(timeline.range.endMs),
      lastEventMs: timeline.range.lastEventMs === null ? null : at(timeline.range.lastEventMs),
    },
    lanes: timeline.lanes.map((lane) => ({
      ...lane,
      ...(lane.tokenReports === undefined
        ? {}
        : { tokenReports: lane.tokenReports.map((report) => ({ ...report, atMs: rel(report.atMs) })) }),
    })),
    spans: timeline.spans.map((span) => ({ ...span, startMs: rel(span.startMs), endMs: rel(span.endMs) })),
  };
  const calls = rows.map((row, n) => {
    const shown = scaled[n]!;
    return {
      turn: agent[n]!.turn,
      recorded: row,
      shown: {
        start: at(row.ts - row.durationMs),
        prefillMs: round3(shown.prefillMs),
        ttftMs: round3(shown.ttftMs),
        decodeTps: round3(shown.decodeTps),
        durationMs: round3(shown.durationMs),
      },
    };
  });
  const sessionFile = showFolder(
    {
      recorded:
        'By scripts/record-portato-run.ts --work from a history session (2026-11-26) and the engine trace lines of ' +
        `its calls; speeds and times scaled to the current engine (PR #${ENGINE_PR}) by scripts/engine-scale.ts.`,
      timelineTurn: TIMELINE_TURN,
      detail: page,
      timeline: shownTimeline,
      turnsRecorded: turns,
      calls,
    },
    folder,
  );

  // The Work pictures' slice (patch 2), its open call, and the "allowed" marks of their calls.
  const ends = transcript.flatMap((entry, index) => (entry.kind === 'turn-end' ? [index] : []));
  const from = (ends[WORK_SLICE.turn - 2] ?? -1) + 1;
  const end = ends[WORK_SLICE.turn - 1];
  if (end === undefined) fail(`work: the session has no turn ${WORK_SLICE.turn}`);
  const slice = transcript.slice(from, end + 1);
  const command = (entry: TranscriptEntry): string => {
    if (entry.kind !== 'tool' || entry.input === undefined) return '';
    const input = JSON.parse(entry.input) as { command?: unknown };
    return typeof input.command === 'string' ? input.command : '';
  };
  const opens = transcript.filter((entry) => command(entry).endsWith(WORK_SLICE.open));
  const open = opens[0];
  if (opens.length !== 1 || open === undefined || open.kind !== 'tool')
    fail(`work: ${opens.length} calls end "${WORK_SLICE.open}"`);
  const openCallId = open.id;
  const callIds = new Set([openCallId, ...slice.flatMap((entry) => (entry.kind === 'tool' ? [entry.id] : []))]);
  const text = readFileSync(join(home, '.mlx-node/chat/permission', `${id}.jsonl`), 'utf8');
  const marks: PermissionMark[] = readPermissionLines(text).map((record) =>
    markOf(record, { home, agentHome, cwd: folder }),
  );
  const allowed = marks.flatMap((mark) => (mark.kind === 'allowed' && callIds.has(mark.toolCallId) ? [mark] : []));
  // The mode the slice ran in, as its marks name it. A later change (the app's restart puts a conversation back in
  // Ask) is no part of the slice.
  const sliceFrom = Math.min(detail.transcript[from]!.ts, detail.transcript[transcript.indexOf(open)]!.ts);
  const sliceTo = detail.transcript[end]!.ts;
  const mode = allowed[0]?.mode;
  if (mode === undefined || allowed.some((mark) => mark.mode !== mode))
    fail('work: the slice does not run in one permission mode');
  if (marks.some((mark) => mark.kind === 'mode' && mark.at > sliceFrom && mark.at <= sliceTo))
    fail('work: the mode changes inside the slice');
  const conversation = showFolder(
    {
      id,
      title: session.title,
      mode: 'work',
      model: session.model,
      permissionMode: mode,
      entries: slice.map((entry) => drawnEntry(entry, null)),
      turns: shownTurns.slice(WORK_SLICE.turn - 1, WORK_SLICE.turn),
      open: drawnEntry(open, openCallId),
      contextUsed: detail.contextUsed ?? null,
      updatedAt: Date.parse(lastShown),
      now: WORK_NOW,
      folder,
      marks: allowed.map((mark) => ({ ...mark, at: at(mark.at) })),
    },
    folder,
  );
  const report = [
    `work: turn ${WORK_SLICE.turn}, ${slice.length} entries, ${allowed.length} allowed marks, mode ${mode}`,
    ...turns.map(
      (turn, index) =>
        `turn ${index + 1}: ${turn.modelCalls} calls | ${turn.elapsedMs} -> ${shownTurns[index]!.elapsedMs} ms | ` +
        `first token ${round3(turn.ttftMs!)} -> ${shownTurns[index]!.ttftMs} ms | ` +
        `decode ${round3(turn.decodeTps!)} -> ${round3(shownTurns[index]!.decodeTps!)} tok/s`,
    ),
    `session: active ${session.lastActiveAt} -> ${lastShown}, ${round3(map.saved() / 1000)} s saved`,
  ];
  const date = session.createdAt.slice(0, 'yyyy-mm-dd'.length);
  return { out: keepRest(readCurrent(), { work: { conversation, date } }), session: sessionFile, report };
}

function main(): void {
  const options = args();
  const done =
    options.work !== null
      ? recordWork(options.home, options.work)
      : options.only === null
        ? { ...recordAll(options.home, options.manifest!), session: null }
        : { ...recordOne(options.home, options.only, options.page!), session: null };
  const { out, report } = done;
  const json =
    JSON.stringify(
      {
        recorded:
          'By scripts/record-portato-run.ts from the session files of real Portato runs; `dates` names each capture.',
        dates: out.dates,
        conversations: out.conversations,
        catalog: out.catalog,
      },
      null,
      2,
    ) + '\n';
  const sessionJson = done.session === null ? null : JSON.stringify(done.session, null, 2) + '\n';
  const banned = bannedWords(options.home);
  for (const text of [json, sessionJson]) {
    if (text === null) continue;
    const hits = banned.filter((word) => text.includes(word));
    if (hits.length > 0) fail(`the output holds ${hits.length} banned word(s); nothing written`);
    if (text.includes('/var/tmp/')) fail('the output holds a capture folder; nothing written');
  }
  writeFileSync(OUT, json);
  if (sessionJson !== null) writeFileSync(WORK_OUT, sessionJson);
  for (const line of report) console.log(line);
  console.log(`wrote ${json.length} bytes${sessionJson === null ? '' : ` and ${sessionJson.length} bytes`}`);
}

main();
