/**
 * The debug report behind Settings > Data > Copy debug report (`GET /api/app/debug-report`): a fixed allowlist of
 * facts about this setup and its recent errors, as plain markdown text. Nothing outside the allowlist is read: no
 * conversation, title, prompt, file content, environment variable, key or token. What is read is redacted in code
 * (the app's secret needles, then the home folder, the user name and the host name) and capped per section and in
 * total.
 */

import { open, readdir, readFile, stat, statfs } from 'node:fs/promises';
import { arch, cpus, hostname, release, totalmem, userInfo } from 'node:os';
import { join } from 'node:path';

import type { EndpointReader, InferenceEndpoint } from './chat/agent/endpoint.js';
import { needleList, REDACTED, redactCutText, redactText } from './chat/redact.js';
import type { ChatHostState } from './chat/types.js';
import type { GhAuthState } from './github/types.js';
import type { RuntimeLive, SupervisorLive } from './live.js';

/** The whole report stays under the route's 64 KiB promise. */
export const DEBUG_REPORT_MAX_BYTES = 60 * 1024;
export const DEBUG_SECTION_MAX_BYTES = 8 * 1024;
/** Each source gets this long, in two rounds, well inside the page's 30 s call deadline; a slower one reads as not available. */
const SOURCE_WAIT_MS = 5_000;
const TRACE_FILES_READ = 3;
const TRACE_TAIL_BYTES = 512 * 1024;
const TRACE_ERRORS_SHOWN = 10;
const AGENT_LOG_TAIL_BYTES = 256 * 1024;
const AGENT_LOG_LINES_SHOWN = 20;
const AGENT_LOG_MSG_CHARS = 240;
const FREE_TEXT_CHARS = 300;
const CONFIG_MAX_BYTES = 256 * 1024;
const MCP_NAMES_SHOWN = 50;
const NAME_CHARS = 128;
const MODEL_QUERY_MAX = 256;

/** `GET /api/app/debug-report`. */
export interface DebugReportResponse {
  text: string;
}

/** This computer, and the names the report replaces. */
export interface DebugSystem {
  platform: NodeJS.Platform;
  arch: string;
  release: string;
  chip: string | null;
  memBytes: number;
  home: string;
  user: string | null;
  host: string | null;
}

export function hostSystem(home: string): DebugSystem {
  let user: string | null = null;
  try {
    user = userInfo().username;
  } catch {
    user = null;
  }
  let host: string | null = null;
  try {
    host = hostname();
  } catch {
    host = null;
  }
  return {
    platform: process.platform,
    arch: arch(),
    release: release(),
    chip: cpus()[0]?.model.trim() || null,
    memBytes: totalmem(),
    home,
    user,
    host,
  };
}

export type DebugChatState = Pick<ChatHostState, 'models' | 'defaultModelId' | 'agent' | 'providers'>;

export interface DebugReportSources {
  /** The running app version. */
  version: string;
  system: DebugSystem;
  modelsDir: string;
  tracesDir: string;
  /** Work's agent home (`~/.mlx-agent`): its log and its MCP servers. */
  workAgentHome: string;
  /** Chat's agent home (`~/.mlx-node/chat/chat-agent`): its log. */
  chatAgentHome: string;
  live: () => Promise<RuntimeLive>;
  chatState: () => Promise<DebugChatState>;
  readEndpoint: EndpointReader;
  /** The app's secret needles: provider keys, current and retired, and the inference token. */
  needles: () => Promise<readonly string[]>;
  github: () => Promise<GhAuthState['kind']>;
  now?: () => number;
  waitMs?: number;
}

// ---------------------------------------------------------------- redaction

/** What one report replaces, in this order: needles, home, host name, user name. */
export interface Scrub {
  needles: readonly string[];
  homes: readonly string[];
  host: readonly string[];
  user: string | null;
}

export function scrubOf(system: DebugSystem, needles: readonly string[]): Scrub {
  const homes: string[] = [];
  const home = trimEndSeparators(system.home);
  if (home.length > 1) {
    homes.push(home);
    const slashed = swapBackslashes(home);
    if (slashed !== home) homes.push(slashed);
  }
  const host: string[] = [];
  if (system.host !== null && system.host.length >= 2) {
    host.push(system.host);
    const dot = system.host.indexOf('.');
    if (dot >= 2) host.push(system.host.slice(0, dot));
  }
  return {
    needles: needleList(needles),
    homes,
    host,
    user: system.user !== null && system.user.length >= 2 ? system.user : null,
  };
}

function trimEndSeparators(path: string): string {
  let end = path.length;
  while (end > 1 && (path[end - 1] === '/' || path[end - 1] === '\\')) end -= 1;
  return path.slice(0, end);
}

function swapBackslashes(text: string): string {
  return text.split('\\').join('/');
}

function replaceAll(text: string, find: string, put: string): string {
  return find.length === 0 ? text : text.split(find).join(put);
}

function isWordChar(code: number): boolean {
  return (code >= 48 && code <= 57) || (code >= 65 && code <= 90) || (code >= 97 && code <= 122) || code === 95;
}

/** Every `word` in `text` with no letter, digit or `_` right before or after it, ASCII case ignored. */
export function replaceWord(text: string, word: string, put: string): string {
  if (word.length === 0 || text.length < word.length) return text;
  const lowerText = text.toLowerCase();
  const lowerWord = word.toLowerCase();
  if (lowerText.length !== text.length || lowerWord.length !== word.length) return text;
  let out = '';
  let from = 0;
  let at = lowerText.indexOf(lowerWord);
  while (at !== -1) {
    const before = at === 0 ? -1 : text.charCodeAt(at - 1);
    const after = at + word.length >= text.length ? -1 : text.charCodeAt(at + word.length);
    if (!isWordChar(before) && !isWordChar(after)) {
      out += text.slice(from, at) + put;
      from = at + word.length;
      at = lowerText.indexOf(lowerWord, from);
    } else {
      at = lowerText.indexOf(lowerWord, at + 1);
    }
  }
  return out + text.slice(from);
}

export function scrubText(text: string, scrub: Scrub): string {
  let out = redactText(text, scrub.needles);
  for (const home of scrub.homes) out = replaceAll(out, home, '~');
  for (const host of scrub.host) out = replaceWord(out, host, '<host>');
  if (scrub.user !== null) out = replaceWord(out, scrub.user, '<user>');
  return out;
}

/** At most `max` UTF-16 units, never half a surrogate pair. */
function cutChars(text: string, max: number): string {
  if (text.length <= max) return text;
  let end = max;
  const code = text.charCodeAt(end - 1);
  if (code >= 0xd800 && code <= 0xdbff) end -= 1;
  return text.slice(0, end);
}

/** Free text from a file: one line, redacted whole before any cut, at most `max` characters. */
function freeText(raw: string, max: number, scrub: Scrub): string {
  let text = raw;
  if (text.length > max * 4) text = redactCutText(cutChars(text, max * 4), scrub.needles);
  text = oneLine(scrubText(text, scrub));
  return text.length > max ? `${cutChars(text, max - 1)}…` : text;
}

/** {@link freeText} for text another program wrote: secrets with no needle are cut too ({@link cutSecrets}). */
function otherText(raw: string, max: number, scrub: Scrub): string {
  let text = raw;
  if (text.length > max * 4) text = redactCutText(cutChars(text, max * 4), scrub.needles);
  text = redactText(text, scrub.needles);
  // The home first: a folder name in it can look like a token.
  for (const home of scrub.homes) text = replaceAll(text, home, '~');
  return freeText(cutSecrets(cutPaths(oneLine(text))), max, scrub);
}

function oneLine(text: string): string {
  let out = '';
  let space = false;
  for (const ch of text) {
    const code = ch.charCodeAt(0);
    if (code <= 32 || code === 127) {
      space = out.length > 0;
      continue;
    }
    if (space) out += ' ';
    space = false;
    out += ch;
  }
  return out;
}

/** Up to this many plain words between two path words are taken as one path with spaces in it. */
const PATH_GAP_WORDS = 4;

function hasSeparator(word: string): boolean {
  return word.includes('/') || word.includes('\\');
}

/** A word that starts a path: `/`, `\\`, `~`, `.`, a drive (`C:`) or a scheme (`https:`). */
function startsPath(word: string): boolean {
  const c = word[0];
  if (c === '/' || c === '\\' || c === '~' || c === '.') return true;
  const colon = word.indexOf(':');
  return colon > 0 && colon < 12 && (word[colon + 1] === '/' || word[colon + 1] === '\\');
}

/**
 * Every word that holds a `/` or a `\\` (a path or a url) becomes `<path>`. A path with spaces in it reads as a path
 * word, plain words, then a word with a separator that starts no path of its own: that run is one `<path>`.
 */
export function cutPaths(text: string): string {
  const words: string[] = [];
  let lastPath = -1;
  let word = '';
  const flush = (): void => {
    if (word.length === 0) return;
    if (hasSeparator(word)) {
      if (!startsPath(word) && lastPath !== -1 && words.length - lastPath - 1 <= PATH_GAP_WORDS) {
        words.length = lastPath + 1;
      } else {
        words.push('<path>');
        lastPath = words.length - 1;
      }
    } else {
      words.push(word);
    }
    word = '';
  };
  for (const ch of text) {
    const code = ch.charCodeAt(0);
    if (code <= 32 || code === 127) flush();
    else word += ch;
  }
  flush();
  return words.join(' ');
}

/** Prefixes of well-known token formats: GitHub, Hugging Face, OpenAI-style, xAI, GitLab, Slack, AWS, Google, npm, PyPI. */
const TOKEN_PREFIXES: readonly string[] = [
  'ghp_',
  'gho_',
  'ghu_',
  'ghs_',
  'ghr_',
  'github_pat_',
  'hf_',
  'sk-',
  'sk_',
  'xai-',
  'glpat-',
  'xoxb-',
  'xoxp-',
  'xapp-',
  'AKIA',
  'ASIA',
  'AIza',
  'ya29.',
  'npm_',
  'pypi-',
];
/** A key whose name ends in one of these holds a secret value (`api_key=…`, `"token": …`, `Authorization: …`). */
const SECRET_KEY_ENDS: readonly string[] = [
  'token',
  'secret',
  'password',
  'passwd',
  'apikey',
  'api_key',
  'api-key',
  'key',
  'credential',
  'credentials',
  'authorization',
  'cookie',
];
const AUTH_SCHEMES: readonly string[] = ['bearer', 'basic'];
const WRAP_CHARS = '"\'`([{<';
const TAIL_CHARS = '"\'`)]}>,;.';

function stripWrap(word: string): string {
  let start = 0;
  let end = word.length;
  while (start < end && WRAP_CHARS.includes(word[start]!)) start++;
  while (end > start && TAIL_CHARS.includes(word[end - 1]!)) end--;
  return word.slice(start, end);
}

function isSecretKey(key: string): boolean {
  const lower = stripWrap(key).toLowerCase();
  return lower.length > 0 && SECRET_KEY_ENDS.some((end) => lower.endsWith(end));
}

/** A run of 20+ ASCII letters and digits that mixes both, or of 28+ letters in both cases: a token, a hash, a key. */
function looksLikeToken(word: string): boolean {
  let run = 0;
  let digit = false;
  let upper = false;
  let lower = false;
  const done = (): boolean => run >= 20 && ((digit && (upper || lower)) || (run >= 28 && upper && lower));
  for (let i = 0; i <= word.length; i++) {
    const c = i < word.length ? word.charCodeAt(i) : -1;
    const isDigit = c >= 48 && c <= 57;
    const isUpper = c >= 65 && c <= 90;
    const isLower = c >= 97 && c <= 122;
    if (isDigit || isUpper || isLower) {
      run++;
      digit ||= isDigit;
      upper ||= isUpper;
      lower ||= isLower;
      continue;
    }
    if (done()) return true;
    run = 0;
    digit = upper = lower = false;
  }
  return false;
}

function hasTokenPrefix(core: string): boolean {
  return TOKEN_PREFIXES.some((prefix) => core.length >= prefix.length + 8 && core.startsWith(prefix));
}

/**
 * Free text the app did not write (an agent's log message, a start failure, a config key): secrets the app holds no
 * needle for go too. A word with an `@` (an email, `user:password@host`) becomes `<email>`; a token-shaped word, the
 * value after `Bearer`/`Basic`, and the value of a key named like a secret become `[redacted]`.
 */
export function cutSecrets(text: string): string {
  const out: string[] = [];
  let redactNext = false;
  for (const word of text.split(' ')) {
    if (word.length === 0) continue;
    const core = stripWrap(word);
    if (AUTH_SCHEMES.includes(core.toLowerCase())) {
      out.push(word);
      redactNext = true;
      continue;
    }
    if (redactNext) {
      out.push(REDACTED);
      redactNext = false;
      continue;
    }
    const at = word.indexOf('@');
    if (at > 0 && at < word.length - 1) {
      out.push('<email>');
      continue;
    }
    if (hasTokenPrefix(core) || looksLikeToken(word)) {
      out.push(REDACTED);
      continue;
    }
    const fields = cutFields(word);
    out.push(fields.text);
    redactNext = fields.open;
  }
  return out.join(' ');
}

/** Characters between the fields of one word: `{"a":1,"token":"x"}`, `a=1&token=x`, `[k=v;token=x]`. */
const FIELD_BREAKS = ',{}[];&';

/**
 * Every field of a word, not only the first: a field whose key is named like a secret keeps its key and loses its
 * value. `open`: the word ends in such a key with no value (`"token":`), so the next word is the value.
 */
function cutFields(word: string): { text: string; open: boolean } {
  let text = '';
  let open = false;
  let start = 0;
  for (let i = 0; i <= word.length; i++) {
    if (i < word.length && !FIELD_BREAKS.includes(word[i]!)) continue;
    const field = word.slice(start, i);
    let sep = -1;
    for (let j = 1; j < field.length; j++) {
      if (field[j] === '=' || field[j] === ':') {
        sep = j;
        break;
      }
    }
    open = false;
    if (sep !== -1 && isSecretKey(field.slice(0, sep))) {
      if (stripWrap(field.slice(sep + 1)).length === 0) {
        text += field;
        open = i === word.length;
      } else {
        text += `${field.slice(0, sep + 1)}${REDACTED}`;
      }
    } else {
      text += field;
    }
    if (i < word.length) text += word[i];
    start = i + 1;
  }
  return { text, open };
}

// ---------------------------------------------------------------- formatting

function gib(bytes: number): string {
  return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
}

function iso(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms)) return 'unknown';
  const date = new Date(ms);
  return Number.isNaN(date.getTime()) ? 'unknown' : date.toISOString();
}

function duration(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 120) return `${s} s`;
  const m = Math.round(s / 60);
  if (m < 120) return `${m} min`;
  return `${(m / 60).toFixed(1)} h`;
}

function osName(platform: NodeJS.Platform): string {
  if (platform === 'darwin') return 'macOS';
  if (platform === 'linux') return 'Linux';
  if (platform === 'win32') return 'Windows';
  return platform;
}

/** A short name from a file: printable, at most {@link NAME_CHARS}; else null. */
function nameOf(value: unknown): string | null {
  if (typeof value !== 'string' || value.length === 0 || value.length > NAME_CHARS) return null;
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code < 32 || code === 127) return null;
  }
  return value;
}

function enumOf(value: unknown, allowed: readonly string[]): string | null {
  return typeof value === 'string' && allowed.includes(value) ? value : null;
}

function finite(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

// ---------------------------------------------------------------- sources

async function within<T>(work: () => Promise<T>, ms: number): Promise<T | null> {
  let timer: ReturnType<typeof setTimeout> | null = null;
  const late = new Promise<null>((resolve) => {
    timer = setTimeout(() => resolve(null), ms);
  });
  try {
    return await Promise.race([work().catch(() => null), late]);
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

/** The whole lines of the last `bytes` of a file: a line cut by the start of the window is dropped. */
async function tailLines(path: string, bytes: number): Promise<string[]> {
  // Opening a FIFO blocks a libuv pool thread for good, past the source's time limit.
  if (!(await stat(path)).isFile()) throw new Error('not a file');
  const handle = await open(path, 'r');
  try {
    const size = (await handle.stat()).size;
    const start = Math.max(0, size - bytes);
    const length = size - start;
    const buffer = Buffer.alloc(length);
    let read = 0;
    while (read < length) {
      const { bytesRead } = await handle.read(buffer, read, length - read, start + read);
      if (bytesRead === 0) break;
      read += bytesRead;
    }
    const lines: string[] = buffer.subarray(0, read).toString('utf8').split('\n');
    if (start > 0) lines.shift();
    return lines.filter((line) => line.trim().length > 0);
  } finally {
    await handle.close();
  }
}

function parseObject(line: string): Record<string, unknown> | null {
  try {
    const value: unknown = JSON.parse(line);
    return typeof value === 'object' && value !== null && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
}

/** A section: its heading and its lines, already scrubbed. */
export interface Section {
  title: string;
  lines: string[];
}

const NOT_AVAILABLE = 'Not available.';

function appSection(version: string, chat: DebugChatState | null, scrub: Scrub): Section {
  const lines = [`- Portato: ${freeText(version, 40, scrub)}`];
  if (chat === null) {
    lines.push('- Agent: not available');
  } else {
    const agent = chat.agent;
    const tag = agent.tag === null ? 'unknown version' : freeText(agent.tag, 60, scrub);
    const binary = agent.binary === 'ok' ? 'ok' : agent.binary === 'missing' ? 'not installed' : 'too old';
    lines.push(`- Agent: ${tag}, ${binary}, needs ${freeText(agent.minTag, 60, scrub)} or newer`);
    lines.push(`- Agent source: ${freeText(agent.source, 40, scrub)}`);
  }
  return { title: 'App', lines };
}

async function computerSection(sources: DebugReportSources, scrub: Scrub): Promise<Section> {
  const s = sources.system;
  const lines = [
    `- OS: ${osName(s.platform)} (${s.platform} ${freeText(s.release, 60, scrub)}), ${freeText(s.arch, 20, scrub)}`,
    `- Chip: ${s.chip === null ? 'unknown' : freeText(s.chip, 80, scrub)}`,
    `- Memory: ${gib(s.memBytes)}`,
  ];
  const free = await within(async () => {
    const fs = await statfs(sources.modelsDir);
    return Number(fs.bavail) * Number(fs.bsize);
  }, sources.waitMs ?? SOURCE_WAIT_MS);
  lines.push(`- Free space in the models folder: ${free === null ? 'not available' : gib(free)}`);
  return { title: 'Computer', lines };
}

function supervisorLines(sup: SupervisorLive, scrub: Scrub): string[] {
  const lines = [
    `- Supervisor: ${sup.state}, start ${sup.generation}, ${sup.streak} restarts in a row, ${sup.shortLivedFailures} short-lived failures`,
    `- Health: ${sup.healthStatus ?? 'unknown'}`,
  ];
  if (sup.lastExit !== null) {
    const e = sup.lastExit;
    lines.push(
      `- Last exit: ${e.verdict}, code ${e.code === null ? 'none' : String(e.code)}, signal ${e.signal === null ? 'none' : freeText(e.signal, 20, scrub)}, at ${iso(e.atMs)}`,
    );
  }
  const count = sup.nativeErrorsCapped ? `${sup.nativeErrorCount}+` : String(sup.nativeErrorCount);
  lines.push(`- Native errors: ${count}`);
  if (sup.lastNativeErrorAt !== null) lines.push(`- Last native error at: ${iso(sup.lastNativeErrorAt)}`);
  if (sup.lastNativeErrorContext !== null) {
    lines.push(`- Last native error: ${otherText(sup.lastNativeErrorContext, FREE_TEXT_CHARS, scrub)}`);
  }
  if (sup.failureReason !== null) {
    lines.push(`- Last start failure: ${otherText(sup.failureReason, FREE_TEXT_CHARS, scrub)}`);
  }
  return lines;
}

function engineSection(live: RuntimeLive | null, scrub: Scrub): Section {
  if (live === null) return { title: 'Engine', lines: [NOT_AVAILABLE] };
  const lines = [`- Engine: ${live.status}`];
  if (live.supervisor === null) lines.push('- Supervisor: none (not run by the app)');
  else lines.push(...supervisorLines(live.supervisor, scrub));
  if (live.processes.length === 0) lines.push('- Engine processes: none');
  for (const p of live.processes.slice(0, 8)) {
    const c = p.counters;
    lines.push(
      `- Process: ${p.status}, ${p.host}, version ${freeText(p.version, 40, scrub)}, health ${p.health}, up ${duration(p.ts - p.startedAt)}, turns ok ${c.ok}, errors ${c.error}, cancelled ${c.cancelled}, rejected ${c.rejected}, loads ${c.loads}`,
    );
    if (p.governor !== null) {
      lines.push(
        `- Memory pressure: ${p.governor.pressure}, host ${p.governor.hostPressure}, out of memory ${p.governor.metalOutOfMemory}`,
      );
    }
  }
  return { title: 'Engine', lines };
}

function loadedSection(live: RuntimeLive | null, scrub: Scrub): Section {
  if (live === null) return { title: 'Loaded models', lines: [NOT_AVAILABLE] };
  const lines: string[] = [];
  for (const p of live.processes) {
    if (p.status !== 'running') continue;
    for (const m of p.models) {
      const name = nameOf(m.name);
      if (name === null) continue;
      lines.push(
        `- ${freeText(name, NAME_CHARS, scrub)}: context window ${m.ctxWindow} tokens, ${m.paged ? 'paged' : 'not paged'}, up to ${m.maxConcurrent} at once`,
      );
    }
  }
  return { title: 'Loaded models', lines: lines.length === 0 ? ['None loaded.'] : lines };
}

/**
 * The model the Chat page picks for a new conversation (or the app default), not the one of the conversation that
 * failed: an open conversation keeps its own model, and the report cannot know which one the user means.
 */
const MODEL_TITLE = 'Model for new conversations';

function selectedName(
  query: string | null,
  chat: DebugChatState | null,
  endpoint: InferenceEndpoint | null,
): string | null {
  const known = (name: string): boolean =>
    (chat?.models.some((m) => m.id === name) ?? false) || (endpoint?.models.some((m) => m.name === name) ?? false);
  if (query !== null && known(query)) return query;
  if (chat?.defaultModelId != null) return chat.defaultModelId;
  return null;
}

/** Where the weights are, never the folder names: a path can name a volume, a customer or a project. */
function folderPlace(path: string, modelsDir: string): string {
  const root = modelsDir.endsWith('/') || modelsDir.endsWith('\\') ? modelsDir : `${modelsDir}/`;
  const altRoot = root.endsWith('/') ? `${root.slice(0, -1)}\\` : root;
  return path.startsWith(root) || path.startsWith(altRoot)
    ? 'in the models folder'
    : 'outside the models folder (located or linked)';
}

function selectedSection(
  name: string | null,
  chat: DebugChatState | null,
  endpoint: InferenceEndpoint | null,
  live: RuntimeLive | null,
  modelsDir: string,
  scrub: Scrub,
): Section {
  if (name === null) return { title: MODEL_TITLE, lines: [chat === null ? NOT_AVAILABLE : 'None.'] };
  const lines = [`- Name: ${freeText(name, NAME_CHARS, scrub)}`];
  const disk = endpoint?.models.find((m) => m.name === name) ?? null;
  const listed = chat?.models.find((m) => m.id === name) ?? null;
  const format = disk?.format ?? listed?.format ?? null;
  lines.push(`- Format: ${format ?? 'unknown'}`);
  const variant = disk?.variant ?? listed?.variant ?? null;
  lines.push(`- Variant: ${variant === null || variant === '' ? 'unknown' : freeText(variant, NAME_CHARS, scrub)}`);
  const family = disk?.modelType ?? listed?.family ?? null;
  if (family !== null && family !== undefined) lines.push(`- Family: ${freeText(family, 60, scrub)}`);
  const size = listed?.sizeBytes ?? null;
  lines.push(`- Size: ${size === null ? 'unknown' : gib(size)}`);
  lines.push(`- Folder: ${disk === null ? 'unknown' : folderPlace(disk.path, modelsDir)}`);
  let ctx: number | null = null;
  for (const p of live?.processes ?? []) {
    for (const m of p.models) if (m.name === name && p.status === 'running') ctx = m.ctxWindow;
  }
  ctx ??= listed?.contextTokens ?? null;
  lines.push(`- Context window: ${ctx === null ? 'unknown' : `${ctx} tokens`}`);
  return { title: MODEL_TITLE, lines };
}

const TRACE_ERROR_KINDS = ['finish_error', 'exception'];
const TRACE_PHASES = ['queued', 'slot', 'prepare', 'prefill', 'decode'];
const TRACE_ENDPOINTS = ['messages', 'responses', 'systemone', 'other'];
const TRACE_DISPATCHES = ['start', 'continue', 'continue_tool'];

/** The writer's `safeReason`: lower case, digits and `_`, 1 to 64 characters. */
function reasonOf(value: unknown): string | null {
  if (typeof value !== 'string' || value.length === 0 || value.length > 64) return null;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (!((c >= 97 && c <= 122) || (c >= 48 && c <= 57) || c === 95)) return null;
  }
  return value;
}

async function traceErrorRows(dir: string): Promise<Array<{ ts: number; line: string }> | null> {
  let names: string[];
  try {
    names = await readdir(dir);
  } catch {
    return null;
  }
  const files: Array<{ path: string; mtime: number }> = [];
  for (const name of names) {
    if (!name.endsWith('.jsonl')) continue;
    const path = join(dir, name);
    try {
      const s = await stat(path);
      if (s.isFile()) files.push({ path, mtime: s.mtimeMs });
    } catch {
      // Gone between the listing and the stat.
    }
  }
  files.sort((a, b) => b.mtime - a.mtime);
  const rows: Array<{ ts: number; line: string }> = [];
  for (const file of files.slice(0, TRACE_FILES_READ)) {
    let lines: string[];
    try {
      lines = await tailLines(file.path, TRACE_TAIL_BYTES);
    } catch {
      continue;
    }
    for (const line of lines) {
      const t = parseObject(line);
      if (t === null || t.outcome !== 'error') continue;
      const ts = finite(t.ts) ?? 0;
      const parts = [
        iso(ts),
        `model ${nameOf(t.model) ?? 'unknown'}`,
        `kind ${enumOf(t.errorKind, TRACE_ERROR_KINDS) ?? 'unknown'}`,
        `phase ${enumOf(t.failPhase, TRACE_PHASES) ?? 'unknown'}`,
        `endpoint ${enumOf(t.endpoint, TRACE_ENDPOINTS) ?? 'unknown'}`,
        `dispatch ${enumOf(t.dispatch, TRACE_DISPATCHES) ?? 'unknown'}`,
        `reason ${reasonOf(t.finishReason) ?? 'other'}`,
      ];
      const ms = finite(t.durationMs);
      if (ms !== null) parts.push(`${Math.round(ms)} ms`);
      const prompt = finite(t.promptTokens);
      if (prompt !== null) parts.push(`prompt ${prompt} tokens`);
      const ctx = finite(t.ctxWindow);
      if (ctx !== null) parts.push(`window ${ctx} tokens`);
      rows.push({ ts, line: parts.join(', ') });
    }
  }
  rows.sort((a, b) => b.ts - a.ts);
  return rows.slice(0, TRACE_ERRORS_SHOWN);
}

async function traceSection(dir: string, waitMs: number, scrub: Scrub): Promise<Section> {
  const rows = await within(() => traceErrorRows(dir), waitMs);
  if (rows === null) return { title: 'Recent engine errors', lines: [NOT_AVAILABLE] };
  if (rows.length === 0) return { title: 'Recent engine errors', lines: ['None in the latest trace files.'] };
  return { title: 'Recent engine errors', lines: rows.map((r) => `- ${freeText(r.line, 600, scrub)}`) };
}

const AGENT_LEVELS = ['error', 'warn'];
const STAMP_CHARS = '0123456789-:.TZ+';
const VERSION_CHARS = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.+-_';

/** A string of at most 40 characters, all from `chars`; else null. */
function shapedOf(value: unknown, chars: string): string | null {
  if (typeof value !== 'string' || value.length === 0 || value.length > 40) return null;
  for (const ch of value) if (!chars.includes(ch)) return null;
  return value;
}
const AGENT_SOURCES = ['shell', 'grok-pager', 'grok-desktop'];

async function agentLogRows(home: string, scrub: Scrub): Promise<string[] | null> {
  let lines: string[];
  try {
    lines = await tailLines(join(home, 'logs', 'unified.jsonl'), AGENT_LOG_TAIL_BYTES);
  } catch {
    return null;
  }
  const rows: string[] = [];
  for (const line of lines) {
    const e = parseObject(line);
    if (e === null) continue;
    const lvl = enumOf(e.lvl, AGENT_LEVELS);
    if (lvl === null) continue;
    const ts = shapedOf(e.ts, STAMP_CHARS) ?? 'unknown';
    const src = enumOf(e.src, AGENT_SOURCES) ?? 'unknown';
    const ver = shapedOf(e.ver, VERSION_CHARS);
    let msg = typeof e.msg === 'string' ? e.msg : '';
    if (msg.length > AGENT_LOG_MSG_CHARS * 4)
      msg = redactCutText(cutChars(msg, AGENT_LOG_MSG_CHARS * 4), scrub.needles);
    msg = cutSecrets(cutPaths(redactText(msg, scrub.needles)));
    const head = `${ts} ${lvl} ${src}${ver === null ? '' : ` ${ver}`}`;
    rows.push(`- ${head}: ${freeText(msg, AGENT_LOG_MSG_CHARS, scrub)}`);
  }
  return rows.slice(-AGENT_LOG_LINES_SHOWN);
}

async function agentLogSection(title: string, home: string, waitMs: number, scrub: Scrub): Promise<Section> {
  const rows = await within(() => agentLogRows(home, scrub), waitMs);
  if (rows === null) return { title, lines: [NOT_AVAILABLE] };
  return { title, lines: rows.length === 0 ? ['No warnings or errors in the latest lines.'] : rows };
}

function githubSection(kind: GhAuthState['kind'] | null): Section {
  const words: Record<GhAuthState['kind'], string> = {
    'signed-in': 'installed, signed in',
    'signed-out': 'installed, signed out',
    'not-installed': 'not installed',
    outdated: 'installed, too old',
    error: 'check failed',
  };
  return { title: 'GitHub CLI', lines: [`- ${kind === null ? 'not available' : words[kind]}`] };
}

function webSection(chat: DebugChatState | null): Section {
  if (chat === null) return { title: 'Web search', lines: [NOT_AVAILABLE] };
  const p = chat.providers;
  const search =
    p.search === null ? 'off' : `${p.search}${p.searchCheck === null ? '' : ` (key check: ${p.searchCheck})`}`;
  return {
    title: 'Web search',
    lines: [`- Search: ${search}`, `- Crawler: ${p.firecrawl ? 'firecrawl' : 'off'}`, `- Fetch: ${p.fetch ?? 'plain'}`],
  };
}

// ---------------------------------------------------------------- MCP server names

/** One TOML key path (`a."b c".d`), or null when it is not one. */
export function parseDottedKey(text: string): string[] | null {
  const parts: string[] = [];
  let i = 0;
  const skipSpace = (): void => {
    while (i < text.length && (text[i] === ' ' || text[i] === '\t')) i++;
  };
  for (;;) {
    skipSpace();
    if (i >= text.length) return null;
    const ch = text[i];
    let part = '';
    if (ch === '"' || ch === "'") {
      i++;
      let closed = false;
      while (i < text.length) {
        const c = text[i]!;
        if (c === ch) {
          closed = true;
          i++;
          break;
        }
        if (ch === '"' && c === '\\' && i + 1 < text.length) {
          part += text[i + 1];
          i += 2;
          continue;
        }
        part += c;
        i++;
      }
      if (!closed) return null;
    } else {
      while (i < text.length) {
        const c = text.charCodeAt(i);
        if (!isWordChar(c) && c !== 45) break;
        part += text[i];
        i++;
      }
      if (part.length === 0) return null;
    }
    parts.push(part);
    skipSpace();
    if (i >= text.length) return parts;
    if (text[i] !== '.') return null;
    i++;
  }
}

/** The end of a `[table]` header's key, outside quotes; -1 when it has none. */
function headerEnd(line: string, from: number): number {
  let quote: string | null = null;
  for (let i = from; i < line.length; i++) {
    const c = line[i];
    if (quote !== null) {
      if (c === '\\' && quote === '"') i++;
      else if (c === quote) quote = null;
    } else if (c === '"' || c === "'") quote = c;
    else if (c === ']') return i;
  }
  return -1;
}

/** The key before ` = ` on a key/value line, outside quotes; null when the line has none. */
function keyBeforeEquals(line: string): string[] | null {
  let quote: string | null = null;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quote !== null) {
      if (c === '\\' && quote === '"') i++;
      else if (c === quote) quote = null;
    } else if (c === '"' || c === "'") quote = c;
    else if (c === '=') return parseDottedKey(line.slice(0, i));
  }
  return null;
}

/** The `"""` or `'''` of a multi-line string that `line` opens and does not close; else null. */
function multiOpenedBy(line: string): string | null {
  let i = 0;
  while (i < line.length) {
    if (line.startsWith('"""', i) || line.startsWith("'''", i)) {
      const delim = line.slice(i, i + 3);
      const close = line.indexOf(delim, i + 3);
      if (close === -1) return delim;
      i = close + 3;
      continue;
    }
    const c = line[i];
    if (c === '#') return null;
    if (c === '"' || c === "'") {
      i++;
      while (i < line.length && line[i] !== c) i += c === '"' && line[i] === '\\' ? 2 : 1;
    }
    i++;
  }
  return null;
}

/** The names under `mcp_servers` in an agent `config.toml`: as `[mcp_servers.<name>]` tables or keys. */
export function mcpServerNames(toml: string): string[] {
  const names = new Set<string>();
  let table: string[] = [];
  let multi: string | null = null;
  for (const raw of toml.split('\n')) {
    let line = raw.trim();
    if (multi !== null) {
      const close = line.indexOf(multi);
      if (close === -1) continue;
      line = line.slice(close + 3);
      multi = multiOpenedBy(line);
      continue;
    }
    multi = multiOpenedBy(line);
    if (line.length === 0 || line.startsWith('#')) continue;
    if (line.startsWith('[[')) {
      const end = headerEnd(line, 2);
      table = end === -1 ? [] : (parseDottedKey(line.slice(2, end)) ?? []);
      continue;
    }
    if (line.startsWith('[')) {
      const end = headerEnd(line, 1);
      table = end === -1 ? [] : (parseDottedKey(line.slice(1, end)) ?? []);
      if (table[0] === 'mcp_servers' && table[1] !== undefined) names.add(table[1]);
      continue;
    }
    const key = keyBeforeEquals(line);
    if (key === null) continue;
    const path = [...table, ...key];
    if (path[0] === 'mcp_servers' && path[1] !== undefined) names.add(path[1]);
  }
  return [...names];
}

async function mcpSection(home: string, waitMs: number, scrub: Scrub): Promise<Section> {
  const title = 'MCP servers (Work)';
  const names = await within(async () => {
    const path = join(home, 'config.toml');
    let info: Awaited<ReturnType<typeof stat>>;
    try {
      info = await stat(path);
    } catch {
      return [] as string[];
    }
    if (!info.isFile() || info.size > CONFIG_MAX_BYTES) return null;
    return mcpServerNames(await readFile(path, 'utf8'));
  }, waitMs);
  if (names === null) return { title, lines: [NOT_AVAILABLE] };
  if (names.length === 0) return { title, lines: ['None in the agent config.'] };
  const lines = names.slice(0, MCP_NAMES_SHOWN).map((name) => `- ${otherText(name, 64, scrub)}`);
  if (names.length > MCP_NAMES_SHOWN) lines.push(`- and ${names.length - MCP_NAMES_SHOWN} more`);
  return { title, lines };
}

// ---------------------------------------------------------------- assembly

function bytes(text: string): number {
  return Buffer.byteLength(text, 'utf8');
}

/** A section as text, its lines cut to fit `max` bytes. */
function sectionText(section: Section, max: number): string {
  const head = `## ${section.title}\n\n`;
  let out = head;
  let shown = 0;
  for (const line of section.lines) {
    const next = `${line}\n`;
    if (bytes(out) + bytes(next) > max - 64) break;
    out += next;
    shown++;
  }
  if (shown < section.lines.length) out += `- ${section.lines.length - shown} more lines cut\n`;
  return out;
}

/** The query's model name: the page's selected model, when it names one. */
export function debugReportModel(query: URLSearchParams): string | null {
  const value = query.get('model');
  if (value === null || value.length === 0 || value.length > MODEL_QUERY_MAX) return null;
  return value;
}

export async function buildDebugReport(
  sources: DebugReportSources,
  model: string | null,
): Promise<DebugReportResponse> {
  const waitMs = sources.waitMs ?? SOURCE_WAIT_MS;
  const now = (sources.now ?? Date.now)();
  const [needles, endpoint, chat, live, github] = await Promise.all([
    within(sources.needles, waitMs),
    within(sources.readEndpoint, waitMs),
    within(sources.chatState, waitMs),
    within(sources.live, waitMs),
    within(sources.github, waitMs),
  ]);
  const all = [...(needles ?? [])];
  if (endpoint !== null && endpoint.token.length > 0) all.push(endpoint.token);
  const scrub = scrubOf(sources.system, all);

  const [computer, traces, workLog, chatLog, mcp] = await Promise.all([
    computerSection(sources, scrub),
    traceSection(sources.tracesDir, waitMs, scrub),
    agentLogSection('Agent log (Work)', sources.workAgentHome, waitMs, scrub),
    agentLogSection('Agent log (Chat)', sources.chatAgentHome, waitMs, scrub),
    mcpSection(sources.workAgentHome, waitMs, scrub),
  ]);
  const sections: Section[] = [
    appSection(sources.version, chat, scrub),
    computer,
    engineSection(live, scrub),
    loadedSection(live, scrub),
    selectedSection(selectedName(model, chat, endpoint), chat, endpoint, live, sources.modelsDir, scrub),
    traces,
    {
      title: 'Engine log',
      lines: ['Not available here. Portato keeps it in its app data folder, which this report does not read.'],
    },
    workLog,
    chatLog,
    githubSection(github),
    webSection(chat),
    mcp,
  ];

  return { text: reportText(`Made at ${iso(now)}.`, sections, scrub) };
}

/** The sections under one heading, each cut to {@link DEBUG_SECTION_MAX_BYTES}, the whole under {@link DEBUG_REPORT_MAX_BYTES}. */
export function reportText(made: string, sections: readonly Section[], scrub: Scrub): string {
  let text = `# Portato debug report\n\n${made} It holds no conversations, prompts, file contents or keys. The home folder is written as ~.\n\n`;
  let dropped = 0;
  for (const section of sections) {
    const part = `${sectionText(section, DEBUG_SECTION_MAX_BYTES)}\n`;
    if (bytes(text) + bytes(part) > DEBUG_REPORT_MAX_BYTES - 128) {
      dropped++;
      continue;
    }
    text += part;
  }
  if (dropped > 0) text += `${dropped} sections cut to keep the report small.\n`;
  // The user and host names are not replaced again: `<user>` would match a user named `user`.
  let out = redactText(text, scrub.needles);
  for (const home of scrub.homes) out = replaceAll(out, home, '~');
  return out;
}
