/**
 * The agent's browser calls as the thread reads them. A call reaches `mlx_browser` in two shapes (through `use_tool`,
 * or by its own name); both are read here, with the host's own lenient reader, so a row names the call the host ran.
 * Result text is trusted only through `parseBrowserResultText`.
 */

import {
  BROWSER_TOOL_PREFIX,
  type BrowserCall,
  type BrowserToolName,
  browserToolName,
  readBrowserArgs,
} from '../../../src/chat/browser/args.js';
import {
  type BrowserDid,
  type BrowserErrorCode,
  type BrowserResult,
  parseBrowserDid,
  parseBrowserResultText,
  TAB_CLOSED_REASON,
} from './browser-result-text';
import { BROWSER } from './browser-strings';
import { fill } from './chat-strings';
import { formatNumber } from './format';
import type { TranscriptEntry } from './types';
import { displayHost, httpUrl, oneLine } from './web-tools';

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

/** A row's verb: `read` is a snapshot or a read; `pick` is a type that chose a dropdown option. */
export type BrowserVerb = 'open' | 'read' | 'click' | 'type' | 'pick' | 'press' | 'scroll' | 'screenshot' | 'back';

export interface BrowserEntry {
  tool: BrowserToolName;
  /** The call as the host reads it; null when its input does not read. */
  call: BrowserCall | null;
  /** Null while there is no output, or when it does not read as this tool's result. */
  result: BrowserResult | null;
  /** The `did:` line of a page result. */
  did: BrowserDid | null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseJson(text: string | undefined): unknown {
  if (text === undefined) return undefined;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

/** The tool and its input, for either call shape, or null for another tool. */
function callParts(name: string, input: string | undefined): { tool: BrowserToolName; input: unknown } | null {
  const raw = parseJson(input);
  if (name === 'use_tool') {
    if (!isRecord(raw) || (raw.variant !== undefined && raw.variant !== 'UseTool')) return null;
    const named = raw.tool_name;
    if (typeof named !== 'string' || !named.startsWith(BROWSER_TOOL_PREFIX)) return null;
    const tool = browserToolName(named);
    return tool === null ? null : { tool, input: raw.tool_input };
  }
  if (!name.startsWith(BROWSER_TOOL_PREFIX)) return null;
  const tool = browserToolName(name);
  if (tool === null) return null;
  if (isRecord(raw) && (raw.variant !== undefined || raw.tool_name !== undefined || raw.tool_input !== undefined)) {
    if ((raw.variant !== undefined && raw.variant !== 'MCPTool') || raw.tool_name !== name) return null;
    return { tool, input: raw.tool_input };
  }
  return { tool, input: raw };
}

/** A result that belongs to the tool: a read answers with text, a screenshot with a picture, the rest with a page. */
function fits(tool: BrowserToolName, result: BrowserResult): boolean {
  if (result.kind === 'error') return true;
  if (tool === 'browser_read') return result.kind === 'text';
  if (tool === 'browser_screenshot') return result.kind === 'shot';
  return result.kind === 'page';
}

const cache = new WeakMap<ToolEntry, BrowserEntry | null>();

/** Cheap first look, so the turn loop does not parse every tool input on each stream event. */
function maybeBrowser(entry: ToolEntry): boolean {
  if (entry.name.startsWith(BROWSER_TOOL_PREFIX)) return true;
  return entry.name === 'use_tool' && entry.input !== undefined && entry.input.includes(BROWSER_TOOL_PREFIX);
}

/** The call and its result for a tool entry, or null when it is not a browser call. Entries are immutable, so cached. */
export function browserCallOf(entry: ToolEntry): BrowserEntry | null {
  if (!maybeBrowser(entry)) return null;
  const known = cache.get(entry);
  if (known !== undefined) return known;
  const parts = callParts(entry.name, entry.input);
  let value: BrowserEntry | null = null;
  if (parts !== null) {
    const parsed = entry.output === undefined ? null : parseBrowserResultText(entry.output);
    const result = parsed !== null && fits(parts.tool, parsed) ? parsed : null;
    value = {
      tool: parts.tool,
      call: readBrowserArgs(parts.tool, parts.input),
      result,
      did: result?.kind === 'page' ? parseBrowserDid(result.did) : null,
    };
  }
  cache.set(entry, value);
  return value;
}

export function browserVerb(browser: BrowserEntry): BrowserVerb {
  switch (browser.tool) {
    case 'browser_open':
      return 'open';
    case 'browser_snapshot':
    case 'browser_read':
      return 'read';
    case 'browser_click':
      return 'click';
    case 'browser_type':
      return browser.did?.kind === 'picked' ? 'pick' : 'type';
    case 'browser_press':
      return 'press';
    case 'browser_scroll':
      return 'scroll';
    case 'browser_back':
      return 'back';
    case 'browser_screenshot':
      return 'screenshot';
  }
}

/** `github.com`, `localhost:5173`: the display host with its port; null for an address that is not http(s). */
export function browserHost(address: string): string | null {
  const url = httpUrl(address);
  if (url === null) return null;
  return url.port === '' ? displayHost(url) : `${displayHost(url)}:${url.port}`;
}

function resultUrl(result: BrowserResult | null): string | null {
  if (result === null) return null;
  if (result.kind === 'error') return result.page?.url ?? null;
  return result.url;
}

/** The host of the page a call ended on, or of the address it opened. */
export function browserPageHost(browser: BrowserEntry): string | undefined {
  const url = resultUrl(browser.result) ?? (browser.call?.tool === 'browser_open' ? browser.call.url : null);
  return url === null ? undefined : (browserHost(url) ?? undefined);
}

/** What a row names: the host, the item (`"Sign in"`), or the key. */
export function browserTitle(browser: BrowserEntry): string | undefined {
  const { call, did } = browser;
  if (did !== null && (did.kind === 'clicked' || did.kind === 'typed')) return `"${oneLine(did.name)}"`;
  if (did !== null && did.kind === 'picked') return `"${oneLine(did.option)}"`;
  if (did !== null && did.kind === 'pressed') return did.key;
  if (did !== null && did.kind === 'opened') return browserHost(did.url) ?? undefined;
  if (call !== null) {
    if (call.tool === 'browser_open') return browserHost(call.url) ?? undefined;
    if (call.tool === 'browser_click' || call.tool === 'browser_type') return call.ref;
    if (call.tool === 'browser_press') return call.key;
  }
  const url = resultUrl(browser.result);
  return url === null ? undefined : (browserHost(url) ?? undefined);
}

function codePoints(text: string): number {
  let n = 0;
  for (const _ of text) n += 1;
  return n;
}

/** A type row's "12 characters"; the text itself is never shown. */
export function typedDetail(browser: BrowserEntry): string | undefined {
  let n: number | null = null;
  if (browser.did?.kind === 'typed') n = browser.did.chars;
  else if (browser.did === null && browser.call?.tool === 'browser_type') n = codePoints(browser.call.text);
  if (n === null) return undefined;
  return n === 1 ? BROWSER.oneCharacter : fill(BROWSER.characters, { n });
}

/** Extra detail on a browser row: character count on type, find/offset on snapshot/read, direction on scroll. */
export function browserDetail(browser: BrowserEntry): string | undefined {
  const verb = browserVerb(browser);
  if (verb === 'type') return typedDetail(browser);
  if (verb === 'read') {
    const call = browser.call;
    if (call?.tool !== 'browser_snapshot' && call?.tool !== 'browser_read') return undefined;
    const parts: string[] = [];
    if (call.find !== null) parts.push(fill(BROWSER.detail.find, { words: oneLine(call.find) }));
    if (call.offset > 0) parts.push(fill(BROWSER.detail.offset, { n: formatNumber(call.offset) }));
    return parts.length > 0 ? parts.join(' · ') : undefined;
  }
  if (verb === 'scroll') {
    const direction =
      browser.did?.kind === 'scrolled'
        ? browser.did.direction
        : browser.call?.tool === 'browser_scroll'
          ? browser.call.direction
          : null;
    return direction === null ? undefined : BROWSER.detail.scroll[direction];
  }
  return undefined;
}

/** Codes of calls that did not act because of the user, the app's rules or the window: a quiet row, never red. */
export type QuietCode = keyof typeof BROWSER.quiet;
export type BrowserErrorDetailCode = Exclude<BrowserErrorCode, QuietCode>;

const REMOTE_WINDOW_REASON = 'the window shows another computer';
const ERROR_TEXT: Readonly<Record<BrowserErrorDetailCode, string>> = BROWSER.errors;

function quietCode(code: BrowserErrorCode): QuietCode | null {
  return Object.hasOwn(BROWSER.quiet, code) ? (code as QuietCode) : null;
}

/** A quiet row's words, or null for a call that is not quiet; a call its tab's close or remote mode stopped says so. */
export function quietText(result: BrowserResult | null): string | null {
  if (result?.kind !== 'error') return null;
  const code = quietCode(result.code);
  if (code === null) return null;
  if (code === 'stopped' && result.reason === TAB_CLOSED_REASON) return BROWSER.closedTab;
  if (code === 'no-window' && result.reason === REMOTE_WINDOW_REASON) return BROWSER.quietRemote;
  return BROWSER.quiet[code];
}

/** Detail text for a non-quiet browser error: `reason` when given, else the fixed text for `code`. */
export function browserErrorDetail(result: Extract<BrowserResult, { kind: 'error' }>): string {
  if (result.reason !== null) return result.reason;
  if (Object.hasOwn(ERROR_TEXT, result.code)) return ERROR_TEXT[result.code as BrowserErrorDetailCode];
  return BROWSER.errors['browser-error'];
}

const [ACT_DENIED_START = '', ACT_DENIED_END = ''] = BROWSER.deniedNote.act.split('{host}');

/** A note the host sent for a browser call the user did not allow: the thread shows it on the browser row. */
export function isBrowserDeniedNote(text: string): boolean {
  if (text === BROWSER.deniedNote.open || text === BROWSER.deniedNote.type) return true;
  if (text.length <= ACT_DENIED_START.length + ACT_DENIED_END.length) return false;
  if (!text.startsWith(ACT_DENIED_START) || !text.endsWith(ACT_DENIED_END)) return false;
  const host = text.slice(ACT_DENIED_START.length, text.length - ACT_DENIED_END.length);
  return host !== '' && !host.includes('\n');
}

/**
 * The browser calls among `entries` the user did not allow: the last browser call with no result before each note the
 * host sent for one.
 */
export function browserNotAllowedCalls(entries: readonly TranscriptEntry[]): ReadonlySet<TranscriptEntry> {
  const out = new Set<TranscriptEntry>();
  let last: TranscriptEntry | null = null;
  for (const entry of entries) {
    if (entry.kind === 'tool') {
      const browser = browserCallOf(entry);
      last = browser !== null && browser.result === null ? entry : null;
    } else if (entry.kind === 'user' && entry.note === true && isBrowserDeniedNote(entry.text) && last !== null) {
      out.add(last);
      last = null;
    }
  }
  return out;
}

/** The last browser call of a turn's entries: its row carries the chip that shows the tab. */
export function lastBrowserCall(entries: readonly TranscriptEntry[]): TranscriptEntry | null {
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    const entry = entries[i]!;
    if (entry.kind === 'tool' && browserCallOf(entry) !== null) return entry;
  }
  return null;
}
