/**
 * The input of a browser tool, read leniently: small models write a ref as `"E12"`, `"@e12"` or `12`, an address
 * without its scheme, a key as `"esc"`. `mlx_browser` and the host both read a call here, so the call the host signs
 * is the call the server sends. Unknown properties are ignored. No imports: both sides use it.
 */

export const BROWSER_TOOL_NAMES = [
  'browser_open',
  'browser_click',
  'browser_type',
  'browser_press',
  'browser_snapshot',
  'browser_read',
  'browser_scroll',
  'browser_back',
  'browser_screenshot',
] as const;
export type BrowserToolName = (typeof BROWSER_TOOL_NAMES)[number];

/** The keys `browser_press` takes, in the order of its schema. */
export const BROWSER_KEYS = [
  'Enter',
  'Escape',
  'Tab',
  'Shift+Tab',
  'ArrowDown',
  'ArrowUp',
  'ArrowLeft',
  'ArrowRight',
  'PageDown',
  'PageUp',
  'Home',
  'End',
  'Backspace',
  'Space',
] as const;
export type BrowserKey = (typeof BROWSER_KEYS)[number];

/** The canonical call: what {@link readBrowserArgs} returns and what the host signs. */
export type BrowserCall =
  | { tool: 'browser_open'; url: string }
  | { tool: 'browser_click'; ref: string }
  | { tool: 'browser_type'; ref: string; text: string; press: 'Enter' | 'Tab' | null }
  | { tool: 'browser_press'; key: BrowserKey }
  | { tool: 'browser_snapshot'; offset: number; find: string | null }
  | { tool: 'browser_read'; offset: number; find: string | null }
  | { tool: 'browser_scroll'; direction: 'down' | 'up' }
  | { tool: 'browser_back' }
  | { tool: 'browser_screenshot' };

/** The server name the agent puts before a tool name: `mlx_browser__browser_open`. */
export const BROWSER_TOOL_PREFIX = 'mlx_browser__';
export const URL_MAX_CHARS = 2048;
export const TEXT_MAX_CHARS = 2000;
export const FIND_MAX_CHARS = 100;
export const SNAPSHOT_OFFSET_MAX = 3000;
export const READ_OFFSET_MAX = 500_000;
const REF_DIGITS_MAX = 9;

const REF_KEYS = ['ref', 'element', 'target', 'id'] as const;
const URL_KEYS = ['url', 'address', 'href', 'link'] as const;
const TEXT_KEYS = ['text', 'value', 'query', 'input'] as const;
const PRESS_KEYS = ['press', 'submit', 'then'] as const;
const KEY_KEYS = ['key', 'keys', 'press'] as const;
const OFFSET_KEYS = ['offset', 'start'] as const;
const FIND_KEYS = ['find', 'search', 'words'] as const;
const DIRECTION_KEYS = ['direction', 'dir'] as const;

/** Key words as a model may write them: lower case, with spaces, `+`, `-` and `_` taken out. */
const KEY_WORDS: Readonly<Record<string, BrowserKey>> = {
  enter: 'Enter',
  return: 'Enter',
  esc: 'Escape',
  escape: 'Escape',
  tab: 'Tab',
  shifttab: 'Shift+Tab',
  backtab: 'Shift+Tab',
  down: 'ArrowDown',
  arrowdown: 'ArrowDown',
  up: 'ArrowUp',
  arrowup: 'ArrowUp',
  left: 'ArrowLeft',
  arrowleft: 'ArrowLeft',
  right: 'ArrowRight',
  arrowright: 'ArrowRight',
  pgdn: 'PageDown',
  pgdown: 'PageDown',
  pagedown: 'PageDown',
  pgup: 'PageUp',
  pageup: 'PageUp',
  home: 'Home',
  end: 'End',
  backspace: 'Backspace',
  space: 'Space',
  spacebar: 'Space',
};

function isToolName(name: string): name is BrowserToolName {
  return (BROWSER_TOOL_NAMES as readonly string[]).includes(name);
}

/** The bare tool name of `browser_open` or `mlx_browser__browser_open`, else null. */
export function browserToolName(name: string): BrowserToolName | null {
  const bare = name.startsWith(BROWSER_TOOL_PREFIX) ? name.slice(BROWSER_TOOL_PREFIX.length) : name;
  return isToolName(bare) ? bare : null;
}

/** An object, a JSON text of an object, or nothing (no arguments); else null. */
function inputRecord(input: unknown): Record<string, unknown> | null {
  if (input === undefined || input === null) return {};
  let value: unknown = input;
  if (typeof input === 'string') {
    try {
      value = JSON.parse(input);
    } catch {
      return null;
    }
  }
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  return value as Record<string, unknown>;
}

/** The value of the first key that is there (null counts as not there). */
function firstOf(r: Record<string, unknown>, keys: readonly string[]): unknown {
  for (const key of keys) {
    if (Object.hasOwn(r, key) && r[key] !== undefined && r[key] !== null) return r[key];
  }
  return undefined;
}

function allDigits(text: string): boolean {
  if (text === '') return false;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 48 || c > 57) return false;
  }
  return true;
}

function codePoints(text: string): number {
  let n = 0;
  for (const _ of text) n += 1;
  return n;
}

function cutCodePoints(text: string, max: number): string {
  let n = 0;
  let end = 0;
  for (const ch of text) {
    if (n === max) break;
    n += 1;
    end += ch.length;
  }
  return text.slice(0, end);
}

/**
 * `"e12"`, `"E12"`, `"@e12"`, `"[e12]"`, `"ref=e12"`, `"12"` or `12` as `"e12"`; else null. Refs run from e1 to
 * e999999999, as MAIN reads them: MAIN drops a call with any other ref unanswered.
 */
export function readRef(value: unknown): string | null {
  if (typeof value === 'number') {
    if (!Number.isInteger(value) || value < 1 || value >= 10 ** REF_DIGITS_MAX) return null;
    return `e${value}`;
  }
  if (typeof value !== 'string') return null;
  let text = value.trim();
  if (text.slice(0, 4).toLowerCase() === 'ref=') text = text.slice(4).trim();
  if (text.startsWith('[') && text.endsWith(']')) text = text.slice(1, -1).trim();
  if (text.startsWith('@')) text = text.slice(1);
  if (text.startsWith('e') || text.startsWith('E')) text = text.slice(1);
  if (!allDigits(text) || text.length > REF_DIGITS_MAX || text[0] === '0') return null;
  return `e${text}`;
}

/** A host on this machine as `URL.hostname` gives it (the desktop's `isLoopbackHost`). */
export function isLoopbackHostname(hostname: string): boolean {
  const host = hostname.toLowerCase();
  if (host === '[::1]' || host === '::1') return true;
  const name = host.endsWith('.') ? host.slice(0, -1) : host;
  if (name === 'localhost') return true;
  if (name.endsWith('.localhost')) {
    const label = name.slice(0, -'.localhost'.length);
    return label !== '' && !label.startsWith('.') && !label.endsWith('.');
  }
  const parts = name.split('.');
  if (parts.length !== 4 || parts[0] !== '127') return false;
  for (const part of parts) if (!allDigits(part) || part.length > 3 || Number(part) > 255) return false;
  return true;
}

function isSchemeChar(c: number, first: boolean): boolean {
  const letter = (c >= 65 && c <= 90) || (c >= 97 && c <= 122);
  if (first) return letter;
  return letter || (c >= 48 && c <= 57) || c === 43 || c === 45 || c === 46;
}

/** The text starts with `<scheme>://`. */
function hasScheme(text: string): boolean {
  const colon = text.indexOf(':');
  if (colon < 1 || !text.startsWith('//', colon + 1)) return false;
  for (let i = 0; i < colon; i++) if (!isSchemeChar(text.charCodeAt(i), i === 0)) return false;
  return true;
}

function parseUrl(text: string): URL | null {
  try {
    return new URL(text);
  } catch {
    return null;
  }
}

/**
 * The address a model wrote, as a whole `http(s)` address, or null. A text with no `<scheme>://` is a host, an optional
 * `:<port>` and the rest: `localhost:5173` and `127.0.0.1:8000/a` become `http://…`, any other host `https://…`
 * (`new URL` alone reads `localhost:5173` as the scheme `localhost:`). `http:` stays only for a host on this machine.
 */
export function readUrl(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const text = value.trim();
  if (text === '' || text.length > URL_MAX_CHARS) return null;
  let url: URL | null;
  if (hasScheme(text)) {
    url = parseUrl(text);
    if (url === null) return null;
    if (url.protocol === 'http:' && !isLoopbackHostname(url.hostname)) url = parseUrl(`https:${url.href.slice(5)}`);
  } else {
    let headEnd = text.length;
    for (const stop of ['/', '?', '#']) {
      const at = text.indexOf(stop);
      if (at !== -1 && at < headEnd) headEnd = at;
    }
    const head = text.slice(0, headEnd);
    let hostEnd: number;
    if (head.startsWith('[')) {
      const close = head.indexOf(']');
      if (close === -1) return null;
      hostEnd = close + 1;
    } else {
      const colon = head.indexOf(':');
      hostEnd = colon === -1 ? head.length : colon;
    }
    if (hostEnd === 0) return null;
    const port = head.slice(hostEnd);
    if (port !== '' && (port[0] !== ':' || port.length < 2 || port.length > 6 || !allDigits(port.slice(1)))) {
      return null;
    }
    url = parseUrl(`http://${text}`);
    if (url === null) return null;
    if (!isLoopbackHostname(url.hostname)) url = parseUrl(`https://${text}`);
  }
  if (url === null || (url.protocol !== 'https:' && url.protocol !== 'http:')) return null;
  if (url.protocol === 'http:' && !isLoopbackHostname(url.hostname)) return null;
  return url.href.length <= URL_MAX_CHARS ? url.href : null;
}

/** A text or a finite number as text, at most {@link TEXT_MAX_CHARS} characters; else null. */
export function readText(value: unknown): string | null {
  let text: string;
  if (typeof value === 'string') text = value;
  else if (typeof value === 'number' && Number.isFinite(value)) text = String(value);
  else return null;
  return codePoints(text) <= TEXT_MAX_CHARS ? text : null;
}

/** The key to press after typing; anything else is no key. */
export function readPress(value: unknown): 'Enter' | 'Tab' | null {
  if (value === true) return 'Enter';
  if (typeof value !== 'string') return null;
  if (value === '\n' || value === '\r' || value === '\r\n') return 'Enter';
  if (value === '\t') return 'Tab';
  const word = value.trim().toLowerCase();
  if (word === 'enter' || word === 'return' || word === 'yes' || word === 'true') return 'Enter';
  if (word === 'tab') return 'Tab';
  return null;
}

/** One key of {@link BROWSER_KEYS}, written in any case and with the usual short names; else null. */
export function readKey(value: unknown): BrowserKey | null {
  let raw = value;
  if (Array.isArray(raw) && raw.length === 1) raw = raw[0];
  if (typeof raw !== 'string') return null;
  if (raw === ' ') return 'Space';
  let word = '';
  for (const ch of raw.trim().toLowerCase()) {
    if (ch !== ' ' && ch !== '+' && ch !== '-' && ch !== '_') word += ch;
  }
  return Object.hasOwn(KEY_WORDS, word) ? KEY_WORDS[word]! : null;
}

/** A whole number or digit text clamped to 0..max; absent is 0; anything else is null. */
function readOffset(value: unknown, max: number): number | null {
  if (value === undefined) return 0;
  let n: number;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return null;
    n = Math.trunc(value);
  } else if (typeof value === 'string' && allDigits(value.trim())) {
    n = Number(value.trim());
  } else {
    return null;
  }
  return Math.min(max, Math.max(0, n));
}

/** Words to find, trimmed and cut to {@link FIND_MAX_CHARS}; empty or absent is null. */
function readFind(value: unknown): string | null | undefined {
  if (value === undefined) return null;
  let text: string;
  if (typeof value === 'string') text = value;
  else if (typeof value === 'number' && Number.isFinite(value)) text = String(value);
  else return undefined;
  const words = cutCodePoints(text.trim(), FIND_MAX_CHARS).trim();
  return words === '' ? null : words;
}

function readDirection(value: unknown): 'down' | 'up' | null {
  if (value === undefined) return 'down';
  if (typeof value !== 'string') return null;
  const word = value.trim().toLowerCase();
  if (word === 'down' || word === 'bottom') return 'down';
  if (word === 'up' || word === 'top') return 'up';
  return null;
}

/** The canonical call of a browser tool, or null when the input cannot be read (`bad-request`). */
export function readBrowserArgs(tool: string, input: unknown): BrowserCall | null {
  const name = browserToolName(tool);
  const r = inputRecord(input);
  if (name === null || r === null) return null;
  switch (name) {
    case 'browser_open': {
      const url = readUrl(firstOf(r, URL_KEYS));
      return url === null ? null : { tool: name, url };
    }
    case 'browser_click': {
      const ref = readRef(firstOf(r, REF_KEYS));
      return ref === null ? null : { tool: name, ref };
    }
    case 'browser_type': {
      const ref = readRef(firstOf(r, REF_KEYS));
      const text = readText(firstOf(r, TEXT_KEYS));
      if (ref === null || text === null) return null;
      return { tool: name, ref, text, press: readPress(firstOf(r, PRESS_KEYS)) };
    }
    case 'browser_press': {
      const key = readKey(firstOf(r, KEY_KEYS));
      return key === null ? null : { tool: name, key };
    }
    case 'browser_snapshot':
    case 'browser_read': {
      const offset = readOffset(
        firstOf(r, OFFSET_KEYS),
        name === 'browser_read' ? READ_OFFSET_MAX : SNAPSHOT_OFFSET_MAX,
      );
      const find = readFind(firstOf(r, FIND_KEYS));
      if (offset === null || find === undefined) return null;
      return { tool: name, offset, find };
    }
    case 'browser_scroll': {
      const direction = readDirection(firstOf(r, DIRECTION_KEYS));
      return direction === null ? null : { tool: name, direction };
    }
    case 'browser_back':
    case 'browser_screenshot':
      return { tool: name };
  }
}

/** The values of a call in the fixed field order of {@link BrowserCall}. */
function callValues(call: BrowserCall): Array<string | number | null> {
  switch (call.tool) {
    case 'browser_open':
      return [call.url];
    case 'browser_click':
      return [call.ref];
    case 'browser_type':
      return [call.ref, call.text, call.press];
    case 'browser_press':
      return [call.key];
    case 'browser_snapshot':
    case 'browser_read':
      return [call.offset, call.find];
    case 'browser_scroll':
      return [call.direction];
    case 'browser_back':
    case 'browser_screenshot':
      return [];
  }
}

const CALL_FIELDS: Readonly<Record<BrowserToolName, readonly string[]>> = {
  browser_open: ['url'],
  browser_click: ['ref'],
  browser_type: ['ref', 'text', 'press'],
  browser_press: ['key'],
  browser_snapshot: ['offset', 'find'],
  browser_read: ['offset', 'find'],
  browser_scroll: ['direction'],
  browser_back: [],
  browser_screenshot: [],
};

/**
 * A call exactly as {@link readBrowserArgs} writes it (the host reads a socket request this way): the bare tool name,
 * every field of its shape and no other, each already canonical. Else null.
 */
export function exactBrowserCall(value: unknown): BrowserCall | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const r = value as Record<string, unknown>;
  if (typeof r.tool !== 'string' || !isToolName(r.tool)) return null;
  const fields = CALL_FIELDS[r.tool];
  const keys = Object.keys(r);
  if (keys.length !== fields.length + 1 || !fields.every((field) => Object.hasOwn(r, field))) return null;
  const input: Record<string, unknown> = {};
  for (const field of fields) input[field] = r[field];
  const call = readBrowserArgs(r.tool, input);
  if (call === null) return null;
  for (const field of fields) {
    if (r[field] !== (call as unknown as Record<string, unknown>)[field]) return null;
  }
  return call;
}

/** The text the host signs (`sha256` hex of it): the tool, a NUL, then the values as JSON. */
export function canonicalText(call: BrowserCall): string {
  return `${call.tool}\0${JSON.stringify(callValues(call))}`;
}
