/**
 * The addresses Peek reads: a host on this machine, what the user typed in the address field, and the servers a
 * command printed. Small scanners, no patterns.
 */

function isDecimalOctet(part: string): boolean {
  if (part.length === 0 || part.length > 3) return false;
  for (const ch of part) if (ch < '0' || ch > '9') return false;
  return Number(part) <= 255;
}

/**
 * A host on this machine, as `URL.hostname` gives it: `localhost`, `<name>.localhost`, `127.0.0.0/8` written as four
 * decimal octets, `[::1]`. One trailing dot is the same name. Anything else is not: `0.0.0.0`, a LAN address and the
 * `::ffff:` forms included. Keep in sync with `isLoopbackHost` in `packages/desktop/src/main/window-policy.ts`, which
 * decides the session; the desktop tests compare the two.
 */
export function isLoopbackHost(hostname: string): boolean {
  const host = hostname.toLowerCase();
  if (host === '[::1]' || host === '::1') return true;
  const name = host.endsWith('.') ? host.slice(0, -1) : host;
  if (name === 'localhost') return true;
  if (name.endsWith('.localhost')) {
    const label = name.slice(0, -'.localhost'.length);
    return label !== '' && !label.startsWith('.') && !label.endsWith('.');
  }
  const parts = name.split('.');
  return parts.length === 4 && parts.every(isDecimalOctet) && parts[0] === '127';
}

function parsed(address: string): URL | null {
  try {
    return new URL(address);
  } catch {
    return null;
  }
}

/** What a tab shows at this address: a server on this machine (`http:` or `https:`), an `https:` page, or neither. */
export function tabKindOf(address: string): 'local' | 'web' | null {
  const url = parsed(address);
  if (url === null || (url.protocol !== 'http:' && url.protocol !== 'https:')) return null;
  if (isLoopbackHost(url.hostname)) return 'local';
  return url.protocol === 'https:' ? 'web' : null;
}

/** `host:port` of an address, or the address itself when it does not parse. */
export function hostLabel(address: string): string {
  return parsed(address)?.host ?? address;
}

/** The origin of an address, or null. */
export function originOf(address: string): string | null {
  const url = parsed(address);
  return url === null || url.origin === 'null' ? null : url.origin;
}

/** What Enter in the address field does with the typed text. */
export type AddressTarget =
  | { kind: 'web' | 'local'; url: string }
  /** A plain `http:` page that is not on this machine: the user's browser opens it. */
  | { kind: 'browser'; url: string }
  | { kind: 'invalid' };

const INVALID: AddressTarget = { kind: 'invalid' };

function hasWhitespace(text: string): boolean {
  for (const ch of text) if (ch.trim() === '') return true;
  return false;
}

function isDigits(text: string): boolean {
  if (text === '') return false;
  for (const ch of text) if (ch < '0' || ch > '9') return false;
  return true;
}

/**
 * Text with no `://` that still starts with a scheme (`mailto:a@b.co`, `javascript:…`, `about:blank`): a colon before
 * the path that a port number does not follow. `localhost:5173` and `[::1]:5173` name a host.
 */
function namesScheme(typed: string): boolean {
  if (typed.startsWith('[')) return false;
  const colon = typed.indexOf(':');
  if (colon === -1) return false;
  let end = typed.length;
  for (const stop of ['/', '?', '#']) {
    const at = typed.indexOf(stop);
    if (at !== -1 && at < end) end = at;
  }
  return colon < end && !isDigits(typed.slice(colon + 1, end));
}

/**
 * The address field's Enter. No scheme: a host on this machine gets `http://`, any other `https://`. A server on this
 * machine and an `https:` page open in Peek, any other `http:` page in the browser; every other scheme, text with a
 * space, and text that is no address are invalid.
 */
export function parseAddress(text: string): AddressTarget {
  const typed = text.trim();
  if (typed === '' || hasWhitespace(typed)) return INVALID;
  let url: URL | null;
  if (typed.includes('://')) {
    url = parsed(typed);
  } else {
    if (namesScheme(typed)) return INVALID;
    const plain = parsed(`http://${typed}`);
    url = plain !== null && isLoopbackHost(plain.hostname) ? plain : parsed(`https://${typed}`);
  }
  if (url === null || url.hostname === '' || (url.protocol !== 'http:' && url.protocol !== 'https:')) return INVALID;
  if (isLoopbackHost(url.hostname)) return { kind: 'local', url: url.href };
  return url.protocol === 'https:' ? { kind: 'web', url: url.href } : { kind: 'browser', url: url.href };
}

const ESC = 0x1b;
/** The 8-bit control sequence introducer. */
const CSI8 = 0x9b;
const BEL = 0x07;
/** The 8-bit string terminator. */
const ST8 = 0x9c;

/** Where a control sequence that starts at `from` (after its introducer) ends: after its final byte 0x40–0x7e. */
function csiEnd(text: string, from: number): number {
  let i = from;
  while (i < text.length) {
    const code = text.charCodeAt(i);
    if (code >= 0x40 && code <= 0x7e) return i + 1;
    // Parameter and intermediate bytes; anything else ends a broken sequence and stays.
    if (code < 0x20 || code > 0x3f) return i;
    i += 1;
  }
  return i;
}

/** Where an operating system command (`ESC ]`, as hyperlinks and titles are written) ends: after BEL or `ESC \`. */
function oscEnd(text: string, from: number): number {
  let i = from;
  while (i < text.length) {
    const code = text.charCodeAt(i);
    if (code === BEL || code === ST8) return i + 1;
    if (code === ESC && text.charCodeAt(i + 1) === 0x5c) return i + 2;
    i += 1;
  }
  return i;
}

/**
 * `text` without terminal escape sequences: control sequences (`ESC [` … or the 8-bit introducer, the colors and bolds
 * a dev server prints), operating system commands (`ESC ]` … BEL or `ESC \`), character set picks (`ESC ( B`), and any
 * other `ESC` with the one character after it.
 */
export function stripAnsi(text: string): string {
  let out = '';
  let from = 0;
  let i = 0;
  while (i < text.length) {
    const code = text.charCodeAt(i);
    if (code !== ESC && code !== CSI8) {
      i += 1;
      continue;
    }
    out += text.slice(from, i);
    if (code === CSI8) {
      i = csiEnd(text, i + 1);
    } else {
      const next = text.charCodeAt(i + 1);
      if (next === 0x5b) i = csiEnd(text, i + 2);
      else if (next === 0x5d) i = oscEnd(text, i + 2);
      else if (next === 0x28 || next === 0x29) i = Math.min(text.length, i + 3);
      else i = Math.min(text.length, i + 2);
    }
    from = i;
  }
  return from === 0 ? text : out + text.slice(from);
}

/** A character that ends an address in a command's output. */
function endsAddress(ch: string): boolean {
  if (ch.charCodeAt(0) <= 0x20 || ch.charCodeAt(0) === 0x7f) return true;
  return '"\'`<>()[]{}|\\^'.includes(ch);
}

/** Punctuation that closes a sentence after an address and is not part of it. */
function isTrailingPunctuation(ch: string): boolean {
  return '.,;:!?'.includes(ch);
}

/** The end of the address that starts at `start` with `http://` or `https://`. An IPv6 host keeps its brackets. */
function addressEnd(text: string, start: number): number {
  let i = text.indexOf('://', start) + 3;
  if (text[i] === '[') {
    const close = text.indexOf(']', i);
    if (close === -1) return i;
    i = close + 1;
  }
  while (i < text.length && !endsAddress(text[i]!)) i += 1;
  while (i > start && isTrailingPunctuation(text[i - 1]!)) i -= 1;
  return i;
}

function nextWebScheme(text: string, from: number): number {
  const http = text.indexOf('http://', from);
  const https = text.indexOf('https://', from);
  if (http === -1) return https;
  return https === -1 ? http : Math.min(http, https);
}

/** A server a command printed: the address it printed, and `host:port` for the chip. */
export interface LocalServer {
  url: string;
  label: string;
}

/** At most this many chips on one command's row. */
export const SERVER_CHIP_MAX = 2;

/**
 * The servers on this machine a command printed: every loopback `http:` / `https:` address in its output, after the
 * terminal escapes are gone (Vite bolds the port: `http://localhost:\x1b[1m5173\x1b[22m/`), one per origin, in the order
 * printed, at most `max`.
 */
export function findLocalServers(output: string, max: number = SERVER_CHIP_MAX): LocalServer[] {
  const text = stripAnsi(output);
  const servers: LocalServer[] = [];
  const origins = new Set<string>();
  let at = 0;
  while (servers.length < max) {
    const start = nextWebScheme(text, at);
    if (start === -1) break;
    const end = addressEnd(text, start);
    at = Math.max(end, start + 1);
    const url = parsed(text.slice(start, end));
    if (url === null || !isLoopbackHost(url.hostname) || origins.has(url.origin)) continue;
    origins.add(url.origin);
    servers.push({ url: url.href, label: url.host });
  }
  return servers;
}
