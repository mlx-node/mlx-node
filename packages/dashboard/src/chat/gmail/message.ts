/**
 * A Gmail API message `payload` as plain text: headers by name, the text of the body (plain text first, else HTML
 * turned to text), quoted replies trimmed, and the attachments by name and size. Hand-written scanners only: mail is
 * written by strangers, so nothing here may run long on a crafted input (every loop moves forward).
 */

import { list, record, text } from './http.js';
import type { GmailAttachment } from './result-text.js';

/** Bytes of one part body that are decoded at most. */
const PART_MAX_BYTES = 2 * 1024 * 1024;
/** Distinct character references a plain part may hold and still be decoded; more keeps it as written. */
const REFERENCES_MAX = 64;
const PARTS_MAX = 200;
const DEPTH_MAX = 12;
const LINK_MAX_CHARS = 120;

export const TRIMMED_NOTE = '[earlier quoted text trimmed]';

/** The value of the first header of that name (case does not matter), or ''. */
export function header(payload: Record<string, unknown> | null, name: string): string {
  const want = name.toLowerCase();
  for (const item of list(payload?.headers)) {
    const h = record(item);
    if (h !== null && text(h.name).toLowerCase() === want) return text(h.value);
  }
  return '';
}

/** A base64url text as bytes; null when it holds another character. */
export function base64UrlBytes(data: string): Buffer | null {
  for (let i = 0; i < data.length; i++) {
    const c = data.charCodeAt(i);
    const ok =
      (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 45 || c === 95 || c === 61;
    if (!ok) return null;
  }
  return Buffer.from(data, 'base64url');
}

/** The `charset` parameter of a Content-Type value, lower-cased; '' when there is none. */
export function charsetOf(contentType: string): string {
  for (const piece of contentType.split(';').slice(1)) {
    const eq = piece.indexOf('=');
    if (eq === -1 || piece.slice(0, eq).trim().toLowerCase() !== 'charset') continue;
    let value = piece.slice(eq + 1).trim();
    if (value.length >= 2 && value.startsWith('"') && value.endsWith('"')) value = value.slice(1, -1);
    return value.toLowerCase();
  }
  return '';
}

function decodeBytes(bytes: Buffer, charset: string): string {
  try {
    return new TextDecoder(charset === '' ? 'utf-8' : charset).decode(bytes);
  } catch {
    return new TextDecoder('utf-8').decode(bytes);
  }
}

interface Walked {
  plain: string[];
  html: string[];
  attachments: GmailAttachment[];
}

function walk(part: Record<string, unknown>, out: Walked, depth: number, seen: { parts: number }): void {
  if (depth > DEPTH_MAX || seen.parts >= PARTS_MAX) return;
  seen.parts += 1;
  const mime = text(part.mimeType).toLowerCase();
  const filename = text(part.filename);
  const body = record(part.body);
  const size = typeof body?.size === 'number' && Number.isFinite(body.size) && body.size >= 0 ? body.size : 0;
  if (filename !== '') {
    out.attachments.push({ name: filename, size });
    return;
  }
  if (mime.startsWith('multipart/')) {
    const children = list(part.parts)
      .map(record)
      .filter((p): p is Record<string, unknown> => p !== null);
    if (mime === 'multipart/alternative') {
      const plain = children.find((c) => text(c.mimeType).toLowerCase() === 'text/plain');
      const html = children.find((c) => text(c.mimeType).toLowerCase() === 'text/html');
      const chosen = plain ?? html ?? children.at(-1);
      const fixed =
        plain !== undefined && html !== undefined && text(plain.filename) === '' ? decodedPlain(plain, html) : null;
      for (const c of children) {
        if (c === chosen && fixed !== null) {
          if (depth + 1 <= DEPTH_MAX && seen.parts < PARTS_MAX) {
            seen.parts += 1;
            out.plain.push(fixed);
          }
        } else if (c === chosen || text(c.filename) !== '') walk(c, out, depth + 1, seen);
      }
      return;
    }
    for (const c of children) walk(c, out, depth + 1, seen);
    return;
  }
  if (mime !== 'text/plain' && mime !== 'text/html') return;
  const decoded = partText(part);
  if (decoded === null) return;
  if (mime === 'text/plain') out.plain.push(decoded);
  else out.html.push(decoded);
}

/** The decoded body of one leaf part in its charset; null when it has none or it is too large. */
function partText(part: Record<string, unknown>): string | null {
  const data = text(record(part.body)?.data);
  if (data === '' || data.length > (PART_MAX_BYTES * 4) / 3 + 4) return null;
  const bytes = base64UrlBytes(data);
  if (bytes === null) return null;
  return decodeBytes(bytes, charsetOf(header(part, 'Content-Type')));
}

/**
 * The plain part with its character references decoded, when it is the HTML part with the tags cut: QQ Mail writes
 * `Time &nbsp; Tuesday` so. Only a reference that ends in `;` counts (`?id=37&copy=1` stays a URL). Null keeps the plain
 * part as written: it holds no such reference, the HTML source lacks one of them, the HTML shows a reference as text
 * (written on purpose, as in a code sample), or decoding would make {@link trimQuoted} cut another line.
 */
function decodedPlain(plain: Record<string, unknown>, html: Record<string, unknown>): string | null {
  const value = partText(plain);
  if (value === null) return null;
  const written = new Set<string>();
  const lines = value.split('\n');
  const decoded = lines.map((line) => decodeTerminated(line, written));
  if (written.size === 0 || written.size > REFERENCES_MAX) return null;
  const markup = partText(html);
  if (markup === null || showsReference(markup)) return null;
  for (const reference of written) if (!markup.includes(reference)) return null;
  for (let i = 0; i < lines.length; i++) {
    const was = lines[i]!;
    const now = decoded[i]!;
    if (now.trimStart().startsWith('>') !== was.trimStart().startsWith('>')) return null;
    if (isQuoteHead(now, decoded[i + 1]) !== isQuoteHead(was, lines[i + 1])) return null;
  }
  return decoded.join('\n');
}

/**
 * The text with each reference that ends in `;` decoded, and added to `written` as written. A reference with no `;`,
 * or one that decodes to a line break, stays as written.
 */
function decodeTerminated(value: string, written: Set<string>): string {
  let out = '';
  let from = 0;
  let amp = value.indexOf('&');
  while (amp !== -1) {
    const entity = entityAt(value, amp);
    if (entity !== null && value[entity.end - 1] === ';' && !/[\r\n]/.test(entity.text)) {
      written.add(value.slice(amp, entity.end));
      out += value.slice(from, amp) + entity.text;
      from = entity.end;
      amp = value.indexOf('&', from);
    } else {
      amp = value.indexOf('&', amp + 1);
    }
  }
  return out + value.slice(from);
}

/** Whether the HTML source shows a reference as text: an escaped ampersand that starts one (`&amp;nbsp;`). */
function showsReference(markup: string): boolean {
  for (let amp = markup.indexOf('&'); amp !== -1; amp = markup.indexOf('&', amp + 1)) {
    const entity = entityAt(markup, amp);
    if (entity?.text !== '&') continue;
    const probe = `&${markup.slice(entity.end, entity.end + 12)}`;
    const shown = entityAt(probe, 0);
    if (shown !== null && probe[shown.end - 1] === ';') return true;
  }
  return false;
}

export interface MessageText {
  text: string;
  attachments: GmailAttachment[];
}

/** The text and the attachments of one message payload. Plain text wins over HTML; quoted replies are trimmed. */
export function messageText(payload: unknown): MessageText {
  const part = record(payload);
  const out: Walked = { plain: [], html: [], attachments: [] };
  if (part !== null) walk(part, out, 0, { parts: 0 });
  const raw =
    out.plain.length > 0
      ? trimQuoted(normalizeNewlines(out.plain.join('\n\n')))
      : out.html.map((h) => trimQuoted(htmlToText(h))).join('\n\n');
  return { text: tidy(raw), attachments: out.attachments };
}

function normalizeNewlines(value: string): string {
  let out = '';
  for (let i = 0; i < value.length; i++) {
    const c = value[i]!;
    if (c === '\r') {
      out += '\n';
      if (value[i + 1] === '\n') i += 1;
    } else out += c;
  }
  return out;
}

/** Lines trimmed at their end, runs of blank lines kept to one, no blank start or end. */
function tidy(value: string): string {
  const lines: string[] = [];
  for (const line of value.split('\n')) {
    const trimmed = line.trimEnd();
    if (trimmed === '' && (lines.length === 0 || lines[lines.length - 1] === '')) continue;
    lines.push(trimmed);
  }
  while (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
  return lines.join('\n');
}

function isQuoteHead(line: string, next: string | undefined): boolean {
  const t = line.trim();
  if (t.startsWith('On ') && (t.endsWith('wrote:') || (next !== undefined && next.trim().endsWith('wrote:')))) {
    return true;
  }
  const lower = t.toLowerCase();
  if (lower.startsWith('-----') && lower.includes('original message')) return true;
  return lower.startsWith('________________') && next !== undefined && next.trim().toLowerCase().startsWith('from:');
}

/**
 * Plain text without the quoted earlier mail: everything from the first "On … wrote:", "-----Original Message-----" or
 * Outlook "____ / From:" line, and every line that starts with `>`, is left out; one note says so.
 */
export function trimQuoted(value: string): string {
  const lines = value.split('\n');
  const kept: string[] = [];
  let trimmed = false;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!;
    if (isQuoteHead(line, lines[i + 1])) {
      trimmed = true;
      break;
    }
    if (line.trimStart().startsWith('>')) {
      trimmed = true;
      continue;
    }
    kept.push(line);
  }
  const body = tidy(kept.join('\n'));
  return trimmed ? (body === '' ? TRIMMED_NOTE : `${body}\n\n${TRIMMED_NOTE}`) : body;
}

const NAMED_ENTITIES: Readonly<Record<string, string>> = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
  nbsp: ' ',
  hellip: '…',
  mdash: '—',
  ndash: '–',
  lsquo: '‘',
  rsquo: '’',
  ldquo: '“',
  rdquo: '”',
  laquo: '«',
  raquo: '»',
  bull: '•',
  middot: '·',
  copy: '©',
  reg: '®',
  trade: '™',
  euro: '€',
  pound: '£',
  yen: '¥',
  cent: '¢',
  times: '×',
  deg: '°',
  zwnj: '',
  zwj: '',
  shy: '',
};

function isAlnum(c: number): boolean {
  return (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122);
}

/** One entity at `at` (the `&`): its text and the index after it, or null when it is no entity. */
function entityAt(value: string, at: number): { text: string; end: number } | null {
  let i = at + 1;
  if (value[i] === '#') {
    i += 1;
    const hex = value[i] === 'x' || value[i] === 'X';
    if (hex) i += 1;
    const start = i;
    while (i < value.length && i - start < 8) {
      const c = value.charCodeAt(i);
      const digit = (c >= 48 && c <= 57) || (hex && ((c >= 65 && c <= 70) || (c >= 97 && c <= 102)));
      if (!digit) break;
      i += 1;
    }
    if (i === start) return null;
    const code = Number.parseInt(value.slice(start, i), hex ? 16 : 10);
    const end = value[i] === ';' ? i + 1 : i;
    if (!Number.isFinite(code) || code <= 0 || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) {
      return { text: '', end };
    }
    return { text: String.fromCodePoint(code), end };
  }
  const start = i;
  while (i < value.length && i - start < 10 && isAlnum(value.charCodeAt(i))) i += 1;
  const name = value.slice(start, i);
  if (!Object.hasOwn(NAMED_ENTITIES, name)) return null;
  return { text: NAMED_ENTITIES[name]!, end: value[i] === ';' ? i + 1 : i };
}

/** HTML character references as text; an unknown one stays as written. */
export function decodeEntities(value: string): string {
  if (!value.includes('&')) return value;
  let out = '';
  let i = 0;
  while (i < value.length) {
    const amp = value.indexOf('&', i);
    if (amp === -1) {
      out += value.slice(i);
      break;
    }
    out += value.slice(i, amp);
    const entity = entityAt(value, amp);
    if (entity === null) {
      out += '&';
      i = amp + 1;
    } else {
      out += entity.text;
      i = entity.end;
    }
  }
  return out;
}

const SKIPPED = new Set(['script', 'style', 'head', 'title', 'template', 'noscript', 'svg', 'object']);
const BLOCKS = new Set([
  'p',
  'div',
  'br',
  'tr',
  'table',
  'ul',
  'ol',
  'li',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'hr',
  'section',
  'article',
  'header',
  'footer',
  'pre',
  'center',
  'dl',
  'dt',
  'dd',
]);
const VOID = new Set(['br', 'hr', 'img', 'meta', 'link', 'input', 'col', 'area', 'base', 'wbr', 'source']);

interface Tag {
  name: string;
  closing: boolean;
  selfClosing: boolean;
  attrs: Map<string, string>;
  end: number;
}

function isSpaceCode(c: number): boolean {
  return c === 32 || c === 9 || c === 10 || c === 13 || c === 12;
}

/** The tag that starts at `at` (a `<` followed by a letter or `/`), or null. */
function readTag(html: string, at: number): Tag | null {
  let i = at + 1;
  const closing = html[i] === '/';
  if (closing) i += 1;
  const start = i;
  while (i < html.length && (isAlnum(html.charCodeAt(i)) || html[i] === '-' || html[i] === ':')) i += 1;
  if (i === start) return null;
  const name = html.slice(start, i).toLowerCase();
  const attrs = new Map<string, string>();
  let selfClosing = false;
  while (i < html.length && html[i] !== '>') {
    const c = html.charCodeAt(i);
    if (isSpaceCode(c)) {
      i += 1;
      continue;
    }
    if (html[i] === '/') {
      selfClosing = true;
      i += 1;
      continue;
    }
    const nameStart = i;
    while (
      i < html.length &&
      !isSpaceCode(html.charCodeAt(i)) &&
      html[i] !== '=' &&
      html[i] !== '>' &&
      html[i] !== '/'
    ) {
      i += 1;
    }
    const attr = html.slice(nameStart, i).toLowerCase();
    if (i === nameStart) {
      i += 1;
      continue;
    }
    let value = '';
    while (i < html.length && isSpaceCode(html.charCodeAt(i))) i += 1;
    if (html[i] === '=') {
      i += 1;
      while (i < html.length && isSpaceCode(html.charCodeAt(i))) i += 1;
      const quote = html[i];
      if (quote === '"' || quote === "'") {
        const close = html.indexOf(quote, i + 1);
        const stop = close === -1 ? html.length : close;
        value = html.slice(i + 1, stop);
        i = stop + 1;
      } else {
        const vStart = i;
        while (i < html.length && !isSpaceCode(html.charCodeAt(i)) && html[i] !== '>') i += 1;
        value = html.slice(vStart, i);
      }
    }
    if (!attrs.has(attr)) attrs.set(attr, decodeEntities(value));
  }
  return { name, closing, selfClosing: selfClosing || VOID.has(name), attrs, end: Math.min(html.length, i + 1) };
}

/** An element whose content is a quote of earlier mail: a `blockquote`, Gmail's `gmail_quote`, Yahoo's quote. */
function isQuoteElement(tag: Tag): boolean {
  if (tag.name === 'blockquote') return true;
  const classes = (tag.attrs.get('class') ?? '').split(' ');
  return classes.includes('gmail_quote') || classes.includes('yahoo_quoted') || tag.attrs.get('id') === 'divRplyFwdMsg';
}

/** The end of the element opened by `open` (after its matching close tag), counting nested tags of the same name. */
function skipElement(html: string, open: Tag): number {
  let depth = 1;
  let i = open.end;
  while (i < html.length) {
    const lt = html.indexOf('<', i);
    if (lt === -1) return html.length;
    const tag = readTag(html, lt);
    if (tag === null) {
      i = lt + 1;
      continue;
    }
    i = tag.end;
    if (tag.name !== open.name || tag.selfClosing) continue;
    depth += tag.closing ? -1 : 1;
    if (depth === 0) return i;
  }
  return html.length;
}

/**
 * HTML mail as plain text: block elements end lines, list items start with `- `, links keep a short `http(s)` address
 * after their text, scripts, styles and quoted earlier mail are left out, and runs of white space collapse.
 */
export function htmlToText(html: string): string {
  let out = '';
  let pendingSpace = false;
  let link: string | null = null;
  let linkText = '';
  let quoted = false;
  const newline = (): void => {
    pendingSpace = false;
    if (out !== '' && !out.endsWith('\n')) out += '\n';
  };
  const word = (value: string): void => {
    if (value === '') return;
    if (pendingSpace && out !== '' && !out.endsWith('\n') && !out.endsWith(' ')) out += ' ';
    pendingSpace = false;
    out += value;
    if (link !== null) linkText += value;
  };
  const textRun = (raw: string): void => {
    const decoded = decodeEntities(raw);
    let current = '';
    for (const ch of decoded) {
      if (isSpaceCode(ch.charCodeAt(0)) || ch === '\u00a0') {
        if (current !== '') word(current);
        current = '';
        pendingSpace = true;
      } else current += ch;
    }
    if (current !== '') word(current);
  };
  let i = 0;
  while (i < html.length) {
    const lt = html.indexOf('<', i);
    if (lt === -1) {
      textRun(html.slice(i));
      break;
    }
    if (lt > i) textRun(html.slice(i, lt));
    if (html.startsWith('<!--', lt)) {
      const close = html.indexOf('-->', lt + 4);
      i = close === -1 ? html.length : close + 3;
      continue;
    }
    if (html[lt + 1] === '!' || html[lt + 1] === '?') {
      const close = html.indexOf('>', lt + 1);
      i = close === -1 ? html.length : close + 1;
      continue;
    }
    const tag = readTag(html, lt);
    if (tag === null) {
      textRun('<');
      i = lt + 1;
      continue;
    }
    i = tag.end;
    if (!tag.closing && !tag.selfClosing && (SKIPPED.has(tag.name) || isQuoteElement(tag))) {
      if (isQuoteElement(tag)) quoted = true;
      i = skipElement(html, tag);
      if (BLOCKS.has(tag.name) || tag.name === 'blockquote') newline();
      continue;
    }
    if (tag.name === 'a') {
      if (!tag.closing) {
        const href = tag.attrs.get('href') ?? '';
        link =
          (href.startsWith('https://') || href.startsWith('http://')) && href.length <= LINK_MAX_CHARS ? href : null;
        linkText = '';
      } else {
        if (link !== null && linkText.trim() !== link) {
          const href = link;
          link = null;
          pendingSpace = true;
          word(`(${href})`);
        }
        link = null;
      }
      continue;
    }
    if (tag.name === 'td' || tag.name === 'th') {
      if (tag.closing) pendingSpace = true;
      continue;
    }
    if (tag.name === 'li' && !tag.closing) {
      newline();
      out += '- ';
      continue;
    }
    if (BLOCKS.has(tag.name)) newline();
  }
  const body = tidy(
    out
      .split('\n')
      .map((line) => line.trim())
      .join('\n'),
  );
  if (!quoted) return body;
  return body === '' ? TRIMMED_NOTE : `${body}\n\n${TRIMMED_NOTE}`;
}

/** A message time as `YYYY-MM-DD HH:MM` in this Mac's time zone, or '' when unknown. */
export function localTime(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '';
  const d = new Date(ms);
  const two = (n: number): string => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`;
}

/** The message time: Gmail's `internalDate` (epoch ms as digits), else the `Date` header. */
export function messageTime(message: Record<string, unknown>): string {
  const ms = messageMs(message);
  return ms === null ? '' : localTime(ms);
}

/** The message's time in ms since the epoch: Gmail's `internalDate`, else its Date header; null when neither reads. */
export function messageMs(message: Record<string, unknown>): number | null {
  const internal = text(message.internalDate);
  if (internal !== '' && internal.length <= 16) {
    let digits = true;
    for (let i = 0; i < internal.length; i++) {
      const c = internal.charCodeAt(i);
      if (c < 48 || c > 57) digits = false;
    }
    if (digits) {
      const ms = Number(internal);
      return ms > 0 ? ms : null;
    }
  }
  const parsed = Date.parse(header(record(message.payload), 'Date'));
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}
