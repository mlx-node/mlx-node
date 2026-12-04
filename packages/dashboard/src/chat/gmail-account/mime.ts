/**
 * The RFC 2822 / MIME message of a sent draft: plain text, UTF-8, the body in base64; a header with non-ASCII text in
 * RFC 2047 encoded words; addresses parsed by hand and refused when they could carry a line break or another header;
 * a reply carries `In-Reply-To` and `References`. The Gmail API takes the whole message base64url-encoded as `raw`.
 */

export interface Mailbox {
  name: string | null;
  address: string;
}

const ADDRESS_MAX = 254;
const RECIPIENTS_MAX = 100;
const SUBJECT_MAX = 900;
const ENCODED_WORD_BYTES = 45;

/** Splits on commas that are outside quotes and angle brackets. */
function splitList(value: string): string[] {
  const out: string[] = [];
  let current = '';
  let quoted = false;
  let angle = false;
  for (let i = 0; i < value.length; i++) {
    const ch = value[i]!;
    if (ch === '\\' && quoted && i + 1 < value.length) {
      current += ch + value[i + 1]!;
      i += 1;
      continue;
    }
    if (ch === '"' && !angle) quoted = !quoted;
    else if (ch === '<' && !quoted) angle = true;
    else if (ch === '>' && !quoted) angle = false;
    if ((ch === ',' || ch === ';') && !quoted && !angle) {
      out.push(current);
      current = '';
    } else current += ch;
  }
  out.push(current);
  return out.map((s) => s.trim()).filter((s) => s !== '');
}

const ADDRESS_FORBIDDEN = '<>()[]\\,;:"';

/** `local@domain`: printable ASCII, no space or special, one `@`, a dot in the domain, no empty label. */
export function isAddress(value: string): boolean {
  if (value.length < 3 || value.length > ADDRESS_MAX) return false;
  const at = value.indexOf('@');
  if (at <= 0 || at !== value.lastIndexOf('@') || at === value.length - 1) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f || ADDRESS_FORBIDDEN.includes(value[i]!)) return false;
  }
  const domain = value.slice(at + 1);
  if (!domain.includes('.')) return false;
  return domain.split('.').every((label) => label !== '');
}

function hasControl(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c < 0x20 || c === 0x7f || c === 0x2028 || c === 0x2029) return true;
  }
  return false;
}

function unquote(name: string): string {
  if (name.length >= 2 && name.startsWith('"') && name.endsWith('"')) {
    let out = '';
    for (let i = 1; i < name.length - 1; i++) {
      if (name[i] === '\\' && i + 1 < name.length - 1) i += 1;
      out += name[i];
    }
    return out;
  }
  return name;
}

/** A comma-separated recipient list, or null when any entry is not a mailbox. An empty text is an empty list. */
export function parseMailboxes(value: string): Mailbox[] | null {
  if (hasControl(value)) return null;
  const out: Mailbox[] = [];
  for (const item of splitList(value)) {
    let name: string | null = null;
    let address = item;
    if (item.endsWith('>')) {
      const open = item.lastIndexOf('<');
      if (open === -1) return null;
      address = item.slice(open + 1, -1).trim();
      const raw = unquote(item.slice(0, open).trim()).trim();
      name = raw === '' ? null : raw;
    }
    if (!isAddress(address)) return null;
    out.push({ name, address });
  }
  return out.length > RECIPIENTS_MAX ? null : out;
}

function isPlainAscii(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c < 0x20 || c >= 0x7f) return false;
  }
  return true;
}

/** RFC 2047 `B` encoded words of at most 45 UTF-8 bytes each, never splitting a character, joined by a fold. */
export function encodedWords(value: string): string {
  const words: string[] = [];
  let chunk = '';
  let bytes = 0;
  for (const ch of value) {
    const size = Buffer.byteLength(ch, 'utf8');
    if (bytes + size > ENCODED_WORD_BYTES && chunk !== '') {
      words.push(chunk);
      chunk = '';
      bytes = 0;
    }
    chunk += ch;
    bytes += size;
  }
  if (chunk !== '') words.push(chunk);
  return words.map((w) => `=?UTF-8?B?${Buffer.from(w, 'utf8').toString('base64')}?=`).join('\r\n ');
}

/** A header text: as written when it is plain ASCII, else encoded words. */
export function headerText(value: string): string {
  return isPlainAscii(value) ? value : encodedWords(value);
}

function displayName(name: string): string {
  if (!isPlainAscii(name)) return encodedWords(name);
  let quoted = '"';
  for (const ch of name) quoted += ch === '"' || ch === '\\' ? `\\${ch}` : ch;
  return `${quoted}"`;
}

export function formatMailboxes(list: readonly Mailbox[]): string {
  return list.map((m) => (m.name === null ? m.address : `${displayName(m.name)} <${m.address}>`)).join(',\r\n ');
}

/** A `Message-ID` as a header carries it: `<…>`, printable ASCII, no space. */
export function isMessageId(value: string): boolean {
  if (value.length < 3 || value.length > 998 || !value.startsWith('<') || !value.endsWith('>')) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f) return false;
  }
  return true;
}

/** The message ids of a `References` (or `In-Reply-To`) value, in order; anything that is not an id is dropped. */
export function messageIds(value: string): string[] {
  const out: string[] = [];
  let i = 0;
  while (i < value.length) {
    const open = value.indexOf('<', i);
    if (open === -1) break;
    const close = value.indexOf('>', open);
    if (close === -1) break;
    const id = value.slice(open, close + 1);
    if (isMessageId(id) && !out.includes(id)) out.push(id);
    i = close + 1;
  }
  return out;
}

/** The headers of the thread's last message that a reply needs. */
export interface ReplyTo {
  messageId: string;
  references: string;
}

export interface OutgoingMail {
  from: string | null;
  to: Mailbox[];
  cc: Mailbox[];
  subject: string;
  body: string;
  replyTo: ReplyTo | null;
  date: Date;
}

/** Line breaks and tabs in a subject become one space; the text is cut at {@link SUBJECT_MAX} characters. */
export function cleanSubject(value: string): string {
  let out = '';
  for (const ch of value) {
    const c = ch.charCodeAt(0);
    out += c < 0x20 || c === 0x7f || c === 0x2028 || c === 0x2029 ? ' ' : ch;
  }
  return Array.from(out.trim()).slice(0, SUBJECT_MAX).join('');
}

function crlf(value: string): string {
  let out = '';
  for (let i = 0; i < value.length; i++) {
    const ch = value[i]!;
    if (ch === '\r') {
      out += '\r\n';
      if (value[i + 1] === '\n') i += 1;
    } else if (ch === '\n') out += '\r\n';
    else out += ch;
  }
  return out;
}

function base64Lines(bytes: Buffer): string {
  const encoded = bytes.toString('base64');
  const lines: string[] = [];
  for (let i = 0; i < encoded.length; i += 76) lines.push(encoded.slice(i, i + 76));
  return lines.join('\r\n');
}

const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** An RFC 2822 date in UTC: `Thu, 03 Dec 2026 14:02:00 +0000`. */
export function mailDate(date: Date): string {
  const two = (n: number): string => String(n).padStart(2, '0');
  return `${DAYS[date.getUTCDay()]}, ${two(date.getUTCDate())} ${MONTHS[date.getUTCMonth()]} ${date.getUTCFullYear()} ${two(date.getUTCHours())}:${two(date.getUTCMinutes())}:${two(date.getUTCSeconds())} +0000`;
}

/** The references of a reply: the parent's `References` (or none), then the parent's own id. */
export function replyReferences(parent: ReplyTo): string[] {
  const ids = messageIds(parent.references).filter((id) => id !== parent.messageId);
  return [...ids, parent.messageId];
}

/** The whole message, CRLF line ends. */
export function buildMessage(mail: OutgoingMail): string {
  const headers: string[] = [];
  if (mail.from !== null) headers.push(`From: ${mail.from}`);
  headers.push(`To: ${formatMailboxes(mail.to)}`);
  if (mail.cc.length > 0) headers.push(`Cc: ${formatMailboxes(mail.cc)}`);
  headers.push(`Subject: ${headerText(cleanSubject(mail.subject))}`);
  headers.push(`Date: ${mailDate(mail.date)}`);
  if (mail.replyTo !== null) {
    headers.push(`In-Reply-To: ${mail.replyTo.messageId}`);
    headers.push(`References: ${replyReferences(mail.replyTo).join('\r\n ')}`);
  }
  headers.push('MIME-Version: 1.0');
  headers.push('Content-Type: text/plain; charset="UTF-8"');
  headers.push('Content-Transfer-Encoding: base64');
  return `${headers.join('\r\n')}\r\n\r\n${base64Lines(Buffer.from(crlf(mail.body), 'utf8'))}\r\n`;
}

/** The message as Gmail's `raw`: base64url without padding. */
export function rawMessage(mail: OutgoingMail): string {
  return Buffer.from(buildMessage(mail), 'utf8').toString('base64url');
}
