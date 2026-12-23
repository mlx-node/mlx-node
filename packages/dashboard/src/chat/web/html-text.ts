/** Bounded HTML-to-text reading for the keyless page reader. No markup is executed and no subresource is loaded. */

import { cleanText } from './normalize.js';
import { fetchAllowed } from './url-policy.js';

/** A step of a browser read as MAIN sends it: the wire's `ReadStep`, whose module is outside this server's folder. */
type ReadStep =
  | { t: 'text'; s: string }
  | { t: 'open' | 'close'; tag: string }
  | { t: 'link'; href: string }
  | { t: 'unlink' };

const ENTITIES: Readonly<Record<string, string>> = {
  amp: '&',
  apos: "'",
  gt: '>',
  lt: '<',
  nbsp: ' ',
  quot: '"',
  copy: '©',
  reg: '®',
  hellip: '…',
  middot: '·',
  ndash: '–',
  mdash: '—',
  laquo: '«',
  raquo: '»',
  lsquo: '‘',
  rsquo: '’',
  ldquo: '“',
  rdquo: '”',
  trade: '™',
  times: '×',
  divide: '÷',
  deg: '°',
  plusmn: '±',
  micro: 'µ',
  bull: '•',
  dagger: '†',
  Dagger: '‡',
  permil: '‰',
  prime: '′',
  Prime: '″',
  euro: '€',
  pound: '£',
  yen: '¥',
  cent: '¢',
  sect: '§',
  para: '¶',
};

function asciiSpace(code: number): boolean {
  return code === 0x20 || code === 0x09 || code === 0x0a || code === 0x0d || code === 0x0c;
}

function nameChar(code: number): boolean {
  return (
    (code >= 0x61 && code <= 0x7a) ||
    (code >= 0x41 && code <= 0x5a) ||
    (code >= 0x30 && code <= 0x39) ||
    code === 0x2d ||
    code === 0x5f ||
    code === 0x3a
  );
}

interface Tag {
  name: string;
  literal: boolean;
  closing: boolean;
  end: number;
  attributes: ReadonlyMap<string, string>;
}

const EMPTY_ATTRIBUTES: ReadonlyMap<string, string> = new Map();

function tagAt(html: string, start: number, literal: boolean, work: Work): Tag | null {
  let at = start + 1;
  const closing = html.charCodeAt(at) === 0x2f;
  if (closing) at += 1;
  const nameStart = at;
  while (at < html.length && nameChar(html.charCodeAt(at))) at += 1;
  if (at === nameStart) {
    return literal
      ? { name: '', literal: true, closing, end: at + (closing ? 1 : 0), attributes: EMPTY_ATTRIBUTES }
      : null;
  }
  const name = html.slice(nameStart, at).toLowerCase();
  const attributes = new Map<string, string>();
  while (at < html.length) {
    while (at < html.length && asciiSpace(html.charCodeAt(at))) at += 1;
    if (html.charCodeAt(at) === 0x3e) {
      work.left -= at - start;
      return { name, literal: false, closing, end: at + 1, attributes };
    }
    if (html.charCodeAt(at) === 0x2f && html.charCodeAt(at + 1) === 0x3e) {
      work.left -= at - start;
      return { name, literal: false, closing, end: at + 2, attributes };
    }
    const keyStart = at;
    while (at < html.length) {
      const code = html.charCodeAt(at);
      if (asciiSpace(code) || code === 0x3d || code === 0x3e || code === 0x2f) break;
      if (code === 0x3c) {
        work.left -= at - start;
        return null;
      }
      at += 1;
    }
    if (at === keyStart) {
      at += 1;
      continue;
    }
    const key = html.slice(keyStart, at).toLowerCase();
    while (at < html.length && asciiSpace(html.charCodeAt(at))) at += 1;
    let value = '';
    if (html.charCodeAt(at) === 0x3d) {
      at += 1;
      while (at < html.length && asciiSpace(html.charCodeAt(at))) at += 1;
      const quote = html.charCodeAt(at);
      const valueStart = at + (quote === 0x22 || quote === 0x27 ? 1 : 0);
      at = valueStart;
      if (quote === 0x22 || quote === 0x27) {
        while (at < html.length && html.charCodeAt(at) !== quote) at += 1;
        value = html.slice(valueStart, at);
        if (at < html.length) at += 1;
      } else {
        while (at < html.length && !asciiSpace(html.charCodeAt(at)) && html.charCodeAt(at) !== 0x3e) at += 1;
        value = html.slice(valueStart, at);
      }
    }
    if (!attributes.has(key)) attributes.set(key, value);
  }
  work.left -= at - start;
  return null;
}

function rawTextEnd(html: string, from: number, name: string): number {
  let at = from;
  while (at < html.length) {
    const open = html.indexOf('</', at);
    if (open === -1) return html.length;
    let matches = true;
    for (let i = 0; i < name.length; i++) {
      const code = html.charCodeAt(open + 2 + i);
      if ((code >= 0x41 && code <= 0x5a ? code + 0x20 : code) !== name.charCodeAt(i)) {
        matches = false;
        break;
      }
    }
    if (
      matches &&
      (asciiSpace(html.charCodeAt(open + 2 + name.length)) || html.charCodeAt(open + 2 + name.length) === 0x3e)
    ) {
      return open;
    }
    at = open + 2;
  }
  return html.length;
}

function entityCodePoint(text: string): number | null {
  const hex = text[0] === 'x' || text[0] === 'X';
  const digits = text.slice(hex ? 1 : 0);
  if (digits === '' || digits.length > 7) return null;
  let value = 0;
  for (let i = 0; i < digits.length; i++) {
    const code = digits.charCodeAt(i);
    const digit =
      code >= 0x30 && code <= 0x39
        ? code - 0x30
        : hex && code >= 0x61 && code <= 0x66
          ? code - 0x61 + 10
          : hex && code >= 0x41 && code <= 0x46
            ? code - 0x41 + 10
            : -1;
    if (digit < 0) return null;
    value = value * (hex ? 16 : 10) + digit;
    if (value > 0x10ffff) return null;
  }
  if (value === 0 || (value >= 0xd800 && value <= 0xdfff)) return 0xfffd;
  return value;
}

export function decodeHtmlEntities(text: string): string {
  let out = '';
  let copied = 0;
  let at = 0;
  while (at < text.length) {
    const amp = text.indexOf('&', at);
    if (amp === -1) break;
    const last = Math.min(text.length, amp + 33);
    let semi = amp + 1;
    while (semi < last && text.charCodeAt(semi) !== 0x3b) semi += 1;
    if (semi === last) {
      at = amp + 1;
      continue;
    }
    const name = text.slice(amp + 1, semi);
    let decoded: string | undefined;
    if (name[0] === '#') {
      const point = entityCodePoint(name.slice(1));
      if (point !== null) decoded = String.fromCodePoint(point);
    } else decoded = ENTITIES[name];
    if (decoded === undefined) {
      at = amp + 1;
      continue;
    }
    out += text.slice(copied, amp) + decoded;
    copied = semi + 1;
    at = copied;
  }
  return out + text.slice(copied);
}

const SKIP = new Set([
  'script',
  'style',
  'noscript',
  'template',
  'svg',
  'canvas',
  'iframe',
  'object',
  'embed',
  'select',
  'datalist',
  'textarea',
  'nav',
  'footer',
]);
const VOID = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'param',
  'source',
  'track',
  'wbr',
]);
const BREAK = new Set([
  'address',
  'article',
  'aside',
  'blockquote',
  'dd',
  'details',
  'dialog',
  'div',
  'dl',
  'dt',
  'figcaption',
  'figure',
  'form',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'header',
  'hgroup',
  'hr',
  'li',
  'main',
  'ol',
  'p',
  'pre',
  'section',
  'table',
  'tbody',
  'tfoot',
  'thead',
  'tr',
  'ul',
]);
const HEADING = new Set(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']);

function linkAddress(href: string, base?: string): string | null {
  if (base === undefined) return null;
  try {
    const url = new URL(decodeHtmlEntities(href), base);
    url.hash = '';
    const address = url.href;
    return fetchAllowed(address) ? address : null;
  } catch {
    return null;
  }
}

/**
 * The characters a `\` before them turns into plain text in a browser read, as the address ledger reads it
 * (`scanLinkedAddresses`): a bracket that pairs with none, a `<` that starts no address.
 */
const READ_ESCAPED = '\\[]<';

/** Whether a `\` before `next` would escape it, so a `\` of the page there is written `\\`. */
function escapes(next: string | undefined): boolean {
  return next !== undefined && READ_ESCAPED.includes(next);
}

/**
 * A link label of a browser read as written: each `[`, `]` and `<` escaped, so the label pairs only with its own
 * brackets and no `<http…>` in it reads on past them, and each `\` before a {@link READ_ESCAPED} character, or at the
 * end where the next one is not known yet, doubled. Any other text is written as the page holds it.
 */
function escapeLabel(text: string): string {
  let out = '';
  for (let i = 0; i < text.length; i++) {
    const c = text[i]!;
    if (c === '\\' ? i + 1 === text.length || escapes(text[i + 1]) : READ_ESCAPED.includes(c)) out += '\\';
    out += c;
  }
  return out;
}

/** A character that ends an address for the address ledger (`isAddressEnd` in `address-ledger.ts`). */
function addressEnd(c: number): boolean {
  return (
    c <= 0x20 ||
    c === 0x3c ||
    c === 0x3e ||
    c === 0x22 ||
    c === 0x60 ||
    c === 0x85 ||
    c === 0xa0 ||
    c === 0x2028 ||
    c === 0x2029 ||
    c === 0x3000 ||
    (c >= 0x2000 && c <= 0x200a)
  );
}

/**
 * A browser read's link destination: plain, or in angle brackets (`<address>`) when it holds a parenthesis; null
 * when it holds white space, a control, `<`, `>`, `"` or a back-tick (no link, the text only). A word of the read
 * ends only at those: a read cut inside a destination then cuts away the whole of what is left of it.
 */
function browserDestination(address: string): string | null {
  let angle = false;
  for (let i = 0; i < address.length; i++) {
    const c = address.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f || c === 0x3c || c === 0x3e || c === 0x22 || c === 0x60) return null;
    if (c === 0x28 || c === 0x29) angle = true;
  }
  return angle ? `<${address}>` : address;
}

/**
 * A `br` outside a pre in a browser read: a character `cleanText` takes out of every text MAIN reads, so the block's
 * white space runs keep it; {@link readLines} writes it as a line break.
 */
const READ_BREAK = '\u0000';

/**
 * A browser read's text with each run of spaces and {@link READ_BREAK}s that holds one written as one line break, so
 * a `br` row is a line of its block, not a paragraph; at the end of a block the run is left out.
 */
function readLines(text: string): string {
  let out = '';
  let copied = 0;
  for (let at = text.indexOf(READ_BREAK); at !== -1; at = text.indexOf(READ_BREAK, copied)) {
    let from = at;
    while (from > copied && text[from - 1] === ' ') from--;
    let to = at + 1;
    while (to < text.length && (text[to] === ' ' || text[to] === READ_BREAK)) to++;
    out += text.slice(copied, from);
    if (from > 0 && text[from - 1] !== '\n' && to < text.length && text[to] !== '\n') out += '\n';
    copied = to;
  }
  return out + text.slice(copied);
}

interface OpenLink {
  address: string;
  start: number;
  closed: boolean;
  cancelled: boolean;
}

class Blocks {
  text = '';
  private block = '';
  private pre = false;
  private preText = '';
  private mark = '';
  private code = 0;
  private anchors: Array<OpenLink | null> = [];
  private blockLinks: OpenLink[] = [];
  private currentLink: OpenLink | null = null;
  private readonly base?: string;
  /**
   * A browser read's last word, from its last address end or written link: how much of the block was read for it, its
   * last characters but `[`, and whether it holds `http://` or `https://` ({@link openReadLink}).
   */
  private word = { read: 0, tail: '', address: false };
  /** A browser read's link whose label had no text yet when a block started in it: its address, for the next text. */
  private carry: string | null = null;
  /** Whether a browser read's block, and its open link's label, hold text yet: a `br` before any writes no break. */
  private blockText = false;
  private labelText = false;

  constructor(base?: string) {
    this.base = base;
  }

  begin(name: string): void {
    if (name === 'code') {
      if (this.currentLink !== null) this.currentLink.cancelled = true;
      this.code += 1;
    }
    if (name === 'br') {
      if (this.pre) this.preText += '\n';
      else this.block += '\n';
      return;
    }
    if (BREAK.has(name)) this.end();
    if (name === 'pre') {
      this.pre = true;
      this.preText = '';
    } else if (HEADING.has(name)) this.mark = `${'#'.repeat(Number(name[1]))} `;
    else if (name === 'li') this.mark = '- ';
  }

  openLink(tag: Tag): void {
    if (tag.name !== 'a') return;
    this.openAddress(this.pre || this.code > 0 ? null : linkAddress(tag.attributes.get('href') ?? '', this.base));
  }

  /** An `a` starts: a link to `address` as written, or its text only when null or inside `pre` or `code`. */
  openAddress(address: string | null): void {
    if (address === null || this.pre || this.code > 0) {
      this.anchors.push(null);
      return;
    }
    this.startLink(address);
  }

  private startLink(address: string): void {
    if (this.currentLink !== null) this.currentLink.cancelled = true;
    const link = { address, start: this.block.length, closed: false, cancelled: false };
    this.block += '[';
    this.anchors.push(link);
    this.blockLinks.push(link);
    this.currentLink = link;
    this.labelText = false;
  }

  closeLink(name: string): void {
    if (name !== 'a') return;
    const link = this.anchors.pop();
    if (link === null || link === undefined) return;
    if (!link.closed && !link.cancelled) {
      this.block += `](${link.address})`;
      link.closed = true;
    }
    if (this.currentLink === link) this.currentLink = null;
  }

  finish(name: string): void {
    if (name === 'code') this.code = Math.max(0, this.code - 1);
    if (name === 'pre') {
      this.end();
      const code = this.preText.trim();
      if (code !== '') this.append(code);
      this.pre = false;
      this.preText = '';
    } else if (BREAK.has(name)) this.end();
    else if (name === 'td' || name === 'th') this.block += ' | ';
  }

  add(raw: string): void {
    this.addText(decodeHtmlEntities(raw));
  }

  addText(text: string): void {
    if (this.pre) this.preText += text;
    else this.block += text.replace(/\s+/gu, ' ');
  }

  /** A text of a browser read ({@link escapeLabel}); the first one past a block a link's label moved to opens it. */
  addReadText(text: string): void {
    if (this.carry !== null && !this.pre && text.trim() !== '') {
      this.startLink(this.carry);
      this.carry = null;
    }
    if (!this.pre && text.trim() !== '') {
      this.blockText = true;
      this.labelText = true;
    }
    this.addText(!this.pre && this.currentLink !== null ? escapeLabel(text) : text);
  }

  /** An element of a browser read starts: an open link keeps a code's text in its label. */
  beginRead(name: string): void {
    if (name === 'code') this.code += 1;
    else if (name === 'br' && !this.pre) this.breakReadLine();
    else {
      if (BREAK.has(name)) this.splitReadLink();
      this.begin(name);
    }
  }

  finishRead(name: string): void {
    if (BREAK.has(name)) this.splitReadLink();
    this.finish(name);
  }

  /**
   * A block starts or ends inside a browser read's link: a label with text so far ends there, so the link keeps its
   * one destination and the rest of its text is plain; a label with none yet moves to the next text.
   */
  private splitReadLink(): void {
    const link = this.currentLink;
    if (link === null || link.closed || link.cancelled) return;
    if (this.block.slice(link.start + 1).trim() === '') {
      this.carry = link.address;
      return;
    }
    this.block += `](${link.address})`;
    link.closed = true;
    this.currentLink = null;
  }

  /**
   * A `br` outside a pre ends the line, as `innerText` does; none before the block's first text. A line break ends
   * every label for the address ledger, so a link's label never holds one: a label with text ends here, the rest of its
   * text plain, and one with none yet starts after the break (its `[` here goes as a link never written does). Nothing
   * here reads the block: a log of `br` rows writes each one in constant time.
   */
  private breakReadLine(): void {
    if (!this.blockText) return;
    const link = this.currentLink;
    if (link !== null && !link.closed && !link.cancelled && !this.labelText) {
      // The label opened last, so its link is the block's last.
      this.blockLinks.pop();
      this.blockLinks.push({ address: link.address, start: link.start, closed: false, cancelled: true });
      this.block += READ_BREAK;
      link.start = this.block.length;
      this.block += '[';
      this.blockLinks.push(link);
      return;
    }
    if (link !== null && !link.closed && !link.cancelled) {
      this.block += `](${link.address})`;
      link.closed = true;
      this.currentLink = null;
    }
    this.block += READ_BREAK;
  }

  /**
   * A link of a browser read starts. Its `[` goes after a space when the word before it holds an address: the ledger
   * reads a started address on to the next address end, and a `[` inside one opens no label. Every `[` is left out of
   * the word, since the `[` of a link not written in the end is gone from the text. So it does after an odd run of
   * `\`, which the page's text ends with as the page holds it: the last one would escape the `[`.
   */
  openReadLink(address: string | null): void {
    this.carry = null;
    if (address !== null && !this.pre && this.code === 0) {
      for (; this.word.read < this.block.length; this.word.read++) {
        const c = this.block[this.word.read]!;
        if (addressEnd(c.charCodeAt(0))) this.word = { read: this.word.read, tail: '', address: false };
        else if (c !== '[') {
          this.word.tail = (this.word.tail + c).slice(-8);
          if (this.word.tail.endsWith('http://') || this.word.tail.endsWith('https://')) this.word.address = true;
        }
      }
      let slashes = 0;
      while (this.block[this.block.length - 1 - slashes] === '\\') slashes++;
      if (this.word.address || slashes % 2 === 1) this.block += ' ';
    }
    this.openAddress(address);
  }

  /** An `a` of a browser read ends: after a link written whole the ledger reads a new word. */
  closeReadLink(): void {
    // No anchor left: a block took this link's, and its label may wait for a text.
    if (this.anchors.length === 0) this.carry = null;
    const written = this.block.length;
    this.closeLink('a');
    if (this.block.length > written) this.word = { read: this.block.length, tail: '', address: false };
  }

  end(): void {
    let copied = 0;
    let cleaned = '';
    for (const link of this.blockLinks) {
      if (link.closed && !link.cancelled) continue;
      cleaned += this.block.slice(copied, link.start);
      copied = link.start + 1;
      link.cancelled = true;
    }
    if (copied > 0) this.block = cleaned + this.block.slice(copied);
    this.blockLinks = [];
    this.currentLink = null;
    this.anchors = [];
    this.code = 0;
    const block = this.block.replace(/\s+/gu, ' ').trim();
    if (block !== '') this.append(`${this.mark}${block}`);
    this.block = '';
    this.mark = '';
    this.word = { read: 0, tail: '', address: false };
    this.blockText = false;
  }

  private append(text: string): void {
    if (this.text !== '') this.text += '\n\n';
    this.text += text;
  }
}

const MAX_HTML_WORK = 120_000;
/** What one tag costs of {@link Work.left}, beside its characters. */
const TAG_COST = 8;

interface Work {
  used: number;
  /** The characters that tags and skipped elements may still take; reading stops when none are left. */
  left: number;
}

function spend(work: Work): boolean {
  work.used += 1;
  work.left -= TAG_COST;
  return work.used <= MAX_HTML_WORK && work.left > 0;
}

/** The end of an element of {@link SKIP} that has no end tag in its place. */
function pastRawText(html: string, tag: Tag, work: Work): number {
  if (work.left <= 0) return html.length;
  const end = rawTextEnd(html, tag.end, tag.name);
  work.left -= end - tag.end;
  return end;
}

interface Container {
  name: string;
  role: boolean;
  start: number;
  end: number;
}

function containers(html: string, work: Work): Container[] {
  const found: Container[] = [];
  let level = 0;
  let at = 0;
  while (at < html.length && spend(work)) {
    const start = html.indexOf('<', at);
    if (start === -1) break;
    if (html.startsWith('<!--', start)) {
      const end = html.indexOf('-->', start + 4);
      at = end === -1 ? html.length : end + 3;
      continue;
    }
    if (html.startsWith('<!', start) || html.startsWith('<?', start)) {
      const end = html.indexOf('>', start + 2);
      at = end === -1 ? html.length : end + 1;
      continue;
    }
    const tag = tagAt(html, start, true, work);
    if (tag === null || tag.name === '') {
      at = start + 1;
      continue;
    }
    if (!tag.closing && SKIP.has(tag.name)) {
      if (VOID.has(tag.name)) {
        at = tag.end;
        continue;
      }
      at = matchingClose(html, tag.end, tag.name, level, work)?.end ?? pastRawText(html, tag, work);
      continue;
    }
    if (tag.closing) level = Math.max(0, level - 1);
    if (!tag.closing && (tag.name === 'main' || tag.name === 'article' || tag.attributes.get('role') === 'main')) {
      const container = {
        name: tag.name,
        role: tag.attributes.get('role') === 'main',
        start: tag.end,
        end: html.length,
      };
      found.push(container);
      const close = matchingClose(html, tag.end, tag.name, level, work);
      if (close !== null) container.end = close.start;
    }
    if (!tag.closing && !VOID.has(tag.name)) level += 1;
    at = tag.end;
  }
  return found;
}

/** Two cards of one list are never exactly as long as each other. */
const LONGEST_SHARE = 0.6;

/**
 * The part a page marks as its content: `main`, or its one article. Of several articles beside each other the longest one
 * counts when it is most of them all; else the page is a list of them, and all of it is its content.
 */
function mainPart(regions: readonly Container[]): Container | undefined {
  const main = regions.find((region) => region.name === 'main' || region.role);
  if (main !== undefined) return main;
  let end = 0;
  let total = 0;
  let longest: Container | undefined;
  for (const region of regions) {
    // An article inside another one is a part of it.
    if (region.start < end) continue;
    end = region.end;
    const length = region.end - region.start;
    total += length;
    if (longest === undefined || length > longest.end - longest.start) longest = region;
  }
  return longest !== undefined && longest.end - longest.start >= total * LONGEST_SHARE ? longest : undefined;
}

function matchingClose(
  html: string,
  from: number,
  name: string,
  baseLevel: number,
  work: Work,
): { start: number; end: number } | null {
  let depth = 1;
  let level = baseLevel;
  let at = from;
  while (at < html.length && spend(work)) {
    const start = html.indexOf('<', at);
    if (start === -1) return null;
    const tag = tagAt(html, start, true, work);
    if (tag === null || tag.name === '') {
      at = start + 1;
      continue;
    }
    if (tag.name === name && !VOID.has(name)) {
      depth += tag.closing ? -1 : 1;
      if (depth === 0) return { start, end: tag.end };
    }
    if (tag.closing && level === baseLevel) return { start, end: tag.end };
    if (!tag.closing && SKIP.has(tag.name) && tag.name !== name && !VOID.has(tag.name)) {
      at = matchingClose(html, tag.end, tag.name, level, work)?.end ?? pastRawText(html, tag, work);
      continue;
    }
    if (tag.closing) level = Math.max(0, level - 1);
    else if (!VOID.has(tag.name)) level += 1;
    at = tag.end;
  }
  return null;
}

function scan(html: string, work: Work, range?: Container, base?: string): { title: string; text: string } {
  const blocks = new Blocks(base);
  let title = '';
  let at = range?.start ?? 0;
  const end = range?.end ?? html.length;
  while (at < end && spend(work)) {
    const start = html.indexOf('<', at);
    if (start === -1 || start >= end) {
      blocks.add(html.slice(at, end));
      break;
    }
    blocks.add(html.slice(at, start));
    if (html.startsWith('<!--', start) || html.startsWith('<!', start) || html.startsWith('<?', start)) {
      const marker = html.startsWith('<!--', start) ? '-->' : '>';
      const close = html.indexOf(marker, start + 2);
      at = close === -1 ? end : close + marker.length;
      continue;
    }
    const tag = tagAt(html, start, true, work);
    if (tag === null) {
      at = start + 1;
      continue;
    }
    if (tag.literal) {
      blocks.add(html.slice(start, tag.end));
      at = tag.end;
      continue;
    }
    if (!tag.closing && tag.name === 'title') {
      const close = rawTextEnd(html, tag.end, 'title');
      title = decodeHtmlEntities(html.slice(tag.end, close)).replace(/\s+/gu, ' ').trim();
      at = close;
      continue;
    }
    if (SKIP.has(tag.name)) {
      if (!tag.closing && !VOID.has(tag.name)) {
        const close = matchingClose(html, tag.end, tag.name, 0, work);
        at = close?.end ?? pastRawText(html, tag, work);
      } else at = tag.end;
      continue;
    }
    if (!tag.closing && !VOID.has(tag.name)) blocks.openLink(tag);
    if (!tag.closing) blocks.begin(tag.name);
    else blocks.closeLink(tag.name);
    if (tag.closing) blocks.finish(tag.name);
    at = tag.end;
  }
  blocks.end();
  return { title, text: blocks.text.trim() };
}

function documentTitle(html: string): string {
  const start = html.search(/<title(?:\s|>)/i);
  if (start === -1) return '';
  const open = html.indexOf('>', start);
  if (open === -1) return '';
  const close = rawTextEnd(html, open + 1, 'title');
  return decodeHtmlEntities(html.slice(open + 1, close))
    .replace(/\s+/gu, ' ')
    .trim();
}

/**
 * A browser tab's read as Markdown: MAIN's steps of the live page, each text as the page holds it, each link that
 * `linkAllowed` takes to the address the tab goes to, written so a reader takes it back exactly
 * ({@link browserDestination}), each `br` a line break of its block.
 */
export function stepsText(steps: readonly ReadStep[], linkAllowed: (href: string) => boolean = fetchAllowed): string {
  const blocks = new Blocks();
  // A pre inside a pre is part of the outer one's text: its own start would drop the text before it.
  let pres = 0;
  for (const step of steps) {
    switch (step.t) {
      case 'text':
        blocks.addReadText(cleanText(step.s));
        break;
      case 'open':
        if (step.tag === 'pre' && pres++ > 0) break;
        blocks.beginRead(step.tag);
        break;
      case 'close':
        if (step.tag === 'pre') {
          pres = Math.max(0, pres - 1);
          if (pres > 0) break;
        }
        blocks.finishRead(step.tag);
        break;
      case 'link':
        blocks.openReadLink(linkAllowed(step.href) ? browserDestination(step.href) : null);
        break;
      case 'unlink':
        blocks.closeReadLink();
        break;
    }
  }
  // A walk MAIN cut inside a pre ends with its text not yet written.
  blocks.finish('pre');
  return readLines(blocks.text).trim();
}

/**
 * `maxRead`: how many characters of tags the search for the main part may read, and then the reading of its text. A tag
 * without an end is read again from each `<` in it, so a caller in the app's own process sets a limit: past it, the
 * text ends there.
 */
export function htmlText(html: string, base?: string, maxRead = Infinity): { title: string; text: string } {
  const work: Work = { used: 0, left: maxRead };
  const chosen = mainPart(containers(html, work));
  work.left = maxRead;
  const content = scan(html, work, chosen, base);
  return { title: documentTitle(html) || content.title, text: content.text };
}

export function readableText(
  body: string,
  contentType: string,
  base?: string,
  maxRead?: number,
): { title: string; text: string } | null {
  const type = contentType.split(';', 1)[0]!.trim().toLowerCase();
  if (
    type === 'text/html' ||
    type === 'application/xhtml+xml' ||
    (type === '' && /^\s*(?:<!doctype\s+html|<html[\s>])/i.test(body))
  ) {
    return htmlText(body, base, maxRead);
  }
  if (
    type === 'text/plain' ||
    type === 'text/markdown' ||
    type === 'text/x-markdown' ||
    type === 'application/markdown' ||
    type === 'application/x-markdown'
  )
    return { title: '', text: body };
  return null;
}
