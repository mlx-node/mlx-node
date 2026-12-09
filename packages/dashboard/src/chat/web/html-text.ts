/**
 * Bounded HTML-to-text reading for the keyless page reader, and the Markdown of a browser tab's read, which MAIN walks
 * from the live page. No markup is executed and no subresource is loaded.
 */

import type { ReadStep } from '../browser/main-wire.js';
import { fetchAllowed } from './url-policy.js';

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

/**
 * The tag at `start` (its `<`), or null; `work` counts the characters read, those of a tag that never closes too. In
 * a browser read a tag or attribute name runs as the HTML tokenizer's does, past `<` and any other character but white
 * space, `/` and `>` (`=` too for an attribute): `outerHTML` writes the names the parser took that way.
 */
function tagAt(html: string, start: number, literal: boolean, work: Work): Tag | null {
  let at = start + 1;
  try {
    const closing = html.charCodeAt(at) === 0x2f;
    if (closing) at += 1;
    const nameStart = at;
    while (at < html.length && nameChar(html.charCodeAt(at))) at += 1;
    if (at === nameStart) {
      return literal
        ? { name: '', literal: true, closing, end: at + (closing ? 1 : 0), attributes: EMPTY_ATTRIBUTES }
        : null;
    }
    while (work.browser && at < html.length) {
      const code = html.charCodeAt(at);
      if (asciiSpace(code) || code === 0x2f || code === 0x3e) break;
      at += 1;
    }
    const name = html.slice(nameStart, at).toLowerCase();
    const attributes = new Map<string, string>();
    while (at < html.length) {
      while (at < html.length && asciiSpace(html.charCodeAt(at))) at += 1;
      if (html.charCodeAt(at) === 0x3e) return { name, literal: false, closing, end: at + 1, attributes };
      if (html.charCodeAt(at) === 0x2f && html.charCodeAt(at + 1) === 0x3e) {
        return { name, literal: false, closing, end: at + 2, attributes };
      }
      const keyStart = at;
      while (at < html.length) {
        const code = html.charCodeAt(at);
        if (asciiSpace(code) || code === 0x3d || code === 0x3e || code === 0x2f) break;
        if (code === 0x3c && !work.browser) return null;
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
    return null;
  } finally {
    work.reads += at - start;
  }
}

/**
 * Where the raw text from `from` ends: at its `</name`, or the end. `work` counts the characters searched; past its
 * budget nothing is searched and the end comes at once.
 */
function rawTextEnd(html: string, from: number, name: string, work?: Work): number {
  if (work !== undefined && overRead(work)) return html.length;
  const end = rawTextClose(html, from, name);
  if (work !== undefined) work.reads += end - from;
  return end;
}

function rawTextClose(html: string, from: number, name: string): number {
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

/**
 * The elements whose content a browser's HTML parser takes as text, never as markup (an agent tab runs scripts, so
 * `noscript` too); MAIN's `outerHTML` writes that text back as it was, so it may hold what looks like tags and links.
 */
const RAW_TEXT = new Set([
  'script',
  'style',
  'textarea',
  'title',
  'xmp',
  'iframe',
  'noembed',
  'noframes',
  'noscript',
  'plaintext',
]);
/** Raw-text elements a browser shows (as their text); the others it never draws. */
const RAW_TEXT_SHOWN = new Set(['textarea', 'xmp', 'plaintext']);

/** MathML text integration points: a start tag inside makes an HTML element, but `mglyph` and `malignmark`. */
const MATH_TEXT_POINTS = new Set(['mi', 'mo', 'mn', 'ms', 'mtext']);
/** SVG integration points (tag names lowercase): a start tag inside makes an HTML element. */
const SVG_POINTS = new Set(['foreignobject', 'desc', 'title']);

/**
 * An element a browser read has open inside `math` or `svg`, as the HTML parser's stack holds it (null: none open).
 * In that foreign content a start tag makes an element of the same namespace, so a raw-text name there holds markup,
 * and `outerHTML` writes it as markup; under an integration point (`point`) start tags make HTML elements again.
 */
interface Open {
  name: string;
  space: 'html' | 'math' | 'svg';
  point: boolean;
  /**
   * Inside an `mglyph` or `malignmark` right under a MathML text integration point: the parser makes one there MathML,
   * a table's foster parenting HTML (`<math><mtext><table><mglyph>`), and `outerHTML` writes both alike.
   */
  unsure: boolean;
  up: Open | null;
}

/** The namespace of the element a start tag where `open` is makes, by the HTML parser's tree construction dispatcher. */
function spaceOf(open: Open | null, tag: Tag): Open['space'] {
  if (open !== null && open.space !== 'html') {
    const glyph = tag.name === 'mglyph' || tag.name === 'malignmark';
    if (!open.point || (glyph && open.space === 'math' && MATH_TEXT_POINTS.has(open.name))) {
      return tag.name === 'svg' && open.space === 'math' && open.name === 'annotation-xml' ? 'svg' : open.space;
    }
  }
  return tag.name === 'math' ? 'math' : tag.name === 'svg' ? 'svg' : 'html';
}

/**
 * Whether the start tag `tag` where `open` is makes an HTML void element, one with no end tag; `open` undefined: a
 * `web_fetch` read, where every void name is one.
 */
function voidAt(open: Open | null | undefined, tag: Tag): boolean {
  return VOID.has(tag.name) && (open === undefined || spaceOf(open, tag) === 'html');
}

/** `open` past the start tag `tag`, one that holds no raw text: HTML elements outside foreign content are not kept. */
function opened(open: Open | null, tag: Tag): Open | null {
  const space = spaceOf(open, tag);
  if (space === 'html' && (open === null || VOID.has(tag.name))) return open;
  let point = false;
  if (space === 'svg') point = SVG_POINTS.has(tag.name);
  else if (space === 'math' && tag.name === 'annotation-xml') {
    const encoding = tag.attributes.get('encoding')?.toLowerCase();
    point = encoding === 'text/html' || encoding === 'application/xhtml+xml';
  } else if (space === 'math') point = MATH_TEXT_POINTS.has(tag.name);
  const glyph = space === 'math' && (tag.name === 'mglyph' || tag.name === 'malignmark');
  const unsure =
    (open?.unsure ?? false) || (glyph && open !== null && open.space === 'math' && MATH_TEXT_POINTS.has(open.name));
  return { name: tag.name, space, point, unsure, up: open };
}

/** `open` past the end tag `name`: the nearest open element of that name ends, and all inside it. */
function closed(open: Open | null, name: string, work: Work): Open | null {
  for (let at = open; at !== null; at = at.up) {
    work.reads += 1;
    if (at.name === name) return at.up;
  }
  return open;
}

/** A browser read: whether a raw-text name where `open` is holds raw text, as an HTML element there does. */
function rawAt(open: Open | null): boolean {
  return open === null || open.space === 'html' || open.point;
}

/**
 * A browser read: whether a raw-text name at `at` is under an {@link Open} `unsure` element, where no reader of
 * `outerHTML` can tell whether it holds raw text; the read then ends at `at`, cut ({@link Work} `stop`).
 */
function unplaced(open: Open | null, at: number, work: Work): boolean {
  if (open === null || !open.unsure) return false;
  work.stop = Math.min(work.stop, at);
  return true;
}

/** `name` at `at`, any case, then white space, `/` or `>`: the HTML tokenizer's check for an end tag of `name`. */
function nameAt(html: string, at: number, name: string): boolean {
  for (let i = 0; i < name.length; i++) {
    const code = html.charCodeAt(at + i);
    if ((code >= 0x41 && code <= 0x5a ? code + 0x20 : code) !== name.charCodeAt(i)) return false;
  }
  const next = html.charCodeAt(at + name.length);
  return asciiSpace(next) || next === 0x2f || next === 0x3e;
}

/**
 * Where script text from `from` ends, by the tokenizer's script data states: at the first `</script`, except that
 * inside `<!--` … `-->` a `<script` start makes the next `</script` end only that inner one.
 */
function scriptDataClose(html: string, from: number): number {
  /** 0: script data; 1: inside `<!--`; 2: inside `<!--` past a `<script` start. */
  let state = 0;
  let at = from;
  while (at < html.length) {
    if (state === 0) {
      at = html.indexOf('<', at);
      if (at === -1) return html.length;
    }
    const code = html.charCodeAt(at);
    if (code === 0x2d) {
      if (html.startsWith('-->', at)) {
        state = 0;
        at += 3;
      } else at += 1;
      continue;
    }
    if (code !== 0x3c) {
      at += 1;
      continue;
    }
    const end = html.charCodeAt(at + 1) === 0x2f && nameAt(html, at + 2, 'script');
    if (end && state !== 2) return at;
    if (state === 0 && html.startsWith('<!--', at)) {
      state = 1;
      at += 2;
    } else if (state === 1 && nameAt(html, at + 1, 'script')) {
      state = 2;
      at += 7;
    } else if (end) {
      state = 1;
      at += 8;
    } else at += 1;
  }
  return html.length;
}

/**
 * A browser read: where the content of the raw-text element `name` that starts at `from` ends (`close`), and where its
 * end tag ends (`next`), by the HTML tokenizer's rule: at the first `</name` followed by white space, `/` or `>`;
 * script by {@link scriptDataClose}. `plaintext` has no end in the parser, so its text holds the rest of the page,
 * `</plaintext>` too: its text here ends at the first one, and the read stops there, cut, unless only end tags follow
 * (a table its foster parenting put before the plaintext is written after it). `work` counts the characters searched;
 * past its budget nothing is searched, the element runs to the end and none of it is shown. An end tag the reader
 * cannot take apart ends the read there, cut.
 */
function rawTextSpan(html: string, from: number, name: string, work: Work): { close: number; next: number } {
  if (overRead(work)) return { close: from, next: html.length };
  let close = html.length;
  if (name === 'script') close = scriptDataClose(html, from);
  else {
    for (let open = html.indexOf('</', from); open !== -1; open = html.indexOf('</', open + 2)) {
      if (nameAt(html, open + 2, name)) {
        close = open;
        break;
      }
    }
  }
  work.reads += close - from;
  if (close === html.length) return { close, next: close };
  const tag = tagAt(html, close, true, work);
  if (tag === null) work.cut = true;
  const next = tag?.end ?? html.length;
  if (name === 'plaintext' && !endTagsOnly(html, next, work)) work.stop = Math.min(work.stop, next);
  return { close, next };
}

/** Whether only end tags and white space follow `from`. */
function endTagsOnly(html: string, from: number, work: Work): boolean {
  let at = from;
  while (at < html.length) {
    if (asciiSpace(html.charCodeAt(at))) at += 1;
    else if (html.charCodeAt(at) === 0x3c && html.charCodeAt(at + 1) === 0x2f) {
      const tag = tagAt(html, at, false, work);
      if (tag === null) return false;
      at = tag.end;
    } else return false;
  }
  return true;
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
  'form',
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

/**
 * An attribute value of a browser read as the page holds it: each character reference decoded to its exact code point
 * (`&nbsp;` is U+00A0, not the space prose gets); null when one is not in the table, has no `;`, or is a number the
 * HTML parser maps to another code point (past U+10FFFF, 0x80-0x9F). MAIN's `outerHTML` writes every `&` of a value as
 * `&amp;`, so a page's own value never holds such a `&`.
 */
function exactAttributeValue(raw: string): string | null {
  let out = '';
  let copied = 0;
  for (let amp = raw.indexOf('&'); amp !== -1; amp = raw.indexOf('&', copied)) {
    const semi = raw.indexOf(';', amp + 1);
    if (semi === -1) return null;
    const name = raw.slice(amp + 1, semi);
    let decoded: string | null = null;
    if (name[0] === '#') {
      const point = entityCodePoint(name.slice(1));
      if (point !== null && (point < 0x80 || point > 0x9f)) decoded = String.fromCodePoint(point);
    } else if (name === 'nbsp') decoded = ' ';
    else if (Object.hasOwn(ENTITIES, name)) decoded = ENTITIES[name]!;
    if (decoded === null) return null;
    out += raw.slice(copied, amp) + decoded;
    copied = semi + 1;
  }
  return out + raw.slice(copied);
}

/**
 * Characters the URL parser may read for the links of one browser read, the base and the href of each: MAIN sends a
 * base up to Chromium's 2 MiB URL cap, so a long base times many links would hold the Control Panel's thread for
 * seconds. A link past it is its label only.
 */
export const BROWSER_LINK_CHARS_MAX = 16_000_000;

/** A browser tab's read; `utf8`: the page's encoding is UTF-8, the one the URL parser here writes a query in. */
interface BrowserRead {
  utf8: boolean;
}

/**
 * Whether an href's query (from its first `?` to its first `#`) holds a character past ASCII: the tab writes those in
 * the page's encoding.
 */
function queryPastAscii(value: string): boolean {
  const mark = value.indexOf('?');
  const hash = value.indexOf('#');
  if (mark === -1 || (hash !== -1 && hash < mark)) return false;
  const end = hash === -1 ? value.length : hash;
  for (let i = mark + 1; i < end; i++) if (value.charCodeAt(i) > 0x7f) return true;
  return false;
}

/**
 * `browser`: decoded exactly ({@link exactAttributeValue}) and with its fragment, as the tab goes to it; null when the
 * page is not in UTF-8 and the query holds a character past ASCII.
 */
function linkAddress(href: string, base?: string, browser: BrowserRead | null = null): string | null {
  if (base === undefined) return null;
  const value = browser !== null ? exactAttributeValue(href) : decodeHtmlEntities(href);
  if (value === null || (browser !== null && !browser.utf8 && queryPastAscii(value))) return null;
  try {
    const url = new URL(value, base);
    if (browser === null) url.hash = '';
    const address = url.href;
    return fetchAllowed(address) ? address : null;
  } catch {
    return null;
  }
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
  /**
   * A browser read's `math` depth: an `a` inside is a MathML element the tab goes nowhere from (one under `mtext` is
   * HTML and goes, but stays text here).
   */
  private math = 0;
  private anchors: Array<OpenLink | null> = [];
  private blockLinks: OpenLink[] = [];
  private currentLink: OpenLink | null = null;
  private readonly base?: string;
  private readonly browser: BrowserRead | null;
  /** URL parser characters this browser read's links took ({@link BROWSER_LINK_CHARS_MAX}). */
  private linkChars = 0;

  constructor(base?: string, browser: BrowserRead | null = null) {
    this.base = base;
    this.browser = browser;
  }

  begin(name: string): void {
    if (name === 'code') {
      if (this.currentLink !== null) this.currentLink.cancelled = true;
      this.code += 1;
    }
    if (name === 'math' && this.browser !== null) this.math += 1;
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

  /** A browser read takes an `a` with no `href` as text: the tab goes nowhere from it, not to the document's base. */
  openLink(tag: Tag): void {
    if (tag.name !== 'a') return;
    const raw = tag.attributes.get('href') ?? (this.browser !== null ? null : '');
    const href =
      raw === null || this.pre || this.code > 0 || this.math > 0 || !this.charge(raw)
        ? null
        : linkAddress(raw, this.base, this.browser);
    this.openAddress(href !== null && this.browser !== null ? browserDestination(href) : href);
  }

  /** An `a` starts: a link to `address` as written, or its text only when null or inside `pre` or `code`. */
  openAddress(address: string | null): void {
    if (address === null || this.pre || this.code > 0) {
      this.anchors.push(null);
      return;
    }
    if (this.currentLink !== null) this.currentLink.cancelled = true;
    const link = { address, start: this.block.length, closed: false, cancelled: false };
    this.block += '[';
    this.anchors.push(link);
    this.blockLinks.push(link);
    this.currentLink = link;
  }

  /** A browser read charges each link it resolves before the URL parser reads it; false past the cap. */
  private charge(href: string): boolean {
    if (this.browser === null) return true;
    this.linkChars += (this.base?.length ?? 0) + href.length;
    return this.linkChars <= BROWSER_LINK_CHARS_MAX;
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
    if (name === 'math') this.math = Math.max(0, this.math - 1);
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
  }

  private append(text: string): void {
    if (this.text !== '') this.text += '\n\n';
    this.text += text;
  }
}

const MAX_HTML_WORK = 120_000;
/**
 * Characters the reader may read per character of the page, and at least {@link HTML_READS_MIN}: a tag that never
 * closes is read again from each `<` inside it, and raw text with no end is searched again for each element nested
 * in it, so the count of tags alone does not bound the time.
 */
const HTML_READS_PER_CHAR = 16;
const HTML_READS_MIN = 1_000_000;

interface Work {
  used: number;
  /** Characters read by {@link tagAt} and {@link rawTextEnd}. */
  reads: number;
  readsMax: number;
  /** The reader stopped at one of its caps before the end. */
  cut: boolean;
  /** Where a browser read ends, cut, though no cap was reached ({@link unplaced}); else infinite. */
  stop: number;
  /** A browser read: MAIN's `outerHTML`, whose tags {@link tagAt} reads as the HTML tokenizer does. */
  browser: boolean;
}

function overRead(work: Work): boolean {
  if (work.reads > work.readsMax) work.cut = true;
  return work.cut;
}

function spend(work: Work): boolean {
  work.used += 1;
  if (work.used > MAX_HTML_WORK) work.cut = true;
  return !overRead(work);
}

interface Container {
  name: string;
  role: boolean;
  start: number;
  end: number;
}

function containers(html: string, work: Work, browser: boolean): Container[] {
  const found: Container[] = [];
  let level = 0;
  let at = 0;
  while (at < html.length && at < work.stop && spend(work)) {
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
    if (browser && !tag.closing && RAW_TEXT.has(tag.name)) {
      at = rawTextSpan(html, tag.end, tag.name, work).next;
      continue;
    }
    // No main part inside math: a read of that part alone would not know its `a`s are MathML.
    if (!tag.closing && (SKIP.has(tag.name) || (browser && tag.name === 'math'))) {
      if (VOID.has(tag.name)) {
        at = tag.end;
        continue;
      }
      at =
        matchingClose(html, tag.end, tag.name, level, work, browser ? opened(null, tag) : undefined)?.end ??
        rawTextEnd(html, tag.end, tag.name, work);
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
      const close = matchingClose(html, tag.end, tag.name, level, work, browser ? null : undefined);
      if (close !== null) container.end = close.start;
    }
    if (!tag.closing && !VOID.has(tag.name)) level += 1;
    at = tag.end;
  }
  return found;
}

/** Where the comment or other `<!`/`<?` declaration at `start` ends, as {@link scan} skips it. */
function declarationEnd(html: string, start: number): number {
  const marker = html.startsWith('<!--', start) ? '-->' : '>';
  const close = html.indexOf(marker, start + 2);
  return close === -1 ? html.length : close + marker.length;
}

/**
 * `open`: a browser read's foreign content inside `name` ({@link Open}), where a comment holds no markup and a raw-text
 * element ends only by {@link rawTextSpan}; undefined for a `web_fetch` read. `name` is never a raw-text element. One
 * frame per nested skipped element: keep its locals few, or a shallower nesting overflows the stack.
 */
function matchingClose(
  html: string,
  from: number,
  name: string,
  baseLevel: number,
  work: Work,
  open: Open | null | undefined,
): { start: number; end: number } | null {
  let depth = 1;
  let level = baseLevel;
  let at = from;
  while (at < html.length && at < work.stop && spend(work)) {
    const start = html.indexOf('<', at);
    if (start === -1) return null;
    if (open !== undefined && (html.startsWith('<!', start) || html.startsWith('<?', start))) {
      at = declarationEnd(html, start);
      continue;
    }
    const tag = tagAt(html, start, true, work);
    if (tag === null || tag.name === '') {
      at = start + 1;
      continue;
    }
    if (open !== undefined && !tag.closing && RAW_TEXT.has(tag.name)) {
      if (unplaced(open, start, work)) return { start, end: start };
      if (rawAt(open)) {
        at = rawTextSpan(html, tag.end, tag.name, work).next;
        continue;
      }
    }
    if (tag.name === name && !VOID.has(name)) {
      depth += tag.closing ? -1 : 1;
      if (depth === 0) return { start, end: tag.end };
    }
    if (tag.closing && level === baseLevel) return { start, end: tag.end };
    if (!tag.closing && SKIP.has(tag.name) && tag.name !== name && !voidAt(open, tag)) {
      at =
        matchingClose(html, tag.end, tag.name, level, work, open === undefined ? open : opened(open, tag))?.end ??
        rawTextEnd(html, tag.end, tag.name, work);
      continue;
    }
    if (tag.closing) level = Math.max(0, level - 1);
    else if (!voidAt(open, tag)) level += 1;
    if (open !== undefined) open = tag.closing ? closed(open, tag.name, work) : opened(open, tag);
    at = tag.end;
  }
  return at >= work.stop ? { start: work.stop, end: work.stop } : null;
}

function scan(
  html: string,
  work: Work,
  range?: Container,
  base?: string,
  browser: BrowserRead | null = null,
): { title: string; text: string } {
  const blocks = new Blocks(base, browser);
  let open: Open | null = null;
  let title = '';
  let at = range?.start ?? 0;
  const end = range?.end ?? html.length;
  while (at < end && at < work.stop && spend(work)) {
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
    const rawName = browser !== null && !tag.closing && RAW_TEXT.has(tag.name);
    if (rawName && unplaced(open, start, work)) {
      at = start;
      break;
    }
    if (!tag.closing && tag.name === 'title' && (browser === null || rawAt(open))) {
      const span = browser === null ? null : rawTextSpan(html, tag.end, 'title', work);
      const close = span?.close ?? rawTextEnd(html, tag.end, 'title');
      title = decodeHtmlEntities(html.slice(tag.end, close)).replace(/\s+/gu, ' ').trim();
      at = span?.next ?? close;
      continue;
    }
    if (rawName && rawAt(open)) {
      const span = rawTextSpan(html, tag.end, tag.name, work);
      if (RAW_TEXT_SHOWN.has(tag.name)) blocks.add(html.slice(tag.end, Math.min(span.close, end)));
      at = span.next;
      continue;
    }
    if (SKIP.has(tag.name)) {
      if (!tag.closing && !VOID.has(tag.name)) {
        const close = matchingClose(html, tag.end, tag.name, 0, work, browser === null ? undefined : opened(open, tag));
        at = close?.end ?? rawTextEnd(html, tag.end, tag.name, work);
      } else at = tag.end;
      continue;
    }
    if (browser !== null) open = tag.closing ? closed(open, tag.name, work) : opened(open, tag);
    if (!tag.closing && !VOID.has(tag.name)) blocks.openLink(tag);
    if (!tag.closing) blocks.begin(tag.name);
    else blocks.closeLink(tag.name);
    if (tag.closing) blocks.finish(tag.name);
    at = tag.end;
  }
  if (at >= work.stop) work.cut = true;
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
 * {@link htmlText}, and whether the scan stopped at its work cap before the end: the text may then end inside a word.
 * `browser`: a browser tab's read: links keep their `#` part (the tab goes there; a provider fetch drops it), and each
 * destination is written so a reader takes it back exactly ({@link browserDestination}).
 */
export function htmlTextWithCut(
  html: string,
  base?: string,
  browser: BrowserRead | null = null,
): { title: string; text: string; cut: boolean } {
  const work: Work = {
    used: 0,
    reads: 0,
    readsMax: Math.max(HTML_READS_MIN, html.length * HTML_READS_PER_CHAR),
    cut: false,
    stop: Number.POSITIVE_INFINITY,
    browser: browser !== null,
  };
  const regions = containers(html, work, browser !== null);
  const chosen =
    regions.find((region) => region.name === 'main' || region.role) ??
    regions.find((region) => region.name === 'article');
  const content = scan(html, work, chosen, base, browser);
  return { title: documentTitle(html) || content.title, text: content.text, cut: work.cut };
}

/**
 * A browser tab's read as Markdown: MAIN's steps of the live page, each text as the page holds it, each link to the
 * address the tab goes to, written so a reader takes it back exactly ({@link browserDestination}).
 */
export function stepsText(steps: readonly ReadStep[]): string {
  const blocks = new Blocks();
  for (const step of steps) {
    switch (step.t) {
      case 'text':
        blocks.addText(step.s);
        break;
      case 'open':
        blocks.begin(step.tag);
        break;
      case 'close':
        blocks.finish(step.tag);
        break;
      case 'link':
        blocks.openAddress(fetchAllowed(step.href) ? browserDestination(step.href) : null);
        break;
      case 'unlink':
        blocks.closeLink('a');
        break;
    }
  }
  blocks.end();
  return blocks.text.trim();
}

export function htmlText(html: string, base?: string): { title: string; text: string } {
  const { title, text } = htmlTextWithCut(html, base);
  return { title, text };
}

export function readableText(body: string, contentType: string, base?: string): { title: string; text: string } | null {
  const type = contentType.split(';', 1)[0]!.trim().toLowerCase();
  if (
    type === 'text/html' ||
    type === 'application/xhtml+xml' ||
    (type === '' && /^\s*(?:<!doctype\s+html|<html[\s>])/i.test(body))
  ) {
    return htmlText(body, base);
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
