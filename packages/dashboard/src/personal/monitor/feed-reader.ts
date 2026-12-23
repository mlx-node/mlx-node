/**
 * The entries of a feed: RSS 2.0, RSS 1.0, Atom and JSON Feed. The XML part is one pass over the text with no tree and
 * no entity definitions, so neither a broken file nor a hostile one costs more than its length: what it cannot read it
 * steps over, and an entry with a missing end tag ends where the next one starts.
 */

import { decodeHtmlEntities, htmlText } from '../../chat/web/html-text.js';
import { capChars, oneLineField } from '../../chat/web/normalize.js';
import { fetchAllowed } from '../../chat/web/url-policy.js';
import { tagLimit } from './text.js';

export interface FeedEntry {
  /** The feed's own id of the entry; null when it gives none. */
  id: string | null;
  title: string;
  /** A public address, or null. */
  url: string | null;
  /** Epoch ms. */
  at: number | null;
  /** HTML or plain text as the feed has it; {@link entryText} makes it one line. */
  body: string;
}

export interface Feed {
  title: string | null;
  entries: FeedEntry[];
}

export const MAX_ENTRIES = 500;
const FIELD_CHARS = 20_000;
/** A tag longer than this is no tag: the reader stops there. */
const TAG_CHARS = 64 * 1024;

/** Null when the text is no feed. `base`: the address it came from, for relative links. */
export function readFeed(text: string, base: string): Feed | null {
  const start = firstChar(text);
  if (start === '{') return jsonFeed(text, base);
  return start === '<' ? xmlFeed(text, base) : null;
}

function firstChar(text: string): string {
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (char !== '\ufeff' && char.trim() !== '') return char;
  }
  return '';
}

/** Markup and white space gone, one line. */
export function entryText(body: string, max: number): string {
  const text = body.includes('<') || body.includes('&') ? htmlText(body, undefined, tagLimit(body)).text : body;
  return capChars(oneLineField(text).trim(), max);
}

// ---- XML ---------------------------------------------------------------------------------------------------------

type Token =
  | { type: 'text'; text: string }
  | { type: 'open'; name: string; attributes: ReadonlyMap<string, string>; empty: boolean }
  | { type: 'close'; name: string };

function isSpace(code: number): boolean {
  return code === 0x20 || code === 0x09 || code === 0x0a || code === 0x0d;
}

/** A letter, a digit, `-`, `.`, `:`, `_` or anything past ASCII. */
function isNameChar(code: number): boolean {
  return (
    (code >= 0x30 && code <= 0x3a) ||
    (code >= 0x41 && code <= 0x5a) ||
    (code >= 0x61 && code <= 0x7a) ||
    code === 0x2d ||
    code === 0x2e ||
    code === 0x5f ||
    code >= 0x80
  );
}

/** Prefixes of the feed's own names. Any other one stays, so `media:title` is not a title. */
const OWN_PREFIXES = ['atom:', 'rss:', 'a10:'];

function ownName(name: string): string {
  const lower = name.toLowerCase();
  const prefix = OWN_PREFIXES.find((known) => lower.startsWith(known));
  return prefix === undefined ? lower : lower.slice(prefix.length);
}

/** Past `marker`, or the end of the text when it is not there. */
function past(xml: string, marker: string, from: number): number {
  const at = xml.indexOf(marker, from);
  return at === -1 ? xml.length : at + marker.length;
}

/** `raw`: elements of HTML whose text is no markup; the reader steps over it. */
function* tokens(xml: string, raw?: ReadonlySet<string>): Generator<Token> {
  let at = 0;
  while (at < xml.length) {
    const open = xml.indexOf('<', at);
    if (open === -1) {
      yield { type: 'text', text: decodeHtmlEntities(xml.slice(at)) };
      return;
    }
    if (open > at) yield { type: 'text', text: decodeHtmlEntities(xml.slice(at, open)) };
    if (xml.startsWith('<!--', open)) at = past(xml, '-->', open + 4);
    else if (xml.startsWith('<![CDATA[', open)) {
      const end = past(xml, ']]>', open + 9);
      yield { type: 'text', text: xml.slice(open + 9, xml.startsWith(']]>', end - 3) ? end - 3 : end) };
      at = end;
    } else if (xml.startsWith('<!', open)) at = pastDeclaration(xml, open + 2);
    else if (xml.startsWith('<?', open)) at = past(xml, '?>', open + 2);
    else {
      const tag = tagAt(xml, open);
      if (tag === 'none') {
        yield { type: 'text', text: '<' };
        at = open + 1;
      } else if (tag === 'broken') return;
      else {
        yield tag.token;
        at = tag.end;
        if (tag.token.type === 'open' && raw?.has(tag.token.name) === true) {
          const end = xml.indexOf(`</${tag.token.name}`, at);
          if (end === -1) return;
          at = end;
        }
      }
    }
  }
}

/** Past a DOCTYPE. Its own part in `[…]` is stepped over: an entity it defines stays unknown. */
function pastDeclaration(xml: string, from: number): number {
  const end = past(xml, '>', from);
  const inner = xml.slice(from, end).indexOf('[');
  return inner === -1 ? end : past(xml, '>', past(xml, ']', from + inner));
}

/** `none`: the `<` starts no tag. `broken`: the tag does not end, so nothing after it can be trusted. */
function tagAt(xml: string, open: number): { token: Token; end: number } | 'none' | 'broken' {
  const closing = xml[open + 1] === '/';
  let at = open + (closing ? 2 : 1);
  const nameStart = at;
  while (at < xml.length && isNameChar(xml.charCodeAt(at))) at++;
  if (at === nameStart) return 'none';
  const name = ownName(xml.slice(nameStart, at));
  const attributes = new Map<string, string>();
  const limit = Math.min(xml.length, open + TAG_CHARS);
  while (at < limit) {
    const char = xml[at];
    if (char === '>') {
      const empty = xml[at - 1] === '/';
      return { token: closing ? { type: 'close', name } : { type: 'open', name, attributes, empty }, end: at + 1 };
    }
    // The next tag starts inside this one: this one lost its end.
    if (char === '<') {
      return { token: closing ? { type: 'close', name } : { type: 'open', name, attributes, empty: false }, end: at };
    }
    if (!isNameChar(xml.charCodeAt(at))) {
      at++;
      continue;
    }
    const keyStart = at;
    while (at < limit && isNameChar(xml.charCodeAt(at))) at++;
    const key = xml.slice(keyStart, at).toLowerCase();
    while (at < limit && isSpace(xml.charCodeAt(at))) at++;
    if (xml[at] !== '=') continue;
    at++;
    while (at < limit && isSpace(xml.charCodeAt(at))) at++;
    const quote = xml[at] === '"' || xml[at] === "'" ? xml[at] : null;
    if (quote !== null) at++;
    let end = at;
    if (quote !== null) end = xml.indexOf(quote, at);
    else while (end < limit && xml[end] !== '>' && !isSpace(xml.charCodeAt(end))) end++;
    if (end === -1 || end >= limit) return 'broken';
    if (!attributes.has(key)) attributes.set(key, decodeHtmlEntities(xml.slice(at, end)));
    at = quote === null ? end : end + 1;
  }
  return 'broken';
}

const ROOTS: ReadonlySet<string> = new Set(['rss', 'feed', 'rdf:rdf', 'rdf']);
const ENTRIES: ReadonlySet<string> = new Set(['item', 'entry']);
/** Parts with a title or a link of their own. */
const INNER: ReadonlySet<string> = new Set(['source', 'author', 'contributor', 'image', 'textinput']);
const FIELDS: ReadonlySet<string> = new Set([
  'title',
  'link',
  'guid',
  'id',
  'pubdate',
  'published',
  'updated',
  'dc:date',
  'description',
  'summary',
  'content',
  'content:encoded',
]);

type Fields = Map<string, string>;

class XmlFeedReader {
  isFeed = false;
  title: string | null = null;
  readonly entries: Fields[] = [];
  private entry: Fields | null = null;
  /** The part the reader is in, whose fields are not the entry's. */
  private inner: string | null = null;
  private field: { name: string; text: string; depth: number } | null = null;

  /** False: enough entries. */
  take(token: Token): boolean {
    if (token.type === 'text') this.append(token.text);
    else if (token.type === 'open') this.open(token);
    else this.close(token.name);
    return this.entries.length < MAX_ENTRIES;
  }

  private open(token: Extract<Token, { type: 'open' }>): void {
    const { name, attributes, empty } = token;
    if (ROOTS.has(name)) {
      this.isFeed = true;
      return;
    }
    if (ENTRIES.has(name)) {
      this.end();
      this.entry = new Map();
      const about = attributes.get('rdf:about');
      if (about !== undefined) this.entry.set('about', about);
      if (empty) this.end();
      return;
    }
    if (this.field !== null) {
      // Markup inside a field that was not escaped.
      this.append(`<${name}>`);
      if (name === this.field.name && !empty) this.field.depth++;
      return;
    }
    if (this.inner !== null) return;
    if (INNER.has(name)) {
      if (!empty) this.inner = name;
      return;
    }
    if (!FIELDS.has(name)) return;
    if (name === 'link') this.takeLink(attributes);
    if (name === 'guid' && attributes.get('ispermalink')?.toLowerCase() === 'false') this.entry?.set('nolink', '1');
    if (!empty) this.field = { name, text: '', depth: 1 };
  }

  private close(name: string): void {
    if (ENTRIES.has(name)) {
      this.end();
      return;
    }
    if (this.field === null) {
      if (this.inner === name) this.inner = null;
      return;
    }
    if (name !== this.field.name) {
      this.append(`</${name}>`);
      return;
    }
    if (--this.field.depth > 0) return;
    const { text } = this.field;
    this.field = null;
    this.store(name, text);
  }

  private append(text: string): void {
    if (this.field !== null && this.field.text.length < FIELD_CHARS) this.field.text += text.slice(0, FIELD_CHARS);
  }

  /** Atom gives a link as an attribute; the one to the page itself has no `rel` or `alternate`. */
  private takeLink(attributes: ReadonlyMap<string, string>): void {
    const href = attributes.get('href');
    const rel = attributes.get('rel') ?? 'alternate';
    if (href !== undefined && rel === 'alternate') this.store('link', href);
  }

  /** The first value of a field that is not blank counts. */
  private store(name: string, text: string): void {
    if (text.trim() === '') return;
    if (this.entry === null) {
      if (name === 'title') this.title ??= entryText(text, 160);
    } else if (!this.entry.has(name)) this.entry.set(name, text);
  }

  end(): void {
    if (this.entry !== null) {
      if (this.field !== null) this.store(this.field.name, this.field.text);
      if (this.entry.size > 0) this.entries.push(this.entry);
    }
    this.entry = null;
    this.field = null;
    this.inner = null;
  }
}

function xmlFeed(xml: string, base: string): Feed | null {
  const reader = new XmlFeedReader();
  for (const token of tokens(xml)) if (!reader.take(token)) break;
  reader.end();
  if (!reader.isFeed) return null;
  return { title: reader.title, entries: reader.entries.map((fields) => entryOf(fields, base)) };
}

function first(fields: Fields, names: readonly string[]): string | null {
  for (const name of names) {
    const value = fields.get(name)?.trim();
    if (value !== undefined && value !== '') return value;
  }
  return null;
}

function entryOf(fields: Fields, base: string): FeedEntry {
  const id = first(fields, ['guid', 'id', 'about']);
  const guid = fields.has('nolink') ? null : first(fields, ['guid', 'about']);
  const link = first(fields, ['link']) ?? (guid !== null && /^https?:\/\//i.test(guid) ? guid : null);
  return {
    id,
    title: entryText(first(fields, ['title']) ?? '', 200),
    url: publicUrl(link, base),
    at: dateOf(first(fields, ['pubdate', 'published', 'dc:date', 'updated'])),
    body: first(fields, ['description', 'summary', 'content:encoded', 'content']) ?? '',
  };
}

function publicUrl(link: string | null, base: string): string | null {
  if (link === null || link.length > 2_048) return null;
  try {
    const url = new URL(link, base).href;
    return fetchAllowed(url) ? url : null;
  } catch {
    return null;
  }
}

function dateOf(text: string | null): number | null {
  if (text === null || text.length > 60) return null;
  const at = Date.parse(text);
  return Number.isNaN(at) ? null : at;
}

// ---- JSON Feed ---------------------------------------------------------------------------------------------------

function jsonFeed(text: string, base: string): Feed | null {
  let raw: unknown;
  try {
    // A byte order mark counts as white space here.
    raw = JSON.parse(text.trimStart());
  } catch {
    return null;
  }
  const feed = objectOf(raw);
  if (feed === null || !Array.isArray(feed.items)) return null;
  if (typeof feed.version !== 'string' || !feed.version.includes('jsonfeed.org')) return null;
  const entries = feed.items
    .slice(0, MAX_ENTRIES)
    .map(objectOf)
    .filter((item) => item !== null)
    .map((item) => jsonEntry(item, base));
  return { title: entryText(stringOf(feed.title) ?? '', 160) || null, entries };
}

function jsonEntry(item: Record<string, unknown>, base: string): FeedEntry {
  const html = stringOf(item.summary) ?? stringOf(item.content_html);
  const plain = stringOf(item.content_text);
  return {
    id: typeof item.id === 'number' ? String(item.id) : stringOf(item.id),
    title: capChars(oneLineField(stringOf(item.title) ?? '').trim(), 200),
    url: publicUrl(stringOf(item.url) ?? stringOf(item.external_url), base),
    at: dateOf(stringOf(item.date_published) ?? stringOf(item.date_modified)),
    body: (html ?? plain ?? '').slice(0, FIELD_CHARS),
  };
}

function objectOf(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function stringOf(value: unknown): string | null {
  return typeof value === 'string' && value.trim() !== '' ? value : null;
}

// ---- The feed of a site ------------------------------------------------------------------------------------------

const FEED_TYPES: ReadonlySet<string> = new Set([
  'application/rss+xml',
  'application/atom+xml',
  'application/feed+json',
  'application/rdf+xml',
]);

const RAW_HTML: ReadonlySet<string> = new Set(['script', 'style', 'title', 'noscript']);

/** The feed a web page names in its head, or null. */
export function feedOfPage(html: string, base: string): string | null {
  for (const token of tokens(html, RAW_HTML)) {
    if (token.type === 'close' && token.name === 'head') return null;
    if (token.type !== 'open') continue;
    if (token.name === 'body') return null;
    if (token.name !== 'link') continue;
    const { attributes } = token;
    const rels = (attributes.get('rel') ?? '').toLowerCase().split(' ');
    const type = (attributes.get('type') ?? '').split(';', 1)[0].trim().toLowerCase();
    if (!rels.includes('alternate') || !FEED_TYPES.has(type)) continue;
    const url = publicUrl(attributes.get('href') ?? null, base);
    if (url !== null) return url;
  }
  return null;
}
