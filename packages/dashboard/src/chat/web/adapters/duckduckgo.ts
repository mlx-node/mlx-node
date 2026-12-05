/**
 * DuckDuckGo's unofficial HTML search endpoint. There is no public general-search JSON API; one form POST is made,
 * with no challenge evasion or fallback retries. A bot challenge, including a 200 anomaly form, reads as rate-limited.
 */

import { decodeHtmlEntities } from '../html-text.js';
import { type AdapterContext, httpText, SEARCH_TIMEOUT_MS, type SearchArgs } from '../http.js';
import { type RawResult, searchText } from '../normalize.js';
import { formatErrorText, type WebErrorCode } from '../result-text.js';
import { fetchAllowed } from '../url-policy.js';

const RECENCY: Readonly<Record<NonNullable<SearchArgs['recency']>, string>> = {
  day: 'd',
  week: 'w',
  month: 'm',
  year: 'y',
};

function space(code: number): boolean {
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

/** One tag, including quoted `>` characters. Every scan moves forward; an unclosed tag ends at the input boundary. */
function tagScan(html: string, start: number, literal: boolean): Tag | null {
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
    while (at < html.length && space(html.charCodeAt(at))) at += 1;
    if (html.charCodeAt(at) === 0x3e) return { name, literal: false, closing, end: at + 1, attributes };
    if (html.charCodeAt(at) === 0x2f && html.charCodeAt(at + 1) === 0x3e) {
      return { name, literal: false, closing, end: at + 2, attributes };
    }
    const keyStart = at;
    while (at < html.length) {
      const code = html.charCodeAt(at);
      if (space(code) || code === 0x3d || code === 0x3e || code === 0x2f) break;
      if (code === 0x3c) return null;
      at += 1;
    }
    if (at === keyStart) {
      at += 1;
      continue;
    }
    const key = html.slice(keyStart, at).toLowerCase();
    while (at < html.length && space(html.charCodeAt(at))) at += 1;
    let value = '';
    if (html.charCodeAt(at) === 0x3d) {
      at += 1;
      while (at < html.length && space(html.charCodeAt(at))) at += 1;
      const quote = html.charCodeAt(at);
      const valueStart = at + (quote === 0x22 || quote === 0x27 ? 1 : 0);
      at = valueStart;
      if (quote === 0x22 || quote === 0x27) {
        while (at < html.length && html.charCodeAt(at) !== quote) at += 1;
        value = html.slice(valueStart, at);
        if (at < html.length) at += 1;
      } else {
        while (at < html.length && !space(html.charCodeAt(at)) && html.charCodeAt(at) !== 0x3e) at += 1;
        value = html.slice(valueStart, at);
      }
    }
    if (!attributes.has(key)) attributes.set(key, value);
  }
  return null;
}

function classes(tag: Tag): string[] {
  return (tag.attributes.get('class') ?? '').split(/\s+/).filter((name) => name !== '');
}

function rawTextEnd(html: string, from: number, name: string): number {
  let at = from;
  while (at < html.length) {
    const open = html.indexOf('</', at);
    if (open === -1) return html.length;
    let matches = true;
    for (let i = 0; i < name.length; i++) {
      const code = html.charCodeAt(open + 2 + i);
      const lower = code >= 0x41 && code <= 0x5a ? code + 0x20 : code;
      if (lower !== name.charCodeAt(i)) {
        matches = false;
        break;
      }
    }
    if (
      matches &&
      (space(html.charCodeAt(open + 2 + name.length)) || html.charCodeAt(open + 2 + name.length) === 0x3e)
    ) {
      return open;
    }
    at = open + 2;
  }
  return html.length;
}

/** The matching close tag, or null for an unclosed element. */
function matchingTag(html: string, from: number, name: string): { start: number; end: number } | null {
  let depth = 1;
  let at = from;
  while (at < html.length) {
    const open = html.indexOf('<', at);
    if (open === -1) return null;
    if (html.startsWith('<!--', open)) {
      const close = html.indexOf('-->', open + 4);
      at = close === -1 ? html.length : close + 3;
      continue;
    }
    const tag = tagScan(html, open, true);
    if (tag === null) {
      at = open + 1;
      continue;
    }
    if (tag.name === name) {
      depth += tag.closing ? -1 : 1;
      if (depth === 0) return { start: open, end: tag.end };
    }
    at = tag.name === 'script' || tag.name === 'style' ? rawTextEnd(html, tag.end, tag.name) : tag.end;
  }
  return null;
}

function textOf(html: string): string {
  let out = '';
  let at = 0;
  while (at < html.length) {
    const open = html.indexOf('<', at);
    if (open === -1) {
      out += html.slice(at);
      break;
    }
    out += html.slice(at, open);
    if (html.startsWith('<!--', open) || html.startsWith('<!', open) || html.startsWith('<?', open)) {
      const marker = html.startsWith('<!--', open) ? '-->' : '>';
      const close = html.indexOf(marker, open + 2);
      at = close === -1 ? html.length : close + marker.length;
      continue;
    }
    const tag = tagScan(html, open, true);
    if (tag === null) {
      out += html.slice(open);
      break;
    }
    if (tag.literal) {
      out += html.slice(open, tag.end);
      at = tag.end;
      continue;
    }
    at = tag.name === 'script' || tag.name === 'style' ? rawTextEnd(html, tag.end, tag.name) : tag.end;
  }
  return decodeEntities(out);
}

const decodeEntities = decodeHtmlEntities;

export interface ParsedDuckDuckGo {
  results: RawResult[];
  resultLinks: number;
  form: boolean;
  challenge: boolean;
  malformed: boolean;
}

function snippetAfter(html: string, from: number): RawResult['snippet'] {
  let at = from;
  while (at < html.length) {
    const open = html.indexOf('<', at);
    if (open === -1) return '';
    if (html.startsWith('<!--', open)) {
      const close = html.indexOf('-->', open + 4);
      at = close === -1 ? html.length : close + 3;
      continue;
    }
    const tag = tagScan(html, open, true);
    if (tag === null) {
      at = open + 1;
      continue;
    }
    if (
      tag.name === 'a' &&
      !tag.closing &&
      (classes(tag).includes('result__link') || classes(tag).includes('result__a'))
    ) {
      return '';
    }
    if (classes(tag).includes('result__snippet') && !tag.closing) {
      const end = matchingTag(html, tag.end, tag.name);
      return end === null ? '' : textOf(html.slice(tag.end, end.start));
    }
    if (tag.name === 'h2') return '';
    if (!tag.closing && classes(tag).some((name) => name === 'result' || name === 'web-result')) return '';
    at = tag.name === 'script' || tag.name === 'style' ? rawTextEnd(html, tag.end, tag.name) : tag.end;
  }
  return '';
}

export function parseDuckDuckGo(html: string): ParsedDuckDuckGo {
  const results: RawResult[] = [];
  let resultLinks = 0;
  let form = false;
  let challenge = false;
  let malformed = false;
  let at = 0;
  while (at < html.length) {
    const open = html.indexOf('<', at);
    if (open === -1) break;
    if (html.startsWith('<!--', open) || html.startsWith('<!', open) || html.startsWith('<?', open)) {
      const marker = html.startsWith('<!--', open) ? '-->' : '>';
      const close = html.indexOf(marker, open + 2);
      at = close === -1 ? html.length : close + marker.length;
      continue;
    }
    const tag = tagScan(html, open, true);
    if (tag === null) {
      at = open + 1;
      continue;
    }
    if (!tag.closing && tag.attributes.get('id') === 'challenge-form') challenge = true;
    if (!tag.closing && tag.attributes.get('data-testid') === 'anomaly-modal') challenge = true;
    if (!tag.closing && tag.name === 'form') {
      const action = tag.attributes.get('action') ?? '';
      if (
        tag.attributes.get('id') === 'links_main' ||
        action === '' ||
        action === '/html/' ||
        action === '/html' ||
        action === 'https://html.duckduckgo.com/html/'
      ) {
        form = true;
      }
    }
    if ((tag.name === 'script' || tag.name === 'style') && !tag.closing) {
      at = rawTextEnd(html, tag.end, tag.name);
      continue;
    }
    if (tag.name === 'h2' && !tag.closing) {
      const end = matchingTag(html, tag.end, 'h2');
      if (end === null) {
        malformed = true;
        break;
      }
      const open = html.indexOf('<', tag.end);
      const link = open === -1 || open >= end.start ? null : tagScan(html, open, true);
      if (
        link?.name === 'a' &&
        !link.closing &&
        (classes(link).includes('result__link') || classes(link).includes('result__a'))
      ) {
        const linkEnd = matchingTag(html, link.end, 'a');
        if (linkEnd === null || linkEnd.start > end.start) {
          malformed = true;
          break;
        }
        resultLinks += 1;
        results.push({
          title: textOf(html.slice(link.end, linkEnd.start)),
          url: resultTarget(link.attributes.get('href') ?? ''),
          date: null,
          snippet: snippetAfter(html, end.end),
        });
      }
      at = end.end;
      continue;
    }
    at = tag.end;
  }
  return { results, resultLinks, form, challenge, malformed };
}

/** DDG wraps destinations in `/l/?uddg=…`; only the decoded public http(s) destination is returned. */
export function resultTarget(href: string): string | null {
  let value = decodeEntities(href);
  if (value.startsWith('//')) value = `https:${value}`;
  else if (value.startsWith('/')) value = `https://html.duckduckgo.com${value}`;
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    return null;
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return null;
  if (url.username !== '' || url.password !== '') return null;
  if (url.origin === 'https://html.duckduckgo.com' && url.pathname !== '/l/' && url.pathname !== '/l') {
    return fetchAllowed(url.href) ? url.href : null;
  }
  if ((url.hostname === 'duckduckgo.com' || url.hostname.endsWith('.duckduckgo.com')) && url.pathname === '/l/') {
    const wrapped = url.searchParams.get('uddg');
    if (wrapped === null) return null;
    try {
      url = new URL(wrapped);
    } catch {
      return null;
    }
  }
  return (url.protocol === 'http:' || url.protocol === 'https:') && fetchAllowed(url.href) ? url.href : null;
}

export interface DuckDuckGoRequest {
  path: string;
  body: string;
}

export function duckDuckGoRequest(args: Pick<SearchArgs, 'query' | 'recency'>): DuckDuckGoRequest {
  const form = new URLSearchParams({ q: args.query, b: '' });
  if (args.recency !== null) form.set('df', RECENCY[args.recency]);
  return { path: '/html/', body: form.toString() };
}

export type DuckDuckGoReply = { results: RawResult[]; resultLinks: number } | { error: WebErrorCode };

export async function duckDuckGoResponse(
  args: SearchArgs,
  ctx: AdapterContext,
  timeoutMs = SEARCH_TIMEOUT_MS,
): Promise<DuckDuckGoReply> {
  const request = duckDuckGoRequest(args);
  const reply = await httpText({
    fetch: ctx.fetch,
    baseUrl: ctx.baseUrl,
    method: 'POST',
    path: request.path,
    auth: {},
    headers: {
      Accept: 'text/html',
      'Content-Type': 'application/x-www-form-urlencoded',
      Referer: 'https://html.duckduckgo.com/',
      'User-Agent':
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    },
    body: request.body,
    timeoutMs,
  });
  if (reply.kind === 'failed') return { error: reply.code };
  if (reply.status === 403 || reply.status === 429) return { error: 'rate-limited' };
  const parsed = parseDuckDuckGo(reply.text);
  if (parsed.challenge) return { error: 'rate-limited' };
  if (reply.status !== 200) return { error: 'provider-error' };
  if (parsed.malformed || (parsed.resultLinks === 0 && !parsed.form)) return { error: 'provider-error' };
  return { results: parsed.results, resultLinks: parsed.resultLinks };
}

export async function duckduckgoSearch(args: SearchArgs, ctx: AdapterContext): Promise<string> {
  const reply = await duckDuckGoResponse(args, ctx);
  if ('error' in reply) return formatErrorText(reply.error, 'duckduckgo');
  return searchText('duckduckgo', reply.results, args.count, ctx.keys, true);
}

/** The health check runs a real search; keyless providers have no rejected or no-credit state. */
export async function validateDuckDuckGo(ctx: AdapterContext, timeoutMs?: number): Promise<'ok' | 'unverified'> {
  const reply = await duckDuckGoResponse({ query: 'test', count: 1, recency: null }, ctx, timeoutMs);
  return 'error' in reply ? 'unverified' : 'ok';
}
