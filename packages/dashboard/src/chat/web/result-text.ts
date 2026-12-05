/**
 * The text of a web tool result: the server writes it only through the `format…` functions and the host and the page
 * read it only through `parseWebResultText`, so writer and reader cannot drift. This module has no imports: the SPA
 * keeps a byte-equal copy.
 */

export type WebSearchProvider = 'duckduckgo' | 'exa' | 'deepseek' | 'brave';
export type WebFetchProvider = Exclude<WebSearchProvider, 'duckduckgo'> | 'firecrawl' | 'direct';

export const WEB_ERROR_CODES = [
  'not-configured',
  'key-rejected',
  'no-credit',
  'rate-limited',
  'timeout',
  'offline',
  'blocked',
  'no-content',
  'bad-request',
  'provider-error',
] as const;
export type WebErrorCode = (typeof WEB_ERROR_CODES)[number];

/** The fixed sentence the model reads after each error code. Provider bodies are never passed through. */
export const WEB_ERROR_SENTENCES: Readonly<Record<WebErrorCode, string>> = {
  'not-configured':
    'The requested web tool is not configured. Check the search provider and page reader on the Web Search page. With DuckDuckGo and the crawler off, approved result pages are read directly. Answer from what you know.',
  'key-rejected':
    'The search provider rejected the API key. Tell the user to check the key on the Web Search page. Do not call the tool again.',
  'no-credit': 'The search provider account has no credit left. Tell the user. Do not call the tool again.',
  'rate-limited': 'The search provider is busy. Do not call the tool again in this answer.',
  timeout: 'The request took too long. You may try once more with a shorter query or another address.',
  offline: 'This computer seems to be offline. Tell the user. Do not call the tool again.',
  blocked: 'That address cannot be read. Use another address from the search results.',
  'no-content': 'That page has no readable text. Use another address or answer from the search results.',
  'bad-request': 'The tool input was wrong. Call it again with {"query": "<words>"} or {"url": "<https address>"}.',
  'provider-error': 'The search provider failed. Answer from what you know and say that the search failed.',
};

const SEARCH_PROVIDERS: readonly string[] = ['duckduckgo', 'exa', 'deepseek', 'brave'];
const FETCH_PROVIDERS: readonly string[] = ['direct', 'exa', 'deepseek', 'brave', 'firecrawl'];

export interface WebSearchItem {
  /** 1-based, no gap. */
  n: number;
  title: string;
  url: string;
  /** `YYYY-MM-DD`, or null when the result had no date line. */
  date: string | null;
  snippet: string;
}

export type WebErrorProvider = WebSearchProvider | 'firecrawl' | 'direct' | 'none';

export type WebResult =
  | { kind: 'search'; provider: WebSearchProvider; results: WebSearchItem[] }
  | {
      kind: 'page';
      provider: WebFetchProvider;
      url: string;
      title: string;
      /** More of the page follows this text. */
      cut: boolean;
      /** Where this text sits in the whole page; null when it is the whole page or an old fixed-length cut. */
      part: PagePart | null;
      text: string;
    }
  | { kind: 'error'; code: WebErrorCode; provider: WebErrorProvider; sentence: string };

/** Characters `start` to `end` of a page of `total`, counted on the cleaned text. */
export interface PagePart {
  start: number;
  end: number;
  total: number;
}

/** The note of a page cut before `offset` existed; stored transcripts still hold it. */
export const PAGE_CUT_NOTE = 'note: cut at 12000 characters';
const PART_PREFIX = 'part: characters ';
const PART_NEXT = '; next offset ';
const PART_LAST = '; end of page';

function partLine(part: PagePart): string {
  const span = `${PART_PREFIX}${part.start}-${part.end} of ${part.total}`;
  return part.end < part.total ? `${span}${PART_NEXT}${part.end}` : `${span}${PART_LAST}`;
}

/** Line breaks and tabs become one space each, so a field can never add a line. */
function oneLine(text: string): string {
  let out = '';
  for (const ch of text) {
    const c = ch.charCodeAt(0);
    out += c === 10 || c === 13 || c === 9 || c === 0x85 || c === 0x2028 || c === 0x2029 ? ' ' : ch;
  }
  return out;
}

function nonEmpty(text: string, fallback: string): string {
  return text.trim() === '' ? fallback : text;
}

export function formatSearchText(
  provider: WebSearchProvider,
  results: ReadonlyArray<Omit<WebSearchItem, 'n'>>,
): string {
  const blocks = results.map((r, i) => {
    const lines = [`[${i + 1}] ${nonEmpty(oneLine(r.title), '(no title)')}`, oneLine(r.url)];
    if (r.date !== null && isDate(r.date)) lines.push(r.date);
    lines.push(nonEmpty(oneLine(r.snippet), '(no text)'));
    return lines.join('\n');
  });
  const head = `WEB_SEARCH provider=${provider} results=${results.length}`;
  return blocks.length === 0 ? head : `${head}\n${blocks.join('\n\n')}`;
}

export function formatPageText(
  provider: WebFetchProvider,
  page: { url: string; title: string; part: PagePart | null; text: string },
): string {
  const head = [`WEB_PAGE provider=${provider} url=${oneLine(page.url)}`, `title: ${oneLine(page.title)}`];
  if (page.part !== null) head.push(partLine(page.part));
  return `${head.join('\n')}\n\n${page.text}`;
}

export function formatErrorText(code: WebErrorCode, provider: WebErrorProvider): string {
  return `WEB_ERROR ${code} ${provider}\n${WEB_ERROR_SENTENCES[code]}`;
}

function isDate(text: string): boolean {
  if (text.length !== 10 || text[4] !== '-' || text[7] !== '-') return false;
  for (const i of [0, 1, 2, 3, 5, 6, 8, 9]) {
    const c = text.charCodeAt(i);
    if (c < 48 || c > 57) return false;
  }
  return true;
}

function httpUrl(text: string): boolean {
  if (text === '' || text.trim() !== text) return false;
  try {
    const url = new URL(text);
    return url.protocol === 'http:' || url.protocol === 'https:';
  } catch {
    return false;
  }
}

/** A positive decimal integer without a leading zero, else null. */
function count(text: string): number | null {
  if (text === '' || text.length > 4 || (text.length > 1 && text[0] === '0')) return null;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 48 || c > 57) return null;
  }
  return Number(text);
}

/** A decimal integer of up to 9 digits without a leading zero (0 itself is fine), else null. */
function offsetCount(text: string): number | null {
  if (text === '' || text.length > 9 || (text.length > 1 && text[0] === '0')) return null;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 48 || c > 57) return null;
  }
  return Number(text);
}

/** The part line exactly as {@link partLine} writes it, else null. */
function parsePart(line: string): PagePart | null {
  const rest = after(line, PART_PREFIX);
  if (rest === null) return null;
  const dash = rest.indexOf('-');
  const of = rest.indexOf(' of ');
  const semi = rest.indexOf(';');
  if (dash === -1 || of === -1 || semi === -1 || !(dash < of && of < semi)) return null;
  const start = offsetCount(rest.slice(0, dash));
  const end = offsetCount(rest.slice(dash + 1, of));
  const total = offsetCount(rest.slice(of + 4, semi));
  if (start === null || end === null || total === null || start > end || end > total) return null;
  const part = { start, end, total };
  return partLine(part) === line ? part : null;
}

function after(line: string, prefix: string): string | null {
  return line.startsWith(prefix) ? line.slice(prefix.length) : null;
}

function parseSearch(provider: string, rest: string, body: string[]): WebResult | null {
  const n = count(rest);
  if (n === null || !SEARCH_PROVIDERS.includes(provider)) return null;
  if (n === 0)
    return body.length === 0 ? { kind: 'search', provider: provider as WebSearchProvider, results: [] } : null;
  const blocks: string[][] = [[]];
  for (const line of body) {
    if (line === '') blocks.push([]);
    else blocks[blocks.length - 1]!.push(line);
  }
  if (blocks.length !== n) return null;
  const results: WebSearchItem[] = [];
  for (let i = 0; i < blocks.length; i++) {
    const b = blocks[i]!;
    if (b.length !== 3 && b.length !== 4) return null;
    const title = after(b[0]!, `[${i + 1}] `);
    if (title === null || !httpUrl(b[1]!)) return null;
    const date = b.length === 4 ? b[2]! : null;
    if (date !== null && !isDate(date)) return null;
    results.push({ n: i + 1, title, url: b[1]!, date, snippet: b[b.length - 1]! });
  }
  return { kind: 'search', provider: provider as WebSearchProvider, results };
}

/**
 * The whole text, or null. A search must hold exactly `results=N` blocks `[1]…[N]` of 3 or 4 lines each, separated
 * by exactly one blank line, each with an http(s) address; any mismatch refuses the whole text.
 */
export function parseWebResultText(text: string): WebResult | null {
  const nl = text.indexOf('\n');
  const first = nl === -1 ? text : text.slice(0, nl);
  const rest = nl === -1 ? '' : text.slice(nl + 1);
  const words = first.split(' ');
  if (words[0] === 'WEB_SEARCH' && words.length === 3) {
    const provider = after(words[1]!, 'provider=');
    const results = after(words[2]!, 'results=');
    if (provider === null || results === null) return null;
    return parseSearch(provider, results, nl === -1 ? [] : rest.split('\n'));
  }
  if (words[0] === 'WEB_PAGE' && words.length === 3) {
    const provider = after(words[1]!, 'provider=');
    const url = after(words[2]!, 'url=');
    if (provider === null || url === null || !FETCH_PROVIDERS.includes(provider) || !httpUrl(url)) return null;
    const lines = rest.split('\n');
    const title = after(lines[0] ?? '', 'title: ');
    if (title === null) return null;
    let at = 1;
    const oldCut = lines[at] === PAGE_CUT_NOTE;
    const part = oldCut ? null : parsePart(lines[at] ?? '');
    if (oldCut || part !== null) at += 1;
    if (lines[at] !== '') return null;
    return {
      kind: 'page',
      provider: provider as WebFetchProvider,
      url,
      title,
      cut: oldCut || (part !== null && part.end < part.total),
      part,
      text: lines.slice(at + 1).join('\n'),
    };
  }
  if (words[0] === 'WEB_ERROR' && words.length === 3) {
    const code = words[1]!;
    const provider = words[2]!;
    if (!(WEB_ERROR_CODES as readonly string[]).includes(code)) return null;
    if (provider !== 'none' && !SEARCH_PROVIDERS.includes(provider) && !FETCH_PROVIDERS.includes(provider)) return null;
    return {
      kind: 'error',
      code: code as WebErrorCode,
      provider: provider as WebErrorProvider,
      sentence: rest,
    };
  }
  return null;
}
