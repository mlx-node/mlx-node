/**
 * The result of a background run, checked again: the agent checked its form, and here its values become safe to show.
 * A model can repeat what a page told it, so no address and no link stays in a text, and a source is kept only when a
 * web tool of the run or the monitor returned that address.
 */

import { needleList, redactText } from '../chat/redact.js';
import { capChars, cleanText, oneLineField } from '../chat/web/normalize.js';
import { readDeadline, type DayClock } from './day-words.js';
import { isOnlyJson } from './json-text.js';
import { PERSONAL_LIMITS, type PersonalSource, type RunText } from './types.js';
import { realWords, sharedWords } from './words.js';

export const QUESTION_CHARS = 300;
export const REASON_CHARS = 200;
export const POINT_CHARS = 300;
export const TITLE_CHARS = 160;
const SOURCES_MAX = 8;
export const BRIEF_POINTS = 3;
/** The part of the words of a title that a text about it has. */
const ABOUT_LEAST = 0.4;

/** What a run says, ready for the gate. */
export interface RunOutput {
  result: 'tell' | 'silent' | 'failed';
  /** Empty when the run has only a question. */
  message: string;
  report: string | null;
  question: string | null;
  actBy: number | null;
  sources: PersonalSource[];
  /** The model says that the job's end condition is true. */
  stop: boolean;
  reason: string;
}

/** What a run wrote, from its record. Null when it wrote nothing. */
export function storedOutput(record: string | null): RunText | null {
  if (record === null) return null;
  let raw: unknown;
  try {
    raw = JSON.parse(record);
  } catch {
    return null;
  }
  if (typeof raw !== 'object' || raw === null) return null;
  const { message, report, question } = raw as Record<string, unknown>;
  const textOf = (value: unknown): string | null => (typeof value === 'string' && value !== '' ? value : null);
  const text = { message: textOf(message) ?? '', report: textOf(report), question: textOf(question) };
  return text.message === '' && text.report === null && text.question === null ? null : text;
}

export interface BriefOutput {
  /** `item`: the number of the item, from 1. */
  points: Array<{ item: number; text: string }>;
  reason: string;
}

export interface OutputContext {
  /** Every page a web tool of this run returned, and the pages of the change that the monitor saw. */
  pages: readonly PersonalSource[];
  clock: DayClock;
  /** Keys of the app that no text may hold. */
  secrets?: readonly string[];
}

// ---- The readers -------------------------------------------------------------------------------------------------

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

/** A run's value; null when it is not the asked form or tells nothing. */
export function readRunOutput(value: unknown, context: OutputContext): RunOutput | null {
  const raw = record(value);
  if (raw === null) return null;
  const { result } = raw;
  if (result !== 'tell' && result !== 'silent' && result !== 'failed') return null;
  const report = shownText(raw.report, PERSONAL_LIMITS.report, context);
  const question = shownLine(raw.question, QUESTION_CHARS, context);
  const words = shownText(raw.message, PERSONAL_LIMITS.message, context) || firstSentences(report);
  // Some models write their question into both fields.
  const message = question !== '' && sameWords(words, question) ? '' : words;
  if (result === 'tell' && message === '' && question === '') return null;
  return {
    result,
    message,
    // A report that only repeats the message opens nothing new.
    report: report === '' || sameWords(report, message) ? null : report,
    question: question === '' ? null : question,
    actBy: typeof raw.act_by === 'string' ? readDeadline(raw.act_by.slice(0, 80), context.clock) : null,
    sources: keptSources(raw.sources, context.pages),
    stop: raw.stop === true || (typeof raw.stop === 'string' && raw.stop.trim().toLowerCase() === 'true'),
    reason: shownLine(raw.reason, REASON_CHARS, context),
  };
}

/**
 * The last text of a task that gave no value: the user waits for it, so it is told as the report. Null for the form
 * itself with a wrong result: that is no text to read.
 */
export function readRunText(text: string, context: OutputContext): RunOutput | null {
  if (/"result\\?"\s*:/.test(text) && isOnlyJson(text)) return null;
  const report = shownText(text, PERSONAL_LIMITS.report, context);
  if (report === '') return null;
  const message = firstSentences(report);
  return {
    result: 'tell',
    message,
    report: sameWords(report, message) ? null : report,
    question: null,
    actBy: null,
    sources: [],
    stop: false,
    reason: '',
  };
}

/** The brief's value for a list of `items` lines; null when it is not the asked form. */
export function readBriefOutput(value: unknown, items: number, context: OutputContext): BriefOutput | null {
  const raw = record(value);
  if (raw === null || !Array.isArray(raw.points)) return null;
  const points: BriefOutput['points'] = [];
  for (const entry of raw.points.slice(0, 20)) {
    const point = record(entry);
    const item = point?.item;
    const text = shownLine(point?.text, POINT_CHARS, context);
    if (typeof item !== 'number' || !Number.isInteger(item) || item < 1 || item > items || text === '') continue;
    if (!points.some((known) => known.item === item)) points.push({ item, text });
  }
  if (points.length === 0 && raw.points.length > 0) return null;
  return { points: points.slice(0, BRIEF_POINTS), reason: shownLine(raw.reason, REASON_CHARS, context) };
}

function keptSources(value: unknown, pages: readonly PersonalSource[]): PersonalSource[] {
  // Some models write the list as one text.
  const given: unknown = typeof value === 'string' ? value.split(/,?\s+/) : value;
  if (!Array.isArray(given)) return [];
  const kept: PersonalSource[] = [];
  for (const address of given.slice(0, 50)) {
    if (typeof address !== 'string') continue;
    const page = pages.find((known) => known.url !== null && written(known.url) === written(address));
    if (page !== undefined && !kept.some((source) => source.url === page.url)) kept.push(cleanSource(page));
  }
  return kept.slice(0, SOURCES_MAX);
}

/** One form for the ways to write an address, such as a site with and without the slash after it. */
function written(address: string): string {
  return URL.parse(address)?.href ?? address;
}

/** Of many pages the ones that `text` is about go first: a feed has thirty entries, and a message tells of three. */
export function sourcesAbout(pages: readonly PersonalSource[], text: string, max: number): PersonalSource[] {
  if (pages.length <= max) return firstSources(pages, max);
  const said = pages.map(({ title }) => sharedWords(title, text) / Math.max(1, realWords(title).size));
  const named = pages.filter((_, i) => said[i]! >= ABOUT_LEAST);
  return firstSources(named.length === 0 ? pages : named, max);
}

/** The pages themselves, for a run or a message that named none. */
export function firstSources(pages: readonly PersonalSource[], max: number): PersonalSource[] {
  const kept: PersonalSource[] = [];
  for (const page of pages) {
    if (kept.length === max) break;
    if (!kept.some((source) => source.url === page.url && source.title === page.title)) kept.push(cleanSource(page));
  }
  return kept;
}

function cleanSource(page: PersonalSource): PersonalSource {
  return { title: clipped(oneLineField(page.title), TITLE_CHARS), url: page.url };
}

/** Text of a model or a page as the user may see it: no address, no link, no hidden character, no key. */
export function shownText(value: unknown, max: number, context: Pick<OutputContext, 'secrets'> = {}): string {
  if (typeof value !== 'string' || value === '') return '';
  // Far more than is shown: nothing behind it can matter, and the work stays small.
  const text = withoutLinks(cleanText(capChars(value, max * 2 + 1_000)).replace(/\r\n?/g, '\n'));
  return clipped(redactText(text, needleList(context.secrets ?? [])), max);
}

/** {@link shownText} on one line. */
export function shownLine(value: unknown, max: number, context: Pick<OutputContext, 'secrets'> = {}): string {
  return clipped(oneLineField(shownText(value, max * 2, context)).trim(), max);
}

/** At most `max` characters, cut between two words. */
export function clipped(text: string, max: number): string {
  if (text.length <= max) return text;
  const cut = capChars(text, max - 1);
  const space = cut.lastIndexOf(' ');
  return `${(space > max * 0.7 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

/** The first one or two sentences of a Markdown text, for a message above its report. */
function firstSentences(markdown: string): string {
  const lines = markdown.split('\n').filter((line) => line.trim() !== '' && !/^\s*(?:#|\||```|---)/.test(line));
  const text = withoutMarkdown(lines[0] ?? markdown);
  const ends = [...text.matchAll(/[.!?](?=\s)|[。！？]/g)].map((match) => match.index + 1);
  return clipped(text.slice(0, ends[1] ?? text.length).trim(), 300);
}

/** The same words, whatever the spaces, the case and the punctuation. */
export function sameWords(a: string, b: string): boolean {
  const words = (text: string): string => (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []).join(' ');
  return words(a) === words(b);
}

/** One plain line for a notification. */
export function withoutMarkdown(text: string): string {
  return text
    .split('\n')
    .map((line) => line.replace(/^\s*(?:#{1,6}\s+|>\s?|[-*+]\s+)/, '').trim())
    .filter((line) => line !== '' && !/^(?:```|[-*_| :]{3,}$)/.test(line))
    .join(' ')
    .replace(/\*\*|__|~~|`/g, '')
    .replace(/(^|[^\p{L}\p{N}])[*_](?=\S)|(?<=\S)[*_](?=$|[^\p{L}\p{N}])/gu, '$1')
    .trim();
}

// ---- Links and addresses -----------------------------------------------------------------------------------------

/** Stands where something was taken out, until the line around it is made neat. */
const GONE = '\uE000';
const LINK_CHARS = 2_100;

/** What ends an address besides a space: quotes, brackets of a tag, a table line, and letters of CJK text. */
const ADDRESS_REST = '[^\\s<>"`|\\uE000\\u2010-\\u9fff\\uac00-\\ud7af\\uf900-\\ufaff\\uff00-\\uffef]';
const SITE_LETTER = 'a-z0-9\\u00c0-\\u024f';
const ADDRESS = new RegExp(
  [
    `[a-z][a-z0-9+.-]{0,20}://${ADDRESS_REST}*`,
    `(?<![${SITE_LETTER}])(?:https?|ftp|file|mailto|javascript):${ADDRESS_REST}+`,
    `(?<![${SITE_LETTER}])data:[a-z]{2,20}/${ADDRESS_REST}+`,
    `(?<![${SITE_LETTER}])www\\d?\\.${ADDRESS_REST}+`,
    // A site with a path or a port. A bare name such as Booking.com stays: it opens nothing.
    `(?<![${SITE_LETTER}@/._-])(?:[${SITE_LETTER}-]{1,63}\\.){1,8}[a-z]{2,24}(?::\\d{2,5}|/)${ADDRESS_REST}*`,
  ].join('|'),
  'giu',
);
/** Endings of a file and no top-level domain: `node.js/express` is no address. */
const FILE_NAME = /^[^/:]*\.(?:js|jsx|ts|tsx|mjs|css|html?|json|txt|csv|xml|ya?ml|pdf|docx?|xlsx?|pptx?|png|jpe?g)\//i;
const LINK_TAG =
  /<\/?(?:a|area|audio|base|button|embed|form|frame|iframe|img|input|link|meta|object|script|source|style|svg|video)(?=[\s/>])[^<>]{0,4000}>/gi;
/** `<tel:112>`: Markdown makes a link of any scheme between these brackets. */
const BRACKET_LINK = /<[a-z][a-z0-9+.-]{1,31}:[^\s<>]*>/gi;
/** `[1]: https://…`: the address of a link that stands elsewhere. */
const LINK_TARGET_LINE = /^ {0,3}\[[^\]\n]{1,200}\]:[ \t]*[^\s:/.]*[:/.][^\n]*$/gm;

/** The Markdown text without links, pictures and addresses. The words of a link stay. */
export function withoutLinks(markdown: string): string {
  const text = unhidden(markdown.split(GONE).join(''));
  const words = unlinked(text.replace(LINK_TARGET_LINE, GONE).replace(LINK_TAG, GONE).replace(BRACKET_LINK, GONE));
  const bare = words.replace(ADDRESS, withoutAddress);
  const lines = bare.split('\n');
  return lines
    .map((line, i) => (line.includes(GONE) ? neatLine(line, lines[i + 1]) : line))
    .filter((line) => line !== null)
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

/** A character reference or a backslash can hide an address from a scan and still show it on the page. */
function unhidden(text: string): string {
  let out = text;
  for (let round = 0; round < 5; round++) {
    const next = out
      .replace(/&#(?:x([0-9a-f]{1,6})|(\d{1,7}));/gi, (all: string, hex?: string, digits?: string) => {
        const code = hex === undefined ? Number(digits) : Number.parseInt(hex, 16);
        return code > 0x20 && code < 0x7f ? String.fromCharCode(code) : all;
      })
      .replace(/&(colon|sol|period);/gi, (_all, name: string) => ({ colon: ':', sol: '/' })[name.toLowerCase()] ?? '.')
      .replace(/\\([:/.])/g, '$1');
    if (next === out) break;
    out = next;
  }
  return out;
}

/** `[words](address)` becomes `words`, and a picture its description. */
function unlinked(text: string): string {
  const out: string[] = [];
  const opens: number[] = [];
  for (let i = 0; i < text.length; i++) {
    const char = text[i]!;
    if (char === '[') opens.push(out.length);
    if (char === ']') {
      const open = opens.pop();
      const end = open !== undefined && text[i + 1] === '(' ? closeOf(text, i + 1) : -1;
      if (open !== undefined && end !== -1) {
        out[open] = '';
        if (open > 0 && out[open - 1] === '!') out[open - 1] = '';
        out.push(GONE);
        i = end;
        continue;
      }
    }
    out.push(char);
  }
  return out.join('');
}

/** The `)` that closes the bracket at `at`; -1 when none does before a blank line. */
function closeOf(text: string, at: number): number {
  let depth = 0;
  for (let i = at; i < text.length && i - at < LINK_CHARS; i++) {
    const char = text[i];
    if (char === '\\') i++;
    else if (char === '\n' && text[i + 1] === '\n') return -1;
    else if (char === '(') depth++;
    else if (char === ')' && --depth === 0) return i;
  }
  return -1;
}

/** The end of the sentence around an address is no part of it. */
function withoutAddress(address: string): string {
  if (FILE_NAME.test(address)) return address;
  let open = 0;
  for (const char of address) open += char === '(' ? 1 : char === ')' ? -1 : 0;
  let end = address.length;
  for (; end > 0; end--) {
    const char = address[end - 1]!;
    if (char === ')' && open < 0) open++;
    else if (!".,;:!?*_~'])}".includes(char) || char === ')') break;
  }
  return GONE + address.slice(end);
}

/** The line without the hole of what was taken out; null when nothing worth a line is left. */
function neatLine(line: string, next: string | undefined): string | null {
  const text = line
    .split(GONE)
    .join('')
    .replace(/\([ \t]*\)|\[[ \t]*\]|<[ \t]*>|"[ \t]*"/g, '')
    .replace(/(\S)[ \t]{2,}/g, '$1 ')
    .replace(/(\S)[ \t]+(?=[.,;:!?)](?:\s|$))/g, '$1')
    .trimEnd();
  if (!/[\p{L}\p{N}]/u.test(text)) return null;
  // "Source:" with nothing after it.
  const isLabel = /^[\s>*_-]*[\p{L} ]{1,30}[*_]*:[*_]*$/u.test(text) && (next ?? '').trim() === '';
  return isLabel ? null : text;
}
