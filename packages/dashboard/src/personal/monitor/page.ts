/** A look at a web page: its text now, compared paragraph by paragraph with the text of the last look. */

import { readableText } from '../../chat/web/html-text.js';
import type { MonitorLook, MonitorNews } from '../ports.js';
import type { LastRead, PersonalSource } from '../types.js';
import { siteFailure } from './failure.js';
import {
  labelOf,
  type PageChange,
  pageChanges,
  pageSide,
  type PageSide,
  siftNoise,
  type Streaks,
  unitIds,
  withoutCutEnd,
} from './page-diff.js';
import { lookForTerms, MAX_UNITS, pageUnits, plainUnit, unitsAround } from './page-units.js';
import { wallOf } from './page-wall.js';
import { readValidators, type SiteReader, type SiteText, writeValidators } from './site-reader.js';
import { changeData, firstData, line, namesOf, quoted, readSeen, shortHash, strings, tagLimit } from './text.js';

const SEEN_VERSION = 1;
/** Text kept for "Before". Past it a paragraph is known by its key: a change still shows, its old text does not. */
const KEPT_CHARS = 40_000;
const ROW_CHARS = 700;
/** What the open row of a monitor shows: about two lines. */
const READ_TITLE_CHARS = 50;
const READ_CHARS = 110;

/** No page has this sign, of the private use area. */
const CUT_MARK = '\ue000';
/** Ends the tag, the script or the comment that a cut went through: the mark is then in the text of the part it cut. */
const CUT_END = `${CUT_MARK}'"></script></style>-->${CUT_MARK}`;

export interface LookContext {
  reader: SiteReader;
  timeoutMs: number;
  signal: AbortSignal;
}

export async function lookAtPage(
  target: { url: string; lookFor: string | null },
  seen: string | null,
  context: LookContext,
): Promise<MonitorLook> {
  const terms = lookForTerms(target.lookFor);
  const of = seenKey(target.url, terms);
  const known = readSeen(seen, SEEN_VERSION, of);
  const reply = await context.reader.read({
    address: target.url,
    timeoutMs: context.timeoutMs,
    signal: context.signal,
    known: readValidators(known),
  });
  if (reply.type === 'failed') return reply;
  if (reply.type === 'unchanged') {
    // Nothing changed at this look, so no place has changed in each of the last ones.
    return { type: 'same', seen: JSON.stringify({ ...known, streaks: {} }) };
  }
  const html = reply.isCut ? reply.text + CUT_END : reply.text;
  const page = readableText(html, reply.contentType, undefined, tagLimit(html));
  const read = pageUnits(page?.text ?? '');
  const all = read.filter((unit) => !unit.includes(CUT_MARK));
  if (page === null || all.length === 0) return siteFailure('no-text');
  const wall = wallOf({ asked: target.url.trim(), got: reply.url, htmlChars: reply.text.length, units: all });
  if (wall !== null) return siteFailure(wall);
  // Without the mark the content of the page has its end before the cut.
  const isCut = all.length < read.length || all.length === MAX_UNITS;
  const around = unitsAround(all, terms);
  const isMissing = terms.length > 0 && around.length === 0;
  const units = isMissing ? all : around;
  const title = line(page.title, 160) === '' ? null : line(page.title, 160);
  const write = (streaks: Streaks): string => seenText({ of, title, reply, units, streaks, isMissing, isCut });
  const source: PersonalSource = { title: title ?? new URL(reply.url).hostname, url: target.url.trim() };
  const view: View = { source, wanted: terms.map((words) => words.join(' ')), isMissing, isCut };
  if (known === null) return { type: 'first', seen: write({}), title, now: firstNews(units, view) };

  const old: PageSide = { ids: strings(known.ids), texts: strings(known.units) };
  // The other side is what the last look kept: all of the page, or the part around the words.
  const isAll = terms.length === 0 || known.missing === true;
  const now = pageSide(isAll ? all : around);
  const found = pageChanges(old, now);
  const real = isAll ? withoutCutEnd(found, { side: old, isCut: known.cut === true }, { side: now, isCut }) : found;
  const { changes, streaks, ignored } = siftNoise(real, old, now, streaksOf(known.streaks));
  const nameOf = (item: (typeof ignored)[number]): string => ignoredName(item, old, now);
  const starts = ignored.filter((item) => item.fresh).map(nameOf);
  if (changes.length === 0) {
    return { type: 'same', seen: write(streaks), ...(starts.length === 0 ? {} : { ignored: starts.slice(0, 5) }) };
  }
  return {
    type: 'news',
    seen: write(streaks),
    news: changeNews({ changes, old, now, view, isAll, ignored: ignored.map(nameOf) }),
    ...(starts.length === 0 ? {} : { ignored: starts.slice(0, 5) }),
  };
}

interface View {
  source: PersonalSource;
  /** The words the person watches for; none: the whole page. */
  wanted: string[];
  /** The page does not have them, so all of it counts until it does. */
  isMissing: boolean;
  /** Only the first part of the page was read. */
  isCut: boolean;
}

function seenKey(url: string, terms: readonly (readonly string[])[]): string {
  return shortHash(JSON.stringify([url, terms]));
}

function seenText(input: {
  of: string;
  title: string | null;
  reply: SiteText;
  units: readonly string[];
  streaks: Streaks;
  isMissing: boolean;
  isCut: boolean;
}): string {
  const kept: string[] = [];
  let chars = 0;
  for (const unit of input.units) {
    chars += unit.length;
    if (chars > KEPT_CHARS) break;
    kept.push(unit);
  }
  return JSON.stringify({
    v: SEEN_VERSION,
    of: input.of,
    title: input.title,
    ...writeValidators(input.reply.validators),
    units: kept,
    ids: unitIds(input.units),
    streaks: input.streaks,
    missing: input.isMissing,
    cut: input.isCut,
  });
}

/** What the last look read, for a person who asks if it is their page. Null: no look of this target ended well yet. */
export function lastRead(target: { url: string; lookFor: string | null }, seen: string | null): LastRead | null {
  const known = readSeen(seen, SEEN_VERSION, seenKey(target.url, lookForTerms(target.lookFor)));
  if (known === null) return null;
  const start = strings(known.units).slice(0, READ_CHARS).map(plainUnit).join(' · ');
  return {
    title: typeof known.title === 'string' ? line(known.title, READ_TITLE_CHARS) : null,
    text: line(start, READ_CHARS),
    lacksWords: known.missing === true,
  };
}

function streaksOf(value: unknown): Streaks {
  if (typeof value !== 'object' || value === null) return {};
  return Object.fromEntries(Object.entries(value).filter((entry) => typeof entry[1] === 'number'));
}

// ---- Words -------------------------------------------------------------------------------------------------------

/** `isAll`: this look compared all of the page. */
function headOf({ source, wanted, isMissing }: View, isAll: boolean): string {
  if (isAll && isMissing) {
    const words = namesOf(wanted, 3, 30);
    return `Page: ${quoted(source.title, 100)}. The page does not have ${words}, so all of it is compared.`;
  }
  const title = `Page: ${quoted(source.title, 160)}`;
  return isAll ? title : `${title}, only the text around ${namesOf(wanted, 5, 40)}`;
}

const CUT_ROW = '- Only the first part of the page is compared.';

function firstNews(units: readonly string[], view: View): MonitorNews {
  const rows = units.map((unit) => `- ${line(plainUnit(unit), ROW_CHARS)}`);
  if (view.isCut) rows.unshift(CUT_ROW);
  return {
    slot: shortHash(units.join('\n')),
    summary: `First look at ${quoted(view.source.title, 100)}.`,
    data: firstData({ head: headOf(view, view.isMissing || view.wanted.length === 0), rows }),
    sources: [view.source],
  };
}

/** A paragraph as a row, with the one before it when it is too short to say what it is about. */
function unitRow(side: PageSide, at: number): string {
  const text = side.texts[at];
  if (text === undefined) return 'a paragraph far down the page';
  const label = labelOf(side, at);
  return `${quoted(plainUnit(text), ROW_CHARS)}${label === null ? '' : ` (after ${quoted(label, 100)})`}`;
}

function changeNews(input: {
  changes: readonly PageChange[];
  old: PageSide;
  now: PageSide;
  view: View;
  isAll: boolean;
  ignored: readonly string[];
}): MonitorNews {
  const { old, now, view, isAll } = input;
  const changed: string[] = [];
  const before: string[] = [];
  for (const change of input.changes) {
    if (change.type === 'gone') {
      changed.push(`- Gone: ${unitRow(old, change.old)}`);
      continue;
    }
    if (change.type === 'number') {
      const values = change.numbers.map(({ from, to }) => `${from} is now ${to}`).join(', ');
      changed.push(`- Number: ${values}, in ${unitRow(now, change.now)}`);
    } else changed.push(`- New: ${unitRow(now, change.now)}`);
    if (change.type !== 'new') before.push(`- ${unitRow(old, change.old)}`);
  }
  // With words to look for, all of the page counted only because the last look did not find them.
  if (view.wanted.length > 0 && view.isMissing !== isAll) {
    const words = namesOf(view.wanted, 5, 40);
    changed.unshift(view.isMissing ? `- The page does not have ${words} any more.` : `- The page has ${words} now.`);
  }
  if (before.length === 0) before.push('- The page did not have the new text.');
  const slot = shortHash(changed.join('\n'));
  if (view.isCut) changed.push(CUT_ROW);
  // The model must know it: the price of the user may be the very part that is left out.
  if (input.ignored.length > 0) {
    changed.push(`- Not compared, because it changes at each look: ${namesOf(input.ignored, 2, 60)}.`);
  }
  return {
    slot,
    summary: summaryOf(input.changes),
    data: changeData({ head: headOf(view, isAll), changed, before }),
    sources: [view.source],
  };
}

const counted = (count: number, one: string, many: string): string => (count === 1 ? one : `${count} ${many}`);

function summaryOf(changes: readonly PageChange[]): string {
  const numbers = changes.flatMap((change) => (change.type === 'number' ? change.numbers : []));
  const count = (type: PageChange['type']): number => changes.filter((change) => change.type === type).length;
  const parts: string[] = [];
  if (numbers.length > 0) {
    const rest = numbers.length - 1;
    const first = `${line(numbers[0].from, 40)} is now ${line(numbers[0].to, 40)}`;
    parts.push(rest === 0 ? first : `${first}, and ${counted(rest, 'one more number', 'more numbers')} changed`);
  }
  const isAre = (total: number): string => (total === 1 ? 'is' : 'are');
  const fresh = count('new');
  const other = count('other');
  const gone = count('gone');
  if (other > 0) parts.push(`${counted(other, 'one paragraph', 'paragraphs')} changed`);
  if (fresh > 0) parts.push(`${counted(fresh, 'one paragraph', 'paragraphs')} ${isAre(fresh)} new`);
  if (gone > 0) parts.push(`${counted(gone, 'one paragraph', 'paragraphs')} ${isAre(gone)} gone`);
  const text = `${parts.join('; ')}.`;
  return text[0].toUpperCase() + text.slice(1);
}

function ignoredName(item: { change: PageChange; value: string | null }, old: PageSide, now: PageSide): string {
  const { change, value } = item;
  const text = change.type === 'gone' ? old.texts[change.old] : now.texts[change.now];
  if (text === undefined) return value ?? 'a paragraph';
  const plain = line(plainUnit(text), 60);
  return value === null || plain.includes(value) ? plain : `${value} in ${plain}`;
}
