/** A look at a web page: its text now, compared paragraph by paragraph with the text of the last look. */

import { readableText } from '../../chat/web/html-text.js';
import type { MonitorLook, MonitorNews } from '../ports.js';
import type { PersonalSource } from '../types.js';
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
} from './page-diff.js';
import { lookForTerms, pageUnits, plainUnit, unitsAround } from './page-units.js';
import { readValidators, type SiteReader, type SiteText, writeValidators } from './site-reader.js';
import { changeData, firstData, line, namesOf, quoted, readSeen, shortHash, strings, tagLimit } from './text.js';

const SEEN_VERSION = 1;
/** Text kept for "Before". Past it a paragraph is known by its key: a change still shows, its old text does not. */
const KEPT_CHARS = 40_000;
const ROW_CHARS = 700;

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
  const of = shortHash(JSON.stringify([target.url, terms]));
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
  const page = readableText(reply.text, reply.contentType, undefined, tagLimit(reply.text));
  const all = pageUnits(page?.text ?? '');
  if (page === null || all.length === 0) return siteFailure('no-text');
  const units = unitsAround(all, terms);
  const title = line(page.title, 160) === '' ? null : line(page.title, 160);
  const write = (streaks: Streaks): string => seenText({ of, title, reply, units, streaks });
  const source: PersonalSource = { title: title ?? new URL(reply.url).hostname, url: target.url.trim() };
  const view: View = { source, wanted: terms.length === 0 ? null : terms.map((words) => words.join(' ')) };
  if (known === null) return { type: 'first', seen: write({}), title, now: firstNews(units, view) };

  const old: PageSide = { ids: strings(known.ids), texts: strings(known.units) };
  const now = pageSide(units);
  const { changes, streaks, ignored } = siftNoise(pageChanges(old, now), old, now, streaksOf(known.streaks));
  const nameOf = (item: (typeof ignored)[number]): string => ignoredName(item, old, now);
  const starts = ignored.filter((item) => item.fresh).map(nameOf);
  if (changes.length === 0) {
    return { type: 'same', seen: write(streaks), ...(starts.length === 0 ? {} : { ignored: starts.slice(0, 5) }) };
  }
  return {
    type: 'news',
    seen: write(streaks),
    news: changeNews({ changes, old, now, view, ignored: ignored.map(nameOf) }),
    ...(starts.length === 0 ? {} : { ignored: starts.slice(0, 5) }),
  };
}

interface View {
  source: PersonalSource;
  /** The words the person watches for; null: the whole page. */
  wanted: string[] | null;
}

function seenText(input: {
  of: string;
  title: string | null;
  reply: SiteText;
  units: readonly string[];
  streaks: Streaks;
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
  });
}

function streaksOf(value: unknown): Streaks {
  if (typeof value !== 'object' || value === null) return {};
  return Object.fromEntries(Object.entries(value).filter((entry) => typeof entry[1] === 'number'));
}

// ---- Words -------------------------------------------------------------------------------------------------------

function headOf(view: View): string {
  const title = `Page: ${quoted(view.source.title, 160)}`;
  return view.wanted === null ? title : `${title}, only the text around ${namesOf(view.wanted, 5, 40)}`;
}

function firstNews(units: readonly string[], view: View): MonitorNews {
  const missing = `- The page does not have ${namesOf(view.wanted ?? [], 5, 40)} now.`;
  const rows = units.length === 0 ? [missing] : units.map((unit) => `- ${line(plainUnit(unit), ROW_CHARS)}`);
  return {
    slot: shortHash(units.join('\n')),
    summary: `First look at ${quoted(view.source.title, 100)}.`,
    data: firstData({ head: headOf(view), rows }),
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
  ignored: readonly string[];
}): MonitorNews {
  const { old, now, view } = input;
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
  if (view.wanted !== null && now.ids.length === 0) {
    changed.unshift(`- The page does not have ${namesOf(view.wanted, 5, 40)} any more.`);
  }
  if (before.length === 0) before.push('- The page did not have the new text.');
  const slot = shortHash(changed.join('\n'));
  // The model must know it: the price of the user may be the very part that is left out.
  if (input.ignored.length > 0) {
    changed.push(`- Not compared, because it changes at each look: ${namesOf(input.ignored, 2, 60)}.`);
  }
  return {
    slot,
    summary: summaryOf(input.changes),
    data: changeData({ head: headOf(view), changed, before }),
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
