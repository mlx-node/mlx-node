import { useRef } from 'react';

import { placeCards } from '../../../lib/personal/place-cards';
import type { PersonalMessage, ThreadPart } from '../../../lib/personal/types';
import type { TranscriptEntry } from '../../../lib/types';
import type { Sending } from './sending';

/** One part of the thread as the page shows it. */
export interface OpenPart {
  id: string;
  /** Null for a conversation that just began, until the list of parts has it. */
  part: ThreadPart | null;
  entries: TranscriptEntry[];
  messages: readonly PersonalMessage[];
}

export type ThreadLine =
  | { type: 'day'; at: number }
  | { type: 'fresh'; files: readonly string[] }
  /** `since`: when the last thing before it was. */
  | { type: 'new'; since: number }
  | { type: 'card'; message: PersonalMessage };

export interface PartRows {
  /** What stands before the turn that begins with this entry. */
  before: ReadonlyMap<number, readonly ThreadLine[]>;
  /** What stands after the last entry. */
  after: readonly ThreadLine[];
}

/** A new day also starts a new part, and that is no news. */
const SAYS_FRESH: ReadonlySet<ThreadPart['why']> = new Set(['full', 'forgot']);

/**
 * The lines and cards of the open parts, oldest part first. A line names the day before the first thing on the page and
 * wherever the day changes; `newFrom` is the message under "New since".
 */
export function threadRows(
  parts: readonly OpenPart[],
  { date, newFrom }: { date: (at: number) => string; newFrom: string | null },
): PartRows[] {
  let last: number | null = null;
  return parts.map(({ part, entries, messages }, index) => {
    const before = new Map<number, readonly ThreadLine[]>();
    let lines: ThreadLine[] = [];
    let isFresh = index > 0 && part !== null && (SAYS_FRESH.has(part.why) || part.closedFiles.length > 0);
    const fresh = (): void => {
      if (isFresh && part !== null) lines.push({ type: 'fresh', files: part.closedFiles });
      isFresh = false;
    };
    const day = (at: number): void => {
      if (last === null || date(at) !== date(last)) lines.push({ type: 'day', at });
      fresh();
    };
    for (const row of placeCards(entries, messages)) {
      if (row.type === 'card') {
        const { message } = row;
        day(message.at);
        if (message.id === newFrom) lines.push({ type: 'new', since: last ?? message.at });
        lines.push({ type: 'card', message });
        last = message.at;
        continue;
      }
      const entry = entries[row.index]!;
      const isStart = entry.kind === 'wake' || (entry.kind === 'user' && entry.interjection !== true && !entry.note);
      // An entry without a time, or inside a turn, moves no line.
      if (isStart && entry.ts > 0) {
        day(entry.ts);
        last = entry.ts;
      }
      if (lines.length > 0 && (isStart || row.index === 0)) {
        before.set(row.index, lines);
        lines = [];
      }
    }
    fresh();
    return { before, after: lines };
  });
}

/** The entry of the part that began last before `at`. */
export function entryNear(entries: readonly TranscriptEntry[], at: number): number {
  let near = 0;
  entries.forEach((entry, index) => {
    if (entry.ts > 0 && entry.ts <= at) near = index;
  });
  return near;
}

/**
 * The last thing that was said, by its place and how much of it there is: when the stream takes over from the files it
 * brings the same entries as other objects, and that is nothing new.
 */
export function lastSaid(parts: readonly Pick<OpenPart, 'id' | 'entries'>[]): string {
  const part = parts.findLast(({ entries }) => entries.length > 0);
  const entry = part?.entries.at(-1);
  if (part === undefined || entry === undefined) return '';
  const size = entry.kind === 'tool' ? entry.status : 'text' in entry ? entry.text.length : 0;
  return `${part.id} ${part.entries.length} ${size}`;
}

/** A message that the user wrote. The host counts these. */
export function isOfUser(entry: TranscriptEntry): boolean {
  return entry.kind === 'user' && entry.note !== true && entry.continued !== true;
}

/** Where the stream has the message of `sending`, else -1. A new session begins with it. */
export function sentAt(
  sessionId: string,
  entries: readonly TranscriptEntry[],
  { from, base }: Pick<Sending, 'from' | 'base'>,
): number {
  const first = sessionId === from ? base : 0;
  return entries.findIndex((entry, index) => index >= first && isOfUser(entry));
}

/** The messages of the user that got an "About" line of the host: their entries, by the place it counts them with. */
export function aboutOf(
  entries: readonly TranscriptEntry[],
  about: Readonly<Record<string, string>>,
): ReadonlyMap<number, string> {
  const lines = new Map<number, string>();
  let place = 0;
  entries.forEach((entry, index) => {
    if (!isOfUser(entry)) return;
    const words = about[String(place)];
    if (words !== undefined) lines.set(index, words);
    place += 1;
  });
  return lines;
}

const isSameLine = (a: ThreadLine, b: ThreadLine): boolean =>
  (a.type === 'day' && b.type === 'day' && a.at === b.at) ||
  (a.type === 'new' && b.type === 'new' && a.since === b.since) ||
  (a.type === 'fresh' && b.type === 'fresh' && a.files === b.files) ||
  (a.type === 'card' && b.type === 'card' && a.message === b.message);

const areSameLines = (a: readonly ThreadLine[], b: readonly ThreadLine[]): boolean =>
  a.length === b.length && a.every((line, i) => isSameLine(line, b[i]!));

const areSameRows = (a: PartRows, b: PartRows): boolean =>
  areSameLines(a.after, b.after) &&
  a.before.size === b.before.size &&
  [...a.before].every(([index, lines]) => areSameLines(lines, b.before.get(index) ?? []));

/** {@link threadRows}, where a part with the same lines keeps its object: words that stream in move no line. */
export function useKeptRows(
  parts: readonly OpenPart[],
  options: { date: (at: number) => string; newFrom: string | null },
): PartRows[] {
  const kept = useRef(new Map<string, PartRows>());
  return threadRows(parts, options).map((rows, index) => {
    const { id } = parts[index]!;
    const old = kept.current.get(id);
    if (old !== undefined && areSameRows(old, rows)) return old;
    kept.current.set(id, rows);
    return rows;
  });
}
