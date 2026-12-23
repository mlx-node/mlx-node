/**
 * Where the cards of Personal stand between the entries of one part of the thread. PortatoKit has the same rule, and
 * both read `personal-thread-merge.json` of the tests.
 */

import type { TranscriptEntry } from '../types';

export type PlacedRow<Message> = { type: 'entry'; index: number } | { type: 'card'; message: Message };

type Entry = Pick<TranscriptEntry, 'kind' | 'ts'> & { interjection?: boolean; note?: true };

/** The first entry of a turn: nothing stands between it and the answer. */
function startsTurn(entry: Entry): boolean {
  return entry.kind === 'wake' || (entry.kind === 'user' && entry.interjection !== true && entry.note !== true);
}

/** The number in the id of a message, `m_81`; 0 for another id. */
function numberOf(id: string): number {
  const n = id.startsWith('m_') ? Number(id.slice(2)) : 0;
  return Number.isSafeInteger(n) ? n : 0;
}

/** Cards by their time; of the same moment, the one that was written first. */
export function byTime(a: { id: string; at: number }, b: { id: string; at: number }): number {
  return a.at - b.at || numberOf(a.id) - numberOf(b.id);
}

/** Every entry in its order, and each card before the first turn that began after it, else at the end. */
export function placeCards<Message extends { id: string; at: number }>(
  entries: readonly Entry[],
  messages: readonly Message[],
): Array<PlacedRow<Message>> {
  const cards = [...messages].sort(byTime);
  const rows: Array<PlacedRow<Message>> = [];
  let next = 0;
  entries.forEach((entry, index) => {
    if (entry.ts > 0 && startsTurn(entry)) {
      while (next < cards.length && cards[next]!.at < entry.ts) {
        rows.push({ type: 'card', message: cards[next]! });
        next += 1;
      }
    }
    rows.push({ type: 'entry', index });
  });
  for (const message of cards.slice(next)) rows.push({ type: 'card', message });
  return rows;
}
