/**
 * The folded words of every message, in memory: the search of the page reads what stands on the cards too. What a
 * message says never changes, so each one is folded once, by the first search after it.
 */

import type { MessagePoint, ThreadHit } from '../types.js';
import { foldWords, hasAll, snippetOf, type Wanted } from '../word-search.js';
import { type Database, idOf, parsed } from './database.js';

/** Where a message stands: in the part that was open when it was told; the first part has those before it too. */
const PLACES = `SELECT n, at, coalesce(
    (SELECT id FROM sessions WHERE started_at <= messages.at ORDER BY n DESC LIMIT 1),
    (SELECT id FROM sessions ORDER BY n LIMIT 1), '') AS session_id
  FROM messages WHERE at < ? ORDER BY at DESC, n DESC`;
const TEXT = 'SELECT n, title, text, question, points, report FROM messages';

interface TextData {
  n: number;
  title: string;
  text: string;
  question: string | null;
  points: string;
  report: string | null;
}

export class MessageWords {
  readonly #db: Database;
  #known = new Map<number, string>();
  #newest = 0;

  constructor(db: Database) {
    this.#db = db;
  }

  /** Newest first. */
  find(wanted: readonly Wanted[], options: { limit: number; before: number; snippet: number }): ThreadHit[] {
    this.#read();
    const hits: ThreadHit[] = [];
    for (const row of this.#db.all<{ n: number; at: number; session_id: string }>(PLACES, options.before)) {
      if (hits.length >= options.limit) break;
      if (!hasAll(this.#known.get(row.n) ?? '', wanted)) continue;
      const text = allText(this.#db.one<TextData>(`${TEXT} WHERE n = ?`, row.n)!);
      hits.push({
        sessionId: row.session_id,
        at: row.at,
        who: 'agent',
        text: snippetOf(text, wanted, options.snippet),
        messageId: idOf('m', row.n),
      });
    }
    return hits;
  }

  #read(): void {
    for (const row of this.#db.all<TextData>(`${TEXT} WHERE n > ? ORDER BY n`, this.#newest)) {
      this.#known.set(row.n, foldWords(allText(row)));
      this.#newest = row.n;
    }
  }

  /** Rows were deleted. */
  drop(): void {
    this.#known.clear();
    this.#newest = 0;
  }
}

function allText(row: TextData): string {
  const points = parsed<MessagePoint[]>(row.points).map((point) => point.text);
  return [row.title, row.text, ...points, row.question, row.report]
    .filter((part) => part !== null && part !== '')
    .join(' · ');
}
