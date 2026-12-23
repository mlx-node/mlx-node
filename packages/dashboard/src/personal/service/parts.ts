/** The parts of the thread as the page and the phone draw them, and the search in them. */

import type { TranscriptEntry } from '../../agent-sessions/types.js';
import { ApiError } from '../../api/errors.js';
import type { PersonalApi, PersonalStore, SaidRow, SessionRow } from '../ports.js';
import type { ThreadPart, ThreadPartBody } from '../types.js';
import type { PersonalCore } from './core.js';
import { wireMessage } from './rows.js';

const PARTS_PAGE = 10;
const HITS_PAGE = 30;
const SCAN = 200;
const MESSAGES_MAX = 500;
const SAID_MAX = 5_000;
/** The clock of a transcript row and the one of the said row are read a moment apart. */
const SKEW_MS = 2_000;

type Entries = Pick<ThreadPartBody, 'entries' | 'turns' | 'transcriptError'>;
type PersonEntry = Extract<TranscriptEntry, { kind: 'user' }>;

export class PartDesk {
  constructor(private readonly core: PersonalCore) {}

  list(before?: string): ReturnType<PersonalApi['thread']> {
    const rows = this.core.live().store.sessions(PARTS_PAGE + 1, before);
    return { parts: rows.slice(0, PARTS_PAGE).map(wirePart), hasMore: rows.length > PARTS_PAGE };
  }

  async one(id: string): Promise<ThreadPartBody> {
    const { store } = this.core.live();
    if (store.session(id) === null) throw ApiError.notFound('This part of the conversation is gone.');
    const body = await this.entries(id);
    // It can have ended or gone while its files were read.
    const place = placeOf(store, id);
    if (place === null) throw ApiError.notFound('This part of the conversation is gone.');
    const { part, next, isOldest } = place;
    const told = store.messages({
      limit: MESSAGES_MAX,
      ...(isOldest ? {} : { since: part.startedAt }),
      ...(next === null ? {} : { until: next.startedAt }),
    });
    const said = store.said({ sessionId: id, limit: SAID_MAX, hidden: true });
    return {
      part: wirePart(part),
      ...body,
      messages: told.map(wireMessage),
      about: aboutOf(
        said.filter((row) => row.who === 'user'),
        body.entries,
      ),
    };
  }

  /** A session has no files before its first answer, and an old one can have lost them: its messages still show. */
  private async entries(id: string): Promise<Entries> {
    try {
      return await this.core.deps.thread.entries(id);
    } catch (error) {
      if (!(error instanceof ApiError) || error.code !== 'E_NOT_FOUND') throw error;
      return { entries: [], turns: [], transcriptError: null };
    }
  }

  search(query: string, before?: number): ReturnType<PersonalApi['search']> {
    const hits = this.core.live().store.findSaid(query, { limit: HITS_PAGE + 1, before });
    return { hits: hits.slice(0, HITS_PAGE), hasMore: hits.length > HITS_PAGE };
  }
}

function wirePart({ sessionId, startedAt, endedAt, why, closedFiles }: SessionRow): ThreadPart {
  return { sessionId, startedAt, endedAt, why, closedFiles };
}

/** The part, the one after it, and whether none is before it. */
function placeOf(
  store: PersonalStore,
  id: string,
): { part: SessionRow; next: SessionRow | null; isOldest: boolean } | null {
  let next: SessionRow | null = null;
  let page = store.sessions(SCAN);
  while (page.length > 0) {
    for (const part of page) {
      if (part.sessionId === id) return { part, next, isOldest: store.sessions(1, id).length === 0 };
      next = part;
    }
    page = store.sessions(SCAN, page.at(-1)!.sessionId);
  }
  return null;
}

/**
 * What the user's messages are about, by their place among the entries. A message whose turn failed before the agent
 * kept it has a said row and no entry, so an entry takes the last row that was sent before it.
 */
export function aboutOf(said: readonly SaidRow[], entries: readonly TranscriptEntry[]): Record<string, string> {
  const sent = entries.filter(isOfPerson);
  const about: Record<string, string> = {};
  const used = new Set<number>();
  // From the newest on, so two messages close together keep their order.
  let end = said.length;
  for (let place = sent.length - 1; place >= 0; place--) {
    const { ts } = sent[place]!;
    const index = ts === 0 ? place : said.findLastIndex(({ at }, i) => i < end && at <= ts + SKEW_MS);
    const row = said[index];
    if (row === undefined) continue;
    end = index;
    used.add(index);
    if (row.about !== null) about[place] = row.about;
  }
  // The newest message may not be in the files yet.
  for (const [place, row] of said.entries()) {
    if (place >= sent.length && row.about !== null && !used.has(place)) about[place] = row.about;
  }
  return about;
}

/** A message the user sent: no note on a refused call, and not the hidden prompt that goes on after a long answer. */
function isOfPerson(entry: TranscriptEntry): entry is PersonEntry {
  return entry.kind === 'user' && entry.note !== true && entry.continued !== true;
}
