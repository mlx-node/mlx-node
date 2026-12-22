/**
 * The nightly tidy: of two notes that say the same, one goes. The model names the pairs, code checks each pair and
 * writes. A note never goes because a newer one says something else: both can be true. Notes whose day passed end by
 * code alone, each day.
 */

import { AskAgain, askWithLess } from './ask-json.js';
import { tokensOf } from './json-text.js';
import type { WorkEnd } from './memory-writer.js';
import type { AskInput, Asker, PersonalStore } from './ports.js';
import { oneLine, TIDY_SYSTEM } from './prompts.js';
import { makesNeedless } from './two-notes.js';
import { PERSONAL_LIMITS, type PersonalNote } from './types.js';
import { realWords } from './words.js';
import { dateIn, dayLabel, localOf } from './zone-time.js';

/** The hours of the night, on the user's clock. */
const NIGHT_FROM = '01:00';
const NIGHT_TO = '06:00';

/** The day whose passed plans are ended. */
const PLANS_DAY = 'tidy.plans';
/** The night that is done. */
const NIGHT = 'tidy.night';
/** `updatedAt` of the newest note that was compared with the others. */
const PLACE = 'tidy.place';

const ROWS_PER_CALL = 60;
const NOTES_TOKENS = 4_000;
const ANSWER_TOKENS = 1_500;
const CALLS_PER_NIGHT = 6;
const CHANGES_PER_NIGHT = 30;
/** Notes that share the most words with a new one. */
const NEAR_MAX = 5;

export interface TidyDeps {
  store: Pick<
    PersonalStore,
    'notes' | 'note' | 'editNote' | 'endNote' | 'meta' | 'setMeta' | 'claimRun' | 'startRun' | 'finishRun'
  >;
  asker: Asker;
  zone: () => string;
  now: () => number;
}

export class Tidy {
  private readonly again = new AskAgain();
  private running = false;

  constructor(private readonly deps: TidyDeps) {}

  /** Ends the notes whose last day passed, once a day. The answer: how many. */
  endPassed(): number {
    const { store } = this.deps;
    const now = this.deps.now();
    const day = dateIn(now, this.deps.zone());
    if (store.meta(PLANS_DAY) === day) return 0;
    const passed = store.notes().filter((note) => note.expiresAt !== null && note.expiresAt <= now);
    for (const note of passed) store.endNote(note.id, 'tidy', `plans-${day}`);
    store.setMeta(PLANS_DAY, day);
    return passed.length;
  }

  /** It is night, and there are new notes to compare. */
  due(): boolean {
    if (this.running) return false;
    const now = this.deps.now();
    const { date, time } = localOf(now, this.deps.zone());
    if (time < NIGHT_FROM || time >= NIGHT_TO || this.deps.store.meta(NIGHT) === date) return false;
    return this.again.mayAsk(date, now) && this.fresh().length > 0;
  }

  async run(signal?: AbortSignal): Promise<WorkEnd> {
    if (!this.due()) return 'nothing';
    this.running = true;
    try {
      return await this.tidy(signal);
    } finally {
      this.running = false;
    }
  }

  private async tidy(signal?: AbortSignal): Promise<WorkEnd> {
    const { store } = this.deps;
    const startedAt = this.deps.now();
    const night = dateIn(startedAt, this.deps.zone());
    // The same for a tidy that the user cut short: one night has one Undo.
    const batch = `tidy-${night}`;
    let changed = 0;
    let model = '';
    let end: WorkEnd = 'nothing';
    for (let call = 0; call < CALLS_PER_NIGHT && changed < CHANGES_PER_NIGHT; call++) {
      let pack = this.nextPack(1);
      if (pack.rows.length === 0) {
        // Every new note stands alone.
        this.moveTo(pack.upTo);
        break;
      }
      const answer = await askWithLess(this.deps.asker, (share) => {
        pack = this.nextPack(share);
        return this.question(pack.rows, signal);
      });
      if (!answer.ok) {
        if (this.again.failed(night, answer.why, this.deps.now()) === 'later') end = 'later';
        else this.moveTo(pack.upTo);
        break;
      }
      model = answer.model;
      for (const pair of answer.value) {
        if (changed < CHANGES_PER_NIGHT && this.merge(pair, pack.rows, batch)) changed++;
      }
      this.moveTo(pack.upTo);
    }
    if (changed > 0) this.report({ night, startedAt, model, changed });
    if (end === 'later') return 'later';
    store.setMeta(NIGHT, night);
    return changed > 0 ? 'done' : 'nothing';
  }

  // ---- What it reads ---------------------------------------------------------------------------------------------

  /** A rule is never shown and never touched. */
  private candidates(): PersonalNote[] {
    return this.deps.store.notes().filter((note) => note.kind !== 'rule');
  }

  /** Notes that are new or changed since the last tidy, oldest first. */
  private fresh(): PersonalNote[] {
    const place = Number(this.deps.store.meta(PLACE) ?? '0');
    return this.candidates()
      .filter((note) => note.updatedAt > place)
      .sort((a, b) => a.updatedAt - b.updatedAt);
  }

  /** The next new notes, each with the notes nearest to it. One that has none near it is left out. */
  private nextPack(share: number): Pack {
    const all = this.candidates().map((note) => ({ note, words: realWords(note.text) }));
    const picked = new Map<string, PersonalNote>();
    let left = NOTES_TOKENS * share;
    let upTo = 0;
    for (const note of this.fresh()) {
      const near = nearest(note, all);
      const group = near.length === 0 ? [] : [note, ...near].filter((row) => !picked.has(row.id));
      const cost = group.reduce((sum, row) => sum + tokensOf(noteLine(row, this.deps.zone())), 0);
      if (picked.size > 0 && (cost > left || picked.size + group.length > ROWS_PER_CALL * share)) break;
      left -= cost;
      for (const row of group) picked.set(row.id, row);
      upTo = note.updatedAt;
    }
    const rows = [...picked.values()].sort((a, b) => a.updatedAt - b.updatedAt);
    return { rows, upTo };
  }

  private question(rows: readonly PersonalNote[], signal: AbortSignal | undefined): AskInput<Double[]> {
    const zone = this.deps.zone();
    return {
      need: 'away',
      mayLoad: true,
      system: TIDY_SYSTEM,
      user: [
        `Today is ${dayLabel(dateIn(this.deps.now(), zone))}.`,
        '<notes>',
        ...rows.map((note) => noteLine(note, zone)),
        '</notes>',
      ].join('\n'),
      maxTokens: ANSWER_TOKENS,
      read: readDoubles,
      ...(signal === undefined ? {} : { signal }),
    };
  }

  private moveTo(updatedAt: number): void {
    const place = Number(this.deps.store.meta(PLACE) ?? '0');
    if (updatedAt > place) this.deps.store.setMeta(PLACE, String(updatedAt));
  }

  // ---- What it writes --------------------------------------------------------------------------------------------

  /** One of two doubles goes when the other says all of it. When each knows more, both stay. */
  private merge(ids: Double, shown: readonly PersonalNote[], batch: string): boolean {
    const [older, newer] = ids
      .flatMap((id) => this.unchanged(id, shown) ?? [])
      .sort((a, b) => a.updatedAt - b.updatedAt);
    if (older === undefined || newer === undefined || older.id === newer.id) return false;
    const pairs = [
      { stays: newer, goes: older },
      { stays: older, goes: newer },
    ];
    const pair = pairs.find(({ stays, goes }) => !isTheirs(goes) && makesNeedless(stays, goes));
    return pair !== undefined && this.deps.store.endNote(pair.goes.id, 'tidy', batch) !== null;
  }

  /** The note, if it was shown and is still as it was. */
  private unchanged(id: string, shown: readonly PersonalNote[]): PersonalNote | null {
    const before = shown.find((note) => note.id === id);
    const note = before === undefined ? null : this.deps.store.note(before.id);
    return note !== null && note.updatedAt === before?.updatedAt && note.kind !== 'rule' ? note : null;
  }

  /** One line on the Activity page, only when something changed. The run is over at once: nothing may start it again. */
  private report(end: { night: string; startedAt: number; model: string; changed: number }): void {
    const { store } = this.deps;
    const run = store.claimRun({
      jobId: null,
      kind: 'tidy',
      title: 'Tidied the notes',
      cause: 'time',
      slot: `${end.night}:${end.startedAt}`,
      at: end.startedAt,
      input: null,
      sources: [],
    });
    if (run === null) return;
    store.startRun(run.id, { at: end.startedAt, sessionId: null, model: end.model });
    const one = 'One note said the same as another one.';
    store.finishRun(run.id, {
      at: this.deps.now(),
      state: 'done',
      result: 'quiet',
      why: end.changed === 1 ? one : `${end.changed} notes said the same as others.`,
    });
  }
}

interface Pack {
  rows: PersonalNote[];
  upTo: number;
}

/** The user wrote it by hand or pinned it: it goes only by their hand. */
function isTheirs(note: PersonalNote): boolean {
  return note.by === 'person' || note.pinned;
}

function nearest(
  note: PersonalNote,
  all: ReadonlyArray<{ note: PersonalNote; words: ReadonlySet<string> }>,
): PersonalNote[] {
  const words = realWords(note.text);
  return all
    .filter((row) => row.note.id !== note.id)
    .map((row) => ({ note: row.note, shared: [...words].filter((word) => row.words.has(word)).length }))
    .filter((row) => row.shared > 0)
    .sort((a, b) => b.shared - a.shared || b.note.updatedAt - a.note.updatedAt)
    .slice(0, NEAR_MAX)
    .map((row) => row.note);
}

function noteLine(note: PersonalNote, zone: string): string {
  return `[${note.id}, ${note.kind}, ${dateIn(note.updatedAt, zone)}] ${oneLine(note.text, PERSONAL_LIMITS.noteText)}`;
}

// ---- The answer --------------------------------------------------------------------------------------------------

/** The ids of two notes. */
export type Double = [string, string];

/** The pairs of a well-formed answer; null when it is another form. */
export function readDoubles(raw: Record<string, unknown>): Double[] | null {
  if (!Array.isArray(raw.doubles)) return null;
  return raw.doubles.flatMap((item: unknown): Double[] => {
    if (!Array.isArray(item) || item.length !== 2) return [];
    const [a, b] = item as unknown[];
    return typeof a === 'string' && typeof b === 'string' ? [[a, b]] : [];
  });
}
