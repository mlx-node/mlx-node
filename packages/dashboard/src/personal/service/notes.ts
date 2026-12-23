/** The Memory and the Activity page: notes with their changes, the export, and what Personal did. */

import { ApiError } from '../../api/errors.js';
import { isEveryDays, planLabel } from '../plan.js';
import type { JobRow, PersonalApi, PersonalStore } from '../ports.js';
import {
  type JobInput,
  JOB_KINDS,
  type JobKind,
  NOTE_KINDS,
  type NoteChange,
  type NoteInput,
  type NoteKind,
  PERSONAL_LIMITS,
  type PersonalNote,
} from '../types.js';
import { dateIn, momentLabel } from '../zone-time.js';
import type { PersonalCore } from './core.js';

const PAGE = 100;
const PAGE_MAX = 500;
const CHANGES_PAGE = 50;
const ACTIVITY_PAGE = 50;
const NO_NOTE = 'This note is gone.';

const NOTE_HEADS: Readonly<Record<NoteKind, string>> = {
  rule: 'Rules',
  preference: 'Preferences',
  person: 'People',
  fact: 'Facts',
  plan: 'Plans',
};
const JOB_HEADS: Readonly<Record<JobKind, string>> = {
  routine: 'Routines',
  monitor: 'Monitors',
  reminder: 'Reminders',
  task: 'Tasks',
};
const STATES = { draft: 'a draft', on: 'on', paused: 'paused', ended: 'over' } as const;

export class NoteDesk {
  constructor(private readonly core: PersonalCore) {}

  list({ kind, query, limit = PAGE, before }: Parameters<PersonalApi['notes']>[0]): ReturnType<PersonalApi['notes']> {
    const all = this.core.store().notes({ kind, query });
    const most = Math.min(limit, PAGE_MAX);
    const last = before === undefined ? -1 : all.findIndex((note) => note.id === before);
    // The last note of the page before is gone: the client has the rest of its list from its own reload.
    if (before !== undefined && last === -1) return { notes: [], hasMore: false, total: all.length };
    const rows = all.slice(last + 1, last + 1 + most);
    return { notes: rows, hasMore: last + 1 + rows.length < all.length, total: all.length };
  }

  add({ kind, text, expiresAt = null, pinned = false }: NoteInput): PersonalNote {
    const store = this.core.store();
    if (store.notes().length >= PERSONAL_LIMITS.notes) {
      throw ApiError.unprocessable(`There can be ${PERSONAL_LIMITS.notes} notes. Delete some first.`);
    }
    return store.addNote({ kind, text, quote: null, sessionId: null, expiresAt, pinned }, 'person').note;
  }

  change(id: string, patch: Partial<NoteInput>): PersonalNote {
    const edited = this.core.store().editNote(id, patch, 'person');
    if (edited === null) throw ApiError.notFound(NO_NOTE);
    return edited.note;
  }

  forget(id: string): NoteChange {
    const change = this.core.store().forgetNote(id, 'person');
    if (change === null) throw ApiError.notFound(NO_NOTE);
    return change;
  }

  changes(before?: number): ReturnType<PersonalApi['changes']> {
    const rows = this.core.store().noteChanges({ limit: CHANGES_PAGE + 1, before });
    return { changes: rows.slice(0, CHANGES_PAGE), hasMore: rows.length > CHANGES_PAGE };
  }

  undo(id: number): PersonalNote | null {
    const note = this.core.store().undoChange(id);
    if (note === null) throw ApiError.notFound('This change is gone or was taken back already.');
    if (note === 'stale') throw ApiError.conflict('The note changed again after this.', 'personal-changed');
    return note === 'gone' ? null : note;
  }

  undoBatch(batch: string): number {
    return this.core.store().undoBatch(batch);
  }

  activity({ before, filter }: Parameters<PersonalApi['activity']>[0]): ReturnType<PersonalApi['activity']> {
    const items = this.core.live().store.activity({ limit: ACTIVITY_PAGE, before, filter });
    return { items, hasMore: items.length >= ACTIVITY_PAGE };
  }

  // ---- Export ----------------------------------------------------------------------------------------------------

  /** Everything the user would want to keep: the notes with their words, and the jobs. */
  export(): ReturnType<PersonalApi['exportNotes']> {
    const store = this.core.store();
    const { now, zone } = this.core.clock();
    const day = dateIn(now, zone);
    const parts = [`# Personal, ${day}`, ...this.notesText(store, zone), ...this.jobsText(store, now, zone)];
    if (parts.length === 1) parts.push('There are no notes, routines, monitors, reminders or tasks.');
    return { name: `Personal ${day}.md`, text: `${parts.join('\n\n')}\n` };
  }

  private notesText(store: PersonalStore, zone: string): string[] {
    const notes = store.notes();
    return NOTE_KINDS.flatMap((kind) => {
      const rows = notes.filter((note) => note.kind === kind).map((note) => noteText(note, zone));
      return rows.length === 0 ? [] : [`## ${NOTE_HEADS[kind]}`, rows.join('\n')];
    });
  }

  private jobsText(store: PersonalStore, now: number, zone: string): string[] {
    const jobs = store.jobs({ states: ['on', 'paused', 'draft'] });
    return JOB_KINDS.flatMap((kind) => {
      const rows = jobs
        .filter((job) => job.kind === kind)
        .map((job) => jobText(job, `${planLabel(job.plan, now, zone)}, ${stateWords(job, zone)}`));
      return rows.length === 0 ? [] : [`## ${JOB_HEADS[kind]}`, rows.join('\n')];
    });
  }
}

/** With the day that a plan for every second week cannot say by itself. */
function stateWords({ state, plan, nextAt, pausedUntil }: JobRow, zone: string): string {
  if (state === 'paused' && pausedUntil !== null) return `paused until ${momentLabel(pausedUntil, zone)}`;
  const hasDays = plan.type === 'every' ? isEveryDays(plan) : plan.type !== 'once';
  return state === 'on' && hasDays && nextAt !== null ? `on, next ${momentLabel(nextAt, zone)}` : STATES[state];
}

function noteText({ text, quote, updatedAt, expiresAt }: PersonalNote, zone: string): string {
  const until = expiresAt === null ? '' : `, until ${dateIn(expiresAt - 1, zone)}`;
  const line = `- ${flat(text)} (${dateIn(updatedAt, zone)}${until})`;
  return quote === null || quote === text ? line : `${line}\n  - Your words: "${flat(quote)}"`;
}

function jobText({ title, task, tellWhen, stopWhen, target }: JobInput, when: string): string {
  const watched =
    target === null
      ? ''
      : target.type === 'search'
        ? target.query
        : target.type === 'folder'
          ? target.path
          : target.url;
  const more = [
    ['Watches', watched],
    ['Does', task],
    ['Tells when', tellWhen],
    ['Ends when', stopWhen],
  ] as const;
  const lines = more.filter(([, text]) => text !== '').map(([head, text]) => `  - ${head}: ${flat(text)}`);
  return [`- ${flat(title)} (${when})`, ...lines].join('\n');
}

/** One row of a list, whatever line breaks the text has. */
function flat(text: string): string {
  return text.split(/\s+/).join(' ').trim();
}
