/** The Activity page: runs, changes of notes, quiet looks and events in one list by time. */

import type { PersonalStore } from '../ports.js';
import type { ActivityFilter, ActivityItem, NoteChange } from '../types.js';
import { type Database, idOf, ms, rows } from './database.js';
import { CHANGE, type ChangeData, toChange } from './notes.js';
import { RUN, type RunData, toRun } from './runs.js';

export type ActivityStore = Pick<PersonalStore, 'addEvent' | 'activity'>;

interface LooksData {
  job: number;
  title: string;
  day: string;
  count: number;
  last_at: number;
}

interface EventData {
  id: number;
  at: number;
  title: string;
  detail: string;
}

/** One kind of row: when its rows were, and its rows between two times, each newest first. */
interface Source {
  times(before: number, limit: number): number[];
  items(from: number, before: number): ActivityItem[];
}

/**
 * `brief` was told, only later; `missed` did not happen, so it is no quiet one. What the user stopped is in All. The
 * indexes `runs_told` and `runs_failed` have the same words.
 */
const RESULTS: Partial<Record<ActivityFilter, string>> = {
  told: `AND result IN ('told', 'brief')`,
  quiet: `AND result = 'quiet'`,
  failed: `AND result IN ('failed', 'missed')`,
};

const CHANGE_TITLES: Record<NoteChange['op'], string> = {
  add: 'Saved a note',
  edit: 'Changed a note',
  forget: 'Forgot a note',
  restore: 'Brought back a note',
  merge: 'Merged two notes',
  end: 'Ended a note',
};

function item(
  part: Pick<ActivityItem, 'id' | 'at' | 'type' | 'title' | 'detail'> & Partial<ActivityItem>,
): ActivityItem {
  return { run: null, change: null, looks: null, ...part };
}

function runItem(row: RunData): ActivityItem {
  const run = toRun(row);
  return item({ id: `run:${run.id}`, at: row.ended_at!, type: 'run', title: run.title, detail: run.why, run });
}

function changeItem(row: ChangeData): ActivityItem {
  const change = toChange(row);
  const title = CHANGE_TITLES[change.op];
  return item({ id: `note:${change.id}`, at: change.at, type: 'note', title, detail: change.text, change });
}

function looksItem(row: LooksData): ActivityItem {
  const jobId = idOf('j', row.job);
  return item({
    id: `looks:${jobId}:${row.day}`,
    at: row.last_at,
    type: 'looks',
    title: row.title,
    detail: row.count === 1 ? 'Looked once, nothing new.' : `Looked ${row.count} times, nothing new.`,
    looks: { jobId, count: row.count },
  });
}

function eventItem(row: EventData): ActivityItem {
  return item({ id: `event:${row.id}`, at: row.at, type: 'event', title: row.title, detail: row.detail });
}

export function activityStore(db: Database): ActivityStore {
  /** `from` ends with a WHERE that more can be added to; `select` reads the same rows whole. */
  function source<Row>(
    { select, from, at, number }: { select: string; from: string; at: string; number: string },
    toItem: (row: Row) => ActivityItem,
  ): Source {
    return {
      times: (before, limit) =>
        db
          .all<{ at: number }>(`SELECT ${at} AS at ${from} AND ${at} < ? ORDER BY ${at} DESC LIMIT ?`, before, limit)
          .map((row) => row.at),
      items: (first, before) =>
        db
          .all<Row>(`${select} AND ${at} >= ? AND ${at} < ? ORDER BY ${at} DESC, ${number} DESC`, first, before)
          .map(toItem),
    };
  }

  function runs(filter: ActivityFilter): Source {
    const where = `WHERE ended_at IS NOT NULL ${RESULTS[filter] ?? ''}`;
    return source<RunData>(
      { select: `${RUN} ${where}`, from: `FROM runs ${where}`, at: 'ended_at', number: 'n' },
      runItem,
    );
  }
  const changes = source<ChangeData>(
    { select: `${CHANGE} WHERE true`, from: 'FROM note_changes WHERE true', at: 'at', number: 'id' },
    changeItem,
  );
  const LOOKS = 'FROM looks JOIN jobs ON jobs.n = looks.job WHERE jobs.deleted_at IS NULL';
  const looks = source<LooksData>(
    {
      select: `SELECT looks.job, jobs.title, looks.day, looks.count, looks.last_at ${LOOKS}`,
      from: LOOKS,
      at: 'looks.last_at',
      number: 'looks.job',
    },
    looksItem,
  );
  const events = source<EventData>(
    {
      select: 'SELECT id, at, title, detail FROM events WHERE true',
      from: 'FROM events WHERE true',
      at: 'at',
      number: 'id',
    },
    eventItem,
  );

  function sourcesOf(filter: ActivityFilter): Source[] {
    if (filter === 'memory') return [changes];
    if (filter === 'quiet') return [runs(filter), looks];
    return filter === 'all' ? [runs(filter), changes, looks, events] : [runs(filter)];
  }

  return {
    addEvent({ at, title, detail }) {
      db.write(() => {
        db.insert('INSERT INTO events (at, title, detail) VALUES (?, ?, ?)', ms(at), title, detail);
        db.moves('activity');
      });
    },

    activity({ limit, before = Number.MAX_SAFE_INTEGER, filter = 'all' }) {
      const count = rows(limit);
      if (count === 0) return [];
      const sources = sourcesOf(filter);
      const times = sources.flatMap((from) => from.times(before, count)).sort((a, b) => b - a);
      if (times.length === 0) return [];
      // The nightly tidy writes many changes in one ms: all of them are on this page, or `before` would skip some.
      const first = times[Math.min(count, times.length) - 1];
      return sources.flatMap((from) => from.items(first, before)).sort((a, b) => b.at - a.at);
    },
  };
}
