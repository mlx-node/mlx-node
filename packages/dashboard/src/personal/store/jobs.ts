/** Reminders, routines, monitors and tasks, and the looks of monitors. */

import type { SQLInputValue } from 'node:sqlite';

import type { JobPatch, JobRow, NewJob, PersonalStore } from '../ports.js';
import { type Database, flag, idOf, json, ms, numberOf, parsed, rows } from './database.js';

export type JobStore = Pick<
  PersonalStore,
  'addJob' | 'job' | 'jobs' | 'endedJobs' | 'patchJob' | 'deleteJob' | 'restoreJob' | 'dueJobs' | 'noteLook' | 'looksOf'
>;

type Patched = keyof JobPatch;

/** Each field that a patch may set: its column and its value in it. */
const COLUMNS: { [Field in Patched]-?: [string, (value: NonNullable<JobPatch[Field]> | null) => SQLInputValue] } = {
  kind: ['kind', text],
  title: ['title', text],
  task: ['task', text],
  tellWhen: ['tell_when', text],
  stopWhen: ['stop_when', text],
  reads: ['reads', text],
  delivery: ['delivery', text],
  plan: ['plan', sorted],
  target: ['target', sorted],
  atNight: ['at_night', (value) => flag(value === true)],
  state: ['state', text],
  quote: ['quote', text],
  nextAt: ['next_at', ms],
  pausedUntil: ['paused_until', ms],
  proposal: ['proposal', sorted],
  answers: ['answers', json],
  addresses: ['addresses', json],
  fails: ['fails', (value) => value],
  problem: ['problem', text],
  seen: ['seen', text],
  checkedAt: ['checked_at', ms],
  changedAt: ['changed_at', ms],
};

function text(value: string | null): string | null {
  return value;
}

/** JSON with the keys of each object in one order: the same plan from the form and from a tool is no change. */
function sorted(value: unknown): string | null {
  if (value === null) return null;
  return JSON.stringify(value, (_key, part: unknown) =>
    typeof part === 'object' && part !== null && !Array.isArray(part)
      ? Object.fromEntries(Object.entries(part).sort(([a], [b]) => (a < b ? -1 : 1)))
      : part,
  );
}

/** What a look alone changes: no list on the screen has to be read again for it. */
const QUIET: ReadonlySet<Patched> = new Set(['seen', 'checkedAt', 'nextAt']);
/** What the app keeps about the job. All else is the job as the user sees it, and a change of it moves `updatedAt`. */
const KEPT: ReadonlySet<Patched> = new Set([...QUIET, 'changedAt', 'fails', 'problem', 'answers']);
/** What a run does and when: with one of them changed, the end of a run says nothing about the job as it is now. */
const WORK: ReadonlySet<Patched> = new Set([
  'kind',
  'task',
  'tellWhen',
  'stopWhen',
  'reads',
  'plan',
  'target',
  'state',
]);

interface JobData {
  n: number;
  kind: JobRow['kind'];
  title: string;
  task: string;
  tell_when: string;
  stop_when: string;
  reads: JobRow['reads'];
  delivery: JobRow['delivery'];
  plan: string;
  target: string | null;
  at_night: number;
  state: JobRow['state'];
  by: JobRow['by'];
  quote: string | null;
  session_id: string | null;
  created_at: number;
  updated_at: number;
  version: number;
  next_at: number | null;
  paused_until: number | null;
  proposal: string | null;
  answers: string;
  addresses: string;
  fails: number;
  problem: string | null;
  seen: string | null;
  checked_at: number | null;
  changed_at: number | null;
  was_on: number;
}

const JOB = `SELECT n, kind, title, task, tell_when, stop_when, reads, delivery, plan, target, at_night, state, by, quote,
  session_id, created_at, updated_at, version, next_at, paused_until, proposal, answers, addresses, fails, problem, seen,
  checked_at, changed_at, was_on FROM jobs`;

function toJob(row: JobData): JobRow {
  return {
    id: idOf('j', row.n),
    kind: row.kind,
    title: row.title,
    task: row.task,
    tellWhen: row.tell_when,
    stopWhen: row.stop_when,
    reads: row.reads,
    delivery: row.delivery,
    plan: parsed(row.plan),
    target: row.target === null ? null : parsed(row.target),
    atNight: row.at_night === 1,
    state: row.state,
    by: row.by,
    quote: row.quote,
    sessionId: row.session_id,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
    nextAt: row.next_at,
    pausedUntil: row.paused_until,
    proposal: row.proposal === null ? null : parsed(row.proposal),
    answers: parsed(row.answers),
    addresses: parsed(row.addresses),
    fails: row.fails,
    problem: row.problem,
    seen: row.seen,
    checkedAt: row.checked_at,
    changedAt: row.changed_at,
    neverOn: row.state === 'ended' && row.by === 'agent' && row.was_on === 0,
  };
}

/** The number of a job that was not deleted; null when there is none. */
export function liveJob(db: Database, id: string | null): number | null {
  return db.one<{ n: number }>('SELECT n FROM jobs WHERE n = ? AND deleted_at IS NULL', numberOf('j', id))?.n ?? null;
}

/** What the columns become, without the values that they have already. */
function differences(row: JobData, patch: JobPatch): Map<Patched, [string, SQLInputValue]> {
  const changed = new Map<Patched, [string, SQLInputValue]>();
  for (const field of Object.keys(COLUMNS) as Patched[]) {
    if (patch[field] === undefined) continue;
    const [column, encode] = COLUMNS[field] as [string, (value: unknown) => SQLInputValue];
    const value = encode(patch[field]);
    if (value !== (row as unknown as Record<string, SQLInputValue>)[column]) changed.set(field, [column, value]);
  }
  return changed;
}

/** Its runs get the web with this change. */
function hasWebNow(row: JobData, patch: JobPatch): boolean {
  return patch.reads === 'web' && row.reads !== 'web';
}

/** What follows from a change: a job that goes on has no end of its pause, and a new target was never looked at. */
function whole(row: JobData, patch: JobPatch): JobPatch {
  const full = { ...patch };
  if (patch.state !== undefined && patch.state !== 'paused') full.pausedUntil = null;
  if (patch.target !== undefined && sorted(patch.target) !== row.target) {
    full.seen ??= null;
    full.checkedAt ??= null;
    full.changedAt ??= null;
  }
  // The questions it asked can hold words of the notes.
  if (hasWebNow(row, patch)) full.answers = [];
  return full;
}

export function jobStore(db: Database): JobStore {
  const row = (n: number): JobData | null => db.one<JobData>(`${JOB} WHERE n = ? AND deleted_at IS NULL`, n);
  const wire = (n: number): JobRow => toJob(row(n)!);
  /** A message says whether its job is over or gone. */
  const hasMessages = (n: number): boolean => db.one('SELECT 1 FROM messages WHERE job = ? LIMIT 1', n) !== null;

  function patch(before: JobData, input: JobPatch): void {
    const changed = differences(before, whole(before, input));
    if (changed.size === 0) return;
    const set = [...changed.values()].map(([column]) => `${column} = ?`);
    const values = [...changed.values()].map(([, value]) => value);
    // The next time of a draft stands on its card, which the user says yes to.
    const isOnCard = before.state === 'draft';
    const isIn = (kept: ReadonlySet<Patched>, field: Patched): boolean =>
      kept.has(field) && !(isOnCard && field === 'nextAt');
    const fields = [...changed.keys()];
    if (fields.some((field) => WORK.has(field))) set.push('version = version + 1');
    if (fields.some((field) => !isIn(KEPT, field))) {
      // A client sends the `updatedAt` it saw, so two changes never share one, also when the clock went back.
      set.push('updated_at = ?');
      values.push(Math.max(db.now(), before.updated_at + 1));
    }
    if (changed.has('state')) {
      set.push('ended_at = ?');
      values.push(input.state === 'ended' ? db.now() : null);
      if (input.state === 'on') set.push('was_on = 1');
      if (input.state === 'ended' || before.state === 'ended') db.moves('messages');
    }
    if (hasWebNow(before, input)) {
      set.push('web_after = (SELECT coalesce(max(runs.n), 0) FROM runs WHERE runs.job = jobs.n)');
    }
    db.run(`UPDATE jobs SET ${set.join(', ')} WHERE n = ?`, ...values, before.n);
    if (fields.some((field) => !isIn(QUIET, field))) db.moves('jobs');
  }

  return {
    addJob(job) {
      return db.write(() => {
        const now = db.now();
        const fields: NewJob & { addresses: string[] } = { ...job, addresses: job.addresses ?? [] };
        const given = (Object.keys(COLUMNS) as Patched[]).filter(
          (field) => fields[field as keyof NewJob] !== undefined,
        );
        const columns = given.map((field) => COLUMNS[field][0]);
        const values = given.map((field) =>
          (COLUMNS[field][1] as (value: unknown) => SQLInputValue)(fields[field as keyof NewJob]),
        );
        const n = db.insert(
          `INSERT INTO jobs (${columns.join(', ')}, by, session_id, created_at, updated_at, ended_at, was_on)
            VALUES (${columns.map(() => '?').join(', ')}, ?, ?, ?, ?, ?, ?)`,
          ...values,
          job.by,
          job.sessionId,
          now,
          now,
          job.state === 'ended' ? now : null,
          flag(job.state !== 'draft'),
        );
        db.moves('jobs');
        return wire(n);
      });
    },

    job(id) {
      const found = row(numberOf('j', id));
      return found === null ? null : toJob(found);
    },

    jobs(options = {}) {
      return db
        .all<JobData>(
          `${JOB} WHERE deleted_at IS NULL
            AND (?1 IS NULL OR kind IN (SELECT value FROM json_each(?1)))
            AND (?2 IS NULL OR state IN (SELECT value FROM json_each(?2))) ORDER BY n`,
          options.kinds === undefined ? null : json(options.kinds),
          options.states === undefined ? null : json(options.states),
        )
        .map(toJob);
    },

    endedJobs(limit, before) {
      const ended = `${JOB} WHERE state = 'ended' AND deleted_at IS NULL`;
      const order = 'ORDER BY ended_at DESC, n DESC LIMIT ?';
      const found =
        before === undefined
          ? db.all<JobData>(`${ended} ${order}`, rows(limit))
          : db.all<JobData>(
              `${ended} AND (ended_at, n) < (SELECT ended_at, n FROM jobs WHERE n = ?) ${order}`,
              numberOf('j', before),
              rows(limit),
            );
      return found.map(toJob);
    },

    patchJob(id, input) {
      return db.write(() => {
        const before = row(numberOf('j', id));
        if (before === null) return null;
        patch(before, input);
        return wire(before.n);
      });
    },

    deleteJob(id) {
      return db.write(() => {
        const n = liveJob(db, id);
        if (n === null) return false;
        const now = db.now();
        db.run('UPDATE jobs SET deleted_at = ? WHERE n = ?', now, n);
        // The result of a run whose job is gone writes nothing, so its end is written here.
        db.run(
          `UPDATE runs SET state = 'cancelled', result = 'cancelled', why = 'You deleted it.', ended_at = ?
            WHERE job = ? AND ended_at IS NULL`,
          now,
          n,
        );
        // Its looks leave the Activity page with it.
        db.moves('jobs', 'activity');
        if (hasMessages(n)) db.moves('messages');
        return true;
      });
    },

    restoreJob(id) {
      return db.write(() => {
        const n = numberOf('j', id);
        if (db.run('UPDATE jobs SET deleted_at = NULL WHERE n = ?', n) === 0) return null;
        db.moves('jobs', 'activity');
        if (hasMessages(n)) db.moves('messages');
        return wire(n);
      });
    },

    dueJobs(now) {
      return db
        .all<JobData>(`${JOB} WHERE state = 'on' AND deleted_at IS NULL AND next_at <= ? ORDER BY next_at, n`, now)
        .map(toJob);
    },

    noteLook(jobId, look) {
      db.write(() => {
        // A look that worked ends the row of failures.
        const found = db.run(
          `UPDATE jobs SET seen = ?, checked_at = ?, next_at = ?, fails = 0 WHERE n = ? AND deleted_at IS NULL`,
          look.seen,
          ms(look.at),
          ms(look.nextAt),
          numberOf('j', jobId),
        );
        if (found === 0) return;
        db.run(
          `INSERT INTO looks (job, day, count, last_at) VALUES (?, ?, 1, ?)
            ON CONFLICT (job, day) DO UPDATE SET count = count + 1, last_at = excluded.last_at`,
          numberOf('j', jobId),
          look.day,
          ms(look.at),
        );
      });
    },

    looksOf(jobId, day) {
      // Each run of a monitor began with its own look: one that saw a change, that failed or that the user asked for.
      return db.one<{ count: number }>(
        `SELECT (SELECT coalesce(sum(count), 0) FROM looks WHERE job = ?1 AND day = ?2)
          + (SELECT count(*) FROM runs WHERE job = ?1 AND day = ?2) AS count`,
        numberOf('j', jobId),
        day,
      )!.count;
    },
  };
}
