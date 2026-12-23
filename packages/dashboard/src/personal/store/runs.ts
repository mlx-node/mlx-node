/** Each background run, from its claim to its end. */

import type { PersonalStore } from '../ports.js';
import type { PersonalRun, RunResult, RunTick } from '../types.js';
import { type Database, idOf, json, ms, numberOf, parsed, rows } from './database.js';
import { type JobStore, liveJob } from './jobs.js';
import type { MessageStore } from './messages.js';
import { leaveSession } from './thread.js';

export type RunStore = Pick<
  PersonalStore,
  | 'claimRun'
  | 'replaceInput'
  | 'runInput'
  | 'startRun'
  | 'requeueRun'
  | 'finishRun'
  | 'run'
  | 'runOutput'
  | 'hasJobChanged'
  | 'openRuns'
  | 'runsOf'
  | 'countRuns'
  | 'mayRepeatRun'
  | 'ticks'
>;

export interface RunData {
  n: number;
  job: number | null;
  kind: PersonalRun['kind'];
  title: string;
  cause: PersonalRun['cause'];
  state: PersonalRun['state'];
  created_at: number;
  started_at: number | null;
  ended_at: number | null;
  result: RunResult | null;
  why: string;
  message: number | null;
  session_id: string | null;
  model: string | null;
  tokens: number | null;
  sources: string;
}

interface TickData {
  n: number;
  day: string;
  created_at: number;
  result: RunResult | null;
}

export const RUN = `SELECT n, job, kind, title, cause, state, created_at, started_at, ended_at, result, why,
  (SELECT min(messages.n) FROM messages WHERE messages.run = runs.n) AS message,
  session_id, model, tokens, sources FROM runs`;

export function toRun(row: RunData): PersonalRun {
  return {
    id: idOf('r', row.n),
    jobId: idOf('j', row.job),
    kind: row.kind,
    title: row.title,
    cause: row.cause,
    state: row.state,
    createdAt: row.created_at,
    startedAt: row.started_at,
    endedAt: row.ended_at,
    result: row.result,
    why: row.why,
    messageId: idOf('m', row.message),
    sessionId: row.session_id,
    model: row.model,
    tokens: row.tokens,
    sources: parsed(row.sources),
  };
}

const MAX_TICKS = 14;
/** One day of a monitor is one tick: what weighs most is its colour. */
const WEIGHT: readonly RunResult[] = ['told', 'failed', 'brief', 'missed', 'cancelled', 'quiet'];
/** Enough runs for the days of the ticks: a monitor starts at most 6 a day, and the user a few more. */
const TICK_RUNS = MAX_TICKS * 10;

export function runStore(
  db: Database,
  jobs: Pick<JobStore, 'patchJob'>,
  messages: Pick<MessageStore, 'addMessage' | 'message' | 'addBriefItems'>,
): RunStore {
  const wire = (n: number): PersonalRun => toRun(db.one<RunData>(`${RUN} WHERE n = ?`, n)!);

  /** A run that has not ended, with the version of the job it was claimed for. */
  function openRun(id: string): { n: number; job: number | null; job_version: number | null; state: string } | null {
    return db.one('SELECT n, job, job_version, state FROM runs WHERE n = ? AND ended_at IS NULL', numberOf('r', id));
  }

  const versionOf = (job: number): number =>
    db.one<{ version: number }>('SELECT version FROM jobs WHERE n = ?', job)!.version;

  /** The claim's own change of the job is no change after the claim. */
  function takeVersion(run: number, job: number): void {
    db.run('UPDATE runs SET job_version = ? WHERE n = ?', versionOf(job), run);
  }

  function isAsClaimed(run: { job: number; job_version: number | null }): boolean {
    return versionOf(run.job) === run.job_version;
  }

  function end(
    n: number,
    how: { at: number; state: PersonalRun['state']; result: RunResult; why: string } & Partial<{
      sources: string;
      tokens: number | null;
      output: string | null;
    }>,
  ): void {
    db.run(
      `UPDATE runs SET state = ?, result = ?, why = ?, ended_at = ?, sources = coalesce(?, sources), tokens = ?, output = ?,
        input = NULL, input_sources = '[]' WHERE n = ?`,
      how.state,
      how.result,
      how.why,
      ms(how.at),
      how.sources ?? null,
      how.tokens ?? null,
      how.output ?? null,
      n,
    );
    db.moves('activity');
  }

  /** One tick for each day that had a look or a run. */
  function dayTicks(jobId: string, runs: readonly TickData[]): RunTick[] {
    const looks = db.all<{ day: string; last_at: number }>(
      'SELECT day, last_at FROM looks WHERE job = ? ORDER BY day DESC LIMIT ?',
      numberOf('j', jobId),
      MAX_TICKS,
    );
    const days = new Map<string, { at: number; results: Array<RunResult | null> }>();
    for (const { day, last_at } of looks) days.set(day, { at: last_at, results: ['quiet'] });
    for (const run of runs) {
      const known = days.get(run.day);
      if (known === undefined) days.set(run.day, { at: run.created_at, results: [run.result] });
      else {
        known.at = Math.max(known.at, run.created_at);
        known.results.push(run.result);
      }
    }
    return [...days]
      .sort(([a], [b]) => (a < b ? -1 : 1))
      .slice(-MAX_TICKS)
      .map(([day, { at, results }]) => ({ id: `${jobId}:${day}`, at, result: heaviest(results) }));
  }

  return {
    claimRun(run, jobPatch) {
      return db.write(() => {
        const job = run.jobId === null ? null : liveJob(db, run.jobId);
        if (run.jobId !== null && job === null) return null;
        const claimed = db.run(
          `INSERT INTO runs (owner, slot, job, kind, title, cause, state, day, created_at, input, input_sources)
            VALUES (?, ?, ?, ?, ?, ?, 'waiting', ?, ?, ?, ?) ON CONFLICT (owner, slot) DO NOTHING`,
          run.jobId ?? run.kind,
          run.slot,
          job,
          run.kind,
          run.title,
          run.cause,
          db.dayOf(run.at),
          ms(run.at),
          run.input,
          json(run.sources),
        );
        // Also for a slot that is used: its job would be due again at each tick of the clock.
        if (run.jobId !== null && jobPatch !== undefined) jobs.patchJob(run.jobId, jobPatch);
        if (claimed === 0) return null;
        const { n } = db.one<{ n: number }>(
          'SELECT n FROM runs WHERE owner = ? AND slot = ?',
          run.jobId ?? run.kind,
          run.slot,
        )!;
        if (job !== null) {
          takeVersion(n, job);
          db.moves('jobs');
        }
        return wire(n);
      });
    },

    replaceInput(runId, input, sources, jobPatch) {
      db.write(() => {
        const run = openRun(runId);
        if (run === null || run.state !== 'waiting') return;
        db.run('UPDATE runs SET input = ?, input_sources = ? WHERE n = ?', input, json(sources), run.n);
        if (run.job === null) return;
        if (jobPatch !== undefined) jobs.patchJob(idOf('j', run.job), jobPatch);
        takeVersion(run.n, run.job);
      });
    },

    runInput(id) {
      const row = db.one<{ input: string | null; input_sources: string; slot: string }>(
        'SELECT input, input_sources, slot FROM runs WHERE n = ?',
        numberOf('r', id),
      );
      return row === null ? null : { input: row.input, sources: parsed(row.input_sources), slot: row.slot };
    },

    startRun(id, { at, sessionId, model }) {
      db.write(() => {
        const run = openRun(id);
        if (run === null) return;
        db.run(
          `UPDATE runs SET state = 'running', started_at = coalesce(started_at, ?),
            session_id = coalesce(?, session_id), model = coalesce(?, model) WHERE n = ?`,
          ms(at),
          sessionId,
          model,
          run.n,
        );
        if (run.job !== null) db.moves('jobs');
      });
    },

    requeueRun(id, cut) {
      return db.write(() => {
        const run = openRun(id);
        if (run === null) return null;
        if (run.state === 'waiting') return wire(run.n);
        if (run.job !== null) db.moves('jobs');
        const { session_id, cuts } = db.one<{ session_id: string | null; cuts: number }>(
          'SELECT session_id, cuts FROM runs WHERE n = ?',
          run.n,
        )!;
        if (cut && cuts > 0) {
          const why = 'Portato closed two times while it ran.';
          end(run.n, { at: db.now(), state: 'failed', result: 'failed', why });
          return null;
        }
        // The next try has a session of its own.
        leaveSession(db, session_id);
        db.run(
          `UPDATE runs SET state = 'waiting', started_at = NULL, session_id = NULL, model = NULL, cuts = cuts + ? WHERE n = ?`,
          cut ? 1 : 0,
          run.n,
        );
        return wire(run.n);
      });
    },

    finishRun(id, how, also = {}) {
      return db.write(() => {
        const run = openRun(id);
        const owner = db.one<{ owner: string }>('SELECT owner FROM runs WHERE n = ?', numberOf('r', id))?.owner;
        // Deleting a job ends its runs, so a run that is open and has lost its job is one that nobody waits for.
        if (run === null || (run.job === null && numberOf('j', owner ?? null) !== 0)) return null;
        const sources = how.sources === undefined ? undefined : json(how.sources);
        end(run.n, { ...how, sources });
        const message = also.message === undefined ? null : messages.addMessage({ ...also.message, runId: id }, how.at);
        if (also.brief !== undefined) {
          messages.addBriefItems(also.brief.map((item) => ({ ...item, at: how.at, runId: id })));
        }
        if (run.job !== null) {
          db.moves('jobs');
          if (also.job !== undefined && isAsClaimed({ ...run, job: run.job })) {
            jobs.patchJob(idOf('j', run.job), also.job);
          }
        }
        // Read again: it says whether its job has ended.
        return { run: wire(run.n), message: message === null ? null : messages.message(message.id) };
      });
    },

    run(id) {
      const row = db.one<RunData>(`${RUN} WHERE n = ?`, numberOf('r', id));
      return row === null ? null : toRun(row);
    },

    runOutput(id) {
      return (
        db.one<{ output: string | null }>('SELECT output FROM runs WHERE n = ?', numberOf('r', id))?.output ?? null
      );
    },

    hasJobChanged(id) {
      const run = db.one<{ job: number | null; job_version: number | null }>(
        'SELECT job, job_version FROM runs WHERE n = ?',
        numberOf('r', id),
      );
      return run !== null && run.job !== null && !isAsClaimed({ ...run, job: run.job });
    },

    openRuns() {
      return db.all<RunData>(`${RUN} WHERE ended_at IS NULL ORDER BY n`).map(toRun);
    },

    runsOf(jobId, limit) {
      return db
        .all<RunData>(`${RUN} WHERE job = ? ORDER BY n DESC LIMIT ?`, numberOf('j', jobId), rows(limit))
        .map(toRun);
    },

    mayRepeatRun(id) {
      const found = db.one(
        `SELECT 1 FROM runs JOIN jobs ON jobs.n = runs.job
          WHERE runs.n = ? AND (jobs.reads <> 'web' OR runs.n > jobs.web_after)`,
        numberOf('r', id),
      );
      return found !== null;
    },

    countRuns({ since, jobId, kinds }) {
      // What the user started by hand counts against no limit.
      return db.one<{ count: number }>(
        `SELECT count(*) AS count FROM runs WHERE started_at >= ?1 AND cause <> 'person'
          AND (?2 IS NULL OR job = ?2) AND (?3 IS NULL OR kind IN (SELECT value FROM json_each(?3)))`,
        since,
        jobId === undefined ? null : numberOf('j', jobId),
        kinds === undefined ? null : json(kinds),
      )!.count;
    },

    ticks(jobId) {
      const n = numberOf('j', jobId);
      const kind = db.one<{ kind: string }>('SELECT kind FROM jobs WHERE n = ?', n)?.kind;
      const runs = db.all<TickData>(
        'SELECT n, day, created_at, result FROM runs WHERE job = ? ORDER BY n DESC LIMIT ?',
        n,
        kind === 'monitor' ? TICK_RUNS : MAX_TICKS,
      );
      if (kind === 'monitor') return dayTicks(jobId, runs);
      return runs.reverse().map((run) => ({ id: idOf('r', run.n), at: run.created_at, result: run.result }));
    },
  };
}

/** Null only while the day has nothing that weighs more than a look and a run is open. */
function heaviest(results: ReadonlyArray<RunResult | null>): RunResult | null {
  const best = WEIGHT.find((result) => results.includes(result)) ?? null;
  return results.includes(null) && (best === 'quiet' || best === null) ? null : best;
}
