/** What Personal told the user without being asked, and the lines kept for the next brief. */

import type { SQLInputValue } from 'node:sqlite';

import type { BriefItem, MessageRow, PersonalStore } from '../ports.js';
import { type Database, flag, idOf, json, ms, numberOf, parsed, rows } from './database.js';
import { liveJob } from './jobs.js';

export type MessageStore = Pick<
  PersonalStore,
  | 'addMessage'
  | 'message'
  | 'mayRepeat'
  | 'messages'
  | 'readMessages'
  | 'answerMessage'
  | 'returnMessages'
  | 'dueNotices'
  | 'notified'
  | 'countNotified'
  | 'unread'
  | 'addBriefItems'
  | 'briefItems'
  | 'dropBriefItems'
>;

interface MessageData {
  n: number;
  kind: MessageRow['kind'];
  title: string;
  text: string;
  report: string | null;
  has_report: number;
  points: string;
  question: string | null;
  act_by: number | null;
  sources: string;
  job: number | null;
  run: number | null;
  at: number;
  state: MessageRow['state'];
  later_until: number | null;
  reply: string | null;
  read_at: number | null;
  silent: number;
  counts: number;
  notify_at: number | null;
  notified_at: number | null;
  job_ended: number;
  job_gone: number;
}

interface BriefData {
  id: number;
  at: number;
  text: string;
  act_by: number | null;
  sources: string;
  job: number | null;
  run: number | null;
}

/** The run of the message ended its job by the condition, and the job is over still. */
const JOB_ENDED = `EXISTS (SELECT 1 FROM jobs JOIN runs ON runs.job = jobs.n
  WHERE runs.n = messages.run AND jobs.state = 'ended' AND jobs.stop_when <> '' AND jobs.deleted_at IS NULL
    AND CASE WHEN json_valid(runs.output) THEN json_extract(runs.output, '$.stop') END)`;
/** The user deleted its job. After a day the job's row goes, and the message has no job any more. */
const JOB_GONE = 'EXISTS (SELECT 1 FROM jobs WHERE jobs.n = messages.job AND jobs.deleted_at IS NOT NULL)';

const fields = (report: string): string =>
  `SELECT n, kind, title, text, ${report} AS report, report IS NOT NULL AS has_report, points, question, act_by, sources,
    job, run, at, state, later_until, reply, read_at, silent, counts, notify_at, notified_at, ${JOB_ENDED} AS job_ended,
    ${JOB_GONE} AS job_gone FROM messages`;
const WHOLE = fields('report');
/** A list has no reports: one can be 12,000 characters. */
const LISTED = fields('NULL');

/** Nobody has seen it, and it is not over. Only such a message may still notify. */
const NEW = `state = 'open' AND read_at IS NULL`;

const HOUR_MS = 3_600_000;

function toMessage(row: MessageData): MessageRow {
  const mayNotify = row.notified_at === null && row.state === 'open' && row.read_at === null;
  return {
    id: idOf('m', row.n),
    kind: row.kind,
    title: row.title,
    text: row.text,
    report: row.report,
    hasReport: row.has_report === 1,
    points: parsed(row.points),
    question: row.question,
    actBy: row.act_by,
    sources: parsed(row.sources),
    jobId: idOf('j', row.job),
    runId: idOf('r', row.run),
    at: row.at,
    state: row.state,
    laterUntil: row.later_until,
    reply: row.reply,
    read: row.read_at !== null,
    notifyAt: mayNotify ? row.notify_at : null,
    silent: row.silent === 1,
    jobEnded: row.job_ended === 1,
    jobGone: row.job_gone === 1,
    counts: row.counts === 1,
    notifiedAt: row.notified_at,
  };
}

export function messageStore(db: Database): MessageStore {
  const one = (id: string): MessageRow | null => {
    const row = db.one<MessageData>(`${WHOLE} WHERE n = ?`, numberOf('m', id));
    return row === null ? null : toMessage(row);
  };

  /** What the user has not dealt with is over when something newer of the same kind takes its place. */
  function close(where: string, value: SQLInputValue): void {
    db.run(`UPDATE messages SET state = 'done', later_until = NULL WHERE state <> 'done' AND ${where} = ?`, value);
  }

  /** A `later` message is back: at the end of the thread, unread, and with a notification that passes the limit. */
  function bringBack(n: number, now: number): void {
    db.run(
      `UPDATE messages SET state = 'open', later_until = NULL, at = ?1, read_at = NULL, silent = 0, counts = 0,
        notify_at = ?1, notified_at = NULL WHERE n = ?2`,
      now,
      n,
    );
    db.moves('messages');
  }

  function finish(id: string, at: number, reply: string | null): void {
    const changed = db.run(
      `UPDATE messages SET state = 'done', later_until = NULL, read_at = coalesce(read_at, ?1), reply = coalesce(?2, reply)
        WHERE n = ?3 AND (state <> 'done' OR read_at IS NULL OR (?2 IS NOT NULL AND reply IS NOT ?2))`,
      ms(at),
      reply,
      numberOf('m', id),
    );
    if (changed > 0) db.moves('messages');
  }

  /** "Less of this": a routine or a monitor tells in the brief from now on. */
  function toTheBrief(jobId: string | null): void {
    const changed = db.run(
      `UPDATE jobs SET delivery = 'brief', updated_at = max(?, updated_at + 1)
        WHERE n = ? AND kind IN ('routine', 'monitor') AND delivery <> 'brief' AND deleted_at IS NULL`,
      db.now(),
      numberOf('j', jobId),
    );
    if (changed > 0) db.moves('jobs');
  }

  return {
    addMessage(message, at) {
      return db.write(() => {
        const job = liveJob(db, message.jobId);
        if (job !== null) close('job', job);
        if (message.kind === 'brief') close('kind', 'brief');
        const n = db.insert(
          `INSERT INTO messages (kind, title, text, report, points, question, act_by, sources, job, run, made_at, at,
            silent, counts, notify_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, (SELECT n FROM runs WHERE n = ?), ?, ?, ?, ?, ?)`,
          message.kind,
          message.title,
          message.text,
          message.report,
          json(message.points),
          message.question,
          ms(message.actBy),
          json(message.sources),
          job,
          numberOf('r', message.runId),
          ms(at),
          ms(at),
          flag(message.notifyAt === null),
          flag(message.counts),
          ms(message.notifyAt),
        );
        db.moves('messages');
        return one(idOf('m', n))!;
      });
    },

    message: one,

    mayRepeat(messageId) {
      const found = db.one(
        `SELECT 1 FROM messages JOIN jobs ON jobs.n = messages.job
          WHERE messages.n = ? AND (jobs.reads <> 'web' OR messages.run > jobs.web_after)`,
        numberOf('m', messageId),
      );
      return found !== null;
    },

    messages({ limit, before, since, until, open, later }) {
      const place = before === undefined ? 'n > ?' : '(at, n) < (SELECT at, n FROM messages WHERE n = ?)';
      const state = open === true ? `AND state = 'open'` : later === true ? `AND state = 'later'` : '';
      return db
        .all<MessageData>(
          `${LISTED} WHERE ${place} AND at >= ? AND at < ? ${state} ORDER BY at DESC, n DESC LIMIT ?`,
          before === undefined ? 0 : numberOf('m', before),
          since ?? 0,
          until ?? Number.MAX_SAFE_INTEGER,
          rows(limit),
        )
        .map(toMessage);
    },

    readMessages(ids, at) {
      db.write(() => {
        for (const id of ids) {
          const changed = db.run(
            'UPDATE messages SET read_at = ? WHERE n = ? AND read_at IS NULL',
            ms(at),
            numberOf('m', id),
          );
          if (changed > 0) db.moves('messages');
        }
      });
    },

    answerMessage(id, answer, at, more = {}) {
      return db.write(() => {
        const message = one(id);
        if (message === null) return null;
        if (answer !== 'later') {
          finish(id, at, more.reply ?? null);
          if (answer === 'quieter') toTheBrief(message.jobId);
          return one(id);
        }
        if (message.state === 'done') return message;
        const until = more.until ?? at + HOUR_MS;
        if (until <= at) bringBack(numberOf('m', id), ms(at));
        else if (message.state !== 'later' || message.laterUntil !== ms(until)) {
          db.run(
            `UPDATE messages SET state = 'later', later_until = ?, read_at = coalesce(read_at, ?) WHERE n = ?`,
            ms(until),
            ms(at),
            numberOf('m', id),
          );
          db.moves('messages');
        }
        return one(id);
      });
    },

    returnMessages(now) {
      return db.write(() => {
        const due = db.all<{ n: number }>(
          `SELECT n FROM messages WHERE state = 'later' AND later_until <= ? ORDER BY later_until, n`,
          now,
        );
        for (const { n } of due) bringBack(n, ms(now));
        return due.map(({ n }) => toMessage(db.one<MessageData>(`${LISTED} WHERE n = ?`, n)!));
      });
    },

    dueNotices(now) {
      return db
        .all<MessageData>(`${LISTED} WHERE ${NEW} AND notified_at IS NULL AND notify_at <= ? ORDER BY at, n`, now)
        .map(toMessage);
    },

    notified(ids, at, joined = false) {
      db.write(() => {
        let counted = 0;
        for (const id of ids) {
          const n = numberOf('m', id);
          // A client shows "comes at 07:30" only for a message that had to wait.
          if (db.one('SELECT 1 FROM messages WHERE n = ? AND notified_at IS NULL AND notify_at > at', n) !== null) {
            db.moves('messages');
          }
          if (!joined || counted === 0) {
            counted += db.run(
              'UPDATE messages SET counted_at = ? WHERE n = ? AND notified_at IS NULL AND counts = 1',
              ms(at),
              n,
            );
          }
          db.run('UPDATE messages SET notified_at = ? WHERE n = ? AND notified_at IS NULL', ms(at), n);
        }
      });
    },

    countNotified(since) {
      return db.one<{ count: number }>('SELECT count(*) AS count FROM messages WHERE counted_at >= ?', since)!.count;
    },

    unread(limit) {
      return db
        .all<{ n: number }>(`SELECT n FROM messages WHERE ${NEW} ORDER BY at DESC, n DESC LIMIT ?`, rows(limit))
        .map(({ n }) => idOf('m', n));
    },

    addBriefItems(items) {
      db.write(() => {
        for (const item of items) {
          db.insert(
            `INSERT INTO brief_items (at, text, act_by, sources, job, run)
              VALUES (?, ?, ?, ?, ?, (SELECT n FROM runs WHERE n = ?))`,
            ms(item.at),
            item.text,
            ms(item.actBy),
            json(item.sources),
            liveJob(db, item.jobId),
            numberOf('r', item.runId ?? null),
          );
        }
      });
    },

    briefItems() {
      return db
        .all<BriefData>('SELECT id, at, text, act_by, sources, job, run FROM brief_items ORDER BY id')
        .map((row): BriefItem => ({
          id: row.id,
          at: row.at,
          text: row.text,
          actBy: row.act_by,
          sources: parsed(row.sources),
          jobId: idOf('j', row.job),
          runId: idOf('r', row.run),
        }));
    },

    dropBriefItems(ids) {
      db.write(() => {
        for (const id of ids) db.run('DELETE FROM brief_items WHERE id = ?', id);
      });
    },
  };
}
