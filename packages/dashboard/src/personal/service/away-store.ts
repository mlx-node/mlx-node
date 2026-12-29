/**
 * The store as the agent of the thread reads it while the engine is on another computer and the notes stay on this one.
 * It still says what happened and when, but it has no words of a note, and none of a run that could read the notes or
 * an account of the user.
 */

import { isMarked, isSealedMessage } from '../marks.js';
import type { MessageRow, PersonalStore } from '../ports.js';
import type { ActivityItem, PersonalRun } from '../types.js';

const STAYS =
  "Its words can hold the user's notes, so they stay on the user's computer while another computer does the work.";

export function withoutNotes(store: PersonalStore): PersonalStore {
  /**
   * The brief reads the notes, and so does a job that may. What a job that is gone could read, nobody knows, and a
   * routine or a task that reads nothing now could read them before.
   */
  const readsNotes = (jobId: string | null): boolean => {
    const job = jobId === null ? null : store.job(jobId);
    if (job === null || (job.reads !== 'web' && job.reads !== 'nothing')) return true;
    return job.reads === 'nothing' && (job.kind === 'routine' || job.kind === 'task');
  };
  const isOpenRun = (run: PersonalRun): boolean =>
    !readsNotes(run.jobId) && store.mayRepeatRun(run.id) && !isMarked(store, 'runs.sealed', run.id);
  const isOpenMessage = (row: MessageRow): boolean =>
    row.kind === 'hello' ||
    row.kind === 'reminder' ||
    (!readsNotes(row.jobId) && store.mayRepeat(row.id) && !isSealedMessage(store, row));

  const message = (row: MessageRow): MessageRow => {
    if (isOpenMessage(row)) return row;
    const none = { report: null, hasReport: false, points: [], question: null, actBy: null, sources: [], reply: null };
    return { ...row, ...none, title: row.kind, text: STAYS };
  };
  const run = (row: PersonalRun): PersonalRun => (isOpenRun(row) ? row : { ...row, why: '', sources: [] });
  const item = (row: ActivityItem): ActivityItem => {
    if (row.change !== null) return { ...row, detail: '', change: { ...row.change, text: '', before: null } };
    return row.run === null ? row : { ...row, detail: '', run: run(row.run) };
  };
  const own: Partial<PersonalStore> = {
    message: (id) => mapped(store.message(id), message),
    messages: (options) => store.messages(options).map(message),
    run: (id) => mapped(store.run(id), run),
    runsOf: (jobId, limit) => store.runsOf(jobId, limit).map(run),
    runOutput: (id) => mapped(store.run(id), (row) => (isOpenRun(row) ? store.runOutput(id) : null)),
    activity: (options) => store.activity(options).map(item),
  };
  return Object.assign(Object.create(store) as PersonalStore, own);
}

function mapped<T, To>(row: T | null, map: (row: T) => To | null): To | null {
  return row === null ? null : map(row);
}
