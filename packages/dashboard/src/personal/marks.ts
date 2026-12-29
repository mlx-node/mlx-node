/**
 * Lists of ids that the store keeps beside its rows: the sessions with text of somebody else, and all that holds text of
 * the user's accounts (their mail, their messages, private repositories). An id stays when its row is gone, because a
 * message or an answer can still quote it. A message is kept longer than its run and its job: before one of them is
 * deleted, `store/keep.ts` gives the message a mark of its own.
 */

import type { MessageRow, PersonalStore } from './ports.js';

type Values = Pick<PersonalStore, 'meta' | 'setMeta'>;

/** How many ids each list keeps. */
const LISTS = {
  /** Sessions with text of somebody else. */
  'thread.read': 1_000,
  /** Sessions with text of the user's accounts. */
  'thread.sealed': 1_000,
  /** Jobs whose words the agent wrote in such a session. */
  'jobs.sealed': 2_000,
  /** Runs that read an account, or got words of one. */
  'runs.sealed': 10_000,
  /** Messages with such words whose run or job does not say so, or is gone. A year of them has to fit. */
  'messages.sealed': 20_000,
} as const;

export type MarkList = keyof typeof LISTS;

/** The newest last. */
export function marked(store: Values, list: MarkList): string[] {
  return JSON.parse(store.meta(list) ?? '[]') as string[];
}

export function isMarked(store: Values, list: MarkList, id: string | null): boolean {
  return id !== null && marked(store, list).includes(id);
}

/** Throws when the store does not take it: what the mark is for must not go on then. */
export function mark(store: Values, list: MarkList, ...ids: string[]): void {
  const old = marked(store, list);
  const all = new Set([...old, ...ids]);
  if (all.size > old.length) store.setMeta(list, JSON.stringify([...all].slice(-LISTS[list])));
}

/** The words of the job can hold text of an account. Also true for one that is gone. */
export function isSealedJob(store: Values & Pick<PersonalStore, 'job'>, id: string | null): boolean {
  if (id === null || !isMarked(store, 'jobs.sealed', id)) return false;
  const job = store.job(id);
  // The user read the words on the card and let them go to the web.
  const isAccepted = job?.reads === 'web' && job.state !== 'draft' && !job.neverOn && job.proposal === null;
  return !isAccepted;
}

/** What a job says of itself: its words, and the words of a failed run in its problem. */
export function hasSealedWords(store: PersonalStore, id: string | null): boolean {
  if (id === null) return false;
  if (isSealedJob(store, id)) return true;
  return (store.job(id)?.problem ?? null) !== null && hadSealedRun(store, id);
}

/** One of its last runs had text of an account, and the next run hears what that one told. */
export function hadSealedRun(store: PersonalStore, jobId: string): boolean {
  const sealed = marked(store, 'runs.sealed');
  return sealed.length > 0 && store.runsOf(jobId, 50).some((run) => sealed.includes(run.id));
}

export function isSealedMessage(
  store: PersonalStore,
  { id, jobId, runId, points }: Pick<MessageRow, 'id' | 'jobId' | 'runId' | 'points'>,
): boolean {
  if (isMarked(store, 'messages.sealed', id)) return true;
  return [{ jobId, runId }, ...points].some((part) => isSealedPart(store, part));
}

/** A result, a point or a line of a brief: the run that said it, and the job it is of. */
export function isSealedPart(store: PersonalStore, part: { jobId: string | null; runId?: string | null }): boolean {
  return isMarked(store, 'runs.sealed', part.runId ?? null) || isSealedJob(store, part.jobId);
}
