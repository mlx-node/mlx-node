/**
 * What the user can do on the pages of Personal. A change shows at once in every list that has the item; when the host
 * refuses it, the old rows come back and the promise rejects with the reason ({@link personalProblem}).
 */

import {
  deleteJob,
  deleteNote,
  deleteThreadPart,
  patchJob,
  patchNote,
  postAnswer,
  postDone,
  postJob,
  postJobState,
  postNote,
  postPause,
  postPower,
  postProposal,
  postRead,
  postReset,
  postRestore,
  postResume,
  postRun,
  postStart,
  postStop,
  postUndo,
  postUndoBatch,
  putSettings,
} from './api';
import {
  changeList,
  endedJobList,
  jobItem,
  jobList,
  messageItem,
  messageList,
  noteList,
  partList,
  settingsList,
  threadList,
  todayList,
} from './lists';
import { forgetShown, type Paged } from './resource';
import { personalState } from './state';
import type {
  JobInput,
  MessageAnswer,
  NoteChange,
  NoteInput,
  PersonalJob,
  PersonalMessage,
  PersonalNote,
  PersonalRun,
  PersonalSettings,
  PersonalStart,
  PersonalState,
  When,
} from './types';

type Settle = (isDone: boolean) => void;

async function shown<T>(settles: readonly Settle[], call: () => Promise<T>): Promise<T> {
  try {
    const answer = await call();
    for (const settle of settles) settle(true);
    return answer;
  } catch (error) {
    for (const settle of settles) settle(false);
    throw error;
  }
}

const inRows =
  <Row>(change: (rows: Row[]) => Row[]) =>
  (list: Paged<Row>): Paged<Row> => {
    const rows = change(list.rows);
    const total = list.total === null ? null : list.total + rows.length - list.rows.length;
    return { ...list, rows, total };
  };

// ---- The switches ------------------------------------------------------------------------------------------------

export const startPersonal = (answers: PersonalStart): Promise<PersonalState> =>
  personalState.write(() => postStart(answers));
export const setPower = (on: boolean): Promise<PersonalState> => personalState.write(() => postPower(on));
/** Null: until the user resumes it. */
export const pausePersonal = (until: When | null): Promise<PersonalState> =>
  personalState.write(() => postPause(until));
export const resumePersonal = (): Promise<PersonalState> => personalState.write(postResume);

/** `aside`: only for a store that does not open; it gets another name and Personal starts with a new one. */
export async function resetPersonal(what: 'memory' | 'all' | 'aside'): Promise<PersonalState> {
  const state = await personalState.write(() => postReset(what));
  forgetShown();
  return state;
}

export function saveSettings(change: Partial<PersonalSettings>): Promise<PersonalSettings> {
  const settle = settingsList.patch((settings) => ({ ...settings, ...change }));
  return shown([settle], async () => (await putSettings(change)).settings);
}

// ---- Messages ----------------------------------------------------------------------------------------------------

function changeMessages(ids: readonly string[], change: (message: PersonalMessage) => PersonalMessage): Settle[] {
  const one = (message: PersonalMessage): PersonalMessage => (ids.includes(message.id) ? change(message) : message);
  const all = (messages: PersonalMessage[]): PersonalMessage[] => messages.map(one);
  return [
    messageList.patch(inRows(all)),
    messageItem.patch(one),
    partList.patch((part) => ({ ...part, messages: all(part.messages) })),
    todayList.patch((today) => (today.brief === null ? today : { ...today, brief: one(today.brief) })),
  ];
}

function hideNeeds(isGone: (need: { id: string; messageId: string | null }) => boolean): Settle {
  return todayList.patch((today) => ({ ...today, needs: today.needs.filter((need) => !isGone(need)) }));
}

export function markRead(ids: readonly string[]): Promise<unknown> {
  return shown(
    changeMessages(ids, (message) => ({ ...message, read: true })),
    () => postRead(ids),
  );
}

const done = (message: PersonalMessage): PersonalMessage => ({
  ...message,
  state: 'done',
  laterUntil: null,
  read: true,
});

export function markDone(ids: readonly string[]): Promise<unknown> {
  const settles = changeMessages(ids, done);
  return shown([...settles, hideNeeds(({ messageId }) => messageId !== null && ids.includes(messageId))], () =>
    postDone(ids),
  );
}

/** `until` is for `later` alone; without it the message comes back in an hour. */
export async function answerMessage(id: string, answer: MessageAnswer, until?: When): Promise<PersonalMessage> {
  const settles = answer === 'later' ? [] : changeMessages([id], done);
  const { message } = await shown([...settles, hideNeeds(({ messageId }) => messageId === id)], () =>
    postAnswer(id, answer, until),
  );
  return message;
}

// ---- Jobs --------------------------------------------------------------------------------------------------------

function changeJob(id: string, change: (job: PersonalJob) => PersonalJob): Settle[] {
  const all = (jobs: PersonalJob[]): PersonalJob[] => jobs.map((job) => (job.id === id ? change(job) : job));
  return [
    jobList.patch(all),
    endedJobList.patch(inRows(all)),
    jobItem.patch((item) => (item.job.id === id ? { ...item, job: change(item.job) } : item)),
  ];
}

const isNeedOf =
  (jobId: string) =>
  ({ id }: { id: string }): boolean =>
    id === `draft:${jobId}` || id === `change:${jobId}`;

export async function addJob(input: JobInput): Promise<PersonalJob> {
  const { job } = await shown([jobList.patch((jobs) => jobs)], () => postJob(input));
  return job;
}

export async function changeJobInput(id: string, change: Partial<JobInput>): Promise<PersonalJob> {
  const { job } = await shown(
    changeJob(id, (item) => ({ ...item, ...change })),
    () => patchJob(id, change),
  );
  return job;
}

/** `until`: a paused job goes on by itself then. */
export async function setJobState(id: string, state: 'on' | 'paused' | 'ended', until?: When): Promise<PersonalJob> {
  const settles = changeJob(id, (item) => ({ ...item, state, nextAt: state === 'on' ? item.nextAt : null }));
  const { job } = await shown(settles, () => postJobState(id, state, until));
  return job;
}

/** Its Undo is {@link restoreJob}. */
export function removeJob(id: string): Promise<unknown> {
  const rest = (jobs: PersonalJob[]): PersonalJob[] => jobs.filter((job) => job.id !== id);
  return shown([jobList.patch(rest), endedJobList.patch(inRows(rest))], () => deleteJob(id));
}

export async function restoreJob(id: string): Promise<PersonalJob> {
  return (await shown([jobList.patch((jobs) => jobs)], () => postRestore(id))).job;
}

/**
 * Turn on or Not now of a draft, Use this or Not now of a change. Refused with `moved` when the job changed since it was
 * shown.
 */
export async function answerProposal(
  job: Pick<PersonalJob, 'id' | 'updatedAt'>,
  accept: boolean,
): Promise<PersonalJob> {
  const answer = await shown([hideNeeds(isNeedOf(job.id))], () => postProposal(job.id, accept, job.updatedAt));
  return answer.job;
}

export async function runJob(id: string): Promise<PersonalRun> {
  return (await postRun(id)).run;
}

export async function stopRun(id: string): Promise<PersonalRun> {
  return (await postStop(id)).run;
}

// ---- Memory ------------------------------------------------------------------------------------------------------

export async function addNote(input: NoteInput): Promise<PersonalNote> {
  return (await shown([noteList.patch((list) => list)], () => postNote(input))).note;
}

/** A note of another kind moves to the list of that kind at once. */
export async function changeNote(id: string, change: Partial<NoteInput>): Promise<PersonalNote> {
  const isIt = (note: PersonalNote): boolean => note.id === id;
  const known = noteList
    .known()
    .flatMap(({ rows }) => rows)
    .find(isIt);
  const settle = noteList.patch((list, { kind }) =>
    inRows<PersonalNote>((notes) => {
      const next = notes.map((note) => (isIt(note) ? { ...note, ...change } : note));
      if (kind === null || change.kind === undefined) return next;
      if (kind !== change.kind) return next.filter((note) => !isIt(note));
      return known === undefined || next.some(isIt) ? next : [{ ...known, ...change }, ...next];
    })(list),
  );
  return (await shown([settle], () => patchNote(id, change))).note;
}

/** Its Undo is {@link undoChange} with the answer's id. */
export async function forgetNote(id: string): Promise<NoteChange> {
  const settle = noteList.patch(inRows((notes) => notes.filter((note) => note.id !== id)));
  return (await shown([settle], () => deleteNote(id))).change;
}

function markUndone(isIt: (change: NoteChange) => boolean): Settle {
  return changeList.patch(inRows((changes) => changes.map((item) => (isIt(item) ? { ...item, undone: true } : item))));
}

/** Null when the note is gone again. Refused with `moved` when the note changed since. */
export async function undoChange(id: number): Promise<PersonalNote | null> {
  const settles = [markUndone((change) => change.id === id), noteList.patch((list) => list)];
  return (await shown(settles, () => postUndo(id))).note;
}

/** The changes of one night. Answers how many went back. */
export async function undoBatch(batch: string): Promise<number> {
  const settles = [markUndone((change) => change.batch === batch), noteList.patch((list) => list)];
  return (await shown(settles, () => postUndoBatch(batch))).count;
}

// ---- The thread --------------------------------------------------------------------------------------------------

export function removeThreadPart(id: string): Promise<unknown> {
  const settle = threadList.patch(inRows((parts) => parts.filter((part) => part.sessionId !== id)));
  return shown([settle], () => deleteThreadPart(id));
}
