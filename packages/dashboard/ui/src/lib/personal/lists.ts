/** What the pages of Personal show, one hook for each. They load while a component uses them. */

import {
  getActivity,
  getChanges,
  getEndedJobs,
  getJob,
  getJobs,
  getMessage,
  getMessages,
  getNotes,
  getRun,
  getSettings,
  getThread,
  getThreadPart,
  getToday,
  searchThread,
  type JobDetail,
  type NoteQuery,
  type RunDetail,
} from './api';
import { Family, LiveResource, type Live, type Paged, pagedResource, useFiltered, useResource } from './resource';
import type {
  ActivityFilter,
  ActivityItem,
  NoteChange,
  PersonalJob,
  PersonalMessage,
  PersonalNote,
  PersonalSettings,
  PersonalToday,
  ThreadHit,
  ThreadPart,
  ThreadPartBody,
} from './types';

export const TODAY_GAP_MS = 5_000;

/** A monitor looked since. A look that found nothing moves no `rev`, so that it wakes no phone. */
const hasLooked = (jobs: readonly PersonalJob[], now: number): boolean =>
  jobs.some(({ kind, state, nextAt }) => kind === 'monitor' && state === 'on' && nextAt !== null && nextAt <= now);

const paged = <Row>(rows: Row[], hasMore: boolean, total: number | null = null): Paged<Row> => ({
  rows,
  hasMore,
  total,
});

export const todayList = new Family<null, PersonalToday>(
  () =>
    new LiveResource({
      load: getToday,
      revs: ['messages', 'jobs', 'notes', 'settings'],
      gapMs: TODAY_GAP_MS,
      // It has the last look of all monitors, not the time of the next one.
      isStale: ({ watching }) => watching.count > 0,
    }),
);
export const settingsList = new Family<null, PersonalSettings>(
  () => new LiveResource({ load: async () => (await getSettings()).settings, revs: ['settings'] }),
);
export const threadList = new Family<null, Paged<ThreadPart>>(() =>
  pagedResource({
    page: async (before: string | null) => {
      const { parts, hasMore } = await getThread(before);
      return paged(parts, hasMore);
    },
    id: (part) => part.sessionId,
    cursor: (part) => part.sessionId,
    revs: ['thread'],
  }),
);
export const partList = new Family<string, ThreadPartBody>(
  (id) => new LiveResource({ load: () => getThreadPart(id), revs: ['thread', 'messages'] }),
);
export const searchList = new Family<string, Paged<ThreadHit>>((query) =>
  pagedResource({
    page: async (before: number | null) => {
      const { hits, hasMore } = await searchThread(query, before);
      return paged(hits, hasMore);
    },
    id: (hit) => `${hit.sessionId} ${hit.at} ${hit.who} ${hit.text}`,
    cursor: (hit) => hit.at,
    revs: ['thread'],
  }),
);
export const messageList = new Family<null, Paged<PersonalMessage>>(() =>
  pagedResource({
    page: async (before: string | null) => {
      const { messages, hasMore } = await getMessages(before);
      return paged(messages, hasMore);
    },
    id: (message) => message.id,
    cursor: (message) => message.id,
    revs: ['messages'],
  }),
);
export const messageItem = new Family<string, PersonalMessage>(
  (id) => new LiveResource({ load: async () => (await getMessage(id)).message, revs: ['messages'] }),
);
export const jobList = new Family<null, PersonalJob[]>(
  () => new LiveResource({ load: async () => (await getJobs()).jobs, revs: ['jobs'], isStale: hasLooked }),
);
export const endedJobList = new Family<null, Paged<PersonalJob>>(() =>
  pagedResource({
    page: async (before: string | null) => {
      const { jobs, hasMore } = await getEndedJobs(before);
      return paged(jobs, hasMore);
    },
    id: (job) => job.id,
    cursor: (job) => job.id,
    revs: ['jobs'],
  }),
);
export const jobItem = new Family<string, JobDetail>(
  (id) => new LiveResource({ load: () => getJob(id), revs: ['jobs'] }),
);
export const runItem = new Family<string, RunDetail>(
  (id) => new LiveResource({ load: () => getRun(id), revs: ['jobs', 'activity'] }),
);
export const noteList = new Family<NoteQuery, Paged<PersonalNote>>((query) =>
  pagedResource({
    page: async (before: string | null) => {
      const { notes, hasMore, total } = await getNotes(query, before);
      return paged(notes, hasMore, total);
    },
    id: (note) => note.id,
    cursor: (note) => note.id,
    revs: ['notes'],
  }),
);
export const changeList = new Family<null, Paged<NoteChange>>(() =>
  pagedResource({
    page: async (before: number | null) => {
      const { changes, hasMore } = await getChanges(before);
      return paged(changes, hasMore);
    },
    id: (change) => change.id,
    cursor: (change) => change.id,
    revs: ['notes'],
  }),
);
export const activityList = new Family<ActivityFilter, Paged<ActivityItem>>((filter) =>
  pagedResource({
    page: async (before: number | null) => {
      const { items, hasMore } = await getActivity(filter, before);
      return paged(items, hasMore);
    },
    id: (item) => item.id,
    cursor: (item) => item.at,
    revs: ['activity'],
  }),
);

/** Read again at most once in 5 seconds. */
export const useToday = (): Live<PersonalToday> => useResource(todayList.of(null));
export const useSettings = (): Live<PersonalSettings> => useResource(settingsList.of(null));
/** Newest first. The first one without `endedAt` is live. */
export const useThreadParts = (): Live<Paged<ThreadPart>> => useResource(threadList.of(null));
/** `null` in the hooks below: nothing is picked, and nothing loads. */
export const useThreadPart = (id: string | null): Live<ThreadPartBody> =>
  useResource(id === null ? null : partList.of(id));
export const useThreadSearch = (query: string): Live<Paged<ThreadHit>> =>
  useFiltered(query.trim() === '' ? null : searchList.of(query.trim()));
export const useMessages = (): Live<Paged<PersonalMessage>> => useResource(messageList.of(null));
/** With its report. */
export const useMessage = (id: string | null): Live<PersonalMessage> =>
  useResource(id === null ? null : messageItem.of(id));
export const useJobs = (): Live<PersonalJob[]> => useResource(jobList.of(null));
export const useEndedJobs = (isShown = true): Live<Paged<PersonalJob>> =>
  useResource(isShown ? endedJobList.of(null) : null);
export const useJob = (id: string | null): Live<JobDetail> => useResource(id === null ? null : jobItem.of(id));
export const useRun = (id: string | null): Live<RunDetail> => useResource(id === null ? null : runItem.of(id));
export const useNotes = ({ kind = null, query = '' }: Partial<NoteQuery> = {}): Live<Paged<PersonalNote>> =>
  useFiltered(noteList.of({ kind, query: query.trim() }));
/** Newest first, of the last 30 days. */
export const useChanges = (): Live<Paged<NoteChange>> => useResource(changeList.of(null));
export const useActivity = (filter: ActivityFilter = 'all'): Live<Paged<ActivityItem>> =>
  useFiltered(activityList.of(filter));
