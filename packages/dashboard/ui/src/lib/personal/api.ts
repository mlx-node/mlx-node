/** One function for each route of Personal (docs/personal-agent.md, Contract). A refusal is a {@link DashboardApiError}. */

import { DashboardApiError, getJson, getMark, mutate } from '../api';
import type {
  ActivityFilter,
  ActivityItem,
  JobInput,
  JobPreview,
  MessageAnswer,
  NoteChange,
  NoteInput,
  NoteKind,
  PersonalJob,
  PersonalMessage,
  PersonalNote,
  PersonalPromptBody,
  PersonalRun,
  PersonalRunBody,
  PersonalSettings,
  PersonalStart,
  PersonalState,
  PersonalThread,
  PersonalToday,
  ThreadHit,
  ThreadPartBody,
  When,
} from './types';

/** The turn the message started, or its row in the queue of a busy thread. */
export type PromptReply = { turnId: string } | { queued: string };
export type JobDetail = { job: PersonalJob; runs: PersonalRun[] };
export type RunDetail = PersonalRunBody;
export type MessagePage = { messages: PersonalMessage[]; hasMore: boolean };
export type NotePage = { notes: PersonalNote[]; hasMore: boolean; total: number };
export interface NoteQuery {
  kind: NoteKind | null;
  query: string;
}

/** The first message of a session waits until the agent process and its servers are up. */
const PROMPT_TIMEOUT_MS = 180_000;
/** A page that a monitor looks at may answer slowly. */
const LOOK_TIMEOUT_MS = 60_000;

function path(name: string, params: Record<string, string | number | null | undefined> = {}): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value !== '') search.set(key, String(value));
  }
  const query = search.toString();
  return `/personal/${name}${query === '' ? '' : `?${query}`}`;
}

function at(area: string, id: string | number, verb = ''): string {
  return path(`${area}/${encodeURIComponent(id)}${verb === '' ? '' : `/${verb}`}`);
}

/** Never the body of a request that started before this call. */
function read<T>(from: string): Promise<T> {
  return getJson<T>(from, { after: getMark() });
}

/** What a refusal means for the page. `moved`: the item changed since it was shown. `unworkable`: the message says why. */
export type PersonalProblem = 'off' | 'store' | 'gone' | 'moved' | 'unworkable' | 'not-here' | 'offline' | 'other';

export function personalProblem(error: unknown): PersonalProblem {
  if (!(error instanceof DashboardApiError)) return 'other';
  if (error.reason === 'personal-off') return 'off';
  if (error.reason === 'personal-store') return 'store';
  switch (error.status) {
    case 403:
      return 'not-here';
    case 404:
      return 'gone';
    case 409:
      return 'moved';
    case 422:
      return 'unworkable';
    case 503:
    case 504:
      return 'offline';
    default:
      return 'other';
  }
}

// ---- The switches ------------------------------------------------------------------------------------------------

export const getPersonalState = (): Promise<{ state: PersonalState }> => read(path('state'));
export const postStart = (body: PersonalStart): Promise<{ state: PersonalState }> =>
  mutate('POST', path('start'), body);
export const postPower = (on: boolean): Promise<{ state: PersonalState }> => mutate('POST', path('power'), { on });
export const postPause = (until: When | null): Promise<{ state: PersonalState }> =>
  mutate('POST', path('pause'), { until });
export const postResume = (): Promise<{ state: PersonalState }> => mutate('POST', path('resume'));
export const postReset = (what: 'memory' | 'all' | 'aside'): Promise<{ state: PersonalState }> =>
  mutate('POST', path('reset'), { what });
export const postTyping = (): Promise<unknown> => mutate('POST', path('typing'), undefined, { keepsCache: true });
export const getSettings = (): Promise<{ settings: PersonalSettings }> => read(path('settings'));
export const putSettings = (change: Partial<PersonalSettings>): Promise<{ settings: PersonalSettings }> =>
  mutate('PUT', path('settings'), change);
export const getToday = (): Promise<PersonalToday> => read(path('today'));

// ---- The thread --------------------------------------------------------------------------------------------------

export const getThread = (before: string | null = null): Promise<PersonalThread> => read(path('thread', { before }));
export const getThreadPart = (id: string): Promise<ThreadPartBody> => read(at('thread', id));
export const deleteThreadPart = (id: string): Promise<unknown> => mutate('DELETE', at('thread', id));
export const searchThread = (
  q: string,
  before: number | null = null,
): Promise<{ hits: ThreadHit[]; hasMore: boolean }> => read(path('search', { q, before }));
export const postPrompt = (body: PersonalPromptBody): Promise<{ conversationId: string; reply: PromptReply }> =>
  mutate('POST', path('prompt'), body, { timeoutMs: PROMPT_TIMEOUT_MS });

// ---- Messages ----------------------------------------------------------------------------------------------------

export const getMessages = (before: string | null = null, limit: number | null = null): Promise<MessagePage> =>
  read(path('messages', { before, limit }));
export const getMessage = (id: string): Promise<{ message: PersonalMessage }> => read(at('messages', id));
export const postRead = (ids: readonly string[]): Promise<unknown> => mutate('POST', path('messages/read'), { ids });
export const postDone = (ids: readonly string[]): Promise<unknown> => mutate('POST', path('messages/done'), { ids });
export const postAnswer = (id: string, answer: MessageAnswer, until?: When): Promise<{ message: PersonalMessage }> =>
  mutate('POST', at('messages', id, 'answer'), { answer, ...(until === undefined ? {} : { until }) });

// ---- Jobs --------------------------------------------------------------------------------------------------------

export const getJobs = (): Promise<{ jobs: PersonalJob[] }> => read(path('jobs'));
export const getEndedJobs = (before: string | null = null): Promise<{ jobs: PersonalJob[]; hasMore: boolean }> =>
  read(path('jobs/ended', { before }));
export const postJob = (input: JobInput): Promise<{ job: PersonalJob }> =>
  mutate('POST', path('jobs'), input, { timeoutMs: LOOK_TIMEOUT_MS });
/** `jobId`: the job whose card or form this is. An address that the agent chose for it is then not opened. */
export const previewJob = (input: JobInput, signal?: AbortSignal, jobId?: string): Promise<JobPreview> =>
  mutate('POST', path('jobs/preview'), jobId === undefined ? input : { ...input, jobId }, {
    timeoutMs: LOOK_TIMEOUT_MS,
    keepsCache: true,
    signal,
  });
export const getJob = (id: string): Promise<JobDetail> => read(at('jobs', id));
export const patchJob = (id: string, change: Partial<JobInput>): Promise<{ job: PersonalJob }> =>
  mutate('PATCH', at('jobs', id), change, { timeoutMs: LOOK_TIMEOUT_MS });
export const deleteJob = (id: string): Promise<unknown> => mutate('DELETE', at('jobs', id));
export const postRestore = (id: string): Promise<{ job: PersonalJob }> => mutate('POST', at('jobs', id, 'restore'));
export const postJobState = (
  id: string,
  state: 'on' | 'paused' | 'ended',
  until?: When,
): Promise<{ job: PersonalJob }> =>
  mutate('POST', at('jobs', id, 'state'), { state, ...(until === undefined ? {} : { until }) });
export const postProposal = (id: string, accept: boolean, seen: number): Promise<{ job: PersonalJob }> =>
  mutate('POST', at('jobs', id, 'proposal'), { accept, seen });
export const postRun = (id: string): Promise<{ run: PersonalRun }> => mutate('POST', at('jobs', id, 'run'));
export const getRun = (id: string): Promise<RunDetail> => read(at('runs', id));
export const postStop = (id: string): Promise<{ run: PersonalRun }> => mutate('POST', at('runs', id, 'stop'));

// ---- Memory and activity -----------------------------------------------------------------------------------------

export const getNotes = (
  { kind, query }: NoteQuery,
  before: string | null = null,
  limit: number | null = null,
): Promise<NotePage> => read(path('notes', { kind, query, before, limit }));
export const postNote = (input: NoteInput): Promise<{ note: PersonalNote }> => mutate('POST', path('notes'), input);
export const patchNote = (id: string, change: Partial<NoteInput>): Promise<{ note: PersonalNote }> =>
  mutate('PATCH', at('notes', id), change);
export const deleteNote = (id: string): Promise<{ change: NoteChange }> => mutate('DELETE', at('notes', id));
export const getChanges = (before: number | null = null): Promise<{ changes: NoteChange[]; hasMore: boolean }> =>
  read(path('changes', { before }));
export const postUndo = (change: number): Promise<{ note: PersonalNote | null }> =>
  mutate('POST', at('changes', change, 'undo'));
export const postUndoBatch = (batch: string): Promise<{ count: number }> =>
  mutate('POST', at('batches', batch, 'undo'));
export const getExport = (): Promise<{ name: string; text: string }> => read(path('export'));
export const getActivity = (
  filter: ActivityFilter,
  before: number | null = null,
): Promise<{ items: ActivityItem[]; hasMore: boolean }> =>
  read(path('activity', { filter: filter === 'all' ? null : filter, before }));
