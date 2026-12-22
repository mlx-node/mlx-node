/**
 * The routes of Personal over {@link PersonalApi}. Every handler runs under the error text law of `route-errors.ts`:
 * the text of a store, file or agent error never reaches a reply, because it can quote words of the user.
 */

import type { ApiRequest, Handler, MainApiContext } from '../api/context.js';
import { ApiError } from '../api/errors.js';
import { guarded } from '../chat/route-errors.js';
import type { PersonalApi } from './ports.js';
import {
  answerInput,
  bodyOf,
  changesWork,
  choiceQuery,
  flag,
  idParam,
  idQuery,
  idsInput,
  jobChange,
  jobInput,
  jobProblem,
  jobStateInput,
  limitQuery,
  moment,
  noteChange,
  noteInput,
  numberParam,
  numberQuery,
  oneOf,
  pauseInput,
  previewedJob,
  promptInput,
  settingsInput,
  startInput,
  targetProblem,
  wordsQuery,
} from './route-input.js';
import { NOTE_KINDS, type ActivityFilter, type JobInput, type PersonalState } from './types.js';

const STORE_SENTENCES: Readonly<Record<NonNullable<PersonalState['problem']>, string>> = {
  locked: 'Another copy of the app uses the data of Personal. Close it, then try again.',
  unreadable: 'The data of Personal is damaged and does not open.',
  newer: 'A newer version of the app wrote the data of Personal. Update this app.',
};

function refuseProblem({ problem }: PersonalState): void {
  if (problem !== null) throw ApiError.conflict(STORE_SENTENCES[problem], 'personal-store');
}

type Run = (api: PersonalApi, req: ApiRequest) => unknown;

function always(run: Run): Handler<MainApiContext> {
  return (ctx, req) =>
    guarded('personal', () => {
      if (ctx.personal === undefined) throw ApiError.notFound('Personal is not in this app.');
      return run(ctx.personal, req);
    });
}

/** Works while Personal is off: the first run and the notes. */
function withStore(run: Run): Handler<MainApiContext> {
  return always((api, req) => {
    refuseProblem(api.state());
    return run(api, req);
  });
}

function whileOn(run: Run): Handler<MainApiContext> {
  return always((api, req) => {
    const state = api.state();
    refuseProblem(state);
    if (!state.on) throw ApiError.conflict('Personal is off.', 'personal-off');
    return run(api, req);
  });
}

// ---- The switches ------------------------------------------------------------------------------------------------

export const handlePersonalState = always((api) => ({ state: api.state() }));

// The settings and the switch are not in the store: they work also when it does not open.

export const handlePersonalSettings = always((api) => ({ settings: api.settings() }));

export const handlePersonalSettingsPut = always((api, req) => ({
  settings: api.setSettings(settingsInput(bodyOf(req), api.settings())),
}));

export const handlePersonalStart = withStore((api, req) => ({
  state: api.start(startInput(bodyOf(req), api.settings())),
}));

export const handlePersonalPower = always(async (api, req) => ({
  state: await api.power(flag(bodyOf(req).on, 'on')),
}));

export const handlePersonalPause = whileOn((api, req) => ({ state: api.pause(pauseInput(bodyOf(req))) }));

export const handlePersonalResume = whileOn((api) => ({ state: api.resume() }));

const resetOf = oneOf(['memory', 'all', 'aside']);

/** It deletes what the user cannot get back, so it needs the person at the computer itself. */
export const handlePersonalReset = always(async (api, req) => {
  if (req.peer === true) {
    throw ApiError.forbidden('The data of Personal can only be deleted on the computer that keeps it.');
  }
  const what = resetOf(bodyOf(req).what, 'what');
  const state = api.state();
  if (what !== 'aside') refuseProblem(state);
  else if (state.problem !== 'unreadable') {
    refuseProblem(state);
    throw ApiError.conflict('The data of Personal opens, so there is nothing to set aside.');
  }
  return { state: await api.reset(what) };
});

export const handlePersonalTyping = whileOn((api) => {
  api.typing();
  return {};
});

export const handlePersonalToday = whileOn((api) => api.today());

// ---- The thread --------------------------------------------------------------------------------------------------

export const handlePersonalThread = whileOn((api, req) => api.thread(idQuery(req.query, 'before')));

export const handlePersonalThreadPart = whileOn((api, req) => api.threadPart(idParam(req, 'conversation')));

export const handlePersonalThreadPartDelete = whileOn(async (api, req) => {
  await api.deletePart(idParam(req, 'conversation'));
  return {};
});

export const handlePersonalSearch = whileOn((api, req) => {
  if (!req.query.has('q')) throw ApiError.badRequest('Query "q" is missing.');
  const before = numberQuery(req.query, 'before');
  const words = wordsQuery(req.query, 'q');
  return words === '' ? { hits: [], hasMore: false } : api.search(words, before);
});

export const handlePersonalPrompt = whileOn((api, req) => api.prompt(promptInput(bodyOf(req)), req.peer === true));

// ---- Messages ----------------------------------------------------------------------------------------------------

export const handlePersonalMessages = whileOn((api, req) =>
  api.messages({ limit: limitQuery(req.query, 30, 100), before: idQuery(req.query, 'before') }),
);

export const handlePersonalMessage = whileOn((api, req) => ({ message: api.message(idParam(req, 'message')) }));

export const handlePersonalMessagesRead = whileOn((api, req) => {
  api.readMessages(idsInput(bodyOf(req)));
  return {};
});

export const handlePersonalMessagesDone = whileOn((api, req) => {
  api.doneMessages(idsInput(bodyOf(req)));
  return {};
});

export const handlePersonalMessageAnswer = whileOn((api, req) => {
  const id = idParam(req, 'message');
  const { answer, until } = answerInput(bodyOf(req));
  return { message: api.answerMessage(id, answer, until) };
});

// ---- Jobs --------------------------------------------------------------------------------------------------------

export const handlePersonalJobs = whileOn((api) => ({ jobs: api.jobs() }));

export const handlePersonalJobsEnded = whileOn((api, req) => api.endedJobs(idQuery(req.query, 'before')));

function refuseJob(job: JobInput): void {
  const problem = jobProblem(job);
  if (problem !== null) throw ApiError.unprocessable(problem);
}

export const handlePersonalJobAdd = whileOn(async (api, req) => {
  const input = jobInput(bodyOf(req));
  refuseJob(input);
  return { job: await api.addJob(input) };
});

export const handlePersonalJobPreview = whileOn(async (api, req) => {
  const body = bodyOf(req);
  const input = jobInput(body);
  const preview = await api.previewJob(input, previewedJob(body));
  return { ...preview, problem: targetProblem(input) ?? preview.problem };
});

export const handlePersonalJob = whileOn((api, req) => api.job(idParam(req, 'job')));

export const handlePersonalJobPatch = whileOn(async (api, req) => {
  const id = idParam(req, 'job');
  const change = jobChange(bodyOf(req));
  if (changesWork(change)) refuseJob({ ...api.job(id).job, ...change });
  return { job: await api.patchJob(id, change) };
});

export const handlePersonalJobDelete = whileOn((api, req) => {
  api.deleteJob(idParam(req, 'job'));
  return {};
});

export const handlePersonalJobRestore = whileOn((api, req) => ({ job: api.restoreJob(idParam(req, 'job')) }));

export const handlePersonalJobState = whileOn((api, req) => {
  const id = idParam(req, 'job');
  const { state, until } = jobStateInput(bodyOf(req));
  return { job: api.setJobState(id, state, until) };
});

export const handlePersonalJobProposal = whileOn((api, req) => {
  const id = idParam(req, 'job');
  const { accept, seen } = bodyOf(req);
  return { job: api.answerProposal(id, flag(accept, 'accept'), moment(seen, 'seen')) };
});

export const handlePersonalJobRun = whileOn((api, req) => ({ run: api.runJob(idParam(req, 'job')) }));

export const handlePersonalRun = whileOn((api, req) => api.run(idParam(req, 'run')));

export const handlePersonalRunStop = whileOn((api, req) => ({ run: api.stopRun(idParam(req, 'run')) }));

// ---- Memory and activity -----------------------------------------------------------------------------------------

export const handlePersonalNotes = withStore((api, req) =>
  api.notes({
    kind: choiceQuery(req.query, 'kind', NOTE_KINDS),
    query: wordsQuery(req.query, 'query') || undefined,
    limit: limitQuery(req.query, 100, 500),
    before: idQuery(req.query, 'before'),
  }),
);

export const handlePersonalNoteAdd = withStore((api, req) => ({ note: api.addNote(noteInput(bodyOf(req))) }));

export const handlePersonalNotePatch = withStore((api, req) => {
  const id = idParam(req, 'note');
  return { note: api.patchNote(id, noteChange(bodyOf(req))) };
});

export const handlePersonalNoteDelete = withStore((api, req) => ({ change: api.forgetNote(idParam(req, 'note')) }));

export const handlePersonalChanges = withStore((api, req) => api.changes(numberQuery(req.query, 'before')));

export const handlePersonalChangeUndo = withStore((api, req) => ({ note: api.undoChange(numberParam(req, 'change')) }));

export const handlePersonalBatchUndo = withStore((api, req) => ({ count: api.undoBatch(idParam(req, 'change')) }));

export const handlePersonalExport = withStore((api) => api.exportNotes());

const FILTERS: readonly ActivityFilter[] = ['all', 'told', 'quiet', 'failed', 'memory'];

export const handlePersonalActivity = whileOn((api, req) =>
  api.activity({ before: numberQuery(req.query, 'before'), filter: choiceQuery(req.query, 'filter', FILTERS) }),
);
