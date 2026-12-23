/** @vitest-environment happy-dom */

/** The Routines page: the form with its preview, the proposal, writes that fail, Undo, and a link to one job. */

import { act, createElement, type ReactElement } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { JobInput, JobPreview, PersonalJob, PersonalRun } from '../src/personal/types.js';
import { zoneOf } from '../src/personal/zone-time.js';
import type { ApiCall } from '../src/runtime.js';
import { ROUTINES } from '../ui/src/components/arc-x/agent-routines/agent-routines.js';
import { emptyRoutineDraft, ROUTINE_FORM as FORM } from '../ui/src/components/arc-x/agent-routines/routine-form.js';
import { planFacts } from '../ui/src/components/personal/plan-facts.js';
import { THREAD } from '../ui/src/components/personal/thread-strings.js';
import { bumpConnectionGeneration } from '../ui/src/lib/connection.js';
import { PERSONAL } from '../ui/src/lib/personal/personal-strings.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import { movedPlan, wallOf } from '../ui/src/lib/personal/wall-time.js';
import { toast } from '../ui/src/lib/toast.js';
import { setDraftHostScope } from '../ui/src/pages/chat/drafts.js';
import { changeOf } from '../ui/src/pages/personal/routines/job-form.js';
import { changesOf } from '../ui/src/pages/personal/routines/job-notice.js';
import { ROUTINES_PAGE as WORDS } from '../ui/src/pages/personal/routines/routines-strings.js';
import { TEMPLATES } from '../ui/src/pages/personal/routines/templates.js';
import { type Preview, usePreview } from '../ui/src/pages/personal/routines/use-preview.js';
import { AppShell } from '../ui/src/shell/app-shell.js';
import { APP_ROUTES } from '../ui/src/shell/routes.js';
import { flush, mount, rerender, unmountAll } from './helpers/mount.js';
import { personalJob, personalMessage, personalState } from './helpers/personal-ui.js';
import {
  accessibleName,
  allByRole,
  byLabel,
  byRole,
  deferred,
  press,
  sequence,
  STUB_FAILURE,
  stubApi,
  type ApiStub,
  type StubbedApi,
  stubError,
  waitFor,
} from './render.js';

const HOUR = 3_600_000;
const DAY = 24 * HOUR;

let api: StubbedApi | undefined;
let calls: ApiCall[] = [];
let router: ReturnType<typeof createMemoryRouter>;

/** What the host answers. A test changes it while the page is open. */
let host: ApiStub = {};

const answersTo = (method: string, path: string): ApiCall[] =>
  calls.filter((call) => call.method === method && call.path.split('?')[0] === `/api/personal/${path}`);

function serve(routes: ApiStub): void {
  calls = [];
  host = {
    '/downloads': { jobs: [] },
    '/personal/state': { state: personalState() },
    '/personal/thread': { parts: [], hasMore: false },
    '/personal/jobs/ended': { jobs: [], hasMore: false },
    '/personal/activity': { items: [], hasMore: false },
    '/personal/settings': STUB_FAILURE,
    'POST /personal/jobs/preview': { when: 'soon', next: [Date.now() + DAY], problem: null } satisfies JobPreview,
    ...routes,
  };
  api = stubApi(host, { onCall: (call) => calls.push(call) });
}

async function open(address: string, routes: ApiStub): Promise<HTMLElement> {
  serve(routes);
  const children = APP_ROUTES.map(({ path, element }) => ({ path, element: createElement(element) }));
  router = createMemoryRouter([{ element: createElement(AppShell), children }], { initialEntries: [address] });
  const page = mount(createElement(RouterProvider, { router }));
  await flush();
  await waitFor(() => page.querySelector('[data-row]') !== null || shows(WORDS.empty.title), 4_000);
  return page;
}

const shows = (words: string): boolean => (document.body.textContent ?? '').includes(words);
const rowOf = (id: string): HTMLElement | null => document.querySelector(`[data-row="${id}"]`);
const titleOf = (id: string): HTMLElement => rowOf(id)!.querySelector<HTMLElement>('h3 button')!;
function control(role: string, name: string, within: ParentNode = document.body): HTMLElement {
  const found = byRole(within, role, name);
  if (found === null) throw new Error(`no ${role} "${name}"`);
  return found;
}
function type(label: string, text: string): void {
  const field = byLabel(document.body, label)!;
  const proto = field instanceof HTMLTextAreaElement ? HTMLTextAreaElement : HTMLInputElement;
  act(() => {
    Object.getOwnPropertyDescriptor(proto.prototype, 'value')!.set!.call(field, text);
    field.dispatchEvent(new Event('input', { bubbles: true }));
  });
}
async function choose(menu: string, item: string): Promise<void> {
  await press(control('button', menu));
  const of = (): HTMLElement | undefined =>
    allByRole(document.body, 'menuitem').find((node) => node.textContent!.startsWith(item));
  await waitFor(() => of() !== undefined);
  await press(of()!);
}
/** The host says that its jobs are other ones now. */
function nowHas(jobs: PersonalJob[], rev: number): void {
  host['/personal/jobs'] = { jobs };
  for (const job of jobs) host[`/personal/jobs/${job.id}`] = { job, runs: [] };
  const state = personalState();
  act(() => api!.emitChatHost({ type: 'personal', state: { ...state, rev: { ...state.rev, jobs: rev } } }));
}
const undo = (): HTMLButtonElement | null =>
  byRole(document.body, 'group', 'Undo')?.querySelector<HTMLButtonElement>('button') ?? null;
const changed = (job: PersonalJob, more: Partial<PersonalJob>): { job: PersonalJob } => ({ job: { ...job, ...more } });

afterEach(async () => {
  // A form that is open is kept for the next look at the page.
  const cancel = byRole(document.body, 'button', FORM.cancel);
  if (cancel !== null) await press(cancel);
  unmountAll();
  act(() => forgetShown());
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  vi.restoreAllMocks();
});

describe('the preview of a form', () => {
  const input = (more: Partial<JobInput>): JobInput => {
    const { kind, title, task, tellWhen, stopWhen, reads, delivery, plan, target, atNight } = personalJob();
    return { kind, title, task, tellWhen, stopWhen, reads, delivery, plan, target, atNight, ...more };
  };
  const page = (url: string): JobInput => input({ kind: 'monitor', target: { type: 'page', url, lookFor: null } });
  const seen: { now: Preview | null } = { now: null };
  function Probe({ of, jobId }: { of: JobInput; jobId?: string }): ReactElement {
    seen.now = usePreview(of, Date.now(), jobId);
    return createElement('p');
  }
  const asked = (): unknown[] => answersTo('POST', 'jobs/preview').map(({ body }) => (body as JobInput).target);
  const pause = (ms: number): Promise<void> => act(() => new Promise<void>((resolve) => setTimeout(resolve, ms)));

  it('asks once after a pause in typing, and an old answer that comes late does not count', async () => {
    const next = [Date.now() + HOUR];
    const late = deferred({ when: '', next, problem: 'The first page does not open.' });
    serve({ 'POST /personal/jobs/preview': sequence(late.body, { when: '', next, problem: 'The third is no page.' }) });
    mount(createElement(Probe, { of: page('https://one.example') }));
    await waitFor(() => asked().length === 1);
    for (const url of ['https://two.example', 'https://thr', 'https://three.example']) {
      rerender(createElement(Probe, { of: page(url) }));
      await pause(20);
    }
    expect(asked()).toHaveLength(1);
    await waitFor(() => seen.now?.problem === 'The third is no page.', 2_000);
    late.release();
    await pause(30);
    expect(seen.now?.problem).toBe('The third is no page.');
    expect(asked()).toEqual([page('https://one.example').target, page('https://three.example').target]);
  });

  it('does not ask again for the words of a job, and says nothing about an address that is not there yet', async () => {
    const problem = 'This is not a web address.';
    serve({ 'POST /personal/jobs/preview': { when: '', next: [Date.now() + HOUR], problem } });
    mount(createElement(Probe, { of: page('') }));
    await waitFor(() => seen.now?.next.length === 1);
    expect(seen.now?.problem).toBeNull();
    rerender(createElement(Probe, { of: { ...page(''), title: 'Tickets', task: 'Say what is new.' } }));
    await pause(600);
    expect(asked()).toHaveLength(1);
  });

  it('names the job that the form changes, and says that the old times are old until the new ones come', async () => {
    const [first, second] = [Date.now() + HOUR, Date.now() + 2 * HOUR];
    const late = deferred({ when: '', next: [second], problem: null });
    serve({ 'POST /personal/jobs/preview': sequence({ when: '', next: [first], problem: null }, late.body) });
    mount(createElement(Probe, { of: input({}), jobId: 'j_1' }));
    await waitFor(() => seen.now?.next[0] === first);
    expect(seen.now?.isOld).toBe(false);
    expect(answersTo('POST', 'jobs/preview')[0]?.body).toMatchObject({ jobId: 'j_1' });
    rerender(createElement(Probe, { of: input({ plan: { type: 'every', minutes: 120 } }), jobId: 'j_1' }));
    expect(seen.now).toMatchObject({ next: [first], isOld: true });
    await waitFor(() => asked().length === 2, 2_000);
    late.release();
    await waitFor(() => seen.now?.next[0] === second);
    expect(seen.now?.isOld).toBe(false);
  });

  it('gives the reason of the host when it refuses the form, and only then', async () => {
    const tooLong = 'The address can have 2,000 characters at most.';
    serve({ 'POST /personal/jobs/preview': sequence(stubError('E_UNPROCESSABLE', tooLong), STUB_FAILURE) });
    mount(createElement(Probe, { of: page('https://long.example') }));
    await waitFor(() => seen.now?.problem === tooLong);
    expect(seen.now?.isFailed).toBe(false);
    rerender(createElement(Probe, { of: page('https://other.example') }));
    await waitFor(() => seen.now?.isFailed === true, 2_000);
    expect(seen.now?.problem).toBeNull();
  });

  it('asks again on a new connection when the last one gave no answer', async () => {
    const next = [Date.now() + HOUR];
    serve({ 'POST /personal/jobs/preview': sequence(STUB_FAILURE, { when: '', next, problem: null }) });
    mount(createElement(Probe, { of: input({}) }));
    await waitFor(() => seen.now?.isFailed === true);
    act(() => bumpConnectionGeneration());
    await waitFor(() => seen.now?.isFailed === false, 2_000);
    expect(seen.now?.next).toEqual(next);
    act(() => bumpConnectionGeneration());
    await pause(600);
    expect(asked()).toHaveLength(2);
  });
});

describe('a template', () => {
  it('makes a reminder, and a task that tells at once', () => {
    const now = Date.now();
    const draftOf = (id: string) => TEMPLATES.find((template) => template.id === id)!.draft(now);
    expect(draftOf('remind')).toEqual(emptyRoutineDraft('reminder', now));
    expect(draftOf('tonight')).toMatchObject({ kind: 'task', delivery: 'message' });
  });

  it('is offered with the name of the agent on the empty page', async () => {
    await open('/personal/routines', {
      '/personal/jobs': { jobs: [] },
      '/personal/state': { state: personalState({ agentName: 'Ada' }) },
    });
    await waitFor(() => shows('Start with one of these, or ask Ada for one.'));
  });
});

describe('the plan card', () => {
  it('says a condition with "when", and only what is not as usual', () => {
    const said = (more: Partial<JobInput>, isBriefOff = false): string[] => {
      const { tellWhen, stopWhen } = planFacts({ ...personalJob(), ...more }, '', isBriefOff);
      return [tellWhen, stopWhen];
    };
    expect(said({ tellWhen: 'There is a new paper.', stopWhen: 'The talk is over.', atNight: true })).toEqual([
      'when there is a new paper, also at night',
      'when the talk is over',
    ]);
    expect(said({ delivery: 'brief' })).toEqual(['each time, with the brief', '']);
    expect(said({ delivery: 'brief' }, true)).toEqual(['each time, without a notification', '']);
    expect(said({ kind: 'task', delivery: 'brief', atNight: true })).toEqual(['when it is done', '']);
    expect(said({ kind: 'reminder', atNight: true })).toEqual(['each time', '']);
    const plan: JobInput['plan'] = { type: 'once', at: Date.now() };
    expect(said({ kind: 'reminder', atNight: true, plan })).toEqual(['at this time', 'after this one time']);
    expect(said({ kind: 'task', plan })).toEqual(['when it is done', 'after this one time']);
  });
});

describe('a new job', () => {
  it('stays in its form with the reason when the host refuses, and its row gets the focus when it is there', async () => {
    const reminder = personalJob({ id: 'j_new', kind: 'reminder', title: 'Call the school' });
    await open('/personal/routines?show=routine', {
      '/personal/jobs': sequence({ jobs: [personalJob()] }, { jobs: [personalJob(), reminder] }),
      'POST /personal/jobs': sequence(stubError('E_UNPROCESSABLE', 'This time has passed.'), { job: reminder }),
    });
    await choose(WORDS.new, WORDS.emptyForm);
    await press(control('button', 'Reminder', document.querySelector('form')!));
    type(FORM.reminder, 'Call the school');
    await press(control('button', FORM.submit.reminder));
    await waitFor(() => shows('This time has passed.'));
    expect((byLabel(document.body, FORM.reminder) as HTMLInputElement).value).toBe('Call the school');
    expect(router.state.location.search).toBe('?show=routine');

    await press(control('button', FORM.submit.reminder));
    await waitFor(() => rowOf('j_new') !== null);
    await waitFor(() => document.activeElement === titleOf('j_new'));
    // It is of another kind than the list showed.
    expect(router.state.location.search).toBe('');
    expect(byLabel(document.body, FORM.reminder)).toBeNull();
  });

  it('keeps what was typed while the user looks at another tab', async () => {
    await open('/personal/routines', { '/personal/jobs': { jobs: [personalJob()] } });
    await choose(WORDS.new, WORDS.templates.page.label);
    type(FORM.title, 'Tickets');
    await act(() => router.navigate('/personal/activity'));
    await waitFor(() => rowOf('j_1') === null);
    await act(() => router.navigate('/personal/routines'));
    await waitFor(() => byLabel(document.body, FORM.title) !== null);
    expect((byLabel(document.body, FORM.title) as HTMLInputElement).value).toBe('Tickets');
    await press(control('button', FORM.cancel));
    await waitFor(() => byLabel(document.body, FORM.title) === null);
    expect(document.activeElement).toBe(control('button', WORDS.new));
  });

  it('is not there any more after a reset, and waits while the window works with another computer', async () => {
    const isOpen = (): boolean => byLabel(document.body, FORM.title) !== null;
    await open('/personal/routines', { '/personal/jobs': { jobs: [personalJob()] } });
    await choose(WORDS.new, WORDS.templates.page.label);
    type(FORM.title, 'Tickets');
    act(() => setDraftHostScope('remote:studio-1'));
    await waitFor(() => !isOpen());
    act(() => setDraftHostScope('local'));
    await waitFor(isOpen);
    expect((byLabel(document.body, FORM.title) as HTMLInputElement).value).toBe('Tickets');

    await act(() => router.navigate('/personal/activity'));
    await waitFor(() => !isOpen());
    act(() => forgetShown());
    await act(() => router.navigate('/personal/routines'));
    await waitFor(() => rowOf('j_1') !== null);
    expect(isOpen()).toBe(false);
    await choose(WORDS.new, WORDS.templates.page.label);
    expect((byLabel(document.body, FORM.title) as HTMLInputElement).value).toBe('');
  });

  it('asks for the topic that a template leaves open', async () => {
    await open('/personal/routines', { '/personal/jobs': { jobs: [] } });
    await press(allByRole(document.body, 'button').find((node) => accessibleName(node).startsWith('Morning reading'))!);
    await waitFor(() => byLabel(document.body, FORM.task) !== null);
    await press(control('button', FORM.submit.routine));
    expect(shows(WORDS.templates.reading.asks)).toBe(true);
    expect(answersTo('POST', 'jobs')).toHaveLength(0);
    expect(document.activeElement).toBe(byLabel(document.body, FORM.task));
  });
});

describe('a change', () => {
  it('sends only what is different', () => {
    const job = personalJob();
    expect(changeOf(job, { ...job, title: 'Reading', plan: { ...job.plan } })).toEqual({ title: 'Reading' });
  });

  it('that is saved late does not take the user back to its row', async () => {
    const job = personalJob();
    const other = personalJob({ id: 'j_2', title: 'Weekly review' });
    const slow = deferred(changed(job, { title: 'Papers and posts' }));
    await open('/personal/routines?j=j_1&edit=1', {
      '/personal/jobs': { jobs: [job, other] },
      '/personal/jobs/j_1': { job, runs: [] },
      '/personal/jobs/j_2': { job: other, runs: [] },
      'PATCH /personal/jobs/j_1': slow.body,
    });
    await waitFor(() => byLabel(document.body, FORM.title) !== null);
    type(FORM.title, 'Papers and posts');
    await press(control('button', WORDS.form.save));
    expect(answersTo('PATCH', 'jobs/j_1')[0]?.body).toEqual({ title: 'Papers and posts' });
    await press(titleOf('j_2'));
    slow.release();
    await flush();
    await waitFor(() => rowOf('j_2')!.querySelector('[data-open]') !== null);
    expect(router.state.location.search).toBe('?j=j_2');
  });

  it('sets a reminder that ended again: its new time first, then on', async () => {
    const ended = personalJob({
      id: 'j_9',
      kind: 'reminder',
      state: 'ended',
      title: 'Book the train',
      plan: { type: 'once', at: Date.now() - 10 * DAY },
    });
    const on = personalJob({ ...ended, state: 'on', plan: { type: 'once', at: Date.now() + HOUR } });
    await open('/personal/routines?j=j_9', {
      '/personal/jobs': sequence({ jobs: [personalJob()] }, { jobs: [personalJob(), on] }),
      '/personal/jobs/ended': sequence({ jobs: [ended], hasMore: false }, { jobs: [], hasMore: false }),
      '/personal/jobs/j_9': { job: ended, runs: [] },
      'PATCH /personal/jobs/j_9': { job: ended },
      'POST /personal/jobs/j_9/state': { job: on },
    });
    await waitFor(() => rowOf('j_9')?.querySelector('[data-open]') != null);
    await press(control('button', ROUTINES.setAgain));
    await waitFor(() => byLabel(document.body, FORM.reminder) !== null);
    await press(control('button', FORM.submit.reminder));
    await waitFor(() => answersTo('POST', 'jobs/j_9/state').length === 1);
    const { plan } = answersTo('PATCH', 'jobs/j_9')[0]!.body as JobInput;
    expect(plan.type === 'once' && plan.at > Date.now()).toBe(true);
    await waitFor(() => byLabel(document.body, FORM.reminder) === null);
    await waitFor(() => document.activeElement === titleOf('j_9'));
  });
});

describe('a proposal', () => {
  const input = { ...personalJob(), title: 'Papers', tellWhen: 'there is a new paper', atNight: true };
  const job = personalJob({
    updatedAt: 77,
    proposal: { input, when: 'Every Friday at 07:00', at: Date.now() - HOUR },
  });

  it('shows each thing that changes, as it is and as it would be', () => {
    expect(changesOf(job, null)).toEqual([
      { label: WORDS.proposal.when, now: 'Every Friday at 08:00', next: 'Every Friday at 07:00' },
      { label: ROUTINES.facts.tells, now: ROUTINES.tellsAlways, next: 'When there is a new paper' },
      { label: ROUTINES.facts.night, now: WORDS.proposal.night.off, next: WORDS.proposal.night.on },
    ]);
  });

  it('says where a result goes as it is: not for a task, and not in a brief that is off', () => {
    const toBrief = { ...job, proposal: { ...job.proposal!, input: { ...job, delivery: 'brief' as const } } };
    const goes = (isBriefOff: boolean): string | undefined =>
      changesOf(toBrief, null, isBriefOff).find(({ label }) => label === ROUTINES.facts.goes)?.next;
    expect(goes(false)).toBe(ROUTINES.goes.brief);
    expect(goes(true)).toBe(ROUTINES.goes.silent);
    const task = { ...toBrief, kind: 'task' as const, proposal: null };
    const input = { ...task, delivery: 'brief' as const, atNight: true };
    expect(changesOf({ ...task, proposal: { input, when: task.when, at: 1 } }, null)).toEqual([]);
  });

  it('is not used when the job changed since, and says so in its place', async () => {
    await open('/personal/routines?j=j_1', {
      '/personal/jobs': { jobs: [job] },
      '/personal/jobs/j_1': { job, runs: [] },
      'POST /personal/jobs/j_1/proposal': sequence(
        stubError('E_CONFLICT', 'changed'),
        changed(job, { proposal: null }),
      ),
    });
    const notice = (): HTMLElement => control('region', WORDS.proposal.title);
    await waitFor(() => byRole(document.body, 'region', WORDS.proposal.title) !== null);
    await press(control('button', WORDS.proposal.use, notice()));
    await waitFor(() => byRole(notice(), 'alert') !== null);
    expect(byRole(notice(), 'alert')!.textContent).toBe(PERSONAL.problems.moved);
    expect(answersTo('POST', 'jobs/j_1/proposal')[0]?.body).toEqual({ accept: true, seen: 77 });

    await press(control('button', WORDS.proposal.keep, notice()));
    nowHas([{ ...job, proposal: null }], 2);
    await waitFor(() => byRole(document.body, 'region', WORDS.proposal.title) === null);
    // Its buttons are gone.
    expect(document.activeElement).toBe(titleOf('j_1'));
  });
});

describe('the switch of a draft', () => {
  it('opens the row first, so nobody turns on what they have not read', async () => {
    const draft = personalJob({ state: 'draft', nextAt: null, updatedAt: 77, fromPage: true });
    await open('/personal/routines', {
      '/personal/jobs': { jobs: [draft] },
      '/personal/jobs/j_1': { job: draft, runs: [] },
      'POST /personal/jobs/j_1/proposal': changed(draft, { state: 'on' }),
    });
    await press(control('switch', 'Papers'));
    await waitFor(() => document.body.textContent.includes(WORDS.draft.text));
    expect(document.body.textContent).toContain(THREAD.plan.fromPage);
    expect(control('switch', 'Papers').getAttribute('aria-checked')).toBe('false');
    expect(answersTo('POST', 'jobs/j_1/proposal')).toEqual([]);
    await press(control('switch', 'Papers'));
    await waitFor(() => answersTo('POST', 'jobs/j_1/proposal').length === 1);
    expect(answersTo('POST', 'jobs/j_1/proposal')[0]?.body).toEqual({ accept: true, seen: 77 });
  });
});

describe('a write that fails', () => {
  it('turns the switch back and says so', async () => {
    const slow = deferred(STUB_FAILURE);
    const error = vi.spyOn(toast, 'error');
    await open('/personal/routines', {
      '/personal/jobs': { jobs: [personalJob()] },
      'POST /personal/jobs/j_1/state': slow.body,
    });
    const isOn = (): string | null => control('switch', 'Papers').getAttribute('aria-checked');
    await press(control('switch', 'Papers'));
    expect(isOn()).toBe('false');
    slow.release();
    await waitFor(() => isOn() === 'true');
    expect(error).toHaveBeenCalledExactlyOnceWith(WORDS.failed.off, { description: PERSONAL.problems.offline });
  });

  it('puts a job back that was not deleted, with no Undo for it', async () => {
    const error = vi.spyOn(toast, 'error');
    await open('/personal/routines', {
      '/personal/jobs': { jobs: [personalJob(), personalJob({ id: 'j_2', title: 'Weekly review' })] },
      'DELETE /personal/jobs/j_1': STUB_FAILURE,
    });
    await choose(ROUTINES.more('Papers'), ROUTINES.remove);
    await waitFor(() => error.mock.calls.length === 1);
    expect(error.mock.calls[0]![0]).toBe(WORDS.failed.remove);
    await waitFor(() => allByRole(document.body, 'switch').length === 2);
    expect(undo()).toBeNull();
  });
});

describe('Undo of a delete', () => {
  it('brings the job back, and stays when that fails', async () => {
    const [papers, review] = [personalJob(), personalJob({ id: 'j_2', title: 'Weekly review' })];
    await open('/personal/routines?j=j_1', {
      '/personal/jobs': { jobs: [papers, review] },
      '/personal/jobs/j_1': { job: papers, runs: [] },
      'DELETE /personal/jobs/j_1': {},
      'POST /personal/jobs/j_1/restore': sequence(STUB_FAILURE, { job: papers }),
    });
    await choose(ROUTINES.more('Papers'), ROUTINES.remove);
    expect(router.state.location.search).toBe('');
    nowHas([review], 2);
    await waitFor(() => undo() !== null && rowOf('j_1') === null);
    await press(undo()!);
    await waitFor(() => shows('Could not undo. Try again.'));
    await press(undo()!);
    nowHas([papers, review], 3);
    await waitFor(() => rowOf('j_1') !== null && undo() === null);
    expect(answersTo('POST', 'jobs/j_1/restore')).toHaveLength(2);
  });
});

describe('a link to a job', () => {
  it('opens its row with the focus on it, also when it ended long ago', async () => {
    const ended = personalJob({ id: 'j_9', kind: 'task', title: 'Compare routers', state: 'ended' });
    await open('/personal/routines?j=j_9', {
      '/personal/jobs': { jobs: [personalJob()] },
      '/personal/jobs/j_9': { job: ended, runs: [] },
    });
    await waitFor(() => rowOf('j_9') !== null);
    await waitFor(() => document.activeElement === titleOf('j_9'));
    expect(titleOf('j_9').getAttribute('aria-expanded')).toBe('true');
  });

  it('says that the job is gone and leaves the address when the user closes that', async () => {
    await open('/personal/routines?j=j_gone&show=routine', { '/personal/jobs': { jobs: [personalJob()] } });
    await waitFor(() => shows(WORDS.gone));
    await press(control('button', WORDS.close));
    await waitFor(() => !shows(WORDS.gone));
    expect(router.state.location.search).toBe('?show=routine');
  });

  it('shows the last result with its report and its answer', async () => {
    const job = personalJob({ answers: [{ question: 'Which size?', reply: 'Up to 10B', at: Date.now() - DAY }] });
    const run = { ...RUN, messageId: 'm_1' };
    await open('/personal/routines?j=j_1', {
      '/personal/jobs': { jobs: [job] },
      '/personal/jobs/j_1': { job, runs: [run] },
      '/personal/messages/m_1': { message: personalMessage({ text: 'Three new papers.', at: Date.now() - HOUR }) },
    });
    await waitFor(() => shows('Three new papers.'));
    expect(shows('Up to 10B')).toBe(true);
    const went: string[] = [];
    router.subscribe(({ location }) => went.push(location.pathname + location.search));
    await press(control('button', WORDS.result.open));
    expect(went[0]).toBe('/personal?m=m_1');
  });

  it('does not call an old failure the last result once the job works again', async () => {
    const paused = 'It did not work 3 times in a row, so it is paused.';
    const failed = { ...RUN, id: 'r_2', state: 'failed', result: 'failed', messageId: 'm_2' };
    const told = { ...RUN, messageId: 'm_1' };
    const job = personalJob({ last: { ...RUN, id: 'r_3', result: 'brief' } as PersonalRun });
    const quiet = personalJob({ id: 'j_2', title: 'Tickets' });
    await open('/personal/routines?j=j_1', {
      '/personal/jobs': { jobs: [job, quiet] },
      '/personal/jobs/j_1': { job, runs: [job.last, failed, told] },
      '/personal/jobs/j_2': { job: quiet, runs: [failed] },
      '/personal/messages/m_1': { message: personalMessage({ text: 'One of them is about paged memory.' }) },
      '/personal/messages/m_2': { message: personalMessage({ id: 'm_2', kind: 'problem', text: paused }) },
    });
    await waitFor(() => shows('One of them is about paged memory.'));
    expect(shows(paused)).toBe(false);
    await press(titleOf('j_2'));
    await waitFor(() => rowOf('j_2')!.textContent!.includes(ROUTINES.results.failed));
    expect(shows(ROUTINES.result)).toBe(false);
    expect(answersTo('GET', 'messages/m_2')).toEqual([]);
  });
});

const RUN = {
  id: 'r_1',
  jobId: 'j_1',
  kind: 'routine',
  title: 'Papers',
  cause: 'time',
  state: 'done',
  createdAt: Date.now() - HOUR,
  startedAt: Date.now() - HOUR,
  endedAt: Date.now() - HOUR + 9_000,
  result: 'told',
  why: 'Three new papers.',
  messageId: null,
  sessionId: 's_1',
  model: 'qwen3.5-9b',
  tokens: 900,
  sources: [],
};

describe('a zone that is not the one of this window', () => {
  const summer = Date.UTC(2026, 6, 1, 6, 0);

  it('moves a moment to where this window shows the user’s clock, and back', () => {
    const wall = wallOf('Asia/Tokyo', 'Europe/Berlin');
    // 15:00 in Tokyo, drawn at 15:00 in Berlin.
    expect(wall.shown(summer)).toBe(Date.UTC(2026, 6, 1, 13, 0));
    for (const at of [summer, Date.UTC(2026, 9, 25, 0, 30), Date.UTC(2026, 11, 22, 23, 45)]) {
      expect(wall.real(wall.shown(at))).toBe(at);
    }
    const here = zoneOf(null);
    expect(wallOf(here).shown(summer)).toBe(summer);
  });

  it('leaves "at once" alone', () => {
    expect(movedPlan({ type: 'once', at: 0 }, (at) => at + HOUR)).toEqual({ type: 'once', at: 0 });
    expect(movedPlan({ type: 'once', at: 5 }, (at) => at + HOUR)).toEqual({ type: 'once', at: 5 + HOUR });
  });
});
