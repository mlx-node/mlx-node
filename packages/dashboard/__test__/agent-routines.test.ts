/**
 * @vitest-environment happy-dom
 */

import { act, createElement, useState, type ReactElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  MONITOR_DEFAULT_MINUTES,
  MONITOR_MIN_MINUTES,
  PERSONAL_LIMITS,
  REMINDER_MIN_MINUTES,
  ROUTINE_MIN_MINUTES,
  type JobInput,
  type PersonalJob,
  type PersonalRun,
} from '../src/personal/types.js';
import { AGENT_PLAN_WORDS } from '../ui/src/components/arc-x/agent-plan/agent-plan.js';
import {
  AgentRoutines,
  type AgentRoutinesProps,
  type RoutineItem,
  type RoutineRun,
  ROUTINES,
} from '../ui/src/components/arc-x/agent-routines/agent-routines.js';
import {
  AT_ONCE,
  changeKind,
  emptyRoutineDraft,
  NextTimes,
  ROUTINE_FORM as FORM,
  RoutineForm,
  type RoutineDraft,
  type RoutineFormProps,
} from '../ui/src/components/arc-x/agent-routines/routine-form.js';
import {
  atOf,
  DRAFT_LIMITS,
  isThisWeek,
  LEAST_MINUTES,
  LOOK_MINUTES,
  planFor,
  retarget,
} from '../ui/src/components/arc-x/agent-routines/routine-plan.js';
import { wayBack } from '../ui/src/components/arc-x/agent-routines/routine-row.js';
import {
  nextText,
  pastText,
  placeOf,
  readsText,
  stopsText,
  tellsText,
  whenText,
} from '../ui/src/components/arc-x/agent-routines/routine-words.js';
import { PERSONAL } from '../ui/src/lib/personal/personal-strings.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';
import { accessibleName, allByRole, byLabel, byRole, waitFor } from './render.js';

afterEach(unmountAll);

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
/** A Tuesday. */
const NOW = new Date(2026, 11, 22, 14, 35).getTime();

const run = (id: string, props: Partial<RoutineRun> = {}): RoutineRun => ({
  id,
  cause: 'time',
  state: 'done',
  createdAt: NOW - HOUR,
  startedAt: NOW - HOUR,
  endedAt: NOW - HOUR + 90_000,
  result: 'told',
  why: '',
  sessionId: `session-${id}`,
  ...props,
});

const job = (props: Partial<RoutineItem> = {}): RoutineItem => ({
  id: 'news',
  kind: 'routine',
  state: 'on',
  title: 'Morning reading',
  task: 'Find three good articles.',
  quote: null,
  tellWhen: '',
  stopWhen: '',
  reads: 'web',
  delivery: 'message',
  plan: { type: 'week', days: ['mon', 'tue'], time: '08:00', every: 1, from: '2026-12-21' },
  target: null,
  atNight: false,
  when: 'Mondays and Tuesdays at 08:00',
  nextAt: atOf(NOW + 24 * HOUR, '08:00'),
  pausedUntil: null,
  live: null,
  waiting: null,
  problem: null,
  last: null,
  ticks: [],
  ...props,
});

const list = (props: Partial<AgentRoutinesProps> = {}): ReactElement =>
  createElement(AgentRoutines, {
    items: [job()],
    now: NOW,
    openId: null,
    onOpenChange: () => {},
    onToggle: () => {},
    ...props,
  });

const rowOf = (view: HTMLElement, id: string): HTMLElement => view.querySelector<HTMLElement>(`[data-row="${id}"]`)!;
const nameOf = (view: HTMLElement, id: string): HTMLElement => rowOf(view, id).querySelector<HTMLElement>('h3 button')!;
const press = (node: Element, key: string, init: KeyboardEventInit = {}): void => {
  act(() => void node.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init })));
};
const click = (node: HTMLElement | null): void => act(() => node!.click());

describe('AgentRoutines', () => {
  it('takes the jobs of the server as they are', () => {
    const accepts = (items: PersonalJob[], runs: PersonalRun[], input: JobInput): [JobInput, RoutineItem[]] => {
      const props: Pick<AgentRoutinesProps<PersonalJob>, 'items' | 'runs'> = { items, runs };
      const draft: RoutineDraft = input;
      return [draft, [...props.items]];
    };
    expect(accepts).toBeTypeOf('function');
    expect(DRAFT_LIMITS).toMatchObject({
      title: PERSONAL_LIMITS.title,
      task: PERSONAL_LIMITS.task,
      condition: PERSONAL_LIMITS.condition,
    });
    for (const type of ['page', 'search', 'feed', 'folder'] as const) {
      expect(LOOK_MINUTES[type]).toEqual({ usual: MONITOR_DEFAULT_MINUTES[type], least: MONITOR_MIN_MINUTES[type] });
    }
    expect(LEAST_MINUTES).toMatchObject({ routine: ROUTINE_MIN_MINUTES, reminder: REMINDER_MIN_MINUTES });
  });

  it('puts each kind in its own list, in one order, and leaves out an empty one', () => {
    const view = mount(
      list({
        items: [
          job({ id: 'bins', kind: 'reminder', title: 'Bins' }),
          job({ id: 'late', kind: 'routine', state: 'paused', title: 'Weekly review' }),
          job(),
        ],
      }),
    );
    expect(allByRole(view, 'heading').map((node) => node.textContent)).toEqual([
      'Routines',
      'Weekly review',
      'Morning reading',
      'Reminders',
      'Bins',
    ]);
    expect(allByRole(view, 'list').map(accessibleName)).toEqual(['Routines', 'Reminders']);
    expect(view.textContent).toContain(ROUTINES.on(1, 2));
    expect(view.textContent).toContain(ROUTINES.on(1, 1));
  });

  it('says why a row waits, what went wrong, and when it comes next', () => {
    const words = (props: Partial<RoutineItem>, more: Partial<AgentRoutinesProps> = {}): string => {
      const view = mount(list({ items: [job(props)], ...more }));
      return rowOf(view, 'news').textContent!;
    };
    expect(words({})).toContain('Next: tomorrow at 08:00');
    expect(words({ nextAt: NOW + 25 * MINUTE })).toContain('Next: in 25 min');
    expect(words({ waiting: 'battery' })).toContain(PERSONAL.waiting.battery);
    expect(words({ waiting: 'busy' })).toContain('Starts when you and the engine are free');
    expect(words({ state: 'draft', nextAt: null })).toContain(ROUTINES.draft);
    expect(words({ state: 'paused', problem: 'The search did not answer.' })).toContain('The search did not answer.');
    expect(words({ state: 'paused', pausedUntil: atOf(NOW, '18:00') })).toContain('Paused until 18:00');
    expect(words({}, { pause: { until: atOf(NOW, '18:00') } })).toContain('Paused until 18:00');
    for (const kind of ['reminder', 'task'] as const) {
      expect(words({ kind }, { pause: { until: null } })).toContain('Next: tomorrow at 08:00');
    }
    const live = run('r', { state: 'running', endedAt: null, result: null });
    expect(words({ live }, { current: { runId: 'r', step: 'Reads two pages' } })).toContain('Reads two pages');
    expect(words({ live }, { current: { runId: 'other', step: 'Reads two pages' } })).not.toContain('Reads two pages');
  });

  it('does not say the time of a one-time job twice', () => {
    const at = atOf(NOW, '17:00');
    const once = job({ kind: 'reminder', plan: { type: 'once', at }, when: 'Today at 17:00', nextAt: at });
    const view = mount(list({ items: [once] }));
    expect(view.textContent).not.toContain('Next');
    rerender(list({ items: [once], now: at - 10 * MINUTE }));
    expect(view.textContent).toContain('In 10 min');
  });

  it('opens from its title and from the space around it, not from its controls', () => {
    const onOpenChange = vi.fn();
    const onToggle = vi.fn();
    const item = job();
    const view = mount(list({ items: [item], onOpenChange, onToggle }));
    const name = nameOf(view, 'news');
    expect(name.getAttribute('aria-expanded')).toBe('false');
    click(name);
    click(rowOf(view, 'news').querySelector('p'));
    expect(onOpenChange.mock.calls).toEqual([['news'], ['news']]);
    click(byRole(view, 'switch', 'Morning reading'));
    expect(onToggle).toHaveBeenCalledExactlyOnceWith(item, false);
    expect(onOpenChange).toHaveBeenCalledTimes(2);
  });

  it('runs now, and turns into Stop while it runs', () => {
    const onRun = vi.fn();
    const onStop = vi.fn();
    const item = job();
    const view = mount(list({ items: [item], onRun, onStop }));
    click(byRole(view, 'button', ROUTINES.runName('Morning reading')));
    expect(onRun).toHaveBeenCalledExactlyOnceWith(item);
    const live = run('r', { state: 'running', endedAt: null, result: null });
    const busy = job({ live });
    rerender(list({ items: [busy], onRun, onStop }));
    expect(byRole(view, 'status')!.textContent).toBe('Morning reading: Running');
    expect(byRole(view, 'button', ROUTINES.runName('Morning reading'))).toBeNull();
    click(byRole(view, 'button', ROUTINES.stopName('Morning reading')));
    expect(onStop).toHaveBeenCalledExactlyOnceWith(busy, live);
    rerender(list({ items: [job({ last: run('r', { result: 'quiet' }) })], onRun, onStop }));
    expect(byRole(view, 'status')!.textContent).toBe('Morning reading: Nothing to tell');
  });

  it('has no Run now for a reminder or a draft, and no switch for one that ended', () => {
    const view = mount(
      list({
        onRun: () => {},
        items: [
          job({ id: 'draft', state: 'draft', title: 'Draft' }),
          job({ id: 'bins', kind: 'reminder', title: 'Bins' }),
          job({ id: 'done', kind: 'task', state: 'ended', title: 'Routers' }),
        ],
      }),
    );
    expect(byRole(view, 'button', ROUTINES.runName('Draft'))).toBeNull();
    expect(byRole(view, 'button', ROUTINES.runName('Bins'))).toBeNull();
    expect(byRole(view, 'button', ROUTINES.runName('Routers'))).not.toBeNull();
    expect(allByRole(view, 'switch').map(accessibleName)).toEqual(['Draft', 'Bins']);
  });

  it('goes from row to row with the arrows, over the end of a group', () => {
    const view = mount(
      list({
        items: [job({ id: 'a', title: 'A' }), job({ id: 'b', title: 'B' }), job({ id: 'c', title: 'C', kind: 'task' })],
      }),
    );
    act(() => nameOf(view, 'b').focus());
    press(document.activeElement!, 'ArrowDown');
    expect(document.activeElement).toBe(nameOf(view, 'c'));
    press(document.activeElement!, 'ArrowDown');
    expect(document.activeElement).toBe(nameOf(view, 'c'));
    press(document.activeElement!, 'Home');
    expect(document.activeElement).toBe(nameOf(view, 'a'));
  });

  it('gives focus to the next row when the menu deletes one', async () => {
    const all = [job({ id: 'a', title: 'A' }), job({ id: 'b', title: 'B' }), job({ id: 'c', title: 'C' })];
    function Page(): ReactElement {
      const [items, setItems] = useState(all);
      return list({ items, onDelete: (item) => setItems((now) => now.filter((it) => it.id !== item.id)) });
    }
    const view = mount(createElement(Page));
    click(byRole(view, 'button', ROUTINES.more('B')));
    await waitFor(() => byRole(document.body, 'menuitem', ROUTINES.remove) !== null);
    click(byRole(document.body, 'menuitem', ROUTINES.remove));
    expect(document.activeElement).toBe(nameOf(view, 'c'));
    await waitFor(() => rowOf(view, 'b') === null);
    expect(document.activeElement).toBe(nameOf(view, 'c'));
  });

  it('pauses for a time from its menu, and offers that only while it is on', async () => {
    const onPause = vi.fn();
    const item = job();
    const view = mount(list({ items: [item], onPause }));
    click(byRole(view, 'button', ROUTINES.more(item.title)));
    await waitFor(() => byRole(document.body, 'menuitem', ROUTINES.pause) !== null);
    click(byRole(document.body, 'menuitem', ROUTINES.pause));
    await waitFor(() => byRole(document.body, 'menuitem', ROUTINES.pauseChoice.tomorrow) !== null);
    click(byRole(document.body, 'menuitem', ROUTINES.pauseChoice.tomorrow));
    expect(onPause).toHaveBeenCalledExactlyOnceWith(item, 'tomorrow');
    unmountAll();
    const other = mount(list({ items: [job({ state: 'paused' })], onPause, onEdit: () => {} }));
    click(byRole(other, 'button', ROUTINES.more(item.title)));
    await waitFor(() => allByRole(document.body, 'menuitem').length > 0);
    expect(byRole(document.body, 'menuitem', ROUTINES.pause)).toBeNull();
  });

  it('says "in 1 min" while a monitor looks, and "Due now" when it stays away', () => {
    const textAt = (kind: RoutineItem['kind'], ago: number): string =>
      rowOf(mount(list({ items: [job({ kind, nextAt: NOW - ago })] })), 'news').textContent!;
    expect(textAt('monitor', 30_000)).toContain('Next: in 1 min');
    expect(textAt('monitor', 3 * MINUTE)).toContain('Due now');
    expect(textAt('routine', 30_000)).toContain('Due now');
  });

  it('says that a refused proposal was not turned on, and offers to turn it on', () => {
    const onToggle = vi.fn();
    const refused = job({ state: 'ended', neverOn: true });
    const view = mount(list({ items: [refused], openId: 'news', onToggle }));
    expect(rowOf(view, 'news').textContent).toContain('Not turned on');
    expect(byRole(view, 'button', ROUTINES.again)).toBeNull();
    click(byRole(view, 'button', 'Turn on'));
    expect(onToggle).toHaveBeenCalledExactlyOnceWith(refused, true);
    rerender(list({ items: [job({ state: 'ended' })] }));
    expect(rowOf(view, 'news').textContent).toContain('Ended');
  });

  it('says what a run of a monitor did, not that nothing changed', () => {
    const quiet = run('1', { cause: 'change', result: 'quiet', why: 'It told you the same last time.' });
    const target = { type: 'folder' as const, path: '/Users/ada/Invoices' };
    const view = mount(list({ items: [job({ kind: 'monitor', target })], openId: 'news', runs: [quiet] }));
    const row = view.querySelector('ol > li')!.textContent!;
    expect(row).toContain(ROUTINES.results.quiet);
    expect(row).not.toContain(ROUTINES.noChange);
  });

  it('names the place of a result as it is, for a task and with the brief off', () => {
    const place = (props: Partial<RoutineItem>, isBriefOff: boolean): string[] => {
      const view = mount(list({ items: [job(props)], openId: 'news', runs: [], isBriefOff }));
      const terms = [...view.querySelectorAll('dl > div')].map((node) =>
        [...node.children].map((it) => it.textContent!),
      );
      expect(view.textContent).toContain(ROUTINES.goesLine[placeOf(job(props), isBriefOff)]);
      return terms
        .filter(([term]) => term === ROUTINES.facts.goes || term === ROUTINES.facts.night)
        .map(([, it]) => it!);
    };
    expect(place({ delivery: 'brief' }, false)).toEqual(['Your next brief']);
    expect(place({ delivery: 'brief' }, true)).toEqual(['A message without a notification, the brief is off']);
    expect(place({ kind: 'task', delivery: 'brief' }, false)).toEqual(['A message in Personal']);
    expect(place({ kind: 'task', atNight: true }, true)).toEqual(['A message in Personal']);
  });

  it('turns one that ended on again, or asks for a new time when its one time has passed', () => {
    const once = { type: 'once', at: NOW - 24 * HOUR } as const;
    expect(wayBack(job({ state: 'ended' }))).toBe('on');
    expect(wayBack(job({ state: 'ended', kind: 'reminder', plan: once }))).toBe('set');
    expect(wayBack(job({ state: 'ended', kind: 'task', plan: once }))).toBeNull();
    expect(wayBack(job({ state: 'paused' }))).toBeNull();
    const onEdit = vi.fn();
    const onToggle = vi.fn();
    const items = [
      job({ id: 'a', state: 'ended' }),
      job({ id: 'b', kind: 'reminder', state: 'ended', plan: once, title: 'Train' }),
    ];
    const view = mount(list({ items, openId: 'a', onEdit, onToggle }));
    click(byRole(view, 'button', ROUTINES.again));
    expect(onToggle).toHaveBeenCalledExactlyOnceWith(items[0], true);
    rerender(list({ items, openId: 'b', onEdit, onToggle }));
    click(byRole(view, 'button', ROUTINES.setAgain));
    expect(onEdit).toHaveBeenCalledExactlyOnceWith(items[1]);
  });

  it('is one card with a title of its own, where each row says its kind', () => {
    const items = [job({ state: 'ended' }), job({ id: 'bins', kind: 'reminder', state: 'ended', title: 'Bins' })];
    const view = mount(list({ items, title: 'Ended earlier' }));
    expect(allByRole(view, 'region').map(accessibleName)).toEqual(['Ended earlier']);
    expect(rowOf(view, 'bins').textContent).toContain(ROUTINES.one.reminder);
  });

  it('opens with its rules and its last runs, each with its reason', () => {
    const onOpenRun = vi.fn();
    const onEdit = vi.fn();
    const item = job({ quote: 'three things to read each morning', tellWhen: 'there is something new' });
    const told = run('2', { why: 'Three articles.' });
    const missed = run('1', { result: 'missed', startedAt: null, endedAt: null, sessionId: null });
    const view = mount(list({ items: [item], openId: 'news', runs: [told, missed], onOpenRun, onEdit }));
    expect(nameOf(view, 'news').getAttribute('aria-expanded')).toBe('true');
    const body = document.getElementById(nameOf(view, 'news').getAttribute('aria-controls')!)!;
    const facts = [...body.querySelectorAll('dl > div')].map((node) => [...node.children].map((it) => it.textContent));
    expect(facts).toEqual([
      [ROUTINES.facts.quote, '“three things to read each morning”'],
      [ROUTINES.facts.reads, ROUTINES.reads.web],
      [ROUTINES.facts.tells, 'When there is something new'],
      [ROUTINES.facts.goes, ROUTINES.goes.message],
      [ROUTINES.facts.stops, ROUTINES.stopsNever],
    ]);
    const rows = [...body.querySelectorAll('ol > li')].map((node) => node.textContent!);
    expect(rows).toHaveLength(2);
    expect(rows[0]).toContain('Three articles.');
    expect(rows[1]).toContain('Missed');
    const details = [...body.querySelectorAll('button')].filter((node) => node.textContent === ROUTINES.runOpen);
    expect(details).toHaveLength(1);
    click(details[0]!);
    expect(onOpenRun).toHaveBeenCalledExactlyOnceWith(told);
    click(byRole(body, 'button', ROUTINES.changeName('Morning reading')));
    expect(onEdit).toHaveBeenCalledExactlyOnceWith(item);
  });

  it('says that the runs load, that there are none, and hides the older ones', () => {
    const view = mount(list({ openId: 'news' }));
    expect(allByRole(view, 'status').map(accessibleName)).toContain(ROUTINES.runsLoading);
    rerender(list({ openId: 'news', runs: [] }));
    expect(view.textContent).toContain(ROUTINES.runsNone);
    rerender(list({ openId: 'news', runs: ['1', '2', '3', '4', '5', '6', '7'].map((id) => run(id)) }));
    expect(view.querySelectorAll('ol > li')).toHaveLength(5);
    click(byRole(view, 'button', ROUTINES.runsMore(2)));
    expect(view.querySelectorAll('ol > li')).toHaveLength(7);
  });

  it('gives focus back to the title when the form of a row closes', () => {
    const form = createElement('input', { 'aria-label': 'Name' });
    const view = mount(list({ openId: 'news', runs: [], editing: { id: 'news', form } }));
    expect(byRole(view, 'button', ROUTINES.changeName('Morning reading'))).toBeNull();
    act(() => view.querySelector<HTMLElement>('input[aria-label="Name"]')!.focus());
    rerender(list({ openId: 'news', runs: [], onEdit: () => {}, editing: null }));
    expect(view.querySelector('input[aria-label="Name"]')).toBeNull();
    expect(document.activeElement).toBe(nameOf(view, 'news'));
  });

  it('gives focus back to the New button when the form of a new one closes', () => {
    const page = (isOpen: boolean): ReactElement =>
      createElement(
        'div',
        null,
        createElement('button', { type: 'button' }, 'New'),
        list({ composer: isOpen ? createElement('input', { 'aria-label': 'Name', autoFocus: true }) : null }),
      );
    const view = mount(page(false));
    act(() => byRole(view, 'button', 'New')!.focus());
    rerender(page(true));
    act(() => view.querySelector<HTMLElement>('input')!.focus());
    rerender(page(false));
    expect(document.activeElement).toBe(byRole(view, 'button', 'New'));
  });

  it('draws the last 14 results as one tab stop, each with its result in words', () => {
    const told = Array.from({ length: 12 }, () => 'told' as const);
    const results = ['failed', ...told, 'quiet', null] as const;
    const ticks = results.map((result, index) => ({ id: `t${index}`, at: NOW - (20 - index) * HOUR, result }));
    const view = mount(list({ items: [job({ ticks, last: run('t13', { why: 'Nothing new.' }) })] }));
    const group = byRole(view, 'group', 'Morning reading, last 14 times: 12 told you, 1 nothing to tell, 1 running')!;
    const shown = [...group.querySelectorAll<HTMLElement>('[data-run]')];
    expect(shown).toHaveLength(14);
    expect(shown.map((node) => node.tabIndex).filter((stop) => stop === 0)).toHaveLength(1);
    act(() => shown[13]!.focus());
    press(shown[13]!, 'ArrowLeft');
    expect(document.activeElement).toBe(shown[12]);
    expect(accessibleName(shown[12]!)).toBe(`Nothing to tell, ${pastText(NOW - 7 * HOUR, NOW)}: Nothing new.`);
    press(shown[12]!, 'Home');
    expect(document.activeElement).toBe(shown[0]);
  });

  it('counts a tick of a monitor as a day', () => {
    const ticks = [
      { id: 'a', at: NOW - 24 * HOUR, result: 'quiet' as const },
      { id: 'b', at: NOW, result: 'told' as const },
    ];
    const target = { type: 'folder' as const, path: '/Users/ada/Documents/Invoices' };
    const item = job({ kind: 'monitor', target, ticks, checkedAt: NOW - 5 * MINUTE });
    const view = mount(list({ items: [item], home: '/Users/ada' }));
    expect(byRole(view, 'group', 'Morning reading, last 2 days: 1 told you, 1 no change')).not.toBeNull();
    expect(byRole(view, 'img', 'No change, yesterday')).not.toBeNull();
    expect(view.textContent).toContain('Watches ~/Documents/Invoices. Sends a message.');
    expect(view.textContent).toContain('Looked 5 min ago');
  });

  it('says a time as people do', () => {
    expect(nextText(NOW, NOW)).toBe('due now');
    expect(nextText(NOW + 20_000, NOW)).toBe('in 1 min');
    expect(nextText(NOW + 2 * HOUR, NOW)).toBe('today at 16:35');
    expect(nextText(atOf(NOW + 72 * HOUR, '08:00'), NOW)).toBe('Friday at 08:00');
    expect(nextText(atOf(NOW + 30 * 24 * HOUR, '08:00'), NOW)).toBe('Thu, Jan 21, 2027 at 08:00');
    expect(pastText(NOW - 12 * MINUTE, NOW)).toBe('12 min ago');
    expect(pastText(NOW - 24 * HOUR, NOW)).toBe('yesterday at 14:35');
    expect(pastText(NOW - 72 * HOUR, NOW)).toBe('Saturday at 14:35');
    expect(pastText(NOW - 10 * 24 * HOUR, NOW)).toBe('Sat, Dec 12 at 14:35');
  });
});

describe('RoutineForm', () => {
  const latest: { draft: RoutineDraft | null } = { draft: null };
  function Page(props: { first: RoutineDraft } & Partial<RoutineFormProps>): ReactElement {
    const { first, ...rest } = props;
    const [value, setValue] = useState(first);
    latest.draft = value;
    return createElement(RoutineForm, {
      now: NOW,
      onSubmit: () => {},
      onCancel: () => {},
      ...rest,
      value,
      onChange: setValue,
    });
  }
  const open = (first: RoutineDraft, props: Partial<RoutineFormProps> = {}): HTMLElement =>
    mount(createElement(Page, { first, ...props }));
  const draft = (): RoutineDraft => latest.draft!;
  const type = (field: Element, text: string): void => {
    const proto = field instanceof HTMLTextAreaElement ? HTMLTextAreaElement : HTMLInputElement;
    act(() => {
      Object.getOwnPropertyDescriptor(proto.prototype, 'value')!.set!.call(field, text);
      field.dispatchEvent(new Event('input', { bubbles: true }));
    });
  };
  const chip = (view: HTMLElement, label: string): HTMLElement =>
    view.querySelector<HTMLElement>(`button[aria-label^="${label}: "]`)!;
  const pick = async (view: HTMLElement, label: string, option: string): Promise<void> => {
    click(chip(view, label));
    await waitFor(() => byRole(document.body, 'listbox', label) !== null);
    const list = byRole(document.body, 'listbox', label)!;
    click(allByRole(list, 'option').find((node) => node.textContent!.startsWith(option))!);
    await waitFor(() => byRole(document.body, 'listbox', label) === null);
  };

  it('reads as one sentence', () => {
    const view = open(emptyRoutineDraft('routine', NOW));
    const text = view.textContent!;
    expect(chip(view, FORM.often).textContent).toBe('Every weekday');
    expect(byRole(view, 'combobox', 'Time 08:00')).not.toBeNull();
    expect(text).toContain(FORM.doThis);
    expect(chip(view, FORM.reads).textContent).toBe('the web');
    expect(chip(view, FORM.tell).textContent).toBe('each time');
    expect(document.activeElement).toBe(byLabel(view, FORM.title));
  });

  it('changes how often with the keyboard and gives focus back to the chip', async () => {
    const view = open(emptyRoutineDraft('routine', NOW));
    click(chip(view, FORM.often));
    await waitFor(() => document.activeElement?.getAttribute('role') === 'option');
    expect(document.activeElement!.textContent).toBe('Every weekday');
    press(document.activeElement!, 'End');
    press(document.activeElement!, 'Enter');
    expect(draft().plan).toEqual({ type: 'every', minutes: 120 });
    await waitFor(() => document.activeElement === chip(view, FORM.often));
    await pick(view, FORM.interval, '4 hours');
    expect(draft().plan).toEqual({ type: 'every', minutes: 240 });
  });

  it('keeps the chosen days when they happen to be the working week', async () => {
    const plan: RoutineDraft['plan'] = {
      type: 'week',
      days: ['mon', 'tue', 'wed', 'thu'],
      time: '09:00',
      every: 1,
      from: '2026-12-21',
    };
    const view = open({ ...emptyRoutineDraft('routine', NOW), plan });
    click(chip(view, FORM.days));
    await waitFor(() => byRole(document.body, 'button', 'Friday') !== null);
    click(byRole(document.body, 'button', 'Friday'));
    expect(draft().plan).toEqual({ ...plan, days: ['mon', 'tue', 'wed', 'thu', 'fri'] });
    expect(chip(view, FORM.often).textContent).toBe('Every week');
    for (const day of ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']) {
      click(byRole(document.body, 'button', day));
    }
    expect(draft().plan).toMatchObject({ days: ['fri'] });
  });

  it('takes a condition in the user’s words, and back', async () => {
    const view = open(emptyRoutineDraft('routine', NOW));
    click(chip(view, FORM.tell));
    await waitFor(() => byRole(document.body, 'listbox', FORM.tell) !== null);
    click(byRole(document.body, 'option', FORM.tellChoice));
    const field = byLabel(document.body, FORM.tellField)!;
    expect(document.activeElement).toBe(field);
    type(field, 'it is under 300 euros');
    expect(draft().tellWhen).toBe('it is under 300 euros');
    press(field, 'Enter');
    await waitFor(() => byRole(document.body, 'listbox', FORM.tell) === null);
    expect(accessibleName(chip(view, FORM.tell))).toBe(`${FORM.tell}: when it is under 300 euros`);
    await pick(view, FORM.tell, 'Each time');
    expect(draft().tellWhen).toBe('');
  });

  it('offers a monitor its targets, and no interval that is too short for them', async () => {
    const view = open(emptyRoutineDraft('monitor', NOW));
    type(byLabel(view, FORM.watchField.page)!, 'https://example.com');
    await pick(view, FORM.watchKind, 'A web search');
    expect(draft()).toMatchObject({ target: { type: 'search', query: '' }, plan: { type: 'every', minutes: 360 } });
    click(chip(view, FORM.interval));
    await waitFor(() => byRole(document.body, 'listbox', FORM.interval) !== null);
    expect(allByRole(document.body, 'option').map((node) => node.textContent)[0]).toBe('Hour');
  });

  it('puts the folder that was picked into the draft as it is by then', async () => {
    let answer: (path: string | null) => void = () => {};
    const onPickFolder = (): Promise<string | null> =>
      new Promise((resolve) => {
        answer = resolve;
      });
    const view = open(retarget(emptyRoutineDraft('monitor', NOW), 'folder'), { onPickFolder });
    expect(chip(view, FORM.reads)).toBeNull();
    click(byRole(view, 'button', FORM.pickFolder));
    type(byLabel(view, FORM.title)!, 'Invoices');
    await act(async () => answer('/Users/ada/Invoices'));
    expect(draft()).toMatchObject({ title: 'Invoices', target: { type: 'folder', path: '/Users/ada/Invoices' } });
  });

  it('asks for what is missing where it is missing, then hands over a tidy draft', () => {
    const onSubmit = vi.fn();
    const view = open(emptyRoutineDraft('task', NOW), { onSubmit });
    expect(view.textContent).toContain(FORM.atOnce);
    const send = byRole(view, 'button', FORM.submit.task);
    click(send);
    expect(byRole(view, 'alert')!.textContent).toContain(FORM.missing.title);
    type(byLabel(view, FORM.title)!, ' Routers ');
    click(send);
    expect(document.activeElement).toBe(byLabel(view, FORM.task));
    type(byLabel(view, FORM.task)!, 'Compare three routers. ');
    press(byLabel(view, FORM.task)!, 'Enter', { metaKey: true });
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith({
      ...emptyRoutineDraft('task', NOW),
      title: 'Routers',
      task: 'Compare three routers.',
      plan: { type: 'once', at: AT_ONCE },
    });
  });

  it('hands over only what a person sets when the draft is a whole job', () => {
    const onSubmit = vi.fn();
    const view = open(job(), { onSubmit, submitLabel: 'Save' });
    click(byRole(view, 'button', 'Save'));
    const keys = Object.keys(onSubmit.mock.calls[0]![0] as RoutineDraft).toSorted();
    expect(keys).toEqual(Object.keys(emptyRoutineDraft('routine', NOW)).toSorted());
  });

  it('closes on Escape only while nothing has changed', () => {
    const onCancel = vi.fn();
    const view = open(emptyRoutineDraft('reminder', NOW), { onCancel });
    const field = byLabel(view, FORM.reminder)!;
    press(field, 'Escape');
    expect(onCancel).toHaveBeenCalledOnce();
    type(field, 'call the school');
    press(field, 'Escape');
    expect(onCancel).toHaveBeenCalledOnce();
  });

  it('does not close on Escape over what was typed before', () => {
    const onCancel = vi.fn();
    const view = open({ ...emptyRoutineDraft('reminder', NOW), title: 'Call' }, { onCancel, isTyped: true });
    press(byLabel(view, FORM.reminder)!, 'Escape');
    expect(onCancel).not.toHaveBeenCalled();
  });

  it('asks for the gap of its template until something is written there', () => {
    const onSubmit = vi.fn();
    const task = 'Find three articles. The topic: ';
    const first = { ...emptyRoutineDraft('routine', NOW), title: 'Reading', task };
    const view = open(first, { onSubmit, gap: { task, asks: 'Write the topic first.' }, autoFocus: 'task' });
    const field = byLabel(view, FORM.task) as HTMLTextAreaElement;
    expect(document.activeElement).toBe(field);
    expect(field.selectionStart).toBe(task.length);
    click(byRole(view, 'button', FORM.submit.routine));
    expect(byRole(view, 'alert')!.textContent).toContain('Write the topic first.');
    expect(onSubmit).not.toHaveBeenCalled();
    type(field, `${task}bees`);
    click(byRole(view, 'button', FORM.submit.routine));
    expect(onSubmit.mock.calls[0]![0]).toMatchObject({ task: `${task}bees` });
  });

  it('reads a condition as a part of its sentence', () => {
    expect(whenText('There is a new paper.')).toBe('when there is a new paper');
    expect(whenText('GPU prices fall')).toBe('when GPU prices fall');
    expect(whenText('It’s sold out')).toBe('when it’s sold out');
    expect(whenText('until the talk is over')).toBe('when the talk is over');
    expect(whenText('Only if it rains.')).toBe('when it rains');
    expect(whenText('Whenever a new issue is out')).toBe('when a new issue is out');
    expect(whenText('As soon as the shop has it again.')).toBe('when the shop has it again');
    expect(whenText('When Berlin has snow')).toBe('when Berlin has snow');
    expect(whenText('only two seats are left')).toBe('when only two seats are left');
    expect(whenText('I am late and so on ...')).toBe('when I am late and so on ...');
  });

  it('has one set of words for what a job tells, reads and stops at', () => {
    const target = { type: 'folder', path: '/a' } as const;
    expect(tellsText({ kind: 'routine', tellWhen: '' })).toBe('Each time');
    expect(tellsText({ kind: 'monitor', tellWhen: 'The price is 5 €.' })).toBe('When the price is 5 €');
    expect(stopsText({ stopWhen: 'if the tickets are gone' })).toBe('When the tickets are gone');
    expect(stopsText({ stopWhen: '' })).toBe('When you turn it off');
    expect(readsText({ reads: 'nothing', target })).toBe('Only what it looks at');
    expect(readsText({ reads: 'nothing', target: null })).toBe('Only this text');
    expect(AGENT_PLAN_WORDS.reads).toEqual(ROUTINES.reads);
  });

  it('puts the place before the condition', () => {
    const own = { ...emptyRoutineDraft('routine', NOW), tellWhen: 'There is something new.' };
    const view = open(own);
    const text = view.textContent!;
    expect(text).toContain(
      'It reads the web and tells me in a message, but not in quiet hours, when there is something new.',
    );
    unmountAll();
    expect(open({ ...own, delivery: 'log' }).textContent).toContain(
      'tells me in Activity only, when there is something new.',
    );
  });

  it('offers no place and no quiet hours for a task: it always tells', () => {
    const onSubmit = vi.fn();
    const old = { ...emptyRoutineDraft('task', NOW), title: 'Routers', task: 'Compare.', atNight: true };
    const view = open({ ...old, delivery: 'brief' }, { onSubmit });
    expect(chip(view, FORM.goes)).toBeNull();
    expect(chip(view, FORM.night)).toBeNull();
    expect(view.textContent).toContain('It reads the web and tells me when it is done.');
    click(byRole(view, 'button', FORM.submit.task));
    expect(onSubmit.mock.calls[0]![0]).toMatchObject({ delivery: 'message', atNight: false });
  });

  it('says what becomes of a result for the brief while the brief is off', async () => {
    const view = open({ ...emptyRoutineDraft('routine', NOW), delivery: 'brief' }, { isBriefOff: true });
    expect(chip(view, FORM.goes).textContent).toBe('in a message without a notification');
    click(chip(view, FORM.goes));
    await waitFor(() => byRole(document.body, 'listbox', FORM.goes) !== null);
    const notes = allByRole(document.body, 'option').map((node) => node.textContent);
    expect(notes[1]).toBe('In the briefA message without a notification, the brief is off');
  });

  it('puts the caret in the day of a month, and says what a short month does only for a monthly plan', async () => {
    const plan = { type: 'month', day: 30, time: '08:00' } as const;
    const view = open({ ...emptyRoutineDraft('reminder', NOW), plan });
    click(chip(view, FORM.monthDay));
    await waitFor(() => byRole(document.body, 'spinbutton', FORM.monthDay) !== null);
    expect(document.activeElement).toBe(byRole(document.body, 'spinbutton', FORM.monthDay));
    expect(document.body.textContent).toContain(FORM.monthDayNote);
    unmountAll();
    const yearly = open({ ...emptyRoutineDraft('reminder', NOW), plan: { ...plan, type: 'year', month: 2 } });
    click(chip(yearly, FORM.monthDay));
    await waitFor(() => byRole(document.body, 'spinbutton', FORM.monthDay) !== null);
    expect(document.body.textContent).not.toContain(FORM.monthDayNote);
  });

  it('counts the characters of a title that is nearly full', () => {
    const view = open({ ...emptyRoutineDraft('routine', NOW), title: 'a'.repeat(72) });
    expect(view.textContent).not.toContain('characters');
    type(byLabel(view, FORM.title)!, 'a'.repeat(80));
    expect(view.textContent).toContain('80 of 80 characters');
  });

  it('names the short intervals of a monitor', async () => {
    const often = async (kind: RoutineDraft['kind']): Promise<string[]> => {
      const view = open(emptyRoutineDraft(kind, NOW));
      click(chip(view, FORM.often));
      await waitFor(() => byRole(document.body, 'listbox', FORM.often) !== null);
      const options = allByRole(document.body, 'option').map((node) => node.textContent!);
      unmountAll();
      return options;
    };
    expect(await often('monitor')).toContain('Every few minutes or hours');
    expect(await often('routine')).toContain('Every few hours');
  });

  it('shows the next times, and a problem in their place', () => {
    const times = [NOW + HOUR, NOW + 25 * HOUR];
    const preview = createElement(NextTimes, { times, now: NOW });
    const view = open(emptyRoutineDraft('routine', NOW), { preview });
    expect(byRole(view, 'status')!.textContent).toBe('Next: today at 15:35 · tomorrow at 15:35');
    unmountAll();
    const other = open(emptyRoutineDraft('routine', NOW), { preview, problem: 'There is no search provider.' });
    expect(byRole(other, 'status')!.textContent).toBe('There is no search provider.');
  });

  it('says the year of a time in another year, the first look, and that the times are old', () => {
    const times = [NOW + HOUR, atOf(NOW + 365 * 24 * HOUR, '08:00')];
    const view = mount(createElement(NextTimes, { times, now: NOW, looksAtOnce: true, isOld: true }));
    expect(view.textContent).toBe('It looks as soon as you add it. Next: today at 15:35 · Wed, Dec 22, 2027 at 08:00');
    expect(view.querySelector('[data-old]')).not.toBeNull();
  });

  it('keeps the words when the kind changes, and a plan that was chosen when the new kind can have it', () => {
    const empty = emptyRoutineDraft('routine', NOW);
    const plan = { type: 'week', days: ['tue'], time: '19:00', every: 1, from: '2026-12-22' } as const;
    const routine: RoutineDraft = {
      ...empty,
      title: 'Bins',
      task: 'Put the bins out',
      plan: { ...plan, days: ['tue'] },
    };
    expect(changeKind(empty, 'reminder', NOW).plan).toEqual(emptyRoutineDraft('reminder', NOW).plan);
    expect(changeKind({ ...routine, delivery: 'brief' }, 'task', NOW).delivery).toBe('message');
    const reminder = changeKind(routine, 'reminder', NOW);
    expect(reminder).toMatchObject({ kind: 'reminder', title: 'Bins', plan: routine.plan, reads: 'nothing' });
    expect(changeKind(reminder, 'routine', NOW)).toEqual(routine);
    expect(changeKind(routine, 'task', NOW).plan).toEqual({ type: 'once', at: AT_ONCE });
    expect(changeKind(routine, 'monitor', NOW)).toMatchObject({ target: { type: 'page' }, plan: { type: 'every' } });
  });

  it('carries the time and the day over from plan to plan', () => {
    const once = planFor('once', { type: 'month', day: 3, time: '09:15' }, NOW);
    expect(once).toEqual({ type: 'once', at: atOf(NOW + 24 * HOUR, '09:15') });
    expect(planFor('weeks', once, NOW)).toEqual({
      type: 'week',
      days: ['wed'],
      time: '09:15',
      every: 2,
      from: '2026-12-22',
    });
    expect(planFor('year', once, NOW)).toEqual({ type: 'year', month: 12, day: 23, time: '09:15' });
    expect(isThisWeek('2026-12-22', NOW)).toBe(true);
    expect(isThisWeek('2026-12-29', NOW)).toBe(false);
    expect(isThisWeek('2026-12-08', NOW)).toBe(true);
  });
});
