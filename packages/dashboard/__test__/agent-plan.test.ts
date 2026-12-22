/**
 * @vitest-environment happy-dom
 */

import { createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { AgentPlan, type AgentPlanProps } from '../ui/src/components/arc-x/agent-plan/agent-plan.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';
import { accessibleName, byRole, press, waitFor } from './render.js';

afterEach(unmountAll);

const HOUR = 3_600_000;
const T0 = new Date(2026, 11, 23, 8, 0).getTime();

const base: AgentPlanProps = {
  kind: 'monitor',
  title: 'Watch the GPU price',
  task: 'Open the page.\nSay the old price and the new price.',
  when: 'Every hour',
  next: [T0, T0 + HOUR, T0 + 2 * HOUR, T0 + 3 * HOUR],
  target: 'https://shop.example/gpu',
  reads: 'web',
  tellWhen: 'when the price is under 900',
  stopWhen: '',
  state: 'waiting',
  onTurnOn: () => {},
  onChange: () => {},
  onNotNow: () => {},
};
const plan = (over: Partial<AgentPlanProps> = {}) => createElement(AgentPlan, { ...base, ...over });
const spoken = (view: HTMLElement): string | null => view.querySelector('[role="status"]')!.textContent;
const facts = (view: HTMLElement): Record<string, string> =>
  Object.fromEntries(
    [...view.querySelectorAll('dt')].map((term) => [term.textContent, term.nextElementSibling!.textContent]),
  );
const button = (view: HTMLElement, name: string): HTMLButtonElement | null =>
  byRole(view, 'button', name) as HTMLButtonElement | null;

describe('AgentPlan', () => {
  it('says the whole plan: the task, when, what it reads, when it tells and when it stops', () => {
    const view = mount(plan());
    expect(accessibleName(view.querySelector('article')!)).toBe('Watch the GPU price');
    expect(view.textContent).toContain('Open the page.\nSay the old price and the new price.');
    const said = facts(view);
    expect(said['When']).toContain('Every hour');
    expect(said['Looks at']).toBe('https://shop.example/gpu');
    expect(said['Reads']).toBe('The web, not your notes');
    expect(said['Tells you']).toBe('When the price is under 900');
    expect(said['Stops']).toBe('When you turn it off');
  });

  it('starts a condition with a capital', () => {
    const said = facts(mount(plan({ tellWhen: 'when the price is under 900', stopWhen: 'when I bought it' })));
    expect(said['Tells you']).toBe('When the price is under 900');
    expect(said['Stops']).toBe('When I bought it');
  });

  it('says that a job with no web and no notes still reads what it looks at', () => {
    const view = mount(plan({ reads: 'nothing', target: '~/Downloads' }));
    expect(facts(view)['Reads']).toBe('Only what it looks at');
    rerender(plan({ reads: 'nothing', target: null }));
    expect(facts(view)['Reads']).toBe('Only this text');
  });

  it('shows the next three times and no more', () => {
    const view = mount(plan());
    const times = [...view.querySelectorAll('time')].map((time) => Date.parse(time.dateTime));
    expect(times).toEqual([T0, T0 + HOUR, T0 + 2 * HOUR]);
  });

  it('hands each answer to its own callback', async () => {
    const calls = { onTurnOn: vi.fn(), onChange: vi.fn(), onNotNow: vi.fn() };
    const view = mount(plan(calls));
    await press(button(view, 'Turn on')!);
    expect(Object.values(calls).map((call) => call.mock.calls.length)).toEqual([1, 0, 0]);
    await press(button(view, 'Change')!);
    await press(button(view, 'Not now')!);
    expect(Object.values(calls).map((call) => call.mock.calls.length)).toEqual([1, 1, 1]);
  });

  it('takes one answer at a time', async () => {
    const calls = { onTurnOn: vi.fn(), onChange: vi.fn(), onNotNow: vi.fn() };
    const view = mount(plan({ ...calls, busy: 'turn-on' }));
    for (const name of ['Turn on', 'Change', 'Not now']) await press(button(view, name)!);
    expect(Object.values(calls).every((call) => call.mock.calls.length === 0)).toBe(true);
  });

  it('keeps Turn on off while the plan cannot work, and says why', () => {
    const view = mount(plan({ problem: 'No search provider is set up.' }));
    const turnOn = button(view, 'Turn on')!;
    expect(turnOn.disabled).toBe(true);
    expect(document.getElementById(turnOn.getAttribute('aria-describedby')!)!.textContent).toBe(
      'No search provider is set up.',
    );
    expect(button(view, 'Change')!.disabled).toBe(false);
    expect(spoken(view)).toBe('');
  });

  it('says a failed answer and lets the user try again', async () => {
    const onTurnOn = vi.fn();
    const view = mount(plan({ onTurnOn }));
    rerender(plan({ onTurnOn, error: 'This was not saved.' }));
    expect(spoken(view)).toBe('This was not saved.');
    await press(button(view, 'Turn on')!);
    expect(onTurnOn).toHaveBeenCalledTimes(1);
  });

  it('moves the focus to what happened, and says it once', async () => {
    const onOpen = vi.fn();
    const view = mount(plan({ onOpen }));
    expect(spoken(view)).toBe('');
    button(view, 'Turn on')!.focus();
    rerender(plan({ onOpen, state: 'on' }));
    await waitFor(() => button(view, 'Turn on') === null);
    expect(document.activeElement!.textContent).toContain('On. Next:');
    expect(spoken(view)).toContain('Watch the GPU price: On.');
    await press(button(view, 'Open')!);
    expect(onOpen).toHaveBeenCalledTimes(1);
  });

  it('leaves the focus alone when it is elsewhere', async () => {
    const view = mount(plan());
    rerender(plan({ state: 'on' }));
    await waitFor(() => button(view, 'Turn on') === null);
    expect(document.activeElement).toBe(document.body);
  });

  it('folds a plan that was put away, still readable, and takes it back', async () => {
    const onUndo = vi.fn();
    const view = mount(plan({ onUndo }));
    rerender(plan({ onUndo, state: 'discarded' }));
    await waitFor(() => view.querySelector('dl') === null);
    const show = button(view, 'Show plan')!;
    expect(show.getAttribute('aria-expanded')).toBe('false');
    await press(show);
    expect(facts(view)['Tells you']).toBe('When the price is under 900');
    // The times of a plan that will not run are not promised.
    expect(view.querySelector('time')).toBeNull();
    expect(button(view, 'Hide plan')!.getAttribute('aria-expanded')).toBe('true');
    await press(button(view, 'Undo')!);
    expect(onUndo).toHaveBeenCalledTimes(1);
  });

  it('shows the old value under each one that a change moves, and only there, until it is answered', () => {
    const was = { ...base, when: 'Every day at 08:00', tellWhen: '', target: null, reads: 'nothing' as const };
    const view = mount(plan({ was }));
    const said = facts(view);
    expect(said['When']).toMatch(/Now: Every day at 08:00$/);
    expect(said['Tells you']).toBe('When the price is under 900Now: Each time');
    // Without a target it read its text alone.
    expect(said['Reads']).toBe('The web, not your notesNow: Only this text');
    expect(said['Stops']).toBe('When you turn it off');
    expect(view.querySelector('header')!.textContent).not.toContain('Now:');
    rerender(plan({ was, state: 'on' }));
    expect(view.textContent).not.toContain('Now:');
  });

  it('writes its times in the words of the caller, and has no Change button without a way to change it', () => {
    const view = mount(plan({ timeText: (at) => `T+${(at - T0) / HOUR}`, onChange: undefined }));
    expect([...view.querySelectorAll('time')].map((node) => node.textContent)).toEqual(['T+0', 'T+1', 'T+2']);
    expect(button(view, 'Change')).toBeNull();
    rerender(plan({ timeText: (at) => `T+${(at - T0) / HOUR}`, state: 'on' }));
    expect(spoken(view)).toContain('T+0');
  });

  it('offers no answer on a plan that a newer one replaced', () => {
    const view = mount(plan({ state: 'replaced', onUndo: () => {}, onOpen: () => {} }));
    const names = [...view.querySelectorAll('button')].map((node) => node.textContent);
    expect(view.textContent).toContain('Replaced by a newer plan');
    expect(names).toEqual(['Show plan']);
  });
});
