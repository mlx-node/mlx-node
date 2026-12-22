/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  OnboardingSurvey,
  type OnboardingAnswers,
  type OnboardingSurveyProps,
} from '../ui/src/components/arc-x/onboarding-survey/onboarding-survey.js';
import { flush, mount, rerender, unmountAll } from './helpers/mount.js';
import { allByRole, byLabel, byRole, press, waitFor } from './render.js';

afterEach(unmountAll);

const defaults: OnboardingAnswers = {
  userName: '',
  language: null,
  wants: ['remind', 'brief'],
  style: 'short',
  brief: { on: true, time: '08:00' },
  quiet: { on: true, from: '22:00', to: '07:00' },
  learn: true,
};
const survey = (over: Partial<OnboardingSurveyProps> = {}) =>
  createElement(OnboardingSurvey, { defaults, notesPlace: '~/.portato/personal', onFinish: () => {}, ...over });

const spoken = (view: HTMLElement): string | null => view.querySelector('[role="status"]')!.textContent;
const question = (view: HTMLElement): string => view.querySelector('[data-step] h2')!.textContent;
const click = (view: HTMLElement, name: string): Promise<void> => press(byRole(view, 'button', name)!);
const go = async (view: HTMLElement, times: number): Promise<void> => {
  for (let i = 0; i < times; i += 1) await click(view, 'Continue');
};
const key = (name: string, over: KeyboardEventInit = {}, target: Element = document.activeElement!): KeyboardEvent => {
  const event = new KeyboardEvent('keydown', { key: name, bubbles: true, cancelable: true, ...over });
  act(() => {
    target.dispatchEvent(event);
  });
  return event;
};
const checked = (view: HTMLElement, role: 'checkbox' | 'radio'): string[] =>
  allByRole(view, role)
    .filter((node) => node.getAttribute('aria-checked') === 'true')
    .map((node) => node.getAttribute('aria-label') ?? '');
const type = (input: HTMLElement, text: string): void => {
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, text);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
};

describe('OnboardingSurvey', () => {
  it('asks five questions and hands over the answers it started from', async () => {
    const onFinish = vi.fn();
    const view = mount(survey({ onFinish }));
    const asked = [question(view)];
    for (let i = 0; i < 4; i += 1) {
      await go(view, 1);
      asked.push(question(view));
    }
    expect(new Set(asked).size).toBe(5);
    expect(onFinish).not.toHaveBeenCalled();
    await click(view, 'Start');
    expect(onFinish).toHaveBeenCalledExactlyOnceWith(defaults);
  });

  it('hands over what was changed', async () => {
    const onFinish = vi.fn();
    const view = mount(survey({ onFinish }));
    type(byLabel(view, 'Your name')!, '  Sam ');
    await go(view, 1);
    await press(byRole(view, 'checkbox', 'Remind')!);
    await press(byRole(view, 'checkbox', 'Watch')!);
    await go(view, 1);
    await press(byRole(view, 'radio', 'Thorough')!);
    await go(view, 1);
    await press(byRole(view, 'switch', 'Morning brief')!);
    await press(allByRole(view, 'combobox').at(-1)!);
    await press(allByRole(view, 'option').find((option) => option.textContent === '06:45')!);
    await go(view, 1);
    await press(byRole(view, 'switch', 'Keep notes from what I type')!);
    await click(view, 'Start');
    expect(onFinish).toHaveBeenCalledExactlyOnceWith({
      userName: 'Sam',
      language: null,
      wants: ['watch', 'brief'],
      style: 'thorough',
      brief: { on: false, time: '08:00' },
      quiet: { on: true, from: '22:00', to: '06:45' },
      learn: false,
    });
  });

  it('goes on with the starting answer after Skip, and never says yes to notes', async () => {
    const onFinish = vi.fn();
    const view = mount(survey({ onFinish, startsAtLogin: true }));
    type(byLabel(view, 'Your name')!, 'Sam');
    await click(view, 'Skip');
    await press(byRole(view, 'checkbox', 'Plan')!);
    await click(view, 'Skip');
    await press(byRole(view, 'radio', 'Warm')!);
    await click(view, 'Skip');
    await press(byRole(view, 'switch', 'Quiet hours')!);
    await press(byRole(view, 'switch', 'Start Portato at login')!);
    await click(view, 'Skip');
    // Its switch stands on, so the button says what it does instead.
    expect(byRole(view, 'button', 'Skip')).toBeNull();
    await click(view, 'Skip, keep no notes');
    expect(onFinish).toHaveBeenCalledExactlyOnceWith({ ...defaults, learn: false });
  });

  it('tells how far it is, and goes on from there', async () => {
    const onProgress = vi.fn<NonNullable<OnboardingSurveyProps['onProgress']>>();
    const view = mount(survey({ onProgress }));
    type(byLabel(view, 'Your name')!, 'Sam');
    await go(view, 2);
    await press(byRole(view, 'radio', 'Warm')!);
    const start = onProgress.mock.lastCall![0];
    expect(start).toEqual({ step: 'style', answers: { ...defaults, userName: 'Sam', style: 'warm' } });
    unmountAll();
    const again = mount(survey({ start }));
    expect(question(again)).toBe('How should I write?');
    expect(checked(again, 'radio')).toEqual(['Warm']);
    await click(again, 'Back');
    await click(again, 'Back');
    expect((byLabel(again, 'Your name') as HTMLInputElement).value).toBe('Sam');
  });

  it('goes back with every answer kept', async () => {
    const view = mount(survey());
    type(byLabel(view, 'Your name')!, 'Sam');
    await go(view, 1);
    await press(byRole(view, 'checkbox', 'Plan')!);
    await go(view, 1);
    await click(view, 'Back');
    await waitFor(() => allByRole(view, 'radio').length === 0);
    expect(checked(view, 'checkbox')).toEqual(['Remind', 'Brief', 'Plan']);
    await click(view, 'Back');
    expect((byLabel(view, 'Your name') as HTMLInputElement).value).toBe('Sam');
    const back = [...view.querySelectorAll('button')].find((node) => node.textContent === 'Back')!;
    expect(back.disabled).toBe(true);
  });

  it('works from the keyboard: Enter goes on, numbers pick, arrows move', async () => {
    const view = mount(survey());
    byLabel(view, 'Your name')!.focus();
    // A number in the name is text.
    expect(key('2').defaultPrevented).toBe(false);
    key('Enter');
    await waitFor(() => allByRole(view, 'checkbox').length === 5);
    expect(document.activeElement!.getAttribute('aria-label')).toBe('Remind');
    key('5');
    expect(checked(view, 'checkbox')).toEqual(['Remind', 'Brief', 'Plan']);
    expect(document.activeElement!.getAttribute('aria-label')).toBe('Plan');
    key('Enter');
    await waitFor(() => allByRole(view, 'radio').length === 3);
    expect(allByRole(view, 'radio').map((node) => node.tabIndex)).toEqual([0, -1, -1]);
    key('ArrowLeft');
    expect(checked(view, 'radio')).toEqual(['Thorough']);
    expect(document.activeElement!.getAttribute('aria-label')).toBe('Thorough');
    await flush();
  });

  it('leaves Enter to the control that has it, to an input method and to shortcuts', async () => {
    const view = mount(survey());
    const name = byLabel(view, 'Your name')!;
    key('Enter', { isComposing: true }, name);
    key('Enter', { metaKey: true }, name);
    key('Enter', { repeat: true }, name);
    expect(question(view)).toBe('What should I call you?');
    await go(view, 3);
    key('Enter', {}, byRole(view, 'switch', 'Morning brief')!);
    key('Enter', {}, allByRole(view, 'combobox')[0]!);
    expect(question(view)).toBe('A brief in the morning?');
  });

  it('asks only the questions it is given, and keeps the default of the others', async () => {
    const onFinish = vi.fn();
    const view = mount(survey({ onFinish, steps: ['name', 'style', 'times', 'consent'] }));
    await go(view, 1);
    expect(spoken(view)).toBe('Question 2 of 4: How should I write?');
    await go(view, 2);
    await click(view, 'Start');
    expect(onFinish).toHaveBeenCalledExactlyOnceWith(defaults);
  });

  it('asks for the language when it has some, and Enter in its menu stays there', async () => {
    const onFinish = vi.fn();
    const languages = [{ value: 'de', label: 'Deutsch' }];
    const view = mount(survey({ onFinish, languages, steps: ['name', 'consent'] }));
    const select = byLabel(view, 'Language of messages')!;
    expect(select.textContent).toContain('Same as this computer');
    act(() => select.focus());
    key('ArrowDown');
    await waitFor(() => allByRole(document.body, 'option').length === 2);
    const german = allByRole(document.body, 'option').find((option) => option.textContent.includes('Deutsch'))!;
    act(() => german.focus());
    key('Enter', {}, german);
    await waitFor(() => allByRole(document.body, 'option').length === 0);
    expect(question(view)).toBe('What should I call you?');
    await go(view, 1);
    await click(view, 'Start');
    expect(onFinish).toHaveBeenCalledExactlyOnceWith({ ...defaults, language: 'de' });
  });

  it('says each new question, and is quiet on load', async () => {
    const view = mount(survey());
    expect(spoken(view)).toBe('');
    await go(view, 1);
    expect(spoken(view)).toBe('Question 2 of 5: What can I help with?');
    expect(byRole(view, 'progressbar')!.getAttribute('aria-valuetext')).toBe('Question 2 of 5');
  });

  it('says where the notes are kept before it asks', async () => {
    const view = mount(survey());
    await go(view, 4);
    expect(view.textContent).toContain('~/.portato/personal');
    expect(view.textContent).toContain('A web search sends its words to your search provider.');
  });

  it('sends once while busy, and offers the answers again after a failure', async () => {
    const onFinish = vi.fn();
    const view = mount(survey({ onFinish }));
    await go(view, 4);
    await click(view, 'Start');
    rerender(survey({ onFinish, busy: true }));
    key('Enter', {}, view.querySelector('section')!);
    await waitFor(() => byRole(view, 'button', 'Start') !== null);
    await click(view, 'Start');
    expect(onFinish).toHaveBeenCalledTimes(1);
    rerender(survey({ onFinish, error: 'This was not saved.' }));
    expect(spoken(view)).toBe('This was not saved.');
    await waitFor(() => byRole(view, 'button', 'Try again') !== null);
    await click(view, 'Try again');
    expect(onFinish.mock.calls).toEqual([[defaults], [defaults]]);
  });
});
