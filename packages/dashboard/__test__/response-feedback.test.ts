/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  ResponseFeedback,
  type ResponseFeedbackProps,
} from '../ui/src/components/arc-x/response-feedback/response-feedback.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';
import { byRole, press, waitFor } from './render.js';

afterEach(unmountAll);

const base: ResponseFeedbackProps = {
  choices: [
    { value: 'brief', label: 'Put these in the brief' },
    { value: 'off', label: 'Stop these' },
  ],
  state: 'idle',
  onSend: () => {},
  outcome: 'These come with the brief from now on.',
  doneLabel: 'Comes with the brief',
};
const feedback = (over: Partial<ResponseFeedbackProps> = {}) => createElement(ResponseFeedback, { ...base, ...over });
const spoken = (view: HTMLElement): string | null => view.querySelector('[role="status"]')!.textContent;
const less = (view: HTMLElement): HTMLElement | null => byRole(view, 'button', 'Less of this');

describe('ResponseFeedback', () => {
  it('sends at once when there is one choice, and asks nothing', async () => {
    const onSend = vi.fn();
    const view = mount(feedback({ choices: [base.choices[0]!], onSend }));
    expect(less(view)!.hasAttribute('aria-expanded')).toBe(false);
    await press(less(view)!);
    expect(onSend).toHaveBeenCalledExactlyOnceWith('brief');
    expect(view.textContent).not.toContain('What should change?');
  });

  it('opens its question under the row and sends the choice', async () => {
    const onSend = vi.fn();
    const view = mount(feedback({ onSend }));
    await press(less(view)!);
    expect(less(view)!.getAttribute('aria-expanded')).toBe('true');
    expect(byRole(view, 'group', 'What should change?')).not.toBeNull();
    await press(byRole(view, 'button', 'Stop these')!);
    expect(onSend).toHaveBeenCalledExactlyOnceWith('off');
  });

  it('takes no second choice while one is on its way', async () => {
    const onSend = vi.fn();
    const view = mount(feedback({ onSend }));
    await press(less(view)!);
    await press(byRole(view, 'button', 'Stop these')!);
    rerender(feedback({ onSend, state: 'sending' }));
    await press(byRole(view, 'button', 'Put these in the brief')!);
    expect(onSend).toHaveBeenCalledTimes(1);
  });

  it('goes to the first choice from the keyboard, and Escape gives the focus back', async () => {
    const view = mount(feedback());
    less(view)!.focus();
    // A click from a key has no pointer detail.
    await press(less(view)!);
    expect(document.activeElement!.textContent).toBe('Put these in the brief');
    act(() => {
      document.activeElement!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    });
    expect(document.activeElement).toBe(less(view));
    await waitFor(() => !view.textContent!.includes('What should change?'));
  });

  it('keeps the choice after a failure and sends it again', async () => {
    const onSend = vi.fn();
    const view = mount(feedback({ onSend }));
    await press(less(view)!);
    await press(byRole(view, 'button', 'Stop these')!);
    rerender(feedback({ onSend, state: 'failed' }));
    expect(spoken(view)).toBe("Couldn't save this");
    await press(byRole(view, 'button', 'Try again')!);
    expect(onSend.mock.calls).toEqual([['off'], ['off']]);
  });

  it('shows a failure that was there before it came on screen, and sends that choice again', async () => {
    const onSend = vi.fn();
    const view = mount(feedback({ choices: [base.choices[0]!], state: 'failed', onSend }));
    expect(view.textContent).toContain("Couldn't save this");
    await press(byRole(view, 'button', 'Try again')!);
    expect(onSend).toHaveBeenCalledExactlyOnceWith('brief');
  });

  it('says thanks, folds, and leaves the result and Undo in the row', async () => {
    const onUndo = vi.fn();
    const view = mount(feedback({ onUndo }));
    await press(less(view)!);
    rerender(feedback({ onUndo, state: 'done', thanksHold: 20 }));
    expect(spoken(view)).toBe('Thanks. These come with the brief from now on.');
    const thanks = (): boolean => view.querySelector('[data-state="done"] [id$="-panel"]') !== null;
    expect(thanks()).toBe(true);
    await waitFor(() => !thanks());
    expect(less(view)).toBeNull();
    expect(view.textContent).toContain('Comes with the brief');
    await press(byRole(view, 'button', 'Undo')!);
    expect(onUndo).toHaveBeenCalledTimes(1);
  });

  it('is quiet for a message that was answered before', () => {
    const view = mount(feedback({ state: 'done' }));
    expect(spoken(view)).toBe('');
    expect(view.textContent).toBe('Comes with the brief');
  });
});
