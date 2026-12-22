/**
 * @vitest-environment happy-dom
 */

import { createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  NotificationPreferences,
  type NotificationPreferencesProps,
} from '../ui/src/components/arc-x/notification-preferences/notification-preferences.js';
import { flush, mount, rerender, unmountAll } from './helpers/mount.js';
import { accessibleName, allByRole, byLabel, byRole, press, waitFor } from './render.js';

afterEach(unmountAll);

const value = { quiet: { on: true, from: '22:00', to: '07:10' }, perDay: 8, showWords: false };
const base: NotificationPreferencesProps = {
  value,
  onChange: () => {},
  preview: { app: 'Portato', mark: null, title: 'Ada', text: 'The price went down.', fixed: 'Something changed' },
};
const rows = (over: Partial<NotificationPreferencesProps> = {}) =>
  createElement(NotificationPreferences, { ...base, ...over });
const spoken = (view: HTMLElement): string | null => view.querySelector('[role="status"]')!.textContent;
const toggle = (view: HTMLElement, name: string): HTMLButtonElement =>
  byRole(view, 'switch', name) as HTMLButtonElement;
const times = (view: HTMLElement): HTMLElement[] =>
  allByRole(byRole(view, 'group', 'Quiet hours') ?? document.createElement('div'), 'combobox');

describe('NotificationPreferences', () => {
  it('sends the whole quiet hours when one part of them changes', async () => {
    const onChange = vi.fn();
    const view = mount(rows({ onChange }));
    await press(toggle(view, 'Quiet hours'));
    expect(onChange).toHaveBeenLastCalledWith({ quiet: { on: false, from: '22:00', to: '07:10' } });
    await press(times(view)[0]!);
    await press(allByRole(view, 'option').find((option) => option.textContent === '21:30')!);
    expect(onChange).toHaveBeenLastCalledWith({ quiet: { on: true, from: '21:30', to: '07:10' } });
  });

  it('shows a time that is between two steps as it is', () => {
    const view = mount(rows());
    expect(times(view).map(accessibleName)).toEqual(['From 22:00', 'to 07:10']);
  });

  it('hides the times while quiet hours are off', async () => {
    const view = mount(rows());
    rerender(rows({ value: { ...value, quiet: { ...value.quiet, on: false } } }));
    await waitFor(() => times(view).length === 0);
    expect(toggle(view, 'Quiet hours').getAttribute('aria-checked')).toBe('false');
  });

  it('shows a limit that is not among the choices, and 0 as no limit', async () => {
    const view = mount(rows({ value: { ...value, perDay: 7 } }));
    expect(byLabel(view, 'Notifications a day')!.textContent).toContain('7');
    rerender(rows({ value: { ...value, perDay: 0 } }));
    expect(byLabel(view, 'Notifications a day')!.textContent).toContain('No limit');
    await flush();
  });

  it('previews the fixed words, or the message when that is on', async () => {
    const onChange = vi.fn();
    const view = mount(rows({ onChange }));
    expect(view.textContent).toContain('Something changed');
    expect(view.textContent).not.toContain('The price went down.');
    await press(toggle(view, 'Show the message in a notification'));
    expect(onChange).toHaveBeenLastCalledWith({ showWords: true });
    rerender(rows({ onChange, value: { ...value, showWords: true } }));
    await waitFor(() => !view.textContent!.includes('Something changed'));
    expect(view.textContent).toContain('The price went down.');
  });

  it('has no row for the words when the page has none', () => {
    const { quiet, perDay } = value;
    const view = mount(rows({ value: { quiet, perDay } }));
    expect(allByRole(view, 'switch').length).toBe(1);
    expect(view.textContent).not.toContain('Something changed');
  });

  it('says that a change is saved, and is quiet on load', async () => {
    const view = mount(rows({ save: 'saved' }));
    expect(spoken(view)).toBe('');
    await press(toggle(view, 'Quiet hours'));
    rerender(rows({ save: 'saving' }));
    expect(spoken(view)).toBe('');
    rerender(rows({ save: 'saved' }));
    expect(spoken(view)).toBe('Saved');
  });

  it('says that a change is not kept and offers to try again', async () => {
    const onRetry = vi.fn();
    const view = mount(rows({ onRetry }));
    rerender(rows({ onRetry, save: 'failed' }));
    expect(spoken(view)).toContain("Couldn't save");
    await press(byRole(view, 'button', 'Try again')!);
    expect(onRetry).toHaveBeenCalledTimes(1);
    rerender(rows({ onRetry, save: 'saving' }));
    await waitFor(() => byRole(view, 'button', 'Try again') === null);
  });

  it('changes nothing while the settings are not known', async () => {
    const onChange = vi.fn();
    const view = mount(rows({ onChange, value: null }));
    expect(allByRole(view, 'switch').every((node) => (node as HTMLButtonElement).disabled)).toBe(true);
    await press(toggle(view, 'Quiet hours'));
    expect(onChange).not.toHaveBeenCalled();
  });
});
