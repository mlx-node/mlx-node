/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { TimePicker, type TimePickerProps } from '../ui/src/components/arc/time-picker/time-picker.js';
import { mount, unmountAll } from './helpers/mount.js';
import { accessibleName, allByRole, byRole, waitFor } from './render.js';

afterEach(unmountAll);

const picker = (props: Partial<TimePickerProps> = {}) =>
  createElement(TimePicker, { label: 'Time', value: '08:00', format: '24h', ...props });
const press = (node: Element, key: string): void => {
  act(() => void node.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })));
};
const active = (view: HTMLElement): string | null => {
  const id = byRole(view, 'combobox')!.getAttribute('aria-activedescendant');
  return id === null ? null : document.getElementById(id)!.textContent;
};

describe('TimePicker', () => {
  it('is named by its label and its time', () => {
    const view = mount(picker());
    expect(accessibleName(byRole(view, 'combobox', 'Time 08:00')!)).toBe('Time 08:00');
  });

  it('opens at the time it has, and Enter picks the one the arrows went to', () => {
    const onChange = vi.fn();
    const view = mount(picker({ onChange, minuteStep: 5 }));
    const button = byRole(view, 'combobox')!;
    button.focus();
    press(button, 'ArrowDown');
    expect(button.getAttribute('aria-expanded')).toBe('true');
    expect(active(view)).toBe('08:00');
    press(button, 'ArrowDown');
    expect(active(view)).toBe('08:05');
    press(button, 'PageDown');
    expect(active(view)).toBe('09:05');
    press(button, 'Enter');
    expect(onChange).toHaveBeenCalledExactlyOnceWith('09:05');
    expect(button.getAttribute('aria-expanded')).toBe('false');
  });

  it('opens a time between two steps at the nearest step', () => {
    const view = mount(picker({ value: '16:07', minuteStep: 5 }));
    const button = byRole(view, 'combobox')!;
    press(button, 'Enter');
    expect(active(view)).toBe('16:05');
  });

  it('keeps focus on the button and adds no tab stop for its times', () => {
    const view = mount(picker());
    const button = byRole(view, 'combobox')!;
    act(() => button.click());
    const options = allByRole(view, 'option');
    expect(options).toHaveLength(96);
    expect(options.every((option) => option.tabIndex === -1)).toBe(true);
    const down = new MouseEvent('mousedown', { bubbles: true, cancelable: true });
    act(() => void options[0]!.dispatchEvent(down));
    expect(down.defaultPrevented).toBe(true);
  });

  it('closes when focus leaves it', async () => {
    const view = mount(createElement('div', null, picker(), createElement('button', { type: 'button' }, 'After')));
    const button = byRole(view, 'combobox')!;
    button.focus();
    press(button, 'Enter');
    act(() => byRole(view, 'button', 'After')!.focus());
    expect(button.getAttribute('aria-expanded')).toBe('false');
    await waitFor(() => byRole(view, 'listbox') === null);
  });
});
