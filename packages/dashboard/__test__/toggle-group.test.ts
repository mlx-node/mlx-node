/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { ToggleGroup, type ToggleGroupProps } from '../ui/src/components/arc/toggle-group/toggle-group.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';
import { allByRole, byRole } from './render.js';

afterEach(unmountAll);

const days = ['Mon', 'Tue', 'Wed'];
const items = days.map((day) => createElement(ToggleGroup.Item, { key: day, value: day, children: day }));
const group = (props: Omit<ToggleGroupProps, 'children' | 'label'>) =>
  createElement(ToggleGroup, { label: 'Days', children: items, ...props } as ToggleGroupProps);
const press = (key: string): void => {
  act(
    () =>
      void document.activeElement!.dispatchEvent(
        new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }),
      ),
  );
};

describe('ToggleGroup', () => {
  it('turns each option on and off by itself', () => {
    const onValueChange = vi.fn();
    const view = mount(group({ type: 'multiple', value: ['Mon', 'Wed'], onValueChange }));
    expect(byRole(view, 'group', 'Days')).not.toBeNull();
    expect(allByRole(view, 'button').map((node) => node.getAttribute('aria-pressed'))).toEqual([
      'true',
      'false',
      'true',
    ]);
    act(() => byRole(view, 'button', 'Mon')!.click());
    act(() => byRole(view, 'button', 'Tue')!.click());
    expect(onValueChange.mock.calls).toEqual([[['Wed']], [['Mon', 'Wed', 'Tue']]]);
  });

  it('is one tab stop, and the arrows go round', () => {
    const view = mount(group({ type: 'multiple', value: ['Tue'] }));
    const buttons = allByRole(view, 'button');
    expect(buttons.map((node) => node.tabIndex)).toEqual([-1, 0, -1]);
    act(() => buttons[1]!.focus());
    press('ArrowRight');
    expect(document.activeElement).toBe(buttons[2]);
    press('ArrowRight');
    expect(document.activeElement).toBe(buttons[0]);
    press('End');
    expect(document.activeElement).toBe(buttons[2]);
    expect(buttons.map((node) => node.tabIndex)).toEqual([-1, -1, 0]);
  });

  it('with one choice is a radio group that keeps the choice', () => {
    const onValueChange = vi.fn();
    const view = mount(group({ value: 'Mon', onValueChange }));
    expect(byRole(view, 'radiogroup', 'Days')).not.toBeNull();
    act(() => byRole(view, 'radio', 'Mon')!.click());
    expect(onValueChange).not.toHaveBeenCalled();
    act(() => byRole(view, 'radio', 'Tue')!.click());
    expect(onValueChange).toHaveBeenCalledExactlyOnceWith('Tue');
    rerender(group({ value: 'Tue', disabled: true, onValueChange }));
    expect(allByRole(view, 'radio').every((node) => (node as HTMLButtonElement).disabled)).toBe(true);
  });
});
