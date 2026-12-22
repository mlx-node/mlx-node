/** @vitest-environment happy-dom */
import { act, createElement, useState, type ReactElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { ChipGroup, type ChipGroupProps } from '../ui/src/components/arc/chip-group/chip-group.js';
import { flush, mount, unmountAll } from './helpers/mount.js';
import { allByRole, byRole, skipAnimations } from './render.js';

skipAnimations(true);

const OPTIONS = ['Mail', 'Calendar', 'Files', 'Web'].map((label) => ({ value: label.toLowerCase(), label }));
const onValueChange = vi.fn<(value: string[]) => void>();

function Page({ start = [], ...props }: Partial<ChipGroupProps> & { start?: string[] }): ReactElement {
  const [value, setValue] = useState(start);
  return createElement(ChipGroup, {
    label: 'Topics',
    options: OPTIONS,
    value,
    onValueChange: (next) => {
      onValueChange(next);
      setValue(next);
    },
    ...props,
  });
}

const chip = (page: HTMLElement, name: string): HTMLElement => {
  const found = allByRole(page, 'button').find((each) => each.textContent?.includes(name));
  if (found === undefined) throw new Error(`no chip ${name}`);
  return found;
};
const click = (element: HTMLElement): void => act(() => element.click());
const press = (key: string): void =>
  act(() => void document.activeElement?.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true })));

afterEach(async () => {
  await flush();
  unmountAll();
  vi.resetAllMocks();
});

describe('ChipGroup', () => {
  it('toggles several chips, or only one', () => {
    const page = mount(createElement(Page, { start: ['mail'] }));
    expect(byRole(page, 'group', 'Topics')).not.toBeNull();
    expect(chip(page, 'Mail').getAttribute('aria-pressed')).toBe('true');
    click(chip(page, 'Web'));
    expect(onValueChange).toHaveBeenLastCalledWith(['mail', 'web']);
    click(chip(page, 'Mail'));
    expect(onValueChange).toHaveBeenLastCalledWith(['web']);

    const single = mount(createElement(Page, { start: ['mail'], multiple: false }));
    click(chip(single, 'Files'));
    expect(onValueChange).toHaveBeenLastCalledWith(['files']);
    click(chip(single, 'Files'));
    expect(onValueChange).toHaveBeenLastCalledWith([]);
  });

  it('is one tab stop, and the arrow keys move between the chips', () => {
    const page = mount(createElement(Page));
    expect(allByRole(page, 'button').filter((each) => each.tabIndex === 0)).toHaveLength(1);
    act(() => chip(page, 'Mail').focus());
    press('ArrowRight');
    expect(document.activeElement).toBe(chip(page, 'Calendar'));
    press('ArrowLeft');
    expect(document.activeElement).toBe(chip(page, 'Mail'));
    press('End');
    expect(document.activeElement).toBe(chip(page, 'Web'));
  });

  it('folds the rest behind a chip that opens it, and keeps a selected one in view', () => {
    const page = mount(createElement(Page, { start: ['web'], maxVisible: 2 }));
    expect(page.textContent).toContain('Web');
    expect(page.textContent).not.toContain('Files');
    click(chip(page, 'more'));
    expect(page.textContent).toContain('Files');
  });
});
