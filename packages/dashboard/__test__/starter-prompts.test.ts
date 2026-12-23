/**
 * @vitest-environment happy-dom
 */

import { createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  StarterPrompts,
  type StarterPromptsProps,
} from '../ui/src/components/arc-x/starter-prompts/starter-prompts.js';
import { flush, mount, rerender, unmountAll } from './helpers/mount.js';
import { byRole, press } from './render.js';

afterEach(unmountAll);

const prompt = (group: string, n: number) => ({
  id: `${group}${n}`,
  group,
  title: `${group} ${n}`,
  prompt: `Text of ${group} ${n}`,
});
const base: StarterPromptsProps = {
  title: 'Hello, I am Ada',
  groups: [
    { id: 'remind', label: 'Remind' },
    { id: 'watch', label: 'Watch' },
    { id: 'plan', label: 'Plan' },
  ],
  prompts: [prompt('remind', 1), prompt('remind', 2), prompt('remind', 3), prompt('watch', 1), prompt('watch', 2)],
  count: 2,
  onPick: () => {},
};
const starters = (over: Partial<StarterPromptsProps> = {}) => createElement(StarterPrompts, { ...base, ...over });
const cards = (view: HTMLElement): string[] =>
  [...view.querySelectorAll('ul button')].map((card) => card.getAttribute('aria-label') ?? '');
const spoken = (view: HTMLElement): string | null => view.querySelector('[role="status"]')!.textContent;

describe('StarterPrompts', () => {
  it('hands the pressed prompt to the page', async () => {
    const onPick = vi.fn();
    const view = mount(starters({ onPick }));
    await press(byRole(view, 'button', 'watch 1')!);
    expect(onPick).toHaveBeenCalledExactlyOnceWith(base.prompts[3]);
  });

  it('shows one of each group first', () => {
    const view = mount(starters());
    expect(cards(view)).toEqual(['remind 1', 'watch 1']);
  });

  it('has a tab for each group with a prompt, and shows that group only', async () => {
    const view = mount(starters());
    const tabs = [...view.querySelectorAll<HTMLElement>('[role="group"] button, [role="radio"]')];
    expect([...new Set(tabs.map((tab) => tab.textContent))]).toEqual(['All', 'Remind', 'Watch']);
    await press(tabs.find((tab) => tab.textContent === 'Watch')!);
    expect(cards(view)).toEqual(['watch 1', 'watch 2']);
    // Every prompt of the group is on screen, so there is nothing to shuffle.
    expect(byRole(view, 'button', 'Shuffle')).toBeNull();
  });

  it('goes through all of them before one comes again', async () => {
    const view = mount(starters());
    const seen = [...cards(view)];
    expect(spoken(view)).toBe('');
    await press(byRole(view, 'button', 'Shuffle')!);
    seen.push(...cards(view));
    expect(new Set(seen).size).toBe(4);
    expect(spoken(view)).toBe('Showing other ideas');
    await press(byRole(view, 'button', 'Shuffle')!);
    seen.push(...cards(view));
    expect(new Set(seen).size).toBe(5);
  });

  it('has no tabs for one group and no Shuffle when all fit', () => {
    const view = mount(starters({ prompts: [prompt('remind', 1), prompt('remind', 2)] }));
    expect([...view.querySelectorAll('button')].length).toBe(2);
  });

  it('goes back to every group when the open one has no prompt left', async () => {
    const view = mount(starters());
    const watch = [...view.querySelectorAll<HTMLElement>('button, [role="radio"]')].find(
      (node) => node.textContent === 'Watch',
    )!;
    await press(watch);
    rerender(starters({ prompts: [prompt('remind', 1), prompt('plan', 1)] }));
    expect(cards(view)).toEqual(['remind 1', 'plan 1']);
    await flush();
  });

  it('is the greeting alone with no prompts', () => {
    const view = mount(starters({ prompts: [] }));
    expect(view.querySelector('h2')!.textContent).toBe('Hello, I am Ada');
    expect(view.querySelector('button, ul')).toBeNull();
  });
});
