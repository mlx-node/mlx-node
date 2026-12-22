/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { CatchUp, type CatchUpProps } from '../ui/src/components/arc-x/catch-up/catch-up.js';
import { formatClock, formatDayLong } from '../ui/src/lib/format.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';
import { waitFor } from './render.js';

afterEach(unmountAll);

const AT = new Date(2026, 11, 22, 8, 0).getTime();
const brief = (props: Partial<CatchUpProps> = {}) => createElement(CatchUp, { title: 'Brief', at: AT, ...props });
const button = (view: HTMLElement, words: string): HTMLButtonElement | undefined =>
  [...view.querySelectorAll('button')].find((node) => node.textContent?.includes(words) === true);

describe('CatchUp', () => {
  it('is a region named by its title, with the day and the time', () => {
    const view = mount(brief({ lead: 'The school answers today.' }));
    const region = view.querySelector('section')!;
    expect(document.getElementById(region.getAttribute('aria-labelledby')!)!.textContent).toBe('Brief');
    const time = view.querySelector('time')!;
    expect(time.textContent).toBe(`${formatDayLong(AT)} · ${formatClock(AT)}`);
    expect(new Date(time.dateTime).getTime()).toBe(AT);
    expect(view.textContent).toContain('The school answers today.');
    // A page with a time zone of its own writes the time; the machine-readable one stays.
    rerender(brief({ atText: 'Tomorrow · 16:00' }));
    expect(view.querySelector('time')!.textContent).toBe('Tomorrow · 16:00');
    expect(new Date(view.querySelector('time')!.dateTime).getTime()).toBe(AT);
  });

  it('draws three points, each with its time, and opens the others', () => {
    const points = [1, 2, 3, 4, 5].map((n) => ({ text: `Point ${n}`, when: n === 1 ? 'By 17:00' : null }));
    const view = mount(brief({ points }));
    const items = (): (string | null)[] => [...view.querySelectorAll('li')].map((node) => node.textContent);
    expect(items()).toHaveLength(3);
    expect(items()[0]).toContain('By 17:00');
    const more = button(view, '2 more')!;
    expect(more.getAttribute('aria-expanded')).toBe('false');
    more.focus();
    act(() => more.click());
    expect(items()).toHaveLength(5);
    expect(document.activeElement).toBe(more);
    expect(more.getAttribute('aria-expanded')).toBe('true');
    act(() => more.click());
    expect(items()).toHaveLength(3);
  });

  it('opens what a point is about', () => {
    const onOpen = vi.fn();
    const view = mount(brief({ points: [{ text: 'The price fell', onOpen }, { text: 'Plain' }] }));
    expect(view.querySelectorAll('button')).toHaveLength(1);
    act(() => button(view, 'The price fell')!.click());
    expect(onOpen).toHaveBeenCalledTimes(1);
  });

  it('says that nothing needs the user when there is nothing', () => {
    const view = mount(brief());
    expect(view.textContent).toContain('Nothing needs you today.');
    expect(view.querySelector('ol')).toBeNull();
    rerender(brief({ lead: 'One thing.' }));
    expect(view.textContent).not.toContain('Nothing needs you today.');
  });

  it('mounts the report only while it is open', async () => {
    const view = mount(brief({ lead: 'x', report: createElement('p', null, 'The long text') }));
    const toggle = button(view, 'Full brief')!;
    expect(view.textContent).not.toContain('The long text');
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    act(() => toggle.click());
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(document.getElementById(toggle.getAttribute('aria-controls')!)!.textContent).toBe('The long text');
    act(() => toggle.click());
    await waitFor(() => view.textContent?.includes('The long text') === false);
  });

  it('follows the open prop and reports the press', () => {
    const onReportOpenChange = vi.fn();
    const props = { lead: 'x', report: 'Long', onReportOpenChange };
    const view = mount(brief({ ...props, reportOpen: false }));
    act(() => button(view, 'Full brief')!.click());
    expect(onReportOpenChange).toHaveBeenCalledWith(true);
    expect(view.textContent).not.toContain('Long');
    rerender(brief({ ...props, reportOpen: true }));
    expect(view.textContent).toContain('Long');
  });

  it('shows what happens while it is made, and no report, sources, buttons or old date', () => {
    const view = mount(
      brief({
        making: 'Reading your notes',
        actions: createElement('button', null, 'Done'),
        report: 'Long',
        sources: [{ title: 'A', url: 'https://a.example' }],
      }),
    );
    expect(view.querySelector('section')!.getAttribute('aria-busy')).toBe('true');
    expect(view.textContent).toContain('Reading your notes');
    expect(view.querySelector('time, a, button')).toBeNull();
    expect(view.textContent).not.toContain('Nothing needs you today.');
    rerender(brief({ making: null, lead: 'Ready now' }));
    expect(view.querySelector('section')!.getAttribute('aria-busy')).toBeNull();
    expect(view.textContent).toContain('Ready now');
  });

  it('has the sources and the actions of the caller', () => {
    const view = mount(
      brief({
        lead: 'x',
        sources: [{ title: 'A page', url: 'https://a.example/1' }],
        actions: createElement('button', { type: 'button' }, 'Done'),
      }),
    );
    expect(view.querySelector('a')!.getAttribute('href')).toBe('https://a.example/1');
    expect(button(view, 'Done')).toBeDefined();
  });

  it('keeps the words and the spaces of a brief that has just arrived', () => {
    const view = mount(
      brief({ fresh: true, lead: 'One thing matters', points: [{ text: 'Call the school', when: 'By 17:00' }] }),
    );
    for (const words of ['One thing matters', 'Call the school', 'By 17:00']) expect(view.textContent).toContain(words);
  });
});
