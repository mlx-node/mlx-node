/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  ActivityFeed,
  type ActivityFeedProps,
  type FeedChange,
  type FeedItem,
  type FeedRun,
} from '../ui/src/components/arc-x/activity-feed/activity-feed.js';
import { formatClock } from '../ui/src/lib/format.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';
import { waitFor } from './render.js';

afterEach(unmountAll);

const NOW = new Date(2026, 11, 22, 14, 30).getTime();
const HOUR = 3_600_000;

function runItem(id: string, at: number, run: Partial<FeedRun> = {}): FeedItem {
  return {
    id: `run:${id}`,
    at,
    type: 'run',
    title: `Run ${id}`,
    detail: '',
    change: null,
    looks: null,
    run: {
      id,
      jobId: 'job-1',
      kind: 'monitor',
      cause: 'change',
      state: 'done',
      startedAt: at - 12_000,
      endedAt: at,
      result: 'told',
      why: 'The price fell.',
      messageId: 'message-1',
      sessionId: 'session-1',
      model: 'some-model',
      tokens: 1_200,
      sources: [{ title: 'Shop', url: 'https://shop.example/5090' }],
      ...run,
    },
  };
}

function noteItem(id: number, change: Partial<FeedChange> = {}): FeedItem {
  return {
    id: `note:${id}`,
    at: NOW - HOUR,
    type: 'note',
    title: `Note ${id}`,
    detail: '',
    run: null,
    looks: null,
    change: {
      id,
      by: 'writer',
      op: 'add',
      text: `Text ${id}`,
      before: null,
      batch: null,
      undone: false,
      canUndo: true,
      ...change,
    },
  };
}

const feed = (props: Partial<ActivityFeedProps> = {}) =>
  createElement(ActivityFeed, { items: [], filter: 'all', onFilterChange: vi.fn(), now: NOW, ...props });
const titles = (view: HTMLElement): (string | null)[] =>
  [...view.querySelectorAll('[data-id] strong')].map((node) => node.textContent);
const button = (view: HTMLElement, words: string): HTMLButtonElement | undefined =>
  [...view.querySelectorAll('button')].find((node) => node.textContent?.trim() === words);
const head = (view: HTMLElement, id: string): HTMLButtonElement =>
  view.querySelector<HTMLButtonElement>(`[data-id="${id}"] button[aria-expanded]`)!;
const status = (view: HTMLElement): string | null => view.querySelector('p[role="status"]')!.textContent;

describe('ActivityFeed', () => {
  it('groups by local day, newest first, each day a named section', () => {
    const day = 24 * HOUR;
    const view = mount(
      feed({
        items: [NOW, NOW - HOUR, NOW - day, NOW - 5 * day, NOW - 9 * day].map((at) => runItem(String(at), at)),
      }),
    );
    const days = [...view.querySelectorAll('section')].map((section) => ({
      name: document.getElementById(section.getAttribute('aria-labelledby')!)!.textContent,
      rows: section.querySelectorAll('li[data-id]').length,
    }));
    expect(days).toEqual([
      { name: 'Today Dec 22', rows: 2 },
      { name: 'Yesterday Dec 21', rows: 1 },
      { name: 'Thursday Dec 17', rows: 1 },
      { name: 'Sun, Dec 13', rows: 1 },
    ]);
  });

  it('gives each row its kind, what came of it, the reason and the time', () => {
    const view = mount(
      feed({
        items: [runItem('a', NOW), runItem('b', NOW - 1, { result: 'quiet', kind: 'routine', why: 'No news.' })],
      }),
    );
    const [first, second] = [...view.querySelectorAll('li[data-id]')].map((row) => row.textContent);
    expect(first).toContain('Monitor · Told you');
    expect(first).toContain('The price fell.');
    expect(first).toContain(formatClock(NOW));
    expect(second).toContain('Routine · Quiet');
    expect(second).toContain('No news.');
  });

  it('shows the quiet looks of a monitor as one row that leads to it', () => {
    const onOpenJob = vi.fn();
    const looks: FeedItem = {
      id: 'looks:job-1:2026-12-22',
      at: NOW,
      type: 'looks',
      title: 'GPU prices',
      detail: '',
      run: null,
      change: null,
      looks: { jobId: 'job-1', count: 24 },
    };
    const view = mount(feed({ items: [looks], onOpenJob }));
    expect(view.querySelector('[data-id]')!.textContent).toContain('Monitor · Quiet');
    expect(view.querySelector('[data-id]')!.textContent).toContain('Looked 24 times, nothing new.');
    act(() => head(view, looks.id).click());
    act(() => button(view, 'Show the monitor')!.click());
    expect(onOpenJob).toHaveBeenCalledWith('job-1');
  });

  it('opens a run to its cause, model, tokens, sources and buttons', async () => {
    const onOpenMessage = vi.fn();
    const onOpenJob = vi.fn();
    const view = mount(feed({ items: [runItem('a', NOW)], onOpenMessage, onOpenJob }));
    const toggle = head(view, 'run:a');
    expect(view.querySelector('dl')).toBeNull();
    act(() => toggle.click());
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    const facts = [...view.querySelectorAll('dl > div')].map((row) => [
      row.querySelector('dt')!.textContent,
      row.querySelector('dd')!.textContent,
    ]);
    expect(facts).toEqual([
      ['Why it ran', 'Something changed'],
      ['Took', '12.0 s'],
      ['Model', 'some-model'],
      ['Tokens', '1,200'],
    ]);
    expect(view.querySelector('a')!.getAttribute('href')).toBe('https://shop.example/5090');
    act(() => button(view, 'Show the message')!.click());
    act(() => button(view, 'Show the monitor')!.click());
    expect(onOpenMessage).toHaveBeenCalledWith('message-1');
    expect(onOpenJob).toHaveBeenCalledWith('job-1');
    act(() => toggle.click());
    await waitFor(() => view.querySelector('dl') === null);
  });

  it('asks for the steps only when "What it did" opens, and only for a run with a model', () => {
    const renderSteps = vi.fn((run: FeedRun) => createElement('p', null, `Steps of ${run.id}`));
    const view = mount(
      feed({ items: [runItem('a', NOW), runItem('b', NOW - 1, { sessionId: null, model: null })], renderSteps }),
    );
    act(() => head(view, 'run:b').click());
    expect(button(view, 'What it did')).toBeUndefined();
    act(() => head(view, 'run:a').click());
    expect(renderSteps).not.toHaveBeenCalled();
    act(() => button(view, 'What it did')!.click());
    expect(view.textContent).toContain('Steps of a');
  });

  it('hands the steps over to a page that shows them in a sheet of its own', () => {
    const onOpenSteps = vi.fn();
    const view = mount(feed({ items: [runItem('a', NOW)], onOpenSteps }));
    act(() => head(view, 'run:a').click());
    act(() => button(view, 'What it did')!.click());
    expect(onOpenSteps).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ id: 'a' }));
    expect(button(view, 'What it did')!.getAttribute('aria-expanded')).toBeNull();
  });

  it('says why the list did not load: over its old rows, and in place of "nothing" when there are none', () => {
    const problem = createElement('p', null, 'The app is not reachable.');
    const view = mount(feed({ items: [runItem('a', NOW)], problem }));
    expect(titles(view)).toEqual(['Run a']);
    expect(view.textContent).toContain('The app is not reachable.');
    rerender(feed({ items: [], filter: 'failed', problem }));
    expect(view.textContent).toContain('The app is not reachable.');
    expect(view.textContent).not.toContain('Nothing failed.');
  });

  it('shows the old and the new text of an edit', () => {
    const view = mount(feed({ items: [noteItem(1, { op: 'edit', before: 'Eats fish', text: 'Vegetarian' })] }));
    act(() => head(view, 'note:1').click());
    expect(view.textContent).toContain('Before: Eats fish');
    expect(view.textContent).toContain('After: Vegetarian');
  });

  it('undoes a change in place and keeps the focus', async () => {
    const onUndo = vi.fn(async () => undefined);
    const item = noteItem(1);
    const view = mount(feed({ items: [item], onUndo }));
    expect(head(view, 'note:1')).toBeNull();
    const undo = button(view, 'Undo')!;
    undo.focus();
    act(() => undo.click());
    expect(onUndo).toHaveBeenCalledWith(item.change);
    await waitFor(() => button(view, 'Undone') !== undefined);
    expect(document.activeElement).toBe(undo);
    act(() => undo.click());
    expect(onUndo).toHaveBeenCalledTimes(1);
  });

  it('names what each Undo takes back', () => {
    const view = mount(feed({ items: [noteItem(1), noteItem(2)], onUndo: vi.fn(async () => undefined) }));
    const names = [...view.querySelectorAll('button[aria-label]')].map((node) => node.getAttribute('aria-label'));
    expect(names).toEqual(['Undo: Text 1', 'Undo: Text 2']);
  });

  it('takes the Undo away when it cannot work any more, and keeps the focus in the row', () => {
    const onUndo = vi.fn(async () => undefined);
    const view = mount(feed({ items: [noteItem(1)], onUndo }));
    act(() => button(view, 'Undo')!.focus());
    rerender(feed({ items: [noteItem(1, { canUndo: false })], onUndo }));
    expect(button(view, 'Undo')).toBeUndefined();
    expect(view.querySelector('[data-id="note:1"]')!.contains(document.activeElement)).toBe(true);
    rerender(feed({ items: [noteItem(1)], onUndo }));
    expect(button(view, 'Undo')).toBeDefined();
  });

  it('shows why an undo failed and lets the user try again', async () => {
    const onUndo = vi.fn(() => Promise.reject(new Error('The note is gone')));
    const view = mount(feed({ items: [noteItem(1)], onUndo }));
    act(() => button(view, 'Undo')!.click());
    await waitFor(() => view.querySelector('[role="alert"]') !== null);
    expect(view.querySelector('[role="alert"]')!.textContent).toBe('The note is gone');
    act(() => button(view, 'Undo')!.click());
    expect(onUndo).toHaveBeenCalledTimes(2);
    expect(view.querySelector('[role="alert"]')).toBeNull();
    await waitFor(() => view.querySelector('[role="alert"]') !== null);
  });

  it('has no Undo for what is undone or cannot be undone now, or for a run', () => {
    const onUndo = vi.fn(async () => undefined);
    const view = mount(
      feed({
        items: [
          runItem('a', NOW),
          noteItem(1, { undone: true }),
          noteItem(2, { canUndo: false }),
          noteItem(3, { canUndo: undefined }),
        ],
        onUndo,
      }),
    );
    expect(button(view, 'Undo')).toBeUndefined();
    expect(view.querySelector('[data-id="note:1"]')!.textContent).toContain('Undone');
  });

  it('undoes a whole tidy from one of its changes', async () => {
    const onUndoBatch = vi.fn(async () => undefined);
    const view = mount(feed({ items: [noteItem(1, { by: 'tidy', op: 'merge', batch: 'night-1' })], onUndoBatch }));
    act(() => head(view, 'note:1').click());
    act(() => button(view, 'Undo all of this tidy')!.click());
    expect(onUndoBatch).toHaveBeenCalledWith('night-1');
    await waitFor(() => button(view, 'All undone') !== undefined);
  });

  it('offers the Undo of a tidy while one of its changes can be undone', () => {
    const tidied = (id: number, canUndo: boolean): FeedItem =>
      noteItem(id, { by: 'tidy', op: 'edit', before: 'Old', batch: 'night-1', canUndo });
    const onUndoBatch = vi.fn(async () => undefined);
    const view = mount(feed({ items: [tidied(1, false), tidied(2, true)], onUndoBatch }));
    act(() => head(view, 'note:1').click());
    expect(button(view, 'Undo all of this tidy')).toBeDefined();
    rerender(feed({ items: [tidied(1, false), tidied(2, false)], onUndoBatch }));
    expect(button(view, 'Undo all of this tidy')).toBeUndefined();
  });

  it('says that a late run is late, and no reason it does not know', () => {
    const view = mount(feed({ items: [runItem('a', NOW, { cause: 'late' })] }));
    act(() => head(view, 'run:a').click());
    expect(view.querySelector('dl')!.textContent).toContain('Later than planned');
  });

  it('holds new entries behind a pill until they are asked for', () => {
    const first = [runItem('a', NOW - HOUR), runItem('b', NOW - 2 * HOUR)];
    const next = [runItem('d', NOW), runItem('c', NOW - 1), ...first];
    const view = mount(feed({ items: first }));
    rerender(feed({ items: next }));
    expect(titles(view)).toEqual(['Run a', 'Run b']);
    expect(status(view)).toBe('2 new entries');
    const pill = button(view, '2 new')!;
    pill.focus();
    act(() => pill.click());
    expect(titles(view)).toEqual(['Run d', 'Run c', 'Run a', 'Run b']);
    expect(status(view)).toBe('2 new entries shown');
    expect(document.activeElement).toBe(head(view, 'run:d'));
  });

  it('does not call what the user did here new', () => {
    const first = [noteItem(1)];
    const own = { ...noteItem(2, { by: 'person', op: 'forget' }), at: NOW };
    const view = mount(feed({ items: first }));
    rerender(feed({ items: [own, ...first] }));
    expect(button(view, '1 new')).toBeUndefined();
    expect(status(view)).toBe('');
    rerender(feed({ items: [runItem('a', NOW), own, ...first] }));
    act(() => button(view, '1 new')!.click());
    expect(titles(view)).toEqual(['Run a', 'Note 2', 'Note 1']);
    expect(status(view)).toBe('1 new entry shown');
  });

  it('does not hide a run that is on screen and moves up when it ends', () => {
    const view = mount(
      feed({ items: [runItem('a', NOW - HOUR), runItem('b', NOW - 2 * HOUR, { state: 'running', result: null })] }),
    );
    rerender(feed({ items: [runItem('b', NOW), runItem('a', NOW - HOUR)] }));
    expect(titles(view)).toEqual(['Run b', 'Run a']);
  });

  it('shows older pages at once, with no pill', () => {
    const onMore = vi.fn();
    const first = [runItem('a', NOW)];
    const view = mount(feed({ items: first, hasMore: true, onMore }));
    const more = button(view, 'Show earlier')!;
    more.focus();
    act(() => more.click());
    expect(onMore).toHaveBeenCalledTimes(1);
    rerender(feed({ items: [...first, runItem('z', NOW - 50 * HOUR)], hasMore: false, onMore }));
    expect(titles(view)).toEqual(['Run a', 'Run z']);
    expect(status(view)).toBe('');
    expect(document.activeElement!.textContent).toBe('Nothing earlier');
  });

  it('filters by the tabs, and a new filter starts without a pill', () => {
    const onFilterChange = vi.fn();
    const view = mount(feed({ items: [runItem('a', NOW - 1)], onFilterChange, counts: { failed: 2 } }));
    const failed = view.querySelector<HTMLButtonElement>('[data-value="failed"]')!;
    expect(failed.textContent).toBe('Failed2');
    act(() => failed.click());
    expect(onFilterChange).toHaveBeenCalledWith('failed');
    rerender(feed({ items: [], filter: 'failed', loading: true, onFilterChange }));
    expect(status(view)).toBe('Loading');
    expect(titles(view)).toEqual([]);
    rerender(feed({ items: [runItem('f', NOW), runItem('a', NOW - 1)], filter: 'failed', onFilterChange }));
    expect(titles(view)).toEqual(['Run f', 'Run a']);
  });

  it('says what an empty filter means and leads back to all', () => {
    const onFilterChange = vi.fn();
    const view = mount(feed({ filter: 'failed', onFilterChange }));
    expect(view.textContent).toContain('Nothing failed.');
    act(() => button(view, 'Show all')!.click());
    expect(onFilterChange).toHaveBeenCalledWith('all');
    expect(document.activeElement).toBe(view.querySelector('[data-value="all"]'));
    rerender(feed({ onFilterChange }));
    expect(button(view, 'Show all')).toBeUndefined();
  });
});
