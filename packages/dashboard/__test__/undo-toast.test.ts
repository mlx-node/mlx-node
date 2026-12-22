/**
 * The one toast for deletes: several entries share it, the clock stops for the pointer and the focus, Undo keeps its
 * place when it fails, and the focus goes back to where it came from.
 *
 * @vitest-environment happy-dom
 */
import { act, createElement, useState, type ReactElement } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { UndoToast, type UndoEntry, type UndoToastProps } from '../ui/src/components/arc-x/undo-toast/undo-toast.js';
import { mount, unmountAll } from './helpers/mount.js';
import { skipAnimations } from './render.js';

skipAnimations(true);

const KINDS: UndoToastProps['kinds'] = {
  note: { one: 'note', many: 'notes', done: 'deleted' },
  routine: { one: 'routine', many: 'routines', done: 'deleted' },
  monitor: { one: 'monitor', many: 'monitors', done: 'removed' },
};

const note = (key: string): UndoEntry => ({ key, kind: 'note' });

let add: (...entries: UndoEntry[]) => void = () => undefined;
const onClose = vi.fn<(entries: readonly UndoEntry[]) => void>();
const onUndo = vi.fn<(entries: readonly UndoEntry[]) => Promise<void>>();

function Page(props: Partial<UndoToastProps>): ReactElement {
  const [entries, setEntries] = useState<readonly UndoEntry[]>([]);
  add = (...more) => act(() => setEntries((current) => [...current, ...more]));
  return createElement(
    'main',
    { 'data-scroll-root': '', tabIndex: -1 },
    createElement('button', { id: 'row' }, 'Row'),
    createElement('input', { 'aria-label': 'Field' }),
    createElement(UndoToast, {
      entries,
      kinds: KINDS,
      onUndo,
      onClose: (closed: readonly UndoEntry[]) => {
        onClose(closed);
        setEntries((current) => current.filter((entry) => !closed.includes(entry)));
      },
      ...props,
    }),
  );
}

const status = (): string => document.querySelector('[role="status"]')?.textContent ?? '';
const toast = (): HTMLElement | null => document.querySelector<HTMLElement>('[role="group"]');
const undoButton = (): HTMLButtonElement => {
  const button = toast()?.querySelector('button');
  if (button === null || button === undefined) throw new Error('no Undo button');
  return button;
};
const pass = (ms: number): Promise<void> => act(async () => void (await vi.advanceTimersByTimeAsync(ms)));
const press = (key: string, init: KeyboardEventInit = {}, target: EventTarget = document.body): void =>
  act(() => void target.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init })));

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'performance'] });
  onUndo.mockImplementation(() => Promise.resolve());
});

afterEach(async () => {
  await pass(50);
  unmountAll();
  vi.useRealTimers();
  vi.resetAllMocks();
});

describe('UndoToast', () => {
  it('names what was deleted, one kind and mixed', () => {
    mount(createElement(Page));
    expect(toast()).toBeNull();
    expect(status()).toBe('');
    add(note('a'));
    expect(status()).toMatch(/^Note deleted\. Press (Command|Control) Z or the Undo button to undo\.$/);
    add(note('b'), note('c'));
    expect(status()).toMatch(/^3 notes deleted\./);
    add({ key: 'r', kind: 'routine' });
    expect(status()).toMatch(/^3 notes, 1 routine deleted\./);
    add({ key: 'm', kind: 'monitor' });
    expect(status()).toMatch(/^3 notes deleted, 1 routine deleted, 1 monitor removed\./);
  });

  it('has its own words for several of a kind, and for what Undo gave back', async () => {
    const quiet = {
      one: 'routine',
      many: 'routines',
      done: 'comes with the brief',
      doneMany: 'come with the brief',
      undone: { one: 'Undone. The message stays done.', many: 'Undone. The messages stay done.' },
    };
    mount(createElement(Page, { kinds: { ...KINDS, routine: quiet } }));
    add({ key: 'r', kind: 'routine' });
    expect(status()).toMatch(/^Routine comes with the brief\. /);
    add({ key: 's', kind: 'routine' });
    expect(status()).toMatch(/^2 routines come with the brief\. /);
    act(() => undoButton().click());
    await pass(50);
    expect(status()).toBe('Undone. The messages stay done.');
  });

  it('closes when the time is out, and a new entry gives all of them the whole time again', async () => {
    mount(createElement(Page, { duration: 6_000 }));
    add(note('a'));
    await pass(4_000);
    add(note('b'));
    await pass(4_000);
    expect(onClose).not.toHaveBeenCalled();
    await pass(2_200);
    expect(onClose).toHaveBeenCalledExactlyOnceWith([note('a'), note('b')]);
    expect(status()).toBe('');
    // The same note, brought back elsewhere and deleted again, gets its whole time too.
    add(note('a'));
    await pass(5_000);
    expect(onClose).toHaveBeenCalledTimes(1);
    await pass(1_200);
    expect(onClose).toHaveBeenCalledTimes(2);
  });

  it('stops the clock while the pointer or the focus is on it', async () => {
    mount(createElement(Page));
    add(note('a'));
    act(() => undoButton().focus());
    await pass(20_000);
    expect(onClose).not.toHaveBeenCalled();
    act(() => undoButton().blur());
    await pass(6_200);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('brings back every entry, says so, and leaves', async () => {
    mount(createElement(Page));
    add(note('a'), note('b'));
    act(() => undoButton().click());
    await pass(0);
    expect(onUndo).toHaveBeenCalledExactlyOnceWith([note('a'), note('b')]);
    expect(onClose).toHaveBeenCalledExactlyOnceWith([note('a'), note('b')]);
    expect(status()).toBe('2 notes restored');
    expect(toast()?.querySelector('button')).toBeNull();
    await pass(2_100);
    expect(status()).toBe('');
  });

  it('says "Restoring…" only for a slow undo, and one undo runs at a time', async () => {
    let finish = (): void => undefined;
    onUndo.mockImplementation(() => new Promise((resolve) => (finish = resolve)));
    mount(createElement(Page));
    add(note('a'));
    act(() => undoButton().click());
    expect(status()).toBe('Note deleted');
    await pass(300);
    expect(status()).toBe('Restoring…');
    act(() => undoButton().click());
    expect(onUndo).toHaveBeenCalledTimes(1);
    // Deleted meanwhile: it is not part of this undo and has its own whole time after it.
    add(note('b'));
    await pass(9_000);
    finish();
    await pass(0);
    expect(onClose).toHaveBeenCalledExactlyOnceWith([note('a')]);
    expect(status()).toMatch(/^Note deleted\./);
    await pass(5_500);
    expect(onClose).toHaveBeenCalledTimes(1);
    await pass(700);
    expect(onClose).toHaveBeenLastCalledWith([note('b')]);
  });

  it('keeps Undo when it fails, with a new count-down', async () => {
    onUndo.mockRejectedValueOnce(new Error('offline'));
    mount(createElement(Page));
    add(note('a'));
    await pass(5_000);
    act(() => undoButton().click());
    await pass(0);
    expect(status()).toMatch(/^Could not undo\. Try again\. Press/);
    await pass(5_000);
    expect(onClose).not.toHaveBeenCalled();
    act(() => undoButton().click());
    await pass(0);
    expect(status()).toBe('Note restored');
  });

  it('takes Cmd or Ctrl+Z, but not from a text field or without entries', async () => {
    const page = mount(createElement(Page));
    press('z', { ctrlKey: true });
    expect(onUndo).not.toHaveBeenCalled();
    add(note('a'));
    press('z', { ctrlKey: true }, page.querySelector('input')!);
    press('z');
    press('z', { ctrlKey: true, shiftKey: true });
    expect(onUndo).not.toHaveBeenCalled();
    press('z', { metaKey: true });
    await pass(0);
    expect(onUndo).toHaveBeenCalledTimes(1);
  });

  it('hands the focus back where it came from, or to the page', async () => {
    const page = mount(createElement(Page));
    const row = page.querySelector<HTMLElement>('#row')!;
    add(note('a'));
    act(() => row.focus());
    act(() => undoButton().focus());
    act(() => undoButton().click());
    await pass(0);
    expect(document.activeElement).toBe(row);

    add(note('b'));
    act(() => undoButton().focus());
    row.remove();
    press('Escape', {}, undoButton());
    expect(onClose).toHaveBeenLastCalledWith([note('b')]);
    expect(document.activeElement).toBe(page.querySelector('main'));
  });
});
