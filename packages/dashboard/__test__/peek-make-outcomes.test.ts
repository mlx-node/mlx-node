/**
 * Make's lines kept by the sign-up form's origin and the page's main origin (`ui/src/lib/peek-make-outcomes.ts`), for
 * the Control Panel page's life: a page started over in its tab (the same address typed again: a new guest, a new save
 * line), or the same sign-up page in another tab after the first one closed, is held by the Make started there.
 */

import { readFileSync } from 'node:fs';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { createMakeOutcomes, holdsMake, makeOutcomeAt } from '../ui/src/lib/peek-make-outcomes.js';
import { closeTab, navigateTab, openWebView, webPaneSnapshot } from '../ui/src/lib/web-view.js';

const SHOP = 'https://shop.example.com';
const IDP = 'https://id.example.net';
const saved = { phase: 'saved', kind: 'make', vault: 'Personal', inBook: true, filled: false } as const;
const lost = { phase: 'unknown', kind: 'make' } as const;

afterEach(() => {
  for (const tab of webPaneSnapshot().tabs) closeTab(tab.id);
});

describe('Make outcomes by sign-up form and page origin', () => {
  // Mutation: the guard stays in the page (no store), or begin ignores a lost answer → a second login is made.
  it('holds a Make of a page started over in the tab while the first waits, and after its lost answer until closed', () => {
    openWebView(`${SHOP}/signup`);
    const tab = webPaneSnapshot().active!;
    const store = createMakeOutcomes();
    expect(store.begin(SHOP, SHOP, 'make-1')).toBe(true);
    // The address typed again: the same tab starts its page over (a new guest and a new save line).
    const before = webPaneSnapshot().tabs[0];
    navigateTab(tab, `${SHOP}/signup`);
    const after = webPaneSnapshot().tabs[0];
    expect(after?.id).toBe(tab);
    expect(after?.kind !== 'empty' && before?.kind !== 'empty' && after?.mount !== before?.mount).toBe(true);
    // The new page reads the first Make and is held by it.
    expect(makeOutcomeAt(store.list(), SHOP)?.stage).toEqual({ phase: 'waiting', kind: 'make' });
    expect(store.begin(SHOP, SHOP, 'make-2')).toBe(false);
    // No answer came: 1Password may have saved it, so Make waits for the person.
    store.settle('make-1', lost);
    expect(holdsMake(makeOutcomeAt(store.list(), SHOP))).toBe(true);
    expect(store.begin(SHOP, SHOP, 'make-2')).toBe(false);
    store.close('make-1');
    expect(makeOutcomeAt(store.list(), SHOP)).toBeNull();
    expect(store.begin(SHOP, SHOP, 'make-2')).toBe(true);
  });

  // Mutation: lines kept by tab (r6) → the sign-up page opened again in a new tab shows nothing and makes a second login.
  it('holds a Make of the same sign-up in a new tab after the first tab closed, and shows it the line and the answer', () => {
    openWebView(`${SHOP}/signup`);
    const first = webPaneSnapshot().active!;
    const store = createMakeOutcomes();
    expect(store.begin(IDP, SHOP, 'make-1')).toBe(true);
    closeTab(first);
    openWebView(`${SHOP}/signup`);
    const second = webPaneSnapshot().active!;
    expect(second).not.toBe(first);
    expect(makeOutcomeAt(store.list(), SHOP)?.stage).toEqual({ phase: 'waiting', kind: 'make' });
    expect(store.begin(IDP, SHOP, 'make-2')).toBe(false);
    store.settle('make-1', lost);
    expect(makeOutcomeAt(store.list(), SHOP)?.stage).toEqual(lost);
    expect(store.begin(IDP, SHOP, 'make-2')).toBe(false);
    // The person read the lost line and closed it: Make may go again.
    store.close('make-1');
    expect(store.begin(IDP, SHOP, 'make-2')).toBe(true);
    // An answer that comes while another tab shows the waiting line shows there too.
    store.settle('make-2', saved);
    expect(makeOutcomeAt(store.list(), SHOP)?.stage).toEqual(saved);
    expect(holdsMake(makeOutcomeAt(store.list(), SHOP))).toBe(false);
  });

  it('keeps an answer to be read until the person closes it or a new Make there replaces it; holds no Make then', () => {
    const store = createMakeOutcomes();
    store.begin(SHOP, SHOP, 'a');
    // A waiting Make has no Close.
    store.close('a');
    expect(makeOutcomeAt(store.list(), SHOP)?.key).toBe('a');
    store.settle('a', saved);
    expect(makeOutcomeAt(store.list(), SHOP)?.stage).toEqual(saved);
    expect(holdsMake(makeOutcomeAt(store.list(), SHOP))).toBe(false);
    expect(store.begin(SHOP, SHOP, 'b')).toBe(true);
    expect(store.list().map((one) => one.key)).toEqual(['b']);
    store.settle('b', { phase: 'failed', kind: 'make', code: 'failed' });
    store.close('b');
    expect(store.list()).toEqual([]);
    // An answer for a line no longer kept changes nothing.
    store.settle('b', saved);
    expect(store.list()).toEqual([]);
  });

  it('keeps each form and page origin apart, and shows a page the line that holds Make first', () => {
    const store = createMakeOutcomes();
    expect(store.begin(SHOP, SHOP, 'a')).toBe(true);
    expect(store.begin(IDP, SHOP, 'b')).toBe(true);
    expect(store.begin(IDP, 'https://other.example.com', 'c')).toBe(true);
    expect(store.begin(IDP, IDP, 'd')).toBe(true);
    expect(makeOutcomeAt(store.list(), 'https://other.example.com')?.key).toBe('c');
    expect(makeOutcomeAt(store.list(), IDP)?.key).toBe('d');
    expect(makeOutcomeAt(store.list(), 'https://elsewhere.example.org')).toBeNull();
    store.settle('a', saved);
    store.settle('b', saved);
    expect(makeOutcomeAt(store.list(), SHOP)?.key).toBe('b');
    expect(store.begin(SHOP, SHOP, 'e')).toBe(true);
    store.settle('e', saved);
    store.settle('b', lost);
    expect(makeOutcomeAt(store.list(), SHOP)?.key).toBe('b');
    expect(store.begin(IDP, SHOP, 'f')).toBe(false);
    expect(holdsMake(null)).toBe(false);
  });

  it('tells its readers of each change, and keeps the same list between changes', () => {
    const store = createMakeOutcomes();
    const heard = vi.fn();
    const stop = store.subscribe(heard);
    const empty = store.list();
    expect(store.list()).toBe(empty);
    store.begin(SHOP, SHOP, 'a');
    store.begin(SHOP, SHOP, 'refused');
    store.settle('nothing', saved);
    store.close('a');
    expect(heard).toHaveBeenCalledTimes(1);
    store.settle('a', lost);
    expect(heard).toHaveBeenCalledTimes(2);
    stop();
    store.close('a');
    expect(heard).toHaveBeenCalledTimes(2);
    expect(store.list()).toEqual([]);
  });

  it('is wired so: each Make is kept by form and page origin from start to answer, read by every page there', () => {
    const tab = readFileSync(new URL('../ui/src/shell/web-page.tsx', import.meta.url), 'utf8');
    expect(tab).toContain('const save = usePeekSave(signin, tabId);');
    const hook = tab.slice(tab.indexOf('function usePeekSave('), tab.indexOf('/** The default browser'));
    expect(hook).toContain(
      'const outcomes = useSyncExternalStore(makeOutcomes.subscribe, makeOutcomes.list, makeOutcomes.list);',
    );
    expect(hook).toContain('const carried = makeOutcomeAt(outcomes, mainOrigin);');
    // Make asks the store before anything goes to MAIN, with the key its answer settles.
    const make = hook.slice(
      hook.indexOf('const make = (menu: SignUpMenuModel): void => {'),
      hook.indexOf('const shown ='),
    );
    expect(make).toContain("const key = JSON.stringify(['make', tab, guest, serial.current + 1]);");
    expect(make).toContain('if (!makeOutcomes.begin(form.origin, originRef.current, key)) return;');
    expect(make.indexOf('makeOutcomes.begin(')).toBeLessThan(make.indexOf("start('make', key, '',"));
    expect(make).toContain('return peekMake({ guest, frame: form.frame, origin: form.origin, ...target });');
    // The answer, or none, reaches the store whatever the page did meanwhile (no serial on it).
    expect(hook).toContain("if (kind === 'make') makeOutcomes.settle(key, stage);");
    expect(hook).toContain('(result) => answer(saveAfter(kind, result, title)),');
    expect(hook).toContain("() => answer({ phase: 'unknown', kind }),");
    // Closing the page's own line, or the kept one, closes it in the store.
    expect(hook).toContain('if (line !== null) makeOutcomes.close(line.key);');
    expect(hook).toContain('if (kept !== null && carried !== null) makeOutcomes.close(carried.key);');
    expect(hook).toContain('notice: own ?? kept,');
    // One store for the Control Panel page: every tab reads it.
    const store = readFileSync(new URL('../ui/src/lib/peek-make-outcomes.ts', import.meta.url), 'utf8');
    expect(store).toContain('export const makeOutcomes = createMakeOutcomes();');
  });
});
