/** @vitest-environment happy-dom */

import { act, createElement } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { ApiCall } from '../src/runtime.js';
import { storeText } from '../ui/src/lib/gmail-view.js';
import { PROVIDERS } from '../ui/src/lib/providers-strings.js';
import type { ProviderId, ProviderState, ProvidersResponse } from '../ui/src/lib/providers-types.js';
import {
  BILLING_PAGES,
  chatLines,
  checkAllTakes,
  checkKeyFormat,
  crawlerOffNote,
  fill,
  KEY_PAGES,
  keychainLocks,
  progressOf,
} from '../ui/src/lib/providers-view.js';
import { toast } from '../ui/src/lib/toast.js';
import Providers from '../ui/src/pages/providers.js';
import {
  accessibleName,
  allByRole,
  byRole,
  deferred,
  renderPage,
  type RenderedPage,
  sequence,
  STUB_FAILURE,
  stubApi,
  stubError,
  waitFor,
} from './render.js';

/** A key no test may find anywhere after the one PUT that carries it. */
const MARKER = 'mk-live-9F3cA7e21Bd4X0qZ';

function provider(id: ProviderId, over: Partial<ProviderState> = {}): ProviderState {
  const configured = over.configured ?? false;
  const selected = over.selected ?? false;
  return {
    id,
    auth: id === 'duckduckgo' ? 'none' : 'key',
    role: id === 'firecrawl' ? 'crawl' : 'search',
    configured,
    linked: false,
    check: configured ? 'ok' : null,
    checkedAt: configured ? Date.now() - 120_000 : null,
    selected,
    facts: null,
    ...over,
  };
}

interface Setup {
  search?: ProvidersResponse['search'];
  firecrawl?: boolean;
  configured?: ProviderId[];
  over?: Partial<Record<ProviderId, Partial<ProviderState>>>;
  keychain?: ProvidersResponse['keychain'];
  applyPending?: boolean;
}

function response(setup: Setup = {}): ProvidersResponse {
  const search = setup.search ?? null;
  const firecrawl = setup.firecrawl ?? false;
  const configured = new Set<ProviderId>(setup.configured ?? []);
  configured.add('duckduckgo');
  if (search !== null) configured.add(search);
  if (firecrawl) configured.add('firecrawl');
  const ids: ProviderId[] = ['duckduckgo', 'exa', 'deepseek', 'brave', 'firecrawl'];
  return {
    search,
    firecrawl,
    fetch: firecrawl ? 'firecrawl' : search === 'duckduckgo' ? 'direct' : search,
    providers: ids.map((id) =>
      provider(id, {
        configured: configured.has(id),
        selected: id === 'firecrawl' ? firecrawl : search === id,
        ...setup.over?.[id],
      }),
    ),
    chatSkill: { installed: true },
    keychain: setup.keychain ?? 'ok',
    applyPending: setup.applyPending ?? false,
    vanished: null,
  };
}

let page: RenderedPage | undefined;
let dispose: (() => void) | undefined;
afterEach(() => {
  page?.unmount();
  dispose?.();
  page = undefined;
  dispose = undefined;
  vi.restoreAllMocks();
});

async function open(routes: Record<string, unknown>, until: string, calls: ApiCall[] = []): Promise<RenderedPage> {
  dispose = stubApi(routes, { onCall: (call) => calls.push(call) });
  page = await renderPage(createElement(MemoryRouter, null, createElement(Providers)), (text) => text.includes(until));
  return page;
}

function card(name: string): HTMLElement {
  const found = page!.container.querySelector<HTMLElement>(`section[aria-label="${name}"]`);
  if (found === null) throw new Error(`no card ${name}`);
  return found;
}

/** The text a user sees: a swapped-out form or key row stays laid out, but hidden and inert. */
function shownText(scope: Element): string {
  const copy = scope.cloneNode(true) as Element;
  for (const hidden of copy.querySelectorAll('[inert]')) hidden.remove();
  return copy.textContent ?? '';
}

/** Buttons a user can reach: a swapped-out form or key row stays laid out, but hidden and inert. */
function reachable(scope: ParentNode): HTMLButtonElement[] {
  return [...scope.querySelectorAll('button')].filter((b) => b.closest('[inert]') === null);
}

function button(scope: ParentNode, label: string): HTMLButtonElement {
  const found = reachable(scope).find((b) => accessibleName(b) === label);
  if (found === undefined) throw new Error(`no button ${label}`);
  return found;
}

function maybeButton(scope: ParentNode, label: string): HTMLButtonElement | undefined {
  return reachable(scope).find((b) => accessibleName(b) === label);
}

async function typeInto(input: HTMLInputElement, value: string): Promise<void> {
  await act(async () => {
    Reflect.set(HTMLInputElement.prototype, 'value', value, input);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
}

async function click(element: HTMLElement): Promise<void> {
  await act(async () => {
    element.click();
  });
}

async function key(element: HTMLElement, name: string): Promise<void> {
  await act(async () => {
    element.dispatchEvent(new KeyboardEvent('keydown', { key: name, bubbles: true, cancelable: true }));
  });
}

function keyField(scope: HTMLElement): HTMLInputElement {
  const input = scope.querySelector<HTMLInputElement>('input[autocomplete="off"]');
  if (input === null) throw new Error('no key field');
  return input;
}

/** Every 8-character window of the marker key. */
function windows(): string[] {
  const out: string[] = [];
  for (let i = 0; i + 8 <= MARKER.length; i += 1) out.push(MARKER.slice(i, i + 8));
  return out;
}

function leaks(text: string): string[] {
  return windows().filter((w) => text.includes(w));
}

/** The radios of one option list of the Use panel: the search provider list unless named. */
const radios = (group: string = PROVIDERS.searchProvider): HTMLElement[] => {
  const list = byRole(page!.container, 'radiogroup', group);
  return list === null ? [] : allByRole(list, 'radio');
};
const radioTitle = (radio: Element): string => radio.children[1]?.children[0]?.textContent ?? '';
const radioNote = (radio: Element): string => radio.children[1]?.children[1]?.textContent ?? '';
const radioNames = (group?: string): string[] => radios(group).map(radioTitle);
const checkedRadio = (group?: string): string | undefined => {
  const checked = radios(group).find((r) => r.getAttribute('aria-checked') === 'true');
  return checked === undefined ? undefined : radioTitle(checked);
};
const crawlerRadio = (title: string): HTMLElement => {
  const found = radios(PROVIDERS.crawler).find((r) => radioTitle(r) === title);
  if (found === undefined) throw new Error(`no crawler option ${title}`);
  return found;
};

describe('the Keychain lock and Check all', () => {
  it('locks a Keychain key while the Keychain is down, never a key linked from 1Password', () => {
    expect(keychainLocks(provider('exa', { configured: true }), true)).toBe(true);
    expect(keychainLocks(provider('exa', { configured: true }), false)).toBe(false);
    expect(keychainLocks(provider('exa', { configured: true, linked: true }), true)).toBe(false);
    expect(keychainLocks(provider('duckduckgo'), true)).toBe(false);
  });

  it('checks a linked key with the Keychain down, skips it in a remote window, and skips a key with none', () => {
    const exa = provider('exa', { configured: true, linked: true });
    const brave = provider('brave', { configured: true });
    expect(checkAllTakes(exa, true, false)).toBe(true);
    expect(checkAllTakes(exa, false, true)).toBe(false);
    expect(checkAllTakes(brave, true, false)).toBe(false);
    expect(checkAllTakes(brave, false, true)).toBe(true);
    expect(checkAllTakes(provider('deepseek'), false, false)).toBe(false);
    expect(checkAllTakes(provider('duckduckgo', { configured: true }), true, false)).toBe(true);
  });
});

describe('Now sentences', () => {
  it('reads every row of the Chat and Work table', () => {
    const line = (setup: Setup): string => chatLines(response(setup))[0]!.text;
    expect(line({ search: 'duckduckgo' })).toBe('Web search via DuckDuckGo. Approved result pages are read directly.');
    expect(line({ search: 'duckduckgo', firecrawl: true })).toBe('Web search via DuckDuckGo, pages via Firecrawl.');
    expect(line({ search: 'brave', firecrawl: true })).toBe('Web search via Brave, pages via Firecrawl.');
    expect(line({ search: 'exa' })).toBe('Web search and pages via Exa.');
    expect(line({ search: 'deepseek' })).toBe('Web search and pages via DeepSeek.');
    expect(line({ search: 'brave' })).toBe('Web search and page excerpts via Brave.');
    expect(line({ firecrawl: true })).toBe('No web search. Pages via Firecrawl when you give an address.');
    expect(line({})).toBe('Web search is off.');
  });

  it('adds a line for a selected provider whose key failed its check', () => {
    expect(chatLines(response({ search: 'brave', over: { brave: { check: 'rejected' } } }))[1]).toEqual({
      text: 'Brave rejected the key. Searches will fail.',
      tone: 'danger',
    });
    expect(chatLines(response({ search: 'brave', over: { brave: { check: 'no-credit' } } }))[1]).toEqual({
      text: 'The Brave account has no credit.',
      tone: 'warning',
    });
    expect(chatLines(response({ firecrawl: true, over: { firecrawl: { check: 'rejected' } } }))[1]).toEqual({
      text: 'Firecrawl rejected the key. Searches will fail.',
      tone: 'danger',
    });
  });

  it('progressOf returns clean status lines with no skill counts', () => {
    expect(progressOf(response(), response({ search: 'duckduckgo' }))).toEqual({
      area: 'search',
      text: 'DuckDuckGo selected. No API key needed.',
      names: [],
      status: 'DuckDuckGo selected. No API key needed.',
    });
    expect(progressOf(response(), response({ search: 'deepseek' }))).toEqual({
      area: 'search',
      text: 'DeepSeek selected.',
      names: [],
      status: 'DeepSeek selected.',
    });
    expect(progressOf(response({ search: 'deepseek' }), response({ configured: ['deepseek'] }))).toEqual({
      area: 'search',
      text: PROVIDERS.offStatus,
      names: [],
      status: PROVIDERS.offStatus,
    });
    expect(progressOf(response({ configured: ['firecrawl'] }), response({ firecrawl: true }))).toEqual({
      area: 'firecrawl',
      text: PROVIDERS.firecrawlOnStatus,
      names: [],
      status: PROVIDERS.firecrawlOnStatus,
    });
    expect(progressOf(response({ firecrawl: true }), response({ configured: ['firecrawl'] }))).toEqual({
      area: 'firecrawl',
      text: PROVIDERS.firecrawlOffStatus,
      names: [],
      status: PROVIDERS.firecrawlOffStatus,
    });
    expect(progressOf(response({ search: 'exa' }), response({ search: 'exa' }))).toBeNull();
  });

  it('checks a key format with a character loop', () => {
    expect(checkKeyFormat('  abcdefgh  ')).toBe('abcdefgh');
    expect(checkKeyFormat('short')).toBeNull();
    expect(checkKeyFormat('has space inside')).toBeNull();
    expect(checkKeyFormat('naïve-key-1234')).toBeNull();
    expect(checkKeyFormat('x'.repeat(513))).toBeNull();
  });

  it('links every key page over https on the provider’s own domain', () => {
    const domains: Record<Exclude<ProviderId, 'duckduckgo'>, string> = {
      exa: 'exa.ai',
      deepseek: 'deepseek.com',
      brave: 'brave.com',
      firecrawl: 'firecrawl.dev',
    };
    for (const id of ['exa', 'deepseek', 'brave', 'firecrawl'] as const) {
      for (const page of [KEY_PAGES[id], BILLING_PAGES[id]]) {
        const url = new URL(page);
        expect(url.protocol).toBe('https:');
        expect(url.hostname === domains[id] || url.hostname.endsWith(`.${domains[id]}`)).toBe(true);
      }
    }
  });
});

describe('Web Search page', () => {
  it('offers DuckDuckGo without a key and keeps the keyed provider forms', async () => {
    await open({ '/providers': response() }, 'Nothing to set up');
    const text = page!.text();
    expect(page!.container.querySelector('h1')?.textContent).toBe('Web Search');
    const nowLabels = [...page!.container.querySelectorAll(`dl[aria-label="${PROVIDERS.now}"] dt`)].map(
      (dt) => dt.textContent,
    );
    expect(nowLabels).toEqual([PROVIDERS.nowModes]);
    expect(text).toContain(PROVIDERS.chatOff);
    expect(text).not.toContain('No web skills');
    expect(radioNames()).toEqual(['DuckDuckGo', 'Off']);
    for (const option of radios()) expect(option.textContent?.toLowerCase()).not.toContain('skill');
    expect(shownText(card('DuckDuckGo'))).toContain(PROVIDERS.noKeyNeeded);
    expect(card('DuckDuckGo').querySelector('input')).toBeNull();
    for (const name of ['Exa', 'DeepSeek', 'Brave', 'Firecrawl']) {
      expect(card(name).textContent).toContain(PROVIDERS.badgeNoKey);
      expect(keyField(card(name)).type).toBe('password');
    }
    expect(byRole(page!.container, 'switch')).toBeNull();
    expect(text).toContain(PROVIDERS.firecrawlNoKey);
    expect(text).toContain(storeText(PROVIDERS.leavesTitle));
    expect(text).not.toContain(PROVIDERS.historyTitle);
    expect(shownText(card('Brave'))).toContain(PROVIDERS.saveHelpBrave);
    expect(shownText(card('Exa'))).toContain('Saving checks the key with Exa.');
  });

  it('selects DuckDuckGo without a key and confirms in place', async () => {
    const calls: ApiCall[] = [];
    const after = response({ search: 'duckduckgo' });
    await open({ '/providers': response(), '/providers/selection': after }, 'Nothing to set up', calls);
    await click(radios().find((r) => radioTitle(r) === 'DuckDuckGo')!);
    await waitFor(() => checkedRadio() === 'DuckDuckGo');
    expect(calls.filter((call) => call.method === 'PUT')).toEqual([
      { method: 'PUT', path: '/api/providers/selection', body: { search: 'duckduckgo' } },
    ]);
    const now = page!.container.querySelector(`dl[aria-label="${PROVIDERS.now}"]`)!;
    expect([...now.querySelectorAll('dt')].map((dt) => dt.textContent)).toEqual([PROVIDERS.nowModes]);
    expect(now.textContent).toContain(fill(PROVIDERS.chatSearchOnly, { search: 'DuckDuckGo' }));
    const keyless = fill(PROVIDERS.keylessStatus, { provider: 'DuckDuckGo' });
    expect(page!.text()).toContain(keyless);
    expect(page!.container.querySelector('[role="status"][aria-live="polite"]')?.textContent).toBe(keyless);
    expect(card('DuckDuckGo').querySelector('input')).toBeNull();
    expect(card('DuckDuckGo').querySelector('[data-key-form]')).toBeNull();
  });

  it('checks DuckDuckGo through its real availability state, with no key form', async () => {
    const calls: ApiCall[] = [];
    await open(
      {
        '/providers': sequence(response(), response({ over: { duckduckgo: { check: 'unverified' } } })),
        'POST /providers/duckduckgo/validate': {
          check: 'unverified',
          providers: response({ over: { duckduckgo: { check: 'unverified' } } }),
        },
      },
      'Nothing to set up',
      calls,
    );
    const target = card('DuckDuckGo');
    const trigger = button(target, PROVIDERS.check);
    await click(trigger);
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    await waitFor(() => shownText(card('DuckDuckGo')).includes(PROVIDERS.duckduckgoUnavailable));
    expect(calls.filter((call) => call.method === 'POST').map((call) => call.path)).toEqual([
      '/api/providers/duckduckgo/validate',
    ]);
    expect(card('DuckDuckGo').querySelector('input')).toBeNull();
  });

  it('shows the loading panels while the first body is out, and a retry when it fails', async () => {
    const held = deferred(response());
    await open({ '/providers': held.body }, 'Loading Web Search settings');
    expect(page!.container.querySelector('[aria-busy="true"]')).not.toBeNull();
    held.release();
    await waitFor(() => page!.text().includes('Nothing to set up'));
    page!.unmount();
    dispose!();
    await open({ '/providers': STUB_FAILURE }, PROVIDERS.loadError);
    expect(maybeButton(page!.container, PROVIDERS.tryAgain)).toBeDefined();
  });

  it('saves a key: one PUT carries it, then "Key saved", the proof row, and no part of the key anywhere', async () => {
    const calls: ApiCall[] = [];
    const saved = response({ search: 'exa' });
    const success = vi.spyOn(toast, 'success');
    const error = vi.spyOn(toast, 'error');
    await open(
      {
        '/providers': sequence(response(), saved),
        '/providers/exa/key': { saved: true, check: 'ok', providers: saved },
      },
      'Nothing to set up',
      calls,
    );
    const exa = card('Exa');
    const field = keyField(exa);
    const reveal = button(exa, `${PROVIDERS.showKey} for Exa`);
    await click(reveal);
    expect(field.type).toBe('text');
    expect(button(exa, `${PROVIDERS.hideKey} for Exa`).getAttribute('aria-pressed')).toBe('true');
    await typeInto(field, MARKER);
    await key(field, 'Enter');
    await waitFor(() => shownText(card('Exa')).includes(PROVIDERS.keySaved) === true);

    const puts = calls.filter((call) => call.method === 'PUT');
    expect(puts).toEqual([{ method: 'PUT', path: '/api/providers/exa/key', body: { key: MARKER } }]);
    const others = calls.filter((call) => call !== puts[0]);
    expect(leaks(JSON.stringify(others))).toEqual([]);

    const after = card('Exa');
    expect(after.querySelector('[data-key-form]')?.closest('[inert]')).not.toBeNull();
    expect(keyField(after).value).toBe('');
    expect(shownText(after)).toContain(PROVIDERS.badgeValid);
    expect(shownText(after)).not.toContain('Skills');
    expect(shownText(after)).not.toContain('shell commands');
    expect(page!.text()).toContain('Exa selected.');
    expect(page!.text()).not.toContain('Installed:');
    expect(page!.container.querySelector('[role="status"][aria-live="polite"]')?.textContent).toBe('Exa selected.');
    expect(checkedRadio()).toBe('Exa');
    const now = page!.container.querySelector(`dl[aria-label="${PROVIDERS.now}"]`)!;
    expect([...now.querySelectorAll('dt')].map((dt) => dt.textContent)).toEqual([PROVIDERS.nowModes]);
    expect(now.textContent).toContain('Web search and pages via Exa.');
    expect(page!.text()).toContain(PROVIDERS.historyTitle);
    const cacheLink = [...page!.container.querySelectorAll('a')].find((a) => a.textContent === PROVIDERS.cacheLink);
    expect(cacheLink?.getAttribute('href')).toBe('/cache');

    expect(leaks(document.body.innerHTML)).toEqual([]);
    expect(leaks(JSON.stringify([...success.mock.calls, ...error.mock.calls]))).toEqual([]);
  });

  it('refuses a key that does not look like one, in the page, with no call', async () => {
    const calls: ApiCall[] = [];
    await open({ '/providers': response() }, 'Nothing to set up', calls);
    const exa = card('Exa');
    await typeInto(keyField(exa), 'not a key');
    await click(button(exa, `${PROVIDERS.save} for Exa`));
    expect(exa.querySelector('[role="alert"]')?.textContent).toBe(PROVIDERS.badFormat);
    expect(calls.filter((call) => call.method !== 'GET')).toEqual([]);
  });

  it('a key rejected on save is not saved; the field keeps its text and says why', async () => {
    await open(
      { '/providers': response(), '/providers/brave/key': { saved: false, check: 'rejected', providers: response() } },
      'Nothing to set up',
    );
    const brave = card('Brave');
    await typeInto(keyField(brave), MARKER);
    await click(button(brave, `${PROVIDERS.save} for Brave`));
    await waitFor(() => brave.querySelector('[role="alert"]') !== null);
    expect(brave.querySelector('[role="alert"]')?.textContent).toBe('Brave rejected this key. It was not saved.');
    expect(keyField(brave).value).toBe(MARKER);
    expect(shownText(brave)).toContain(PROVIDERS.badgeNoKey);
  });

  it('a rejected replacement says the earlier key is still in use', async () => {
    const before = response({ search: 'exa' });
    await open(
      { '/providers': before, '/providers/exa/key': { saved: false, check: 'rejected', providers: before } },
      PROVIDERS.keySaved,
    );
    const exa = card('Exa');
    await click(button(exa, PROVIDERS.replace));
    expect(shownText(exa)).toContain(PROVIDERS.replaceHelp);
    expect(maybeButton(exa, PROVIDERS.cancel)).toBeDefined();
    await typeInto(keyField(exa), MARKER);
    await click(button(exa, `${PROVIDERS.save} for Exa`));
    await waitFor(() => exa.querySelector('[role="alert"]') !== null);
    expect(exa.querySelector('[role="alert"]')?.textContent).toBe(
      'Exa rejected this key. It was not saved. The earlier key is still in use.',
    );
    await click(button(exa, PROVIDERS.cancel));
    expect(exa.querySelector('[data-key-form]')?.closest('[inert]')).not.toBeNull();
    expect(keyField(exa).value).toBe('');
    expect(shownText(exa)).toContain(PROVIDERS.keySaved);
  });

  it('a Keychain that refuses the write keeps the text and says the key was not saved', async () => {
    await open(
      {
        '/providers': response(),
        '/providers/exa/key': stubError('E_UNAVAILABLE', 'The Keychain cannot be reached.', 'keychain-unavailable'),
      },
      'Nothing to set up',
    );
    const exa = card('Exa');
    await typeInto(keyField(exa), MARKER);
    await click(button(exa, `${PROVIDERS.save} for Exa`));
    await waitFor(() => exa.querySelector('[role="alert"]') !== null);
    expect(exa.querySelector('[role="alert"]')?.textContent).toBe(storeText(PROVIDERS.keychainRefused));
    expect(keyField(exa).value).toBe(MARKER);
  });

  it('shows "Checking…" while a save is out', async () => {
    const held = deferred({ saved: true, check: 'ok', providers: response({ search: 'exa' }) });
    await open(
      { '/providers': sequence(response(), response({ search: 'exa' })), '/providers/exa/key': held.body },
      'Nothing to set up',
    );
    const exa = card('Exa');
    await typeInto(keyField(exa), MARKER);
    await click(button(exa, `${PROVIDERS.save} for Exa`));
    await waitFor(() => shownText(exa).includes(PROVIDERS.badgeChecking) === true);
    expect(keyField(exa).readOnly).toBe(true);
    held.release();
    await waitFor(() => shownText(exa).includes(PROVIDERS.keySaved) === true);
  });

  it('draws every saved-key state with its line and its buttons', async () => {
    const data = response({
      search: 'deepseek',
      firecrawl: true,
      configured: ['exa', 'brave'],
      over: {
        exa: { check: 'unverified' },
        deepseek: { check: 'ok', facts: { balances: [{ currency: 'USD', amount: 12.5 }] } },
        brave: { check: 'rejected' },
        firecrawl: {
          check: 'ok',
          facts: { remainingCredits: 742, planCredits: 1000, periodEnd: new Date(2026, 11, 1).getTime() },
        },
      },
    });
    await open({ '/providers': data }, PROVIDERS.keySaved);

    const now = page!.container.querySelector(`dl[aria-label="${PROVIDERS.now}"]`)!;
    expect([...now.querySelectorAll('dt')].map((dt) => dt.textContent)).toEqual([PROVIDERS.nowModes]);
    expect(now.textContent).toContain('Web search via DeepSeek, pages via Firecrawl.');

    const exa = card('Exa');
    expect(shownText(exa)).toContain(PROVIDERS.badgeUnverified);
    expect(shownText(exa)).toContain('Saved. No connection to Exa.');
    expect(maybeButton(exa, PROVIDERS.checkAgain)).toBeDefined();

    const deepseek = card('DeepSeek');
    expect(shownText(deepseek)).toContain(PROVIDERS.badgeValid);
    expect(shownText(deepseek)).toContain('Checked 2m ago');
    expect(shownText(deepseek)).toContain('Balance 12.50 USD');
    expect(shownText(deepseek)).not.toContain('Skills');
    expect(shownText(deepseek)).not.toContain('shell commands');
    expect(reachable(deepseek).map((b) => b.textContent)).toEqual(
      expect.arrayContaining([PROVIDERS.check, PROVIDERS.replace, PROVIDERS.remove]),
    );

    const brave = card('Brave');
    expect(shownText(brave)).toContain(PROVIDERS.badgeRejected);
    expect(shownText(brave)).toContain('Brave rejected the key.');
    expect(shownText(brave)).not.toContain('Skills');
    expect(shownText(brave)).not.toContain('shell commands');
    const order = reachable(brave).map((b) => b.textContent);
    expect(order.indexOf(PROVIDERS.replace)).toBeLessThan(order.indexOf(PROVIDERS.checkAgain));

    const fire = card('Firecrawl');
    expect(shownText(fire)).toContain('742 of 1,000 credits left · renews Dec 1');
    expect(shownText(fire)).not.toContain('Skills');
    expect(shownText(fire)).not.toContain('shell commands');
    expect(shownText(fire)).not.toContain('firecrawl-cli');

    expect(radioNames()).toEqual(['DuckDuckGo', 'Exa', 'DeepSeek', 'Brave', 'Off']);
    expect(checkedRadio()).toBe('DeepSeek');
    for (const option of radios()) expect(option.textContent?.toLowerCase()).not.toContain('skill');
    for (const option of radios(PROVIDERS.crawler)) expect(option.textContent?.toLowerCase()).not.toContain('skill');
    expect(radios()[3]?.textContent).toContain(PROVIDERS.badgeRejected);
  });

  it('Now panel shows a rejected key line under the unified Chat and Work row', async () => {
    await open(
      { '/providers': response({ search: 'brave', over: { brave: { check: 'rejected' } } }) },
      PROVIDERS.keySaved,
    );
    const now = page!.container.querySelector(`dl[aria-label="${PROVIDERS.now}"]`)!;
    expect([...now.querySelectorAll('dt')].map((dt) => dt.textContent)).toEqual([PROVIDERS.nowModes]);
    expect(now.textContent).toContain('Web search and page excerpts via Brave.');
    expect(now.textContent).toContain('Brave rejected the key. Searches will fail.');
  });

  it('a key with no credit links the provider dashboard by its address; Brave says its check is billed', async () => {
    await open(
      { '/providers': response({ search: 'brave', over: { brave: { check: 'no-credit' } } }) },
      PROVIDERS.keySaved,
    );
    const brave = card('Brave');
    expect(shownText(brave)).toContain(PROVIDERS.badgeNoCredit);
    expect(shownText(brave)).toContain('The Brave account has no credit. Add credit at ');
    const link = [...brave.querySelectorAll('a')].find((a) => a.textContent === BILLING_PAGES.brave);
    expect(link?.getAttribute('target')).toBe('_blank');
    expect(page!.text()).toContain('The Brave account has no credit.');
    expect(page!.text()).toContain(PROVIDERS.historyBrave.slice(0, 40));
  });

  it('Brave valid shows the billed-request fact', async () => {
    await open({ '/providers': response({ search: 'brave' }) }, PROVIDERS.keySaved);
    expect(shownText(card('Brave'))).toContain(PROVIDERS.factsBrave);
  });

  it('shows "Checking…" during a check and the new state after it', async () => {
    const held = deferred({
      check: 'unverified',
      providers: response({ search: 'exa', over: { exa: { check: 'unverified' } } }),
    });
    const calls: ApiCall[] = [];
    const unchecked = response({ search: 'exa', over: { exa: { check: 'unverified' } } });
    await open(
      { '/providers': sequence(response({ search: 'exa' }), unchecked), '/providers/exa/validate': held.body },
      PROVIDERS.keySaved,
      calls,
    );
    await click(button(card('Exa'), PROVIDERS.check));
    await waitFor(() => shownText(card('Exa')).includes(PROVIDERS.badgeChecking) === true);
    held.release();
    await waitFor(() => shownText(card('Exa')).includes('Saved. No connection to Exa.') === true);
    expect(calls.some((call) => call.method === 'POST' && call.path === '/api/providers/exa/validate')).toBe(true);
  });

  it('the radio group: arrow keys move focus and never select; Space selects', async () => {
    const calls: ApiCall[] = [];
    const before = response({ search: 'exa', configured: ['brave', 'firecrawl'] });
    const after = response({ search: 'brave', configured: ['exa', 'firecrawl'] });
    const held = deferred(after);
    await open({ '/providers': before, '/providers/selection': held.body }, PROVIDERS.keySaved, calls);
    expect(radioNames()).toEqual(['DuckDuckGo', 'Exa', 'Brave', 'Off']);
    const group = byRole(page!.container, 'radiogroup', PROVIDERS.searchProvider)!;
    expect(group).not.toBeNull();
    const exa = radios().find((r) => radioTitle(r) === 'Exa')!;
    const brave = radios().find((r) => radioTitle(r) === 'Brave')!;
    expect(exa!.tabIndex).toBe(0);
    expect(brave!.tabIndex).toBe(-1);
    act(() => exa!.focus());
    await key(exa!, 'ArrowDown');
    expect(document.activeElement).toBe(brave);
    await key(brave!, 'End');
    expect(document.activeElement?.textContent).toContain('Off');
    await key(document.activeElement as HTMLElement, 'Home');
    expect(document.activeElement).toBe(radios()[0]);
    expect(calls.filter((call) => call.method !== 'GET')).toEqual([]);

    await key(brave!, ' ');
    await waitFor(() => page!.text().includes(PROVIDERS.selecting));
    expect(byRole(page!.container, 'radiogroup', PROVIDERS.crawler)?.getAttribute('aria-disabled')).toBe('true');
    expect(calls.filter((call) => call.method === 'PUT')).toEqual([
      { method: 'PUT', path: '/api/providers/selection', body: { search: 'brave' } },
    ]);
    held.release();
    await waitFor(() => checkedRadio() === 'Brave');
    expect(page!.text()).toContain('Brave selected.');
    expect(page!.text()).not.toContain('Installed:');
    expect(page!.text()).not.toContain('Removed:');
    expect(page!.container.querySelector('[role="status"][aria-live="polite"]')?.textContent).toBe('Brave selected.');
  });

  it('choosing Off says web search is off', async () => {
    await open(
      { '/providers': response({ search: 'exa' }), '/providers/selection': response({ configured: ['exa'] }) },
      PROVIDERS.keySaved,
    );
    const off = radios().find((r) => r.textContent?.includes(PROVIDERS.off))!;
    await click(off);
    await waitFor(() => checkedRadio() === 'Off');
    expect(page!.text()).toContain(PROVIDERS.offStatus);
    expect(page!.text()).not.toContain('Removed:');
    expect(page!.container.querySelector('[role="status"][aria-live="polite"]')?.textContent).toBe(PROVIDERS.offStatus);
  });

  it('picking Firecrawl turns it on and off with clean status lines and no CLI banner', async () => {
    const calls: ApiCall[] = [];
    const before = response({ configured: ['firecrawl'] });
    const after = response({ firecrawl: true });
    await open(
      { '/providers': sequence(before, after, before), '/providers/selection': sequence(after, before) },
      PROVIDERS.keySaved,
      calls,
    );
    expect(checkedRadio(PROVIDERS.crawler)).toBe(PROVIDERS.off);
    await click(crawlerRadio('Firecrawl'));
    await waitFor(() => checkedRadio(PROVIDERS.crawler) === 'Firecrawl');
    expect(calls.filter((call) => call.method === 'PUT')[0]?.body).toEqual({ firecrawl: true });
    expect(page!.text()).toContain(PROVIDERS.firecrawlOn);
    expect(page!.text()).toContain(PROVIDERS.firecrawlOnStatus);
    expect(page!.container.querySelector('[role="status"][aria-live="polite"]')?.textContent).toBe(
      PROVIDERS.firecrawlOnStatus,
    );
    const now = page!.container.querySelector(`dl[aria-label="${PROVIDERS.now}"]`)!;
    expect(now.textContent).toContain(PROVIDERS.chatPagesOnly);
    expect(shownText(card('Firecrawl'))).not.toContain('firecrawl-cli');
    expect(shownText(card('Firecrawl'))).not.toContain('Skills');
    expect(shownText(card('Firecrawl'))).not.toContain('shell commands');

    await click(crawlerRadio(PROVIDERS.off));
    await waitFor(() => checkedRadio(PROVIDERS.crawler) === PROVIDERS.off);
    expect(calls.filter((call) => call.method === 'PUT')[1]?.body).toEqual({ firecrawl: false });
    expect(page!.text()).toContain(PROVIDERS.firecrawlOffStatus);
    expect(page!.container.querySelector('[role="status"][aria-live="polite"]')?.textContent).toBe(
      PROVIDERS.firecrawlOffStatus,
    );
  });

  it('removing the selected key: the confirm says so, then Off, and a toast', async () => {
    const success = vi.spyOn(toast, 'success');
    await open(
      { '/providers': sequence(response({ search: 'exa' }), response()), '/providers/exa/key': response() },
      PROVIDERS.keySaved,
    );
    await click(button(card('Exa'), PROVIDERS.remove));
    const dialog = await (async () => {
      await waitFor(() => document.querySelector('[role="dialog"]') !== null);
      return document.querySelector<HTMLElement>('[role="dialog"]')!;
    })();
    expect(dialog.textContent).toContain('Remove the Exa key?');
    expect(dialog.textContent).toContain('The key is deleted from the Keyring. Exa is turned off for Chat and Work.');
    await click(button(dialog, PROVIDERS.removeConfirm));
    await waitFor(() => page!.text().includes(PROVIDERS.offStatus));
    await waitFor(() => success.mock.calls.length > 0);
    expect(success.mock.calls[0]?.[0]).toBe('Exa removed. Web search is off.');
    expect(page!.text()).toContain(PROVIDERS.searchDescription);
    expect(page!.text()).not.toContain(fill(PROVIDERS.vanishedTitle, { provider: 'Exa' }));
    await waitFor(() => document.activeElement === keyField(card('Exa')));
  });

  it('Cancel in the Replace form gives focus back to Replace; the form and the key row share one cell', async () => {
    await open({ '/providers': response({ search: 'exa' }) }, PROVIDERS.keySaved);
    const exa = card('Exa');
    const cells = exa.querySelectorAll('[data-key-form], [data-key-row]');
    expect(cells).toHaveLength(2);
    expect(cells[0]!.parentElement!.parentElement).toBe(cells[1]!.parentElement!.parentElement!.parentElement);
    await click(button(exa, PROVIDERS.replace));
    expect(document.activeElement).toBe(keyField(exa));
    await click(button(exa, PROVIDERS.cancel));
    await waitFor(() => document.activeElement === button(exa, PROVIDERS.replace));
  });

  it('a key that was gone at app start shows the "key not found" alert from the first body', async () => {
    await open({ '/providers': { ...response(), vanished: 'exa' } }, 'Nothing to set up');
    expect(page!.text()).toContain('Exa key not found');
  });

  it('the Keychain cannot be reached: keyed controls are off and DuckDuckGo remains available', async () => {
    await open(
      { '/providers': response({ search: 'exa', configured: ['firecrawl'], keychain: 'unavailable' }) },
      storeText(PROVIDERS.keychainTitle),
    );
    expect(page!.text()).toContain(PROVIDERS.keychainText);
    expect(maybeButton(page!.container, PROVIDERS.tryAgain)).toBeDefined();
    for (const label of [PROVIDERS.check, PROVIDERS.replace, PROVIDERS.remove, PROVIDERS.save]) {
      for (const b of page!.container.querySelectorAll('section[aria-label]:not([aria-label="DuckDuckGo"]) button')) {
        if (b.textContent?.startsWith(label) !== true) continue;
        expect((b as HTMLButtonElement).disabled || b.getAttribute('aria-disabled') === 'true').toBe(true);
      }
    }
    expect(byRole(page!.container, 'radiogroup', PROVIDERS.searchProvider)?.getAttribute('aria-disabled')).toBeNull();
    expect(byRole(page!.container, 'radiogroup', PROVIDERS.crawler)?.getAttribute('aria-disabled')).toBeNull();
    expect(button(page!.container, PROVIDERS.checkAll).disabled).toBe(false);
    expect(button(card('DuckDuckGo'), PROVIDERS.check).disabled).toBe(false);
  });

  it('a selection failure toasts the error and keeps the previous selection', async () => {
    const error = vi.spyOn(toast, 'error');
    await open(
      {
        '/providers': response({ search: 'exa', configured: ['brave'] }),
        '/providers/selection': stubError('E_UNAVAILABLE', 'Selection failed.'),
      },
      PROVIDERS.keySaved,
    );
    await click(radios().find((r) => radioTitle(r) === 'Brave')!);
    await waitFor(() => error.mock.calls.length > 0);
    expect(error.mock.calls[0]?.[0]).toBe(PROVIDERS.failed);
    expect(checkedRadio()).toBe('Exa');
  });

  it('selecting a provider whose key is gone (a race) toasts "Add a key … first."', async () => {
    const error = vi.spyOn(toast, 'error');
    await open(
      {
        '/providers': response({ search: 'exa', configured: ['brave'] }),
        '/providers/selection': stubError('E_CONFLICT', 'Add a key for Brave first.'),
      },
      PROVIDERS.keySaved,
    );
    await click(radios().find((r) => radioTitle(r) === 'Brave')!);
    await waitFor(() => error.mock.calls.length > 0);
    expect(error.mock.calls[0]?.[0]).toBe('Add a key for Brave first.');
  });

  it('a check that finds the selected key gone shows the "key not found" alert', async () => {
    await open(
      {
        '/providers': sequence(response({ search: 'exa' }), response()),
        '/providers/exa/validate': { check: null, providers: response() },
      },
      PROVIDERS.keySaved,
    );
    await click(button(card('Exa'), PROVIDERS.check));
    await waitFor(() => page!.text().includes('Exa key not found'));
    expect(page!.text()).toContain(storeText(PROVIDERS.vanishedText));
    expect(shownText(card('Exa'))).toContain(PROVIDERS.badgeNoKey);
  });

  it('a change waiting for running answers shows the pending indicator in the Now panel', async () => {
    await open({ '/providers': response({ search: 'exa', applyPending: true }) }, PROVIDERS.pending);
  });

  it('"Check all keys" checks each configured provider, one after another', async () => {
    const calls: ApiCall[] = [];
    const data = response({ search: 'exa', firecrawl: true });
    await open(
      {
        '/providers': data,
        '/providers/exa/validate': { check: 'ok', providers: data },
        '/providers/firecrawl/validate': { check: 'ok', providers: data },
        '/providers/duckduckgo/validate': { check: 'ok', providers: data },
      },
      PROVIDERS.keySaved,
      calls,
    );
    const checkAll = button(page!.container, PROVIDERS.checkAll);
    await click(checkAll);
    expect([checkAll.disabled, checkAll.getAttribute('aria-disabled')]).toEqual([false, 'true']);
    await waitFor(() => calls.filter((call) => call.method === 'POST').length === 3);
    expect(calls.filter((call) => call.method === 'POST').map((call) => call.path)).toEqual([
      '/api/providers/duckduckgo/validate',
      '/api/providers/exa/validate',
      '/api/providers/firecrawl/validate',
    ]);
  });
});

describe('the Crawler list', () => {
  it('the Off note names who reads pages: the search provider, Brave excerpts, or nobody', () => {
    expect(crawlerOffNote('exa')).toBe('Exa reads pages.');
    expect(crawlerOffNote('deepseek')).toBe('DeepSeek reads pages.');
    expect(crawlerOffNote('brave')).toBe(PROVIDERS.crawlerOffExcerpts);
    expect(crawlerOffNote('duckduckgo')).toBe(PROVIDERS.pageReadingOptional);
    expect(crawlerOffNote(null)).toBe(PROVIDERS.crawlerOffNone);
  });

  it('lists Firecrawl and Off only with a Firecrawl key', async () => {
    const names = async (setup: Setup): Promise<string[]> => {
      await open({ '/providers': response(setup) }, storeText(PROVIDERS.leavesTitle));
      const out = radioNames(PROVIDERS.crawler);
      page!.unmount();
      dispose!();
      page = undefined;
      dispose = undefined;
      return out;
    };
    expect(await names({ configured: ['firecrawl'] })).toEqual(['Firecrawl', PROVIDERS.off]);
    expect(await names({ search: 'exa' })).toEqual([]);
    expect(await names({})).toEqual([]);
  });

  it('each pick sends only `firecrawl`; the Off note follows the search provider', async () => {
    const calls: ApiCall[] = [];
    const before = response({ search: 'brave', configured: ['firecrawl'] });
    const after = response({ search: 'brave', firecrawl: true });
    await open({ '/providers': before, '/providers/selection': after }, PROVIDERS.keySaved, calls);
    expect(checkedRadio(PROVIDERS.crawler)).toBe(PROVIDERS.off);
    expect(radioNote(crawlerRadio(PROVIDERS.off))).toBe(PROVIDERS.crawlerOffExcerpts);
    await click(crawlerRadio('Firecrawl'));
    await waitFor(() => checkedRadio(PROVIDERS.crawler) === 'Firecrawl');
    expect(page!.text()).toContain(PROVIDERS.firecrawlOn);
    expect(calls.filter((call) => call.method === 'PUT').map((call) => call.body)).toEqual([{ firecrawl: true }]);
    page!.unmount();
    dispose!();

    const offCalls: ApiCall[] = [];
    await open(
      { '/providers': response({ firecrawl: true }), '/providers/selection': response({ configured: ['firecrawl'] }) },
      PROVIDERS.keySaved,
      offCalls,
    );
    expect(checkedRadio(PROVIDERS.crawler)).toBe('Firecrawl');
    expect(radioNote(crawlerRadio(PROVIDERS.off))).toBe(PROVIDERS.crawlerOffNone);
    await click(crawlerRadio(PROVIDERS.off));
    await waitFor(() => checkedRadio(PROVIDERS.crawler) === PROVIDERS.off);
    expect(page!.text()).not.toContain(PROVIDERS.firecrawlOn);
    expect(offCalls.filter((call) => call.method === 'PUT').map((call) => call.body)).toEqual([{ firecrawl: false }]);
  });
});
