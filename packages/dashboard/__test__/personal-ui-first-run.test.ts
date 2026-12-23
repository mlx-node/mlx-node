/** @vitest-environment happy-dom */

/** The first run, the Off page and a store that does not open: what a person can lose there, and whose computer it is. */

import { act, createElement } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { PersonalState } from '../src/personal/types.js';
import type { ApiCall } from '../src/runtime.js';
import { ONBOARDING_SURVEY_WORDS as SURVEY } from '../ui/src/components/arc-x/onboarding-survey/onboarding-survey.js';
import {
  BACKGROUND_GET_MESSAGE,
  BACKGROUND_MESSAGE,
  OPEN_AT_LOGIN_SET_MESSAGE,
  resetBackgroundForTest,
} from '../ui/src/lib/personal/background.js';
import { SETTINGS_PERSONAL } from '../ui/src/lib/personal/personal-settings-strings.js';
import { PERSONAL } from '../ui/src/lib/personal/personal-strings.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import type { RemoteState } from '../ui/src/lib/types.js';
import { MEMORY_PAGE } from '../ui/src/pages/personal/memory/memory-strings.js';
import { AppShell } from '../ui/src/shell/app-shell.js';
import { APP_ROUTES } from '../ui/src/shell/routes.js';
import { flush, mount, unmountAll } from './helpers/mount.js';
import { personalState } from './helpers/personal-ui.js';
import {
  accessibleName,
  allByRole,
  byLabel,
  byRole,
  press,
  sequence,
  STUB_FAILURE,
  stubApi,
  type ApiStub,
  type StubbedApi,
  waitFor,
} from './render.js';

let api: StubbedApi | undefined;
let calls: ApiCall[] = [];

async function open(state: PersonalState, routes: ApiStub = {}): Promise<void> {
  calls = [];
  api = stubApi(
    {
      '/downloads': { jobs: [] },
      '/personal/state': { state },
      '/personal/thread': { parts: [], hasMore: false },
      '/personal/settings': STUB_FAILURE,
      ...routes,
    },
    { onCall: (call) => calls.push(call) },
  );
  const children = APP_ROUTES.map(({ path, element }) => ({ path, element: createElement(element) }));
  const router = createMemoryRouter([{ element: createElement(AppShell), children }], {
    initialEntries: ['/personal'],
  });
  mount(createElement(RouterProvider, { router }));
  await flush();
}

const shows = (words: string): boolean => (document.body.textContent ?? '').includes(words);
/** The question that leaves is inert, and gone a moment later. */
const button = (name: string): HTMLElement | undefined =>
  allByRole(document.body, 'button').find((node) => node.closest('[inert]') === null && accessibleName(node) === name);
const posts = (path: string): unknown[] =>
  calls.filter((call) => call.method === 'POST' && call.path === `/api/personal/${path}`).map(({ body }) => body);
const fresh = personalState({ on: false, isSetUp: false });
function type(field: HTMLInputElement, text: string): void {
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(field, text);
    field.dispatchEvent(new Event('input', { bubbles: true }));
  });
}

function onStudio(): void {
  const state = {
    isRemoteSession: true,
    active: { mode: 'control', hostId: 'h_1', hostName: 'Studio', hostAddress: null },
    savedHosts: [],
  } as unknown as RemoteState;
  act(() => api!.emitLive({ type: 'remote', state } as never));
}
interface Posted {
  type?: string;
  requestId?: string;
  on?: boolean;
}
/** The desktop app, which starts at login or not. Gives what the page asks MAIN for. */
function inTheApp(startsAtLogin: boolean): Posted[] {
  const posted: Posted[] = [];
  vi.spyOn(customElements, 'get').mockImplementation((name: string) =>
    name === 'webview' ? (HTMLElement as unknown as CustomElementConstructor) : undefined,
  );
  vi.spyOn(window, 'postMessage').mockImplementation((message: unknown) => {
    const { type, requestId } = message as Posted;
    posted.push(message as Posted);
    if (type !== BACKGROUND_GET_MESSAGE) return;
    const background = { openAtLogin: { on: startsAtLogin, needsApproval: false }, closingQuits: false };
    const data = { type: BACKGROUND_MESSAGE, requestId, background };
    window.dispatchEvent(new MessageEvent('message', { data, source: window }));
  });
  return posted;
}
const loginSwitch = (): HTMLElement | null => byRole(document.body, 'switch', SURVEY.times.login);

async function next(name: string): Promise<void> {
  await waitFor(() => button(name) !== undefined);
  await press(button(name)!);
}

afterEach(async () => {
  unmountAll();
  act(() => forgetShown());
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  sessionStorage.clear();
  resetBackgroundForTest();
  vi.restoreAllMocks();
});

describe('the first run', () => {
  it('starts in the name, keeps the answers when the start fails, and sends them again', async () => {
    await open(fresh, { 'POST /personal/start': sequence(STUB_FAILURE, { state: personalState() }) });
    await waitFor(() => document.activeElement === byLabel(document.body, SURVEY.name.label), 4_000);
    type(document.activeElement as HTMLInputElement, 'Lena');
    for (const title of [SURVEY.style.title, SURVEY.times.title, SURVEY.consent.title]) {
      await next(SURVEY.next);
      await waitFor(() => shows(title));
    }
    await next(SURVEY.finish);
    await next(SURVEY.tryAgain);
    await waitFor(() => allByRole(document.body, 'tab').length === 4);
    const [first, second] = posts('start');
    expect(first).toMatchObject({ userName: 'Lena', language: null, learn: true });
    expect(second).toEqual(first);
  });

  it('says on whose computer the notes stay, and Skip there is no yes to notes', async () => {
    await open(fresh, { 'POST /personal/start': { state: personalState() } });
    onStudio();
    await waitFor(() => button(SURVEY.skip) !== undefined, 4_000);
    for (const title of [SURVEY.style.title, SURVEY.times.title, SURVEY.consent.title]) {
      await next(SURVEY.skip);
      await waitFor(() => shows(title));
    }
    expect(shows('They stay on Studio.')).toBe(true);
    expect(shows('They stay on this computer.')).toBe(false);
    await next(SURVEY.consent.skip);
    await waitFor(() => posts('start').length === 1);
    expect(posts('start')[0]).toMatchObject({ learn: false, brief: { on: true, time: '08:00' } });
  });

  it('goes on where it was after a reload, until Personal starts', async () => {
    const routes = { 'POST /personal/start': { state: personalState() } };
    await open(fresh, routes);
    await waitFor(() => byLabel(document.body, SURVEY.name.label) !== null, 4_000);
    type(byLabel(document.body, SURVEY.name.label) as HTMLInputElement, 'Lena');
    await next(SURVEY.next);
    await waitFor(() => shows(SURVEY.style.title));
    expect(sessionStorage).toHaveLength(1);
    unmountAll();
    api?.();

    await open(fresh, routes);
    await waitFor(() => shows(SURVEY.style.title), 4_000);
    expect(shows(SURVEY.name.title)).toBe(false);
    for (const title of [SURVEY.times.title, SURVEY.consent.title]) {
      await next(SURVEY.next);
      await waitFor(() => shows(title));
    }
    await next(SURVEY.finish);
    await waitFor(() => posts('start').length === 1);
    expect(posts('start')[0]).toMatchObject({ userName: 'Lena' });
    await waitFor(() => sessionStorage.length === 0);
  });

  it('asks for the start at login, and turns it on only once Personal has started', async () => {
    const posted = inTheApp(false);
    const asked = (): unknown[] => posted.filter(({ type }) => type === OPEN_AT_LOGIN_SET_MESSAGE).map(({ on }) => on);
    const start = sequence(STUB_FAILURE, { state: personalState() });
    await open(fresh, { 'POST /personal/start': start });
    for (const title of [SURVEY.style.title, SURVEY.times.title]) {
      await next(SURVEY.next);
      await waitFor(() => shows(title));
    }
    await waitFor(() => loginSwitch() !== null);
    expect(loginSwitch()!.getAttribute('aria-checked')).toBe('false');
    await press(loginSwitch()!);
    unmountAll();
    api?.();

    await open(fresh, { 'POST /personal/start': start });
    await waitFor(() => loginSwitch()?.getAttribute('aria-checked') === 'true', 4_000);
    await next(SURVEY.next);
    await next(SURVEY.finish);
    await waitFor(() => button(SURVEY.tryAgain) !== undefined);
    expect(asked()).toEqual([]);
    await next(SURVEY.tryAgain);
    await waitFor(() => asked().length > 0);
    expect(asked()).toEqual([true]);
    expect(posts('start')[0]).not.toHaveProperty('login');
  });

  it('does not ask for the start at login of another computer', async () => {
    inTheApp(true);
    await open(fresh);
    onStudio();
    for (const title of [SURVEY.style.title, SURVEY.times.title]) {
      await next(SURVEY.next);
      await waitFor(() => shows(title));
    }
    expect(loginSwitch()).toBeNull();
  });

  it('keeps no answers of what was deleted', async () => {
    await open(fresh);
    await waitFor(() => byLabel(document.body, SURVEY.name.label) !== null, 4_000);
    type(byLabel(document.body, SURVEY.name.label) as HTMLInputElement, 'Lena');
    expect(sessionStorage.getItem(sessionStorage.key(0)!)).toContain('Lena');
    act(() => forgetShown());
    expect(sessionStorage).toHaveLength(0);
  });
});

describe('the Off page', () => {
  it('deletes everything after one question, and then the first run is there again', async () => {
    await open(personalState({ on: false }), { 'POST /personal/reset': { state: fresh } });
    await next(PERSONAL.off.remove);
    await waitFor(() => shows(MEMORY_PAGE.removeAll.all.title));
    expect(posts('reset')).toEqual([]);
    const dialog = byRole(document.body, 'dialog')!;
    await press([...dialog.querySelectorAll('button')].find((node) => node.textContent === PERSONAL.off.remove)!);
    await waitFor(() => shows(SURVEY.name.title), 3_000);
    expect(posts('reset')).toEqual([{ what: 'all' }]);
  });

  it('of another computer has no Delete everything', async () => {
    await open(personalState({ on: false }));
    await waitFor(() => button(PERSONAL.off.remove) !== undefined);
    onStudio();
    await waitFor(() => button(PERSONAL.off.remove) === undefined);
    expect(button(PERSONAL.off.export)).toBeDefined();
  });
});

describe('a store that does not open', () => {
  it('still lets the user turn Personal off, and leads to its settings', async () => {
    const problem = 'unreadable';
    await open(personalState({ problem }), {
      'POST /personal/power': { state: personalState({ problem, on: false }) },
    });
    await waitFor(() => button(PERSONAL.store.turnOff) !== undefined);
    expect(shows(PERSONAL.store.isOff)).toBe(false);
    expect(byRole(document.body, 'link', PERSONAL.store.settings)!.getAttribute('href')).toBe(
      '/settings?section=personal',
    );
    await next(PERSONAL.store.turnOff);
    await waitFor(() => shows(SETTINGS_PERSONAL.turnOff.laterToo));
    const dialog = byRole(document.body, 'dialog')!;
    await press(byRole(dialog, 'button', SETTINGS_PERSONAL.turnOff.confirm)!);
    await waitFor(() => posts('power').length === 1);
    expect(posts('power')).toEqual([{ on: false }]);
    await waitFor(
      () => byRole(document.body, 'dialog') === null && button(PERSONAL.store.turnOff) === undefined,
      3_000,
    );
    expect(shows(PERSONAL.store.isOff)).toBe(true);
    expect(button(PERSONAL.store.unreadable.aside)).toBeDefined();
  });

  it('of another computer is set aside there, not from here', async () => {
    await open(personalState({ problem: 'unreadable' }));
    await waitFor(() => button(PERSONAL.store.unreadable.aside) !== undefined);
    onStudio();
    await waitFor(() => shows('Open Portato on Studio itself.'));
    expect(button(PERSONAL.store.unreadable.aside)).toBeUndefined();
  });
});
