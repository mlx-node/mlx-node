/** @vitest-environment happy-dom */

/** The page of Personal: what it shows in each state, its tabs, its place in the sidebar, and what MAIN tells it. */

import { act, createElement, type ReactElement } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { ApiCall } from '../src/runtime.js';
import { ONBOARDING_SURVEY_WORDS } from '../ui/src/components/arc-x/onboarding-survey/onboarding-survey.js';
import { NOTIFICATIONS_GET_MESSAGE, NOTIFICATIONS_MESSAGE } from '../ui/src/lib/notification-settings.js';
import { onOpenTarget, OPEN_TARGET_MESSAGE } from '../ui/src/lib/open-target.js';
import {
  BACKGROUND_GET_MESSAGE,
  BACKGROUND_MESSAGE,
  OPEN_AT_LOGIN_SET_MESSAGE,
  resetBackgroundForTest,
  setOpenAtLogin,
  useBackground,
} from '../ui/src/lib/personal/background.js';
import { PERSONAL } from '../ui/src/lib/personal/personal-strings.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import { AppShell } from '../ui/src/shell/app-shell.js';
import { APP_ROUTES } from '../ui/src/shell/routes.js';
import { flush, mount, unmountAll } from './helpers/mount.js';
import { personalJob, personalNote, personalState } from './helpers/personal-ui.js';
import { allByRole, byRole, press, STUB_FAILURE, stubApi, type ApiStub, type StubbedApi, waitFor } from './render.js';

let api: StubbedApi | undefined;
let calls: ApiCall[] = [];
let router: ReturnType<typeof createMemoryRouter>;

const LISTS: ApiStub = {
  '/downloads': { jobs: [] },
  '/personal/thread': { parts: [], hasMore: false },
  '/personal/jobs': { jobs: [personalJob()] },
  '/personal/jobs/ended': { jobs: [], hasMore: false },
  '/personal/notes': { notes: [personalNote()], hasMore: false, total: 1 },
  '/personal/changes': { changes: [], hasMore: false },
  '/personal/activity': { items: [], hasMore: false },
  '/personal/settings': STUB_FAILURE,
};

async function open(path: string, routes: ApiStub): Promise<HTMLElement> {
  calls = [];
  api = stubApi({ ...LISTS, ...routes }, { onCall: (call) => calls.push(call) });
  const children = APP_ROUTES.map(({ path: at, element }) => ({ path: at, element: createElement(element) }));
  router = createMemoryRouter([{ element: createElement(AppShell), children }], { initialEntries: [path] });
  const container = mount(createElement(RouterProvider, { router }));
  await flush();
  return container;
}

const text = (): string => document.body.textContent ?? '';
const shows = (words: string): Promise<void> => waitFor(() => text().includes(words), 4_000);
function control(container: HTMLElement, role: string, name: string): HTMLElement {
  const found = byRole(container, role, name);
  if (found === null) throw new Error(`no ${role} "${name}"`);
  return found;
}
const push = (more: Parameters<typeof personalState>[0]): void =>
  act(() => api!.emitChatHost({ type: 'personal', state: personalState(more) }));

afterEach(async () => {
  unmountAll();
  act(() => forgetShown());
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  resetBackgroundForTest();
  vi.restoreAllMocks();
});

describe('what stands in the place of the tabs', () => {
  it('asks the questions first, and shows the tabs when the start worked', async () => {
    const container = await open('/personal', {
      '/personal/state': { state: personalState({ on: false, isSetUp: false }) },
      'POST /personal/start': { state: personalState() },
    });
    const { next, finish } = ONBOARDING_SURVEY_WORDS;
    for (const name of [next, next, next, finish]) {
      // Only the button says that the questions are there: their title is also the word of the sidebar.
      await waitFor(() => byRole(container, 'button', name) !== null, 4_000);
      expect(allByRole(container, 'tab')).toHaveLength(0);
      await press(control(container, 'button', name));
    }
    await waitFor(() => allByRole(container, 'tab').length === 4, 4_000);
    const start = calls.find(({ path }) => path === '/api/personal/start');
    expect(start?.body).toMatchObject({ brief: { on: true, time: '08:00', days: 'daily', wishes: '' }, learn: true });
  });

  it('turns on from the Off page and stays on the tab of the address', async () => {
    const container = await open('/personal/memory', {
      '/personal/state': { state: personalState({ on: false }) },
      'POST /personal/power': { state: personalState() },
    });
    await shows(PERSONAL.off.title);
    await press(control(container, 'button', PERSONAL.off.on));
    await waitFor(() => allByRole(container, 'tab').length === 4);
    expect(control(container, 'tab', PERSONAL.tabs.memory).getAttribute('aria-selected')).toBe('true');
    expect(document.activeElement).not.toBe(document.body);
  });

  it('offers to set the file aside only for a damaged one', async () => {
    const container = await open('/personal', { '/personal/state': { state: personalState({ problem: 'newer' }) } });
    await shows(PERSONAL.store.newer.title);
    const names = (): string[] => allByRole(container, 'button').map((button) => button.textContent!.trim());
    expect(names()).not.toContain(PERSONAL.store.unreadable.aside);
    push({ problem: 'unreadable' });
    await shows(PERSONAL.store.unreadable.title);
    expect(names()).toContain(PERSONAL.store.unreadable.aside);
  });

  it('says that the host is too old when the address is opened by hand, and the item is away', async () => {
    const container = await open('/personal', {});
    await shows(PERSONAL.missing.title);
    const links = [...container.querySelectorAll('nav[aria-label="Sections"] a')].map((link) => link.textContent);
    expect(links).toHaveLength(11);
    expect(links).not.toContain('Personal');
  });

  it('tries again after a failed first load', async () => {
    const container = await open('/personal', { '/personal/state': STUB_FAILURE });
    await shows(PERSONAL.load.title);
    const before = calls.filter(({ path }) => path === '/api/personal/state').length;
    await press(control(container, 'button', PERSONAL.load.again));
    await waitFor(() => calls.filter(({ path }) => path === '/api/personal/state').length > before);
  });
});

describe('the tabs', () => {
  it('move with the arrow keys and keep the focus while the address changes', async () => {
    const container = await open('/personal', { '/personal/state': { state: personalState() } });
    await waitFor(() => allByRole(container, 'tab').length === 4);
    const thread = control(container, 'tab', PERSONAL.tabs.thread);
    act(() => thread.focus());
    await act(async () => {
      thread.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
    });
    await waitFor(() => router.state.location.pathname === '/personal/routines');
    await shows('Papers');
    const routines = control(container, 'tab', PERSONAL.tabs.routines);
    expect(document.activeElement).toBe(routines);
    expect(routines.isConnected).toBe(true);
    expect(routines.getAttribute('aria-selected')).toBe('true');
    expect(document.title).toContain('Routines');
  });

  it('do not open an old tab when it only gets the focus back', async () => {
    const container = await open('/personal', { '/personal/state': { state: personalState() } });
    await waitFor(() => allByRole(container, 'tab').length === 4);
    const thread = control(container, 'tab', PERSONAL.tabs.thread);
    act(() => thread.focus());
    // The command menu or the browser's Back moves on while the focus is in the row, then gives the focus back.
    act(() => thread.blur());
    await act(() => router.navigate('/personal/memory'));
    await shows('80 m²');
    act(() => control(container, 'tab', PERSONAL.tabs.thread).focus());
    await flush();
    expect(router.state.location.pathname).toBe('/personal/memory');
  });

  it('put a click into the history once, and open again after Back', async () => {
    const container = await open('/personal/activity', { '/personal/state': { state: personalState() } });
    await waitFor(() => allByRole(container, 'tab').length === 4);
    const went: string[] = [];
    const end = router.subscribe(({ location, historyAction, navigation }) => {
      if (navigation.state === 'idle' && historyAction === 'PUSH') went.push(location.pathname);
    });
    // As the browser does it: the press and the focus come in one step.
    const click = (name: string): Promise<void> =>
      act(async () => {
        const tab = control(container, 'tab', name);
        tab.dispatchEvent(new MouseEvent('mousedown', { button: 0, bubbles: true, cancelable: true }));
        tab.focus();
      });
    await click(PERSONAL.tabs.memory);
    await shows('80 m²');
    expect(went).toEqual(['/personal/memory']);
    await act(() => router.navigate(-1));
    await waitFor(() => control(container, 'tab', PERSONAL.tabs.activity).getAttribute('aria-selected') === 'true');
    await click(PERSONAL.tabs.memory);
    await shows('80 m²');
    end();
    expect(went).toEqual(['/personal/memory', '/personal/memory']);
  });

  it('show one sidebar item with what needs the user, else a word for new messages', async () => {
    const container = await open('/personal/activity', { '/personal/state': { state: personalState({ needs: 2 }) } });
    const link = (): Element | null => container.querySelector('nav[aria-label="Sections"] a[href="/personal"]');
    await waitFor(() => link()?.textContent.includes('2 things need you') === true);
    expect(link()?.getAttribute('aria-current')).toBe('page');
    push({ unread: ['m_1'] });
    await flush();
    expect(link()?.outerHTML).toContain(PERSONAL.badge.unreadOne);
    expect(link()?.textContent).not.toContain('need');
  });
});

// ---- MAIN --------------------------------------------------------------------------------------------------------

interface Posted {
  type?: unknown;
  requestId?: unknown;
  on?: unknown;
}

function inTheApp(): Posted[] {
  const posted: Posted[] = [];
  vi.spyOn(customElements, 'get').mockImplementation((name: string) =>
    name === 'webview' ? (HTMLElement as unknown as CustomElementConstructor) : undefined,
  );
  vi.spyOn(window, 'postMessage').mockImplementation((message: unknown) => void posted.push(message as Posted));
  return posted;
}

function reply(data: unknown, source: MessageEventSource | null = window): void {
  act(() => void window.dispatchEvent(new MessageEvent('message', { data, source })));
}

describe('start at login', () => {
  function Switch(): ReactElement {
    const background = useBackground();
    const words = background === null ? 'unknown' : `on:${background.openAtLogin?.on} quits:${background.closingQuits}`;
    return createElement('p', null, words);
  }
  const state = (on: boolean) => ({ openAtLogin: { on, needsApproval: false }, closingQuits: true });

  it('shows what MAIN answers to the newest request alone', () => {
    const posted = inTheApp();
    mount(createElement(Switch));
    const first = posted.find(({ type }) => type === BACKGROUND_GET_MESSAGE)!;
    reply({ type: BACKGROUND_MESSAGE, requestId: 'other', background: state(true) });
    reply({ type: BACKGROUND_MESSAGE, requestId: first.requestId, background: state(true) }, null);
    expect(text()).toContain('unknown');
    reply({ type: BACKGROUND_MESSAGE, requestId: first.requestId, background: state(false) });
    expect(text()).toContain('on:false quits:true');

    act(() => setOpenAtLogin(true));
    expect(text()).toContain('on:true');
    const set = posted.find(({ type }) => type === OPEN_AT_LOGIN_SET_MESSAGE)!;
    expect(set.on).toBe(true);
    // The window gets the focus before MAIN has answered: asking now would drop that answer.
    act(() => void window.dispatchEvent(new Event('focus')));
    reply({ type: BACKGROUND_MESSAGE, requestId: set.requestId, background: state(false) });
    expect(text()).toContain('on:false');
  });
});

describe('notifications', () => {
  it('an answer without the words of Personal does not count', async () => {
    const { useNotificationSettings } = await import('../ui/src/lib/notification-settings.js');
    const Words = (): ReactElement => createElement('p', null, `tells:${useNotificationSettings()?.tells}`);
    const posted = inTheApp();
    mount(createElement(Words));
    const { requestId } = posted.find(({ type }) => type === NOTIFICATIONS_GET_MESSAGE)!;
    const settings = { needs: true, finished: true, sound: 'off' };
    reply({ type: NOTIFICATIONS_MESSAGE, requestId, settings });
    expect(text()).toContain('tells:undefined');
    reply({ type: NOTIFICATIONS_MESSAGE, requestId, settings: { ...settings, tells: 'fixed' } });
    expect(text()).toContain('tells:fixed');
  });

  it('a click opens Personal at its message', () => {
    const opened: string[] = [];
    const stop = onOpenTarget((path) => opened.push(path));
    reply({ type: OPEN_TARGET_MESSAGE, target: { kind: 'personal' } });
    reply({ type: OPEN_TARGET_MESSAGE, target: { kind: 'personal', message: 'm_1&x=1' } });
    stop();
    expect(opened).toEqual(['/personal', '/personal?m=m_1%26x%3D1']);
  });
});
