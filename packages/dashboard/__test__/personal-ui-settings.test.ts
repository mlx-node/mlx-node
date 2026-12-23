/** @vitest-environment happy-dom */

/** Settings, Personal: texts that are saved when the typing rests, choices the host refuses, the question before Off. */

import { act, createElement } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { BRIEF_LATE_MAX_MS } from '../src/personal/brief.js';
import type { PersonalSettings, PersonalState } from '../src/personal/types.js';
import type { ApiCall } from '../src/runtime.js';
import { NOTIFICATION_PREFERENCES_WORDS as NOTIFY } from '../ui/src/components/arc-x/notification-preferences/notification-preferences.js';
import {
  NOTIFICATIONS_GET_MESSAGE,
  NOTIFICATIONS_MESSAGE,
  NOTIFICATIONS_SET_MESSAGE,
} from '../ui/src/lib/notification-settings.js';
import {
  BACKGROUND_MESSAGE,
  OPEN_AT_LOGIN_SET_MESSAGE,
  resetBackgroundForTest,
} from '../ui/src/lib/personal/background.js';
import { SETTINGS_PERSONAL as WORDS } from '../ui/src/lib/personal/personal-settings-strings.js';
import { forgetShown } from '../ui/src/lib/personal/resource.js';
import { SETTINGS } from '../ui/src/lib/settings-strings.js';
import { resetStatusIconForTest, STATUS_ICON_SET_MESSAGE } from '../ui/src/lib/status-icon.js';
import { toast } from '../ui/src/lib/toast.js';
import type { RemoteState } from '../ui/src/lib/types.js';
import { whatStops } from '../ui/src/pages/personal/turn-off.js';
import { AppShell } from '../ui/src/shell/app-shell.js';
import { APP_ROUTES } from '../ui/src/shell/routes.js';
import { flush, mount, unmountAll } from './helpers/mount.js';
import { personalJob, personalState } from './helpers/personal-ui.js';
import {
  accessibleName,
  allByRole,
  byLabel,
  byRole,
  deferred,
  hostModel,
  press,
  READY_CHAT_HOST,
  sequence,
  STUB_FAILURE,
  stubApi,
  type ApiStub,
  type StubbedApi,
  waitFor,
} from './render.js';

const settings = (more: Partial<PersonalSettings> = {}): PersonalSettings => ({
  agentName: 'Ada',
  userName: '',
  style: 'short',
  styleNote: '',
  language: null,
  brief: { on: true, time: '08:00', days: 'daily', wishes: '' },
  quiet: { on: true, from: '22:00', to: '07:30' },
  perDay: 8,
  timeZone: null,
  learn: true,
  modelId: null,
  onBattery: false,
  notesElsewhere: false,
  ...more,
});

let api: StubbedApi | undefined;
let calls: ApiCall[] = [];
let router: ReturnType<typeof createMemoryRouter>;
/** What the host has saved, and how many changes it refuses first. */
let kept = settings();
let refusals = 0;
/** What the first changes get instead, when the test says so. */
let late: unknown[] = [];

async function open(routes: ApiStub = {}, state: PersonalState = personalState(), section = 'personal'): Promise<void> {
  calls = [];
  const host: ApiStub = {
    '/downloads': { jobs: [] },
    '/personal/state': { state },
    '/personal/settings': { settings: kept },
    '/personal/jobs': { jobs: [] },
    ...routes,
  };
  api = stubApi(host, {
    onCall: (call) => {
      calls.push(call);
      if (call.method !== 'PUT') return;
      const answer = late.shift();
      if (answer !== undefined) {
        host['PUT /personal/settings'] = answer;
        return;
      }
      if (refusals > 0) {
        refusals -= 1;
        host['PUT /personal/settings'] = STUB_FAILURE;
        return;
      }
      kept = { ...kept, ...(call.body as Partial<PersonalSettings>) };
      host['PUT /personal/settings'] = host['/personal/settings'] = { settings: kept };
    },
    chat: { host: { ...READY_CHAT_HOST, models: [hostModel('mlx/one', 8_192)], defaultModelId: 'mlx/one' } },
  });
  const children = APP_ROUTES.map(({ path, element }) => ({ path, element: createElement(element) }));
  router = createMemoryRouter([{ element: createElement(AppShell), children }], {
    initialEntries: [`/settings?section=${section}`],
  });
  mount(createElement(RouterProvider, { router }));
  await flush();
}

const shows = (words: string): boolean => (document.body.textContent ?? '').includes(words);
const loaded = (): Promise<void> => waitFor(() => byLabel(document.body, WORDS.about.agentName) !== null, 4_000);
const saved = (): unknown[] => calls.filter(({ method }) => method === 'PUT').map(({ body }) => body);
const pause = (ms: number): Promise<void> => act(() => new Promise<void>((resolve) => setTimeout(resolve, ms)));
const field = (label: string): HTMLInputElement => byLabel(document.body, label) as HTMLInputElement;
function control(role: string, name: string): HTMLElement {
  const found = allByRole(document.body, role).find((node) => accessibleName(node) === name);
  if (found === undefined) throw new Error(`no ${role} "${name}"`);
  return found;
}
function type(target: HTMLInputElement | HTMLTextAreaElement, text: string): void {
  act(() => {
    target.focus();
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(target), 'value')!.set!.call(target, text);
    target.dispatchEvent(new Event('input', { bubbles: true }));
  });
}
const isOn = (name: string): boolean => control('switch', name).getAttribute('aria-checked') === 'true';

afterEach(async () => {
  kept = settings();
  refusals = 0;
  late = [];
  unmountAll();
  act(() => forgetShown());
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  resetBackgroundForTest();
  resetStatusIconForTest();
  vi.restoreAllMocks();
});

describe('a text', () => {
  it('is saved once, when the typing rests or the field is left', async () => {
    await open();
    await loaded();
    const name = field(WORDS.about.agentName);
    for (const text of ['M', 'Mira', 'Mira   Lu ']) type(name, text);
    expect(saved()).toEqual([]);
    act(() => name.blur());
    await waitFor(() => name.value === 'Mira Lu');
    await pause(900);
    expect(saved()).toEqual([{ agentName: 'Mira Lu' }]);
  });

  it('stays in the field with the reason when it was not saved, and goes with Try again', async () => {
    refusals = 1;
    await open();
    await loaded();
    const line = field(WORDS.about.styleNote);
    type(line, 'No small talk');
    act(() => line.blur());
    await waitFor(() => line.getAttribute('aria-invalid') === 'true');
    expect(line.value).toBe('No small talk');
    await press(control('button', WORDS.again));
    await waitFor(() => line.getAttribute('aria-invalid') !== 'true');
    expect(line.value).toBe('No small talk');
    expect(saved()).toHaveLength(2);
  });

  it('that was typed after one that fails late has no reason under it', async () => {
    const first = deferred(STUB_FAILURE);
    late = [first.body];
    await open();
    await loaded();
    const line = field(WORDS.about.styleNote);
    type(line, 'No small talk');
    act(() => line.blur());
    type(line, 'No jokes');
    act(() => line.blur());
    await waitFor(() => saved().length === 2);
    first.release();
    await pause(50);
    expect(line.getAttribute('aria-invalid')).not.toBe('true');
    expect(line.value).toBe('No jokes');
  });

  it('that must not be empty comes back', async () => {
    await open();
    await loaded();
    const name = field(WORDS.about.agentName);
    type(name, '  ');
    act(() => name.blur());
    expect(name.value).toBe('Ada');
    await pause(20);
    expect(saved()).toEqual([]);
  });

  it('comes back with Escape while it is not saved yet', async () => {
    await open();
    await loaded();
    const name = field(WORDS.about.agentName);
    type(name, 'Mira');
    const escape = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
    act(() => void name.dispatchEvent(escape));
    expect(escape.defaultPrevented).toBe(true);
    expect(name.value).toBe('Ada');
    act(() => name.blur());
    await pause(900);
    expect(saved()).toEqual([]);
  });

  it('is saved when the page is left, and says it when that fails', async () => {
    const error = vi.spyOn(toast, 'error');
    refusals = 1;
    await open();
    await loaded();
    type(field(WORDS.about.userName), 'Lena');
    await act(() => router.navigate('/settings'));
    await waitFor(() => error.mock.calls.length > 0);
    expect(saved()).toEqual([{ userName: 'Lena' }]);
    expect(error.mock.calls[0]).toEqual([WORDS.saveFailed, { description: `${WORDS.about.userName}: Lena` }]);
  });
});

describe('a choice', () => {
  it('to have no brief stays when wishes are saved after it', async () => {
    await open();
    await loaded();
    type(field(WORDS.brief.wishes), 'Deadlines first');
    act(() => control('switch', WORDS.brief.on).click());
    await waitFor(() => saved().length === 2, 3_000);
    expect(saved().at(-1)).toEqual({ brief: { ...settings().brief, on: false, wishes: 'Deadlines first' } });
    expect(isOn(WORDS.brief.on)).toBe(false);
  });

  it('that the host refuses goes back, with the other fields of its group as they were', async () => {
    const error = vi.spyOn(toast, 'error');
    await open();
    await loaded();
    await press(control('button', WORDS.brief.dayOptions.weekdays));
    await flush();
    refusals = 1;
    await press(control('switch', WORDS.brief.on));
    await waitFor(() => error.mock.calls.length > 0);
    expect(isOn(WORDS.brief.on)).toBe(true);
    expect(saved()).toEqual([
      { brief: { on: true, time: '08:00', days: 'weekdays', wishes: '' } },
      { brief: { on: false, time: '08:00', days: 'weekdays', wishes: '' } },
    ]);
    expect(control('button', WORDS.brief.dayOptions.weekdays).getAttribute('aria-pressed')).toBe('true');
  });

  it('about notifications takes one along that has no answer yet', async () => {
    const first = deferred(STUB_FAILURE);
    late = [first.body];
    await open();
    await loaded();
    await press(control('switch', NOTIFY.quiet));
    // The two times fold away before it.
    await press(allByRole(byRole(document.body, 'group', NOTIFY.label)!, 'combobox').at(-1)!);
    await press(allByRole(document.body, 'option').find(({ textContent }) => textContent === NOTIFY.noLimit)!);
    await waitFor(() => saved().length === 2);
    first.release();
    const quiet = { ...settings().quiet, on: false };
    await waitFor(() => shows(NOTIFY.saved));
    expect(saved()).toEqual([{ quiet }, { quiet, perDay: 0 }]);
    expect(isOn(NOTIFY.quiet)).toBe(false);
    expect(shows(NOTIFY.failed)).toBe(false);
  });

  it('of a model that is gone says so, and can go back to the one of Chat', async () => {
    kept = settings({ modelId: 'mlx/gone' });
    await open();
    await loaded();
    expect(shows(WORDS.work.modelGone)).toBe(true);
    const useChat = control('button', WORDS.work.useChat);
    act(() => useChat.focus());
    await press(useChat);
    await waitFor(() => shows(WORDS.work.asChat));
    expect(saved()).toEqual([{ modelId: null }]);
    expect(document.activeElement?.tagName).toBe('BUTTON');
  });

  it('about another computer shows only while the engine of one is used', async () => {
    await open({}, personalState({ engineElsewhere: { allowed: false } }));
    await loaded();
    expect(isOn(WORDS.memory.elsewhere)).toBe(false);
    act(() => api!.emitChatHost({ type: 'personal', state: personalState() }));
    await waitFor(() => !shows(WORDS.memory.elsewhere));
  });
});

describe('Off', () => {
  it('asks first and names what stops', async () => {
    const jobs = [
      personalJob({ id: 'j_1', kind: 'reminder' }),
      personalJob({ id: 'j_2', kind: 'reminder' }),
      personalJob({ id: 'j_3', kind: 'routine' }),
      personalJob({ id: 'j_4', kind: 'monitor', state: 'paused' }),
    ];
    await open({ '/personal/jobs': { jobs }, 'POST /personal/power': { state: personalState({ on: false }) } });
    await loaded();
    const power = control('switch', WORDS.power.title);
    act(() => power.focus());
    await press(power);
    await waitFor(() => shows('2 reminders, 1 routine and the brief stop. Your notes stay on this computer.'));
    await press(control('button', 'Cancel'));
    await waitFor(() => document.activeElement === power);
    expect(isOn(WORDS.power.title)).toBe(true);
    expect(calls.some(({ path }) => path.endsWith('/power'))).toBe(false);

    await press(power);
    await waitFor(() => byRole(document.body, 'button', WORDS.turnOff.confirm) !== null);
    await press(control('button', WORDS.turnOff.confirm));
    await waitFor(() => !isOn(WORDS.power.title));
    expect(calls.filter(({ path }) => path.endsWith('/power')).map(({ body }) => body)).toEqual([{ on: false }]);
  });

  it('has a sentence for one thing, for none, and for a list that did not load', () => {
    expect(whatStops([personalJob()], false)).toBe('1 routine stops.');
    expect(whatStops([], true)).toBe('The brief stops.');
    expect(whatStops([], false)).toBe(WORDS.turnOff.nothing);
    expect(whatStops(null, true)).toBe(WORDS.turnOff.unknown);
  });
});

describe('with data that does not open', () => {
  const problem = 'locked';

  it('still offers the switch and the settings, and not what needs the data', async () => {
    await open(
      { 'POST /personal/power': { state: personalState({ problem, on: false }) } },
      personalState({ problem }),
    );
    await loaded();
    expect(shows(WORDS.instead.problem)).toBe(true);
    expect(byRole(document.body, 'link', WORDS.memory.open)).toBeNull();
    expect(byRole(document.body, 'button', WORDS.remove.action)).toBeNull();
    await press(control('switch', WORDS.memory.learn));
    await waitFor(() => saved().length === 1);
    expect(saved()).toEqual([{ learn: false }]);

    expect(shows(WORDS.power.onLater)).toBe(true);
    await press(control('switch', WORDS.power.title));
    await waitFor(() => shows(WORDS.turnOff.laterToo));
    await press(control('button', WORDS.turnOff.confirm));
    await waitFor(() => !isOn(WORDS.power.title));
    expect(shows(WORDS.power.offAnyway)).toBe(true);
  });
});

describe('Delete everything', () => {
  it('leaves the keyboard at what stands there afterwards', async () => {
    await open({ 'POST /personal/reset': { state: personalState({ on: false, isSetUp: false }) } });
    await loaded();
    const remove = control('button', WORDS.remove.action);
    act(() => remove.focus());
    await press(remove);
    await waitFor(() => byRole(document.body, 'dialog') !== null);
    const confirm = byRole(byRole(document.body, 'dialog')!, 'button', WORDS.remove.action)!;
    act(() => confirm.focus());
    await press(confirm);
    await waitFor(() => shows(WORDS.instead.firstRun) && byRole(document.body, 'dialog') === null, 3_000);
    await pause(20);
    expect(document.activeElement).not.toBe(document.body);
    expect(document.activeElement!.textContent).toContain(WORDS.instead.firstRun);
  });
});

describe('the words about the brief', () => {
  it('say how late it still comes', () => {
    expect(BRIEF_LATE_MAX_MS / 3_600_000).toBe(4);
    expect(WORDS.brief.sleep).toContain('up to 4 hours late');
  });
});

describe('where the settings cannot be shown', () => {
  it('leads to the page of Personal before the first run', async () => {
    await open({}, personalState({ on: false, isSetUp: false }));
    await waitFor(() => shows(WORDS.instead.firstRun));
    expect(control('link', WORDS.instead.setUp).getAttribute('href')).toBe('/personal');
    expect(allByRole(document.body, 'switch')).toHaveLength(0);
  });

  it('tries again when they did not load', async () => {
    await open({ '/personal/settings': sequence(STUB_FAILURE, STUB_FAILURE, { settings: settings() }) });
    await waitFor(() => byRole(document.body, 'button', WORDS.again) !== null);
    expect(shows(WORDS.loadFailed)).toBe(true);
    await press(control('button', WORDS.again));
    await waitFor(() => byRole(document.body, 'button', WORDS.again) !== null);
    await press(control('button', WORDS.again));
    await loaded();
  });
});

describe('what belongs to this computer', () => {
  interface Posted {
    type?: string;
    requestId?: string;
  }

  function inTheApp(): Posted[] {
    const posted: Posted[] = [];
    vi.spyOn(customElements, 'get').mockImplementation((name: string) =>
      name === 'webview' ? (HTMLElement as unknown as CustomElementConstructor) : undefined,
    );
    vi.spyOn(window, 'postMessage').mockImplementation((message: unknown) => void posted.push(message as Posted));
    return posted;
  }
  function answer(posted: readonly Posted[], closingQuits: boolean, on = false): void {
    const { requestId } = posted.findLast(({ type }) => type === 'mlx:background-get')!;
    const background = { openAtLogin: { on, needsApproval: false }, closingQuits };
    const data = { type: BACKGROUND_MESSAGE, requestId, background };
    act(() => void window.dispatchEvent(new MessageEvent('message', { data, source: window })));
  }

  it('has the words of a notification, and what they mean', async () => {
    const posted = inTheApp();
    await open({}, personalState(), 'notifications');
    await waitFor(() => posted.some((message) => message.type === NOTIFICATIONS_GET_MESSAGE), 4_000);
    const { requestId } = posted.find((message) => message.type === NOTIFICATIONS_GET_MESSAGE)!;
    const shown = { needs: true, finished: true, tells: 'words', sound: 'off' };
    const data = { type: NOTIFICATIONS_MESSAGE, requestId, settings: shown };
    act(() => void window.dispatchEvent(new MessageEvent('message', { data, source: window })));
    await press(control('button', SETTINGS.notifications.tellWords.fixed));
    expect(shows(SETTINGS.notifications.tellsNote.fixed)).toBe(true);
    expect(posted.findLast((message) => message.type === NOTIFICATIONS_SET_MESSAGE)).toMatchObject({
      settings: { ...shown, tells: 'fixed' },
    });
  });

  it('is not on a page outside the app', async () => {
    await open();
    await loaded();
    expect(shows(WORDS.background.title)).toBe(false);
  });

  it('shows the icon when closing the window would stop Personal, and the row goes away', async () => {
    const posted = inTheApp();
    await open();
    await loaded();
    answer(posted, true);
    const show = control('button', WORDS.background.showIcon);
    act(() => show.focus());
    await press(show);
    expect(posted.find(({ type }) => type === STATUS_ICON_SET_MESSAGE)).toMatchObject({ show: true });
    answer(posted, false);
    expect(shows(WORDS.background.closing)).toBe(false);
    expect(document.activeElement).toBe(control('switch', WORDS.background.login));
  });

  it('can still stop the start at login after everything was deleted', async () => {
    const posted = inTheApp();
    await open({}, personalState({ on: false, isSetUp: false }));
    await waitFor(() => shows(WORDS.instead.firstRun));
    answer(posted, true);
    expect(shows(WORDS.background.title)).toBe(false);
    act(() => void window.dispatchEvent(new Event('focus')));
    answer(posted, true, true);
    expect(allByRole(document.body, 'switch').map(accessibleName)).toEqual([WORDS.background.login]);
    expect(shows(WORDS.background.closing)).toBe(false);
    await press(control('switch', WORDS.background.login));
    expect(posted.findLast(({ type }) => type === OPEN_AT_LOGIN_SET_MESSAGE)).toMatchObject({ on: false });
    expect(isOn(WORDS.background.login)).toBe(false);
  });

  it('is not offered for the Personal of another computer, and neither is Delete everything', async () => {
    const posted = inTheApp();
    await open();
    await loaded();
    answer(posted, true);
    expect(byRole(document.body, 'button', WORDS.remove.action)).not.toBeNull();
    const state = {
      isRemoteSession: true,
      active: { mode: 'control', hostId: 'h_1', hostName: 'Studio', hostAddress: null },
      savedHosts: [],
    } as unknown as RemoteState;
    act(() => api!.emitLive({ type: 'remote', state } as never));
    await waitFor(() => shows('Studio'));
    expect(shows(WORDS.background.title)).toBe(false);
    expect(byRole(document.body, 'button', WORDS.remove.action)).toBeNull();
    await press(control('switch', WORDS.power.title));
    await waitFor(() => shows('Your notes stay on Studio.'));
  });
});
