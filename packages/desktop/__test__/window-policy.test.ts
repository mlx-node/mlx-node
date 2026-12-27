import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vite-plus/test';

// Not via `@mlx-node/dashboard`: the barrel re-exports the guards from
// `rpc/protocol.js` but not this constant, and the SPA reaches it by relative
// path too. Imported rather than regex-matched so a rename over there fails to
// compile here instead of quietly weakening the assertion.
import * as rpcProtocol from '../../dashboard/src/rpc/protocol.js';
import { DASHBOARD_PORT_MESSAGE } from '../../dashboard/src/rpc/protocol.js';
import { FILE_PATH_FOUND_MESSAGE, FILE_PATH_MESSAGE } from '../../dashboard/ui/src/lib/attach-file.js';
import {
  NOTICES_ALLOW_MESSAGE as UI_NOTICES_ALLOW_MESSAGE,
  NOTICES_BLOCKED_MESSAGE as UI_NOTICES_BLOCKED_MESSAGE,
  NOTIFICATIONS_GET_MESSAGE as UI_NOTIFICATIONS_GET_MESSAGE,
  NOTIFICATIONS_MESSAGE as UI_NOTIFICATIONS_MESSAGE,
  NOTIFICATIONS_SET_MESSAGE as UI_NOTIFICATIONS_SET_MESSAGE,
} from '../../dashboard/ui/src/lib/notification-settings.js';
import {
  OPEN_TARGET_MESSAGE as UI_OPEN_TARGET_MESSAGE,
  OPEN_TARGET_READY_MESSAGE as UI_OPEN_TARGET_READY_MESSAGE,
  OPEN_TARGET_TAKEN_MESSAGE as UI_OPEN_TARGET_TAKEN_MESSAGE,
} from '../../dashboard/ui/src/lib/open-target.js';
import {
  WEB_SIGNIN_FIELD_MESSAGE as UI_WEB_SIGNIN_FIELD_MESSAGE,
  WEB_SIGNIN_MESSAGE as UI_WEB_SIGNIN_MESSAGE,
} from '../../dashboard/ui/src/lib/peek-types.js';
import { FOLDER_PICKED_MESSAGE, PICK_FOLDER_MESSAGE } from '../../dashboard/ui/src/lib/pick-folder.js';
import {
  PREVIEW_MESSAGE as UI_PREVIEW_MESSAGE,
  PREVIEW_OPEN_MESSAGE as UI_PREVIEW_OPEN_MESSAGE,
  PREVIEW_REQUEST_MESSAGE as UI_PREVIEW_REQUEST_MESSAGE,
} from '../../dashboard/ui/src/lib/preview.js';
import {
  STATUS_ICON_GET_MESSAGE as UI_STATUS_ICON_GET_MESSAGE,
  STATUS_ICON_MESSAGE as UI_STATUS_ICON_MESSAGE,
  STATUS_ICON_SET_MESSAGE as UI_STATUS_ICON_SET_MESSAGE,
} from '../../dashboard/ui/src/lib/status-icon.js';
import { isLoopbackHost as uiIsLoopbackHost } from '../../dashboard/ui/src/lib/web-address.js';
import {
  BROWSER_MESSAGE as UI_BROWSER_MESSAGE,
  BROWSER_REQUEST_MESSAGE as UI_BROWSER_REQUEST_MESSAGE,
  keyCommand,
  WEB_COMMAND_MESSAGE as UI_WEB_COMMAND_MESSAGE,
  WEB_COMMANDS as UI_WEB_COMMANDS,
  WEB_PEEK_MESSAGE as UI_WEB_PEEK_MESSAGE,
} from '../../dashboard/ui/src/lib/web-commands.js';
import {
  AGENT_TAB_ACTION_MESSAGE as UI_AGENT_TAB_ACTION_MESSAGE,
  AGENT_TAB_FOCUS_MESSAGE as UI_AGENT_TAB_FOCUS_MESSAGE,
  AGENT_TAB_MESSAGE as UI_AGENT_TAB_MESSAGE,
  AGENT_TAB_READY_MESSAGE as UI_AGENT_TAB_READY_MESSAGE,
} from '../../dashboard/ui/src/lib/web-view.js';
import { WINDOW_HIDDEN_MESSAGE as UI_WINDOW_HIDDEN_MESSAGE } from '../../dashboard/ui/src/lib/window-hidden.js';
import { createPreviewStore, PREVIEW_PARTITION, type Preview } from '../src/main/preview.js';
import { DEFAULT_SETTINGS, type NotificationSettings } from '../src/main/settings.js';
import {
  AGENT_TAB_ACTION_CHANNEL,
  AGENT_TAB_ACTION_MESSAGE,
  AGENT_TAB_CHANNEL,
  AGENT_TAB_FOCUS_CHANNEL,
  AGENT_TAB_FOCUS_MESSAGE,
  AGENT_TAB_LOAD_CHANNEL,
  AGENT_TAB_MESSAGE,
  AGENT_TAB_READY_CHANNEL,
  AGENT_TAB_READY_MESSAGE,
  agentPartition,
  applyAttachPlan,
  attachPlan,
  BACKGROUND_GET_MESSAGE,
  BACKGROUND_MESSAGE,
  type BackgroundState,
  BROWSER_FALLBACK_NAME,
  BROWSER_MESSAGE,
  BROWSER_REQUEST_MESSAGE,
  browserShortName,
  CLOSE_QUERY_TIMEOUT_MS,
  CONTROL_PANEL_BACKGROUND_CHANNEL,
  CONTROL_PANEL_BACKGROUND_GET_CHANNEL,
  CONTROL_PANEL_BROWSER_CHANNEL,
  CONTROL_PANEL_BROWSER_REQUEST_CHANNEL,
  CONTROL_PANEL_CLOSE_ANSWER_CHANNEL,
  CONTROL_PANEL_CLOSE_QUERY_CHANNEL,
  CONTROL_PANEL_FOLDER_CHANNEL,
  CONTROL_PANEL_NOTICES_ALLOW_CHANNEL,
  CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL,
  CONTROL_PANEL_NOTIFICATIONS_CHANNEL,
  CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL,
  CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL,
  CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL,
  CONTROL_PANEL_PICK_FOLDER_CHANNEL,
  CONTROL_PANEL_PORT_CHANNEL,
  CONTROL_PANEL_PREVIEW_CHANNEL,
  CONTROL_PANEL_PREVIEW_OPEN_CHANNEL,
  CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL,
  CONTROL_PANEL_READY_CHANNEL,
  CONTROL_PANEL_STATUS_ICON_CHANNEL,
  CONTROL_PANEL_STATUS_ICON_GET_CHANNEL,
  CONTROL_PANEL_STATUS_ICON_SET_CHANNEL,
  CONTROL_PANEL_URL,
  DEV_PARTITION,
  NOTICES_ALLOW_MESSAGE,
  NOTICES_BLOCKED_MESSAGE,
  NOTIFICATIONS_GET_MESSAGE,
  NOTIFICATIONS_MESSAGE,
  NOTIFICATIONS_SET_MESSAGE,
  OPEN_AT_LOGIN_SET_MESSAGE,
  OPEN_TARGET_CHANNEL,
  OPEN_TARGET_MESSAGE,
  OPEN_TARGET_READY_CHANNEL,
  OPEN_TARGET_READY_MESSAGE,
  OPEN_TARGET_TAKEN_CHANNEL,
  OPEN_TARGET_TAKEN_MESSAGE,
  type OpenTarget,
  PREVIEW_MESSAGE,
  PREVIEW_OPEN_MESSAGE,
  PREVIEW_REQUEST_MESSAGE,
  STATUS_ICON_GET_MESSAGE,
  STATUS_ICON_MESSAGE,
  STATUS_ICON_SET_MESSAGE,
  TRAFFIC_LIGHT_POSITION,
  WEB_COMMAND_CHANNEL,
  WEB_COMMAND_MESSAGE,
  WEB_COMMANDS,
  WEB_PARTITION,
  WINDOW_BACKGROUND,
  WINDOW_HIDDEN_CHANNEL,
  WINDOW_HIDDEN_MESSAGE,
  classifyGuestNavigation,
  classifyLocalNavigation,
  classifyNavigation,
  classifyPreviewNavigation,
  closeWindowAction,
  createBackgroundGet,
  createBrowserAnswer,
  createCloseQuery,
  createFolderPicker,
  createHiddenNotice,
  createNoticesAllow,
  createNotificationsGet,
  createNotificationsSet,
  createOpenAtLoginSet,
  createPreviewAnswer,
  createPreviewOpener,
  createStatusIconGet,
  createStatusIconSet,
  createTargetLink,
  devCertificateVerdict,
  FOLDER_DIALOG_OPTIONS,
  isLoopbackHost,
  isLoopbackUrl,
  type KeyInput,
  type LinkMenuInput,
  linkContextMenu,
  WEB_PEEK_CHANNEL,
  WEB_PEEK_MESSAGE,
  type WebMenuInput,
  webContextMenu,
  webShortcut,
  webviewDevTools,
  webviewFramePreload,
  webviewPartition,
  windowBackground,
  windowChromeOptions,
} from '../src/main/window-policy.js';
import * as windowPolicy from '../src/main/window-policy.js';
import {
  FIELD_PX_MAX,
  PEEK_FORMS_MAX,
  PEEK_FRAME_KEY_MAX,
  PEEK_TITLE_MAX,
  WEB_SIGNIN_CHANNEL,
  WEB_SIGNIN_FIELD_CHANNEL,
  WEB_SIGNIN_FIELD_MESSAGE,
  WEB_SIGNIN_MESSAGE,
} from '../src/onepassword/peek-protocol.js';
import { HELPER_ORIGIN_MAX } from '../src/onepassword/protocol.js';
import { fakeElectron, loadPreload } from './frame-preload-load.js';

const PREVIEW_ID = '0f8fad5b-d9cb-469f-a165-70867728950e';
const OTHER_ID = '6ba7b810-9dad-41d1-80b4-00c04fd430c8';

describe('webview policy', () => {
  it('keeps web pages in their own persistent session', () => {
    expect(WEB_PARTITION).toBe('persist:web');
  });

  it('attaches an https page to the web session and a known preview to the preview session, by src alone', () => {
    const known = (id: string): boolean => id === PREVIEW_ID;
    expect(webviewPartition('https://github.com/nodejs/node/pull/1', known)).toBe(WEB_PARTITION);
    expect(webviewPartition(`preview://${PREVIEW_ID}/`, known)).toBe(PREVIEW_PARTITION);
    for (const src of [
      'http://localhost:5173/',
      'https://localhost/',
      'http://127.0.0.1:8080/app',
      'https://app.localhost:3000/',
      'http://[::1]:5173/',
    ]) {
      expect(webviewPartition(src, known), src).toBe(DEV_PARTITION);
    }
    for (const src of [
      `preview://${OTHER_ID}/`,
      `preview://${PREVIEW_ID}/x`,
      `preview://${PREVIEW_ID}/#a`,
      `preview://${PREVIEW_ID}`,
      'http://github.com/',
      'http://0.0.0.0:5173/',
      'http://192.168.1.5:5173/',
      'ws://localhost:5173/',
      'app://mlx/',
      'file:///etc/passwd',
      'javascript:1',
      'data:text/html,x',
      '',
    ]) {
      expect(webviewPartition(src, known), src).toBeNull();
    }
  });

  // Mutation: checking https before loopback puts https://localhost in the web session, beside the user's sign-ins.
  it('never puts a server on this machine in the web session', () => {
    for (const src of ['https://localhost/', 'https://127.0.0.1:8443/', 'https://[::1]/', 'https://a.localhost/']) {
      expect(
        webviewPartition(src, () => false),
        src,
      ).not.toBe(WEB_PARTITION);
    }
  });

  it('knows a host on this machine by its name or its loopback address only', () => {
    for (const host of [
      'localhost',
      'LOCALHOST',
      'localhost.',
      'app.localhost',
      'a.b.localhost',
      '127.0.0.1',
      '127.1.2.3',
      '127.255.255.255',
      '[::1]',
      '::1',
    ]) {
      expect(isLoopbackHost(host), host).toBe(true);
    }
    for (const host of [
      '',
      '0.0.0.0',
      '192.168.1.5',
      '10.0.0.1',
      '128.0.0.1',
      '127.0.0.256',
      '127.0.0',
      '127.0.0.1.2',
      '127.0.0.1a',
      '[::ffff:7f00:1]',
      '[::2]',
      'localhost.evil.com',
      'evillocalhost',
      '.localhost',
      'a..localhost',
      'localhost..',
    ]) {
      expect(isLoopbackHost(host), host).toBe(false);
    }
  });

  // The SPA picks a tab's kind with its own copy; MAIN picks the session. A host they disagree on lands in a tab of
  // one kind with the session of the other.
  it('agrees with the SPA on every host', () => {
    const hosts = ['localhost', 'a.localhost', '127.0.0.1', '[::1]', '0.0.0.0', 'localhost.evil.com', '.localhost'];
    for (const host of hosts) expect(uiIsLoopbackHost(host), host).toBe(isLoopbackHost(host));
    for (const url of ['http://localhost:5173/', 'https://127.0.0.1/', 'http://[::1]:3000/', 'http://0.0.0.0:1/']) {
      expect(isLoopbackHost(new URL(url).hostname), url).toBe(isLoopbackUrl(url));
    }
  });

  it('keeps https in the view, sends http, mail and this machine out, refuses the rest', () => {
    expect(classifyGuestNavigation('https://github.com/login')).toBe('allow');
    expect(classifyGuestNavigation('http://example.com/')).toBe('external');
    expect(classifyGuestNavigation('mailto:a@b.co')).toBe('external');
    for (const url of ['https://localhost/', 'http://localhost:5173/', 'https://127.0.0.1/', 'http://[::1]/']) {
      expect(classifyGuestNavigation(url), url).toBe('external');
    }
    for (const url of ['app://mlx/', 'file:///etc/passwd', 'javascript:alert(1)', 'data:text/html,x', 'not a url']) {
      expect(classifyGuestNavigation(url), url).toBe('block');
    }
  });

  it('keeps a local page on this machine, sends the web out, refuses the rest', () => {
    for (const url of ['http://localhost:5173/', 'https://localhost/', 'http://127.0.0.1:3000/x', 'http://[::1]:1/']) {
      expect(classifyLocalNavigation(url), url).toBe('allow');
    }
    for (const url of ['https://github.com/', 'http://example.com/', 'http://0.0.0.0:5173/']) {
      expect(classifyLocalNavigation(url), url).toBe('external');
    }
    for (const url of ['mailto:a@b.co', 'app://mlx/', 'file:///etc/passwd', 'javascript:alert(1)', 'not a url']) {
      expect(classifyLocalNavigation(url), url).toBe('block');
    }
  });

  it('accepts a self-signed certificate from this machine only', () => {
    expect(devCertificateVerdict('localhost')).toBe(0);
    expect(devCertificateVerdict('127.0.0.1')).toBe(0);
    expect(devCertificateVerdict('::1')).toBe(0);
    for (const host of ['github.com', '0.0.0.0', '192.168.1.5', 'localhost.evil.com']) {
      expect(devCertificateVerdict(host), host).toBe(-3);
    }
  });

  it('runs the frame preload in the subframes of web and local pages, never of a preview', () => {
    expect(webviewFramePreload(WEB_PARTITION)).toBe(true);
    expect(webviewFramePreload(DEV_PARTITION)).toBe(true);
    expect(webviewFramePreload(PREVIEW_PARTITION)).toBe(false);
    expect(webviewFramePreload('persist:other')).toBe(false);
  });

  it('opens DevTools to local pages and previews, to web pages only with MLX_DEVTOOLS', () => {
    expect(webviewDevTools(DEV_PARTITION, false)).toBe(true);
    expect(webviewDevTools(PREVIEW_PARTITION, false)).toBe(true);
    expect(webviewDevTools(WEB_PARTITION, false)).toBe(false);
    expect(webviewDevTools(WEB_PARTITION, true)).toBe(true);
  });
});

describe('preview navigation', () => {
  const page = `preview://${PREVIEW_ID}/`;

  it('keeps a preview on its own address: a reload, a hash, a query', () => {
    for (const url of [page, `${page}#level-2`, `${page}?seed=1`]) {
      expect(classifyPreviewNavigation(url, page), url).toBe('allow');
    }
    expect(classifyPreviewNavigation(page, `${page}#level-2`)).toBe('allow');
  });

  it('sends https and http to the browser', () => {
    expect(classifyPreviewNavigation('https://github.com/', page)).toBe('external');
    expect(classifyPreviewNavigation('http://example.com/', page)).toBe('external');
  });

  it('refuses another preview, another path, the app, files, mail and scripts', () => {
    for (const url of [
      `preview://${OTHER_ID}/`,
      `${page}other.html`,
      'app://mlx/',
      'file:///etc/passwd',
      'mailto:a@b.co',
      'javascript:alert(1)',
      'data:text/html,x',
      'blob:preview://x/1',
      'not a url',
    ]) {
      expect(classifyPreviewNavigation(url, page), url).toBe('block');
    }
    expect(classifyPreviewNavigation(page, 'https://github.com/')).toBe('block');
    expect(classifyPreviewNavigation(page, '')).toBe('block');
  });
});

describe('the preview answer', () => {
  interface Sent {
    channel: string;
    args: unknown[];
  }

  function setup() {
    const sent: Sent[] = [];
    const contents = { send: (channel: string, ...args: unknown[]) => sent.push({ channel, args }) };
    let current: typeof contents | null = contents;
    const store = createPreviewStore(() => PREVIEW_ID);
    const opened: Array<[string, Preview]> = [];
    const answer = createPreviewAnswer<typeof contents>({ contents: () => current, store });
    const open = createPreviewOpener<typeof contents>({
      contents: () => current,
      store,
      open: (id, preview) => opened.push([id, preview]),
    });
    return {
      sent,
      contents,
      store,
      answer,
      open,
      opened,
      noWindow: () => {
        current = null;
      },
    };
  }

  it('stores the code and answers our window with the request id and the address', () => {
    const t = setup();
    t.answer({ sender: t.contents }, 'req-1', 'html', '<canvas></canvas>');
    expect(t.sent).toEqual([{ channel: CONTROL_PANEL_PREVIEW_CHANNEL, args: ['req-1', `preview://${PREVIEW_ID}/`] }]);
    expect(t.store.get(PREVIEW_ID)).toEqual({ kind: 'html', code: '<canvas></canvas>' });
  });

  it('answers null for code it refuses', () => {
    const t = setup();
    t.answer({ sender: t.contents }, 'req-2', 'xml', '<x/>');
    t.answer({ sender: t.contents }, 'req-3', 'html', 7);
    expect(t.sent).toEqual([
      { channel: CONTROL_PANEL_PREVIEW_CHANNEL, args: ['req-2', null] },
      { channel: CONTROL_PANEL_PREVIEW_CHANNEL, args: ['req-3', null] },
    ]);
  });

  it('ignores another sender, a bad request id, and a request with no window', () => {
    const t = setup();
    const other: Sent[] = [];
    const stranger = { send: (channel: string, ...args: unknown[]) => other.push({ channel, args }) };
    t.answer({ sender: stranger }, 'x', 'html', '<p>');
    for (const id of ['', 'x'.repeat(65), 42, null]) t.answer({ sender: t.contents }, id, 'html', '<p>');
    t.noWindow();
    t.answer({ sender: t.contents }, 'y', 'html', '<p>');
    expect(t.sent).toEqual([]);
    expect(other).toEqual([]);
    expect(t.store.get(PREVIEW_ID)).toBeNull();
  });

  it('opens a stored preview for our window by its id alone', () => {
    const t = setup();
    t.answer({ sender: t.contents }, 'req-1', 'svg', '<svg/>');
    t.open({ sender: { send: () => 0 } }, PREVIEW_ID);
    t.open({ sender: t.contents }, OTHER_ID);
    for (const id of ['../../etc/passwd', `${PREVIEW_ID}.html`, '', null]) t.open({ sender: t.contents }, id);
    expect(t.opened).toEqual([]);
    t.open({ sender: t.contents }, PREVIEW_ID);
    expect(t.opened).toEqual([[PREVIEW_ID, { kind: 'svg', code: '<svg/>' }]]);
    t.noWindow();
    t.open({ sender: t.contents }, PREVIEW_ID);
    expect(t.opened).toHaveLength(1);
  });
});

describe('webview shortcuts', () => {
  /** The physical key of a letter, as Chromium names it; '' for the rest. */
  const codeOf = (k: string): string =>
    k.length === 1 && k.toLowerCase() >= 'a' && k.toLowerCase() <= 'z' ? `Key${k.toUpperCase()}` : '';
  const key = (k: string, mods: Partial<KeyInput> = {}): KeyInput => ({
    type: 'keyDown',
    key: k,
    code: codeOf(k),
    meta: false,
    control: false,
    alt: false,
    shift: false,
    ...mods,
  });

  it('maps the macOS command keys', () => {
    expect(webShortcut(key('f', { meta: true }), 'darwin')).toBe('find');
    expect(webShortcut(key('g', { meta: true }), 'darwin')).toBe('find-next');
    expect(webShortcut(key('G', { meta: true, shift: true }), 'darwin')).toBe('find-previous');
    expect(webShortcut(key('[', { meta: true }), 'darwin')).toBe('back');
    expect(webShortcut(key(']', { meta: true }), 'darwin')).toBe('forward');
    expect(webShortcut(key('r', { meta: true }), 'darwin')).toBe('reload');
    expect(webShortcut(key('w', { meta: true }), 'darwin')).toBe('close');
    expect(webShortcut(key('l', { meta: true }), 'darwin')).toBe('address');
    expect(webShortcut(key('f', { control: true }), 'darwin')).toBeNull();
  });

  // ⌥ on macOS types another character: ⌥⌘I is "ˆ" and ⌥⌘B is "∫". The physical key names the letter.
  it('reads ⌥⌘ letters by their physical key', () => {
    expect(webShortcut({ ...key('ˆ', { meta: true, alt: true }), code: 'KeyI' }, 'darwin')).toBe('devtools');
    expect(webShortcut({ ...key('∫', { meta: true, alt: true }), code: 'KeyB' }, 'darwin')).toBe('toggle-pane');
    expect(webShortcut({ ...key('∫', { meta: true, alt: true, shift: true }), code: 'KeyB' }, 'darwin')).toBeNull();
    expect(webShortcut({ ...key('∫', { alt: true }), code: 'KeyB' }, 'darwin')).toBeNull();
    // A non-Latin layout: Cyrillic "а" on the F key.
    expect(webShortcut({ ...key('а', { meta: true }), code: 'KeyF' }, 'darwin')).toBe('find');
  });

  // The key menu of Sign in with 1Password: ⌥⌘L types "¬" on macOS.
  it('opens the key menu with ⌥⌘L on macOS and Ctrl+Alt+L elsewhere', () => {
    expect(webShortcut({ ...key('¬', { meta: true, alt: true }), code: 'KeyL' }, 'darwin')).toBe('key-menu');
    expect(webShortcut({ ...key('¬', { meta: true, alt: true, shift: true }), code: 'KeyL' }, 'darwin')).toBeNull();
    expect(webShortcut({ ...key('¬', { alt: true }), code: 'KeyL' }, 'darwin')).toBeNull();
    expect(webShortcut(key('l', { control: true, alt: true }), 'darwin')).toBeNull();
    for (const platform of ['win32', 'linux'] as const) {
      expect(webShortcut(key('l', { control: true, alt: true }), platform)).toBe('key-menu');
      expect(webShortcut(key('L', { control: true, alt: true, shift: true }), platform)).toBeNull();
      expect(webShortcut(key('l', { meta: true, alt: true }), platform)).toBeNull();
    }
  });

  it('maps Ctrl and Alt off macOS', () => {
    for (const platform of ['win32', 'linux'] as const) {
      expect(webShortcut(key('f', { control: true }), platform)).toBe('find');
      expect(webShortcut(key('w', { control: true }), platform)).toBe('close');
      expect(webShortcut(key('l', { control: true }), platform)).toBe('address');
      expect(webShortcut(key('i', { control: true, alt: true }), platform)).toBe('devtools');
      expect(webShortcut(key('b', { control: true, alt: true }), platform)).toBe('toggle-pane');
      expect(webShortcut(key('ArrowLeft', { alt: true }), platform)).toBe('back');
      expect(webShortcut(key('ArrowRight', { alt: true }), platform)).toBe('forward');
      expect(webShortcut(key('[', { control: true }), platform)).toBeNull();
    }
  });

  it('keeps F5 and F3 on every platform', () => {
    expect(webShortcut(key('F5'), 'linux')).toBe('reload');
    expect(webShortcut(key('F3'), 'darwin')).toBe('find-next');
    expect(webShortcut(key('F3', { shift: true }), 'win32')).toBe('find-previous');
  });

  // Peek's own controls read keys in the SPA, the page's keys are read in MAIN: both must agree.
  it('matches the SPA key map for every key and modifier', () => {
    const keys = [
      'f',
      'g',
      'G',
      'r',
      'w',
      'l',
      'L',
      '¬',
      'i',
      'b',
      'B',
      '∫',
      '[',
      ']',
      'ArrowLeft',
      'ArrowRight',
      'F3',
      'F5',
    ];
    keys.push('Escape', 'a');
    for (const platform of ['darwin', 'win32', 'linux'] as const) {
      for (const k of keys) {
        for (let mask = 0; mask < 16; mask += 1) {
          const mods = {
            meta: (mask & 1) !== 0,
            control: (mask & 2) !== 0,
            alt: (mask & 4) !== 0,
            shift: (mask & 8) !== 0,
          };
          const input =
            k === '∫'
              ? { ...key(k, mods), code: 'KeyB' }
              : k === '¬'
                ? { ...key(k, mods), code: 'KeyL' }
                : key(k, mods);
          const press = {
            key: k,
            code: input.code,
            metaKey: mods.meta,
            ctrlKey: mods.control,
            altKey: mods.alt,
            shiftKey: mods.shift,
          };
          expect(keyCommand(press, platform === 'darwin'), `${platform} ${k} ${mask}`).toBe(
            webShortcut(input, platform),
          );
        }
      }
    }
  });

  it('leaves Escape, caret keys, typing and key-up to the page', () => {
    expect(webShortcut(key('Escape'), 'darwin')).toBeNull();
    expect(webShortcut(key('ArrowLeft', { meta: true }), 'darwin')).toBeNull();
    expect(webShortcut(key('f'), 'darwin')).toBeNull();
    expect(webShortcut(key('r', { meta: true, shift: true }), 'darwin')).toBeNull();
    expect(webShortcut({ ...key('f', { meta: true }), type: 'keyUp' }, 'darwin')).toBeNull();
  });
});

describe('webview context menu', () => {
  const none = { canUndo: false, canRedo: false, canCut: false, canCopy: false, canPaste: false, canSelectAll: false };
  const base: WebMenuInput = {
    linkURL: '',
    srcURL: '',
    mediaType: 'none',
    isEditable: false,
    selectionText: '',
    editFlags: none,
    canGoBack: false,
    canGoForward: true,
    devtools: false,
    kind: 'web',
  };
  const actions = (input: WebMenuInput): string[] =>
    webContextMenu(input).map((item) => (item === 'separator' ? '-' : item.action));

  it('always offers history and the page link, history enabled as it stands', () => {
    expect(actions(base)).toEqual(['back', 'forward', 'reload', '-', 'open-page', 'copy-page']);
    const items = webContextMenu(base).filter((item) => item !== 'separator');
    expect(items.find((item) => item.action === 'back')?.enabled).toBe(false);
    expect(items.find((item) => item.action === 'forward')?.enabled).toBe(true);
  });

  it('puts link, image and selection actions first', () => {
    expect(
      actions({ ...base, linkURL: 'https://github.com/x', mediaType: 'image', srcURL: 'https://a/b.png' }).slice(0, 6),
    ).toEqual(['open-link', 'copy-link', '-', 'copy-image', 'copy-image-address', '-']);
    expect(actions({ ...base, selectionText: 'word', editFlags: { ...none, canCopy: true } })[0]).toBe('copy');
  });

  it('offers no link actions for a link it would not open', () => {
    expect(actions({ ...base, linkURL: 'javascript:alert(1)' })).not.toContain('open-link');
  });

  it('offers editing in a text field, each as the page allows', () => {
    const items = webContextMenu({ ...base, isEditable: true, editFlags: { ...none, canPaste: true } });
    const editing = items.filter((item) => item !== 'separator').slice(0, 6);
    expect(editing.map((item) => [item.action, item.enabled])).toEqual([
      ['undo', false],
      ['redo', false],
      ['cut', false],
      ['copy', false],
      ['paste', true],
      ['select-all', false],
    ]);
  });

  it('offers a preview reload, the browser and Inspect, with no history and no page link', () => {
    expect(actions({ ...base, kind: 'preview' })).toEqual(['reload', '-', 'open-page', '-', 'inspect']);
    expect(actions({ ...base, kind: 'preview', linkURL: 'https://github.com/x' }).slice(0, 3)).toEqual([
      'open-link',
      'copy-link',
      '-',
    ]);
  });

  it('shows Inspect on local pages and previews, on web pages only with devtools on', () => {
    expect(actions(base)).not.toContain('inspect');
    expect(actions({ ...base, devtools: true }).at(-1)).toBe('inspect');
    expect(actions({ ...base, kind: 'local' })).toEqual([
      'back',
      'forward',
      'reload',
      '-',
      'open-page',
      'copy-page',
      '-',
      'inspect',
    ]);
  });
});

describe('link context menu', () => {
  const page = { top: true, url: 'app://mlx/chat/1' };
  const base: LinkMenuInput = { linkURL: 'https://github.com/x', frame: page, browser: 'Firefox' };
  const shape = (input: LinkMenuInput): string[] =>
    linkContextMenu(input).map((item) => (item === 'separator' ? '-' : `${item.action}:${item.label}`));

  it('offers Peek, the browser by name, and Copy Link for an https link', () => {
    expect(shape(base)).toEqual(['peek:Peek', 'open-link:Open in Firefox', '-', 'copy-link:Copy Link']);
  });

  it('offers no Peek for an http link off this machine', () => {
    expect(shape({ ...base, linkURL: 'http://example.org/', browser: 'Browser' })).toEqual([
      'open-link:Open in Browser',
      '-',
      'copy-link:Copy Link',
    ]);
    expect(shape({ ...base, linkURL: 'http://0.0.0.0:5173/' })[0]).toBe('open-link:Open in Firefox');
  });

  it('offers Peek for a server on this machine', () => {
    for (const linkURL of ['http://localhost:5173/', 'https://localhost/', 'http://127.0.0.1:8080/', 'http://[::1]/']) {
      expect(shape({ ...base, linkURL })[0], linkURL).toBe('peek:Peek');
    }
  });

  it('shows no menu for a non-web link or no link', () => {
    for (const linkURL of [
      '',
      'mailto:a@b.co',
      'javascript:alert(1)',
      'app://mlx/settings',
      'file:///etc/passwd',
      'x',
    ]) {
      expect(linkContextMenu({ ...base, linkURL }), linkURL).toEqual([]);
    }
  });

  it('shows no menu outside the top frame of our own page', () => {
    expect(linkContextMenu({ ...base, frame: null })).toEqual([]);
    expect(linkContextMenu({ ...base, frame: { ...page, top: false } })).toEqual([]);
    expect(linkContextMenu({ ...base, frame: { top: true, url: 'https://github.com/' } })).toEqual([]);
    expect(linkContextMenu({ ...base, frame: { top: true, url: 'app://mlx.evil/' } })).toEqual([]);
  });
});

describe('browserShortName', () => {
  it('names the known families by their short name, on every OS', () => {
    const cases: Array<[string, string]> = [
      ['Firefox Developer Edition.app', 'Firefox'],
      ['Firefox Nightly.app', 'Firefox'],
      ['firefox.desktop', 'Firefox'],
      ['org.mozilla.firefox.desktop', 'Firefox'],
      ['Google Chrome.app', 'Chrome'],
      ['Google Chrome Canary', 'Chrome'],
      ['google-chrome.desktop', 'Chrome'],
      ['Microsoft Edge', 'Edge'],
      ['microsoft-edge.desktop', 'Edge'],
      ['Brave Browser.app', 'Brave'],
      ['brave-browser.desktop', 'Brave'],
      ['Safari.app', 'Safari'],
      ['Safari Technology Preview.app', 'Safari'],
      ['Arc.app', 'Arc'],
      ['Chromium.app', 'Chromium'],
      ['chromium.desktop', 'Chromium'],
      ['chromium-browser.desktop', 'Chromium'],
      ['Opera GX', 'Opera'],
      ['vivaldi-stable.desktop', 'Vivaldi'],
      ['Zen Browser.app', 'Zen'],
      ['Orion.app', 'Orion'],
      ['Dia.app', 'Dia'],
      ['  Safari.APP  ', 'Safari'],
    ];
    for (const [raw, short] of cases) expect(browserShortName(raw), raw).toBe(short);
  });

  it('keeps a short unknown name and falls back to Browser for a long or empty one', () => {
    expect(browserShortName('Ladybird.app')).toBe('Ladybird');
    expect(browserShortName('SigmaOS')).toBe('SigmaOS');
    expect(browserShortName('Brownie')).toBe('Brownie');
    expect(browserShortName('qutebrowser.desktop')).toBe(BROWSER_FALLBACK_NAME);
    expect(browserShortName('')).toBe(BROWSER_FALLBACK_NAME);
    expect(browserShortName('   ')).toBe(BROWSER_FALLBACK_NAME);
    expect(browserShortName('.app')).toBe(BROWSER_FALLBACK_NAME);
    expect(BROWSER_FALLBACK_NAME).toBe('Browser');
  });

  it('matches whole words, so a family name inside another word is not that family', () => {
    expect(browserShortName('Hedge')).toBe('Hedge');
    expect(browserShortName('Diamond')).toBe('Diamond');
    expect(browserShortName('Search')).toBe('Search');
  });
});

describe('the browser answer', () => {
  interface Sent {
    channel: string;
    args: unknown[];
  }
  const settle = () => new Promise((resolve) => setImmediate(resolve));

  function setup(lookup: () => Promise<{ name: string; icon: string | null }>) {
    const sent: Sent[] = [];
    const contents = { send: (channel: string, ...args: unknown[]) => sent.push({ channel, args }) };
    let current: typeof contents | null = contents;
    let lookups = 0;
    const answer = createBrowserAnswer<typeof contents>({
      contents: () => current,
      lookup: () => {
        lookups += 1;
        return lookup();
      },
    });
    return {
      sent,
      contents,
      answer,
      lookups: () => lookups,
      noWindow: () => {
        current = null;
      },
    };
  }

  it('answers our window with the request id, the name and the icon', async () => {
    const t = setup(() => Promise.resolve({ name: 'Firefox', icon: 'data:image/png;base64,AA==' }));
    t.answer({ sender: t.contents }, 'req-1');
    await settle();
    expect(t.sent).toEqual([
      { channel: CONTROL_PANEL_BROWSER_CHANNEL, args: ['req-1', 'Firefox', 'data:image/png;base64,AA=='] },
    ]);
  });

  it('answers Browser with no icon when the lookup fails', async () => {
    const t = setup(() => Promise.reject(new Error('no handler')));
    t.answer({ sender: t.contents }, 'req-2');
    await settle();
    expect(t.sent).toEqual([{ channel: CONTROL_PANEL_BROWSER_CHANNEL, args: ['req-2', 'Browser', null] }]);
  });

  it('ignores another sender, a bad request id, and a request with no window', async () => {
    const t = setup(() => Promise.resolve({ name: 'Firefox', icon: null }));
    const other: Sent[] = [];
    t.answer({ sender: { send: (channel: string, ...args: unknown[]) => other.push({ channel, args }) } }, 'x');
    for (const id of ['', 'x'.repeat(65), 42, null]) t.answer({ sender: t.contents }, id);
    t.noWindow();
    t.answer({ sender: t.contents }, 'y');
    await settle();
    expect(t.lookups()).toBe(0);
    expect(t.sent).toEqual([]);
    expect(other).toEqual([]);
  });
});

describe('the status icon handlers', () => {
  interface Sent {
    channel: string;
    args: unknown[];
  }

  function setup(initial = true) {
    const sent: Sent[] = [];
    const contents = { send: (channel: string, ...args: unknown[]) => sent.push({ channel, args }) };
    let current: typeof contents | null = contents;
    let shown = initial;
    const setCalls: boolean[] = [];
    const deps = {
      contents: () => current,
      get: () => shown,
      set: (next: boolean) => {
        setCalls.push(next);
        shown = next;
      },
    };
    return {
      sent,
      contents,
      setCalls,
      get: createStatusIconGet<typeof contents>(deps),
      set: createStatusIconSet<typeof contents>(deps),
      noWindow: () => {
        current = null;
      },
    };
  }

  it('reads and updates the setting for our window and replies with the resulting state', () => {
    const t = setup(true);
    t.get({ sender: t.contents }, 'req-1');
    t.set({ sender: t.contents }, 'req-2', false);
    t.get({ sender: t.contents }, 'req-3');
    t.set({ sender: t.contents }, 'req-4', true);
    expect(t.setCalls).toEqual([false, true]);
    expect(t.sent).toEqual([
      { channel: CONTROL_PANEL_STATUS_ICON_CHANNEL, args: ['req-1', true] },
      { channel: CONTROL_PANEL_STATUS_ICON_CHANNEL, args: ['req-2', false] },
      { channel: CONTROL_PANEL_STATUS_ICON_CHANNEL, args: ['req-3', false] },
      { channel: CONTROL_PANEL_STATUS_ICON_CHANNEL, args: ['req-4', true] },
    ]);
  });

  it('answers with deps.get() even when deps.set ignores the change', () => {
    const sent: Sent[] = [];
    const contents = { send: (channel: string, ...args: unknown[]) => sent.push({ channel, args }) };
    const set = createStatusIconSet<typeof contents>({
      contents: () => contents,
      get: () => true,
      set: () => {},
    });
    set({ sender: contents }, 'req-1', false);
    expect(sent).toEqual([{ channel: CONTROL_PANEL_STATUS_ICON_CHANNEL, args: ['req-1', true] }]);
  });

  it('ignores another sender, a bad request id, a non-boolean value, and requests with no window', () => {
    const t = setup(true);
    const other: Sent[] = [];
    const stranger = { send: (channel: string, ...args: unknown[]) => other.push({ channel, args }) };
    t.get({ sender: stranger }, 'x');
    t.set({ sender: stranger }, 'x', false);
    for (const id of ['', 'x'.repeat(65), 42, null, undefined]) {
      t.get({ sender: t.contents }, id);
      t.set({ sender: t.contents }, id, false);
    }
    for (const show of ['false', 'true', 0, 1, null, undefined, {}]) {
      t.set({ sender: t.contents }, 'req-bad', show);
    }
    t.noWindow();
    t.get({ sender: t.contents }, 'y');
    t.set({ sender: t.contents }, 'y', false);
    expect(t.setCalls).toEqual([]);
    expect(t.sent).toEqual([]);
    expect(other).toEqual([]);
  });

  it('does not throw if the window disappears before the reply can be sent', () => {
    let shown = true;
    const contents = {
      send: () => {
        throw new Error('Object has been destroyed');
      },
    };
    const deps = {
      contents: () => contents,
      get: () => shown,
      set: (next: boolean) => {
        shown = next;
      },
    };
    const get = createStatusIconGet<typeof contents>(deps);
    const set = createStatusIconSet<typeof contents>(deps);
    expect(() => get({ sender: contents }, 'req-1')).not.toThrow();
    expect(() => set({ sender: contents }, 'req-2', false)).not.toThrow();
    expect(shown).toBe(false);
  });
});

/** Every way a page can get the notification settings wrong; MAIN and the preload both refuse each one. */
const BAD_NOTIFICATIONS: unknown[] = [
  null,
  undefined,
  'all',
  {},
  { needs: true, finished: true, tells: 'words' },
  { needs: true, finished: true, sound: 'all' },
  { needs: 1, finished: true, tells: 'words', sound: 'all' },
  { needs: true, finished: 'yes', tells: 'words', sound: 'all' },
  { needs: true, finished: true, tells: true, sound: 'all' },
  { needs: true, finished: true, tells: 'words', sound: 'loud' },
  { needs: true, finished: true, tells: 'words', sound: 'all', volume: 1 },
];

describe('the notification settings handlers', () => {
  function setup() {
    const sent: unknown[][] = [];
    const contents = { send: (...args: unknown[]) => sent.push(args) };
    let settings = DEFAULT_SETTINGS.notifications;
    let opened = 0;
    const deps = {
      contents: () => contents,
      get: () => settings,
      set: (next: NotificationSettings) => {
        settings = next;
      },
      isBlocked: () => true,
      openSystemSettings: () => {
        opened += 1;
      },
    };
    return {
      sent,
      contents,
      current: () => settings,
      opened: () => opened,
      allow: createNoticesAllow<typeof contents>(deps),
      get: createNotificationsGet<typeof contents>(deps),
      set: createNotificationsSet<typeof contents>(deps),
    };
  }

  it('reads and updates the settings for our window and replies with the resulting ones', () => {
    const t = setup();
    const next = { needs: false, finished: true, tells: 'fixed', sound: 'off' };
    t.get({ sender: t.contents }, 'req-1');
    t.set({ sender: t.contents }, 'req-2', next);
    expect(t.sent).toEqual([
      [CONTROL_PANEL_NOTIFICATIONS_CHANNEL, 'req-1', DEFAULT_SETTINGS.notifications],
      [CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL, true],
      [CONTROL_PANEL_NOTIFICATIONS_CHANNEL, 'req-2', next],
    ]);
    expect(t.current()).toEqual(next);
  });

  it('ignores another sender, a bad request id and settings of another shape', () => {
    const t = setup();
    const next = { needs: false, finished: false, tells: 'off', sound: 'off' };
    const stranger = { send: (...args: unknown[]) => t.sent.push(args) };
    t.get({ sender: stranger }, 'x');
    t.set({ sender: stranger }, 'x', next);
    t.get({ sender: t.contents }, '');
    t.set({ sender: t.contents }, 42, next);
    for (const value of BAD_NOTIFICATIONS) t.set({ sender: t.contents }, 'req-bad', value);
    expect(t.sent).toEqual([]);
    expect(t.current()).toBe(DEFAULT_SETTINGS.notifications);
  });

  it("opens the system's settings for our window only", () => {
    const t = setup();
    t.allow({ sender: { send: (...args: unknown[]) => t.sent.push(args) } });
    expect(t.opened()).toBe(0);
    t.allow({ sender: t.contents });
    expect(t.opened()).toBe(1);
  });
});

describe('the background handlers', () => {
  function setup() {
    const sent: unknown[][] = [];
    const contents = { send: (...args: unknown[]) => sent.push(args) };
    const asked: boolean[] = [];
    let login: BackgroundState['openAtLogin'] = { on: false, needsApproval: false };
    const deps = {
      contents: () => contents,
      get: (): BackgroundState => ({ openAtLogin: login, closingQuits: true }),
      setOpenAtLogin: (on: boolean) => {
        asked.push(on);
        // macOS takes the switch and waits for the person.
        login = { on, needsApproval: on };
      },
    };
    return {
      sent,
      contents,
      asked,
      get: createBackgroundGet<typeof contents>(deps),
      set: createOpenAtLoginSet<typeof contents>(deps),
    };
  }

  it('answers with what the system says after the switch, not with what the page asked for', () => {
    const t = setup();
    t.get({ sender: t.contents }, 'req-1');
    t.set({ sender: t.contents }, 'req-2', true);
    expect(t.sent).toEqual([
      [
        CONTROL_PANEL_BACKGROUND_CHANNEL,
        'req-1',
        { openAtLogin: { on: false, needsApproval: false }, closingQuits: true },
      ],
      [
        CONTROL_PANEL_BACKGROUND_CHANNEL,
        'req-2',
        { openAtLogin: { on: true, needsApproval: true }, closingQuits: true },
      ],
    ]);
  });

  it('changes nothing for another sender, a bad request id or a value that is no switch', () => {
    const t = setup();
    const stranger = { send: (...args: unknown[]) => t.sent.push(args) };
    t.get({ sender: stranger }, 'x');
    t.set({ sender: stranger }, 'x', true);
    t.get({ sender: t.contents }, '');
    t.set({ sender: t.contents }, 'x'.repeat(65), true);
    for (const on of ['true', 1, null, undefined, {}]) t.set({ sender: t.contents }, 'req', on);
    expect(t.asked).toEqual([]);
    expect(t.sent).toEqual([]);
  });

  it('survives a window that goes away in the middle', () => {
    const contents = {
      send: () => {
        throw new Error('Object has been destroyed');
      },
    };
    const get = createBackgroundGet<typeof contents>({
      contents: () => contents,
      get: () => ({ openAtLogin: null, closingQuits: false }),
      setOpenAtLogin: () => undefined,
    });
    expect(() => get({ sender: contents }, 'req')).not.toThrow();
  });
});

describe('the notice that nobody sees the page', () => {
  function setup(platform: NodeJS.Platform) {
    const sent: unknown[][] = [];
    const page = { send: (...args: unknown[]) => sent.push(args) };
    const state = { page: page as typeof page | null };
    const notice = createHiddenNotice<typeof page>({
      contents: () => state.page,
      platform,
    });
    return { sent, state, notice };
  }

  it('goes out when the window closes to the tray or is minimized, or macOS hides the app', () => {
    const t = setup('darwin');
    t.notice.onAway();
    expect(t.sent).toEqual([[WINDOW_HIDDEN_CHANNEL]]);
    t.state.page = null;
    expect(() => t.notice.onAway()).not.toThrow();
    expect(t.sent).toHaveLength(1);
  });

  it('on macOS takes no hide event: another window covers ours then', () => {
    const t = setup('darwin');
    t.notice.onHide();
    expect(t.sent).toEqual([]);
  });

  it.each(['win32', 'linux'] as const)('on %s takes every hide event', (platform) => {
    const t = setup(platform);
    t.notice.onHide();
    expect(t.sent).toEqual([[WINDOW_HIDDEN_CHANNEL]]);
  });

  it('does not throw when the window goes away during the send', () => {
    const page = {
      send(): void {
        throw new Error('Object has been destroyed');
      },
    };
    const notice = createHiddenNotice({ contents: () => page, platform: 'linux' });
    expect(() => notice.onAway()).not.toThrow();
  });

  it('is wired to the close to the tray, the hide and the minimize of the window, and to the hide of the app', () => {
    const source = readFileSync(fileURLToPath(new URL('../src/main/window.ts', import.meta.url)), 'utf8');
    const part = (from: string, to: string): string => {
      const start = source.indexOf(from);
      return source.slice(start, source.indexOf(to, start));
    };
    expect(part("created.on('hide'", '});')).toContain('hiddenNotice.onHide();');
    expect(part("created.on('minimize'", '});')).toContain('hiddenNotice.onAway();');
    expect(part("if (action === 'hide') {", 'return;')).toContain('hiddenNotice.onAway();');
    expect(part("'NSApplicationDidHideNotification'", ');')).toContain('hiddenNotice.onAway()');
    expect(part('screenGone: ', ',')).toContain('hiddenNotice.onAway()');
    const main = readFileSync(fileURLToPath(new URL('../src/main/index.ts', import.meta.url)), 'utf8');
    for (const event of ['lock-screen', 'suspend']) {
      const start = main.indexOf(`powerMonitor.on('${event}'`);
      expect(main.slice(start, main.indexOf('});', start))).toContain('controlPanel?.screenGone();');
    }
  });
});

describe('the target of a clicked notification', () => {
  const TARGET: OpenTarget = { kind: 'conversation', id: 'conv-1', mode: 'work' };

  function setup() {
    const sent: unknown[][] = [];
    const page = { send: (...args: unknown[]) => sent.push(args) };
    let current: typeof page | null = page;
    return {
      sent,
      page,
      link: createTargetLink<typeof page>({ contents: () => current }),
      noWindow: () => {
        current = null;
      },
      window: () => {
        current = page;
      },
    };
  }

  it('goes to the page at once, and not again once the page took it', () => {
    const t = setup();
    t.link.open(TARGET);
    t.link.onTaken({ sender: t.page });
    t.link.onReady({ sender: t.page });
    expect(t.sent).toEqual([[OPEN_TARGET_CHANNEL, TARGET]]);
  });

  it('waits for a page that does not listen yet, and only the last one goes there', () => {
    const t = setup();
    t.noWindow();
    t.link.open({ kind: 'images' });
    t.link.open(TARGET);
    t.window();
    t.link.onReady({ sender: t.page });
    expect(t.sent).toEqual([[OPEN_TARGET_CHANNEL, TARGET]]);
  });

  it('belongs to our window and to this computer', () => {
    const t = setup();
    const stranger = { send: (...args: unknown[]) => t.sent.push(args) };
    t.link.open(TARGET);
    t.sent.length = 0;
    t.link.onTaken({ sender: stranger });
    t.link.onReady({ sender: stranger });
    expect(t.sent).toEqual([]);
    t.link.onReady({ sender: t.page });
    expect(t.sent).toHaveLength(1);
    t.link.drop();
    t.link.onReady({ sender: t.page });
    expect(t.sent).toHaveLength(1);
  });

  it('survives a window that goes away in the middle', () => {
    const page = {
      send: () => {
        throw new Error('Object has been destroyed');
      },
    };
    const link = createTargetLink<typeof page>({ contents: () => page });
    expect(() => link.open(TARGET)).not.toThrow();
  });
});

describe('classifyNavigation', () => {
  it('allows the SPA to route within itself', () => {
    for (const url of [CONTROL_PANEL_URL, 'app://mlx/models', 'app://mlx/models/abc-123?tab=metrics']) {
      expect(classifyNavigation(url), url).toBe('allow');
    }
  });

  // `app:` is a standard scheme only inside Chromium. To Node's URL parser —
  // which is what runs in MAIN and in this test — it is non-special, and a
  // non-special scheme's origin is the literal string "null". A check written as
  // `url.origin === 'app://mlx'` therefore refuses every real navigation AND
  // accepts this one, whose origin is also "null".
  it('refuses a look-alike host', () => {
    for (const url of ['app://mlx.evil/x', 'app://evil/x', 'app:/relative']) {
      expect(classifyNavigation(url), url).toBe('block');
    }
  });

  // Documentation, model cards and the sidecar's own port are all legitimate
  // links, and none of them may replace the shell window: there is no address
  // bar and no back button to leave with.
  it('sends web links to the browser', () => {
    for (const url of ['https://huggingface.co/mlx-node', 'http://127.0.0.1:51423/health', 'mailto:a@b.co']) {
      expect(classifyNavigation(url), url).toBe('external');
    }
  });

  // `javascript:` would run in the window's own context, next to the preload.
  // Default-deny is what makes this list complete rather than a guess at every
  // scheme that could exist.
  it('blocks everything else outright', () => {
    for (const url of [
      'javascript:alert(1)',
      'data:text/html,<script>1</script>',
      'file:///etc/passwd',
      'chrome://settings',
      'not a url',
      '',
    ]) {
      expect(classifyNavigation(url), url).toBe('block');
    }
  });
});

describe('the preload contract', () => {
  // A sandboxed preload may `require` only `electron` and a few Node builtins:
  // a relative `require` throws at load, and from the page's point of view the
  // failure is silent — the window renders and never receives its port. The
  // channel names are therefore duplicated as literals in the preload, and this
  // is the only thing keeping the two copies honest.
  const source = readFileSync(fileURLToPath(new URL('../src/preload/index.cts', import.meta.url)), 'utf8');

  it('hard-codes exactly the channel names main sends on', () => {
    expect(source).toContain(`'${CONTROL_PANEL_PORT_CHANNEL}'`);
    expect(source).toContain(`'${CONTROL_PANEL_READY_CHANNEL}'`);
  });

  // Same constraint, the other half: a relative import compiles to a relative
  // `require`, which throws at load in a sandboxed preload.
  it('imports nothing a sandboxed preload cannot resolve', () => {
    const specifiers = [...source.matchAll(/from '([^']+)'/gu)].map((match) => match[1]);
    expect(specifiers).toEqual(['electron']);
  });

  // The whole point of the preload: one port, no API. Anything exposed on
  // `window` is a capability the page can never give back.
  it('exposes no API to the page', () => {
    expect(source).not.toContain('exposeInMainWorld');
  });

  /* The page-facing half of the hop: the tag and the broker generation travel together. */
  it('posts the tag and validated broker generation the SPA is listening for', () => {
    expect(source).toContain(`'${DASHBOARD_PORT_MESSAGE}'`);
    expect(source).toContain(`window.postMessage({ type: DASHBOARD_PORT_MESSAGE, generation }, '*', [port])`);
    expect(source).toContain(`if (!isBrokerGeneration(generation))`);
  });

  /*
   * Who starts the handshake. MAIN still answers rather than pushes — a
   * transferred port is consumed once, so pushing on `did-finish-load` races the
   * page's listener with no recovery — but the ASKING has to come from somewhere,
   * and the SPA never asks. The preload does, at `DOMContentLoaded`: deferred
   * module scripts (the SPA is one) all run before it, so the page's `message`
   * listener is provably installed by then.
   */
  it('asks for a port itself, once the page scripts have run', () => {
    expect(source).toContain(`ipcRenderer.send(CONTROL_PANEL_READY_CHANNEL)`);
    expect(source).toContain(`document.addEventListener('DOMContentLoaded', requestPort, { once: true })`);
    // The `readyState` branch matters: a preload that only subscribes would miss
    // a document that had already finished parsing.
    expect(source).toContain(`document.readyState === 'loading'`);
  });

  it('hard-codes the folder channels and the page messages of the folder dialog', () => {
    expect(source).toContain(`'${CONTROL_PANEL_PICK_FOLDER_CHANNEL}'`);
    expect(source).toContain(`'${CONTROL_PANEL_FOLDER_CHANNEL}'`);
    expect(source).toContain(`'${PICK_FOLDER_MESSAGE}'`);
    expect(source).toContain(`'${FOLDER_PICKED_MESSAGE}'`);
  });

  it('hard-codes the page messages of a file path, and answers with the path Electron gives for that file', () => {
    expect(source).toContain(`const FILE_PATH_MESSAGE = '${FILE_PATH_MESSAGE}';`);
    expect(source).toContain(`const FILE_PATH_FOUND_MESSAGE = '${FILE_PATH_FOUND_MESSAGE}';`);
    expect(source).toContain('return webUtils.getPathForFile(file as File) || null;');
  });

  it('hard-codes the webview command channel, its page message and every command', () => {
    expect(source).toContain(`'${WEB_COMMAND_CHANNEL}'`);
    expect(source).toContain(`'${WEB_COMMAND_MESSAGE}'`);
    expect(source).toContain(`window.postMessage({ type: WEB_COMMAND_MESSAGE, command }, '*')`);
    for (const command of WEB_COMMANDS) expect(source).toContain(`value === '${command}'`);
    expect(UI_WEB_COMMAND_MESSAGE).toBe(WEB_COMMAND_MESSAGE);
    expect([...UI_WEB_COMMANDS]).toEqual([...WEB_COMMANDS]);
  });

  it('hard-codes the browser channels and page messages, and passes only a request id to MAIN', () => {
    expect(source).toContain(`'${CONTROL_PANEL_BROWSER_REQUEST_CHANNEL}'`);
    expect(source).toContain(`'${CONTROL_PANEL_BROWSER_CHANNEL}'`);
    expect(source).toContain(`'${BROWSER_REQUEST_MESSAGE}'`);
    expect(source).toContain(`'${BROWSER_MESSAGE}'`);
    expect(source).toContain(`type === BROWSER_REQUEST_MESSAGE && isRequestId(message.requestId)`);
    expect(source).toContain(`ipcRenderer.send(CONTROL_PANEL_BROWSER_REQUEST_CHANNEL, message.requestId)`);
    expect(source).toContain(`if (!isRequestId(requestId) || !isBrowserName(name)) return;`);
    expect(source).toContain(`const image = isIconUrl(icon) ? icon : null;`);
    expect(source).toContain(`window.postMessage({ type: BROWSER_MESSAGE, requestId, name, icon: image }, '*')`);
    expect(UI_BROWSER_REQUEST_MESSAGE).toBe(BROWSER_REQUEST_MESSAGE);
    expect(UI_BROWSER_MESSAGE).toBe(BROWSER_MESSAGE);
  });

  it('hard-codes the peek channel and page message, and posts only an http or https link', () => {
    expect(source).toContain(`'${WEB_PEEK_CHANNEL}'`);
    expect(source).toContain(`'${WEB_PEEK_MESSAGE}'`);
    expect(source).toContain(`if (!isWebUrl(url)) return;`);
    expect(source).toContain(`return protocol === 'https:' || protocol === 'http:';`);
    expect(source).toContain(`window.postMessage({ type: WEB_PEEK_MESSAGE, url }, '*')`);
    expect(UI_WEB_PEEK_MESSAGE).toBe(WEB_PEEK_MESSAGE);
  });

  it('hard-codes the preview channels and page messages, and checks each value before it crosses', () => {
    expect(source).toContain(`'${CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL}'`);
    expect(source).toContain(`'${CONTROL_PANEL_PREVIEW_CHANNEL}'`);
    expect(source).toContain(`'${CONTROL_PANEL_PREVIEW_OPEN_CHANNEL}'`);
    expect(source).toContain(`'${PREVIEW_REQUEST_MESSAGE}'`);
    expect(source).toContain(`'${PREVIEW_MESSAGE}'`);
    expect(source).toContain(`'${PREVIEW_OPEN_MESSAGE}'`);
    expect(source).toContain(`isRequestId(message.requestId) &&`);
    expect(source).toContain(`isPreviewKind(message.kind) &&`);
    expect(source).toContain(`isPreviewCode(message.code)`);
    expect(source).toContain(`return value === 'html' || value === 'svg';`);
    expect(source).toContain(`const PREVIEW_MAX_LENGTH = 4 * 1024 * 1024;`);
    expect(source).toContain(
      `ipcRenderer.send(CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL, message.requestId, message.kind, message.code)`,
    );
    expect(source).toContain(`type === PREVIEW_OPEN_MESSAGE && isPreviewId(message.previewId)`);
    expect(source).toContain(`ipcRenderer.send(CONTROL_PANEL_PREVIEW_OPEN_CHANNEL, message.previewId)`);
    expect(source).toContain(`const address = isPreviewUrl(url) ? url : null;`);
    expect(source).toContain(`return typeof value === 'string' && value.startsWith('preview://');`);
    expect(source).toContain(`window.postMessage({ type: PREVIEW_MESSAGE, requestId, url: address }, '*')`);
    expect(UI_PREVIEW_REQUEST_MESSAGE).toBe(PREVIEW_REQUEST_MESSAGE);
    expect(UI_PREVIEW_MESSAGE).toBe(PREVIEW_MESSAGE);
    expect(UI_PREVIEW_OPEN_MESSAGE).toBe(PREVIEW_OPEN_MESSAGE);
  });

  it('hard-codes the agent tab channels and page messages, and checks each value before it crosses', () => {
    for (const name of [
      AGENT_TAB_CHANNEL,
      AGENT_TAB_MESSAGE,
      AGENT_TAB_ACTION_CHANNEL,
      AGENT_TAB_FOCUS_CHANNEL,
      AGENT_TAB_ACTION_MESSAGE,
      AGENT_TAB_FOCUS_MESSAGE,
    ]) {
      expect(source).toContain(`'${name}'`);
    }
    expect(source).toContain(`const AGENT_TAB_CHANNEL = '${AGENT_TAB_CHANNEL}';`);
    expect(source).toContain(`const AGENT_TAB_MESSAGE = '${AGENT_TAB_MESSAGE}';`);
    expect(source).toContain(`const AGENT_TAB_ACTION_CHANNEL = '${AGENT_TAB_ACTION_CHANNEL}';`);
    expect(source).toContain(`const AGENT_TAB_FOCUS_CHANNEL = '${AGENT_TAB_FOCUS_CHANNEL}';`);
    expect(source).toContain(`const AGENT_TAB_ACTION_MESSAGE = '${AGENT_TAB_ACTION_MESSAGE}';`);
    expect(source).toContain(`const AGENT_TAB_FOCUS_MESSAGE = '${AGENT_TAB_FOCUS_MESSAGE}';`);
    expect(source).toContain(`window.postMessage({ type: AGENT_TAB_MESSAGE, event }, '*')`);
    expect(source).toContain(`ipcRenderer.send(AGENT_TAB_ACTION_CHANNEL, message.ticket, message.action)`);
    expect(source).toContain(`ipcRenderer.send(AGENT_TAB_FOCUS_CHANNEL, message.ticket, message.id, message.ok)`);
    expect(UI_AGENT_TAB_MESSAGE).toBe(AGENT_TAB_MESSAGE);
    expect(UI_AGENT_TAB_ACTION_MESSAGE).toBe(AGENT_TAB_ACTION_MESSAGE);
    expect(UI_AGENT_TAB_FOCUS_MESSAGE).toBe(AGENT_TAB_FOCUS_MESSAGE);
  });

  it('P-5: names each dashboard document to MAIN, and says so again with that name once Peek listens', () => {
    expect(source).toContain(`const AGENT_TAB_LOAD_CHANNEL = '${AGENT_TAB_LOAD_CHANNEL}';`);
    expect(source).toContain(`const AGENT_TAB_READY_CHANNEL = '${AGENT_TAB_READY_CHANNEL}';`);
    expect(source).toContain(`const AGENT_TAB_READY_MESSAGE = '${AGENT_TAB_READY_MESSAGE}';`);
    expect(source).toContain(`ipcRenderer.send(AGENT_TAB_LOAD_CHANNEL, AGENT_TAB_LOAD);`);
    expect(source).toContain(
      `if (type === AGENT_TAB_READY_MESSAGE) ipcRenderer.send(AGENT_TAB_READY_CHANNEL, AGENT_TAB_LOAD);`,
    );
    expect(UI_AGENT_TAB_READY_MESSAGE).toBe(AGENT_TAB_READY_MESSAGE);
  });

  it('hard-codes the sign-in snapshot channel, page message and limits, and posts only a snapshot it checked', () => {
    expect(source).toContain(`const WEB_SIGNIN_CHANNEL = '${WEB_SIGNIN_CHANNEL}';`);
    expect(source).toContain(`const WEB_SIGNIN_MESSAGE = '${WEB_SIGNIN_MESSAGE}';`);
    expect(source).toContain(`const PEEK_FORMS_MAX = ${PEEK_FORMS_MAX};`);
    expect(source).toContain(`const PEEK_FRAME_KEY_MAX = ${PEEK_FRAME_KEY_MAX};`);
    expect(source).toContain(`const PEEK_ORIGIN_MAX = ${HELPER_ORIGIN_MAX};`);
    expect(source).toContain(`const PEEK_TITLE_MAX = ${PEEK_TITLE_MAX};`);
    expect(source).toContain('(snapshot.flow === null || isPeekFlow(snapshot.flow)) &&');
    expect(source).toContain('ipcRenderer.on(WEB_SIGNIN_CHANNEL, (_event: IpcRendererEvent, snapshot: unknown) => {');
    expect(source).toContain('if (!isPeekSnapshot(snapshot)) return;');
    expect(source).toContain(`window.postMessage({ type: WEB_SIGNIN_MESSAGE, snapshot }, '*')`);
    expect(UI_WEB_SIGNIN_MESSAGE).toBe(WEB_SIGNIN_MESSAGE);
  });

  it('hard-codes the focused field channel, page message and bound, and posts only a field it checked', () => {
    expect(source).toContain(`const WEB_SIGNIN_FIELD_CHANNEL = '${WEB_SIGNIN_FIELD_CHANNEL}';`);
    expect(source).toContain(`const WEB_SIGNIN_FIELD_MESSAGE = '${WEB_SIGNIN_FIELD_MESSAGE}';`);
    expect(source).toContain('const FIELD_PX_MAX = 100_000;');
    expect(FIELD_PX_MAX).toBe(100_000);
    expect(source).toContain(
      'ipcRenderer.on(WEB_SIGNIN_FIELD_CHANNEL, (_event: IpcRendererEvent, field: unknown) => {',
    );
    expect(source).toContain('if (!isPeekField(field)) return;');
    expect(source).toContain(`window.postMessage({ type: WEB_SIGNIN_FIELD_MESSAGE, field }, '*')`);
    expect(UI_WEB_SIGNIN_FIELD_MESSAGE).toBe(WEB_SIGNIN_FIELD_MESSAGE);
  });

  it('passes only the request id and a fixed purpose word of a folder request to MAIN', () => {
    expect(source).toContain(`ipcRenderer.send(CONTROL_PANEL_PICK_FOLDER_CHANNEL, message.requestId, message.purpose)`);
    expect(source).toContain(
      `type === PICK_FOLDER_MESSAGE && isRequestId(message.requestId) && isFolderPurpose(message.purpose)`,
    );
    expect(source).toContain(
      `return value === 'work' || value === 'model' || value === 'attach' || value === 'skill' || value === 'watch';`,
    );
    expect(source).toContain(`window.postMessage({ type: FOLDER_PICKED_MESSAGE, requestId, path: folder }, '*')`);
  });

  it('hard-codes the status icon channels and page messages, and checks each value before it crosses', () => {
    expect(source).toContain(
      `const CONTROL_PANEL_STATUS_ICON_GET_CHANNEL = '${CONTROL_PANEL_STATUS_ICON_GET_CHANNEL}';`,
    );
    expect(source).toContain(
      `const CONTROL_PANEL_STATUS_ICON_SET_CHANNEL = '${CONTROL_PANEL_STATUS_ICON_SET_CHANNEL}';`,
    );
    expect(source).toContain(`const CONTROL_PANEL_STATUS_ICON_CHANNEL = '${CONTROL_PANEL_STATUS_ICON_CHANNEL}';`);
    expect(source).toContain(`const STATUS_ICON_GET_MESSAGE = '${STATUS_ICON_GET_MESSAGE}';`);
    expect(source).toContain(`const STATUS_ICON_SET_MESSAGE = '${STATUS_ICON_SET_MESSAGE}';`);
    expect(source).toContain(`const STATUS_ICON_MESSAGE = '${STATUS_ICON_MESSAGE}';`);
    expect(source).toContain(`type === STATUS_ICON_GET_MESSAGE && isRequestId(message.requestId)`);
    expect(source).toContain(`ipcRenderer.send(CONTROL_PANEL_STATUS_ICON_GET_CHANNEL, message.requestId)`);
    expect(source).toContain(
      `type === STATUS_ICON_SET_MESSAGE && isRequestId(message.requestId) && typeof message.show === 'boolean'`,
    );
    expect(source).toContain(
      `ipcRenderer.send(CONTROL_PANEL_STATUS_ICON_SET_CHANNEL, message.requestId, message.show)`,
    );
    expect(source).toContain(`if (!isRequestId(requestId) || typeof show !== 'boolean') return;`);
    expect(source).toContain(`window.postMessage({ type: STATUS_ICON_MESSAGE, requestId, show }, '*')`);
    expect(UI_STATUS_ICON_GET_MESSAGE).toBe(STATUS_ICON_GET_MESSAGE);
    expect(UI_STATUS_ICON_SET_MESSAGE).toBe(STATUS_ICON_SET_MESSAGE);
    expect(UI_STATUS_ICON_MESSAGE).toBe(STATUS_ICON_MESSAGE);
  });

  it('hard-codes the notification settings, background, open target and hidden window channels and page messages', () => {
    for (const [name, value] of Object.entries({
      CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL,
      CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL,
      CONTROL_PANEL_NOTIFICATIONS_CHANNEL,
      NOTIFICATIONS_GET_MESSAGE,
      NOTIFICATIONS_SET_MESSAGE,
      NOTIFICATIONS_MESSAGE,
      CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL,
      CONTROL_PANEL_NOTICES_ALLOW_CHANNEL,
      NOTICES_BLOCKED_MESSAGE,
      NOTICES_ALLOW_MESSAGE,
      CONTROL_PANEL_BACKGROUND_GET_CHANNEL,
      CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL,
      CONTROL_PANEL_BACKGROUND_CHANNEL,
      BACKGROUND_GET_MESSAGE,
      OPEN_AT_LOGIN_SET_MESSAGE,
      BACKGROUND_MESSAGE,
      OPEN_TARGET_CHANNEL,
      OPEN_TARGET_MESSAGE,
      OPEN_TARGET_READY_CHANNEL,
      OPEN_TARGET_READY_MESSAGE,
      OPEN_TARGET_TAKEN_CHANNEL,
      OPEN_TARGET_TAKEN_MESSAGE,
      WINDOW_HIDDEN_CHANNEL,
      WINDOW_HIDDEN_MESSAGE,
    })) {
      expect(source).toContain(`const ${name} = '${value}';`);
    }
    expect(UI_NOTIFICATIONS_GET_MESSAGE).toBe(NOTIFICATIONS_GET_MESSAGE);
    expect(UI_NOTIFICATIONS_SET_MESSAGE).toBe(NOTIFICATIONS_SET_MESSAGE);
    expect(UI_NOTIFICATIONS_MESSAGE).toBe(NOTIFICATIONS_MESSAGE);
    expect(UI_NOTICES_BLOCKED_MESSAGE).toBe(NOTICES_BLOCKED_MESSAGE);
    expect(UI_NOTICES_ALLOW_MESSAGE).toBe(NOTICES_ALLOW_MESSAGE);
    expect(UI_OPEN_TARGET_MESSAGE).toBe(OPEN_TARGET_MESSAGE);
    expect(UI_OPEN_TARGET_READY_MESSAGE).toBe(OPEN_TARGET_READY_MESSAGE);
    expect(UI_OPEN_TARGET_TAKEN_MESSAGE).toBe(OPEN_TARGET_TAKEN_MESSAGE);
    expect(UI_WINDOW_HIDDEN_MESSAGE).toBe(WINDOW_HIDDEN_MESSAGE);
  });

  describe('the preload, run', () => {
    const GOOD: NotificationSettings = { needs: false, finished: true, tells: 'fixed', sound: 'all' };

    function run() {
      const { electron, sent, listeners } = fakeElectron();
      const posted: unknown[] = [];
      let onMessage: (event: unknown) => void = () => undefined;
      const window = {
        addEventListener: (_type: string, listener: (event: unknown) => void) => {
          onMessage = listener;
        },
        postMessage: (message: unknown) => posted.push(message),
      };
      loadPreload('index', {
        electron,
        window,
        document: { readyState: 'complete', addEventListener: () => undefined },
      });
      sent.length = 0;
      return {
        sent,
        posted,
        fromPage: (data: unknown) => onMessage({ source: window, data }),
        fromMain: (channel: string, ...args: unknown[]) => listeners.get(channel)?.({}, ...args),
      };
    }

    it('passes the notification settings both ways, and only with every field right', () => {
      const t = run();
      t.fromPage({ type: NOTIFICATIONS_GET_MESSAGE, requestId: 'a' });
      t.fromPage({ type: NOTIFICATIONS_SET_MESSAGE, requestId: 'b', settings: GOOD });
      expect(t.sent).toEqual([
        { channel: CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL, args: ['a'] },
        { channel: CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL, args: ['b', GOOD] },
      ]);
      t.fromMain(CONTROL_PANEL_NOTIFICATIONS_CHANNEL, 'b', GOOD);
      expect(t.posted).toEqual([{ type: NOTIFICATIONS_MESSAGE, requestId: 'b', settings: GOOD }]);
      for (const settings of BAD_NOTIFICATIONS) {
        t.fromPage({ type: NOTIFICATIONS_SET_MESSAGE, requestId: 'c', settings });
        t.fromMain(CONTROL_PANEL_NOTIFICATIONS_CHANNEL, 'c', settings);
      }
      t.fromPage({ type: NOTIFICATIONS_SET_MESSAGE, requestId: '', settings: GOOD });
      t.fromMain(CONTROL_PANEL_NOTIFICATIONS_CHANNEL, '', GOOD);
      expect(t.sent).toHaveLength(2);
      expect(t.posted).toHaveLength(1);
    });

    it('passes whether the system refuses the notifications, and the wish to change that without anything else', () => {
      const t = run();
      for (const blocked of [true, false, 'yes', 1, null, undefined]) {
        t.fromMain(CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL, blocked);
      }
      expect(t.posted).toEqual([
        { type: NOTICES_BLOCKED_MESSAGE, blocked: true },
        { type: NOTICES_BLOCKED_MESSAGE, blocked: false },
      ]);
      t.fromPage({ type: NOTICES_ALLOW_MESSAGE, url: 'https://example.com' });
      expect(t.sent).toEqual([{ channel: CONTROL_PANEL_NOTICES_ALLOW_CHANNEL, args: [] }]);
    });

    it('tells the page that its window is hidden, with nothing of what MAIN sent', () => {
      const t = run();
      t.fromMain(WINDOW_HIDDEN_CHANNEL, { url: 'https://example.com' });
      expect(t.posted).toEqual([{ type: WINDOW_HIDDEN_MESSAGE }]);
    });

    it('asks MAIN about the background and passes its answer, and only with every field right', () => {
      const t = run();
      const background = { openAtLogin: { on: true, needsApproval: false }, closingQuits: false };
      t.fromPage({ type: BACKGROUND_GET_MESSAGE, requestId: 'a' });
      t.fromPage({ type: OPEN_AT_LOGIN_SET_MESSAGE, requestId: 'b', on: true });
      const asked = [
        { channel: CONTROL_PANEL_BACKGROUND_GET_CHANNEL, args: ['a'] },
        { channel: CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL, args: ['b', true] },
      ];
      expect(t.sent).toEqual(asked);
      t.fromPage({ type: BACKGROUND_GET_MESSAGE, requestId: '' });
      t.fromPage({ type: OPEN_AT_LOGIN_SET_MESSAGE, requestId: 'c', on: 'true' });
      t.fromPage({ type: OPEN_AT_LOGIN_SET_MESSAGE, on: true });
      expect(t.sent).toEqual(asked);

      t.fromMain(CONTROL_PANEL_BACKGROUND_CHANNEL, 'b', background);
      t.fromMain(CONTROL_PANEL_BACKGROUND_CHANNEL, 'd', { openAtLogin: null, closingQuits: true });
      const answers = [
        { type: BACKGROUND_MESSAGE, requestId: 'b', background },
        { type: BACKGROUND_MESSAGE, requestId: 'd', background: { openAtLogin: null, closingQuits: true } },
      ];
      expect(t.posted).toEqual(answers);
      for (const bad of [
        null,
        { openAtLogin: null },
        { closingQuits: true },
        { openAtLogin: true, closingQuits: true },
        { openAtLogin: { on: true }, closingQuits: true },
        { openAtLogin: null, closingQuits: true, path: '/Applications' },
      ]) {
        t.fromMain(CONTROL_PANEL_BACKGROUND_CHANNEL, 'e', bad);
      }
      expect(t.posted).toEqual(answers);
    });

    it('posts each open target with exactly its keys, and tells MAIN that the page listens and that it took one', () => {
      const t = run();
      const targets: OpenTarget[] = [
        { kind: 'conversation', id: 'conv-1', mode: 'chat' },
        { kind: 'conversation', id: 'x'.repeat(200), mode: 'work' },
        { kind: 'images' },
        { kind: 'models' },
        { kind: 'personal' },
        { kind: 'personal', message: 'm1' },
      ];
      for (const target of targets) t.fromMain(OPEN_TARGET_CHANNEL, target);
      expect(t.posted).toEqual(targets.map((target) => ({ type: OPEN_TARGET_MESSAGE, target })));
      for (const target of [
        null,
        'images',
        { kind: 'settings' },
        { kind: 'images', id: 'x' },
        { kind: 'personal', id: 'm1' },
        { kind: 'personal', message: '' },
        { kind: 'personal', message: 'x'.repeat(201) },
        { kind: 'personal', message: 'm1', url: 'https://example.com' },
        { kind: 'conversation', id: 'conv-1' },
        { kind: 'conversation', id: '', mode: 'chat' },
        { kind: 'conversation', id: 'x'.repeat(201), mode: 'chat' },
        { kind: 'conversation', id: 'conv-1', mode: 'plan' },
        { kind: 'conversation', id: 'conv-1', mode: 'chat', url: 'https://example.com' },
      ]) {
        t.fromMain(OPEN_TARGET_CHANNEL, target);
      }
      expect(t.posted).toHaveLength(targets.length);
      t.fromPage({ type: OPEN_TARGET_READY_MESSAGE, target: 'x' });
      t.fromPage({ type: OPEN_TARGET_TAKEN_MESSAGE, target: 'x' });
      expect(t.sent).toEqual([
        { channel: OPEN_TARGET_READY_CHANNEL, args: [] },
        { channel: OPEN_TARGET_TAKEN_CHANNEL, args: [] },
      ]);
    });
  });

  it('hard-codes the close-query channels and replies with the focused Peek tab id or null without closing early', () => {
    expect(source).toContain(`const CONTROL_PANEL_CLOSE_QUERY_CHANNEL = '${CONTROL_PANEL_CLOSE_QUERY_CHANNEL}';`);
    expect(source).toContain(`const CONTROL_PANEL_CLOSE_ANSWER_CHANNEL = '${CONTROL_PANEL_CLOSE_ANSWER_CHANNEL}';`);
    expect(source).toContain(
      'ipcRenderer.on(CONTROL_PANEL_CLOSE_QUERY_CHANNEL, (_event: IpcRendererEvent, requestId: unknown) => {',
    );
    expect(source).toContain('if (!isRequestId(requestId)) return;');
    expect(source).toContain(`const pane = document.querySelector('[data-web-pane][data-shown]');`);
    expect(source).toContain(
      'const inPeek = pane !== null && document.activeElement !== null && pane.contains(document.activeElement);',
    );
    expect(source).toContain(`const rawTab = inPeek ? pane.getAttribute('data-active-tab') : null;`);
    expect(source).toContain('const tabId = Number.isInteger(parsed) && parsed >= 0 ? parsed : null;');
    expect(source).toContain('ipcRenderer.send(CONTROL_PANEL_CLOSE_ANSWER_CHANNEL, requestId, tabId);');
    expect(source).toContain(`window.postMessage({ type: WEB_COMMAND_MESSAGE, command, tabId }, '*')`);
  });

  /*
   * No page message can stop or restart the Control Panel: only MAIN's broker
   * judges whether it is alive. The preload forwards only the pinned page
   * requests below, and none carries that power.
   */
  it('forwards only the port, folder, browser, two preview, four agent tab, two status icon, three notification, two background, two open target and close-query answer messages to MAIN', () => {
    const sends: string[] = [];
    let at = source.indexOf('ipcRenderer.send(');
    while (at >= 0) {
      const start = at + 'ipcRenderer.send('.length;
      let end = start;
      while (source[end] !== ',' && source[end] !== ')') end += 1;
      sends.push(source.slice(start, end));
      at = source.indexOf('ipcRenderer.send(', end);
    }
    expect(sends).toEqual([
      'AGENT_TAB_LOAD_CHANNEL',
      'CONTROL_PANEL_READY_CHANNEL',
      'CONTROL_PANEL_PICK_FOLDER_CHANNEL',
      'CONTROL_PANEL_BROWSER_REQUEST_CHANNEL',
      'CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL',
      'CONTROL_PANEL_PREVIEW_OPEN_CHANNEL',
      'AGENT_TAB_READY_CHANNEL',
      'AGENT_TAB_ACTION_CHANNEL',
      'AGENT_TAB_FOCUS_CHANNEL',
      'CONTROL_PANEL_STATUS_ICON_GET_CHANNEL',
      'CONTROL_PANEL_STATUS_ICON_SET_CHANNEL',
      'CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL',
      'CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL',
      'CONTROL_PANEL_NOTICES_ALLOW_CHANNEL',
      'CONTROL_PANEL_BACKGROUND_GET_CHANNEL',
      'CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL',
      'OPEN_TARGET_READY_CHANNEL',
      'OPEN_TARGET_TAKEN_CHANNEL',
      'CONTROL_PANEL_CLOSE_ANSWER_CHANNEL',
    ]);
  });
});

describe('the guest sessions and the frame preload', () => {
  const window = readFileSync(fileURLToPath(new URL('../src/main/window.ts', import.meta.url)), 'utf8');

  it('registers the frame preload in the web and local sessions, and not in the preview session', () => {
    const register = "registerPreloadScript({ type: 'frame', id: 'mlx-frame', filePath: framePreload });";
    expect(window).toContain(`  web.${register}`);
    expect(window).toContain(`  dev.${register}`);
    expect(window.split('registerPreloadScript(').length - 1).toBe(2);
    expect(window).toContain('configureWebSession(options.framePreload);');
    expect(window).toContain('configureDevSession(options.framePreload);');
    expect(window).toContain('function configurePreviewSession(): void {');
  });

  // Mutation: setting it before the partition is known, or from the page's own `partition` attribute.
  it('gives a guest no preload of its own, and subframe preloads only once its session is chosen', () => {
    const attach = window.slice(window.indexOf("'will-attach-webview'"), window.indexOf("'did-attach-webview'"));
    expect(attach).toContain('delete prefs.preload;');
    expect(attach).toContain('prefs.nodeIntegration = false;');
    expect(attach).toContain('prefs.sandbox = true;');
    expect(attach).toContain('prefs.contextIsolation = true;');
    const off = attach.indexOf('prefs.nodeIntegrationInSubFrames = false;');
    const refused = attach.indexOf("if (plan.kind === 'refuse') {");
    const on = attach.indexOf('applyAttachPlan(plan, prefs, params,');
    expect(off).toBeGreaterThan(0);
    expect(refused).toBeGreaterThan(off);
    expect(on).toBeGreaterThan(refused);
    expect(attach.split('nodeIntegrationInSubFrames').length - 1).toBe(1);
  });

  it('turns subframe preloads on for the web and local sessions a src earns, never for a preview or an agent tab', () => {
    const ticket = 'ab'.repeat(16);
    const conv = agentPartition('c');
    const cases: Array<[{ src: string; partition?: string }, boolean]> = [
      [{ src: 'https://github.com/' }, true],
      [{ src: 'http://localhost:3000/' }, true],
      [{ src: `preview://${PREVIEW_ID}/`, partition: WEB_PARTITION }, false],
      [{ src: 'about:blank', partition: `agent:${ticket}` }, false],
    ];
    for (const [params, on] of cases) {
      const plan = attachPlan(
        params,
        (t) => (t === ticket ? conv : null),
        (id) => id === PREVIEW_ID,
      );
      if (plan.kind === 'refuse') throw new Error(`refused ${params.src}`);
      const prefs: { nodeIntegrationInSubFrames?: boolean } = { nodeIntegrationInSubFrames: !on };
      applyAttachPlan(plan, prefs, { partition: params.partition }, false);
      expect(prefs.nodeIntegrationInSubFrames, params.src).toBe(on);
    }
  });
});

describe('the page cannot restart the Control Panel', () => {
  const read = (relative: string): string => readFileSync(fileURLToPath(new URL(relative, import.meta.url)), 'utf8');

  it('has no unresponsive channel in the page, the preload or MAIN', () => {
    for (const file of [
      '../src/preload/index.cts',
      '../../dashboard/ui/src/main.tsx',
      '../../dashboard/ui/src/lib/api.ts',
      '../../dashboard/src/rpc/client.ts',
      '../../dashboard/src/rpc/protocol.ts',
      '../src/main/window.ts',
      '../src/main/window-policy.ts',
      '../src/main/index.ts',
    ]) {
      expect(read(file).toLowerCase(), file).not.toContain('unresponsive');
    }
    expect(Object.keys(rpcProtocol).filter((name) => name.includes('UNRESPONSIVE'))).toEqual([]);
    expect(Object.keys(windowPolicy).filter((name) => name.includes('UNRESPONSIVE'))).toEqual([]);
  });

  it('gives MAIN no public recover: the broker decides from the child alone', () => {
    const broker = read('../src/main/broker.ts');
    expect(broker).not.toContain('recover(target');
    expect(read('../src/main/index.ts')).not.toContain('broker?.recover');
  });
});

describe('window chrome', () => {
  it('paints the background the SPA boots on, per OS scheme', () => {
    expect(WINDOW_BACKGROUND).toEqual({ light: '#ffffff', dark: '#141414' });
    expect(windowBackground(false)).toBe('#ffffff');
    expect(windowBackground(true)).toBe('#141414');
  });

  it('centres the traffic lights in the 40 px title bar', () => {
    expect(TRAFFIC_LIGHT_POSITION).toEqual({ x: 14, y: 14 });
  });

  it('uses hiddenInset traffic lights on macOS and native frame controls on Windows and Linux', () => {
    expect(windowChromeOptions('darwin')).toEqual({
      titleBarStyle: 'hiddenInset',
      trafficLightPosition: TRAFFIC_LIGHT_POSITION,
    });
    expect(windowChromeOptions('win32')).toEqual({ autoHideMenuBar: true });
    expect(windowChromeOptions('linux')).toEqual({ autoHideMenuBar: true });
  });
});

describe('closeWindowAction', () => {
  it('allows the close whenever the app is quitting or the window manager is disposed', () => {
    for (const hideOnClose of [true, false]) {
      expect(closeWindowAction({ isQuitting: true, disposed: false, hideOnClose })).toBe('allow');
      expect(closeWindowAction({ isQuitting: false, disposed: true, hideOnClose })).toBe('allow');
      expect(closeWindowAction({ isQuitting: true, disposed: true, hideOnClose })).toBe('allow');
    }
  });

  it('hides when hideOnClose is true and quits when hideOnClose is false during normal operation', () => {
    expect(closeWindowAction({ isQuitting: false, disposed: false, hideOnClose: true })).toBe('hide');
    expect(closeWindowAction({ isQuitting: false, disposed: false, hideOnClose: false })).toBe('quit');
  });
});

describe('the folder dialog', () => {
  interface Sent {
    channel: string;
    args: unknown[];
  }
  function sender(log: Sent[]) {
    return { send: (channel: string, ...args: unknown[]) => log.push({ channel, args }) };
  }
  function deferred<T>() {
    let resolve!: (value: T) => void;
    let reject!: (error: unknown) => void;
    const promise = new Promise<T>((res, rej) => {
      resolve = res;
      reject = rej;
    });
    return { promise, resolve, reject };
  }

  function setup() {
    const sent: Sent[] = [];
    const contents = sender(sent);
    const win = { id: 'win' };
    const calls: Array<{ win: unknown; options: unknown }> = [];
    let next = deferred<{ canceled: boolean; filePaths: string[] }>();
    let current: { win: typeof win; contents: typeof contents } | null = { win, contents };
    const pick = createFolderPicker<typeof contents, typeof win>({
      window: () => current,
      showOpenDialog: (target, options) => {
        calls.push({ win: target, options });
        return next.promise;
      },
    });
    return {
      sent,
      contents,
      win,
      calls,
      pick,
      answer: (result: { canceled: boolean; filePaths: string[] }) => {
        const was = next;
        next = deferred();
        was.resolve(result);
      },
      fail: () => {
        const was = next;
        next = deferred();
        was.reject(new Error('no dialog'));
      },
      noWindow: () => {
        current = null;
      },
    };
  }

  const settle = () => new Promise((resolve) => setImmediate(resolve));

  it('opens the fixed dialog of each purpose on our window and answers the asking sender with the chosen folder', async () => {
    const t = setup();
    t.pick({ sender: t.contents }, 'req-1', 'work');
    expect(t.calls).toEqual([{ win: t.win, options: FOLDER_DIALOG_OPTIONS.work }]);
    expect(FOLDER_DIALOG_OPTIONS.work).toEqual({
      title: 'Choose a folder for Work',
      buttonLabel: 'Choose',
      properties: ['openDirectory', 'createDirectory'],
    });
    t.answer({ canceled: false, filePaths: ['/Users/me/code/app'] });
    await settle();
    expect(t.sent).toEqual([{ channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['req-1', '/Users/me/code/app'] }]);

    t.pick({ sender: t.contents }, 'req-2', 'model');
    expect(t.calls.at(-1)).toEqual({ win: t.win, options: FOLDER_DIALOG_OPTIONS.model });
    expect(FOLDER_DIALOG_OPTIONS.model).toEqual({
      title: 'Locate model files',
      message: 'Choose the folder that holds the model files.',
      buttonLabel: 'Locate',
      properties: ['openDirectory', 'showHiddenFiles'],
    });
    t.answer({ canceled: false, filePaths: ['/Users/me/.lmstudio/models/unsloth/Qwen3.8-27B-GGUF'] });
    await settle();
    expect(t.sent.at(-1)).toEqual({
      channel: CONTROL_PANEL_FOLDER_CHANNEL,
      args: ['req-2', '/Users/me/.lmstudio/models/unsloth/Qwen3.8-27B-GGUF'],
    });

    // Mutation: let the attach dialog take files, several folders or make one → red.
    t.pick({ sender: t.contents }, 'req-3', 'attach');
    expect(t.calls.at(-1)).toEqual({ win: t.win, options: FOLDER_DIALOG_OPTIONS.attach });
    expect(FOLDER_DIALOG_OPTIONS.attach).toEqual({
      title: 'Add a folder',
      message: 'Work reads this folder where it is. Nothing is copied.',
      buttonLabel: 'Add',
      properties: ['openDirectory'],
    });
    t.answer({ canceled: false, filePaths: ['/Users/me/code/lib'] });
    await settle();
    expect(t.sent.at(-1)).toEqual({ channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['req-3', '/Users/me/code/lib'] });

    t.pick({ sender: t.contents }, 'req-4', 'skill');
    expect(t.calls.at(-1)).toEqual({ win: t.win, options: FOLDER_DIALOG_OPTIONS.skill });
    expect(FOLDER_DIALOG_OPTIONS.skill).toEqual({
      title: 'Choose a skill folder',
      message: 'Choose a folder with a SKILL.md file, or a folder containing skills.',
      buttonLabel: 'Choose',
      properties: ['openDirectory', 'showHiddenFiles'],
    });
    t.answer({ canceled: false, filePaths: ['/Users/me/skills/my-skill'] });
    await settle();
    expect(t.sent.at(-1)).toEqual({
      channel: CONTROL_PANEL_FOLDER_CHANNEL,
      args: ['req-4', '/Users/me/skills/my-skill'],
    });

    t.pick({ sender: t.contents }, 'req-5', 'watch');
    expect(t.calls.at(-1)).toEqual({ win: t.win, options: FOLDER_DIALOG_OPTIONS.watch });
    expect(FOLDER_DIALOG_OPTIONS.watch.properties).toEqual(['openDirectory']);
    t.answer({ canceled: false, filePaths: ['/Users/me/Documents/Invoices'] });
    await settle();
    expect(t.sent.at(-1)).toEqual({
      channel: CONTROL_PANEL_FOLDER_CHANNEL,
      args: ['req-5', '/Users/me/Documents/Invoices'],
    });
  });

  it('answers null on cancel, on a dialog failure, and to a second request of either purpose while one is open', async () => {
    const t = setup();
    t.pick({ sender: t.contents }, 'a', 'work');
    t.pick({ sender: t.contents }, 'b', 'work');
    t.pick({ sender: t.contents }, 'b2', 'model');
    t.pick({ sender: t.contents }, 'b3', 'attach');
    t.pick({ sender: t.contents }, 'b4', 'skill');
    expect(t.calls).toHaveLength(1);
    expect(t.sent).toEqual([
      { channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['b', null] },
      { channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['b2', null] },
      { channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['b3', null] },
      { channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['b4', null] },
    ]);
    t.answer({ canceled: true, filePaths: ['/ignored'] });
    await settle();
    expect(t.sent.at(-1)).toEqual({ channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['a', null] });
    t.pick({ sender: t.contents }, 'm', 'model');
    t.pick({ sender: t.contents }, 'w', 'work');
    expect(t.calls).toHaveLength(2);
    expect(t.sent.at(-1)).toEqual({ channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['w', null] });
    t.answer({ canceled: true, filePaths: [] });
    await settle();
    expect(t.sent.at(-1)).toEqual({ channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['m', null] });
    t.pick({ sender: t.contents }, 'c', 'work');
    t.fail();
    await settle();
    expect(t.sent.at(-1)).toEqual({ channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['c', null] });
    t.pick({ sender: t.contents }, 'd', 'model');
    t.answer({ canceled: false, filePaths: [] });
    await settle();
    expect(t.sent.at(-1)).toEqual({ channel: CONTROL_PANEL_FOLDER_CHANNEL, args: ['d', null] });
  });

  it('opens nothing for an unknown purpose and answers it null', async () => {
    const t = setup();
    for (const purpose of [
      undefined,
      '',
      'Work',
      'models',
      'Attach',
      'attach ',
      'Skill',
      'skills',
      7,
      { title: 'x' },
    ]) {
      t.pick({ sender: t.contents }, 'p', purpose);
    }
    await settle();
    expect(t.calls).toEqual([]);
    expect(t.sent).toHaveLength(10);
    expect(t.sent.every((sent) => sent.args[1] === null)).toBe(true);
  });

  it('ignores another sender, a bad request id, and a request with no window', async () => {
    const t = setup();
    const otherSent: Sent[] = [];
    t.pick({ sender: sender(otherSent) }, 'x', 'work');
    for (const id of ['', 'x'.repeat(65), 42, null, { path: '/etc' }]) t.pick({ sender: t.contents }, id, 'model');
    t.noWindow();
    t.pick({ sender: t.contents }, 'y', 'work');
    await settle();
    expect(t.calls).toEqual([]);
    expect(t.sent).toEqual([]);
    expect(otherSent).toEqual([]);
  });
});

describe('close-query routing (Cmd+W with Peek focus)', () => {
  interface Sent {
    channel: string;
    args: unknown[];
  }
  interface Scheduled {
    fn: () => void;
    ms: number;
    cancelled: boolean;
  }

  function setup(options: { throwOnSend?: boolean } = {}) {
    const sent: Sent[] = [];
    const closed: Array<{ id: string }> = [];
    const timers: Scheduled[] = [];
    let current: { win: { id: string }; contents: { send(channel: string, ...args: unknown[]): void } } | null = {
      win: { id: 'win-1' },
      contents: {
        send: (channel, ...args) => {
          if (options.throwOnSend) throw new Error('webContents gone');
          sent.push({ channel, args });
        },
      },
    };
    const controller = createCloseQuery({
      window: () => current,
      closeWindow: (win) => closed.push(win),
      schedule: (fn, ms) => {
        const entry: Scheduled = { fn, ms, cancelled: false };
        timers.push(entry);
        return () => {
          entry.cancelled = true;
        };
      },
    });
    return {
      controller,
      sent,
      closed,
      timers,
      current: () => current,
      setCurrent: (next: typeof current) => {
        current = next;
      },
      fireTimers: () => {
        for (const timer of timers.splice(0)) {
          if (!timer.cancelled) timer.fn();
        }
      },
    };
  }

  it('closes immediately when triggered from the menu bar rather than the accelerator', () => {
    const t = setup();
    t.controller.closeOrHide(false);
    expect(t.sent).toEqual([]);
    expect(t.timers).toEqual([]);
    expect(t.closed).toEqual([{ id: 'win-1' }]);
  });

  it('sends targeted WEB_COMMAND_CHANNEL close with tabId without closing the window when Peek holds focus', () => {
    const t = setup();
    const { contents } = t.current()!;
    t.controller.closeOrHide(true);
    expect(t.sent).toEqual([{ channel: CONTROL_PANEL_CLOSE_QUERY_CHANNEL, args: ['close-1'] }]);
    expect(t.timers).toHaveLength(1);
    expect(t.timers[0]!.ms).toBe(CLOSE_QUERY_TIMEOUT_MS);
    expect(t.closed).toEqual([]);

    t.controller.onAnswer({ sender: contents }, 'close-1', 7);
    expect(t.timers[0]!.cancelled).toBe(true);
    expect(t.sent).toEqual([
      { channel: CONTROL_PANEL_CLOSE_QUERY_CHANNEL, args: ['close-1'] },
      { channel: WEB_COMMAND_CHANNEL, args: ['close', 7] },
    ]);
    expect(t.closed).toEqual([]);
    t.fireTimers();
    expect(t.closed).toEqual([]);
  });

  it('closes the window when the preload answers null', () => {
    const t = setup();
    const { contents } = t.current()!;
    t.controller.closeOrHide(true);
    t.controller.onAnswer({ sender: contents }, 'close-1', null);
    expect(t.timers[0]!.cancelled).toBe(true);
    expect(t.closed).toEqual([{ id: 'win-1' }]);
    expect(t.sent).toHaveLength(1);
    // A duplicate or late answer never double-closes or sends a tab close.
    t.controller.onAnswer({ sender: contents }, 'close-1', 7);
    t.fireTimers();
    expect(t.closed).toEqual([{ id: 'win-1' }]);
    expect(t.sent).toHaveLength(1);
  });

  it('falls back to closing the window when the 150ms timer expires and ignores a late tabId reply', () => {
    const t = setup();
    const { contents } = t.current()!;
    t.controller.closeOrHide(true);
    expect(t.closed).toEqual([]);
    t.fireTimers();
    expect(t.closed).toEqual([{ id: 'win-1' }]);
    // A late reply arriving after the fallback sends NO close tab command (single commit).
    t.controller.onAnswer({ sender: contents }, 'close-1', 7);
    expect(t.sent).toHaveLength(1);
  });

  it('ignores answers from another sender, stale request ids, or invalid tabId payloads', () => {
    const t = setup();
    const { contents } = t.current()!;
    const other = { send: () => undefined };
    t.controller.closeOrHide(true);
    t.controller.onAnswer({ sender: other }, 'close-1', 3);
    t.controller.onAnswer({ sender: contents }, 'close-99', 3);
    t.controller.onAnswer({ sender: contents }, '', null);
    t.controller.onAnswer({ sender: contents }, 'close-1', 'yes');
    t.controller.onAnswer({ sender: contents }, 'close-1', true);
    t.controller.onAnswer({ sender: contents }, 'close-1', -1);
    t.controller.onAnswer({ sender: contents }, 'close-1', 1.5);
    t.controller.onAnswer({ sender: contents }, 'close-1', Number.NaN);
    expect(t.timers[0]!.cancelled).toBe(false);
    expect(t.closed).toEqual([]);
    expect(t.sent).toHaveLength(1);

    t.controller.onAnswer({ sender: contents }, 'close-1', 3);
    expect(t.timers[0]!.cancelled).toBe(true);
    expect(t.closed).toEqual([]);
    expect(t.sent).toEqual([
      { channel: CONTROL_PANEL_CLOSE_QUERY_CHANNEL, args: ['close-1'] },
      { channel: WEB_COMMAND_CHANNEL, args: ['close', 3] },
    ]);
  });

  it('cancels pending timers on navigation, close, or dispose so no stale close fires', () => {
    const t = setup();
    const { contents } = t.current()!;
    t.controller.closeOrHide(true);
    t.controller.cancel();
    expect(t.timers[0]!.cancelled).toBe(true);
    t.fireTimers();
    t.controller.onAnswer({ sender: contents }, 'close-1', null);
    expect(t.closed).toEqual([]);
  });

  it('does not close a replacement window when the queried window goes away before timeout', () => {
    const t = setup();
    t.controller.closeOrHide(true);
    t.setCurrent({ win: { id: 'win-2' }, contents: { send: () => undefined } });
    t.fireTimers();
    expect(t.closed).toEqual([]);
  });

  it('replaces an earlier pending query on repeated Cmd+W without double-closing', () => {
    const t = setup();
    const { contents } = t.current()!;
    t.controller.closeOrHide(true);
    t.controller.closeOrHide(true);
    expect(t.timers[0]!.cancelled).toBe(true);
    expect(t.timers[1]!.cancelled).toBe(false);
    // Stale answer to query 1 is ignored.
    t.controller.onAnswer({ sender: contents }, 'close-1', null);
    expect(t.closed).toEqual([]);
    t.controller.onAnswer({ sender: contents }, 'close-2', null);
    expect(t.closed).toEqual([{ id: 'win-1' }]);
  });

  it('closes the window immediately if sending the close query throws', () => {
    const t = setup({ throwOnSend: true });
    t.controller.closeOrHide(true);
    expect(t.timers[0]!.cancelled).toBe(true);
    expect(t.closed).toEqual([{ id: 'win-1' }]);
  });
});
