/**
 * The Control Panel `BrowserWindow`: create it, hide it, remember where it was, and
 * refuse to let the renderer take the shell anywhere.
 *
 * Every decision this file makes lives in `window-policy.ts` and `settings.ts`
 * so it can be tested without Electron; what is left is `BrowserWindow`
 * plumbing, held to the same "no decisions here" bar as `protocol.ts` and
 * `child-utility.ts`.
 */

import { execFile, spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

import type { AgentTabEvent } from '@mlx-node/dashboard';
import {
  app,
  BrowserWindow,
  clipboard,
  dialog,
  ipcMain,
  Menu,
  nativeTheme,
  session,
  shell,
  systemPreferences,
  webContents,
  type ContextMenuParams,
  type IpcMainEvent,
  type Session,
  type WebContents,
} from 'electron';

import { APP_NAME } from '../app-name.js';
import { createDriver, debuggerCdp, type Driver } from './agent-tabs/driver.js';
import { createPeekLink } from './agent-tabs/peek-link.js';
import { type AgentTabs, type BoundTab, createAgentTabs, isUserAction } from './agent-tabs/tabs.js';
import { attachGuest } from './peek-signin-electron.js';
import type { PeekSignin } from './peek-signin.js';
import {
  createPreviewStore,
  type Preview,
  PREVIEW_PARTITION,
  PREVIEW_TEMP_FOLDER,
  previewFileName,
  previewIdIn,
} from './preview.js';
import { installPreviewProtocol } from './protocol.js';
import { clampBoundsToDisplays, type NotificationSettings, type Rect, type WindowBounds } from './settings.js';
import {
  AGENT_TAB_ACTION_CHANNEL,
  AGENT_TAB_CHANNEL,
  AGENT_TAB_FOCUS_CHANNEL,
  AGENT_TAB_LOAD_CHANNEL,
  AGENT_TAB_READY_CHANNEL,
  agentMenu,
  agentPopup,
  applyAttachPlan,
  attachPlan,
  type BackgroundState,
  type BrowserInfo,
  browserShortName,
  CONTROL_PANEL_BACKGROUND_GET_CHANNEL,
  CONTROL_PANEL_BROWSER_REQUEST_CHANNEL,
  CONTROL_PANEL_CLOSE_ANSWER_CHANNEL,
  CONTROL_PANEL_NOTICES_ALLOW_CHANNEL,
  CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL,
  CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL,
  CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL,
  CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL,
  CONTROL_PANEL_PICK_FOLDER_CHANNEL,
  CONTROL_PANEL_PREVIEW_OPEN_CHANNEL,
  CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL,
  CONTROL_PANEL_READY_CHANNEL,
  CONTROL_PANEL_STATUS_ICON_GET_CHANNEL,
  CONTROL_PANEL_STATUS_ICON_SET_CHANNEL,
  CONTROL_PANEL_URL,
  classifyAgentNavigation,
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
  DEV_PARTITION,
  devCertificateVerdict,
  type GuestKind,
  isAgentTicket,
  isFocusId,
  type LinkMenuAction,
  linkContextMenu,
  OPEN_TARGET_READY_CHANNEL,
  OPEN_TARGET_TAKEN_CHANNEL,
  type OpenTarget,
  WEB_COMMAND_CHANNEL,
  WEB_PARTITION,
  WEB_PEEK_CHANNEL,
  type WebMenuAction,
  webContextMenu,
  webShortcut,
  windowBackground,
  windowChromeOptions,
} from './window-policy.js';

let webSessionReady = false;

/**
 * The `<webview>` session refuses every permission (camera, microphone, notifications, location, clipboard) and
 * every download; a download goes to the user's browser instead. `'local-fonts'` is refused too: a web page gets no
 * list of the user's fonts. The app's own session sets no handler, so the Fonts page keeps it. Every frame of its
 * pages runs the frame preload (`src/preload/frame.cts`), which reports sign-in forms to MAIN.
 */
function configureWebSession(framePreload: string): void {
  if (webSessionReady) return;
  webSessionReady = true;
  const web = session.fromPartition(WEB_PARTITION);
  web.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  web.setPermissionCheckHandler(() => false);
  web.on('will-download', (event, item) => {
    event.preventDefault();
    const url = item.getURL();
    if (classifyNavigation(url) === 'external') void shell.openExternal(url);
  });
  web.registerPreloadScript({ type: 'frame', id: 'mlx-frame', filePath: framePreload });
}

let devSessionReady = false;

/**
 * As {@link configureWebSession}, for servers on this machine: every permission and every download refused, and the
 * frame preload in every frame. A loopback host may answer with a self-signed certificate; every other host keeps
 * Chromium's verdict.
 */
function configureDevSession(framePreload: string): void {
  if (devSessionReady) return;
  devSessionReady = true;
  const dev = session.fromPartition(DEV_PARTITION);
  dev.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  dev.setPermissionCheckHandler(() => false);
  dev.on('will-download', (event) => event.preventDefault());
  dev.setCertificateVerifyProc((request, callback) => callback(devCertificateVerdict(request.hostname)));
  dev.registerPreloadScript({ type: 'frame', id: 'mlx-frame', filePath: framePreload });
}

function openOutside(url: string): void {
  if (classifyNavigation(url) === 'external') void shell.openExternal(url);
}

/** The ids the live preview pages show, one per open preview tab. */
function shownPreviews(): Set<string> {
  const ids = new Set<string>();
  const previewSession = session.fromPartition(PREVIEW_PARTITION);
  for (const contents of webContents.getAllWebContents()) {
    if (contents.isDestroyed() || contents.session !== previewSession) continue;
    const id = previewIdIn(contents.getURL());
    if (id !== null) ids.add(id);
  }
  return ids;
}

/** The code blocks the page asked to preview, served at `preview://<id>/` on the preview session alone. */
const previews = createPreviewStore(undefined, shownPreviews);
let previewSessionReady = false;

/** As {@link configureWebSession}, in memory, and the one session that answers `preview://`. */
function configurePreviewSession(): void {
  if (previewSessionReady) return;
  previewSessionReady = true;
  const preview = session.fromPartition(PREVIEW_PARTITION);
  preview.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  preview.setPermissionCheckHandler(() => false);
  preview.on('will-download', (event) => event.preventDefault());
  installPreviewProtocol(preview, previews);
}

/** Agent tab sessions, one per conversation, with their partition: `guestKind` reads this set. */
const agentSessions = new Map<Session, string>();

/** The bound agent tab of each agent guest, for its session's download handler. */
const agentGuests = new WeakMap<WebContents, BoundTab>();

/**
 * As {@link configureWebSession}, for one conversation's agent tab, in memory: every permission refused; a download
 * is refused and told to the agent. A self-signed certificate is accepted only from a loopback host, and only in Work,
 * the one mode that opens such a host.
 */
function configureAgentSession(partition: string, mode: (partition: string) => 'chat' | 'work' | null): void {
  const agent = session.fromPartition(partition);
  if (agentSessions.has(agent)) return;
  agentSessions.set(agent, partition);
  agent.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
  agent.setPermissionCheckHandler(() => false);
  agent.on('will-download', (event, item, contents) => {
    event.preventDefault();
    const bound = agentGuests.get(contents);
    if (bound !== undefined) bound.download(item.getFilename());
  });
  agent.setCertificateVerifyProc((request, callback) =>
    callback(mode(partition) === 'work' ? devCertificateVerdict(request.hostname) : -3),
  );
}

function clearAgentSession(partition: string): Promise<void> {
  return session
    .fromPartition(partition)
    .clearData()
    .catch((error: unknown) => {
      console.error('[mlx] agent tab data could not be cleared:', error);
      throw error;
    });
}

/** The CDP driver of a newly bound agent guest. */
function startDriver(guest: WebContents, mode: () => 'chat' | 'work'): Driver {
  const debuggerOf = guest.debugger;
  try {
    debuggerOf.attach('1.3');
  } catch {
    // Every command then fails, and the tab reports that it did not start.
  }
  const cdp = debuggerCdp(
    {
      attached: () => debuggerOf.isAttached() || guest.isDestroyed(),
      attach: () => debuggerOf.attach('1.3'),
      command: (method, params) => debuggerOf.sendCommand(method, params),
    },
    () => driver.start(),
  );
  const driver: Driver = createDriver({
    cdp,
    page: {
      url: () => guest.getURL(),
      title: () => guest.getTitle(),
      loading: () => guest.isLoading(),
      load: (url) => guest.loadURL(url),
      canGoBack: () => guest.navigationHistory.canGoBack(),
      backUrl: () => {
        const history = guest.navigationHistory;
        const index = history.getActiveIndex() - 1;
        return index < 0 ? null : (history.getEntryAtIndex(index)?.url ?? null);
      },
      goBack: () => guest.navigationHistory.goBack(),
    },
    mode,
    dark: () => nativeTheme.shouldUseDarkColors,
  });
  debuggerOf.on('message', (_event, method, params) => driver.message(method, params));
  guest.on('did-start-navigation', (details) => {
    if (details.isMainFrame && !details.isSameDocument) driver.navigationStarted();
  });
  guest.on('did-navigate', () => driver.committed());
  guest.on('did-stop-loading', () => driver.loadStopped());
  return driver;
}

/** The browser gets a copy of the stored code in a temp file: the page names the id and nothing else. */
async function writeAndOpenPreview(id: string, preview: Preview): Promise<void> {
  const folder = join(app.getPath('temp'), PREVIEW_TEMP_FOLDER);
  const file = join(folder, previewFileName(id, preview.kind));
  await mkdir(folder, { recursive: true });
  await writeFile(file, preview.code, { encoding: 'utf8', mode: 0o600 });
  await openFileInBrowser(file);
}

/**
 * A file goes to the default browser itself, not to the app the OS ties to `.html` or `.svg`: that is often an editor,
 * and the button names the browser.
 */
async function openFileInBrowser(file: string): Promise<void> {
  let browserPath = '';
  if (process.platform === 'darwin' || process.platform === 'win32') {
    try {
      browserPath = (await app.getApplicationInfoForProtocol(BROWSER_PROBE_URL)).path;
    } catch {
      // No handler, or the lookup failed: the OS picks the app below.
    }
  }
  if (browserPath !== '' && process.platform === 'darwin') {
    const opened = await new Promise<boolean>((resolve) => {
      execFile('/usr/bin/open', ['-a', browserPath, file], (error) => resolve(error === null));
    });
    if (opened) return;
  } else if (browserPath !== '' && process.platform === 'win32') {
    const started = await new Promise<boolean>((resolve) => {
      const child = spawn(browserPath, [file], { detached: true, stdio: 'ignore' });
      child.once('error', () => resolve(false));
      child.once('spawn', () => {
        child.unref();
        resolve(true);
      });
    });
    if (started) return;
  }
  await shell.openExternal(pathToFileURL(file).href);
}

function openPreviewOutside(id: string, preview: Preview): void {
  writeAndOpenPreview(id, preview).catch((error: unknown) => {
    console.error('[mlx] preview could not open in the browser:', error);
  });
}

/** The preview a guest shows, or null for a web page. */
function guestPreview(guest: WebContents): { id: string; preview: Preview } | null {
  const id = previewIdIn(guest.getURL());
  const preview = id === null ? null : previews.get(id);
  return id === null || preview === null ? null : { id, preview };
}

/** Any https address: the OS answers with the app that opens web links. */
const BROWSER_PROBE_URL = 'https://example.com/';

function defaultBrowserName(): string {
  return browserShortName(app.getApplicationNameForProtocol(BROWSER_PROBE_URL));
}

/** The default browser's short name and icon. The icon lookup exists on macOS and Windows only. */
async function defaultBrowser(): Promise<BrowserInfo> {
  if (process.platform === 'darwin' || process.platform === 'win32') {
    try {
      const info = await app.getApplicationInfoForProtocol(BROWSER_PROBE_URL);
      const icon = info.icon.isEmpty() ? null : info.icon.resize({ width: 32 }).toDataURL();
      return { name: browserShortName(info.name), icon };
    } catch {
      // No handler, or the lookup failed: the name alone.
    }
  }
  return { name: defaultBrowserName(), icon: null };
}

/** The menu's frame as `linkContextMenu` reads it. A frame that was disposed throws on access. */
function menuFrame(params: ContextMenuParams): { top: boolean; url: string } | null {
  try {
    return params.frame === null ? null : { top: params.frame.parent === null, url: params.frame.url };
  } catch {
    return null;
  }
}

function runLinkMenu(contents: WebContents, action: LinkMenuAction, url: string): void {
  switch (action) {
    case 'peek':
      if (!contents.isDestroyed()) contents.send(WEB_PEEK_CHANNEL, url);
      return;
    case 'open-link':
      return openOutside(url);
    case 'copy-link':
      void clipboard.writeText(url);
      return;
  }
}

function runWebMenu(guest: WebContents, kind: GuestKind, action: WebMenuAction, params: ContextMenuParams): void {
  switch (action) {
    case 'open-link':
      if (kind === 'agent') return;
      return openOutside(params.linkURL);
    case 'copy-link':
      void clipboard.writeText(params.linkURL);
      return;
    case 'copy-image':
      return guest.copyImageAt(params.x, params.y);
    case 'copy-image-address':
      void clipboard.writeText(params.srcURL);
      return;
    case 'undo':
      return guest.undo();
    case 'redo':
      return guest.redo();
    case 'cut':
      return guest.cut();
    case 'copy':
      return guest.copy();
    case 'paste':
      return guest.paste();
    case 'select-all':
      return guest.selectAll();
    case 'back':
      return guest.navigationHistory.goBack();
    case 'forward':
      return guest.navigationHistory.goForward();
    case 'reload':
      return guest.reload();
    case 'open-page': {
      if (kind === 'agent') return;
      const shown = guestPreview(guest);
      if (shown !== null) return openPreviewOutside(shown.id, shown.preview);
      return openOutside(guest.getURL());
    }
    case 'copy-page':
      void clipboard.writeText(guest.getURL());
      return;
    case 'inspect':
      return guest.inspectElement(params.x, params.y);
  }
}

/**
 * The session was chosen by `attachPlan` from the guest's `src` or ticket and never changes. An agent session is
 * read first, by `did-attach-webview`, and never reaches here.
 */
function guestKind(guest: WebContents): Exclude<GuestKind, 'agent'> {
  if (guest.session === session.fromPartition(PREVIEW_PARTITION)) return 'preview';
  return guest.session === session.fromPartition(DEV_PARTITION) ? 'local' : 'web';
}

/**
 * A page in a `<webview>`: pop-ups go to the user's browser, navigation and redirects stay or leave as its kind allows
 * (a web page stays on `https:`, a local page on this machine, a preview on its own `preview://<id>/`), Peek's
 * shortcuts go to the SPA, and a right click opens our menu. A web or local page's sign-in forms go to `signin`.
 */
function guardGuest(guest: WebContents, embedder: WebContents, owner: BrowserWindow, signin: PeekSignin): void {
  const kind = guestKind(guest);
  if (kind !== 'preview') attachGuest(guest, embedder, signin);
  const guard = (event: { preventDefault(): void }, url: string): void => {
    const verdict =
      kind === 'preview'
        ? classifyPreviewNavigation(url, guest.getURL())
        : kind === 'local'
          ? classifyLocalNavigation(url)
          : classifyGuestNavigation(url);
    if (verdict === 'allow') return;
    event.preventDefault();
    if (verdict === 'external') openOutside(url);
  };
  guest.setWindowOpenHandler(({ url }) => {
    if (kind !== 'preview' || classifyPreviewNavigation(url, guest.getURL()) === 'external') openOutside(url);
    return { action: 'deny' };
  });
  guest.on('will-navigate', (details) => guard(details, details.url));
  guest.on('will-redirect', (details) => {
    if (details.isMainFrame) guard(details, details.url);
  });
  guest.on('before-input-event', (event, input) => {
    const command = webShortcut(input, process.platform);
    if (command === null || embedder.isDestroyed()) return;
    event.preventDefault();
    embedder.send(WEB_COMMAND_CHANNEL, command);
  });
  guest.on('context-menu', (_event, params) => {
    const items = webContextMenu({
      ...params,
      canGoBack: guest.navigationHistory.canGoBack(),
      canGoForward: guest.navigationHistory.canGoForward(),
      devtools: process.env.MLX_DEVTOOLS === '1',
      kind,
    });
    const menu = Menu.buildFromTemplate(
      items.map((item) =>
        item === 'separator'
          ? { type: 'separator' as const }
          : { label: item.label, enabled: item.enabled, click: () => runWebMenu(guest, kind, item.action, params) },
      ),
    );
    menu.popup({ window: owner });
  });
}

/**
 * An agent tab: every address it goes to passes the agent policy, whoever asks (a link, a redirect, a pop-up), and a
 * refused one is told to the agent and the SPA, never handed to the user's browser. Its dialogs are off (`confirm`
 * answers false), a page's "leave this page?" never holds a load, and while the agent drives, the user's keys and
 * the right-click menu are held back. `bound` is null for a guest whose tab gave up before it attached.
 */
function guardAgentGuest(
  guest: WebContents,
  embedder: WebContents,
  owner: BrowserWindow,
  bound: BoundTab | null,
  mode: () => 'chat' | 'work',
): void {
  if (bound !== null) agentGuests.set(guest, bound);
  const refused = (url: string): boolean => {
    if (url === 'about:blank') return false;
    const verdict = classifyAgentNavigation(url, mode());
    if (verdict === 'allow') return false;
    bound?.blocked(url, verdict);
    return true;
  };
  guest.on('will-prevent-unload', (event) => event.preventDefault());
  guest.setWindowOpenHandler((details) => {
    const popup = agentPopup(details, mode());
    if (popup === 'load') void guest.loadURL(details.url).catch(() => undefined);
    bound?.window(details.url, popup);
    return { action: 'deny' };
  });
  guest.on('will-frame-navigate', (details) => {
    if (details.isMainFrame && refused(details.url)) details.preventDefault();
  });
  guest.on('will-redirect', (details) => {
    if (details.isMainFrame && refused(details.url)) details.preventDefault();
  });
  guest.on('before-input-event', (event, input) => {
    const command = webShortcut(input, process.platform);
    if (command !== null && !embedder.isDestroyed()) {
      event.preventDefault();
      embedder.send(WEB_COMMAND_CHANNEL, command);
      return;
    }
    if (bound === null || !bound.driving()) return;
    event.preventDefault();
    if (input.type === 'keyDown') bound.keyBlocked();
  });
  guest.on('context-menu', (_event, params) => {
    agentMenu(bound, (item, closed) => {
      const items = webContextMenu({
        ...params,
        canGoBack: guest.navigationHistory.canGoBack(),
        canGoForward: guest.navigationHistory.canGoForward(),
        devtools: process.env.MLX_DEVTOOLS === '1',
        kind: 'agent',
      });
      const menu = Menu.buildFromTemplate(
        items.map((entry) =>
          entry === 'separator'
            ? { type: 'separator' as const }
            : {
                label: entry.label,
                enabled: entry.enabled,
                click: item(() => runWebMenu(guest, 'agent', entry.action, params)),
              },
        ),
      );
      menu.popup({ window: owner, callback: closed });
      return () => {
        if (!owner.isDestroyed()) menu.closePopup(owner);
      };
    });
  });
  guest.on('render-process-gone', () => bound?.crashed());
  guest.once('destroyed', () => bound?.gone());
}

/** Below this the dashboard's own layout collapses; the user cannot recover it by dragging. */
const MIN_WIDTH = 720;
const MIN_HEIGHT = 480;

/**
 * Coalescing window for bounds writes. `resize` fires per frame while dragging,
 * and each save is a write plus a rename — nothing MAIN should do sixty times a
 * second.
 */
const BOUNDS_SAVE_DEBOUNCE_MS = 500;

export interface ControlPanelWindowOptions {
  /** Absolute path to `dist/preload/index.cjs`. */
  preload: string;
  /** Absolute path to `dist/preload/frame.cjs`, the web and local sessions' frame preload. */
  framePreload: string;
  /** Where the frames of every web and local `<webview>` page report their sign-in forms. */
  peekSignin: PeekSignin;
  /** Optional window icon path (`icon.ico` on Windows; omitted/null on macOS). */
  windowIcon?: string | null;
  /**
   * Where to put the window. Read at each create, not captured: the window is
   * destroyed and rebuilt if its renderer dies, and it must come back where the
   * user last left it rather than where it started.
   */
  bounds(): WindowBounds;
  /**
   * Work areas of the attached displays — `screen.getAllDisplays()`. Also a
   * function, because a monitor unplugged while the app runs is the case the
   * off-screen check exists for.
   */
  workAreas(): readonly Rect[];
  /**
   * True once the app has decided to exit.
   *
   * Read on every `close`, never captured: the window is created long before the
   * user quits, and a value copied at construction would be permanently `false`
   * — which is exactly the bug that traps a user in an app that will not exit.
   */
  isQuitting(): boolean;
  /**
   * Whether closing the window should hide it rather than close/destroy it.
   * Defaults to `true` when omitted. Read on every `close`, never captured, so
   * toggling the status icon updates close behaviour immediately.
   */
  hideOnClose?(): boolean;
  /**
   * Called on an intentional window close when `hideOnClose()` is false (Windows/Linux
   * with the status icon disabled) so MAIN can quit cleanly without tying quit to
   * `window-all-closed` (which would also fire on `render-process-gone` destruction).
   */
  onCloseWithoutTray?(): void;
  /** Get/set the status icon (menu bar / tray icon) visibility setting in MAIN. */
  statusIcon?: {
    get(): boolean;
    set(show: boolean): void;
  };
  /** This computer's notification settings in MAIN, and what the system says to them. */
  notifications: {
    get(): NotificationSettings;
    set(next: NotificationSettings): void;
    isBlocked(): boolean;
    openSystemSettings(): void;
  };
  /** How the app goes on without its window, and the system's login item. */
  background: {
    get(): BackgroundState;
    setOpenAtLogin(on: boolean): void;
  };
  /** The window got or lost the focus, or went to another page. */
  onWindowChange?(): void;
  /** Called with the window's normal bounds, already debounced. */
  onBounds(bounds: WindowBounds): void;
  /**
   * **The broker seam.** Called when the renderer says it is listening, with the
   * `WebContents` that asked. The implementation creates a `MessageChannelMain`,
   * serves the CONTROL PANEL runtime on one end, and hands the other over with
   * `contents.postMessage(CONTROL_PANEL_PORT_CHANNEL, generation, [port2])`.
   *
   * Optional, and undefined until the broker exists: a window with no port
   * renders and stays empty, which is a visible, honest failure rather than a
   * crash at startup.
   */
  onControlPanelReady?(contents: WebContents): void;
  /** A tab state change or close of an agent tab, for the Control Panel. */
  onAgentTabEvent?(event: AgentTabEvent): void;
}

export interface ControlPanelWindowManager {
  /** Create the window if it is gone, otherwise reveal the hidden one. */
  show(): void;
  /** As {@link show}, and the page goes to `target`, once it listens. */
  open(target: OpenTarget): void;
  /** The live window, or `null`. */
  current(): BrowserWindow | null;
  /**
   * Whether the live window was hidden by a close-to-tray action (as opposed to
   * being visible, minimized to the taskbar, or destroyed).
   */
  isHiddenByClose(): boolean;
  /** Release the IPC listener and destroy the window. Idempotent. */
  dispose(): void;
  /** Handle `File -> Close Window` (`CmdOrCtrl+W`), closing only the active Peek tab if Peek holds focus. */
  closeOrHide(triggeredByAccelerator: boolean): void;
  /** The agent tabs the Control Panel drives in this window's Peek. */
  agentTabs: AgentTabs;
  /** The window shows a paired computer: no agent tab opens while it does. */
  setExternalRenderer(on: boolean): void;
  /** The window does not show a paired computer. */
  showsOwnApp(): boolean;
  /** `notifications.isBlocked()` answers something else now: tells the page. */
  noticesBlockedChanged(): void;
  /** The screen is locked or the computer goes to sleep: the page ends a recording, as when its window hides. */
  screenGone(): void;
}

export function createControlPanelWindowManager(options: ControlPanelWindowOptions): ControlPanelWindowManager {
  let win: BrowserWindow | null = null;
  let boundsTimer: NodeJS.Timeout | null = null;
  let disposed = false;
  let external = false;
  let hiddenByClose = false;

  const peek = createPeekLink(
    (message) => {
      if (win !== null && !win.isDestroyed()) win.webContents.send(AGENT_TAB_CHANNEL, message);
    },
    (ticket) => agentTabs.unclaimed(ticket),
    (load) => agentTabs.documentGone(load),
    () => agentTabs.windowGone(),
  );
  const agentTabs = createAgentTabs({
    window: () => (win === null || win.isDestroyed() ? 'none' : external ? 'external' : 'ok'),
    send: (message) => peek.send(message),
    emit: (event) => options.onAgentTabEvent?.(event),
    ticket: () => randomBytes(16).toString('hex'),
    clear: clearAgentSession,
  });
  const agentMode = (partition: string): 'chat' | 'work' | null => agentTabs.modeOf(partition);

  function reveal(target: BrowserWindow): void {
    hiddenByClose = false;
    if (target.isMinimized()) target.restore();
    target.show();
    target.focus();
    // An accessory app has no Dock presence to activate it. Every caller of
    // manager.show() represents an explicit launch, activation, or tray action,
    // so bringing the requested window forward is the expected behaviour.
    app.focus({ steal: true });
  }

  const onReady = (event: IpcMainEvent): void => {
    // Any renderer can send on a channel; only ours may be answered. There is
    // one window today, so this is cheap insurance rather than a live threat —
    // but the thing being handed out is a port to the runtime.
    if (win === null || win.isDestroyed() || event.sender !== win.webContents) return;
    options.onControlPanelReady?.(event.sender);
  };
  const onPickFolder = createFolderPicker<WebContents, BrowserWindow>({
    window: () => (win === null || win.isDestroyed() ? null : { win, contents: win.webContents }),
    showOpenDialog: (target, dialogOptions) =>
      dialog.showOpenDialog(target, { ...dialogOptions, properties: [...dialogOptions.properties] }),
  });
  const onBrowserRequest = createBrowserAnswer<WebContents>({
    contents: () => (win === null || win.isDestroyed() ? null : win.webContents),
    lookup: defaultBrowser,
  });
  const onPreviewRequest = createPreviewAnswer<WebContents>({
    contents: () => (win === null || win.isDestroyed() ? null : win.webContents),
    store: previews,
  });
  const onPreviewOpen = createPreviewOpener<WebContents>({
    contents: () => (win === null || win.isDestroyed() ? null : win.webContents),
    store: previews,
    open: openPreviewOutside,
  });
  const statusIconDeps = {
    contents: () => (win === null || win.isDestroyed() ? null : win.webContents),
    get: () => options.statusIcon?.get() ?? true,
    set: (show: boolean) => {
      options.statusIcon?.set(show);
    },
  };
  const onStatusIconGet = createStatusIconGet<WebContents>(statusIconDeps);
  const onStatusIconSet = createStatusIconSet<WebContents>(statusIconDeps);
  const notificationsDeps = {
    contents: () => (win === null || win.isDestroyed() ? null : win.webContents),
    get: () => options.notifications.get(),
    set: (next: NotificationSettings) => options.notifications.set(next),
    isBlocked: () => options.notifications.isBlocked(),
    openSystemSettings: () => options.notifications.openSystemSettings(),
  };
  const onNotificationsGet = createNotificationsGet<WebContents>(notificationsDeps);
  const onNotificationsSet = createNotificationsSet<WebContents>(notificationsDeps);
  const onNoticesAllow = createNoticesAllow<WebContents>(notificationsDeps);
  const backgroundDeps = {
    contents: () => (win === null || win.isDestroyed() ? null : win.webContents),
    get: () => options.background.get(),
    setOpenAtLogin: (on: boolean) => options.background.setOpenAtLogin(on),
  };
  const onBackgroundGet = createBackgroundGet<WebContents>(backgroundDeps);
  const onOpenAtLoginSet = createOpenAtLoginSet<WebContents>(backgroundDeps);
  const targets = createTargetLink<WebContents>({
    contents: () => (win === null || win.isDestroyed() ? null : win.webContents),
  });
  const hiddenNotice = createHiddenNotice<WebContents>({
    contents: () => (win === null || win.isDestroyed() ? null : win.webContents),
    platform: process.platform,
  });
  if (process.platform === 'darwin') {
    systemPreferences.subscribeLocalNotification('NSApplicationDidHideNotification', () => hiddenNotice.onAway());
  }
  const closeQuery = createCloseQuery<WebContents, BrowserWindow>({
    window: () =>
      win === null || win.isDestroyed() || win.webContents.isDestroyed() ? null : { win, contents: win.webContents },
    closeWindow: (target) => {
      if (!target.isDestroyed()) target.close();
    },
  });
  const onAgentTabAction = (event: IpcMainEvent, ticket: unknown, action: unknown): void => {
    if (win === null || win.isDestroyed() || event.sender !== win.webContents) return;
    if (isAgentTicket(ticket) && isUserAction(action)) agentTabs.userAction(ticket, action);
  };
  const onAgentTabFocus = (event: IpcMainEvent, ticket: unknown, id: unknown, ok: unknown): void => {
    if (win === null || win.isDestroyed() || event.sender !== win.webContents) return;
    if (isAgentTicket(ticket) && isFocusId(id) && typeof ok === 'boolean') agentTabs.focusAnswer(ticket, id, ok);
  };
  // A load token has a ticket's shape: 32 lower-case hex.
  const onAgentTabLoad = (event: IpcMainEvent, load: unknown): void => {
    if (win === null || win.isDestroyed() || event.sender !== win.webContents) return;
    if (isAgentTicket(load)) peek.loaded(load);
  };
  const onAgentTabReady = (event: IpcMainEvent, load: unknown): void => {
    if (win === null || win.isDestroyed() || event.sender !== win.webContents) return;
    if (isAgentTicket(load)) peek.ready(load);
  };
  ipcMain.on(CONTROL_PANEL_READY_CHANNEL, onReady);
  ipcMain.on(AGENT_TAB_ACTION_CHANNEL, onAgentTabAction);
  ipcMain.on(AGENT_TAB_FOCUS_CHANNEL, onAgentTabFocus);
  ipcMain.on(AGENT_TAB_LOAD_CHANNEL, onAgentTabLoad);
  ipcMain.on(AGENT_TAB_READY_CHANNEL, onAgentTabReady);
  ipcMain.on(CONTROL_PANEL_PICK_FOLDER_CHANNEL, onPickFolder);
  ipcMain.on(CONTROL_PANEL_BROWSER_REQUEST_CHANNEL, onBrowserRequest);
  ipcMain.on(CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL, onPreviewRequest);
  ipcMain.on(CONTROL_PANEL_PREVIEW_OPEN_CHANNEL, onPreviewOpen);
  ipcMain.on(CONTROL_PANEL_STATUS_ICON_GET_CHANNEL, onStatusIconGet);
  ipcMain.on(CONTROL_PANEL_STATUS_ICON_SET_CHANNEL, onStatusIconSet);
  ipcMain.on(CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL, onNotificationsGet);
  ipcMain.on(CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL, onNotificationsSet);
  ipcMain.on(CONTROL_PANEL_NOTICES_ALLOW_CHANNEL, onNoticesAllow);
  ipcMain.on(CONTROL_PANEL_BACKGROUND_GET_CHANNEL, onBackgroundGet);
  ipcMain.on(CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL, onOpenAtLoginSet);
  ipcMain.on(OPEN_TARGET_READY_CHANNEL, targets.onReady);
  ipcMain.on(OPEN_TARGET_TAKEN_CHANNEL, targets.onTaken);
  ipcMain.on(CONTROL_PANEL_CLOSE_ANSWER_CHANNEL, closeQuery.onAnswer);
  configureWebSession(options.framePreload);
  configureDevSession(options.framePreload);
  configurePreviewSession();

  const onThemeUpdated = (): void => {
    if (win !== null && !win.isDestroyed()) win.setBackgroundColor(windowBackground(nativeTheme.shouldUseDarkColors));
  };
  nativeTheme.on('updated', onThemeUpdated);

  function persistBounds(): void {
    if (boundsTimer !== null) clearTimeout(boundsTimer);
    boundsTimer = setTimeout(() => {
      boundsTimer = null;
      if (win === null || win.isDestroyed()) return;
      // `getNormalBounds`, not `getBounds`: while maximised or full-screen the
      // latter reports the screen, and restoring that on next launch produces a
      // window the user cannot un-maximise back to a size they chose.
      const { width, height, x, y } = win.getNormalBounds();
      options.onBounds({ width, height, x, y });
    }, BOUNDS_SAVE_DEBOUNCE_MS);
    // Must not keep the process alive during quit.
    boundsTimer.unref();
  }

  function create(): BrowserWindow {
    hiddenByClose = false;
    const bounds = clampBoundsToDisplays(options.bounds(), options.workAreas());
    const created = new BrowserWindow({
      width: bounds.width,
      height: bounds.height,
      // Omitted when unknown so Electron centres the window on the primary
      // display, which is also where a position that no longer lands on any
      // display ends up — see `clampBoundsToDisplays`.
      ...(bounds.x !== null && bounds.y !== null ? { x: bounds.x, y: bounds.y } : {}),
      minWidth: MIN_WIDTH,
      minHeight: MIN_HEIGHT,
      title: APP_NAME,
      ...(options.windowIcon ? { icon: options.windowIcon } : {}),
      // Painted before the SPA's first frame; without it the window opens as a
      // white flash even in dark mode.
      backgroundColor: windowBackground(nativeTheme.shouldUseDarkColors),
      ...windowChromeOptions(process.platform),
      // Shown from `ready-to-show` instead, so the first thing the user sees is
      // rendered content rather than an empty frame.
      show: false,
      webPreferences: {
        preload: options.preload,
        sandbox: true,
        contextIsolation: true,
        nodeIntegration: false,
        spellcheck: false,
        webviewTag: true,
      },
    });

    // Every <webview> gets no preload of its own, no Node, and the session its src earns (an https page, a server on
    // this machine or a stored preview) or its pending agent ticket names, whatever the SPA asked. The web and local
    // sessions' frame preload still runs, sandboxed, in every frame of their pages; an agent tab's session has none.
    // DevTools stay closed to web pages and agent tabs.
    created.webContents.on('will-attach-webview', (event, prefs, params) => {
      delete prefs.preload;
      prefs.nodeIntegration = false;
      prefs.nodeIntegrationInSubFrames = false;
      prefs.contextIsolation = true;
      prefs.sandbox = true;
      prefs.webSecurity = true;
      const plan = attachPlan(
        params,
        (ticket) => {
          const doc = peek.live();
          if (doc === null) return null;
          // The guest is made after this handler, with a higher id than any web contents now.
          const floor = Math.max(0, ...webContents.getAllWebContents().map((contents) => contents.id));
          return agentTabs.takeTicket(ticket, { doc, floor });
        },
        (id) => previews.get(id) !== null,
      );
      if (plan.kind === 'refuse') {
        event.preventDefault();
        return;
      }
      if (plan.kind === 'agent') configureAgentSession(plan.partition, agentMode);
      applyAttachPlan(plan, prefs, params, process.env.MLX_DEVTOOLS === '1');
    });
    // A user tab can attach between an agent tab's `will-attach` and `did-attach`; only the guest in the pending
    // ticket's session is bound to it.
    created.webContents.on('did-attach-webview', (_event, guest) => {
      const partition = agentSessions.get(guest.session);
      if (partition === undefined) {
        guardGuest(guest, created.webContents, created, options.peekSignin);
        return;
      }
      const bound = agentTabs.attach(
        guest.id,
        (pending) => guest.session === session.fromPartition(pending),
        (pending) => startDriver(guest, () => agentMode(pending.partition) ?? 'chat'),
      );
      guardAgentGuest(guest, created.webContents, created, bound, () => agentMode(partition) ?? 'chat');
    });

    // A right click on a web link in our own page; a `<webview>` page has its own menu in `guardGuest`.
    created.webContents.on('context-menu', (_event, params) => {
      const url = params.linkURL;
      const items = linkContextMenu({ linkURL: url, frame: menuFrame(params), browser: defaultBrowserName() });
      if (items.length === 0) return;
      const menu = Menu.buildFromTemplate(
        items.map((item) =>
          item === 'separator'
            ? { type: 'separator' as const }
            : { label: item.label, click: () => runLinkMenu(created.webContents, item.action, url) },
        ),
      );
      menu.popup({ window: created });
    });

    // Peek of each dashboard document says when it listens; an agent tab open waits for that (`peek-link.ts`).
    peek.reset();
    created.webContents.on('did-start-navigation', (details) => {
      if (details.isMainFrame && !details.isSameDocument) {
        peek.leaving();
        if (win === created) closeQuery.cancel();
      }
    });
    created.webContents.on('did-navigate', () => peek.committed());
    created.webContents.on('did-stop-loading', () => peek.stopped());

    created.once('ready-to-show', () => {
      reveal(created);
    });

    // Accessory app: no menu, so no ⌘⌥I. `MLX_DEVTOOLS=1` is the debugging entry.
    if (process.env.MLX_DEVTOOLS === '1') created.webContents.openDevTools({ mode: 'detach' });

    created.on('resize', persistBounds);
    created.on('move', persistBounds);
    const windowChanged = (): void => options.onWindowChange?.();
    created.on('focus', windowChanged);
    created.on('blur', windowChanged);
    created.webContents.on('did-navigate', windowChanged);
    created.webContents.on('did-navigate-in-page', windowChanged);
    created.on('show', () => {
      if (win === created) hiddenByClose = false;
    });
    created.on('restore', () => {
      if (win === created) hiddenByClose = false;
    });
    created.on('hide', () => {
      if (win !== created) return;
      closeQuery.cancel();
      hiddenNotice.onHide();
    });
    created.on('minimize', () => {
      if (win === created) hiddenNotice.onAway();
    });

    created.on('close', (event) => {
      if (win === created) closeQuery.cancel();
      // A menubar app's window closes to the tray (or stays alive in the Dock
      // on macOS). Actually destroying it would throw away a loaded SPA and its
      // MessagePort for something the user meant as "get this off my screen".
      // On Windows/Linux with the status icon disabled, end the app cleanly on
      // an intentional close rather than leaving an unreachable process behind.
      const action = closeWindowAction({
        isQuitting: options.isQuitting(),
        disposed,
        hideOnClose: options.hideOnClose?.() ?? true,
      });
      if (action === 'allow') return;
      if (action === 'hide') {
        event.preventDefault();
        if (win === created) hiddenByClose = true;
        created.hide();
        if (win === created) hiddenNotice.onAway();
        return;
      }
      options.onCloseWithoutTray?.();
    });

    created.on('closed', () => {
      if (win !== created) return;
      closeQuery.cancel();
      win = null;
      hiddenByClose = false;
      // Its documents went with it, the one whose preload has not named itself too: an agent tab open waiting for its
      // `<webview>` ends now.
      peek.closed();
    });

    created.webContents.setWindowOpenHandler(({ url }) => {
      if (classifyNavigation(url) === 'external') void shell.openExternal(url);
      // Never `allow`: a second BrowserWindow would inherit this preload and
      // have no chrome to leave with.
      return { action: 'deny' };
    });

    created.webContents.on('will-navigate', (event, url) => {
      const verdict = classifyNavigation(url);
      if (verdict === 'allow') return;
      event.preventDefault();
      if (verdict === 'external') void shell.openExternal(url);
    });

    created.webContents.on('render-process-gone', (_event, details) => {
      if (win === created) closeQuery.cancel();
      console.error(`[mlx] control panel renderer gone: ${details.reason}`);
      // Destroy rather than leave a blank frame: `show()` then rebuilds it, and
      // the reload also re-runs the port handshake.
      if (!created.isDestroyed()) created.destroy();
    });

    // Neither awaited nor voided. A rejection here is THE packaged-app failure —
    // a blank window with nothing in any log — and under `app://` it is what a
    // missing hashed asset or an uninstalled protocol handler looks like.
    created.loadURL(CONTROL_PANEL_URL).catch((error: unknown) => {
      console.error(`[mlx] control panel window failed to load ${CONTROL_PANEL_URL}:`, error);
    });

    return created;
  }

  function show(): void {
    if (disposed) return;
    if (win === null || win.isDestroyed()) {
      win = create();
      return;
    }
    reveal(win);
  }

  return {
    show,
    open(target: OpenTarget): void {
      if (disposed) return;
      show();
      targets.open(target);
    },
    current(): BrowserWindow | null {
      return win !== null && !win.isDestroyed() ? win : null;
    },
    isHiddenByClose(): boolean {
      return hiddenByClose && win !== null && !win.isDestroyed();
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      ipcMain.removeListener(CONTROL_PANEL_READY_CHANNEL, onReady);
      ipcMain.removeListener(AGENT_TAB_ACTION_CHANNEL, onAgentTabAction);
      ipcMain.removeListener(AGENT_TAB_FOCUS_CHANNEL, onAgentTabFocus);
      ipcMain.removeListener(AGENT_TAB_LOAD_CHANNEL, onAgentTabLoad);
      ipcMain.removeListener(AGENT_TAB_READY_CHANNEL, onAgentTabReady);
      ipcMain.removeListener(CONTROL_PANEL_PICK_FOLDER_CHANNEL, onPickFolder);
      ipcMain.removeListener(CONTROL_PANEL_BROWSER_REQUEST_CHANNEL, onBrowserRequest);
      ipcMain.removeListener(CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL, onPreviewRequest);
      ipcMain.removeListener(CONTROL_PANEL_PREVIEW_OPEN_CHANNEL, onPreviewOpen);
      ipcMain.removeListener(CONTROL_PANEL_STATUS_ICON_GET_CHANNEL, onStatusIconGet);
      ipcMain.removeListener(CONTROL_PANEL_STATUS_ICON_SET_CHANNEL, onStatusIconSet);
      ipcMain.removeListener(CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL, onNotificationsGet);
      ipcMain.removeListener(CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL, onNotificationsSet);
      ipcMain.removeListener(CONTROL_PANEL_NOTICES_ALLOW_CHANNEL, onNoticesAllow);
      ipcMain.removeListener(CONTROL_PANEL_BACKGROUND_GET_CHANNEL, onBackgroundGet);
      ipcMain.removeListener(CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL, onOpenAtLoginSet);
      ipcMain.removeListener(OPEN_TARGET_READY_CHANNEL, targets.onReady);
      ipcMain.removeListener(OPEN_TARGET_TAKEN_CHANNEL, targets.onTaken);
      ipcMain.removeListener(CONTROL_PANEL_CLOSE_ANSWER_CHANNEL, closeQuery.onAnswer);
      closeQuery.cancel();
      nativeTheme.removeListener('updated', onThemeUpdated);
      if (boundsTimer !== null) {
        clearTimeout(boundsTimer);
        boundsTimer = null;
      }
      if (win !== null && !win.isDestroyed()) win.destroy();
      win = null;
      hiddenByClose = false;
    },
    closeOrHide(triggeredByAccelerator: boolean): void {
      if (disposed) return;
      closeQuery.closeOrHide(triggeredByAccelerator);
    },
    agentTabs,
    setExternalRenderer(on: boolean): void {
      const was = external;
      external = on;
      if (!was && on) agentTabs.leaveWindow();
      if (on) targets.drop();
    },
    showsOwnApp: () => !external,
    noticesBlockedChanged(): void {
      if (win === null || win.isDestroyed()) return;
      win.webContents.send(CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL, options.notifications.isBlocked());
    },
    screenGone: () => hiddenNotice.onAway(),
  };
}
