/**
 * The Control Panel window's contract with its renderer: where it may navigate, and the
 * IPC channel names the preload hard-codes.
 *
 * Electron-free so both decisions are testable — `window.ts` holds the
 * `BrowserWindow` and nothing else.
 */

import { createHash } from 'node:crypto';

import {
  isPreviewId,
  type Preview,
  PREVIEW_PARTITION,
  previewIdIn,
  previewIdOf,
  type PreviewStore,
  previewUrl,
} from './preview.js';
import { type NotificationSettings, readNotificationSettings } from './settings.js';

/** The one host `app://` serves the SPA from, so an `app://mlx.evil/` is not us. */
export const APP_SCHEME = 'app:';
export const APP_HOST = 'mlx';

/** What the Control Panel window loads. `BrowserRouter` deep links resolve under it — see `www.ts`. */
export const CONTROL_PANEL_URL = `${APP_SCHEME}//${APP_HOST}/`;

/**
 * MAIN → renderer, carrying one transferred `MessagePort` in `event.ports[0]`
 * and its positive broker generation as the IPC payload.
 *
 * **Duplicated as a string literal in `src/preload/index.cts`, which cannot
 * import it.** A sandboxed preload may `require` only `electron` and a handful
 * of Node builtins; a relative `require` fails at load, and the failure is
 * silent from the page's point of view — the window renders and simply never
 * receives its port. `window-policy.test.ts` reads the preload source and pins
 * both literals so a rename here cannot quietly break it.
 */
export const CONTROL_PANEL_PORT_CHANNEL = 'mlx:control-panel-port';

/**
 * Renderer → MAIN: "I am listening; send me a port."
 *
 * The direction matters. A port can be transferred exactly once, so posting it
 * on `did-finish-load` and hoping the page's listener is already installed is a
 * race with no recovery — a missed port cannot be re-sent, only replaced with a
 * new channel. Letting the renderer ask makes reloads and slow starts ordinary,
 * and lets MAIN answer with a fresh `MessageChannelMain` every time.
 */
export const CONTROL_PANEL_READY_CHANNEL = 'mlx:control-panel-ready';

/**
 * Renderer → MAIN: "let the user choose a folder", with a request id and a {@link FolderPurpose}. MAIN answers on
 * {@link CONTROL_PANEL_FOLDER_CHANNEL}. Duplicated as a literal in the preload, pinned by `window-policy.test.ts`.
 */
export const CONTROL_PANEL_PICK_FOLDER_CHANNEL = 'mlx:control-panel-pick-folder';

/** MAIN → renderer: the request id and the folder the user chose in the native dialog, or `null`. */
export const CONTROL_PANEL_FOLDER_CHANNEL = 'mlx:control-panel-folder';

/** A request id from the page: a string of 1–64 characters, echoed back and nothing else. */
export function isFolderRequestId(value: unknown): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= 64;
}

/** What the folder is for: Work, the model files Locate uses, a folder a Work message attaches, a skill, or one Personal watches. */
export type FolderPurpose = 'work' | 'model' | 'attach' | 'skill' | 'watch';

export function isFolderPurpose(value: unknown): value is FolderPurpose {
  return value === 'work' || value === 'model' || value === 'attach' || value === 'skill' || value === 'watch';
}

/**
 * The folder dialog of each purpose. Every option is fixed here: the page sends only a request id and one of the
 * purpose words, so it can never choose a path, a title, a default folder or dialog flags. The answer is the path the
 * user picked, or `null`. `showHiddenFiles` lets Locate reach `~/.lmstudio` and `~/.cache`.
 */
export const FOLDER_DIALOG_OPTIONS = {
  work: {
    title: 'Choose a folder for Work',
    buttonLabel: 'Choose',
    properties: ['openDirectory', 'createDirectory'],
  },
  model: {
    title: 'Locate model files',
    message: 'Choose the folder that holds the model files.',
    buttonLabel: 'Locate',
    properties: ['openDirectory', 'showHiddenFiles'],
  },
  attach: {
    title: 'Add a folder',
    message: 'Work reads this folder where it is. Nothing is copied.',
    buttonLabel: 'Add',
    properties: ['openDirectory'],
  },
  skill: {
    title: 'Choose a skill folder',
    message: 'Choose a folder with a SKILL.md file, or a folder containing skills.',
    buttonLabel: 'Choose',
    properties: ['openDirectory', 'showHiddenFiles'],
  },
  watch: {
    title: 'Choose a folder to watch',
    message: 'Personal looks at the names, sizes and times of its files.',
    buttonLabel: 'Choose',
    properties: ['openDirectory'],
  },
} as const;

export type FolderDialogOptions = (typeof FOLDER_DIALOG_OPTIONS)[FolderPurpose];

/** What the folder handler needs from Electron: the sender check and the dialog. */
export interface FolderPickerDeps<Sender, Window> {
  /** The window allowed to ask, or null while there is none. */
  window(): { win: Window; contents: Sender } | null;
  showOpenDialog(win: Window, options: FolderDialogOptions): Promise<{ canceled: boolean; filePaths: string[] }>;
}

/**
 * The `ipcMain` handler for {@link CONTROL_PANEL_PICK_FOLDER_CHANNEL}: only our window may ask, one dialog at a time
 * whatever its purpose (a second request while one is open is answered `null`), an unknown purpose opens nothing and
 * is answered `null`, and the reply goes back to the asking sender only.
 */
export function createFolderPicker<Sender extends { send(channel: string, ...args: unknown[]): void }, Window>(
  deps: FolderPickerDeps<Sender, Window>,
): (event: { sender: Sender }, requestId: unknown, purpose: unknown) => void {
  let open = false;
  return (event, requestId, purpose) => {
    const current = deps.window();
    if (current === null || event.sender !== current.contents || !isFolderRequestId(requestId)) return;
    const reply = (path: string | null): void => {
      try {
        event.sender.send(CONTROL_PANEL_FOLDER_CHANNEL, requestId, path);
      } catch {
        // The window went away while the dialog was open.
      }
    };
    if (open || !isFolderPurpose(purpose)) {
      reply(null);
      return;
    }
    open = true;
    deps.showOpenDialog(current.win, FOLDER_DIALOG_OPTIONS[purpose]).then(
      (result) => {
        open = false;
        const path = result.canceled ? undefined : result.filePaths[0];
        reply(typeof path === 'string' && path !== '' ? path : null);
      },
      () => {
        open = false;
        reply(null);
      },
    );
  };
}

/**
 * `allow` — same-origin SPA navigation.
 * `external` — hand to the user's browser; never navigate the shell to it.
 * `block` — refuse, and do not open it anywhere.
 */
export type NavigationVerdict = 'allow' | 'external' | 'block';

/**
 * Decide what may happen to a URL the renderer asks for, whether by navigation
 * or by `window.open`.
 *
 * Default-deny, and the default is what this is for. Navigating the shell window
 * away from `app://mlx/` leaves the user inside a frameless-ish app window on a
 * page with no back button and no address bar, and if the target is remote it is
 * a full renderer running someone else's script against our preload. Links to
 * documentation, model cards and the local server are common and legitimate, so
 * they are opened in the browser rather than refused.
 */
export function classifyNavigation(target: string): NavigationVerdict {
  let url: URL;
  try {
    url = new URL(target);
  } catch {
    return 'block';
  }
  // NOT `url.origin`. `app:` is only a standard scheme inside Chromium; to
  // Node's URL parser — which is what runs in MAIN and in every test here — it
  // is a non-special scheme, and a non-special scheme's origin is the string
  // `"null"`. Comparing origins would therefore refuse every same-origin
  // navigation while quietly accepting `app://mlx.evil/`, whose origin is also
  // `"null"`. Verified on Node 24.
  if (url.protocol === APP_SCHEME && url.host === APP_HOST) return 'allow';
  // `javascript:`, `data:` and `file:` all land here. `javascript:` in
  // particular would otherwise execute in the window's own context.
  if (url.protocol === 'http:' || url.protocol === 'https:' || url.protocol === 'mailto:') return 'external';
  return 'block';
}

/**
 * The session of every `<webview>` the SPA opens. A page signed in there never shares cookies or storage with the
 * app's own session. `persist:` keeps a sign-in across launches.
 */
export const WEB_PARTITION = 'persist:web';

/** The session of a server on this Mac (a dev server): never shares cookies or storage with web pages or the app. */
export const DEV_PARTITION = 'persist:dev';

function isDecimalOctet(part: string): boolean {
  if (part.length === 0 || part.length > 3) return false;
  for (const ch of part) if (ch < '0' || ch > '9') return false;
  return Number(part) <= 255;
}

/**
 * A host on this machine, as `URL.hostname` gives it: `localhost`, `<name>.localhost`, `127.0.0.0/8` written as four
 * decimal octets, `[::1]` (or `::1`, as a certificate check names it). One trailing dot is the same name. Anything
 * else is not: `0.0.0.0`, a LAN address and the `::ffff:` forms included.
 */
export function isLoopbackHost(hostname: string): boolean {
  const host = hostname.toLowerCase();
  if (host === '[::1]' || host === '::1') return true;
  const name = host.endsWith('.') ? host.slice(0, -1) : host;
  if (name === 'localhost') return true;
  if (name.endsWith('.localhost')) {
    const label = name.slice(0, -'.localhost'.length);
    return label !== '' && !label.startsWith('.') && !label.endsWith('.');
  }
  const parts = name.split('.');
  return parts.length === 4 && parts.every(isDecimalOctet) && parts[0] === '127';
}

/** An `http:` or `https:` address on this machine. */
export function isLoopbackUrl(target: string): boolean {
  let url: URL;
  try {
    url = new URL(target);
  } catch {
    return false;
  }
  return (url.protocol === 'http:' || url.protocol === 'https:') && isLoopbackHost(url.hostname);
}

/**
 * The session a `<webview>` attaches to, chosen by its `src` and never by the page's `partition` attribute:
 * `preview://<known id>/` gets the in-memory preview session, a server on this machine (`http:` or `https:`) gets
 * {@link DEV_PARTITION}, any other `https:` page {@link WEB_PARTITION}, anything else is refused (null). Loopback is
 * read first, so `https://localhost` never loads in the web session.
 */
export function webviewPartition(src: string, knownPreview: (id: string) => boolean): string | null {
  const id = previewIdOf(src);
  if (id !== null) return knownPreview(id) ? PREVIEW_PARTITION : null;
  if (isLoopbackUrl(src)) return DEV_PARTITION;
  try {
    return new URL(src).protocol === 'https:' ? WEB_PARTITION : null;
  } catch {
    return null;
  }
}

/**
 * Whether a guest's subframes run the session's frame preload (`nodeIntegrationInSubFrames`; the guest stays
 * sandboxed, so no frame gets Node). Web and local pages only: a preview never signs in, and an agent tab's session
 * has no frame preload.
 */
export function webviewFramePreload(partition: string): boolean {
  return partition === WEB_PARTITION || partition === DEV_PARTITION;
}

/** A guest may open DevTools unless it is a web page or an agent tab; `debug` is `MLX_DEVTOOLS=1`, which opens them for every page. */
export function webviewDevTools(partition: string, debug: boolean): boolean {
  return debug || (partition !== WEB_PARTITION && !isAgentPartition(partition));
}

/**
 * The session of one conversation's agent tab: `agent-` + the first 16 hex of sha256 of the conversation id. In
 * memory (no `persist:`), so a sign-in the user makes during Take over serves no other conversation and no later launch.
 */
export function agentPartition(conv: string): string {
  return `agent-${createHash('sha256').update(conv, 'utf8').digest('hex').slice(0, 16)}`;
}

function isLowerHex(text: string, length: number): boolean {
  if (text.length !== length) return false;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (!((code >= 0x30 && code <= 0x39) || (code >= 0x61 && code <= 0x66))) return false;
  }
  return true;
}

export function isAgentPartition(partition: string): boolean {
  return partition.startsWith('agent-') && isLowerHex(partition.slice('agent-'.length), 16);
}

/** A ticket MAIN mints for one agent tab attach: 32 lower-case hex, used once. */
export function isAgentTicket(value: unknown): value is string {
  return typeof value === 'string' && isLowerHex(value, 32);
}

/** The `partition` attribute an agent `<webview>` carries: `agent:<ticket>`. It names the ticket, never the session. */
export const AGENT_TICKET_PREFIX = 'agent:';

/**
 * What `will-attach-webview` does with a `<webview>`. An agent tab names a pending ticket in its `partition` attribute
 * and starts at `about:blank`; it gets its conversation's session. Any other tab gets the session its `src` earns
 * ({@link webviewPartition}), whatever its attribute says. Both set `prefs.partition`: `params.partition` alone moves
 * nothing.
 */
export type AttachPlan =
  | { kind: 'refuse' }
  | { kind: 'agent'; ticket: string; partition: string }
  | { kind: 'page'; partition: string };

export function attachPlan(
  params: { src?: string; partition?: string },
  ticketPartition: (ticket: string) => string | null,
  knownPreview: (id: string) => boolean,
): AttachPlan {
  const attribute = params.partition ?? '';
  if (attribute.startsWith(AGENT_TICKET_PREFIX)) {
    const ticket = attribute.slice(AGENT_TICKET_PREFIX.length);
    if (!isAgentTicket(ticket) || params.src !== 'about:blank') return { kind: 'refuse' };
    const partition = ticketPartition(ticket);
    return partition === null ? { kind: 'refuse' } : { kind: 'agent', ticket, partition };
  }
  const partition = webviewPartition(params.src ?? '', knownPreview);
  return partition === null ? { kind: 'refuse' } : { kind: 'page', partition };
}

/**
 * What `will-attach-webview` writes for a plan it keeps: the session (prefs and params both), the frame preload in
 * subframes, DevTools, dialogs.
 */
export function applyAttachPlan(
  plan: Exclude<AttachPlan, { kind: 'refuse' }>,
  prefs: { partition?: string; nodeIntegrationInSubFrames?: boolean; devTools?: boolean; disableDialogs?: boolean },
  params: { partition?: string },
  debug: boolean,
): void {
  prefs.partition = plan.partition;
  params.partition = plan.partition;
  prefs.nodeIntegrationInSubFrames = webviewFramePreload(plan.partition);
  prefs.devTools = webviewDevTools(plan.partition, debug);
  if (plan.kind === 'agent') prefs.disableDialogs = true;
}

/** Same list as `chat/web/url-policy.ts`. */
const LOCAL_SUFFIXES = ['.localhost', '.local', '.internal', '.lan', '.home.arpa'];

function isDigits(text: string): boolean {
  if (text === '') return false;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code < 0x30 || code > 0x39) return false;
  }
  return true;
}

/** `new URL` writes every IPv4 spelling as four decimal octets; anything else here is not a public address. */
function isPrivateIpv4(host: string): boolean {
  const parts = host.split('.');
  if (parts.length !== 4 || !parts.every(isDigits)) return true;
  const [a, b] = parts.map(Number) as [number, number, number, number];
  if (a === 0 || a === 10 || a === 127 || a >= 224) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  if (a === 169 && b === 254) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  return a === 192 && b === 168;
}

/** The eight groups of a bracketed IPv6 host as `new URL` writes it (lower case, `::` at most once), or null. */
function ipv6Groups(bracketed: string): number[] | null {
  const inner = bracketed.slice(1, -1);
  const gap = inner.indexOf('::');
  const head = gap === -1 ? inner : inner.slice(0, gap);
  const tail = gap === -1 ? '' : inner.slice(gap + 2);
  const read = (part: string): number[] | null => {
    if (part === '') return [];
    const groups: number[] = [];
    for (const group of part.split(':')) {
      if (group === '' || group.length > 4) return null;
      let value = 0;
      for (const ch of group) {
        const digit = '0123456789abcdef'.indexOf(ch);
        if (digit === -1) return null;
        value = value * 16 + digit;
      }
      groups.push(value);
    }
    return groups;
  };
  const left = read(head);
  const right = read(tail);
  if (left === null || right === null) return null;
  const missing = 8 - left.length - right.length;
  if (gap === -1 ? missing !== 0 : missing < 1) return null;
  return [...left, ...Array.from({ length: missing }, () => 0), ...right];
}

/**
 * An IPv6 host that is not a public address: unspecified, loopback, IPv4-mapped and IPv4-compatible (the first 80
 * bits zero), NAT64 and 6to4 (both carry an IPv4 address the name check cannot see), unique local, link-local and
 * multicast. An unreadable one counts as private.
 */
function isPrivateIpv6(bracketed: string): boolean {
  const g = ipv6Groups(bracketed);
  if (g === null) return true;
  if (g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0) return true;
  if (g[0] === 0x64 && g[1] === 0xff9b) return true;
  if (g[0] === 0x2002) return true;
  const first = g[0]!;
  return (first & 0xfe00) === 0xfc00 || (first & 0xffc0) === 0xfe80 || (first & 0xff00) === 0xff00;
}

/**
 * A host the agent tab never opens: a private or special IP address, a single-label name (`intranet`, `router`) or
 * a name under a local suffix. Loopback is read before this, by {@link isLoopbackHost}.
 */
export function isLocalHost(hostname: string): boolean {
  let host = hostname.toLowerCase();
  if (host.startsWith('[')) return isPrivateIpv6(host);
  if (host.endsWith('.')) host = host.slice(0, -1);
  if (host === '') return true;
  const labels = host.split('.');
  if (labels.includes('')) return true;
  if (isDigits(labels[labels.length - 1]!)) return isPrivateIpv4(host);
  if (labels.length === 1) return true;
  for (const suffix of LOCAL_SUFFIXES) if (host.endsWith(suffix)) return true;
  return false;
}

/** Why an agent tab may not open an address, or `allow`. */
export type AgentNavigation = 'allow' | 'not-https' | 'local' | 'not-web';

/**
 * Where an agent tab may go, whoever asks (the agent, a link, a redirect, a pop-up): Chat opens public `https:` only;
 * Work also opens a server on this machine over `http:` or `https:`. Neither opens a private address or a local name.
 */
export function classifyAgentNavigation(target: string, mode: 'chat' | 'work'): AgentNavigation {
  let url: URL;
  try {
    url = new URL(target);
  } catch {
    return 'not-web';
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return 'not-web';
  if (isLoopbackHost(url.hostname)) return mode === 'work' ? 'allow' : 'local';
  if (url.protocol === 'http:') return 'not-https';
  return isLocalHost(url.hostname) ? 'local' : 'allow';
}

export type AgentPopup = 'load' | 'refused' | 'form';

/**
 * A pop-up of an agent tab (`window.open`, a link or form with a target) loads in the tab itself when the policy allows
 * its address. A form that posts to a new window is refused (`form`): loading its address here would send a GET
 * without the form's body.
 */
export function agentPopup(details: { url: string; postBody?: unknown }, mode: 'chat' | 'work'): AgentPopup {
  if (details.postBody !== undefined && details.postBody !== null) return 'form';
  return classifyAgentNavigation(details.url, mode) === 'allow' ? 'load' : 'refused';
}

/** What the right-click menu of an agent tab asks of its bound tab. */
export interface MenuTab {
  driving(): boolean;
  /** Calls `close` once the agent drives the tab; the function returned stops that. */
  whenDriven(close: () => void): () => void;
}

/**
 * The right-click menu of an agent tab: none while the agent drives it. A run may take the tab while one is open: the
 * menu closes then, and an item picked anyway does nothing. `show` pops up the menu with each item's action passed
 * through `item`, calls `closed` once it closes, and returns how to close it. `tab` is null for a guest no tab bound.
 */
export function agentMenu(
  tab: MenuTab | null,
  show: (item: (run: () => void) => () => void, closed: () => void) => () => void,
): void {
  if (tab?.driving() === true) return;
  let open = true;
  let unwatch: (() => void) | null = null;
  const close = show(
    (run) => () => {
      if (tab?.driving() !== true) run();
    },
    () => {
      open = false;
      unwatch?.();
    },
  );
  if (open) unwatch = tab?.whenDriven(close) ?? null;
}

/**
 * The dev session's certificate check: a server on this machine may use a self-signed certificate (0, accepted);
 * every other host keeps Chromium's own verdict (-3).
 */
export function devCertificateVerdict(hostname: string): 0 | -3 {
  return isLoopbackHost(hostname) ? 0 : -3;
}

/**
 * Where a preview page may take itself: its own `preview://<id>/` stays (a reload, a hash), `https:` and `http:` go to
 * the user's browser, the rest nowhere. `current` is the page's own address.
 */
export function classifyPreviewNavigation(target: string, current: string): NavigationVerdict {
  const id = previewIdIn(target);
  if (id !== null) return id === previewIdIn(current) ? 'allow' : 'block';
  try {
    const protocol = new URL(target).protocol;
    return protocol === 'https:' || protocol === 'http:' ? 'external' : 'block';
  } catch {
    return 'block';
  }
}

/**
 * Where a web page inside a `<webview>` may take itself. `https:` stays in the view; `http:`, `mailto:` and any server
 * on this machine go to the user's browser; every other scheme (`app:`, `file:`, `javascript:`, `data:`) is refused.
 */
export function classifyGuestNavigation(target: string): NavigationVerdict {
  let url: URL;
  try {
    url = new URL(target);
  } catch {
    return 'block';
  }
  if (url.protocol === 'https:') return isLoopbackHost(url.hostname) ? 'external' : 'allow';
  if (url.protocol === 'http:' || url.protocol === 'mailto:') return 'external';
  return 'block';
}

/**
 * Where a page of a server on this machine may take itself: any loopback `http:` or `https:` address stays in the
 * view, any other web address goes to the user's browser, and the rest (`preview:`, `app:`, `file:`, `javascript:`,
 * `data:`) is refused.
 */
export function classifyLocalNavigation(target: string): NavigationVerdict {
  let url: URL;
  try {
    url = new URL(target);
  } catch {
    return 'block';
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return 'block';
  return isLoopbackHost(url.hostname) ? 'allow' : 'external';
}

/**
 * MAIN → renderer: a Peek shortcut pressed while a `<webview>` page has the focus. The page's keys never reach the
 * SPA, so MAIN reads them. Duplicated as a literal in the preload, which posts {@link WEB_COMMAND_MESSAGE}.
 */
export const WEB_COMMAND_CHANNEL = 'mlx:web-command';

/** The window message the SPA listens for. Duplicated in the preload and in `ui/src/lib/web-view.ts`. */
export const WEB_COMMAND_MESSAGE = 'mlx:web-command';

export const WEB_COMMANDS = [
  'back',
  'forward',
  'reload',
  'find',
  'find-next',
  'find-previous',
  'close',
  'address',
  'devtools',
  'toggle-pane',
  'key-menu',
] as const;
export type WebCommand = (typeof WEB_COMMANDS)[number];

/** The fields of Electron's `Input` that {@link webShortcut} reads. */
export interface KeyInput {
  type: string;
  key: string;
  code: string;
  meta: boolean;
  control: boolean;
  alt: boolean;
  shift: boolean;
}

/**
 * The letter a press names, lower case: its key when that is one ASCII letter, else the letter of the physical key.
 * ⌥ on macOS types another character (⌥⌘B is "∫"), as does a non-Latin layout. Other keys keep their key name.
 */
export function pressedLetter(key: string, code: string): string {
  const lower = key.toLowerCase();
  if (lower.length === 1 && lower >= 'a' && lower <= 'z') return lower;
  if (code.length === 4 && code.startsWith('Key')) return code.slice(3).toLowerCase();
  return lower;
}

/**
 * The Peek shortcut a key press in the page is, or null to leave it to the page. Escape stays with the page. Not
 * ⌘← / ⌘→ for back and forward: in a text field they move the caret. Keep in sync with `keyCommand` in
 * `ui/src/lib/web-commands.ts`.
 */
export function webShortcut(input: KeyInput, platform: NodeJS.Platform): WebCommand | null {
  if (input.type !== 'keyDown') return null;
  const key = pressedLetter(input.key, input.code);
  const plain = !input.meta && !input.control && !input.alt;
  if (key === 'f5' && plain && !input.shift) return 'reload';
  if (key === 'f3' && plain) return input.shift ? 'find-previous' : 'find-next';
  const mac = platform === 'darwin';
  const command = mac ? input.meta && !input.control : input.control && !input.meta;
  if (command && input.alt) {
    if (input.shift) return null;
    if (key === 'i') return 'devtools';
    if (key === 'b') return 'toggle-pane';
    if (key === 'l') return 'key-menu';
    return null;
  }
  if (command) {
    if (key === 'g') return input.shift ? 'find-previous' : 'find-next';
    if (input.shift) return null;
    if (key === 'f') return 'find';
    if (key === 'r') return 'reload';
    if (key === 'w') return 'close';
    if (key === 'l') return 'address';
    if (mac && key === '[') return 'back';
    if (mac && key === ']') return 'forward';
    return null;
  }
  if (!mac && input.alt && !input.meta && !input.control && !input.shift) {
    if (key === 'arrowleft') return 'back';
    if (key === 'arrowright') return 'forward';
  }
  return null;
}

export type WebMenuAction =
  | 'open-link'
  | 'copy-link'
  | 'copy-image'
  | 'copy-image-address'
  | 'undo'
  | 'redo'
  | 'cut'
  | 'copy'
  | 'paste'
  | 'select-all'
  | 'back'
  | 'forward'
  | 'reload'
  | 'open-page'
  | 'copy-page'
  | 'inspect';

export type WebMenuItem = { action: WebMenuAction; label: string; enabled: boolean } | 'separator';

/**
 * What a guest shows, read from its session: a web page, a server on this machine, a code-block preview, which has
 * no history and no page link (its `preview://` address means nothing outside the app), or an agent tab, which never
 * hands an address to the user's browser.
 */
export type GuestKind = 'web' | 'local' | 'preview' | 'agent';

/** The fields of Electron's `ContextMenuParams` that {@link webContextMenu} reads, plus the page's history. */
export interface WebMenuInput {
  linkURL: string;
  srcURL: string;
  mediaType: string;
  isEditable: boolean;
  selectionText: string;
  editFlags: {
    canUndo: boolean;
    canRedo: boolean;
    canCut: boolean;
    canCopy: boolean;
    canPaste: boolean;
    canSelectAll: boolean;
  };
  canGoBack: boolean;
  canGoForward: boolean;
  /** `MLX_DEVTOOLS=1`: Inspect on web pages too. */
  devtools: boolean;
  kind: GuestKind;
}

/** The right-click menu of a `<webview>` page, which Electron does not draw by itself. Inspect on local and preview pages. */
export function webContextMenu(input: WebMenuInput): WebMenuItem[] {
  const items: WebMenuItem[] = [];
  const group = (next: WebMenuItem[]): void => {
    if (next.length === 0) return;
    if (items.length > 0) items.push('separator');
    items.push(...next);
  };
  const item = (action: WebMenuAction, label: string, enabled = true): WebMenuItem => ({ action, label, enabled });
  const link = classifyGuestNavigation(input.linkURL);
  if (link === 'allow' || link === 'external') {
    group(
      input.kind === 'agent'
        ? [item('copy-link', 'Copy link')]
        : [item('open-link', 'Open link in browser'), item('copy-link', 'Copy link')],
    );
  }
  if (input.mediaType === 'image' && input.srcURL !== '') {
    group([item('copy-image', 'Copy image'), item('copy-image-address', 'Copy image address')]);
  }
  const edit = input.editFlags;
  if (input.isEditable) {
    group([
      item('undo', 'Undo', edit.canUndo),
      item('redo', 'Redo', edit.canRedo),
      'separator',
      item('cut', 'Cut', edit.canCut),
      item('copy', 'Copy', edit.canCopy),
      item('paste', 'Paste', edit.canPaste),
      item('select-all', 'Select all', edit.canSelectAll),
    ]);
  } else if (input.selectionText.trim() !== '') {
    group([item('copy', 'Copy', edit.canCopy)]);
  }
  if (input.kind === 'preview') {
    group([item('reload', 'Reload')]);
    group([item('open-page', 'Open page in browser')]);
  } else {
    group([
      item('back', 'Back', input.canGoBack),
      item('forward', 'Forward', input.canGoForward),
      item('reload', 'Reload'),
    ]);
    group(
      input.kind === 'agent'
        ? [item('copy-page', 'Copy page link')]
        : [item('open-page', 'Open page in browser'), item('copy-page', 'Copy page link')],
    );
  }
  if ((input.kind !== 'web' && input.kind !== 'agent') || input.devtools) group([item('inspect', 'Inspect')]);
  return items;
}

/**
 * MAIN → renderer: the link the user chose Peek for in the link menu, `https:` or a server on this machine. The preload
 * posts it as {@link WEB_PEEK_MESSAGE}. Both duplicated as literals in the preload and in `ui/src/lib/web-commands.ts`.
 */
export const WEB_PEEK_CHANNEL = 'mlx:web-peek';
export const WEB_PEEK_MESSAGE = 'mlx:web-peek';

/** What a click on a system notification opens in the Control Panel. */
export type OpenTarget =
  | { kind: 'conversation'; id: string; mode: 'chat' | 'work' }
  | { kind: 'images' }
  | { kind: 'models' }
  /** The page of Personal, at the card of `message` when there is one. */
  | { kind: 'personal'; message?: string };

/**
 * MAIN → renderer: an {@link OpenTarget}. The preload checks it and posts `{ type: OPEN_TARGET_MESSAGE, target }`.
 * Renderer → MAIN, with no arguments: {@link OPEN_TARGET_READY_CHANNEL} once the page listens, and
 * {@link OPEN_TARGET_TAKEN_CHANNEL} once it took a target. Duplicated as literals in the preload and in
 * `ui/src/lib/open-target.ts`.
 */
export const OPEN_TARGET_CHANNEL = 'mlx:open-target';
export const OPEN_TARGET_MESSAGE = 'mlx:open-target';
export const OPEN_TARGET_READY_CHANNEL = 'mlx:open-target-ready';
export const OPEN_TARGET_READY_MESSAGE = 'mlx:open-target-ready';
export const OPEN_TARGET_TAKEN_CHANNEL = 'mlx:open-target-taken';
export const OPEN_TARGET_TAKEN_MESSAGE = 'mlx:open-target-taken';

export interface TargetLink<Sender> {
  open(target: OpenTarget): void;
  /** The `ipcMain` listener for {@link OPEN_TARGET_READY_CHANNEL}. */
  onReady: (event: { sender: Sender }) => void;
  /** The `ipcMain` listener for {@link OPEN_TARGET_TAKEN_CHANNEL}. */
  onTaken: (event: { sender: Sender }) => void;
  /** The window goes to another computer: nothing waits for the page any more. */
  drop(): void;
}

/**
 * Hands the page an {@link OpenTarget}. A message to a page that does not listen yet (a new window, a reload) is lost,
 * so the target is kept until the page says it took it, and goes again when a page says it listens.
 */
export function createTargetLink<Sender extends { send(channel: string, ...args: unknown[]): void }>(deps: {
  /** Our window's `webContents`, or null while there is none. */
  contents(): Sender | null;
}): TargetLink<Sender> {
  let held: OpenTarget | null = null;

  function send(): void {
    if (held === null) return;
    try {
      deps.contents()?.send(OPEN_TARGET_CHANNEL, held);
    } catch {
      // The window went away; the next page gets it.
    }
  }

  return {
    open(target) {
      held = target;
      send();
    },
    onReady(event) {
      if (event.sender === deps.contents()) send();
    },
    onTaken(event) {
      if (event.sender === deps.contents()) held = null;
    },
    drop() {
      held = null;
    },
  };
}

/**
 * MAIN → renderer, with no arguments: nobody can see the page any more, though it stays alive and keeps recording. The
 * preload posts `{ type: WINDOW_HIDDEN_MESSAGE }`. Duplicated as literals in the preload and in
 * `ui/src/lib/window-hidden.ts`.
 */
export const WINDOW_HIDDEN_CHANNEL = 'mlx:window-hidden';
export const WINDOW_HIDDEN_MESSAGE = 'mlx:window-hidden';

export interface HiddenNoticeDeps<Sender> {
  /** Our window's `webContents`, or null while there is none. */
  contents(): Sender | null;
  platform: NodeJS.Platform;
}

export interface HiddenNotice {
  /** The window closed to the tray or was minimized, macOS hid the whole app (Command-H), or the screen locked. */
  onAway(): void;
  /** The window's `hide` event. */
  onHide(): void;
}

/** Tells the page when its window is hidden or minimized. */
export function createHiddenNotice<Sender extends { send(channel: string, ...args: unknown[]): void }>(
  deps: HiddenNoticeDeps<Sender>,
): HiddenNotice {
  const onAway = (): void => {
    try {
      deps.contents()?.send(WINDOW_HIDDEN_CHANNEL);
    } catch {
      // The window went away.
    }
  };
  return {
    onAway,
    onHide() {
      // On macOS this event says that another window covers ours, where the user may read while they talk; and it
      // does not come again when the app hides after that.
      if (deps.platform !== 'darwin') onAway();
    },
  };
}

/**
 * MAIN → renderer: one agent tab message (`agent-tabs/tabs.ts` `AgentTabMessage`). The preload checks its shape and
 * posts `{ type: AGENT_TAB_MESSAGE, event }`. Renderer → MAIN: `(ticket, action)` on {@link AGENT_TAB_ACTION_CHANNEL}
 * and `(ticket, id, ok)` on {@link AGENT_TAB_FOCUS_CHANNEL}. Duplicated as literals in the preload.
 */
export const AGENT_TAB_CHANNEL = 'mlx:agent-tab';
export const AGENT_TAB_MESSAGE = 'mlx:agent-tab';
export const AGENT_TAB_ACTION_CHANNEL = 'mlx:agent-tab-action';
export const AGENT_TAB_FOCUS_CHANNEL = 'mlx:agent-tab-focus';
/** The page's window messages the preload turns into {@link AGENT_TAB_ACTION_CHANNEL} and {@link AGENT_TAB_FOCUS_CHANNEL}. */
export const AGENT_TAB_ACTION_MESSAGE = 'mlx:agent-tab-action';
export const AGENT_TAB_FOCUS_MESSAGE = 'mlx:agent-tab-focus';
/**
 * Renderer → MAIN: `(load)` on {@link AGENT_TAB_LOAD_CHANNEL} when the preload of a dashboard document starts, and on
 * {@link AGENT_TAB_READY_CHANNEL} once Peek of that document listens (the page posts {@link AGENT_TAB_READY_MESSAGE}).
 * `load` is 32 lower-case hex the preload mints for its document. MAIN holds an agent tab `open` until then.
 */
export const AGENT_TAB_LOAD_CHANNEL = 'mlx:agent-tab-load';
export const AGENT_TAB_READY_CHANNEL = 'mlx:agent-tab-ready';
export const AGENT_TAB_READY_MESSAGE = 'mlx:agent-tab-ready';

/** A focus request id MAIN minted: 1-64 characters. */
export function isFocusId(value: unknown): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= 64;
}

/**
 * Renderer → MAIN: "which browser opens links", with a request id. MAIN answers on
 * {@link CONTROL_PANEL_BROWSER_CHANNEL} with the request id, the browser's short name and its icon as a PNG data URL
 * (or null). Duplicated as literals in the preload, pinned by `window-policy.test.ts`.
 */
export const CONTROL_PANEL_BROWSER_REQUEST_CHANNEL = 'mlx:control-panel-browser-request';
export const CONTROL_PANEL_BROWSER_CHANNEL = 'mlx:control-panel-browser';

/** The page's browser request and its answer, as window messages. Keep in sync with `ui/src/lib/web-commands.ts`. */
export const BROWSER_REQUEST_MESSAGE = 'mlx:browser-request';
export const BROWSER_MESSAGE = 'mlx:browser';

/** What the page shows for the user's default browser. */
export interface BrowserInfo {
  name: string;
  /** A PNG data URL, or null. */
  icon: string | null;
}

/** The name when the default browser is unknown, or its own name is too long to show on a button. */
export const BROWSER_FALLBACK_NAME = 'Browser';

/** An unknown browser keeps its own name up to this many characters. */
const SHORT_NAME_MAX = 10;

/** A word in the default browser's name, and the short name of its family. Linux ids split into the same words. */
const BROWSER_FAMILIES: ReadonlyArray<readonly [word: string, name: string]> = [
  ['firefox', 'Firefox'],
  ['chrome', 'Chrome'],
  ['edge', 'Edge'],
  ['brave', 'Brave'],
  ['safari', 'Safari'],
  ['arc', 'Arc'],
  ['chromium', 'Chromium'],
  ['opera', 'Opera'],
  ['vivaldi', 'Vivaldi'],
  ['zen', 'Zen'],
  ['orion', 'Orion'],
  ['dia', 'Dia'],
];

function withoutSuffix(text: string, suffix: string): string {
  return text.toLowerCase().endsWith(suffix) ? text.slice(0, text.length - suffix.length) : text;
}

/** The lower-case words of a name, split at spaces, dots, dashes and underscores. */
function nameWords(text: string): string[] {
  const words: string[] = [];
  let word = '';
  for (const ch of text.toLowerCase()) {
    if (ch === ' ' || ch === '\t' || ch === '.' || ch === '-' || ch === '_') {
      if (word !== '') words.push(word);
      word = '';
    } else {
      word += ch;
    }
  }
  if (word !== '') words.push(word);
  return words;
}

/**
 * The short name of the default browser, from the name the OS gives: `Firefox Developer Edition.app` on macOS,
 * `Google Chrome` on Windows, `google-chrome.desktop` on Linux. A known family reads as its short name; an unknown
 * browser keeps a name of up to {@link SHORT_NAME_MAX} characters, else it is {@link BROWSER_FALLBACK_NAME}.
 */
export function browserShortName(raw: string): string {
  const name = withoutSuffix(withoutSuffix(raw.trim(), '.desktop'), '.app').trim();
  const words = nameWords(name);
  for (const [word, short] of BROWSER_FAMILIES) if (words.includes(word)) return short;
  return name !== '' && name.length <= SHORT_NAME_MAX ? name : BROWSER_FALLBACK_NAME;
}

/** What the browser handler needs from Electron: the window allowed to ask, and the lookup. */
export interface BrowserAnswerDeps<Sender> {
  /** Our window's `webContents`, or null while there is none. */
  contents(): Sender | null;
  lookup(): Promise<BrowserInfo>;
}

/**
 * The `ipcMain` handler for {@link CONTROL_PANEL_BROWSER_REQUEST_CHANNEL}: only our window may ask, and the answer goes
 * back to it alone. A failed lookup answers {@link BROWSER_FALLBACK_NAME} with no icon.
 */
export function createBrowserAnswer<Sender extends { send(channel: string, ...args: unknown[]): void }>(
  deps: BrowserAnswerDeps<Sender>,
): (event: { sender: Sender }, requestId: unknown) => void {
  return (event, requestId) => {
    const contents = deps.contents();
    if (contents === null || event.sender !== contents || !isFolderRequestId(requestId)) return;
    const reply = (info: BrowserInfo): void => {
      try {
        event.sender.send(CONTROL_PANEL_BROWSER_CHANNEL, requestId, info.name, info.icon);
      } catch {
        // The window went away during the lookup.
      }
    };
    deps.lookup().then(reply, () => reply({ name: BROWSER_FALLBACK_NAME, icon: null }));
  };
}

/**
 * Renderer → MAIN: "preview this code block", with a request id, `html` or `svg`, and the code. MAIN answers on
 * {@link CONTROL_PANEL_PREVIEW_CHANNEL} with the request id and the `preview://<id>/` address, or null when it refused
 * the code. And renderer → MAIN on {@link CONTROL_PANEL_PREVIEW_OPEN_CHANNEL}: "open this preview in the browser",
 * with the preview id alone. Duplicated as literals in the preload, pinned by `window-policy.test.ts`.
 */
export const CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL = 'mlx:control-panel-preview-request';
export const CONTROL_PANEL_PREVIEW_CHANNEL = 'mlx:control-panel-preview';
export const CONTROL_PANEL_PREVIEW_OPEN_CHANNEL = 'mlx:control-panel-preview-open';

/**
 * The page's preview request, its answer and its open request, as window messages. Keep in sync with
 * `ui/src/lib/preview.ts`.
 */
export const PREVIEW_REQUEST_MESSAGE = 'mlx:preview-request';
export const PREVIEW_MESSAGE = 'mlx:preview';
export const PREVIEW_OPEN_MESSAGE = 'mlx:preview-open';

/** What the preview handlers need: the window allowed to ask, and the store. */
export interface PreviewDeps<Sender> {
  /** Our window's `webContents`, or null while there is none. */
  contents(): Sender | null;
  store: PreviewStore;
}

/**
 * The `ipcMain` handler for {@link CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL}: only our window may ask, and the answer goes
 * back to it alone.
 */
export function createPreviewAnswer<Sender extends { send(channel: string, ...args: unknown[]): void }>(
  deps: PreviewDeps<Sender>,
): (event: { sender: Sender }, requestId: unknown, kind: unknown, code: unknown) => void {
  return (event, requestId, kind, code) => {
    const contents = deps.contents();
    if (contents === null || event.sender !== contents || !isFolderRequestId(requestId)) return;
    const id = deps.store.put(kind, code);
    try {
      event.sender.send(CONTROL_PANEL_PREVIEW_CHANNEL, requestId, id === null ? null : previewUrl(id));
    } catch {
      // The window went away.
    }
  };
}

/**
 * The `ipcMain` handler for {@link CONTROL_PANEL_PREVIEW_OPEN_CHANNEL}: only our window may ask, and only a preview the
 * store still holds is opened. The page names the id and nothing else.
 */
export function createPreviewOpener<Sender>(
  deps: PreviewDeps<Sender> & { open(id: string, preview: Preview): void },
): (event: { sender: Sender }, previewId: unknown) => void {
  return (event, previewId) => {
    const contents = deps.contents();
    if (contents === null || event.sender !== contents || !isPreviewId(previewId)) return;
    const preview = deps.store.get(previewId);
    if (preview !== null) deps.open(previewId, preview);
  };
}

/**
 * Renderer → MAIN: read or change whether the desktop status icon (menu bar / tray icon) is shown. MAIN answers on
 * {@link CONTROL_PANEL_STATUS_ICON_CHANNEL} with `(requestId, show)`. Duplicated as literals in the preload, pinned by
 * `window-policy.test.ts`.
 */
export const CONTROL_PANEL_STATUS_ICON_GET_CHANNEL = 'mlx:control-panel-status-icon-get';
export const CONTROL_PANEL_STATUS_ICON_SET_CHANNEL = 'mlx:control-panel-status-icon-set';
export const CONTROL_PANEL_STATUS_ICON_CHANNEL = 'mlx:control-panel-status-icon';

/**
 * The page's status icon get/set requests and MAIN's answer, as window messages. Keep in sync with
 * `ui/src/lib/status-icon.ts`.
 */
export const STATUS_ICON_GET_MESSAGE = 'mlx:status-icon-get';
export const STATUS_ICON_SET_MESSAGE = 'mlx:status-icon-set';
export const STATUS_ICON_MESSAGE = 'mlx:status-icon';

/** What the status icon handlers need from MAIN: the window allowed to ask, and the persisted setting. */
export interface StatusIconDeps<Sender> {
  /** Our window's `webContents`, or null while there is none. */
  contents(): Sender | null;
  get(): boolean;
  set(show: boolean): void;
}

/**
 * The `ipcMain` handler for {@link CONTROL_PANEL_STATUS_ICON_GET_CHANNEL}: only our window may ask, and the answer
 * goes back to it alone.
 */
export function createStatusIconGet<Sender extends { send(channel: string, ...args: unknown[]): void }>(
  deps: StatusIconDeps<Sender>,
): (event: { sender: Sender }, requestId: unknown) => void {
  return (event, requestId) => {
    const contents = deps.contents();
    if (contents === null || event.sender !== contents || !isFolderRequestId(requestId)) return;
    try {
      event.sender.send(CONTROL_PANEL_STATUS_ICON_CHANNEL, requestId, deps.get());
    } catch {
      // The window went away.
    }
  };
}

/**
 * The `ipcMain` handler for {@link CONTROL_PANEL_STATUS_ICON_SET_CHANNEL}: only our window may ask, `show` must be a
 * boolean, and the answer carries the resulting state from `deps.get()`.
 */
export function createStatusIconSet<Sender extends { send(channel: string, ...args: unknown[]): void }>(
  deps: StatusIconDeps<Sender>,
): (event: { sender: Sender }, requestId: unknown, show: unknown) => void {
  return (event, requestId, show) => {
    const contents = deps.contents();
    if (contents === null || event.sender !== contents || !isFolderRequestId(requestId) || typeof show !== 'boolean') {
      return;
    }
    deps.set(show);
    try {
      event.sender.send(CONTROL_PANEL_STATUS_ICON_CHANNEL, requestId, deps.get());
    } catch {
      // The window went away.
    }
  };
}

/**
 * Renderer → MAIN: read or change this computer's notification settings. MAIN answers on
 * {@link CONTROL_PANEL_NOTIFICATIONS_CHANNEL} with `(requestId, settings)`. Duplicated as literals in the preload,
 * pinned by `window-policy.test.ts`.
 */
export const CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL = 'mlx:control-panel-notifications-get';
export const CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL = 'mlx:control-panel-notifications-set';
export const CONTROL_PANEL_NOTIFICATIONS_CHANNEL = 'mlx:control-panel-notifications';

/**
 * MAIN → renderer: whether the system refuses the notifications of Portato (a boolean), with each answer to
 * {@link CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL} and at each change. Renderer → MAIN: open the page of the system's
 * settings where the person allows them. Duplicated as literals in the preload, pinned by `window-policy.test.ts`.
 */
export const CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL = 'mlx:control-panel-notices-blocked';
export const CONTROL_PANEL_NOTICES_ALLOW_CHANNEL = 'mlx:control-panel-notices-allow';

/**
 * The page's notification settings get/set requests and MAIN's answer, as window messages. Keep in sync with
 * `ui/src/lib/notification-settings.ts`.
 */
export const NOTIFICATIONS_GET_MESSAGE = 'mlx:notifications-get';
export const NOTIFICATIONS_SET_MESSAGE = 'mlx:notifications-set';
export const NOTIFICATIONS_MESSAGE = 'mlx:notifications';

/** The same two as window messages: `{type: NOTICES_BLOCKED_MESSAGE, blocked}` and `{type: NOTICES_ALLOW_MESSAGE}`. */
export const NOTICES_BLOCKED_MESSAGE = 'mlx:notices-blocked';
export const NOTICES_ALLOW_MESSAGE = 'mlx:notices-allow';

/** What the notification settings handlers need from MAIN: the window allowed to ask, and the persisted settings. */
export interface NotificationsDeps<Sender> {
  /** Our window's `webContents`, or null while there is none. */
  contents(): Sender | null;
  get(): NotificationSettings;
  set(next: NotificationSettings): void;
  /** The system refuses the notifications of Portato, whatever the settings say. */
  isBlocked(): boolean;
  /** Open the system's own settings for them. */
  openSystemSettings(): void;
}

/**
 * The `ipcMain` handler for {@link CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL}: only our window may ask, and the answer
 * goes back to it alone.
 */
export function createNotificationsGet<Sender extends { send(channel: string, ...args: unknown[]): void }>(
  deps: NotificationsDeps<Sender>,
): (event: { sender: Sender }, requestId: unknown) => void {
  return (event, requestId) => {
    const contents = deps.contents();
    if (contents === null || event.sender !== contents || !isFolderRequestId(requestId)) return;
    try {
      event.sender.send(CONTROL_PANEL_NOTIFICATIONS_CHANNEL, requestId, deps.get());
      event.sender.send(CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL, deps.isBlocked());
    } catch {
      // The window went away.
    }
  };
}

/** The `ipcMain` handler for {@link CONTROL_PANEL_NOTICES_ALLOW_CHANNEL}: only our window may ask. */
export function createNoticesAllow<Sender extends { send(channel: string, ...args: unknown[]): void }>(
  deps: NotificationsDeps<Sender>,
): (event: { sender: Sender }) => void {
  return (event) => {
    const contents = deps.contents();
    if (contents !== null && event.sender === contents) deps.openSystemSettings();
  };
}

/**
 * The `ipcMain` handler for {@link CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL}: only our window may ask, every field is
 * checked, and the answer carries the resulting settings from `deps.get()`.
 */
export function createNotificationsSet<Sender extends { send(channel: string, ...args: unknown[]): void }>(
  deps: NotificationsDeps<Sender>,
): (event: { sender: Sender }, requestId: unknown, value: unknown) => void {
  return (event, requestId, value) => {
    const contents = deps.contents();
    if (contents === null || event.sender !== contents || !isFolderRequestId(requestId)) return;
    const next = readNotificationSettings(value);
    if (next === null) return;
    deps.set(next);
    try {
      event.sender.send(CONTROL_PANEL_NOTIFICATIONS_CHANNEL, requestId, deps.get());
    } catch {
      // The window went away.
    }
  };
}

/**
 * Renderer → MAIN: how Portato goes on without its window, and whether it opens at login. MAIN answers on
 * {@link CONTROL_PANEL_BACKGROUND_CHANNEL} with `(requestId, background)`. Duplicated as literals in the preload, pinned
 * by `window-policy.test.ts`.
 */
export const CONTROL_PANEL_BACKGROUND_GET_CHANNEL = 'mlx:control-panel-background-get';
export const CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL = 'mlx:control-panel-open-at-login-set';
export const CONTROL_PANEL_BACKGROUND_CHANNEL = 'mlx:control-panel-background';

/**
 * The page's requests and MAIN's answer to both, as window messages: `{type: BACKGROUND_GET_MESSAGE, requestId}`,
 * `{type: OPEN_AT_LOGIN_SET_MESSAGE, requestId, on}` and `{type: BACKGROUND_MESSAGE, requestId, background}`.
 */
export const BACKGROUND_GET_MESSAGE = 'mlx:background-get';
export const OPEN_AT_LOGIN_SET_MESSAGE = 'mlx:open-at-login-set';
export const BACKGROUND_MESSAGE = 'mlx:background';

/** What the page needs to say about Portato without its window. */
export interface BackgroundState {
  /** Null where Portato cannot do it: Linux, the Microsoft Store and a build that is not installed. */
  openAtLogin: OpenAtLogin | null;
  /** Closing the window quits the app, and Personal with it: Windows and Linux without the status icon. */
  closingQuits: boolean;
}

export interface OpenAtLogin {
  on: boolean;
  /** The system waits for the person's yes in its own settings. */
  needsApproval: boolean;
}

export interface BackgroundDeps<Sender> {
  /** Our window's `webContents`, or null while there is none. */
  contents(): Sender | null;
  get(): BackgroundState;
  setOpenAtLogin(on: boolean): void;
}

type BackgroundSender = { send(channel: string, ...args: unknown[]): void };

/** The `ipcMain` handler for {@link CONTROL_PANEL_BACKGROUND_GET_CHANNEL}: only our window may ask. */
export function createBackgroundGet<Sender extends BackgroundSender>(
  deps: BackgroundDeps<Sender>,
): (event: { sender: Sender }, requestId: unknown) => void {
  return (event, requestId) => {
    const contents = deps.contents();
    if (contents === null || event.sender !== contents || !isFolderRequestId(requestId)) return;
    try {
      event.sender.send(CONTROL_PANEL_BACKGROUND_CHANNEL, requestId, deps.get());
    } catch {
      // The window went away.
    }
  };
}

/**
 * The `ipcMain` handler for {@link CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL}: only our window may ask, and the answer
 * carries what the system says afterwards.
 */
export function createOpenAtLoginSet<Sender extends BackgroundSender>(
  deps: BackgroundDeps<Sender>,
): (event: { sender: Sender }, requestId: unknown, on: unknown) => void {
  const answer = createBackgroundGet(deps);
  return (event, requestId, on) => {
    const contents = deps.contents();
    if (contents === null || event.sender !== contents || !isFolderRequestId(requestId)) return;
    if (typeof on !== 'boolean') return;
    deps.setOpenAtLogin(on);
    answer(event, requestId);
  };
}

export type LinkMenuAction = 'peek' | 'open-link' | 'copy-link';

export type LinkMenuItem = { action: LinkMenuAction; label: string } | 'separator';

/** The fields of Electron's `ContextMenuParams` that {@link linkContextMenu} reads, plus the browser's short name. */
export interface LinkMenuInput {
  linkURL: string;
  /** The frame the menu is for, or null when it is gone. `top`: it has no parent frame. */
  frame: { top: boolean; url: string } | null;
  browser: string;
}

/**
 * The right-click menu of a link in the Control Panel's own page: Peek (`https:` and servers on this machine), open in
 * the browser, copy. Empty, so no menu shows, for anything else: a non-web link, no link, or a frame that is not our
 * page's top frame.
 */
export function linkContextMenu(input: LinkMenuInput): LinkMenuItem[] {
  if (input.frame === null || !input.frame.top || classifyNavigation(input.frame.url) !== 'allow') return [];
  let url: URL;
  try {
    url = new URL(input.linkURL);
  } catch {
    return [];
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') return [];
  const items: LinkMenuItem[] = [];
  if (url.protocol === 'https:' || isLoopbackHost(url.hostname)) items.push({ action: 'peek', label: 'Peek' });
  items.push({ action: 'open-link', label: `Open in ${input.browser}` }, 'separator', {
    action: 'copy-link',
    label: 'Copy Link',
  });
  return items;
}

/** Painted before the SPA's first frame; equals Arc `--background` in each scheme and the boot screen in `ui/index.html`. */
export const WINDOW_BACKGROUND = { light: '#ffffff', dark: '#141414' } as const;

export function windowBackground(dark: boolean): string {
  return dark ? WINDOW_BACKGROUND.dark : WINDOW_BACKGROUND.light;
}

/** Centres the 12 px traffic lights in the SPA's 40 px title bar. */
export const TRAFFIC_LIGHT_POSITION = { x: 14, y: 14 } as const;

export type WindowChromeOptions =
  | { titleBarStyle: 'hiddenInset'; trafficLightPosition: typeof TRAFFIC_LIGHT_POSITION }
  | { autoHideMenuBar: true };

/**
 * Platform-specific window frame options. macOS integrates traffic lights into
 * the SPA's 40 px title bar; Windows and Linux keep the native title bar and
 * window controls while auto-hiding the menu bar.
 */
export function windowChromeOptions(platform: NodeJS.Platform): WindowChromeOptions {
  if (platform === 'darwin') {
    return { titleBarStyle: 'hiddenInset', trafficLightPosition: TRAFFIC_LIGHT_POSITION };
  }
  return { autoHideMenuBar: true };
}

export type WindowCloseAction = 'allow' | 'hide' | 'quit';

/**
 * What the Control Panel's `close` handler should do:
 * - `'allow'`: already quitting or disposed; let Electron close the window.
 * - `'hide'`: keep the live SPA and hide the window (macOS, or Windows/Linux with tray enabled).
 * - `'quit'`: intentional close on Windows/Linux with the status icon disabled; end the app cleanly
 *   (unlike `render-process-gone` destroying the window, which must not shut down active inference).
 */
export function closeWindowAction(state: {
  isQuitting: boolean;
  disposed: boolean;
  hideOnClose: boolean;
}): WindowCloseAction {
  if (state.isQuitting || state.disposed) return 'allow';
  return state.hideOnClose ? 'hide' : 'quit';
}

/**
 * MAIN → renderer: "does the shown Peek pane currently hold focus?", with a request id.
 * The preload answers on {@link CONTROL_PANEL_CLOSE_ANSWER_CHANNEL} with `(requestId, inPeek)`.
 * Duplicated as literals in the preload, pinned by `window-policy.test.ts`.
 */
export const CONTROL_PANEL_CLOSE_QUERY_CHANNEL = 'mlx:close-query';
export const CONTROL_PANEL_CLOSE_ANSWER_CHANNEL = 'mlx:close-answer';

/** How long MAIN waits for the preload's close-query reply before closing the window anyway. */
export const CLOSE_QUERY_TIMEOUT_MS = 150;

/** What the close-query controller needs from Electron: the live window, how to close it, and a timer. */
export interface CloseQueryDeps<Sender, Window> {
  /** The Control Panel window and its `webContents`, or null while there is none. */
  window(): { win: Window; contents: Sender } | null;
  /** Close the window (fires Electron's `close` handler -> hide or quit). */
  closeWindow(win: Window): void;
  /** Schedule the fallback timer; returns a cancel function. */
  schedule?: (fn: () => void, ms: number) => () => void;
  /** Fallback delay in ms; defaults to {@link CLOSE_QUERY_TIMEOUT_MS}. */
  timeoutMs?: number;
}

export interface CloseQueryController<Sender> {
  /** Handle `File -> Close Window` or its `CmdOrCtrl+W` accelerator. */
  closeOrHide: (triggeredByAccelerator: boolean) => void;
  /** The `ipcMain` listener for {@link CONTROL_PANEL_CLOSE_ANSWER_CHANNEL}. */
  onAnswer: (event: { sender: Sender }, requestId: unknown, tabId: unknown) => void;
  /** Drop any in-flight query (navigation, window close/hide/destroy, or dispose). */
  cancel: () => void;
}

function defaultSchedule(fn: () => void, ms: number): () => void {
  const timer = setTimeout(fn, ms);
  timer.unref?.();
  return () => clearTimeout(timer);
}

/**
 * Routes `File -> Close Window` (`CmdOrCtrl+W`) between Peek and the Control Panel window:
 * - A menu click (`!triggeredByAccelerator`) closes/hides the window at once.
 * - An accelerator press asks the preload whether focus sits inside a shown Peek pane.
 *   If yes, MAIN sends `'close'` on {@link WEB_COMMAND_CHANNEL} to close only the active Peek tab;
 *   if no, or if the preload does not reply within {@link CLOSE_QUERY_TIMEOUT_MS}, MAIN closes the window.
 * - Any navigation, close, hide, or dispose cancels the pending query so a stale timer never double-closes.
 */
export function createCloseQuery<Sender extends { send(channel: string, ...args: unknown[]): void }, Window>(
  deps: CloseQueryDeps<Sender, Window>,
): CloseQueryController<Sender> {
  const schedule = deps.schedule ?? defaultSchedule;
  const timeoutMs = deps.timeoutMs ?? CLOSE_QUERY_TIMEOUT_MS;
  let seq = 0;
  let pending: { id: string; win: Window; contents: Sender; cancelTimer: () => void } | null = null;

  function cancelPending(): void {
    if (pending === null) return;
    const active = pending;
    pending = null;
    active.cancelTimer();
  }

  return {
    closeOrHide(triggeredByAccelerator: boolean): void {
      cancelPending();
      const current = deps.window();
      if (current === null) return;
      if (!triggeredByAccelerator) {
        deps.closeWindow(current.win);
        return;
      }
      seq += 1;
      const id = `close-${seq}`;
      const cancelTimer = schedule(() => {
        if (pending === null || pending.id !== id) return;
        const target = pending.win;
        pending = null;
        const live = deps.window();
        if (live !== null && live.win === target) deps.closeWindow(live.win);
      }, timeoutMs);
      pending = { id, win: current.win, contents: current.contents, cancelTimer };
      try {
        current.contents.send(CONTROL_PANEL_CLOSE_QUERY_CHANNEL, id);
      } catch {
        if (pending?.id === id) {
          cancelPending();
          const live = deps.window();
          if (live !== null && live.win === current.win) deps.closeWindow(live.win);
        }
      }
    },
    onAnswer(event: { sender: Sender }, requestId: unknown, tabId: unknown): void {
      const validTab = typeof tabId === 'number' && Number.isInteger(tabId) && tabId >= 0;
      if (pending === null || requestId !== pending.id || (tabId !== null && !validTab)) return;
      const current = deps.window();
      if (
        current === null ||
        event.sender !== current.contents ||
        current.win !== pending.win ||
        current.contents !== pending.contents
      ) {
        return;
      }
      cancelPending();
      if (validTab) {
        try {
          current.contents.send(WEB_COMMAND_CHANNEL, 'close', tabId);
        } catch {
          // The window went away.
        }
        return;
      }
      deps.closeWindow(current.win);
    },
    cancel(): void {
      cancelPending();
    },
  };
}
