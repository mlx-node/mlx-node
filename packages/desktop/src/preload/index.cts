/**
 * The MessagePort hop, and the only code that runs in the Control Panel renderer's
 * process outside the page itself.
 *
 * It exposes NOTHING. No `contextBridge`, no `ipcRenderer` handle, no helper
 * object on `window`. The SPA's entire capability is one `MessagePort` to the
 * CONTROL PANEL utilityProcess, and a port cannot be widened by the page that holds it —
 * which is a much smaller thing to get right than an API surface.
 *
 * Two facts shape every line here:
 *
 *  1. **`.cts`, not `.ts`.** The package is `"type": "module"`, so a compiled
 *     `.ts` would be ESM, and a *sandboxed* preload must be CommonJS. `.cts`
 *     emits `dist/preload/index.cjs` with no bundler and no extra dependency.
 *  2. **No relative `require`.** A sandboxed preload may only `require`
 *     `electron` and a few Node builtins. The channel names below are therefore
 *     duplicated from `src/main/window-policy.ts` on purpose; a test reads this
 *     file and pins them.
 *
 * `contextIsolation` does not get in the way: the preload has its own JavaScript
 * context but the same DOM `window`, so `window.postMessage` with a transfer
 * list reaches the page — this is Electron's own documented MessagePort recipe.
 */

import { ipcRenderer, type IpcRendererEvent } from 'electron';

/** Keep in sync with the CONTROL PANEL channel constants in `src/main/window-policy.ts`. */
const CONTROL_PANEL_PORT_CHANNEL = 'mlx:control-panel-port';
const CONTROL_PANEL_READY_CHANNEL = 'mlx:control-panel-ready';
const CONTROL_PANEL_PICK_FOLDER_CHANNEL = 'mlx:control-panel-pick-folder';
const CONTROL_PANEL_FOLDER_CHANNEL = 'mlx:control-panel-folder';

/** The page's folder request and its answer, as `window` messages. Keep in sync with `ui/src/lib/pick-folder.ts`. */
const PICK_FOLDER_MESSAGE = 'mlx:pick-folder';
const FOLDER_PICKED_MESSAGE = 'mlx:folder-picked';

function isRequestId(value: unknown): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= 64;
}

/** Keep in sync with `isFolderPurpose` in `src/main/window-policy.ts`. */
function isFolderPurpose(value: unknown): value is 'work' | 'model' | 'attach' {
  return value === 'work' || value === 'model' || value === 'attach';
}

/**
 * Keep in sync with `DASHBOARD_PORT_MESSAGE` in
 * `packages/dashboard/src/rpc/protocol.ts` — the tag the SPA compares `event.data`
 * against, as a bare string rather than an envelope.
 *
 * Third literal in this file for the same reason as the other two, and the one
 * that actually crosses a package boundary: `window-policy.test.ts` reads both
 * sources and pins them together, because a mismatch here is completely silent —
 * the page renders its "Connecting…" placeholder forever and nothing is logged
 * on either side.
 */
const DASHBOARD_PORT_MESSAGE = 'mlx:dashboard-port';

/**
 * A Peek shortcut pressed inside a `<webview>` page: MAIN sends it on the channel, the page hears the message. Keep
 * both in sync with `WEB_COMMAND_CHANNEL`, `WEB_COMMAND_MESSAGE` and `WEB_COMMANDS` in `src/main/window-policy.ts`.
 */
const WEB_COMMAND_CHANNEL = 'mlx:web-command';
const WEB_COMMAND_MESSAGE = 'mlx:web-command';

function isWebCommand(value: unknown): value is string {
  return (
    value === 'back' ||
    value === 'forward' ||
    value === 'reload' ||
    value === 'find' ||
    value === 'find-next' ||
    value === 'find-previous' ||
    value === 'close' ||
    value === 'address' ||
    value === 'devtools' ||
    value === 'toggle-pane' ||
    value === 'key-menu'
  );
}

/**
 * The page's browser request and MAIN's answer (the default browser's short name and icon), and a link the user chose
 * Peek for in the link menu. Keep in sync with the browser and peek constants in `src/main/window-policy.ts`.
 */
const CONTROL_PANEL_BROWSER_REQUEST_CHANNEL = 'mlx:control-panel-browser-request';
const CONTROL_PANEL_BROWSER_CHANNEL = 'mlx:control-panel-browser';
const BROWSER_REQUEST_MESSAGE = 'mlx:browser-request';
const BROWSER_MESSAGE = 'mlx:browser';
const WEB_PEEK_CHANNEL = 'mlx:web-peek';
const WEB_PEEK_MESSAGE = 'mlx:web-peek';

function isBrowserName(value: unknown): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= 32;
}

/** A PNG data URL of a bounded size: MAIN sends a 32 px icon. */
function isIconUrl(value: unknown): value is string {
  return typeof value === 'string' && value.startsWith('data:image/png;base64,') && value.length <= 262_144;
}

/** MAIN offers Peek for `https:` links and servers on this machine; the page checks the host again before it opens. */
function isWebUrl(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  try {
    const protocol = new URL(value).protocol;
    return protocol === 'https:' || protocol === 'http:';
  } catch {
    return false;
  }
}

/**
 * The page's preview request and MAIN's answer (a `preview://<id>/` address, or null when MAIN refused the code), and
 * the page's request to open a preview in the browser. Keep in sync with the preview constants in
 * `src/main/window-policy.ts` and `src/main/preview.ts`.
 */
const CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL = 'mlx:control-panel-preview-request';
const CONTROL_PANEL_PREVIEW_CHANNEL = 'mlx:control-panel-preview';
const CONTROL_PANEL_PREVIEW_OPEN_CHANNEL = 'mlx:control-panel-preview-open';
const PREVIEW_REQUEST_MESSAGE = 'mlx:preview-request';
const PREVIEW_MESSAGE = 'mlx:preview';
const PREVIEW_OPEN_MESSAGE = 'mlx:preview-open';

/**
 * MAIN refuses code over 4 MiB of UTF-8. A string never has more UTF-16 units than UTF-8 bytes, so this drops no code
 * MAIN would keep.
 */
const PREVIEW_MAX_LENGTH = 4 * 1024 * 1024;

function isPreviewKind(value: unknown): value is 'html' | 'svg' {
  return value === 'html' || value === 'svg';
}

function isPreviewCode(value: unknown): value is string {
  return typeof value === 'string' && value.length <= PREVIEW_MAX_LENGTH;
}

/** A lower-case `crypto.randomUUID()`, as MAIN mints it. Keep in sync with `isPreviewId` in `src/main/preview.ts`. */
function isPreviewId(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== 36) return false;
  for (let at = 0; at < 36; at += 1) {
    const code = value.charCodeAt(at);
    const dash = at === 8 || at === 13 || at === 18 || at === 23;
    const hex = (code >= 0x30 && code <= 0x39) || (code >= 0x61 && code <= 0x66);
    if (dash ? code !== 0x2d : !hex) return false;
  }
  return true;
}

function isPreviewUrl(value: unknown): value is string {
  return typeof value === 'string' && value.startsWith('preview://');
}

/**
 * MAIN's Peek sign-in snapshot of one page: frame keys, origins, hosts, form kinds, the fill's phase, where a held
 * login was typed and the page's last passkey request, never a value. Keep in sync with `WEB_SIGNIN_CHANNEL`, `WEB_SIGNIN_MESSAGE`, `PEEK_FORMS_MAX`,
 * `PEEK_FRAME_KEY_MAX`, `PEEK_TITLE_MAX`, `PEEK_USERNAME_MAX`, `PeekCode` and `readPeekSnapshot` in
 * `src/onepassword/peek-protocol.ts`, and `HELPER_ORIGIN_MAX` in `src/onepassword/protocol.ts`.
 */
const WEB_SIGNIN_CHANNEL = 'mlx:web-signin';
const WEB_SIGNIN_MESSAGE = 'mlx:web-signin';
const PEEK_FORMS_MAX = 64;
const PEEK_FRAME_KEY_MAX = 64;
const PEEK_ORIGIN_MAX = 2048;
const PEEK_TITLE_MAX = 256;
const PEEK_USERNAME_MAX = 256;
const PEEK_CODES: ReadonlySet<unknown> = new Set([
  'link-off',
  'channel',
  'expired',
  'rate-limited',
  'refused',
  'not-found',
  'not-for-site',
  'not-https',
  'no-field',
  'not-allowed',
  'unchanged',
  'busy',
  'timed-out',
  'failed',
  'off',
  'no-guest',
  'no-frame',
  'frame-moved',
  'no-form',
  'get-form',
  'no-grant',
  'cancelled',
]);

function isText(value: unknown, max: number): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= max;
}

function isPeekForm(value: unknown): boolean {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const form = value as {
    frame?: unknown;
    origin?: unknown;
    host?: unknown;
    kind?: unknown;
    top?: unknown;
    getForm?: unknown;
  };
  return (
    isText(form.frame, PEEK_FRAME_KEY_MAX) &&
    isText(form.origin, PEEK_ORIGIN_MAX) &&
    isText(form.host, PEEK_ORIGIN_MAX) &&
    (form.kind === 'login' || form.kind === 'code' || form.kind === 'signup') &&
    typeof form.top === 'boolean' &&
    (form.getForm === false || (form.getForm === true && form.kind === 'signup'))
  );
}

function isPeekFlow(value: unknown): boolean {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const flow = value as {
    phase?: unknown;
    title?: unknown;
    host?: unknown;
    step?: unknown;
    until?: unknown;
    code?: unknown;
    frame?: unknown;
  };
  if (typeof flow.title !== 'string' || flow.title.length > PEEK_TITLE_MAX || !isText(flow.host, PEEK_ORIGIN_MAX)) {
    return false;
  }
  switch (flow.phase) {
    case 'waiting':
      return flow.step === 'login' || flow.step === 'code';
    case 'filled':
    case 'code-filled':
      return typeof flow.until === 'number' && Number.isSafeInteger(flow.until) && flow.until >= 0;
    case 'refused':
      return PEEK_CODES.has(flow.code);
    case 'code':
      return isText(flow.frame, PEEK_FRAME_KEY_MAX);
    case 'signed-in':
    case 'failed':
    case 'left':
      return true;
    default:
      return false;
  }
}

/** Where a held typed login was typed and its username: never its password. */
function isPeekTyped(value: unknown): boolean {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 3) {
    return false;
  }
  const typed = value as { host?: unknown; username?: unknown; until?: unknown };
  return (
    isText(typed.host, PEEK_ORIGIN_MAX) &&
    (typed.username === null || isText(typed.username, PEEK_USERNAME_MAX)) &&
    typeof typed.until === 'number' &&
    Number.isSafeInteger(typed.until) &&
    typed.until >= 0
  );
}

/** Where and when the page asked for a passkey, and whether it still waits. */
function isPeekPasskey(value: unknown): boolean {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 5) {
    return false;
  }
  const passkey = value as { origin?: unknown; host?: unknown; op?: unknown; phase?: unknown; at?: unknown };
  return (
    isText(passkey.origin, PEEK_ORIGIN_MAX) &&
    isText(passkey.host, PEEK_ORIGIN_MAX) &&
    (passkey.op === 'get' || passkey.op === 'create') &&
    (passkey.phase === 'start' || passkey.phase === 'end') &&
    typeof passkey.at === 'number' &&
    Number.isSafeInteger(passkey.at) &&
    passkey.at >= 0
  );
}

function isPeekSnapshot(value: unknown): boolean {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const snapshot = value as {
    guest?: unknown;
    mainOrigin?: unknown;
    fillable?: unknown;
    forms?: unknown;
    flow?: unknown;
    passkey?: unknown;
    typed?: unknown;
  };
  return (
    typeof snapshot.guest === 'number' &&
    Number.isSafeInteger(snapshot.guest) &&
    snapshot.guest >= 1 &&
    (snapshot.mainOrigin === null || isText(snapshot.mainOrigin, PEEK_ORIGIN_MAX)) &&
    typeof snapshot.fillable === 'boolean' &&
    Array.isArray(snapshot.forms) &&
    snapshot.forms.length <= PEEK_FORMS_MAX &&
    snapshot.forms.every(isPeekForm) &&
    (snapshot.flow === null || isPeekFlow(snapshot.flow)) &&
    (snapshot.passkey === null || isPeekPasskey(snapshot.passkey)) &&
    (snapshot.typed === null || isPeekTyped(snapshot.typed))
  );
}

/** Ask MAIN for a port. Safe to call again: each request mints a fresh channel. */
function requestPort(): void {
  ipcRenderer.send(CONTROL_PANEL_READY_CHANNEL);
}

function isBrokerGeneration(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 1;
}

/**
 * The handshake is started HERE, at `DOMContentLoaded`, rather than by the page.
 *
 * Pull, not push, is still the rule — MAIN answers a request instead of posting
 * blind, so a reload is ordinary and a missed port can always be replaced. What
 * this settles is who does the asking, and the preload can do it without a race:
 * a preload runs before any page script, and deferred module scripts (the SPA is
 * one) all execute BEFORE `DOMContentLoaded`. So by the time this fires, the
 * page's `message` listener is installed. Sending it any earlier is the exact
 * race the pull exists to avoid.
 */
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', requestPort, { once: true });
} else {
  requestPort();
}

/**
 * The page may also ask, which is how it recovers if it ever loses the port
 * without navigating.
 *
 * Any script running in the page can send this. That is not a privilege boundary
 * being crossed: the page is our own bundle under a `script-src 'self'` CSP, and
 * anything executing there already has whatever the port grants.
 */
window.addEventListener('message', (event: MessageEvent) => {
  // An iframe's message arrives on this same window with a different `source`.
  // The SPA embeds none, and one that appeared should not be able to open a
  // channel to the runtime.
  if (event.source !== window) return;
  const data: unknown = event.data;
  if (typeof data !== 'object' || data === null) return;
  const message = data as {
    type?: unknown;
    requestId?: unknown;
    purpose?: unknown;
    kind?: unknown;
    code?: unknown;
    previewId?: unknown;
  };
  const type = message.type;
  if (type === CONTROL_PANEL_READY_CHANNEL) requestPort();
  // Only a request id and one fixed purpose word cross: the dialog's folder, title and options are MAIN's alone.
  if (type === PICK_FOLDER_MESSAGE && isRequestId(message.requestId) && isFolderPurpose(message.purpose)) {
    ipcRenderer.send(CONTROL_PANEL_PICK_FOLDER_CHANNEL, message.requestId, message.purpose);
  }
  // Only a request id crosses; MAIN looks up the browser itself.
  if (type === BROWSER_REQUEST_MESSAGE && isRequestId(message.requestId)) {
    ipcRenderer.send(CONTROL_PANEL_BROWSER_REQUEST_CHANNEL, message.requestId);
  }
  // A request id, one of two kind words and the code cross; MAIN mints the id and the address.
  if (
    type === PREVIEW_REQUEST_MESSAGE &&
    isRequestId(message.requestId) &&
    isPreviewKind(message.kind) &&
    isPreviewCode(message.code)
  ) {
    ipcRenderer.send(CONTROL_PANEL_PREVIEW_REQUEST_CHANNEL, message.requestId, message.kind, message.code);
  }
  // Only the preview id crosses; MAIN writes the file and opens it.
  if (type === PREVIEW_OPEN_MESSAGE && isPreviewId(message.previewId)) {
    ipcRenderer.send(CONTROL_PANEL_PREVIEW_OPEN_CHANNEL, message.previewId);
  }
});

ipcRenderer.on(CONTROL_PANEL_PORT_CHANNEL, (event: IpcRendererEvent, generation: unknown) => {
  const port = event.ports.at(0);
  if (port === undefined) return;
  if (!isBrokerGeneration(generation)) {
    // MAIN and the preload disagree about the envelope. Retire the transferred
    // capability rather than hand the page a port of unknown origin.
    port.close();
    return;
  }
  // `'*'` rather than the real origin: a `targetOrigin` that fails to match is
  // dropped in silence, and the symptom — a window that renders and never
  // connects — is indistinguishable from the broker being down. There is no
  // third party to protect against here; the message goes to this window only.
  window.postMessage({ type: DASHBOARD_PORT_MESSAGE, generation }, '*', [port]);
});

ipcRenderer.on(CONTROL_PANEL_FOLDER_CHANNEL, (_event: IpcRendererEvent, requestId: unknown, path: unknown) => {
  if (!isRequestId(requestId)) return;
  const folder = typeof path === 'string' && path !== '' ? path : null;
  // `'*'` for the reason given at the port message above; the window cannot navigate away from the SPA.
  window.postMessage({ type: FOLDER_PICKED_MESSAGE, requestId, path: folder }, '*');
});

ipcRenderer.on(WEB_COMMAND_CHANNEL, (_event: IpcRendererEvent, command: unknown) => {
  if (!isWebCommand(command)) return;
  window.postMessage({ type: WEB_COMMAND_MESSAGE, command }, '*');
});

ipcRenderer.on(
  CONTROL_PANEL_BROWSER_CHANNEL,
  (_event: IpcRendererEvent, requestId: unknown, name: unknown, icon: unknown) => {
    if (!isRequestId(requestId) || !isBrowserName(name)) return;
    const image = isIconUrl(icon) ? icon : null;
    window.postMessage({ type: BROWSER_MESSAGE, requestId, name, icon: image }, '*');
  },
);

ipcRenderer.on(WEB_PEEK_CHANNEL, (_event: IpcRendererEvent, url: unknown) => {
  if (!isWebUrl(url)) return;
  window.postMessage({ type: WEB_PEEK_MESSAGE, url }, '*');
});

ipcRenderer.on(CONTROL_PANEL_PREVIEW_CHANNEL, (_event: IpcRendererEvent, requestId: unknown, url: unknown) => {
  if (!isRequestId(requestId)) return;
  const address = isPreviewUrl(url) ? url : null;
  window.postMessage({ type: PREVIEW_MESSAGE, requestId, url: address }, '*');
});

ipcRenderer.on(WEB_SIGNIN_CHANNEL, (_event: IpcRendererEvent, snapshot: unknown) => {
  if (!isPeekSnapshot(snapshot)) return;
  window.postMessage({ type: WEB_SIGNIN_MESSAGE, snapshot }, '*');
});
