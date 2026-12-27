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

import { ipcRenderer, type IpcRendererEvent, webUtils } from 'electron';

/** Keep in sync with the CONTROL PANEL channel constants in `src/main/window-policy.ts`. */
const CONTROL_PANEL_PORT_CHANNEL = 'mlx:control-panel-port';
const CONTROL_PANEL_READY_CHANNEL = 'mlx:control-panel-ready';
const CONTROL_PANEL_PICK_FOLDER_CHANNEL = 'mlx:control-panel-pick-folder';
const CONTROL_PANEL_FOLDER_CHANNEL = 'mlx:control-panel-folder';

/** The page's folder request and its answer, as `window` messages. Keep in sync with `ui/src/lib/pick-folder.ts`. */
const PICK_FOLDER_MESSAGE = 'mlx:pick-folder';
const FOLDER_PICKED_MESSAGE = 'mlx:folder-picked';

/** The page's request for the path of a file the person picked, and its answer. Keep in sync with `ui/src/lib/attach-file.ts`. */
const FILE_PATH_MESSAGE = 'mlx:file-path';
const FILE_PATH_FOUND_MESSAGE = 'mlx:file-path-found';

/** The path on disk of a `File` the person picked, pasted or dropped; null for anything else, a `File` the page made included. */
function pathOfFile(file: unknown): string | null {
  try {
    return webUtils.getPathForFile(file as File) || null;
  } catch {
    return null;
  }
}

function isRequestId(value: unknown): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= 64;
}

/** Keep in sync with `isFolderPurpose` in `src/main/window-policy.ts`. */
function isFolderPurpose(value: unknown): value is 'work' | 'model' | 'attach' | 'skill' | 'watch' {
  return value === 'work' || value === 'model' || value === 'attach' || value === 'skill' || value === 'watch';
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
 * The page's status icon get/set requests and MAIN's answer (whether the menu bar / tray status icon is shown). Keep
 * in sync with the status icon constants in `src/main/window-policy.ts` and `ui/src/lib/status-icon.ts`.
 */
const CONTROL_PANEL_STATUS_ICON_GET_CHANNEL = 'mlx:control-panel-status-icon-get';
const CONTROL_PANEL_STATUS_ICON_SET_CHANNEL = 'mlx:control-panel-status-icon-set';
const CONTROL_PANEL_STATUS_ICON_CHANNEL = 'mlx:control-panel-status-icon';
const STATUS_ICON_GET_MESSAGE = 'mlx:status-icon-get';
const STATUS_ICON_SET_MESSAGE = 'mlx:status-icon-set';
const STATUS_ICON_MESSAGE = 'mlx:status-icon';

/**
 * The page's notification settings get/set requests and MAIN's answer. Keep in sync with the notification settings
 * constants in `src/main/window-policy.ts` and `ui/src/lib/notification-settings.ts`.
 */
const CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL = 'mlx:control-panel-notifications-get';
const CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL = 'mlx:control-panel-notifications-set';
const CONTROL_PANEL_NOTIFICATIONS_CHANNEL = 'mlx:control-panel-notifications';
const NOTIFICATIONS_GET_MESSAGE = 'mlx:notifications-get';
const NOTIFICATIONS_SET_MESSAGE = 'mlx:notifications-set';
const NOTIFICATIONS_MESSAGE = 'mlx:notifications';
/** Whether the system refuses the notifications of Portato, and the page's request for the system's settings. */
const CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL = 'mlx:control-panel-notices-blocked';
const CONTROL_PANEL_NOTICES_ALLOW_CHANNEL = 'mlx:control-panel-notices-allow';
const NOTICES_BLOCKED_MESSAGE = 'mlx:notices-blocked';
const NOTICES_ALLOW_MESSAGE = 'mlx:notices-allow';

/**
 * The page's question how Portato goes on without its window, its switch for opening at login, and MAIN's answer to
 * both. Keep in sync with the background constants in `src/main/window-policy.ts`.
 */
const CONTROL_PANEL_BACKGROUND_GET_CHANNEL = 'mlx:control-panel-background-get';
const CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL = 'mlx:control-panel-open-at-login-set';
const CONTROL_PANEL_BACKGROUND_CHANNEL = 'mlx:control-panel-background';
const BACKGROUND_GET_MESSAGE = 'mlx:background-get';
const OPEN_AT_LOGIN_SET_MESSAGE = 'mlx:open-at-login-set';
const BACKGROUND_MESSAGE = 'mlx:background';

/**
 * What a click on a system notification opens, and the page's two answers: it listens, and it took a target. Keep in
 * sync with `src/main/window-policy.ts` and `ui/src/lib/open-target.ts`.
 */
const OPEN_TARGET_CHANNEL = 'mlx:open-target';
const OPEN_TARGET_MESSAGE = 'mlx:open-target';
const OPEN_TARGET_READY_CHANNEL = 'mlx:open-target-ready';
const OPEN_TARGET_READY_MESSAGE = 'mlx:open-target-ready';
const OPEN_TARGET_TAKEN_CHANNEL = 'mlx:open-target-taken';
const OPEN_TARGET_TAKEN_MESSAGE = 'mlx:open-target-taken';

/**
 * The window is hidden or minimized while the page stays alive. Keep in sync with `WINDOW_HIDDEN_CHANNEL` and
 * `WINDOW_HIDDEN_MESSAGE` in `src/main/window-policy.ts`.
 */
const WINDOW_HIDDEN_CHANNEL = 'mlx:window-hidden';
const WINDOW_HIDDEN_MESSAGE = 'mlx:window-hidden';

/** MAIN's close-shortcut focus query and this preload's answer. Keep in sync with `src/main/window-policy.ts`. */
const CONTROL_PANEL_CLOSE_QUERY_CHANNEL = 'mlx:close-query';
const CONTROL_PANEL_CLOSE_ANSWER_CHANNEL = 'mlx:close-answer';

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
 * MAIN's agent tab messages and the page's answers. Keep in sync with the agent tab constants in
 * `src/main/window-policy.ts`, `AgentTabMessage` in `src/main/agent-tabs/tabs.ts` and `ui/src/lib/web-view.ts`.
 */
const AGENT_TAB_CHANNEL = 'mlx:agent-tab';
const AGENT_TAB_MESSAGE = 'mlx:agent-tab';
const AGENT_TAB_ACTION_CHANNEL = 'mlx:agent-tab-action';
const AGENT_TAB_FOCUS_CHANNEL = 'mlx:agent-tab-focus';
const AGENT_TAB_ACTION_MESSAGE = 'mlx:agent-tab-action';
const AGENT_TAB_FOCUS_MESSAGE = 'mlx:agent-tab-focus';
const AGENT_TAB_LOAD_CHANNEL = 'mlx:agent-tab-load';
const AGENT_TAB_READY_CHANNEL = 'mlx:agent-tab-ready';
const AGENT_TAB_READY_MESSAGE = 'mlx:agent-tab-ready';
const AGENT_CONV_MAX_LENGTH = 128;
const AGENT_TARGET_MAX_LENGTH = 200;
const AGENT_NOTICE_URL_MAX_LENGTH = 2048;

/** 32 lower-case hex, as MAIN mints it. Keep in sync with `isAgentTicket` in `src/main/window-policy.ts`. */
function isAgentTicket(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== 32) return false;
  for (let at = 0; at < 32; at += 1) {
    const code = value.charCodeAt(at);
    if (!((code >= 0x30 && code <= 0x39) || (code >= 0x61 && code <= 0x66))) return false;
  }
  return true;
}

/** Keep in sync with `isFocusId` in `src/main/window-policy.ts`. */
function isFocusId(value: unknown): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= 64;
}

/** Keep in sync with `isUserAction` in `src/main/agent-tabs/tabs.ts`. */
function isAgentUserAction(value: unknown): value is string {
  return value === 'take-over' || value === 'hand-back' || value === 'stop' || value === 'close';
}

function isAgentText(value: unknown, max: number): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= max;
}

function hasOnlyKeys(record: Record<string, unknown>, keys: readonly string[]): boolean {
  const own = Object.keys(record);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(record, key));
}

function isAgentTabState(value: unknown): value is string {
  return value === 'driving' || value === 'user' || value === 'stopped' || value === 'idle';
}

function isAgentVerb(value: unknown): value is string {
  return (
    value === 'open' ||
    value === 'read' ||
    value === 'click' ||
    value === 'type' ||
    value === 'pick' ||
    value === 'press' ||
    value === 'scroll' ||
    value === 'screenshot' ||
    value === 'back'
  );
}

/** Keep in sync with `AgentOutcome` in `src/main/agent-tabs/tabs.ts`; null while the step runs. */
function isAgentOutcome(value: unknown): value is string | null {
  return value === null || value === 'done' || value === 'refused' || value === 'unconfirmed' || value === 'failed';
}

/** What the agent does, for the agent bar: a fixed verb and a short target, or null. */
function readAgentAction(value: unknown): { verb: string; target: string | null } | null | undefined {
  if (value === null) return null;
  if (typeof value !== 'object' || Array.isArray(value)) return undefined;
  const action = value as Record<string, unknown>;
  if (!hasOnlyKeys(action, ['verb', 'target']) || !isAgentVerb(action.verb)) return undefined;
  if (action.target !== null && !isAgentText(action.target, AGENT_TARGET_MAX_LENGTH)) return undefined;
  return { verb: action.verb, target: action.target as string | null };
}

/** A notice's address: an `http:` or `https:` one MAIN cut to 2,048 characters, or null. */
function readNoticeUrl(value: unknown): string | null | undefined {
  if (value === null) return null;
  if (!isAgentText(value, AGENT_NOTICE_URL_MAX_LENGTH)) return undefined;
  return value.startsWith('https://') || value.startsWith('http://') ? value : undefined;
}

/** One agent tab message of MAIN's with exactly its keys and values in range, copied; null for anything else. */
function readAgentTabMessage(value: unknown): Record<string, unknown> | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const m = value as Record<string, unknown>;
  if (!isAgentTicket(m.ticket)) return null;
  const ticket = m.ticket;
  switch (m.type) {
    case 'open':
      if (!hasOnlyKeys(m, ['type', 'ticket', 'conv', 'mode']) || !isAgentText(m.conv, AGENT_CONV_MAX_LENGTH))
        return null;
      return m.mode === 'chat' || m.mode === 'work' ? { type: 'open', ticket, conv: m.conv, mode: m.mode } : null;
    case 'front':
      if (!hasOnlyKeys(m, ['type', 'ticket', 'conv']) || !isAgentText(m.conv, AGENT_CONV_MAX_LENGTH)) return null;
      return { type: 'front', ticket, conv: m.conv };
    case 'state': {
      if (!hasOnlyKeys(m, ['type', 'ticket', 'state', 'action', 'busy', 'outcome'])) return null;
      if (!isAgentTabState(m.state) || typeof m.busy !== 'boolean' || !isAgentOutcome(m.outcome)) return null;
      const action = readAgentAction(m.action);
      if (action === undefined) return null;
      return { type: 'state', ticket, state: m.state, action, busy: m.busy, outcome: m.outcome };
    }
    case 'close':
      return hasOnlyKeys(m, ['type', 'ticket']) ? { type: 'close', ticket } : null;
    case 'notice': {
      if (!hasOnlyKeys(m, ['type', 'ticket', 'notice', 'url', 'exact'])) return null;
      if (m.notice !== 'blocked' && m.notice !== 'key-blocked' && m.notice !== 'crashed') return null;
      const url = readNoticeUrl(m.url);
      // The address to open is the shown one whole, or none.
      const exact = readNoticeUrl(m.exact);
      if (url === undefined || exact === undefined || (exact !== null && exact !== url)) return null;
      return { type: 'notice', ticket, notice: m.notice, url, exact };
    }
    case 'focus':
    case 'key-done':
      if (!hasOnlyKeys(m, ['type', 'ticket', 'id']) || !isFocusId(m.id)) return null;
      return { type: m.type, ticket, id: m.id };
    default:
      return null;
  }
}

/**
 * This document's name for MAIN, 32 lower-case hex, new for each document: MAIN sends an agent tab `open` only once
 * Peek of the document it names says it listens, so an open during a reload waits for the new Peek.
 */
const AGENT_TAB_LOAD = (() => {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  let hex = '';
  for (const byte of bytes) hex += byte.toString(16).padStart(2, '0');
  return hex;
})();
ipcRenderer.send(AGENT_TAB_LOAD_CHANNEL, AGENT_TAB_LOAD);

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

/** Keep in sync with `readNotificationSettings` in `src/main/settings.ts`. */
function readNotifications(value: unknown): Record<string, unknown> | null {
  if (typeof value !== 'object' || value === null) return null;
  const record = value as Record<string, unknown>;
  if (!hasOnlyKeys(record, ['needs', 'finished', 'tells', 'sound'])) return null;
  const { needs, finished, tells, sound } = record;
  if (typeof needs !== 'boolean' || typeof finished !== 'boolean') return null;
  if (tells !== 'words' && tells !== 'fixed' && tells !== 'off') return null;
  return sound === 'needs' || sound === 'all' || sound === 'off' ? { needs, finished, tells, sound } : null;
}

/** Keep in sync with `BackgroundState` in `src/main/window-policy.ts`. */
function readBackground(value: unknown): Record<string, unknown> | null {
  if (typeof value !== 'object' || value === null) return null;
  const record = value as Record<string, unknown>;
  const { openAtLogin, closingQuits } = record;
  if (!hasOnlyKeys(record, ['openAtLogin', 'closingQuits']) || typeof closingQuits !== 'boolean') return null;
  if (openAtLogin === null) return { openAtLogin, closingQuits };
  if (typeof openAtLogin !== 'object') return null;
  const login = openAtLogin as Record<string, unknown>;
  const { on, needsApproval } = login;
  if (!hasOnlyKeys(login, ['on', 'needsApproval'])) return null;
  if (typeof on !== 'boolean' || typeof needsApproval !== 'boolean') return null;
  return { openAtLogin: { on, needsApproval }, closingQuits };
}

/** Keep in sync with `OpenTarget` in `src/main/window-policy.ts`. 200 is the longest subject of a notice. */
function readOpenTarget(value: unknown): Record<string, unknown> | null {
  if (typeof value !== 'object' || value === null) return null;
  const record = value as Record<string, unknown>;
  const { kind, id, mode, message } = record;
  if (kind === 'images' || kind === 'models') return hasOnlyKeys(record, ['kind']) ? { kind } : null;
  if (kind === 'personal') {
    if (hasOnlyKeys(record, ['kind'])) return { kind };
    return hasOnlyKeys(record, ['kind', 'message']) && isText(message, 200) ? { kind, message } : null;
  }
  if (kind !== 'conversation' || !hasOnlyKeys(record, ['kind', 'id', 'mode'])) return null;
  return isText(id, 200) && (mode === 'chat' || mode === 'work') ? { kind, id, mode } : null;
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
      return flow.step === 'login' || flow.step === 'code' || flow.step === 'code-only';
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

/**
 * MAIN's focused login or code field of one page: its frame key, which field, its box in that frame's viewport and the
 * viewport's size, never a value or any text of the page. Keep in sync with `WEB_SIGNIN_FIELD_CHANNEL`,
 * `WEB_SIGNIN_FIELD_MESSAGE`, `FIELD_PX_MAX` and `readPeekField` in `src/onepassword/peek-protocol.ts`.
 */
const WEB_SIGNIN_FIELD_CHANNEL = 'mlx:web-signin-field';
const WEB_SIGNIN_FIELD_MESSAGE = 'mlx:web-signin-field';
const FIELD_PX_MAX = 100_000;

function isPx(value: unknown, min: number): boolean {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= min && value <= FIELD_PX_MAX;
}

function isFieldRect(value: unknown): boolean {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 4) {
    return false;
  }
  const rect = value as { x?: unknown; y?: unknown; width?: unknown; height?: unknown };
  return isPx(rect.x, -FIELD_PX_MAX) && isPx(rect.y, -FIELD_PX_MAX) && isPx(rect.width, 1) && isPx(rect.height, 1);
}

function isFieldViewport(value: unknown): boolean {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 2) {
    return false;
  }
  const viewport = value as { width?: unknown; height?: unknown };
  return isPx(viewport.width, 1) && isPx(viewport.height, 1);
}

function isPeekField(value: unknown): boolean {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const field = value as { guest?: unknown; frame?: unknown; role?: unknown; rect?: unknown; viewport?: unknown };
  const keys = Object.keys(value).length;
  if (typeof field.guest !== 'number' || !Number.isSafeInteger(field.guest) || field.guest < 1) return false;
  if (field.frame === null) return keys === 2;
  return (
    keys === 5 &&
    isText(field.frame, PEEK_FRAME_KEY_MAX) &&
    (field.role === 'username' || field.role === 'password' || field.role === 'code') &&
    (field.rect === null || isFieldRect(field.rect)) &&
    isFieldViewport(field.viewport)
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
    file?: unknown;
    kind?: unknown;
    code?: unknown;
    previewId?: unknown;
    ticket?: unknown;
    action?: unknown;
    id?: unknown;
    ok?: unknown;
    show?: unknown;
    settings?: unknown;
    on?: unknown;
  };
  const type = message.type;
  if (type === CONTROL_PANEL_READY_CHANNEL) requestPort();
  // Only a request id and one fixed purpose word cross: the dialog's folder, title and options are MAIN's alone.
  if (type === PICK_FOLDER_MESSAGE && isRequestId(message.requestId) && isFolderPurpose(message.purpose)) {
    ipcRenderer.send(CONTROL_PANEL_PICK_FOLDER_CHANNEL, message.requestId, message.purpose);
  }
  // Answered here, with nothing sent to MAIN: Electron knows the path of a picked file only.
  if (type === FILE_PATH_MESSAGE && isRequestId(message.requestId)) {
    const path = pathOfFile(message.file);
    window.postMessage({ type: FILE_PATH_FOUND_MESSAGE, requestId: message.requestId, path }, '*');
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
  // Peek listens for agent tab messages: only this document's name crosses.
  if (type === AGENT_TAB_READY_MESSAGE) ipcRenderer.send(AGENT_TAB_READY_CHANNEL, AGENT_TAB_LOAD);
  // A ticket and one fixed word: MAIN looks up the tab and decides.
  if (type === AGENT_TAB_ACTION_MESSAGE && isAgentTicket(message.ticket) && isAgentUserAction(message.action)) {
    ipcRenderer.send(AGENT_TAB_ACTION_CHANNEL, message.ticket, message.action);
  }
  // The answer to MAIN's focus request: its ticket, its id and whether the page holds its key guard.
  if (
    type === AGENT_TAB_FOCUS_MESSAGE &&
    isAgentTicket(message.ticket) &&
    isFocusId(message.id) &&
    typeof message.ok === 'boolean'
  ) {
    ipcRenderer.send(AGENT_TAB_FOCUS_CHANNEL, message.ticket, message.id, message.ok);
  }
  // Only a request id crosses; MAIN answers with the current status icon preference.
  if (type === STATUS_ICON_GET_MESSAGE && isRequestId(message.requestId)) {
    ipcRenderer.send(CONTROL_PANEL_STATUS_ICON_GET_CHANNEL, message.requestId);
  }
  // Only a request id and a boolean cross; MAIN applies the preference and answers with the resulting value.
  if (type === STATUS_ICON_SET_MESSAGE && isRequestId(message.requestId) && typeof message.show === 'boolean') {
    ipcRenderer.send(CONTROL_PANEL_STATUS_ICON_SET_CHANNEL, message.requestId, message.show);
  }
  // Only a request id crosses; MAIN answers with the current notification settings.
  if (type === NOTIFICATIONS_GET_MESSAGE && isRequestId(message.requestId)) {
    ipcRenderer.send(CONTROL_PANEL_NOTIFICATIONS_GET_CHANNEL, message.requestId);
  }
  // A request id and the four checked settings cross; MAIN checks them again and answers with the resulting ones.
  if (type === NOTIFICATIONS_SET_MESSAGE && isRequestId(message.requestId)) {
    const settings = readNotifications(message.settings);
    if (settings !== null) ipcRenderer.send(CONTROL_PANEL_NOTIFICATIONS_SET_CHANNEL, message.requestId, settings);
  }
  // Nothing crosses but the wish; MAIN knows the address.
  if (type === NOTICES_ALLOW_MESSAGE) ipcRenderer.send(CONTROL_PANEL_NOTICES_ALLOW_CHANNEL);
  // Only a request id crosses; MAIN answers with what holds without a window.
  if (type === BACKGROUND_GET_MESSAGE && isRequestId(message.requestId)) {
    ipcRenderer.send(CONTROL_PANEL_BACKGROUND_GET_CHANNEL, message.requestId);
  }
  // Only a request id and a boolean cross; the system may refuse, so MAIN answers with what holds then.
  if (type === OPEN_AT_LOGIN_SET_MESSAGE && isRequestId(message.requestId) && typeof message.on === 'boolean') {
    ipcRenderer.send(CONTROL_PANEL_OPEN_AT_LOGIN_SET_CHANNEL, message.requestId, message.on);
  }
  // Nothing crosses but the fact: the page listens for open targets, or it took the one MAIN sent.
  if (type === OPEN_TARGET_READY_MESSAGE) ipcRenderer.send(OPEN_TARGET_READY_CHANNEL);
  if (type === OPEN_TARGET_TAKEN_MESSAGE) ipcRenderer.send(OPEN_TARGET_TAKEN_CHANNEL);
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

ipcRenderer.on(WEB_COMMAND_CHANNEL, (_event: IpcRendererEvent, command: unknown, tabId: unknown) => {
  if (!isWebCommand(command)) return;
  if (typeof tabId === 'number' && Number.isInteger(tabId) && tabId >= 0) {
    window.postMessage({ type: WEB_COMMAND_MESSAGE, command, tabId }, '*');
    return;
  }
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

ipcRenderer.on(AGENT_TAB_CHANNEL, (_event: IpcRendererEvent, message: unknown) => {
  const event = readAgentTabMessage(message);
  if (event === null) return;
  window.postMessage({ type: AGENT_TAB_MESSAGE, event }, '*');
});

ipcRenderer.on(WEB_SIGNIN_CHANNEL, (_event: IpcRendererEvent, snapshot: unknown) => {
  if (!isPeekSnapshot(snapshot)) return;
  window.postMessage({ type: WEB_SIGNIN_MESSAGE, snapshot }, '*');
});

ipcRenderer.on(WEB_SIGNIN_FIELD_CHANNEL, (_event: IpcRendererEvent, field: unknown) => {
  if (!isPeekField(field)) return;
  window.postMessage({ type: WEB_SIGNIN_FIELD_MESSAGE, field }, '*');
});

ipcRenderer.on(CONTROL_PANEL_STATUS_ICON_CHANNEL, (_event: IpcRendererEvent, requestId: unknown, show: unknown) => {
  if (!isRequestId(requestId) || typeof show !== 'boolean') return;
  window.postMessage({ type: STATUS_ICON_MESSAGE, requestId, show }, '*');
});

ipcRenderer.on(CONTROL_PANEL_NOTIFICATIONS_CHANNEL, (_event: IpcRendererEvent, requestId: unknown, value: unknown) => {
  const settings = readNotifications(value);
  if (!isRequestId(requestId) || settings === null) return;
  window.postMessage({ type: NOTIFICATIONS_MESSAGE, requestId, settings }, '*');
});

ipcRenderer.on(CONTROL_PANEL_NOTICES_BLOCKED_CHANNEL, (_event: IpcRendererEvent, blocked: unknown) => {
  if (typeof blocked === 'boolean') window.postMessage({ type: NOTICES_BLOCKED_MESSAGE, blocked }, '*');
});

ipcRenderer.on(CONTROL_PANEL_BACKGROUND_CHANNEL, (_event: IpcRendererEvent, requestId: unknown, value: unknown) => {
  const background = readBackground(value);
  if (!isRequestId(requestId) || background === null) return;
  window.postMessage({ type: BACKGROUND_MESSAGE, requestId, background }, '*');
});

ipcRenderer.on(OPEN_TARGET_CHANNEL, (_event: IpcRendererEvent, value: unknown) => {
  const target = readOpenTarget(value);
  if (target === null) return;
  window.postMessage({ type: OPEN_TARGET_MESSAGE, target }, '*');
});

ipcRenderer.on(WINDOW_HIDDEN_CHANNEL, () => {
  window.postMessage({ type: WINDOW_HIDDEN_MESSAGE }, '*');
});

ipcRenderer.on(CONTROL_PANEL_CLOSE_QUERY_CHANNEL, (_event: IpcRendererEvent, requestId: unknown) => {
  if (!isRequestId(requestId)) return;
  const pane = document.querySelector('[data-web-pane][data-shown]');
  const inPeek = pane !== null && document.activeElement !== null && pane.contains(document.activeElement);
  const rawTab = inPeek ? pane.getAttribute('data-active-tab') : null;
  const parsed = rawTab !== null && rawTab !== '' ? Number(rawTab) : Number.NaN;
  const tabId = Number.isInteger(parsed) && parsed >= 0 ? parsed : null;
  ipcRenderer.send(CONTROL_PANEL_CLOSE_ANSWER_CHANNEL, requestId, tabId);
});
