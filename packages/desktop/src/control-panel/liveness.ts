/**
 * The liveness contract between MAIN's broker and the CONTROL PANEL process, on the utility process's parent port.
 *
 * MAIN pings every {@link PING_INTERVAL_MS}; the panel answers from one synchronous main-thread function. Any message
 * from the child counts as life. Electron-free: both ends and the tests import it.
 */

import {
  FRAME_ANSWER_MS,
  readPeekRequest,
  SAVE_WAIT_MS,
  USERNAME_ASK_MS,
  type PeekRequest,
} from '../onepassword/peek-protocol.js';
import { isHelperAccount, isHelperId, readRelayRequest, type RelayRequest } from '../onepassword/protocol.js';
import { readRemoteTokenLink } from '../remote/token-link.js';

export const PING_INTERVAL_MS = 5_000;
/** Silent on-time ticks before a restart when the last pong listed no running turn. */
export const IDLE_SILENT_TICKS = 6;
/** Silent on-time ticks before a restart when a turn runs, or before the child's first message. */
export const TURN_SILENT_TICKS = 24;
/** A tick further than this from its schedule proves MAIN itself did not run on time: that tick is not counted. */
export const TICK_LATE_TOLERANCE_MS = 1_000;
/** Silent ticks after which MAIN records a slow loop (record only). */
export const SLOW_LOOP_TICKS = 2;
/** A page call open this long is named in the pong. */
export const SLOW_CALL_REPORT_MS = 5_000;
/** A page call open this long gets one `slow rpc` row. */
export const SLOW_CALL_RECORD_MS = 30_000;
/** At most this many conversation ids cross in one message. */
export const MAX_CONVS = 8;

export type WorkerRestartReason = 'error' | 'exit' | 'no-ack' | 'gave-up';

/** The oldest page call still open, by route pattern only. `call` is the host's sequence number, never stored. */
export interface SlowCall {
  call: number;
  route: string | null;
  thread: 'main' | 'worker' | null;
  ageMs: number;
  wq: number;
  wbusyMs: number;
  wroute: string | null;
}

export interface PingMessage {
  type: 'mlx-ping';
  n: number;
}

export type PanelMessage =
  /** `n` 0: a push at a turn start or end. */
  | { type: 'mlx-pong'; n: number; open: number; convs: string[]; slow: SlowCall | null }
  | {
      type: 'mlx-worker';
      reason: WorkerRestartReason;
      route: string | null;
      ageMs: number | null;
      attempt: number;
      open: number;
    }
  /** Posted by the panel's teardown before anything async: the turns it is cancelling as `app-closed`. */
  | { type: 'mlx-closing'; convs: string[] };

function count(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

function text(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function ids(value: unknown): string[] | null {
  if (!Array.isArray(value)) return null;
  const out: string[] = [];
  for (const item of value.slice(0, MAX_CONVS)) if (typeof item === 'string') out.push(item);
  return out;
}

function slowOf(value: unknown): SlowCall | null | undefined {
  if (value === null) return null;
  if (typeof value !== 'object') return undefined;
  const v = value as Record<string, unknown>;
  const call = count(v.call);
  const ageMs = count(v.ageMs);
  const wq = count(v.wq);
  const wbusyMs = count(v.wbusyMs);
  if (call === null || ageMs === null || wq === null || wbusyMs === null) return undefined;
  const thread = v.thread === 'main' || v.thread === 'worker' ? v.thread : null;
  return { call, route: text(v.route), thread, ageMs, wq, wbusyMs, wroute: text(v.wroute) };
}

const WORKER_REASONS: readonly WorkerRestartReason[] = ['error', 'exit', 'no-ack', 'gave-up'];

/** A message from the child, or null for anything else. The ledger encoder still checks every field it writes. */
export function readPanelMessage(value: unknown): PanelMessage | null {
  if (typeof value !== 'object' || value === null) return null;
  const v = value as Record<string, unknown>;
  if (v.type === 'mlx-pong') {
    const n = count(v.n);
    const open = count(v.open);
    const convs = ids(v.convs);
    const slow = slowOf(v.slow);
    if (n === null || open === null || convs === null || slow === undefined) return null;
    return { type: 'mlx-pong', n, open, convs, slow };
  }
  if (v.type === 'mlx-worker') {
    const reason = WORKER_REASONS.find((r) => r === v.reason);
    const attempt = count(v.attempt);
    const open = count(v.open);
    if (reason === undefined || attempt === null || open === null) return null;
    return { type: 'mlx-worker', reason, route: text(v.route), ageMs: count(v.ageMs), attempt, open };
  }
  if (v.type === 'mlx-closing') {
    const convs = ids(v.convs);
    return convs === null ? null : { type: 'mlx-closing', convs };
  }
  return null;
}

export type EngineAction = 'start' | 'stop';

const ENGINE_ACTIONS: readonly EngineAction[] = ['start', 'stop'];

/** The Engine page's start or stop, posted by the panel on the parent port. */
export interface EngineMessage {
  type: 'mlx-engine';
  action: EngineAction;
}

/**
 * `{type: 'mlx-engine', action}` with exactly those two keys and a known action; `invalid` for any other message
 * of that type; null for a message of another type.
 */
export function readEngineMessage(value: unknown): EngineMessage | 'invalid' | null {
  if (typeof value !== 'object' || value === null) return null;
  const v = value as Record<string, unknown>;
  if (v.type !== 'mlx-engine') return null;
  const action = ENGINE_ACTIONS.find((a) => a === v.action);
  if (action === undefined || Object.keys(v).length !== 2) return 'invalid';
  return { type: 'mlx-engine', action };
}

/** The sheet's Show in Finder for a saved debug export, posted by the panel on the parent port. */
export interface RevealMessage {
  type: 'mlx-reveal';
  path: string;
}

/**
 * `{type: 'mlx-reveal', path}` with exactly those two keys and a path of 1 to 4096 characters; `invalid` for any
 * other message of that type; null for a message of another type. The place and name of the file are MAIN's check.
 */
export function readRevealMessage(value: unknown): RevealMessage | 'invalid' | null {
  if (typeof value !== 'object' || value === null) return null;
  const v = value as Record<string, unknown>;
  if (v.type !== 'mlx-reveal') return null;
  if (Object.keys(v).length !== 2 || typeof v.path !== 'string' || v.path.length === 0 || v.path.length > 4096) {
    return 'invalid';
  }
  return { type: 'mlx-reveal', path: v.path };
}

/** Gmail's sign-in, posted by the panel on the parent port: the Google page in the system browser, or the window up. */
export type GmailMessage = { type: 'mlx-gmail'; action: 'open'; url: string } | { type: 'mlx-gmail'; action: 'focus' };

/** The one page `open` may name: Google's OAuth consent page over https, nothing else. */
export function isGoogleAuthUrl(text: string): boolean {
  if (text.length > 4096) return false;
  let url: URL;
  try {
    url = new URL(text);
  } catch {
    return false;
  }
  return (
    url.protocol === 'https:' &&
    url.hostname === 'accounts.google.com' &&
    url.port === '' &&
    url.username === '' &&
    url.password === '' &&
    url.pathname === '/o/oauth2/v2/auth' &&
    url.hash === ''
  );
}

/**
 * `{type: 'mlx-gmail', action: 'open', url}` with a Google consent page, or `{type: 'mlx-gmail', action: 'focus'}`,
 * with exactly those keys; `invalid` for any other message of that type; null for a message of another type.
 */
export function readGmailMessage(value: unknown): GmailMessage | 'invalid' | null {
  if (typeof value !== 'object' || value === null) return null;
  const v = value as Record<string, unknown>;
  if (v.type !== 'mlx-gmail') return null;
  const keys = Object.keys(v).length;
  if (v.action === 'focus' && keys === 2) return { type: 'mlx-gmail', action: 'focus' };
  if (v.action === 'open' && keys === 3 && typeof v.url === 'string' && isGoogleAuthUrl(v.url)) {
    return { type: 'mlx-gmail', action: 'open', url: v.url };
  }
  return 'invalid';
}

/** iMessage's setup, posted by the panel on the parent port: a System Settings privacy pane, or the window up. */
export type IMessageMessage =
  | { type: 'mlx-imessage'; action: 'open'; url: string }
  | { type: 'mlx-imessage'; action: 'focus' };

/** The only System Settings privacy pane URLs `mlx-imessage` `open` may name. */
export const IMESSAGE_PRIVACY_URLS: ReadonlySet<string> = new Set([
  'x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles',
  'x-apple.systempreferences:com.apple.preference.security?Privacy_Automation',
  'x-apple.systempreferences:com.apple.preference.security?Privacy_Contacts',
]);

/** Whether `text` is one of the exact allowed macOS System Settings privacy pane URLs for iMessage. */
export function isIMessagePrivacyUrl(text: string): boolean {
  return IMESSAGE_PRIVACY_URLS.has(text);
}

/**
 * `{type: 'mlx-imessage', action: 'open', url}` with one of {@link IMESSAGE_PRIVACY_URLS}, or
 * `{type: 'mlx-imessage', action: 'focus'}`, with exactly those keys; `invalid` for any other message of that type;
 * null for a message of another type.
 */
export function readIMessageMessage(value: unknown): IMessageMessage | 'invalid' | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const v = value as Record<string, unknown>;
  if (v.type !== 'mlx-imessage') return null;
  const keys = Object.keys(v).length;
  if (v.action === 'focus' && keys === 2) return { type: 'mlx-imessage', action: 'focus' };
  if (v.action === 'open' && keys === 3 && typeof v.url === 'string' && isIMessagePrivacyUrl(v.url)) {
    return { type: 'mlx-imessage', action: 'open', url: v.url };
  }
  return 'invalid';
}

/** MAIN's ping, as the child reads it. */
export function readPing(value: unknown): PingMessage | null {
  if (typeof value !== 'object' || value === null) return null;
  const v = value as Record<string, unknown>;
  const n = count(v.n);
  return v.type === 'mlx-ping' && n !== null ? { type: 'mlx-ping', n } : null;
}

export type AppUpdateAction = 'restart' | 'check' | 'download' | 'seen';

const APP_UPDATE_ACTIONS: readonly AppUpdateAction[] = ['restart', 'check', 'download', 'seen'];

/** The window's update action, posted by the panel on the parent port. */
export interface AppUpdateMessage {
  type: 'mlx-app-update';
  action: AppUpdateAction;
}

/**
 * `{type: 'mlx-app-update', action}` with exactly those two keys and a known action; `invalid` for any other message
 * of that type; null for a message of another type.
 */
export function readAppUpdateMessage(value: unknown): AppUpdateMessage | 'invalid' | null {
  if (typeof value !== 'object' || value === null) return null;
  const v = value as Record<string, unknown>;
  if (v.type !== 'mlx-app-update') return null;
  const action = APP_UPDATE_ACTIONS.find((a) => a === v.action);
  if (action === undefined || Object.keys(v).length !== 2) return 'invalid';
  return { type: 'mlx-app-update', action };
}

export const REMOTE_STATE_MESSAGE = 'mlx-remote-state';
export const REMOTE_PORT_MESSAGE = 'mlx-remote-port';
export const REMOTE_PORT_READY_MESSAGE = 'mlx-remote-port-ready';
export const REMOTE_CALL_MESSAGE = 'mlx-remote-call';
export const REMOTE_REPLY_MESSAGE = 'mlx-remote-reply';

export type RemoteActionName =
  | 'get-state'
  | 'update-host'
  | 'start-pairing'
  | 'cancel-pairing'
  | 'approve-pair-request'
  | 'deny-pair-request'
  | 'revoke-device'
  | 'discover'
  | 'pair-host'
  | 'request-pair'
  | 'cancel-pair-request'
  | 'clear-pair-request'
  | 'add-manual-host'
  | 'forget-host'
  | 'set-token-link'
  | 'connect'
  | 'remote-engine-live'
  | 'remote-engine-series'
  | 'cloudflare-set-up'
  | 'cloudflare-set-up-token'
  | 'cloudflare-sign-in'
  | 'cloudflare-retry'
  | 'cloudflare-pick-account'
  | 'cloudflare-cancel'
  | 'cloudflare-turn-off'
  | 'cloudflare-address';

const REMOTE_CALL_ID_MAX_CHARS = 128;
const CLOUDFLARE_TOKEN_MAX_CHARS = 512;
const REMOTE_ENTITY_ID_MAX_CHARS = 256;

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isValidRemoteEntityId(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= REMOTE_ENTITY_ID_MAX_CHARS;
}

/** MAIN's `{type: 'mlx-remote-port', portId}` carrying a transferred Remote Control client port. */
export interface RemotePortMessage {
  type: typeof REMOTE_PORT_MESSAGE;
  portId: string;
}

/**
 * `{type: 'mlx-remote-port', portId}` with exactly those two keys and a bounded non-empty `portId`;
 * `'invalid'` for any other shape of that type; `null` for a message of another type.
 */
export function readRemotePortMessage(value: unknown): RemotePortMessage | 'invalid' | null {
  if (!isPlainRecord(value)) return null;
  if (value.type !== REMOTE_PORT_MESSAGE) return null;
  if (
    Object.keys(value).length !== 2 ||
    typeof value.portId !== 'string' ||
    value.portId.length === 0 ||
    value.portId.length > REMOTE_CALL_ID_MAX_CHARS
  ) {
    return 'invalid';
  }
  return { type: REMOTE_PORT_MESSAGE, portId: value.portId };
}

/** CONTROL PANEL's `{type: 'mlx-remote-port-ready', portId, ok}` acknowledging one `mlx-remote-port`. */
export interface RemotePortReadyMessage {
  type: typeof REMOTE_PORT_READY_MESSAGE;
  portId: string;
  ok: boolean;
}

/**
 * `{type: 'mlx-remote-port-ready', portId, ok}` with exactly those three keys, a bounded non-empty `portId`, and a
 * boolean `ok`; `'invalid'` for any other shape of that type; `null` for a message of another type.
 */
export function readRemotePortReadyMessage(value: unknown): RemotePortReadyMessage | 'invalid' | null {
  if (!isPlainRecord(value)) return null;
  if (value.type !== REMOTE_PORT_READY_MESSAGE) return null;
  if (
    Object.keys(value).length !== 3 ||
    typeof value.portId !== 'string' ||
    value.portId.length === 0 ||
    value.portId.length > REMOTE_CALL_ID_MAX_CHARS ||
    typeof value.ok !== 'boolean'
  ) {
    return 'invalid';
  }
  return { type: REMOTE_PORT_READY_MESSAGE, portId: value.portId, ok: value.ok };
}

/**
 * MAIN's `{type: 'mlx-remote-state', state}`: the state, unchecked (the runtime validates it); `'invalid'` for another
 * shape of that type; `undefined` for a message of another type.
 */
export function readRemoteStatePost(value: unknown): { state: unknown } | 'invalid' | undefined {
  if (!isPlainRecord(value)) return undefined;
  if (value.type !== REMOTE_STATE_MESSAGE) return undefined;
  if (Object.keys(value).length !== 2 || !('state' in value)) return 'invalid';
  return { state: value.state };
}

/** MAIN's `{type: 'mlx-remote-reply', id, response}` answering one `mlx-remote-call`. */
export interface RemoteReplyPost {
  id: string;
  response: unknown;
}

/**
 * MAIN's `{type: 'mlx-remote-reply', id, response}`: `{id, response}`; `'invalid'` for another shape of that type;
 * `undefined` for a message of another type.
 */
export function readRemoteReplyPost(value: unknown): RemoteReplyPost | 'invalid' | undefined {
  if (!isPlainRecord(value)) return undefined;
  if (value.type !== REMOTE_REPLY_MESSAGE) return undefined;
  if (
    Object.keys(value).length !== 3 ||
    typeof value.id !== 'string' ||
    value.id.length === 0 ||
    value.id.length > REMOTE_CALL_ID_MAX_CHARS ||
    !('response' in value)
  ) {
    return 'invalid';
  }
  return { id: value.id, response: value.response };
}

/** A Remote Access action posted by the panel to MAIN on the parent port. */
export interface RemoteCallMessage {
  type: typeof REMOTE_CALL_MESSAGE;
  id: string;
  request: Record<string, unknown> & { action: RemoteActionName };
}

function isValidRemoteActionRequest(value: unknown): value is Record<string, unknown> & { action: RemoteActionName } {
  if (!isPlainRecord(value)) return false;
  const keys = Object.keys(value).length;
  switch (value.action) {
    case 'get-state':
    case 'cancel-pairing':
    case 'discover':
    case 'cloudflare-set-up':
    case 'cloudflare-sign-in':
    case 'cloudflare-retry':
    case 'cloudflare-cancel':
    case 'cloudflare-turn-off':
    case 'cloudflare-address':
      return keys === 1;
    case 'cloudflare-set-up-token':
      return (
        keys === 2 &&
        typeof value.token === 'string' &&
        value.token.length > 0 &&
        value.token.length <= CLOUDFLARE_TOKEN_MAX_CHARS
      );
    case 'cloudflare-pick-account':
      return keys === 2 && isValidRemoteEntityId(value.accountId);
    case 'cancel-pair-request':
    case 'clear-pair-request':
      return keys === 2 && isValidRemoteEntityId(value.id);
    case 'approve-pair-request':
      return (
        keys === 3 && isValidRemoteEntityId(value.id) && (value.scope === 'inference' || value.scope === 'control')
      );
    case 'deny-pair-request':
      return keys === 2 && isValidRemoteEntityId(value.id);
    case 'remote-engine-live':
      return keys === 1 || (keys === 2 && isValidRemoteEntityId(value.hostId));
    case 'remote-engine-series':
      return (
        (keys === 4 || (keys === 5 && isValidRemoteEntityId(value.hostId))) &&
        typeof value.from === 'number' &&
        typeof value.to === 'number' &&
        typeof value.bucketMs === 'number' &&
        Number.isSafeInteger(value.from) &&
        Number.isSafeInteger(value.to) &&
        Number.isSafeInteger(value.bucketMs) &&
        value.bucketMs > 0 &&
        value.from <= value.to
      );
    case 'revoke-device':
      return (
        keys === 2 &&
        typeof value.deviceId === 'string' &&
        value.deviceId.length > 0 &&
        value.deviceId.length <= REMOTE_ENTITY_ID_MAX_CHARS
      );
    case 'forget-host':
      return (
        keys === 2 &&
        typeof value.hostId === 'string' &&
        value.hostId.length > 0 &&
        value.hostId.length <= REMOTE_ENTITY_ID_MAX_CHARS
      );
    case 'set-token-link':
      return keys === 3 && isValidRemoteEntityId(value.hostId) && readRemoteTokenLink(value.link) !== 'invalid';
    case 'update-host':
    case 'start-pairing':
    case 'pair-host':
    case 'request-pair':
    case 'add-manual-host':
    case 'connect':
      return keys === 2 && isPlainRecord(value.payload);
    default:
      return false;
  }
}

/**
 * `{type: 'mlx-remote-call', id, request}` with exactly those three keys, a bounded non-empty id, and a known remote
 * action request shape; `'invalid'` for any other message of that type; `null` for a message of another type.
 */
export function readRemoteCallMessage(value: unknown): RemoteCallMessage | 'invalid' | null {
  if (!isPlainRecord(value)) return null;
  if (value.type !== REMOTE_CALL_MESSAGE) return null;
  if (
    Object.keys(value).length !== 3 ||
    typeof value.id !== 'string' ||
    value.id.length === 0 ||
    value.id.length > REMOTE_CALL_ID_MAX_CHARS ||
    !isValidRemoteActionRequest(value.request)
  ) {
    return 'invalid';
  }
  return { type: REMOTE_CALL_MESSAGE, id: value.id, request: value.request };
}

export const ONEPASSWORD_CALL_MESSAGE = 'mlx-onepassword';
export const ONEPASSWORD_REPLY_MESSAGE = 'mlx-onepassword-reply';
export const ONEPASSWORD_CANCEL_MESSAGE = 'mlx-onepassword-cancel';

/** The panel's `{type: 'mlx-onepassword', id, request}`: one call MAIN relays to the 1Password helper. */
export interface OnePasswordCallMessage {
  type: typeof ONEPASSWORD_CALL_MESSAGE;
  id: string;
  request: RelayRequest;
}

/**
 * `{type: 'mlx-onepassword', id, request}` with exactly those three keys, a bounded non-empty id and a relay op the
 * Control Panel may ask for; `'invalid'` for any other message of that type (an op only MAIN may send included);
 * `null` for a message of another type.
 */
export function readOnePasswordCallMessage(value: unknown): OnePasswordCallMessage | 'invalid' | null {
  if (!isPlainRecord(value)) return null;
  if (value.type !== ONEPASSWORD_CALL_MESSAGE) return null;
  const request = readRelayRequest(value.request);
  if (
    Object.keys(value).length !== 3 ||
    typeof value.id !== 'string' ||
    value.id.length === 0 ||
    value.id.length > REMOTE_CALL_ID_MAX_CHARS ||
    request === null
  ) {
    return 'invalid';
  }
  return { type: ONEPASSWORD_CALL_MESSAGE, id: value.id, request };
}

/**
 * The panel's `{type: 'mlx-onepassword-cancel', id}`: nobody waits for its call `id` any more. `{id}` with exactly those
 * two keys and a bounded non-empty id; `'invalid'` for another shape of that type; `null` for a message of another type.
 */
export function readOnePasswordCancelMessage(value: unknown): { id: string } | 'invalid' | null {
  if (!isPlainRecord(value)) return null;
  if (value.type !== ONEPASSWORD_CANCEL_MESSAGE) return null;
  if (
    Object.keys(value).length !== 2 ||
    typeof value.id !== 'string' ||
    value.id.length === 0 ||
    value.id.length > REMOTE_CALL_ID_MAX_CHARS
  ) {
    return 'invalid';
  }
  return { id: value.id };
}

/** MAIN's `{type: 'mlx-onepassword-reply', id, reply}`; the reply is checked where it is used. */
export interface OnePasswordReplyPost {
  id: string;
  reply: unknown;
}

/**
 * MAIN's `{type: 'mlx-onepassword-reply', id, reply}`: `{id, reply}`; `'invalid'` for another shape of that type;
 * `undefined` for a message of another type.
 */
export function readOnePasswordReplyPost(value: unknown): OnePasswordReplyPost | 'invalid' | undefined {
  if (!isPlainRecord(value)) return undefined;
  if (value.type !== ONEPASSWORD_REPLY_MESSAGE) return undefined;
  if (
    Object.keys(value).length !== 3 ||
    typeof value.id !== 'string' ||
    value.id.length === 0 ||
    value.id.length > REMOTE_CALL_ID_MAX_CHARS ||
    !('reply' in value)
  ) {
    return 'invalid';
  }
  return { id: value.id, reply: value.reply };
}

export const PEEK_SAVES_MESSAGE = 'mlx-peek-saves';
/** At most this many saves MAIN keeps for the next panel; past it the oldest goes. */
export const PEEK_SAVES_MAX = 16;

/**
 * MAIN's `{type: 'mlx-peek-saves', saves}`: Saves and Makes 1Password finished whose login no panel's Password book said
 * it took (the panel that asked was gone, or went before its book wrote it), each `{account, saved}`, for this panel's
 * Password book. Each one is checked where it is used.
 */
export interface PeekSavesPost {
  saves: unknown[];
}

/**
 * MAIN's `{type: 'mlx-peek-saves', saves}`: `{saves}` with 1 to {@link PEEK_SAVES_MAX} entries; `'invalid'` for another
 * shape of that type; `undefined` for a message of another type.
 */
export function readPeekSavesPost(value: unknown): PeekSavesPost | 'invalid' | undefined {
  if (!isPlainRecord(value)) return undefined;
  if (value.type !== PEEK_SAVES_MESSAGE) return undefined;
  const { saves } = value;
  if (Object.keys(value).length !== 2 || !Array.isArray(saves) || saves.length < 1 || saves.length > PEEK_SAVES_MAX) {
    return 'invalid';
  }
  return { saves: [...saves] };
}

export const PEEK_KEPT_MESSAGE = 'mlx-peek-kept';

/**
 * The panel's `{type: 'mlx-peek-kept', account, vaultId, itemId}`: its Password book is done with a login MAIN said
 * 1Password saved (a Save or Make reply, or one of MAIN's late saves), so MAIN keeps it for the next panel no longer.
 */
export interface PeekKeptMessage {
  account: string;
  vaultId: string;
  itemId: string;
}

/** `{account, vaultId, itemId}`; `'invalid'` for another shape of that type; `null` for a message of another type. */
export function readPeekKeptMessage(value: unknown): PeekKeptMessage | 'invalid' | null {
  if (!isPlainRecord(value)) return null;
  if (value.type !== PEEK_KEPT_MESSAGE) return null;
  const { account, vaultId, itemId } = value;
  if (Object.keys(value).length !== 4 || !isHelperAccount(account) || !isHelperId(vaultId) || !isHelperId(itemId)) {
    return 'invalid';
  }
  return { account, vaultId, itemId };
}

export const PEEK_CALL_MESSAGE = 'mlx-peek';
export const PEEK_REPLY_MESSAGE = 'mlx-peek-reply';

/**
 * How long the panel waits for MAIN's answer to one Peek call: past MAIN's longest wait, a Make (the username ask, the
 * save, the frame's answer), so an answer that says where a login was saved always lands. It only bounds the calls in
 * flight if MAIN never answers.
 */
export const PEEK_CALL_CAP_MS = USERNAME_ASK_MS + SAVE_WAIT_MS + FRAME_ANSWER_MS + 15_000;

/** The panel's `{type: 'mlx-peek', id, request}`: one Peek sign-in call for MAIN's coordinator. */
export interface PeekCallMessage {
  type: typeof PEEK_CALL_MESSAGE;
  id: string;
  request: PeekRequest;
}

/**
 * `{type: 'mlx-peek', id, request}` with exactly those three keys, a bounded non-empty id and a request MAIN's reader
 * takes; `'invalid'` for any other message of that type; `null` for a message of another type.
 */
export function readPeekCallMessage(value: unknown): PeekCallMessage | 'invalid' | null {
  if (!isPlainRecord(value)) return null;
  if (value.type !== PEEK_CALL_MESSAGE) return null;
  const request = readPeekRequest(value.request);
  if (
    Object.keys(value).length !== 3 ||
    typeof value.id !== 'string' ||
    value.id.length === 0 ||
    value.id.length > REMOTE_CALL_ID_MAX_CHARS ||
    request === null
  ) {
    return 'invalid';
  }
  return { type: PEEK_CALL_MESSAGE, id: value.id, request };
}

/** MAIN's `{type: 'mlx-peek-reply', id, reply}`; the reply is checked where it is used. */
export interface PeekReplyPost {
  id: string;
  reply: unknown;
}

/**
 * MAIN's `{type: 'mlx-peek-reply', id, reply}`: `{id, reply}`; `'invalid'` for another shape of that type; `undefined`
 * for a message of another type.
 */
export function readPeekReplyPost(value: unknown): PeekReplyPost | 'invalid' | undefined {
  if (!isPlainRecord(value)) return undefined;
  if (value.type !== PEEK_REPLY_MESSAGE) return undefined;
  if (
    Object.keys(value).length !== 3 ||
    typeof value.id !== 'string' ||
    value.id.length === 0 ||
    value.id.length > REMOTE_CALL_ID_MAX_CHARS ||
    !('reply' in value)
  ) {
    return 'invalid';
  }
  return { id: value.id, reply: value.reply };
}
