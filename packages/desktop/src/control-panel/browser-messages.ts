/**
 * The agent-tab envelopes on the Control Panel's parent port (`dashboard/src/chat/browser/main-wire.ts`): the Control
 * Panel calls an op and may abort it, MAIN replies and tells tab state changes. Each reader takes exactly its keys.
 * MAIN reads a call field by field, since its agent tabs trust the request; a reply passes through unread, for the
 * Control Panel's own reply reader, beside MAIN's `admitted` and `tab`. Also the Control Panel's half of the calls
 * ({@link createPanelBrowser}): a timer per call, and MAIN's answer or none. Electron-free and free of dashboard values:
 * MAIN's broker and the Control Panel both import it, and a test pins the words to the wire contract.
 */

import type {
  AgentTabAnswer,
  AgentTabEvent,
  AgentTabOp,
  AgentTabReply,
  AgentTabRequest,
  BrowserControl,
  RefSeen,
} from '@mlx-node/dashboard';

import {
  AGENT_TAB_ID_MAX_CHARS,
  BROWSER_KEYS,
  EVENT_OWNERS_MAX,
  ITEM_NAME_MAX_CHARS,
  ITEM_ROLE_MAX_CHARS,
  opBudgetMs,
} from '../main/agent-tabs/limits.js';

export const BROWSER_CALL_MESSAGE = 'mlx-browser-call';
export const BROWSER_REPLY_MESSAGE = 'mlx-browser-reply';
export const BROWSER_EVENT_MESSAGE = 'mlx-browser-event';
export const BROWSER_ABORT_MESSAGE = 'mlx-browser-abort';

/** The Control Panel waits for a reply this long past MAIN's budget for the op. */
export const PANEL_WAIT_EXTRA_MS = 5_000;

/** A conversation id and an owner id: 1-128 characters. */
const NAME_MAX_CHARS = 128;
/** The longest address `browser_open` reads, and the longest origin a grant names. */
const URL_MAX_CHARS = 2_048;
/** The longest text `browser_type` reads, in code points (`args.ts` counts them so). */
const TEXT_MAX_CODE_POINTS = 2_000;
/** Refs are `e1` to `e999999`. */
const REF_MAX = 999_999;

type Fields = Record<string, unknown>;

function exact(value: unknown, keys: readonly string[]): Fields | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const own = Object.keys(value);
  if (own.length !== keys.length || !keys.every((key) => Object.hasOwn(value, key))) return null;
  return value as Fields;
}

function fieldOf(value: unknown, key: 'type' | 'kind'): unknown {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined;
  return (value as Fields)[key];
}

/** 1-128 characters of `A-Z a-z 0-9 . _ : -`. */
export function isBrowserCallId(value: unknown): value is string {
  if (typeof value !== 'string' || value.length === 0 || value.length > AGENT_TAB_ID_MAX_CHARS) return false;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    const ok =
      (code >= 0x30 && code <= 0x39) ||
      (code >= 0x41 && code <= 0x5a) ||
      (code >= 0x61 && code <= 0x7a) ||
      code === 0x2e ||
      code === 0x5f ||
      code === 0x3a ||
      code === 0x2d;
    if (!ok) return false;
  }
  return true;
}

function isText(value: unknown, min: number, max: number): value is string {
  return typeof value === 'string' && value.length >= min && value.length <= max;
}

function isTypedText(value: unknown): value is string {
  if (typeof value !== 'string' || value.length > TEXT_MAX_CODE_POINTS * 2) return false;
  let n = 0;
  for (const _ of value) n += 1;
  return n <= TEXT_MAX_CODE_POINTS;
}

function isRef(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 1 && value <= REF_MAX;
}

/** A stop generation: 0 before any Stop or close. */
function isGen(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

/** The number MAIN gave an agent tab: from 1. */
function isTab(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 1;
}

function isKey(value: unknown): boolean {
  return (BROWSER_KEYS as readonly unknown[]).includes(value);
}

/** The item the model was shown for a ref, or null for none; undefined for another shape. */
function readSeen(value: unknown): RefSeen | null | undefined {
  if (value === null) return null;
  const seen = exact(value, ['role', 'name']);
  if (seen === null || !isText(seen.role, 1, ITEM_ROLE_MAX_CHARS) || !isText(seen.name, 0, ITEM_NAME_MAX_CHARS)) {
    return undefined;
  }
  return { role: seen.role, name: seen.name };
}

function readOp(value: unknown): AgentTabOp | null {
  const kind = fieldOf(value, 'kind');
  switch (kind) {
    case 'snapshot':
    case 'read':
    case 'screenshot':
    case 'back':
    case 'release':
    case 'end':
    case 'close':
      return exact(value, ['kind']) === null ? null : { kind };
    case 'open': {
      const op = exact(value, ['kind', 'url']);
      return op !== null && isText(op.url, 1, URL_MAX_CHARS) ? { kind, url: op.url } : null;
    }
    case 'scroll': {
      const op = exact(value, ['kind', 'direction']);
      return op !== null && (op.direction === 'down' || op.direction === 'up')
        ? { kind, direction: op.direction }
        : null;
    }
    case 'click': {
      const op = exact(value, ['kind', 'ref', 'origin', 'tab', 'seen']);
      if (op === null || !isRef(op.ref) || !isText(op.origin, 1, URL_MAX_CHARS) || !isTab(op.tab)) return null;
      const seen = readSeen(op.seen);
      return seen === undefined ? null : { kind, ref: op.ref, origin: op.origin, tab: op.tab, seen };
    }
    case 'type': {
      const op = exact(value, ['kind', 'ref', 'text', 'press', 'origin', 'tab', 'seen']);
      if (op === null || !isRef(op.ref) || !isTypedText(op.text)) return null;
      if (op.press !== null && op.press !== 'Enter' && op.press !== 'Tab') return null;
      if (!isText(op.origin, 1, URL_MAX_CHARS) || !isTab(op.tab)) return null;
      const seen = readSeen(op.seen);
      if (seen === undefined) return null;
      return { kind, ref: op.ref, text: op.text, press: op.press, origin: op.origin, tab: op.tab, seen };
    }
    case 'press': {
      const op = exact(value, ['kind', 'key', 'origin', 'tab']);
      if (op === null || !isKey(op.key) || !isText(op.origin, 1, URL_MAX_CHARS) || !isTab(op.tab)) return null;
      return { kind, key: op.key as Extract<AgentTabOp, { kind: 'press' }>['key'], origin: op.origin, tab: op.tab };
    }
    default:
      return null;
  }
}

/** One op request, every field checked; null for any other shape. */
export function readAgentTabRequest(value: unknown): AgentTabRequest | null {
  const r = exact(value, ['conv', 'mode', 'owner', 'gen', 'op']);
  if (r === null || !isText(r.conv, 1, NAME_MAX_CHARS) || !isText(r.owner, 1, NAME_MAX_CHARS)) return null;
  if ((r.mode !== 'chat' && r.mode !== 'work') || !isGen(r.gen)) return null;
  const op = readOp(r.op);
  return op === null ? null : { conv: r.conv, mode: r.mode, owner: r.owner, gen: r.gen, op };
}

/** `{type: 'mlx-browser-call', id, request}`; `invalid` for another shape of that type; null for another type. */
export function readBrowserCallMessage(value: unknown): { id: string; request: AgentTabRequest } | 'invalid' | null {
  if (fieldOf(value, 'type') !== BROWSER_CALL_MESSAGE) return null;
  const m = exact(value, ['type', 'id', 'request']);
  if (m === null || !isBrowserCallId(m.id)) return 'invalid';
  const request = readAgentTabRequest(m.request);
  return request === null ? 'invalid' : { id: m.id, request };
}

/** `{type: 'mlx-browser-abort', id}`; `invalid` for another shape of that type; null for another type. */
export function readBrowserAbortMessage(value: unknown): { id: string } | 'invalid' | null {
  if (fieldOf(value, 'type') !== BROWSER_ABORT_MESSAGE) return null;
  const m = exact(value, ['type', 'id']);
  return m !== null && isBrowserCallId(m.id) ? { id: m.id } : 'invalid';
}

/**
 * `{type: 'mlx-browser-reply', id, reply, admitted, tab}`, the reply unread; `invalid` for another shape of that type;
 * null for another type.
 */
export function readBrowserReplyMessage(
  value: unknown,
): { id: string; reply: unknown; admitted: boolean; tab: number | null } | 'invalid' | null {
  if (fieldOf(value, 'type') !== BROWSER_REPLY_MESSAGE) return null;
  const m = exact(value, ['type', 'id', 'reply', 'admitted', 'tab']);
  if (m === null || !isBrowserCallId(m.id) || typeof m.admitted !== 'boolean') return 'invalid';
  if (m.tab !== null && !isTab(m.tab)) return 'invalid';
  return { id: m.id, reply: m.reply, admitted: m.admitted, tab: m.tab };
}

/** The owners a Stop or close names: at most {@link EVENT_OWNERS_MAX} owner ids. */
function readOwners(value: unknown): string[] | null {
  if (!Array.isArray(value) || value.length > EVENT_OWNERS_MAX) return null;
  const owners: string[] = [];
  for (const owner of value as unknown[]) {
    if (!isText(owner, 1, NAME_MAX_CHARS)) return null;
    owners.push(owner);
  }
  return owners;
}

function readEvent(value: unknown): AgentTabEvent | null {
  const kind = fieldOf(value, 'kind');
  if (kind === 'closed' || kind === 'stop') {
    const e = exact(value, ['conv', 'kind', 'gen', 'owners']);
    if (e === null || !isText(e.conv, 1, NAME_MAX_CHARS) || !isGen(e.gen)) return null;
    const owners = readOwners(e.owners);
    return owners === null ? null : { conv: e.conv, kind, gen: e.gen, owners };
  }
  if (kind !== 'state') return null;
  const e = exact(value, ['conv', 'kind', 'state', 'gen']);
  if (e === null || !isText(e.conv, 1, NAME_MAX_CHARS) || !isGen(e.gen)) return null;
  const state = e.state;
  if (state !== 'driving' && state !== 'user' && state !== 'stopped' && state !== 'idle') return null;
  return { conv: e.conv, kind, state, gen: e.gen };
}

/** `{type: 'mlx-browser-event', event}`; `invalid` for another shape of that type; null for another type. */
export function readBrowserEventMessage(value: unknown): { event: AgentTabEvent } | 'invalid' | null {
  if (fieldOf(value, 'type') !== BROWSER_EVENT_MESSAGE) return null;
  const m = exact(value, ['type', 'event']);
  const event = m === null ? null : readEvent(m.event);
  return event === null ? 'invalid' : { event };
}

export interface PanelBrowser {
  /** For the dashboard runtime's `browserControl`. */
  control: BrowserControl;
  /** MAIN's reply: ends the call of that id; an id with no open call is dropped. */
  reply(id: string, reply: unknown, admitted: boolean, tab: number | null): void;
  event(event: AgentTabEvent): void;
  /** The panel is closing: every open call and every later one resolves to null (no answer of MAIN). */
  close(): void;
}

/**
 * The Control Panel's calls to MAIN's agent tabs. `post` sends one envelope on the parent port and throws when the
 * channel is gone. Each call waits for its reply for MAIN's budget plus {@link PANEL_WAIT_EXTRA_MS}; past it MAIN is
 * told to abort the op and the call resolves to null, as one not sent does: only MAIN's reply is an answer.
 * `abort` only tells MAIN, which answers `stopped`.
 */
export function createPanelBrowser(post: (message: unknown) => void): PanelBrowser {
  const pending = new Map<
    string,
    { resolve: (answer: AgentTabAnswer | null) => void; timer: ReturnType<typeof setTimeout> }
  >();
  const listeners = new Set<(event: AgentTabEvent) => void>();
  let closed = false;

  const tryPost = (message: unknown): boolean => {
    try {
      post(message);
      return true;
    } catch {
      return false;
    }
  };

  const control: BrowserControl = {
    call(id, request) {
      if (closed || !isBrowserCallId(id) || pending.has(id)) return Promise.resolve(null);
      return new Promise<AgentTabAnswer | null>((resolve) => {
        const timer = setTimeout(
          () => {
            if (!pending.delete(id)) return;
            tryPost({ type: BROWSER_ABORT_MESSAGE, id });
            resolve(null);
          },
          opBudgetMs(request.op) + PANEL_WAIT_EXTRA_MS,
        );
        timer.unref?.();
        pending.set(id, { resolve, timer });
        if (!tryPost({ type: BROWSER_CALL_MESSAGE, id, request }) && pending.delete(id)) {
          clearTimeout(timer);
          resolve(null);
        }
      });
    },
    abort(id) {
      if (pending.has(id)) tryPost({ type: BROWSER_ABORT_MESSAGE, id });
    },
    onEvent(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };

  return {
    control,
    reply(id, reply, admitted, tab) {
      const open = pending.get(id);
      if (open === undefined) return;
      pending.delete(id);
      clearTimeout(open.timer);
      open.resolve({ reply: reply as AgentTabReply, admitted, tab });
    },
    event(event) {
      for (const listener of listeners) {
        try {
          listener(event);
        } catch {
          // One listener's failure is its own; the others still hear the event.
        }
      }
    },
    close() {
      closed = true;
      const open = [...pending.values()];
      pending.clear();
      for (const call of open) {
        clearTimeout(call.timer);
        call.resolve(null);
      }
    },
  };
}
