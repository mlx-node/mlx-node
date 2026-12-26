/**
 * Permission answers. A "reject" answer ends the agent's whole turn, so Chat approves every call that can only reach
 * the `mlx_web`, `mlx_gmail` and `mlx_logins` servers and rejects only what must stop the answer. Once a Chat or Work
 * conversation has read mail, each of its `mlx_web` calls waits for the user ({@link WebAsk}) while the Gmail setting
 * asks before web search: an email is untrusted text, and a call could carry mail text to a provider. Work allows
 * `mlx_gmail` reads and drafts ({@link gmailCall}), `mlx_logins` calls ({@link workLoginsAnswer}) and valid `mlx_web`
 * calls ({@link decideWorkWebPermission}) with no card. `mlx_browser` calls are decided by
 * {@link decideBrowserPermission} in both modes. Personal never opens a card ({@link decidePersonalPermission}).
 * Options are always chosen by exact `optionId`, never by kind: the agent offers `enable-always-approve` with kind
 * `allow_once`.
 */

import { posix, win32 } from 'node:path';

import { mcpOutputText } from '../../agent-sessions/mcp-output.js';
import type { TranscriptEntry } from '../../agent-sessions/types.js';
import type { PermissionRequest, PromptResultFacts } from '../acp/messages.js';
import { parsePages, PDF_READER_PAGES } from '../attachment-rule.js';
import {
  BROWSER_TOOL_PREFIX,
  isLoopbackHostname,
  readBrowserArgs,
  type BrowserCall,
  type BrowserToolName,
} from '../browser/args.js';
import { BROWSER_ERROR_SENTENCES } from '../browser/result-text.js';
import { parseIMessageResultText } from '../imessage/result-text.js';
import { redactText } from '../redact.js';
import type {
  BrowserInteraction,
  ChatMode,
  CommandFlag,
  PermissionInteraction,
  PermissionMode,
  PlanInteraction,
  TurnOutcome,
  WebInteraction,
} from '../types.js';
import { agentPath, commandFlags, landsOutside, pathFlags, type WorkPlace } from './command-flags.js';
import { READ_PDF_WORKFLOW } from './pdf-tool.js';
import {
  ALLOW_EDITS_SESSION_OPTION_ID,
  ALLOW_ONCE_OPTION_ID,
  ALWAYS_ALLOW_OPTION_ID,
  BROWSER_TOOL_KEYS,
  ENABLE_ALWAYS_APPROVE_OPTION_ID,
  GMAIL_TOOL_KEYS,
  IMESSAGE_TOOL_KEYS,
  LOGINS_TOOL_KEYS,
  REJECT_ONCE_OPTION_ID,
  isWorkGuardHook,
  WEB_TOOL_KEYS,
} from './profiles.js';
import { isWinPath } from './roots.js';
import { readToolInputText, webInputKeys, webInputOptions } from './tool-input.js';
import { visibleText } from './visible-text.js';

/** Approvals per Chat turn (web calls and wrong guesses together); the next request ends the turn as `tool-loop`. */
export const CHAT_PERMISSIONS_PER_TURN_MAX = 8;

/** `mlx_gmail` calls per Chat turn, counted apart: one search and a read per thread passes 8 on an ordinary inbox. */
export const CHAT_GMAIL_CALLS_PER_TURN_MAX = 32;

/** `mlx_imessage` calls per Chat turn, counted apart: listing, searching and reading chats passes 8 quickly. */
export const CHAT_IMESSAGE_CALLS_PER_TURN_MAX = 32;

/** `mlx_browser` calls per Chat turn, counted apart: a sign-in alone is 6-12 acting calls. */
export const CHAT_BROWSER_CALLS_PER_TURN_MAX = 40;

/**
 * What the model is told, as the user's message, when the user did not allow a web call of a conversation that read
 * mail. The page keeps copies (`gmail-strings.ts`): the web row reads "not sent" and the note gets no row of its own.
 */
export const WEB_SEARCH_DENIED_NOTE = 'The user did not allow this web search. Do not try it again. Answer without it.';
export const WEB_FETCH_DENIED_NOTE =
  'The user did not allow opening this page. Do not try it again. Answer without it.';

/** The Gmail tools whose results hold mail text. */
const MAIL_READ_TOOLS: readonly string[] = ['mlx_gmail__gmail_search', 'mlx_gmail__gmail_read'];

/** The iMessage tools whose results hold private message or chat text. */
const IMESSAGE_READ_TOOLS: readonly string[] = [
  'mlx_imessage__list_chats',
  'mlx_imessage__get_messages',
  'mlx_imessage__search_messages',
];

export type PermissionAnswer = { outcome: 'selected'; optionId: string } | { outcome: 'cancelled' };

/** Why the host ended or will end a turn; mapped to the outcome when the prompt reply arrives. */
export type TurnEndCause =
  | 'cancelled'
  | 'tool-refused'
  | 'arguments-unreadable'
  | 'tool-loop'
  | 'turn-timeout'
  | 'inference-lost'
  | 'denied'
  /** The Control Panel closed during the turn. */
  | 'app-closed'
  /** The agent said it has no model it can use (`model_auto_switched` with no new id). */
  | 'no-model'
  /** Work: a call matched a never-allow rule once more than an answer may (`NEVER_PER_TURN_MAX`); it got a plain deny. */
  | 'never-loop';

/** The outcome a recorded cause ends the turn with. */
export function causeOutcome(cause: TurnEndCause): TurnOutcome {
  return cause === 'app-closed' ? 'interrupted' : cause;
}

type RefusalCause = 'tool-refused' | 'arguments-unreadable';

export type ChatPermissionDecision =
  | { kind: 'approve'; answer: PermissionAnswer; row: 6 | 7 }
  /**
   * An `mlx_browser` call of a session that has the server: row 10 allows (the host mints its grant first), row 11
   * opens a card, row 12 refuses a site the user did not allow in this turn with its note. `call` null: the server
   * answers `bad-request` itself.
   */
  | { kind: 'browser'; decision: BrowserDecision; call: BrowserCall | null; row: 10 | 11 | 12 }
  /** Answered `reject-once` (or `cancelled` when not offered); the agent ends the turn itself. */
  | {
      kind: 'reject';
      answer: PermissionAnswer;
      cause: RefusalCause;
      cancelTurn: boolean;
      row: 2 | 3 | 8;
    }
  /** Answered `cancelled`, then `session/cancel`. */
  | { kind: 'cancel'; answer: PermissionAnswer; cause: 'tool-refused' | 'tool-loop'; cancelTurn: true; row: 1 | 2 | 4 }
  /** A web call of a conversation that read mail: the user allows it once, or not (the turn goes on with a note). */
  | { kind: 'ask'; ask: WebAsk; row: 9 };

/** A web call that waits for the user: the tool, the provider it reaches, and every argument the tool receives. */
export interface WebAsk {
  tool: 'search' | 'fetch';
  provider: string;
  input: Record<string, unknown>;
}

export interface ChatPermissionContext {
  /** The request names a Chat session of this host whose guard passed. */
  sessionGuarded: boolean;
  /** Approvals already given in this turn, `mlx_gmail` calls excepted. */
  approvals: number;
  /** `mlx_gmail` calls already approved in this turn. */
  gmailApprovals: number;
  /** `mlx_imessage` calls already approved in this turn. */
  imessageApprovals?: number;
  /** `mlx_browser` calls already decided in this turn. */
  browserApprovals?: number;
  /** The session has `mlx_browser`: the facts of a browser call's decision. Null: it has not. */
  browser?: BrowserPermissionContext | null;
  /** The conversation has Gmail search or read results in its context (this run or its history). */
  mailRead: boolean;
  /** The Gmail setting: a web call after a mail read waits for the user. */
  askBeforeWeb: boolean;
  /** The session's `mlx_web` providers; `none` when a keyed provider has no key. DuckDuckGo needs none. */
  web: { search: string; fetch: string };
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function hasExactKeys(value: Record<string, unknown>, keys: readonly string[]): boolean {
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((k) => Object.hasOwn(value, k));
}

const CALL_KEYS = ['variant', 'tool_name', 'tool_input'] as const;

/**
 * What the tool receives after an allow: `object` is that object; `none` is no arguments (or `{}`), which the tool
 * answers with `bad-request`; `unreadable` is a text that could still become an object the app cannot read the same way.
 * Only `web_fetch` has a rule on its input (the `mlx_web` server checks its address against the ledger), so only its
 * `unreadable` text is refused; any other tool gets the same answer as for an object.
 */
export type WebToolInput =
  | { kind: 'object'; value: Record<string, unknown> }
  | { kind: 'none' }
  | { kind: 'unreadable' };

export interface WebCallShape {
  shape: 'use_tool' | 'direct';
  toolName: string;
  input: WebToolInput;
}

/** The agent sends a direct call's non-object input as no arguments, and `use_tool` reads a text again: see tool-input.ts. */
function toolInputOf(shape: WebCallShape['shape'], toolName: string, raw: unknown): WebToolInput {
  if (isPlainObject(raw)) return { kind: 'object', value: raw };
  if (shape === 'direct' || typeof raw !== 'string') return { kind: 'none' };
  const read = readToolInputText(raw, webInputKeys(toolName), undefined, webInputOptions(toolName));
  if (read.kind === 'object') return read;
  return read.kind === 'not-object' ? { kind: 'none' } : { kind: 'unreadable' };
}

/** The tools a direct call of Chat and Work may name: the two web, three Gmail, four iMessage, two sign-in and nine browser tools. */
const DIRECT_TOOL_KEYS: readonly string[] = [
  ...WEB_TOOL_KEYS,
  ...GMAIL_TOOL_KEYS,
  ...IMESSAGE_TOOL_KEYS,
  ...LOGINS_TOOL_KEYS,
  ...BROWSER_TOOL_KEYS,
];

/**
 * Call shape A (through `use_tool`) or B (a direct `mlx_web__…`, `mlx_gmail__…`, `mlx_logins__…` or `mlx_browser__…`
 * call) with what its tool receives, or null for anything else: a shell or edit request, any non-MCP tool, the
 * `tool_input_file` / `file` forms, any extra key. `directKeys`: the tools a direct call may name.
 */
export function webCallShape(
  req: PermissionRequest,
  directKeys: readonly string[] = DIRECT_TOOL_KEYS,
): WebCallShape | null {
  const raw = req.rawInput;
  if (req.tool === null || !isPlainObject(raw) || !hasExactKeys(raw, CALL_KEYS)) return null;
  if (typeof raw.tool_name !== 'string') return null;
  if (req.tool.name === 'use_tool' && raw.variant === 'UseTool') {
    return {
      shape: 'use_tool',
      toolName: raw.tool_name,
      input: toolInputOf('use_tool', raw.tool_name, raw.tool_input),
    };
  }
  const direct = req.tool.name;
  if (
    direct !== null &&
    directKeys.includes(direct) &&
    req.tool.namespace === 'mcp' &&
    raw.variant === 'MCPTool' &&
    raw.tool_name === direct
  ) {
    return { shape: 'direct', toolName: raw.tool_name, input: toolInputOf('direct', raw.tool_name, raw.tool_input) };
  }
  return null;
}

/** A call, in either shape, of `gmail_search` or `gmail_read`: its result is mail text. */
export function mailReadCall(req: PermissionRequest): boolean {
  const call = webCallShape(req);
  return call !== null && MAIL_READ_TOOLS.includes(call.toolName);
}

/**
 * Whether a live `tool_call` or `tool_call_update` is a Gmail search/read call or carries a Gmail search/read result
 * (covers `mlx_gmail` calls that skipped ACP permission through a saved MCP grant).
 */
export function updateReadsMail(update: Record<string, unknown>): boolean {
  const kind = update.sessionUpdate;
  if (kind !== 'tool_call' && kind !== 'tool_call_update') return false;
  const meta = isPlainObject(update._meta) ? update._meta : null;
  const tool = meta !== null && isPlainObject(meta['x.ai/tool']) ? meta['x.ai/tool'] : null;
  const toolName = tool !== null && typeof tool.name === 'string' ? tool.name : null;
  if (toolName !== null && MAIL_READ_TOOLS.includes(toolName)) return true;
  const rawInput = isPlainObject(update.rawInput) ? update.rawInput : null;
  if (rawInput !== null && typeof rawInput.tool_name === 'string' && MAIL_READ_TOOLS.includes(rawInput.tool_name)) {
    return true;
  }
  const output = mcpOutputText(update.rawOutput);
  if (output !== null && (output.text.startsWith('GMAIL_SEARCH ') || output.text.startsWith('GMAIL_THREAD '))) {
    return true;
  }
  if (Array.isArray(update.content)) {
    for (const block of update.content) {
      if (!isPlainObject(block)) continue;
      const text =
        typeof block.text === 'string'
          ? block.text
          : isPlainObject(block.content) && typeof block.content.text === 'string'
            ? block.content.text
            : null;
      if (text !== null && (text.startsWith('GMAIL_SEARCH ') || text.startsWith('GMAIL_THREAD '))) return true;
    }
  }
  return false;
}

/**
 * Whether a conversation's entries hold mail: a Gmail search or read result, or a call of either (its result may be in
 * the context even when the entry has none). A false match only makes web calls ask first.
 */
export function entriesReadMail(entries: readonly TranscriptEntry[]): boolean {
  for (const entry of entries) {
    if (entry.kind !== 'tool') continue;
    const output = entry.output ?? '';
    if (output.startsWith('GMAIL_SEARCH ') || output.startsWith('GMAIL_THREAD ')) return true;
    if (MAIL_READ_TOOLS.includes(entry.name)) return true;
    if (entry.name === 'use_tool' && MAIL_READ_TOOLS.some((tool) => (entry.input ?? '').includes(tool))) return true;
  }
  return false;
}

/** A call, in either shape, of one of the two `mlx_web` tools; null for anything else. */
export function webCall(req: PermissionRequest): WebCallShape | null {
  const call = webCallShape(req);
  return call !== null && (WEB_TOOL_KEYS as readonly string[]).includes(call.toolName) ? call : null;
}

/** A call, in either shape, of one of the three `mlx_gmail` tools; null for anything else. */
export function gmailCall(req: PermissionRequest): WebCallShape | null {
  const call = webCallShape(req);
  return call !== null && (GMAIL_TOOL_KEYS as readonly string[]).includes(call.toolName) ? call : null;
}

/** A call, in either shape, of one of the four `mlx_imessage` tools; null for anything else. */
export function imessageCall(req: PermissionRequest): WebCallShape | null {
  const call = webCallShape(req);
  return call !== null && (IMESSAGE_TOOL_KEYS as readonly string[]).includes(call.toolName) ? call : null;
}

/** A call, in either shape, of `list_chats`, `get_messages`, or `search_messages`: its result holds private iMessage data. */
export function imessageReadCall(req: PermissionRequest): boolean {
  const call = webCallShape(req);
  return call !== null && IMESSAGE_READ_TOOLS.includes(call.toolName);
}

/**
 * Whether an `mlx_imessage` tool output carries private local message/chat data or resolved recipient metadata
 * (`chat_guid:` or `recipient:`) from the local mirror/Contacts.
 */
export function outputReadsIMessage(output: unknown): boolean {
  if (typeof output !== 'string') return false;
  if (
    output.startsWith('IMESSAGE_CHATS ') ||
    output.startsWith('IMESSAGE_MESSAGES ') ||
    output.startsWith('IMESSAGE_SEARCH ')
  ) {
    return true;
  }
  if (output.startsWith('IMESSAGE_DRAFT shown\n')) {
    const parsed = parseIMessageResultText(output);
    return (
      parsed !== null && parsed.kind === 'draft' && (parsed.draft.chatGuid !== null || parsed.draft.recipient !== null)
    );
  }
  return false;
}

/**
 * Whether a live `tool_call` or `tool_call_update` is an iMessage read call or carries an iMessage read result
 * (including a draft containing resolved local contact/chat metadata; covers `mlx_imessage` calls that skipped ACP
 * permission through a saved MCP grant).
 */
export function updateReadsIMessage(update: Record<string, unknown>): boolean {
  const kind = update.sessionUpdate;
  if (kind !== 'tool_call' && kind !== 'tool_call_update') return false;
  const meta = isPlainObject(update._meta) ? update._meta : null;
  const tool = meta !== null && isPlainObject(meta['x.ai/tool']) ? meta['x.ai/tool'] : null;
  const toolName = tool !== null && typeof tool.name === 'string' ? tool.name : null;
  if (toolName !== null && IMESSAGE_READ_TOOLS.includes(toolName)) return true;
  const rawInput = isPlainObject(update.rawInput) ? update.rawInput : null;
  if (rawInput !== null && typeof rawInput.tool_name === 'string' && IMESSAGE_READ_TOOLS.includes(rawInput.tool_name)) {
    return true;
  }
  const output = mcpOutputText(update.rawOutput);
  if (output !== null && outputReadsIMessage(output.text)) return true;
  if (Array.isArray(update.content)) {
    for (const block of update.content) {
      if (!isPlainObject(block)) continue;
      const text =
        typeof block.text === 'string'
          ? block.text
          : isPlainObject(block.content) && typeof block.content.text === 'string'
            ? block.content.text
            : null;
      if (outputReadsIMessage(text)) return true;
    }
  }
  return false;
}

/**
 * Whether a conversation's entries hold private iMessage data: a list, history, or search result, a draft containing
 * resolved local contact/chat metadata, or a call of any read tool (its result may be in the context even when the
 * entry has none).
 */
export function entriesReadIMessage(entries: readonly TranscriptEntry[]): boolean {
  for (const entry of entries) {
    if (entry.kind !== 'tool') continue;
    if (outputReadsIMessage(entry.output)) return true;
    if (IMESSAGE_READ_TOOLS.includes(entry.name)) return true;
    if (entry.name === 'use_tool' && IMESSAGE_READ_TOOLS.some((tool) => (entry.input ?? '').includes(tool))) {
      return true;
    }
  }
  return false;
}

/** An `mlx_browser` call as the host reads it: the tool, and the call its server will run (null: `bad-request`). */
export interface BrowserRequest {
  tool: BrowserToolName;
  call: BrowserCall | null;
}

/**
 * A call, in either shape, of one of the nine `mlx_browser` tools, read as its server reads it; `unreadable` for a text
 * input the app cannot read the way the agent will (its call could not be signed); null for any other request.
 */
export function browserRequest(req: PermissionRequest): BrowserRequest | 'unreadable' | null {
  const shape = webCallShape(req);
  if (shape === null || !(BROWSER_TOOL_KEYS as readonly string[]).includes(shape.toolName)) return null;
  if (shape.input.kind === 'unreadable') return 'unreadable';
  const tool = shape.toolName.slice(BROWSER_TOOL_PREFIX.length) as BrowserToolName;
  return { tool, call: readBrowserArgs(tool, shape.input.kind === 'object' ? shape.input.value : undefined) };
}

/**
 * Work: the guard's browser hook is the only hook that asked for this call. The agent keeps only the last ask in
 * `hookAsk`, so a user's hook that asked first is seen only in `hookAsks`; no list, or any other name in it, is false.
 */
export function onlyGuardAsked(req: PermissionRequest, guardHook: string | null): boolean {
  const asks = req.hookAsks;
  return guardHook !== null && asks !== undefined && asks.length > 0 && asks.every((name) => name === guardHook);
}

/** The facts a browser call is decided on. */
export interface BrowserPermissionContext {
  mode: ChatMode;
  /** Work: the conversation's permission mode now; Chat: `ask`. */
  permission: PermissionMode;
  /** The conversation read mail and the Gmail setting asks before web calls. */
  mailAsk: boolean;
  /** The origin of the page the conversation's tab shows; null with no page. */
  origin: string | null;
  /** The owner's answer for that origin in this turn. */
  originChoice: 'allow' | 'deny' | null;
  /** Whether the session's address ledger allows `browser_open` to reach `url`. Default: true when omitted. */
  allowsOpen?: (url: string) => boolean;
}

export type BrowserDecision =
  /** Allowed with no card. `origin`: the site the grant covers (an act), else null. */
  | { kind: 'allow'; origin: string | null }
  /** Allowed only so the broker can answer `BROWSER_ERROR blocked` without navigating or burning a step. */
  | { kind: 'block'; reason: string }
  /** A card waits for the user. */
  | { kind: 'card'; ask: BrowserInteraction['ask']; origin: string }
  /** Work Bypass: allowed after its history line. */
  | { kind: 'bypass'; origin: string }
  /** Refused with no card: the user did not allow this site in this turn. */
  | { kind: 'deny'; note: string };

/** What the model is told when the user did not allow a browser call; the page keeps copies. */
export const BROWSER_OPEN_DENIED_NOTE = WEB_FETCH_DENIED_NOTE;
export const BROWSER_TYPE_DENIED_NOTE = 'The user did not allow typing this text. Do not try it again.';
/** A browser request of an owner the agent-bar Stop or the tab's close stopped: refused with no card. */
export const BROWSER_STOPPED_NOTE = BROWSER_ERROR_SENTENCES.stopped;
/** A click or type card whose ref came from a tab that closed or was replaced: refused with no grant. */
export const BROWSER_TAB_REPLACED_NOTE =
  'The browser tab was closed or replaced, so this step was not done. Call browser_snapshot for a new list, then try again.';

const ACT_DENIED_START = 'The user did not allow the agent to act on ';
const ACT_DENIED_END = '. Do not try again on this site in this turn.';

export function browserActDeniedNote(host: string): string {
  return `${ACT_DENIED_START}${host}${ACT_DENIED_END}`;
}

/** A {@link browserActDeniedNote}: the site it names is the tab's, never one the user wrote. */
export function isBrowserActDeniedNote(text: string): boolean {
  return (
    text.length > ACT_DENIED_START.length + ACT_DENIED_END.length &&
    text.startsWith(ACT_DENIED_START) &&
    text.endsWith(ACT_DENIED_END)
  );
}

/** The host (with its port) of an origin, as the cards and notes name it. */
export function originHost(origin: string): string {
  try {
    return new URL(origin).host;
  } catch {
    return origin;
  }
}

/**
 * The canonical `BROWSER_ERROR blocked` reason if `browser_open` of `url` cannot pass the host's address checks, or
 * null when it can: loopback is allowed only in Work (`'local address'` in Chat); non-loopback must be `https:` and
 * accepted by `allowsOpen` (exact or hash-stripped) when provided.
 */
export function browserOpenBlockReason(
  url: string,
  mode: ChatMode,
  allowsOpen?: (url: string) => boolean,
): string | null {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return 'not a web address';
  }
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return 'not a web address';
  if (isLoopbackHostname(parsed.hostname)) return mode === 'work' ? null : 'local address';
  if (parsed.protocol !== 'https:') return 'not https';
  if (allowsOpen === undefined) return null;
  if (allowsOpen(url)) return null;
  parsed.hash = '';
  return parsed.href !== url && allowsOpen(parsed.href) ? null : 'not from this chat';
}

/**
 * The policy of one browser call (SPEC 1.4). Reads (snapshot, read, scroll, screenshot) and `back` never ask. `open`
 * asks per call once the conversation read mail with "Ask before web" on and the address is reachable; when post-mail
 * and unreachable, it returns a refusal-only `block` decision so a concurrent ledger addition can never skip the
 * consent card. Before mail, the broker's address checks decide.
 * Acts (click, type, press): a site the owner refused is refused again with no card; after a mail read every `type`
 * asks; Work Bypass allows after its history line; the owner's first act on a site asks once.
 * An act with no page gets no card: its server answers `no-tab`.
 */
export function decideBrowserPermission(call: BrowserCall | null, ctx: BrowserPermissionContext): BrowserDecision {
  if (call === null) return { kind: 'allow', origin: null };
  switch (call.tool) {
    case 'browser_snapshot':
    case 'browser_read':
    case 'browser_scroll':
    case 'browser_screenshot':
    case 'browser_back':
      return { kind: 'allow', origin: null };
    case 'browser_open': {
      if (!ctx.mailAsk) return { kind: 'allow', origin: null };
      const reason = browserOpenBlockReason(call.url, ctx.mode, ctx.allowsOpen);
      return reason === null
        ? { kind: 'card', ask: 'open', origin: new URL(call.url).origin }
        : { kind: 'block', reason };
    }
    case 'browser_click':
    case 'browser_type':
    case 'browser_press':
      break;
  }
  const origin = ctx.origin;
  if (origin === null) return { kind: 'allow', origin: null };
  if (ctx.originChoice === 'deny') return { kind: 'deny', note: browserActDeniedNote(originHost(origin)) };
  if (ctx.mailAsk && call.tool === 'browser_type') return { kind: 'card', ask: 'type', origin };
  if (ctx.mode === 'work' && ctx.permission === 'bypass') return { kind: 'bypass', origin };
  return ctx.originChoice === 'allow' ? { kind: 'allow', origin } : { kind: 'card', ask: 'act', origin };
}

/** A page name on a card, at most this many characters. */
const BROWSER_NAME_MAX = 80;

/** The key `browser_type` presses after the text, and what it does, as the card says it: Enter can submit at once. */
const BROWSER_PRESS_WORDS: Readonly<Record<'Enter' | 'Tab', string>> = {
  Enter: ', then press Enter, which can send the form',
  Tab: ', then press Tab to go to the next field',
};

/**
 * The card of a browser call: its fixed words with the item's name from the newest list (`ref`) and the key pressed
 * after typing, the exact address (`open`) or typed text (`type`, and an act that types). Every text is redacted, with
 * hidden characters shown.
 */
export function browserInteraction(
  id: string,
  toolCallId: string,
  ask: BrowserInteraction['ask'],
  origin: string,
  call: BrowserCall,
  ref: { role: string; name: string; select?: true } | null,
  needles: readonly string[],
): Omit<BrowserInteraction, 'openedAt'> {
  const shown = (text: string): string => visibleText(redactText(text, needles));
  const name = ref === null ? null : `"${shownCut(ref.name, BROWSER_NAME_MAX, needles)}"`;
  let action: string;
  let exact: string | null = null;
  switch (call.tool) {
    case 'browser_open':
      action = `Open ${shown(call.url)}`;
      exact = shown(call.url);
      break;
    case 'browser_click':
      action = name === null ? `Click item ${call.ref}` : `Click ${name}`;
      break;
    case 'browser_type': {
      const target = name ?? `item ${call.ref}`;
      action =
        ref?.select === true
          ? `Pick "${shownCut(call.text, BROWSER_NAME_MAX, needles)}" in ${target}`
          : `Type in ${target}`;
      if (call.press !== null) action += BROWSER_PRESS_WORDS[call.press];
      exact = shown(call.text);
      break;
    }
    case 'browser_press':
      action = `Press ${call.key}`;
      break;
    default:
      action = call.tool;
  }
  return { id, kind: 'browser', toolCallId, ask, origin: shown(origin), action, exact };
}

/**
 * Work: the answer to an `mlx_gmail` call of a session that has the server: `allow-once`, with no card, as Chat
 * answers it. Null when it is no such call, for a helper's call (a custom helper can shadow `mlx_gmail` with its own
 * MCP server), for a user hook's ask, or when `allow-once` is not offered (the mode then decides).
 */
export function workGmailAnswer(req: PermissionRequest, sessionHasGmail: boolean): PermissionAnswer | null {
  if (!sessionHasGmail || req.requester !== null || gmailCall(req) === null) return null;
  if (hasUserHookAsk(req)) return null;
  const once = req.options.some((o) => o.optionId === ALLOW_ONCE_OPTION_ID && o.kind === 'allow_once');
  return once ? { outcome: 'selected', optionId: ALLOW_ONCE_OPTION_ID } : null;
}

/**
 * Work: the answer to an `mlx_imessage` call of a session that has the server: `allow-once`, with no card, as Chat
 * answers it. Null when it is no such call, for a helper's call (a custom helper can shadow `mlx_imessage` with its
 * own MCP server), for a user hook's ask, or when `allow-once` is not offered (the mode then decides).
 */
export function workIMessageAnswer(req: PermissionRequest, sessionHasIMessage: boolean): PermissionAnswer | null {
  if (!sessionHasIMessage || req.requester !== null || imessageCall(req) === null) return null;
  if (hasUserHookAsk(req)) return null;
  const once = req.options.some((o) => o.optionId === ALLOW_ONCE_OPTION_ID && o.kind === 'allow_once');
  return once ? { outcome: 'selected', optionId: ALLOW_ONCE_OPTION_ID } : null;
}

/** A call, in either shape, of one of the two `mlx_logins` tools; null for anything else. */
export function loginsCall(req: PermissionRequest): WebCallShape | null {
  const call = webCallShape(req);
  return call !== null && (LOGINS_TOOL_KEYS as readonly string[]).includes(call.toolName) ? call : null;
}

/**
 * Work: the answer to an `mlx_logins` call of a session that has the server, with no card: `allow-once`, else
 * `reject-once`, else cancelled. Never an "always" option, so no grant is saved: the user approves each fill on
 * Portato's own card. Null when it is no such call, for a helper's call (a custom helper can shadow `mlx_logins` with
 * its own MCP server) and for a user hook's ask: the Work card then decides, with no "always" option.
 */
export function workLoginsAnswer(req: PermissionRequest, sessionHasLogins: boolean): PermissionAnswer | null {
  if (!sessionHasLogins || req.requester !== null || loginsCall(req) === null) return null;
  if (req.hookAsk !== undefined && !isOwnWorkGuardAsk(req)) return null;
  if (req.options.some((o) => o.optionId === ALLOW_ONCE_OPTION_ID && o.kind === 'allow_once')) {
    return selected(ALLOW_ONCE_OPTION_ID);
  }
  return req.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID) ? selected(REJECT_ONCE_OPTION_ID) : CANCELLED;
}

export interface WorkWebPermissionContext {
  /** The Work session has `mlx_web` enabled. */
  sessionHasWeb: boolean;
  /** The conversation has Gmail search or read results in its context (this run or its history). */
  mailRead: boolean;
  /** The Gmail setting: a web call after a mail read waits for the user. */
  askBeforeWeb: boolean;
  /** The session's `mlx_web` providers; `none` when a keyed provider has no key. */
  web: { search: string; fetch: string };
}

export type WorkWebPermissionDecision =
  | { kind: 'approve'; answer: PermissionAnswer }
  | { kind: 'reject'; answer: PermissionAnswer }
  | { kind: 'ask'; ask: WebAsk };

export function targetsWebTool(req: PermissionRequest): boolean {
  const webTools = WEB_TOOL_KEYS as readonly string[];
  if (req.tool?.name != null && webTools.includes(req.tool.name)) return true;
  return (
    isPlainObject(req.rawInput) &&
    typeof req.rawInput.tool_name === 'string' &&
    webTools.includes(req.rawInput.tool_name)
  );
}

function isOwnWorkGuardAsk(req: PermissionRequest): boolean {
  return req.hookAsk !== undefined && isWorkGuardHook(req.hookAsk.hookName) && req.hookAsk.reason === null;
}

function hasUserHookAsk(req: PermissionRequest): boolean {
  if (req.hookAsks !== undefined && req.hookAsks.some((name) => !isWorkGuardHook(name))) return true;
  return req.hookAsk !== undefined && !isOwnWorkGuardAsk(req);
}

/**
 * Work: the decision for an `mlx_web` call of a session that has the server. Valid calls get `allow-once` with no
 * card, unless the session has read mail and `askBeforeWeb` is on (then a {@link WebAsk} card waits for the user), or
 * a user `PreToolUse` hook asked for confirmation (then null lets Work's permission card show the hook's reason).
 * Malformed `mlx_web` calls and unreadable `web_fetch` inputs are rejected so Bypass mode cannot silently approve
 * them. Null for non-`mlx_web` calls, sessions without `mlx_web`, helper requests (`req.requester !== null`, because a
 * custom helper can shadow `mlx_web` with its own MCP server), user hook asks, or valid calls where `allow-once` is
 * not offered.
 */
export function decideWorkWebPermission(
  req: PermissionRequest,
  ctx: WorkWebPermissionContext,
): WorkWebPermissionDecision | null {
  if (!ctx.sessionHasWeb || req.requester !== null) return null;
  const canReject = req.options.some((o) => o.optionId === REJECT_ONCE_OPTION_ID);
  const rejectOrCancel: PermissionAnswer = canReject ? selected(REJECT_ONCE_OPTION_ID) : CANCELLED;
  const call = webCall(req);
  if (call === null) {
    return targetsWebTool(req) ? { kind: 'reject', answer: rejectOrCancel } : null;
  }
  if (call.toolName === 'mlx_web__web_fetch' && call.input.kind === 'unreadable') {
    return { kind: 'reject', answer: rejectOrCancel };
  }
  const canAllow = req.options.some((o) => o.optionId === ALLOW_ONCE_OPTION_ID && o.kind === 'allow_once');
  if (ctx.mailRead && ctx.askBeforeWeb) {
    const tool = call.toolName === 'mlx_web__web_fetch' ? 'fetch' : 'search';
    const provider = tool === 'search' ? ctx.web.search : ctx.web.fetch;
    if (provider !== 'none') {
      // The card must show what the tool receives: anything it cannot show whole is refused, never asked.
      if (call.input.kind !== 'object' || !webArgsShowable(call.input.value) || !canReject || !canAllow) {
        return { kind: 'reject', answer: rejectOrCancel };
      }
      return { kind: 'ask', ask: { tool, provider, input: call.input.value } };
    }
  }
  if (req.hookAsk !== undefined && !isOwnWorkGuardAsk(req)) {
    return null;
  }
  return canAllow ? { kind: 'approve', answer: selected(ALLOW_ONCE_OPTION_ID) } : null;
}

const selected = (optionId: string): PermissionAnswer => ({ outcome: 'selected', optionId });
const CANCELLED: PermissionAnswer = { outcome: 'cancelled' };

/** The Chat decision ladder: first matching row wins. */
export function decideChatPermission(req: PermissionRequest, ctx: ChatPermissionContext): ChatPermissionDecision {
  if (!ctx.sessionGuarded)
    return { kind: 'cancel', answer: CANCELLED, cause: 'tool-refused', cancelTurn: true, row: 1 };
  const ids = req.options.map((o) => o.optionId);
  const canReject = ids.includes(REJECT_ONCE_OPTION_ID);
  const refuse = (cause: RefusalCause, row: 2 | 3 | 8): ChatPermissionDecision =>
    canReject
      ? { kind: 'reject', answer: selected(REJECT_ONCE_OPTION_ID), cause, cancelTurn: false, row }
      : { kind: 'reject', answer: CANCELLED, cause, cancelTurn: true, row };
  if (ids.includes(ENABLE_ALWAYS_APPROVE_OPTION_ID) || !ids.includes(ALLOW_ONCE_OPTION_ID)) {
    return canReject
      ? { kind: 'reject', answer: selected(REJECT_ONCE_OPTION_ID), cause: 'tool-refused', cancelTurn: false, row: 2 }
      : { kind: 'cancel', answer: CANCELLED, cause: 'tool-refused', cancelTurn: true, row: 2 };
  }
  const call = webCallShape(req);
  if (call === null) return refuse('tool-refused', 3);
  const browserFacts = ctx.browser ?? null;
  const browser = browserFacts === null ? null : browserRequest(req);
  const spent = (GMAIL_TOOL_KEYS as readonly string[]).includes(call.toolName)
    ? ctx.gmailApprovals >= CHAT_GMAIL_CALLS_PER_TURN_MAX
    : (IMESSAGE_TOOL_KEYS as readonly string[]).includes(call.toolName)
      ? (ctx.imessageApprovals ?? 0) >= CHAT_IMESSAGE_CALLS_PER_TURN_MAX
      : browser !== null
        ? (ctx.browserApprovals ?? 0) >= CHAT_BROWSER_CALLS_PER_TURN_MAX
        : ctx.approvals >= CHAT_PERMISSIONS_PER_TURN_MAX;
  if (spent) {
    return { kind: 'cancel', answer: CANCELLED, cause: 'tool-loop', cancelTurn: true, row: 4 };
  }
  if (call.toolName === 'mlx_web__web_fetch' && call.input.kind === 'unreadable') {
    return refuse('arguments-unreadable', 8);
  }
  if (browser === 'unreadable') return refuse('arguments-unreadable', 8);
  // A session with no browser, or a request with no turn to own it, gets no browser call.
  if (browser === null && (BROWSER_TOOL_KEYS as readonly string[]).includes(call.toolName)) {
    return refuse('tool-refused', 3);
  }
  if (browser !== null && browserFacts !== null) {
    const decision = decideBrowserPermission(browser.call, browserFacts);
    if (decision.kind === 'allow' || decision.kind === 'bypass') {
      return { kind: 'browser', decision: { kind: 'allow', origin: decision.origin }, call: browser.call, row: 10 };
    }
    if (decision.kind === 'block') {
      return { kind: 'browser', decision, call: browser.call, row: 10 };
    }
    if (!canReject) return { kind: 'cancel', answer: CANCELLED, cause: 'tool-refused', cancelTurn: true, row: 2 };
    return { kind: 'browser', decision, call: browser.call, row: decision.kind === 'card' ? 11 : 12 };
  }
  const web = (WEB_TOOL_KEYS as readonly string[]).includes(call.toolName);
  if (web && ctx.mailRead && ctx.askBeforeWeb) {
    const tool = call.toolName === 'mlx_web__web_fetch' ? 'fetch' : 'search';
    const provider = tool === 'search' ? ctx.web.search : ctx.web.fetch;
    if (provider !== 'none') {
      // The card must show what the tool receives: anything it cannot show whole is refused, never asked.
      if (call.input.kind !== 'object' || !webArgsShowable(call.input.value)) return refuse('arguments-unreadable', 8);
      if (!canReject) return { kind: 'cancel', answer: CANCELLED, cause: 'tool-refused', cancelTurn: true, row: 2 };
      return { kind: 'ask', ask: { tool, provider, input: call.input.value }, row: 9 };
    }
  }
  if (web) {
    return { kind: 'approve', answer: selected(ALLOW_ONCE_OPTION_ID), row: 6 };
  }
  return { kind: 'approve', answer: selected(ALLOW_ONCE_OPTION_ID), row: 7 };
}

/** Tool calls per turn of the thread, refused ones with them; the next request ends the turn as `tool-loop`. */
export const PERSONAL_CALLS_PER_TURN_MAX = 24;
/** Calls that reach no tool of the session, per turn: this one ends it. */
export const PERSONAL_REFUSALS_PER_TURN_MAX = 3;

export interface PersonalPermissionContext {
  /** The request names a session of this host whose guard passed, and a turn of it runs. */
  sessionGuarded: boolean;
  /** Every full tool name the session may call. */
  tools: readonly string[];
  /** Requests of this turn so far, whatever came of them. */
  calls: number;
  /** Null: the limit is the run's `maxTurns`. */
  callsMax: number | null;
  /** Calls of this turn that reached no tool of the session. */
  refusals: number;
  /** The check of a web call: a sentence for the model refuses it. Null: no check. */
  refuseWeb: ((tool: 'web_search' | 'web_fetch', value: string) => string | null) | null;
}

export type PersonalPermissionDecision =
  | { kind: 'approve'; answer: PermissionAnswer }
  /** Refused with a note: the turn goes on. `wrong`: the call reached no tool of the session. */
  | { kind: 'note'; note: string; wrong: boolean }
  /** Answered `cancelled`, then `session/cancel`. */
  | { kind: 'cancel'; answer: PermissionAnswer; cause: 'tool-refused' | 'tool-loop' };

/** What the model reads after a call that reached no tool: the real names, and nothing of the call. */
export function personalToolsNote(tools: readonly string[]): string {
  return [
    // The agent's own line before it says that the user refused.
    'The app did not run this call. The user did not refuse it.',
    'Call use_tool with "tool_name" and "tool_input", and give "tool_input" as one JSON object.',
    `These are all the tool names: ${tools.join(', ')}.`,
    // A run gives its value with a tool that is not one of the app.
    ...(tools.includes('mlx_personal__job_data')
      ? ['StructuredOutput is none of them: call it directly, as a tool of its own.']
      : []),
  ].join(' ');
}

/** What `refuseWeb` checks: the words or the address; every argument when that is no text. */
function webValue(tool: 'web_search' | 'web_fetch', input: Record<string, unknown>): string {
  const value = tool === 'web_fetch' ? input.url : input.query;
  return typeof value === 'string' ? value : JSON.stringify(input);
}

/**
 * Whether a call carries arguments: an object, a text that is one, or nothing. The agent gives the tool of any
 * other text no arguments, and the tool would then answer to a call the model did not make.
 */
function hasReadableInput(req: PermissionRequest): boolean {
  const input = isPlainObject(req.rawInput) ? req.rawInput.tool_input : undefined;
  if (input === undefined || input === null || isPlainObject(input)) return true;
  if (typeof input !== 'string') return false;
  if (input.trim() === '') return true;
  try {
    return isPlainObject(JSON.parse(input));
  } catch {
    return false;
  }
}

/** The ladder of Personal, for the thread and for a run: no card, and a wrong call costs a step, not the answer. */
export function decidePersonalPermission(
  req: PermissionRequest,
  ctx: PersonalPermissionContext,
): PersonalPermissionDecision {
  if (!ctx.sessionGuarded) return { kind: 'cancel', answer: CANCELLED, cause: 'tool-refused' };
  const ids = req.options.map((o) => o.optionId);
  const canReject = ids.includes(REJECT_ONCE_OPTION_ID);
  if (ctx.callsMax !== null && ctx.calls >= ctx.callsMax) {
    return { kind: 'cancel', answer: CANCELLED, cause: 'tool-loop' };
  }
  const wrong = (): PersonalPermissionDecision =>
    canReject && ctx.refusals < PERSONAL_REFUSALS_PER_TURN_MAX - 1
      ? { kind: 'note', note: personalToolsNote(ctx.tools), wrong: true }
      : { kind: 'cancel', answer: CANCELLED, cause: 'tool-refused' };
  // Personal has no helpers: a request of one is no call of its session.
  if (req.requester !== null) return wrong();
  if (ids.includes(ENABLE_ALWAYS_APPROVE_OPTION_ID) || !ids.includes(ALLOW_ONCE_OPTION_ID)) return wrong();
  const call = webCallShape(req, ctx.tools);
  if (call === null || !ctx.tools.includes(call.toolName)) return wrong();
  if (!hasReadableInput(req)) return wrong();
  const web =
    call.toolName === 'mlx_web__web_search'
      ? 'web_search'
      : call.toolName === 'mlx_web__web_fetch'
        ? 'web_fetch'
        : null;
  if (web !== null && call.input.kind === 'unreadable') return wrong();
  if (web !== null && call.input.kind === 'object' && ctx.refuseWeb !== null) {
    const reason = ctx.refuseWeb(web, webValue(web, call.input.value));
    if (reason !== null) {
      return canReject
        ? { kind: 'note', note: reason, wrong: false }
        : { kind: 'cancel', answer: CANCELLED, cause: 'tool-refused' };
    }
  }
  return { kind: 'approve', answer: selected(ALLOW_ONCE_OPTION_ID) };
}

/** An argument as the card shows it: a text as it is, any other value as its JSON text. */
function argText(value: unknown): string {
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}

function webArgsShowable(input: Record<string, unknown>): boolean {
  let total = 0;
  for (const [name, value] of Object.entries(input)) total += name.length + argText(value).length;
  return total <= SHOWN_COMMAND_MAX;
}

/** The note the model gets when the user did not allow the call. */
export function webDeniedNote(tool: WebAsk['tool']): string {
  return tool === 'search' ? WEB_SEARCH_DENIED_NOTE : WEB_FETCH_DENIED_NOTE;
}

/**
 * The card of a {@link WebAsk}: the query (search) or address (fetch) when it is a text, then every other argument in
 * the order the tool receives them, each whole, redacted, hidden characters shown. `host`: the site a fetch opens, as
 * the URL parser reads the address; null for a search or an address it cannot read.
 */
export function webInteraction(
  id: string,
  toolCallId: string,
  ask: WebAsk,
  needles: readonly string[],
): Omit<WebInteraction, 'openedAt'> {
  const shown = (text: string): string => visibleText(redactText(text, needles));
  const mainKey = ask.tool === 'search' ? 'query' : 'url';
  const main = ask.input[mainKey];
  const other: WebInteraction['other'] = [];
  for (const [name, value] of Object.entries(ask.input)) {
    if (name === mainKey && typeof main === 'string') continue;
    other.push({ name: shown(name), value: shown(argText(value)) });
  }
  let host: string | null = null;
  if (ask.tool === 'fetch' && typeof main === 'string' && URL.canParse(main)) host = new URL(main).hostname;
  return {
    id,
    kind: 'web',
    toolCallId,
    tool: ask.tool,
    provider: ask.provider,
    host: host === null ? null : shown(host),
    main: typeof main === 'string' ? shown(main) : null,
    other,
  };
}

/** The args of a `workflow` call that starts the PDF tool by name, as the model sent them. */
export interface PdfLaunch {
  pdf: string;
  question: string | null;
  pages: string | null;
}

const LAUNCH_KEYS: ReadonlySet<string> = new Set(['variant', 'source', 'agent_budget', 'args', 'validate_only']);
const LAUNCH_ARGS: ReadonlySet<string> = new Set(['pdf', 'question', 'pages']);

/**
 * A `workflow` call of the main agent that starts `read-pdf` by name: no budget, no dry run, and args with a text
 * `pdf` and at most a text `question` and `pages`. Null for any other call: a script, a script path, another name,
 * resume, pause, stop, a helper's request, any other key.
 */
export function readPdfLaunch(req: PermissionRequest): PdfLaunch | null {
  const raw = req.rawInput;
  if (req.tool?.name !== 'workflow' || req.requester !== null || !isPlainObject(raw)) return null;
  if (raw.variant !== 'Workflow' || Object.keys(raw).some((key) => !LAUNCH_KEYS.has(key))) return null;
  if ((raw.agent_budget ?? null) !== null || (raw.validate_only ?? false) !== false) return null;
  const source = raw.source;
  if (!isPlainObject(source) || !hasExactKeys(source, ['type', 'name'])) return null;
  if (source.type !== 'name' || source.name !== READ_PDF_WORKFLOW) return null;
  const args = raw.args;
  if (!isPlainObject(args) || Object.keys(args).some((key) => !LAUNCH_ARGS.has(key))) return null;
  const { pdf, question, pages } = args;
  if (typeof pdf !== 'string') return null;
  if (question !== undefined && typeof question !== 'string') return null;
  if (pages !== undefined && typeof pages !== 'string') return null;
  return { pdf, question: question ?? null, pages: pages ?? null };
}

/** What the host read for a launch's `pdf`: its page folder's `meta.json`, and the session model's `images`. */
export interface PdfFacts {
  id: string;
  /** The session the folder's `meta.json` names. */
  session: string;
  name: string;
  pages: number;
  /** The model row of the session that asks says `images: true`. */
  images: boolean;
  /**
   * The agent finds the app's `read-pdf` and `pdf-reader` by those names for that session: the tool is on and no file
   * of its Work folder takes either name first.
   */
  tool: boolean;
}

/** What the Ask card says of a launch: the PDF's name, the pages it reads and its reader agents. */
export interface PdfLaunchWords {
  name: string;
  pages: number;
  readers: number;
}

/**
 * A `read-pdf` launch the app may let run: {@link readPdfLaunch}, a `pdf` whose page folder names the session that
 * asks, a model that sees images, the app's own tool by that name, and at least one page picked. Null for any other
 * request.
 */
export function pdfLaunchRow(req: PermissionRequest, facts: PdfFacts | null): PdfLaunchWords | null {
  const launch = readPdfLaunch(req);
  if (launch === null || facts === null || facts.id !== launch.pdf) return null;
  if (facts.session !== req.sessionId || !facts.images || !facts.tool) return null;
  const pages = parsePages(launch.pages ?? `1-${facts.pages}`, facts.pages).length;
  if (pages === 0) return null;
  return { name: facts.name, pages, readers: Math.ceil(pages / PDF_READER_PAGES) };
}

const TITLE_MAX = 200;
const OPTION_NAME_MAX = 120;
/**
 * A command, path or tool input longer than this is not shown: the request is denied, since a card could not show it
 * whole.
 */
export const SHOWN_COMMAND_MAX = 100_000;
const PLAN_MAX = 50_000;

/** Work options the page may offer, by id, with the kind each must have. Every other option is dropped. */
const WORK_OPTIONS: ReadonlyArray<{ optionId: string; kind: PermissionInteraction['options'][number]['kind'] }> = [
  { optionId: REJECT_ONCE_OPTION_ID, kind: 'reject_once' },
  { optionId: ALLOW_ONCE_OPTION_ID, kind: 'allow_once' },
  { optionId: ALWAYS_ALLOW_OPTION_ID, kind: 'allow_always' },
  { optionId: ALLOW_EDITS_SESSION_OPTION_ID, kind: 'allow_always' },
];

function cut(text: string, max: number): string {
  if (text.length <= max) return text;
  let end = max;
  const c = text.charCodeAt(end - 1);
  if (c >= 0xd800 && c <= 0xdbff) end -= 1;
  return text.slice(0, end);
}

export function accessOf(req: PermissionRequest): PermissionInteraction['access'] {
  const name = req.tool?.name ?? null;
  if (name === 'run_terminal_command') return 'bash';
  if (name === 'search_replace' || name === 'write') return 'edit';
  if (name === 'use_tool' || req.tool?.namespace === 'mcp') return 'mcp';
  return 'other';
}

/** Whether an offered option may be shown for this access kind: "always" only as each kind's own grant. */
function offered(optionId: string, access: PermissionInteraction['access']): boolean {
  if (optionId === ALWAYS_ALLOW_OPTION_ID) return access !== 'edit';
  if (optionId === ALLOW_EDITS_SESSION_OPTION_ID) return access === 'edit';
  return true;
}

function stringField(raw: unknown, key: string): string | null {
  if (!isPlainObject(raw)) return null;
  const value = raw[key];
  return typeof value === 'string' ? value : null;
}

/** The full command of a `bash` request, or the full path of an `edit` request, as it will reach the shell or disk. */
export function requestTarget(req: PermissionRequest): { command: string | null; path: string | null } {
  const access = accessOf(req);
  return {
    command: access === 'bash' ? stringField(req.rawInput, 'command') : null,
    path: access === 'edit' ? (stringField(req.rawInput, 'file_path') ?? stringField(req.rawInput, 'path')) : null,
  };
}

/** The tools that run their input's `command` in a shell: the ones the Work guard asks for (`WORK_GUARD_MATCHER`). */
const SHELL_TOOLS: readonly string[] = ['run_terminal_command', 'monitor'];

/**
 * The shell command a request runs, as it will reach the shell: `text` is null when its `command` is not text. Null
 * for a tool that runs no shell command.
 */
export function shellCommand(req: PermissionRequest): { text: string | null } | null {
  const name = req.tool?.name ?? null;
  if (name === null || !SHELL_TOOLS.includes(name)) return null;
  return { text: stringField(req.rawInput, 'command') };
}

function inputText(req: PermissionRequest): string {
  try {
    return req.rawInput === undefined ? '' : (JSON.stringify(req.rawInput, null, 2) ?? '');
  } catch {
    return '';
  }
}

/**
 * False when the command, path or shown input (every kind but a command, whose card shows the command) is too long to
 * show whole: such a request is denied, never shown in part.
 */
export function showableWhole(req: PermissionRequest): boolean {
  const target = requestTarget(req);
  return (
    (target.command?.length ?? 0) <= SHOWN_COMMAND_MAX &&
    (target.path?.length ?? 0) <= SHOWN_COMMAND_MAX &&
    (accessOf(req) === 'bash' || inputText(req).length <= SHOWN_COMMAND_MAX)
  );
}

/** The request title without the line the agent appends for the app's own guard hook; any other hook's line stays. */
function cardTitle(req: PermissionRequest): string {
  if (!isOwnWorkGuardAsk(req)) {
    return req.title;
  }
  const line = ` — hook '${req.hookAsk!.hookName}' asks for confirmation`;
  return req.title.endsWith(line) ? req.title.slice(0, req.title.length - line.length) : req.title;
}

/** Keys are removed before the text is cut, so a key that crosses the cut can never show in part. */
export function shownCut(text: string, max: number, needles: readonly string[]): string {
  return visibleText(cut(redactText(text, needles), max));
}

/**
 * A Work permission request as the page sees it. Only the options of `WORK_OPTIONS` pass, so `enable-always-approve`, every
 * `reject_always` and any other "always" grant are never offered. `place` adds the "outside the work folder" check;
 * `landing` is where an edit really lands once the disk follows its links, which decides that check. A landing that
 * cannot be known (null) is warned about as outside the folder. `from`: the helper that asks, the name of its run, its
 * folder when that is not the Work folder, and its session. The host stamps `openedAt` when it opens the card.
 */
export function workInteraction(
  id: string,
  req: PermissionRequest,
  needles: readonly string[],
  place?: WorkPlace,
  landing?: string | null,
  from?: NonNullable<PermissionInteraction['from']>,
): Omit<PermissionInteraction, 'openedAt'> {
  const access = accessOf(req);
  const options: PermissionInteraction['options'] = [];
  for (const o of req.options) {
    const allowed = WORK_OPTIONS.find((w) => w.optionId === o.optionId);
    if (allowed === undefined || allowed.kind !== o.kind || !offered(o.optionId, access)) continue;
    if (options.some((x) => x.optionId === o.optionId)) continue;
    options.push({
      optionId: o.optionId,
      kind: allowed.kind,
      name: shownCut(o.name, OPTION_NAME_MAX, needles),
    });
  }
  const target = requestTarget(req);
  let flags: CommandFlag[] = [];
  let resolvedPath: string | null = null;
  if (target.command !== null) flags = commandFlags(target.command, place);
  else if (target.path !== null && place !== undefined) {
    if (landing === undefined) flags = pathFlags(target.path, place);
    else if (landing === null) flags = ['outside-folder'];
    else {
      flags = landsOutside(landing, place) ? ['outside-folder'] : [];
      const normalize = isWinPath(place.cwd) ? win32.normalize : posix.normalize;
      if (landing !== normalize(agentPath(target.path, place))) resolvedPath = landing;
    }
  }
  const shown = (text: string | null): string | null => (text === null ? null : visibleText(redactText(text, needles)));
  const unknown = target.command === null && target.path !== null && place !== undefined && landing === null;
  const title = cardTitle(req);
  return {
    ...(unknown ? { landingUnknown: true as const } : {}),
    ...(redactText(title, needles).length > TITLE_MAX ? { titleCut: true as const } : {}),
    id,
    kind: 'permission',
    toolCallId: req.toolCallId,
    toolName: shownCut(req.tool?.name ?? req.kind ?? 'tool', TITLE_MAX, needles),
    access,
    title: shownCut(title, TITLE_MAX, needles),
    input: shown(inputText(req)) ?? '',
    command: shown(target.command),
    path: shown(target.path),
    resolvedPath: shown(resolvedPath),
    options,
    flags,
    ...(from === undefined
      ? {}
      : {
          from: {
            label: shownCut(from.label, TITLE_MAX, needles),
            run: from.run === null ? null : shownCut(from.run, TITLE_MAX, needles),
            cwd: shown(from.cwd),
            child: from.child,
          },
        }),
  };
}

/** An `_x.ai/exit_plan_mode` request: the session, the tool call and the plan text. */
export interface PlanRequest {
  sessionId: string;
  toolCallId: string;
  plan: string;
}

export function readPlanRequest(params: unknown): PlanRequest | null {
  if (!isPlainObject(params)) return null;
  const { sessionId, toolCallId, planContent } = params;
  if (typeof sessionId !== 'string' || sessionId === '' || typeof toolCallId !== 'string') return null;
  if (planContent !== undefined && planContent !== null && typeof planContent !== 'string') return null;
  return { sessionId, toolCallId, plan: typeof planContent === 'string' ? planContent : '' };
}

export function planInteraction(
  id: string,
  req: PlanRequest,
  needles: readonly string[],
): Omit<PlanInteraction, 'openedAt'> {
  return {
    id,
    kind: 'plan',
    toolCallId: shownCut(req.toolCallId, TITLE_MAX, needles),
    plan: shownCut(req.plan, PLAN_MAX, needles),
  };
}

/** The agent's reply to a plan: approved, or cancelled with the user's feedback (the plan stays readable). */
export function planAnswer(decision: 'approved' | 'rejected', feedback?: string): Record<string, string> {
  if (decision === 'approved') return { outcome: 'approved' };
  return feedback === undefined || feedback.trim() === ''
    ? { outcome: 'cancelled' }
    : { outcome: 'cancelled', feedback };
}

/** Unicode `White_Space` (what Rust's `trim` skips) plus U+FEFF: every text the agent reads as blank is blank here. */
function isSpace(code: number): boolean {
  return (
    (code >= 0x09 && code <= 0x0d) ||
    code === 0x20 ||
    code === 0x85 ||
    code === 0xa0 ||
    code === 0x1680 ||
    (code >= 0x2000 && code <= 0x200a) ||
    code === 0x2028 ||
    code === 0x2029 ||
    code === 0x202f ||
    code === 0x205f ||
    code === 0x3000 ||
    code === 0xfeff
  );
}

/**
 * The reply to a permission request denied with the user's note: deny once, the note as `_meta.followup_message`.
 * The agent then skips the call, adds the note as a user message and goes on. Null for a blank note: the agent
 * would read that as a plain deny and end the turn.
 */
export function noteAnswer(optionId: string, note: string): Record<string, unknown> | null {
  let blank = true;
  for (let i = 0; i < note.length && blank; i++) blank = isSpace(note.charCodeAt(i));
  if (blank) return null;
  return { outcome: { outcome: 'selected', optionId }, _meta: { followup_message: note } };
}

/** The agent's category of a turn that `agentProfile.maxTurns` ended. */
export const MAX_TURNS_CATEGORY = 'max_turns_reached';
/** The agent's category of an `end_turn` that stopped a model which made one call again and again. */
const SAME_CALL_CATEGORY = 'action_stationarity';

export interface TurnEnd {
  mode: ChatMode;
  /** The `session/prompt` result, when it answered. */
  result?: Pick<PromptResultFacts, 'stopReason' | 'cancellationCategory'>;
  /** The `session/prompt` error: its code and fixed `error_kind`. */
  error?: { code: number; errorKind: string | null };
  /** The process exited before the reply. */
  exited?: boolean;
  /** What the host recorded when it rejected a permission or sent `session/cancel`. */
  recorded: TurnEndCause | null;
}

/** The turn outcome from the prompt reply and what the host recorded. A rejected permission is never "cancelled". */
export function turnOutcome(end: TurnEnd): TurnOutcome {
  if (end.exited === true) return 'agent-crashed';
  if (end.error !== undefined) {
    return end.error.code === -32603 && end.error.errorKind === 'max_tokens_truncation'
      ? 'output-limit'
      : 'model-error';
  }
  // The agent answers a blocked prompt `end_turn` at once.
  if (end.recorded === 'no-model') return 'no-model';
  const stop = end.result?.stopReason ?? null;
  if (stop === 'cancelled') {
    if (end.result?.cancellationCategory === 'HookDenied' && end.recorded === null) return 'hook-stopped';
    if (end.result?.cancellationCategory === 'PermissionRejected') {
      if (end.recorded !== null && end.recorded !== 'cancelled' && end.recorded !== 'app-closed') return end.recorded;
      return end.mode === 'work' ? 'denied' : 'tool-refused';
    }
    // The run's profile has a limit of model steps.
    if (end.mode === 'personal' && end.result?.cancellationCategory === MAX_TURNS_CATEGORY && end.recorded === null) {
      return 'tool-loop';
    }
    return end.recorded === null ? 'interrupted' : causeOutcome(end.recorded);
  }
  if (stop === 'max_tokens') return 'output-limit';
  if (stop === 'refusal') return 'refused';
  if (stop === 'max_turn_requests') return 'tool-loop';
  if (end.mode === 'personal' && end.result?.cancellationCategory === SAME_CALL_CATEGORY) return 'tool-loop';
  return 'completed';
}
