/**
 * The app's iMessage calls as the thread reads them, and the draft card's Send countdown. A call reaches
 * `mlx_imessage` in two shapes (through `use_tool`, or by its own name); both are read here with snake_case and
 * camelCase aliases. Result text is read only through `parseIMessageResultText`.
 */

import { DashboardApiError } from './api';
import { type IMessageResult, parseIMessageResultText } from './imessage-result-text';
import { IMESSAGE } from './imessage-strings';
import {
  IMESSAGE_SEND_FAILURES,
  type IMessageDraftRecord,
  type IMessagePermissionStatus,
  type IMessageSendFailure,
  type IMessageSendInput,
  type IMessageState,
  type IMessageUnavailableReason,
} from './imessage-types';
import { IMESSAGE_SETTINGS_PATH } from './imessage-view';
import type { TranscriptEntry } from './types';

export const IMESSAGE_SERVER = 'mlx_imessage';

export const IMESSAGE_TOOL_NAMES = {
  listChats: 'mlx_imessage__list_chats',
  getMessages: 'mlx_imessage__get_messages',
  searchMessages: 'mlx_imessage__search_messages',
  sendMessage: 'mlx_imessage__send_message',
} as const;

const TOOLS: readonly string[] = [
  IMESSAGE_TOOL_NAMES.listChats,
  IMESSAGE_TOOL_NAMES.getMessages,
  IMESSAGE_TOOL_NAMES.searchMessages,
  IMESSAGE_TOOL_NAMES.sendMessage,
];

export interface IMessageDraftCallInput {
  target: string;
  text: string;
  attachmentPath: string | null;
}

export interface IMessageDraftFields {
  target: string;
  chatGuid: string | null;
  handle: string | null;
  recipient: string | null;
  text: string;
  attachmentPath: string | null;
}

export type IMessageCall =
  | { kind: 'list_chats'; query: string | null; limit: number | null }
  | { kind: 'get_messages'; chatId: string; since: string | null; limit: number | null }
  | {
      kind: 'search_messages';
      query: string;
      contact: string | null;
      since: string | null;
      until: string | null;
      limit: number | null;
    }
  | { kind: 'send_message'; draft: IMessageDraftCallInput };

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseJson(text: string): { ok: true; value: unknown } | { ok: false } {
  try {
    return { ok: true, value: JSON.parse(text) as unknown };
  } catch {
    return { ok: false };
  }
}

function firstOf(record: Record<string, unknown>, keys: readonly string[]): unknown {
  for (const key of keys) {
    if (Object.hasOwn(record, key) && record[key] !== undefined && record[key] !== null) return record[key];
  }
  return undefined;
}

function digitsOnly(value: string): boolean {
  if (value === '') return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c < 48 || c > 57) return false;
  }
  return true;
}

function optionalLimit(value: unknown): number | null {
  if (value === undefined || value === null) return null;
  if (typeof value === 'number' && Number.isFinite(value)) {
    const n = Math.trunc(value);
    return n > 0 ? n : null;
  }
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (trimmed !== '' && trimmed.length <= 9 && digitsOnly(trimmed)) {
      const n = Number(trimmed);
      return n > 0 ? n : null;
    }
  }
  return null;
}

/** Optional trimmed string: absent/empty -> `null`, non-string -> `false` (invalid). */
function optionalText(value: unknown): string | null | false {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'string') return false;
  const trimmed = value.trim();
  return trimmed === '' ? null : trimmed;
}

function requiredText(value: unknown): string | null {
  const parsed = optionalText(value);
  return typeof parsed === 'string' ? parsed : null;
}

/** A tool input: an object, a JSON string of one, or (when `allowEmpty`) undefined/null treated as `{}`. */
function inputFields(input: unknown, allowEmpty = false): Record<string, unknown> | null {
  if (input === undefined || input === null) return allowEmpty ? {} : null;
  if (isRecord(input)) return input;
  if (typeof input !== 'string') return null;
  const parsed = parseJson(input);
  if (!parsed.ok) return null;
  if (parsed.value === null && allowEmpty) return {};
  return isRecord(parsed.value) ? parsed.value : null;
}

function callOf(tool: string, raw: unknown): IMessageCall | null {
  if (tool === IMESSAGE_TOOL_NAMES.listChats) {
    const input = inputFields(raw, true);
    if (input === null) return null;
    const query = optionalText(firstOf(input, ['query', 'search', 'filter']));
    if (query === false) return null;
    const limit = optionalLimit(firstOf(input, ['limit', 'max']));
    return { kind: 'list_chats', query, limit };
  }

  const input = inputFields(raw);
  if (input === null) return null;

  if (tool === IMESSAGE_TOOL_NAMES.getMessages) {
    const chatId = requiredText(firstOf(input, ['chat_id', 'chatId', 'chat_guid', 'chatGuid', 'guid', 'id', 'handle']));
    if (chatId === null) return null;
    const since = optionalText(firstOf(input, ['since', 'after']));
    if (since === false) return null;
    const limit = optionalLimit(firstOf(input, ['limit', 'max']));
    return { kind: 'get_messages', chatId, since, limit };
  }

  if (tool === IMESSAGE_TOOL_NAMES.searchMessages) {
    const query = requiredText(firstOf(input, ['query', 'q']));
    if (query === null) return null;
    const contact = optionalText(firstOf(input, ['contact', 'handle', 'chat_id', 'chatId']));
    if (contact === false) return null;

    let rangeSince: string | null = null;
    let rangeUntil: string | null = null;
    const rawRange = firstOf(input, ['date_range', 'dateRange']);
    if (rawRange !== undefined) {
      if (!isRecord(rawRange)) return null;
      const rs = optionalText(firstOf(rawRange, ['since', 'from', 'start']));
      const ru = optionalText(firstOf(rawRange, ['until', 'to', 'end']));
      if (rs === false || ru === false) return null;
      rangeSince = rs;
      rangeUntil = ru;
    }

    const topSince = optionalText(input.since);
    const topUntil = optionalText(input.until);
    if (topSince === false || topUntil === false) return null;
    const limit = optionalLimit(firstOf(input, ['limit', 'max']));

    return {
      kind: 'search_messages',
      query,
      contact,
      since: topSince ?? rangeSince,
      until: topUntil ?? rangeUntil,
      limit,
    };
  }

  if (tool === IMESSAGE_TOOL_NAMES.sendMessage) {
    const target = requiredText(
      firstOf(input, [
        'chat_id_or_handle',
        'chatIdOrHandle',
        'chat_id',
        'chatId',
        'chat_guid',
        'chatGuid',
        'target',
        'to',
        'handle',
        'recipient',
      ]),
    );
    if (target === null) return null;
    const attachmentPath = optionalText(firstOf(input, ['attachment_path', 'attachmentPath', 'attachment']));
    if (attachmentPath === false) return null;
    const rawText = firstOf(input, ['text', 'message', 'body']);
    if (typeof rawText !== 'string') return null;
    if (rawText.trim() === '' && attachmentPath === null) return null;
    return { kind: 'send_message', draft: { target, text: rawText, attachmentPath } };
  }

  return null;
}

/** An iMessage call of either shape (`use_tool` wrapper or direct MCP tool call), or null when it does not fit. */
export function parseIMessageCall(name: string, input: unknown): IMessageCall | null {
  let raw: unknown;
  if (typeof input === 'string') {
    const parsed = parseJson(input);
    if (!parsed.ok) return null;
    raw = parsed.value;
  } else {
    raw = input;
  }

  if (name === 'use_tool') {
    if (!isRecord(raw)) return null;
    if (raw.variant !== undefined && raw.variant !== 'UseTool') return null;
    const tool = raw.tool_name;
    return typeof tool === 'string' && TOOLS.includes(tool) ? callOf(tool, raw.tool_input) : null;
  }

  if (!TOOLS.includes(name)) return null;

  if (isRecord(raw) && (raw.variant !== undefined || raw.tool_name !== undefined || raw.tool_input !== undefined)) {
    if (raw.variant !== undefined && raw.variant !== 'MCPTool') return null;
    if (raw.tool_name !== name) return null;
    return callOf(name, raw.tool_input);
  }

  return callOf(name, raw);
}

/** A result belongs to the call only when its kind answers that tool (errors match any call). */
function fits(call: IMessageCall, result: IMessageResult): boolean {
  if (result.kind === 'error') return true;
  switch (call.kind) {
    case 'list_chats':
      return result.kind === 'chats';
    case 'get_messages':
      return result.kind === 'messages';
    case 'search_messages':
      return result.kind === 'search';
    case 'send_message':
      return result.kind === 'draft';
  }
}

export interface IMessageEntry {
  call: IMessageCall;
  /** Null while there is no output, or when the output does not read as this call's result. */
  result: IMessageResult | null;
}

const cache = new WeakMap<ToolEntry, IMessageEntry | null>();

/** Cheap first look so the turn loop does not parse every tool input on each stream event. */
function maybeIMessage(entry: ToolEntry): boolean {
  if (TOOLS.includes(entry.name)) return true;
  return entry.name === 'use_tool' && entry.input !== undefined && entry.input.includes(`${IMESSAGE_SERVER}__`);
}

/** The call and its result for a tool entry, or null when it is not an iMessage call. Entries are immutable, so cached. */
export function imessageCallOf(entry: ToolEntry): IMessageEntry | null {
  if (!maybeIMessage(entry)) return null;
  const known = cache.get(entry);
  if (known !== undefined) return known;
  const call = parseIMessageCall(entry.name, entry.input);
  let value: IMessageEntry | null = null;
  if (call !== null) {
    const parsed = entry.output === undefined ? null : parseIMessageResultText(entry.output);
    value = { call, result: parsed !== null && fits(call, parsed) ? parsed : null };
  }
  cache.set(entry, value);
  return value;
}

/**
 * The draft card's fields for an entry, only when it is a non-error, non-failed `send_message` call whose result
 * parsed as `{ kind: 'draft' }`.
 */
export function imessageDraftOf(entry: ToolEntry): IMessageDraftFields | null {
  if (entry.status === 'failed') return null;
  const imessage = imessageCallOf(entry);
  if (imessage === null || imessage.call.kind !== 'send_message') return null;
  if (imessage.result === null || imessage.result.kind !== 'draft') return null;
  const { draft } = imessage.result;
  return {
    target: draft.target,
    chatGuid: draft.chatGuid,
    handle: draft.handle,
    recipient: draft.recipient,
    text: imessage.call.draft.text,
    attachmentPath: draft.attachment,
  };
}

/** Best human-readable label for a draft recipient: display name, else handle, else raw target. */
export function imessageRecipientLabel(fields: Pick<IMessageDraftFields, 'recipient' | 'handle' | 'target'>): string {
  return fields.recipient?.trim() || fields.handle?.trim() || fields.target.trim();
}

// ── the draft card: Send, 5 s Undo, then the send route ────────────────────────────────────────────────────────

/** Send waits this long with Undo before it calls the send route. Messages.app cannot unsend cleanly after delivery. */
export const IMESSAGE_UNDO_MS = 5_000;

export type IMessageDraftFailure = IMessageSendFailure | 'failed';

export type IMessageDraftPhase =
  | { kind: 'editing'; failure: IMessageDraftFailure | null }
  | { kind: 'counting'; startedAt: number }
  | { kind: 'sending' }
  | { kind: 'discarding' }
  | { kind: 'done'; record: IMessageDraftRecord }
  /** Mark as not sent is on its way, for a draft whose delivery was unknown. */
  | { kind: 'reopening'; record: IMessageDraftRecord };

export type IMessageDraftEvent =
  | { type: 'send'; now: number }
  | { type: 'undo' }
  | { type: 'tick'; now: number }
  | { type: 'failed'; failure: IMessageDraftFailure }
  | { type: 'discard' }
  /** A record from the send or discard reply, or from the drafts route: it wins over anything local. */
  | { type: 'record'; record: IMessageDraftRecord }
  /** Mark as not sent, only from a draft whose delivery is unknown. */
  | { type: 'reopen' }
  /** The record is gone: the draft is open to edit and send again. */
  | { type: 'reopened' }
  /** The drafts route has no record for a draft read as `sending`: that Send ended and the draft is open again. */
  | { type: 'cleared' };

export const IMESSAGE_DRAFT_START: IMessageDraftPhase = { kind: 'editing', failure: null };

function isSendingRecord(phase: IMessageDraftPhase): boolean {
  return phase.kind === 'done' && phase.record.state === 'sending';
}

/**
 * One step of the draft confirmation card. Only `tick` past the countdown moves to `sending`, and only from
 * `counting`, so Undo before the end, or a card that unmounts, never reaches the send route.
 */
export function imessageDraftStep(phase: IMessageDraftPhase, event: IMessageDraftEvent): IMessageDraftPhase {
  switch (event.type) {
    case 'record':
      return phase.kind === 'reopening' && phase.record === event.record
        ? phase
        : { kind: 'done', record: event.record };
    case 'reopen':
      return phase.kind === 'done' && phase.record.state === 'unknown'
        ? { kind: 'reopening', record: phase.record }
        : phase;
    case 'reopened':
      return phase.kind === 'reopening' ? IMESSAGE_DRAFT_START : phase;
    case 'cleared':
      return isSendingRecord(phase) ? IMESSAGE_DRAFT_START : phase;
    case 'send':
      return phase.kind === 'editing' ? { kind: 'counting', startedAt: event.now } : phase;
    case 'undo':
      return phase.kind === 'counting' ? IMESSAGE_DRAFT_START : phase;
    case 'tick':
      return phase.kind === 'counting' && event.now - phase.startedAt >= IMESSAGE_UNDO_MS ? { kind: 'sending' } : phase;
    case 'failed':
      if (phase.kind === 'reopening') return { kind: 'done', record: phase.record };
      return phase.kind === 'sending' || phase.kind === 'discarding' || isSendingRecord(phase)
        ? { kind: 'editing', failure: event.failure }
        : phase;
    case 'discard':
      return phase.kind === 'editing' ? { kind: 'discarding' } : phase;
  }
}

/** Whole seconds left of the countdown, 1 to 5 while it runs, 0 once it is due; 0 in any other phase. */
export function imessageSecondsLeft(phase: IMessageDraftPhase, now: number): number {
  if (phase.kind !== 'counting') return 0;
  const left = phase.startedAt + IMESSAGE_UNDO_MS - now;
  if (left <= 0) return 0;
  return Math.min(Math.ceil(left / 1000), IMESSAGE_UNDO_MS / 1000);
}

/** The refused Send or Discard's `reason`, or `failed` for anything else. */
export function imessageDraftFailureOf(error: unknown): IMessageDraftFailure {
  if (error instanceof DashboardApiError && error.reason !== undefined) {
    const reason = error.reason as IMessageSendFailure;
    if ((IMESSAGE_SEND_FAILURES as readonly string[]).includes(reason)) return reason;
  }
  return 'failed';
}

/**
 * A failure the drafts route can explain: the record changed under the card (another window sent or discarded), or
 * Send may have reached Messages.app and its `unknown` record is the card's state now.
 */
export function imessageFailureNeedsRecords(failure: IMessageDraftFailure): boolean {
  return (
    failure === 'already-sent' ||
    failure === 'already-discarded' ||
    failure === 'in-flight' ||
    failure === 'needs-check' ||
    failure === 'failed'
  );
}

/** The fields a done card shows: a sent or unknown record's own values when kept, falling back to `fields`. */
export function imessageDoneFields(fields: IMessageDraftFields, record: IMessageDraftRecord): IMessageDraftFields {
  if (record.state !== 'sent' && record.state !== 'unknown') return fields;
  const strippedText = record.text === '' && record.attachmentPath === null && fields.text !== '';
  return {
    target: record.target,
    chatGuid: record.chatGuid,
    handle: record.handle,
    recipient: record.displayName ?? fields.recipient,
    text: strippedText ? fields.text : record.text,
    attachmentPath: record.attachmentPath,
  };
}

/** The body of the send route: the card's fields as the person left them. */
export function imessageSendBody(fields: IMessageDraftFields): IMessageSendInput {
  const body: IMessageSendInput = {
    target: fields.target.trim(),
    text: fields.text,
  };
  const chatGuid = fields.chatGuid?.trim() || null;
  const handle = fields.handle?.trim() || null;
  const displayName = fields.recipient?.trim() || null;
  const attachmentPath = fields.attachmentPath?.trim() || null;
  if (chatGuid !== null) body.chatGuid = chatGuid;
  if (handle !== null) body.handle = handle;
  if (displayName !== null) body.displayName = displayName;
  if (attachmentPath !== null) body.attachmentPath = attachmentPath;
  return body;
}

export type IMessageDraftBlockAction =
  | { kind: 'prompt-automation'; label: string }
  | { kind: 'open-automation'; label: string; settingsPath: string };

export type IMessageDraftBlock =
  | {
      kind: 'unavailable';
      reason: IMessageUnavailableReason;
      message: string;
      action: null;
    }
  | {
      kind: 'no-automation';
      permissionStatus: IMessagePermissionStatus;
      message: string;
      action: IMessageDraftBlockAction;
    };

/**
 * What keeps Send from working now from the live iMessage state; null when Send may run (or nothing is known yet).
 * Checks `unavailable` first, then Automation permission for Messages.app.
 */
export function imessageDraftBlock(state: IMessageState | null): IMessageDraftBlock | null {
  if (state === null) return null;
  if (state.status === 'unavailable') {
    return {
      kind: 'unavailable',
      reason: state.unavailableReason,
      message:
        state.unavailableReason === 'no-messages-db' ? IMESSAGE.draftUnavailableNoDb : IMESSAGE.draftUnavailableOs,
      action: null,
    };
  }
  if (state.permissions.checkedAt !== 0 && state.permissions.automation !== 'granted') {
    const promptable = state.permissions.automation === 'not-determined';
    return {
      kind: 'no-automation',
      permissionStatus: state.permissions.automation,
      message: IMESSAGE.draftNoAutomation,
      action: promptable
        ? { kind: 'prompt-automation', label: IMESSAGE.allowAutomation }
        : { kind: 'open-automation', label: IMESSAGE.openAutomation, settingsPath: IMESSAGE_SETTINGS_PATH },
    };
  }
  return null;
}
