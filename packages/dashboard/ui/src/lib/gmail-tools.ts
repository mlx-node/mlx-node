/**
 * The app's Gmail calls as the thread reads them, and the draft card's Send countdown. A call reaches `mlx_gmail` in
 * two shapes (through `use_tool`, or by its own name); both are read here. Result text is read only through
 * `parseGmailResultText`.
 */

import { DashboardApiError } from './api';
import { type GmailResult, parseGmailResultText } from './gmail-result-text';
import type { GmailDraftRecord, GmailSendFailure, GmailSendInput, GmailState } from './gmail-types';
import type { TranscriptEntry } from './types';

export const GMAIL_SEARCH_TOOL = 'mlx_gmail__gmail_search';
export const GMAIL_READ_TOOL = 'mlx_gmail__gmail_read';
export const GMAIL_DRAFT_TOOL = 'mlx_gmail__gmail_draft';
const TOOLS: readonly string[] = [GMAIL_SEARCH_TOOL, GMAIL_READ_TOOL, GMAIL_DRAFT_TOOL];

export interface GmailDraftFields {
  to: string;
  cc: string;
  subject: string;
  body: string;
  /** The thread the draft answers; null for a new email. */
  threadId: string | null;
}

export type GmailCall =
  | { kind: 'search'; query: string }
  | { kind: 'read'; threadId: string }
  | { kind: 'draft'; draft: GmailDraftFields };

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseJson(text: string | undefined): unknown {
  if (text === undefined) return undefined;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

/** A tool input: an object, or a JSON text of one the model wrote in its place. */
function inputFields(input: unknown): Record<string, unknown> | null {
  if (isRecord(input)) return input;
  if (typeof input !== 'string') return null;
  const parsed = parseJson(input);
  return isRecord(parsed) ? parsed : null;
}

function text(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function callOf(tool: string, raw: unknown): GmailCall | null {
  const input = inputFields(raw);
  if (input === null) return null;
  if (tool === GMAIL_SEARCH_TOOL) {
    const query = text(input.query);
    return query !== null && query.trim() !== '' ? { kind: 'search', query } : null;
  }
  if (tool === GMAIL_READ_TOOL) {
    const threadId = text(input.threadId);
    return threadId !== null && threadId.trim() !== '' ? { kind: 'read', threadId } : null;
  }
  if (tool === GMAIL_DRAFT_TOOL) {
    const to = text(input.to);
    const subject = text(input.subject);
    const body = text(input.body);
    if (to === null || subject === null || body === null) return null;
    const cc = input.cc ?? '';
    const threadId = input.threadId ?? null;
    if (typeof cc !== 'string') return null;
    if (threadId !== null && (typeof threadId !== 'string' || threadId.trim() === '')) return null;
    return { kind: 'draft', draft: { to, cc, subject, body, threadId } };
  }
  return null;
}

/** A Gmail call of either shape, or null (another tool, or an input that does not fit). */
export function parseGmailCall(name: string, input: string | undefined): GmailCall | null {
  const raw = parseJson(input);
  if (!isRecord(raw)) return null;
  if (name === 'use_tool') {
    if (raw.variant !== undefined && raw.variant !== 'UseTool') return null;
    const tool = raw.tool_name;
    return typeof tool === 'string' && TOOLS.includes(tool) ? callOf(tool, raw.tool_input) : null;
  }
  if (!TOOLS.includes(name)) return null;
  if (raw.variant !== undefined || raw.tool_name !== undefined || raw.tool_input !== undefined) {
    if (raw.variant !== undefined && raw.variant !== 'MCPTool') return null;
    if (raw.tool_name !== name) return null;
    return callOf(name, raw.tool_input);
  }
  return callOf(name, raw);
}

/** A result that belongs to the call: a search answers a search, a thread a read, a draft a draft; errors any. */
function fits(call: GmailCall, result: GmailResult): boolean {
  if (result.kind === 'error') return true;
  if (call.kind === 'search') return result.kind === 'search';
  if (call.kind === 'read') return result.kind === 'thread';
  return result.kind === 'draft';
}

export interface GmailEntry {
  call: GmailCall;
  /** Null while there is no output, or when the output does not read as this call's result. */
  result: GmailResult | null;
}

const cache = new WeakMap<ToolEntry, GmailEntry | null>();

/** Cheap first look, so the turn loop does not parse every tool input on each stream event. */
function maybeGmail(entry: ToolEntry): boolean {
  if (TOOLS.includes(entry.name)) return true;
  return entry.name === 'use_tool' && entry.input !== undefined && entry.input.includes('mlx_gmail__gmail_');
}

/** The call and its result for a tool entry, or null when it is not a Gmail call. Entries are immutable, so cached. */
export function gmailCallOf(entry: ToolEntry): GmailEntry | null {
  if (!maybeGmail(entry)) return null;
  const known = cache.get(entry);
  if (known !== undefined) return known;
  const call = parseGmailCall(entry.name, entry.input);
  let value: GmailEntry | null = null;
  if (call !== null) {
    const parsed = entry.output === undefined ? null : parseGmailResultText(entry.output);
    value = { call, result: parsed !== null && fits(call, parsed) ? parsed : null };
  }
  cache.set(entry, value);
  return value;
}

export interface GmailDraftOf {
  fields: GmailDraftFields;
  /** The account the host fixed as its From; null when the person picks it on the card (or before the result). */
  from: string | null;
}

/** The draft card's fields for an entry, when it is a `gmail_draft` call that did not end in an error. */
export function draftOf(entry: ToolEntry): GmailDraftOf | null {
  const gmail = gmailCallOf(entry);
  if (gmail === null || gmail.call.kind !== 'draft') return null;
  if (gmail.result?.kind === 'error') return null;
  if (entry.status === 'failed') return null;
  return { fields: gmail.call.draft, from: gmail.result?.kind === 'draft' ? gmail.result.from : null };
}

/** "Sam Ortiz <sam@example.com>" reads "Sam Ortiz"; a bare address stays. */
export function senderName(from: string): string {
  const open = from.lastIndexOf('<');
  if (open <= 0) return from.trim();
  const name = from.slice(0, open).trim();
  const unquoted = name.length >= 2 && name.startsWith('"') && name.endsWith('"') ? name.slice(1, -1).trim() : name;
  return unquoted === '' ? from.trim() : unquoted;
}

// ── the draft card: Send, 5 s Undo, then the send route ────────────────────────────────────────────────────────

/** Send waits this long with Undo before it calls the route. The Gmail API cannot take a message back. */
export const UNDO_MS = 5_000;

export type DraftFailure = GmailSendFailure | 'failed';

export type DraftPhase =
  | { kind: 'editing'; failure: DraftFailure | null }
  | { kind: 'counting'; startedAt: number }
  | { kind: 'sending' }
  | { kind: 'discarding' }
  | { kind: 'done'; record: GmailDraftRecord }
  /** Mark as not sent is on its way, for a draft whose delivery was unknown. */
  | { kind: 'reopening'; record: GmailDraftRecord };

export type DraftEvent =
  | { type: 'send'; now: number }
  | { type: 'undo' }
  | { type: 'tick'; now: number }
  | { type: 'failed'; failure: DraftFailure }
  | { type: 'discard' }
  /** A record from the send or discard reply, or from the drafts route: it wins over anything local. */
  | { type: 'record'; record: GmailDraftRecord }
  /** Mark as not sent, only from a draft whose delivery is unknown. */
  | { type: 'reopen' }
  /** The record is gone: the draft is open to edit and send again. */
  | { type: 'reopened' }
  /** The drafts route has no record for a draft read as `sending`: that Send ended and the draft is open again. */
  | { type: 'cleared' };

export const DRAFT_START: DraftPhase = { kind: 'editing', failure: null };

/** The drafts route read this draft as `sending`: a Send is going on, maybe of this card before a records read. */
function isSendingRecord(phase: DraftPhase): boolean {
  return phase.kind === 'done' && phase.record.state === 'sending';
}

/**
 * One step of the card. Only `tick` past the countdown moves to `sending`, and only from `counting`, so Undo before
 * the end, or a card that is gone (the window closed), never reaches the send route.
 */
export function draftStep(phase: DraftPhase, event: DraftEvent): DraftPhase {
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
      return phase.kind === 'reopening' ? DRAFT_START : phase;
    case 'cleared':
      return isSendingRecord(phase) ? DRAFT_START : phase;
    case 'send':
      return phase.kind === 'editing' ? { kind: 'counting', startedAt: event.now } : phase;
    case 'undo':
      return phase.kind === 'counting' ? DRAFT_START : phase;
    case 'tick':
      return phase.kind === 'counting' && event.now - phase.startedAt >= UNDO_MS ? { kind: 'sending' } : phase;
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
export function secondsLeft(phase: DraftPhase, now: number): number {
  if (phase.kind !== 'counting') return 0;
  const left = phase.startedAt + UNDO_MS - now;
  if (left <= 0) return 0;
  return Math.min(Math.ceil(left / 1000), UNDO_MS / 1000);
}

const SEND_FAILURES: readonly GmailSendFailure[] = [
  'gmail-unavailable',
  'not-connected',
  'access-ended',
  'read-only',
  'already-sent',
  'discarded',
  'sending',
  'discarding',
  'delivery-unknown',
  'bad-address',
  'refused',
  'rate-limited',
  'unreachable',
  'keychain-unavailable',
  'drafts-full',
  'drafts-unreadable',
];

/** The refused Send or Discard's `reason`, or `failed` for anything else (the channel, an unknown reason). */
export function draftFailureOf(error: unknown): DraftFailure {
  if (error instanceof DashboardApiError && error.reason !== undefined) {
    const reason = error.reason as GmailSendFailure;
    if (SEND_FAILURES.includes(reason)) return reason;
  }
  return 'failed';
}

/**
 * A failure the drafts route can explain: the record changed under the card (another window sent or discarded), or
 * the Send may have reached Gmail and its `unknown` record is the card's state now.
 */
export function failureNeedsRecords(failure: DraftFailure): boolean {
  return (
    failure === 'already-sent' ||
    failure === 'discarded' ||
    failure === 'sending' ||
    failure === 'discarding' ||
    failure === 'delivery-unknown' ||
    failure === 'failed'
  );
}

/**
 * The fields a done card shows: a sent or unknown record's own To, Cc, Subject and body when it kept them, else
 * `fields`.
 */
export function doneFields(fields: GmailDraftFields, record: GmailDraftRecord): GmailDraftFields {
  if (record.state !== 'sent' && record.state !== 'unknown') return fields;
  const shown = { ...fields, to: record.to };
  if (record.cc === undefined || record.subject === undefined || record.body === undefined) return shown;
  return { ...shown, cc: record.cc, subject: record.subject, body: record.body };
}

/** The body of the send route: the account it goes out from, and the card's fields as the person left them. */
export function sendBody(account: string, fields: GmailDraftFields): GmailSendInput {
  const body: GmailSendInput = { account, to: fields.to.trim(), subject: fields.subject, body: fields.body };
  if (fields.cc.trim() !== '') body.cc = fields.cc.trim();
  if (fields.threadId !== null) body.threadId = fields.threadId;
  return body;
}

/** The accounts a draft may go out from: connected and allowed to send; else every connected one (read only). */
export function fromChoices(gmail: GmailState | null): string[] {
  if (gmail === null) return [];
  const connected = gmail.accounts.filter((account) => account.status === 'connected');
  const sendable = connected.filter((account) => account.canSend);
  return (sendable.length > 0 ? sendable : connected).map((account) => account.email);
}

/** `account`: what Allow sending or Connect again is for; null for a Connect that adds an account. */
export type DraftBlock =
  | { kind: 'unavailable' }
  | { kind: 'not-connected'; account: string | null }
  | { kind: 'ended'; account: string }
  | { kind: 'keychain' }
  | { kind: 'read-only'; account: string };

/**
 * What keeps Send from `account` from working now, from the live Gmail state; null when Send may run (or the state is
 * not known). With no account picked yet, only a Gmail with no connected account blocks.
 */
export function draftBlock(gmail: GmailState | null, account: string | null): DraftBlock | null {
  if (gmail === null) return null;
  if (gmail.status === 'unavailable') return { kind: 'unavailable' };
  if (account === null) {
    switch (gmail.status) {
      case 'not-connected':
      case 'connecting':
        return { kind: 'not-connected', account: null };
      case 'access-ended': {
        const ended = gmail.accounts.find((a) => a.status === 'access-ended');
        return ended === undefined ? { kind: 'not-connected', account: null } : { kind: 'ended', account: ended.email };
      }
      case 'keychain-error':
        return { kind: 'keychain' };
      case 'connected':
        return null;
    }
  }
  const held = gmail.accounts.find((a) => a.email === account);
  if (held === undefined) return { kind: 'not-connected', account };
  switch (held.status) {
    case 'access-ended':
      return { kind: 'ended', account };
    case 'keychain-error':
      return { kind: 'keychain' };
    case 'connected':
      return held.canSend ? null : { kind: 'read-only', account };
  }
}

/**
 * Gmail's web pages open in the draft's account. Google picks the account from `authuser`; an address in the path
 * (`/mail/u/<address>/`) gets Gmail's "Temporary Error (404)".
 */
function gmailWeb(account: string | null): string {
  return account === null
    ? 'https://mail.google.com/mail/u/0/'
    : `https://mail.google.com/mail/?authuser=${encodeURIComponent(account)}`;
}

/** Gmail's Sent mail: where the person checks a draft whose delivery is unknown. */
export function gmailSentUrl(account: string | null): string {
  return `${gmailWeb(account)}#sent`;
}

/** Gmail's web page for a sent message. */
export function gmailMessageUrl(messageId: string, account: string | null): string {
  return `${gmailWeb(account)}#all/${encodeURIComponent(messageId)}`;
}
