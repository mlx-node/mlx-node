/**
 * The three tools of the `mlx_gmail` server. There is no send tool: `gmail_draft` makes no Google call (it asks the
 * host only which account the draft goes out from), and only the user's Send button in Portato sends mail. Arguments are read leniently where that is safe (small models send sloppy
 * input); every result is one text written by the `result-text` writers, and every failure is a `GMAIL_ERROR` code:
 * nothing is rethrown and nothing reaches stderr. This process holds no Google token and calls no Google host: each
 * call is asked of the Portato host over its local socket with the session's key (`broker-client.ts`), and the host
 * answers with the result text. Which accounts a call may reach is the host's to decide, at each call.
 */

import { askBroker, type BrokerTarget } from './broker-client.js';
import { isKeyText, type BrokerRequest } from './broker-wire.js';
import { formatErrorText, isGmailId } from './result-text.js';

export const DEFAULT_MAX = 10;
export const MAX_RESULTS = 25;
export const MAX_QUERY_CHARS = 500;
export const MAX_CALLS_IN_FLIGHT = 4;

export const TOOL_DEFINITIONS = [
  {
    name: 'gmail_search',
    description:
      "Search the user's Gmail with Gmail search words (from:, to:, subject:, is:unread, newer_than:2d, has:attachment). Returns sender, subject, date, unread, a short excerpt and the thread id of each email. Searches every account that is on unless account is given; with several accounts each email names its account.",
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['query'],
      properties: {
        query: { type: 'string', minLength: 1, maxLength: MAX_QUERY_CHARS, description: 'Gmail search words' },
        max: { type: 'integer', minimum: 1, maximum: MAX_RESULTS, description: 'How many emails. Default 10' },
        account: { type: 'string', maxLength: 320, description: 'Search only this account (its email address)' },
      },
    },
  },
  {
    name: 'gmail_read',
    description:
      'Read one email thread as plain text: each message with sender, date and attachment names, newest last. Takes a thread id from gmail_search, and its account when the result names one.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['threadId'],
      properties: {
        threadId: { type: 'string', maxLength: 64, description: 'The thread id' },
        account: { type: 'string', maxLength: 320, description: 'The account of the thread, from gmail_search' },
      },
    },
  },
  {
    name: 'gmail_draft',
    description:
      'Show a draft email to the user. The user can edit it and decides whether to send it. You cannot send mail.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['to', 'subject', 'body'],
      properties: {
        to: { type: 'string', description: 'Addresses, separated by commas' },
        cc: { type: 'string', description: 'Cc addresses, separated by commas' },
        subject: { type: 'string', description: 'For a reply: Re: and the subject of the thread' },
        body: { type: 'string', description: 'The text of the email' },
        threadId: { type: 'string', description: 'For a reply: the thread id' },
        from: {
          type: 'string',
          description: 'The account to send from (its email address). A reply uses its thread account',
        },
      },
    },
  },
] as const;

export interface GmailConfig {
  /** The host's socket path or named pipe; '' when the env names none. */
  endpoint: string;
  /** The session's key; '' when the env holds none that reads as one. */
  key: string;
}

/** `MLX_GMAIL_ENDPOINT` and `MLX_GMAIL_KEY`. */
export function readGmailConfig(env: NodeJS.ProcessEnv): GmailConfig {
  const key = env.MLX_GMAIL_KEY ?? '';
  return { endpoint: env.MLX_GMAIL_ENDPOINT ?? '', key: isKeyText(key) ? key : '' };
}

function endsWith(value: string, suffix: string): boolean {
  return value.length >= suffix.length && value.slice(value.length - suffix.length) === suffix;
}

/** Deletes the `MLX_GMAIL_*` and `PORTATO_GOOGLE_*` variables, `XAI_API_KEY`, and every name that ends in `_API_KEY`, `_TOKEN` or `_SECRET`. */
export function scrubEnv(env: NodeJS.ProcessEnv): void {
  for (const name of Object.keys(env)) {
    if (
      name.startsWith('MLX_GMAIL_') ||
      name.startsWith('PORTATO_GOOGLE_') ||
      name === 'XAI_API_KEY' ||
      endsWith(name, '_API_KEY') ||
      endsWith(name, '_TOKEN') ||
      endsWith(name, '_SECRET')
    ) {
      delete env[name];
    }
  }
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function digitsOnly(value: string): boolean {
  if (value === '' || value.length > 4) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c < 48 || c > 57) return false;
  }
  return true;
}

/**
 * An account the model named: trimmed and lowercased; null when it named none. A value that is not an address is
 * `false`: the call is a bad request.
 */
function accountArg(value: unknown): string | null | false {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'string') return false;
  const id = value.trim().toLowerCase();
  if (id === '') return null;
  if (id.length < 3 || id.length > 320) return false;
  let at = 0;
  for (let i = 0; i < id.length; i++) {
    const c = id.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f || c === 0x3c || c === 0x3e || c === 0x22 || c === 0x2c) return false;
    if (c === 0x40) at += 1;
  }
  return at === 1 && !id.startsWith('@') && !id.endsWith('@') ? id : false;
}

/** Search arguments, or null for a missing or empty query. `max` is clamped to 1…25; anything unreadable is 10. */
export function searchArgs(args: unknown): { query: string; max: number; account: string | null } | null {
  const r = record(args);
  if (r === null || typeof r.query !== 'string') return null;
  const query = Array.from(r.query.trim()).slice(0, MAX_QUERY_CHARS).join('');
  if (query === '') return null;
  const account = accountArg(r.account);
  if (account === false) return null;
  let max: number | null = null;
  if (typeof r.max === 'number' && Number.isFinite(r.max)) max = Math.trunc(r.max);
  else if (typeof r.max === 'string' && digitsOnly(r.max.trim())) max = Number(r.max.trim());
  return { query, max: max === null ? DEFAULT_MAX : Math.min(MAX_RESULTS, Math.max(1, max)), account };
}

/** The thread id and account, or null. A model may write `thread_id` or `id`. */
export function readArgs(args: unknown): { threadId: string; account: string | null } | null {
  const r = record(args);
  if (r === null) return null;
  const raw = [r.threadId, r.thread_id, r.id].find((v) => typeof v === 'string');
  const id = typeof raw === 'string' ? raw.trim() : '';
  const account = accountArg(r.account);
  return isGmailId(id) && account !== false ? { threadId: id, account } : null;
}

/**
 * A draft needs a text `to`, `subject` and `body`; `cc`, `threadId` and `from` may be missing. Its thread and account
 * are what the host is asked about; null for input that does not fit.
 */
export function draftArgs(args: unknown): { threadId: string | null; from: string | null } | null {
  const r = record(args);
  if (r === null) return null;
  const ok = (v: unknown, optional: boolean): boolean =>
    v === undefined || v === null ? optional : typeof v === 'string';
  if (
    !(
      typeof r.to === 'string' &&
      r.to.trim() !== '' &&
      ok(r.subject, false) &&
      ok(r.body, false) &&
      ok(r.cc, true) &&
      ok(r.threadId, true)
    )
  ) {
    return null;
  }
  const from = accountArg(r.from ?? r.account);
  if (from === false) return null;
  const thread = typeof r.threadId === 'string' ? r.threadId.trim() : '';
  if (thread !== '' && !isGmailId(thread)) return null;
  return { threadId: thread === '' ? null : thread, from };
}

export interface GmailDeps {
  /** Asks the host for one read; tests pass a fake. */
  ask: (target: BrokerTarget, request: BrokerRequest) => Promise<string>;
}

export const PRODUCTION_DEPS: GmailDeps = { ask: (target, request) => askBroker(target, request) };

export class GmailTools {
  private inFlight = 0;
  private readonly config: GmailConfig;
  private readonly deps: GmailDeps;

  constructor(config: GmailConfig, deps: GmailDeps = PRODUCTION_DEPS) {
    this.config = config;
    this.deps = deps;
  }

  definitions(): readonly unknown[] {
    return TOOL_DEFINITIONS;
  }

  async call(name: string, args: unknown): Promise<string> {
    if (name === 'gmail_draft') {
      const parsed = draftArgs(args);
      if (parsed === null) return formatErrorText('bad-request');
      return this.run({ tool: 'gmail_draft', threadId: parsed.threadId, from: parsed.from });
    }
    if (name === 'gmail_search') {
      const parsed = searchArgs(args);
      if (parsed === null) return formatErrorText('bad-request');
      return this.run({ tool: 'gmail_search', query: parsed.query, max: parsed.max, account: parsed.account });
    }
    if (name === 'gmail_read') {
      const parsed = readArgs(args);
      if (parsed === null) return formatErrorText('bad-request');
      return this.run({ tool: 'gmail_read', threadId: parsed.threadId, account: parsed.account });
    }
    return formatErrorText('bad-request');
  }

  /** One call asked of the host, at most {@link MAX_CALLS_IN_FLIGHT} at a time; no key or endpoint is `needs-token`. */
  private async run(request: BrokerRequest): Promise<string> {
    if (this.config.endpoint === '' || this.config.key === '') return formatErrorText('needs-token');
    if (this.inFlight >= MAX_CALLS_IN_FLIGHT) return formatErrorText('rate-limited');
    this.inFlight += 1;
    try {
      return await this.deps.ask({ endpoint: this.config.endpoint, key: this.config.key }, request);
    } catch {
      return formatErrorText('gmail-error');
    } finally {
      this.inFlight -= 1;
    }
  }
}
