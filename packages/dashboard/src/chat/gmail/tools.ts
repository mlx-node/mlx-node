/**
 * The three tools of the `mlx_gmail` server. There is no send tool: `gmail_draft` makes no Google call, and only the
 * user's Send button in Portato sends mail. Arguments are read leniently where that is safe (small models send sloppy
 * input); every result is one text written by the `result-text` writers, and every failure is a `GMAIL_ERROR` code:
 * nothing is rethrown and nothing reaches stderr. The access token is read from its file at every call and leaves this
 * process only in the `Authorization` header to `gmail.googleapis.com`.
 */

import { GMAIL_ORIGIN, googleRequest, isLoopbackHttpOrigin, list, record, text, type GoogleReply } from './http.js';
import { decodeEntities, header, messageText, messageTime } from './message.js';
import {
  formatDraftText,
  formatErrorText,
  formatMessageBlock,
  formatSearchText,
  isGmailId,
  threadHead,
  type GmailErrorCode,
  type GmailSearchItem,
  type GmailThreadMessage,
} from './result-text.js';
import { readTokenFile } from './token-file.js';

export const DEFAULT_MAX = 10;
export const MAX_RESULTS = 25;
export const MAX_QUERY_CHARS = 500;
/** The thread text the model gets, headers and bodies together. */
export const THREAD_MAX_CHARS = 24_000;
export const MAX_CALLS_IN_FLIGHT = 4;

export const TOOL_DEFINITIONS = [
  {
    name: 'gmail_search',
    description:
      "Search the user's Gmail with Gmail search words (from:, to:, subject:, is:unread, newer_than:2d, has:attachment). Returns sender, subject, date, unread, a short excerpt and the thread id of each email.",
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['query'],
      properties: {
        query: { type: 'string', minLength: 1, maxLength: MAX_QUERY_CHARS, description: 'Gmail search words' },
        max: { type: 'integer', minimum: 1, maximum: MAX_RESULTS, description: 'How many emails. Default 10' },
      },
    },
  },
  {
    name: 'gmail_read',
    description:
      'Read one email thread as plain text: each message with sender, date and attachment names, newest last. Takes a thread id from gmail_search.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['threadId'],
      properties: { threadId: { type: 'string', maxLength: 64, description: 'The thread id' } },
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
      },
    },
  },
] as const;

export interface GmailConfig {
  /** The access token file, read at every call; '' reads as no token. */
  tokenFile: string;
  /** Gmail's origin: production leaves `MLX_GMAIL_API_BASE` unset; a loopback `http` origin is taken for tests. */
  apiBase: string;
}

/** The `MLX_GMAIL_*` variables. An API base that is not a loopback test origin reads as Gmail's own. */
export function readGmailConfig(env: NodeJS.ProcessEnv): GmailConfig {
  const base = env.MLX_GMAIL_API_BASE ?? '';
  return {
    tokenFile: env.MLX_GMAIL_TOKEN_FILE ?? '',
    apiBase: base !== '' && isLoopbackHttpOrigin(base) ? base : GMAIL_ORIGIN,
  };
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

function digitsOnly(value: string): boolean {
  if (value === '' || value.length > 4) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c < 48 || c > 57) return false;
  }
  return true;
}

/** Search arguments, or null for a missing or empty query. `max` is clamped to 1…25; anything unreadable is 10. */
export function searchArgs(args: unknown): { query: string; max: number } | null {
  const r = record(args);
  if (r === null || typeof r.query !== 'string') return null;
  const query = Array.from(r.query.trim()).slice(0, MAX_QUERY_CHARS).join('');
  if (query === '') return null;
  let max: number | null = null;
  if (typeof r.max === 'number' && Number.isFinite(r.max)) max = Math.trunc(r.max);
  else if (typeof r.max === 'string' && digitsOnly(r.max.trim())) max = Number(r.max.trim());
  return { query, max: max === null ? DEFAULT_MAX : Math.min(MAX_RESULTS, Math.max(1, max)) };
}

/** The thread id, or null. A model may write `thread_id` or `id`. */
export function readArgs(args: unknown): string | null {
  const r = record(args);
  if (r === null) return null;
  const raw = [r.threadId, r.thread_id, r.id].find((v) => typeof v === 'string');
  const id = typeof raw === 'string' ? raw.trim() : '';
  return isGmailId(id) ? id : null;
}

/** A draft needs a text `to`, `subject` and `body`; `cc` and `threadId` may be missing. */
export function draftArgs(args: unknown): boolean {
  const r = record(args);
  if (r === null) return false;
  const ok = (v: unknown, optional: boolean): boolean =>
    v === undefined || v === null ? optional : typeof v === 'string';
  return (
    typeof r.to === 'string' &&
    r.to.trim() !== '' &&
    ok(r.subject, false) &&
    ok(r.body, false) &&
    ok(r.cc, true) &&
    ok(r.threadId, true)
  );
}

export interface GmailDeps {
  fetch: typeof fetch;
  sleep?: (ms: number) => Promise<void>;
}

export const PRODUCTION_DEPS: GmailDeps = { fetch: (input, init) => fetch(input, init) };

/** The tool code of a reply that is not 2xx, or of a request that failed. */
export function replyCode(reply: GoogleReply): GmailErrorCode {
  if (reply.kind === 'failed')
    return reply.code === 'timeout' ? 'timeout' : reply.code === 'offline' ? 'offline' : 'gmail-error';
  if (reply.status === 401) return 'needs-token';
  if (reply.status === 403) return 'no-access';
  if (reply.status === 404) return 'not-found';
  if (reply.status === 429) return 'rate-limited';
  if (reply.status === 400) return 'bad-request';
  return 'gmail-error';
}

class ToolFailure extends Error {
  readonly code: GmailErrorCode;
  constructor(code: GmailErrorCode) {
    super(code);
    this.code = code;
  }
}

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
    if (name === 'gmail_draft') return draftArgs(args) ? formatDraftText() : formatErrorText('bad-request');
    if (name === 'gmail_search') {
      const parsed = searchArgs(args);
      if (parsed === null) return formatErrorText('bad-request');
      return this.run((token) => this.searchMail(token, parsed.query, parsed.max));
    }
    if (name === 'gmail_read') {
      const threadId = readArgs(args);
      if (threadId === null) return formatErrorText('bad-request');
      return this.run((token) => this.readThread(token, threadId));
    }
    return formatErrorText('bad-request');
  }

  /** One tool call: the token read fresh, at most {@link MAX_CALLS_IN_FLIGHT} at a time, any throw a `gmail-error`. */
  private async run(request: (token: string) => Promise<string>): Promise<string> {
    const token = readTokenFile(this.config.tokenFile);
    if (token === null) return formatErrorText('needs-token');
    if (this.inFlight >= MAX_CALLS_IN_FLIGHT) return formatErrorText('rate-limited');
    this.inFlight += 1;
    try {
      return await request(token);
    } catch (error) {
      return formatErrorText(error instanceof ToolFailure ? error.code : 'gmail-error');
    } finally {
      this.inFlight -= 1;
    }
  }

  private async get(
    token: string,
    path: string,
    query: ReadonlyArray<readonly [string, string]>,
  ): Promise<Record<string, unknown>> {
    const reply = await googleRequest({
      fetch: this.deps.fetch,
      sleep: this.deps.sleep,
      baseUrl: this.config.apiBase,
      method: 'GET',
      path,
      query,
      token,
    });
    if (reply.kind !== 'response' || reply.status < 200 || reply.status > 299) throw new ToolFailure(replyCode(reply));
    const json = record(reply.json);
    if (json === null) throw new ToolFailure('gmail-error');
    return json;
  }

  private async searchMail(token: string, query: string, max: number): Promise<string> {
    const listed = await this.get(token, '/gmail/v1/users/me/messages', [
      ['q', query],
      ['maxResults', String(max)],
    ]);
    const ids = list(listed.messages)
      .map(record)
      .map((m) => text(m?.id))
      .filter(isGmailId)
      .slice(0, max);
    const items = await Promise.all(
      ids.map(async (id): Promise<Omit<GmailSearchItem, 'n'>> => {
        const message = await this.get(token, `/gmail/v1/users/me/messages/${id}`, [
          ['format', 'metadata'],
          ['metadataHeaders', 'From'],
          ['metadataHeaders', 'To'],
          ['metadataHeaders', 'Subject'],
          ['metadataHeaders', 'Date'],
        ]);
        const payload = record(message.payload);
        const threadId = text(message.threadId);
        return {
          id,
          threadId: isGmailId(threadId) ? threadId : id,
          unread: list(message.labelIds).includes('UNREAD'),
          from: header(payload, 'From'),
          to: header(payload, 'To'),
          date: messageTime(message),
          subject: header(payload, 'Subject'),
          snippet: decodeEntities(text(message.snippet)),
        };
      }),
    );
    return formatSearchText(query, items);
  }

  private async readThread(token: string, threadId: string): Promise<string> {
    const thread = await this.get(token, `/gmail/v1/users/me/threads/${threadId}`, [['format', 'full']]);
    const raw = list(thread.messages)
      .map(record)
      .filter((m): m is Record<string, unknown> => m !== null);
    if (raw.length === 0) throw new ToolFailure('not-found');
    const messages: GmailThreadMessage[] = raw.map((m) => {
      const payload = record(m.payload);
      const body = messageText(payload);
      const id = text(m.id);
      return {
        id: isGmailId(id) ? id : threadId,
        from: header(payload, 'From'),
        to: header(payload, 'To'),
        cc: header(payload, 'Cc'),
        date: messageTime(m),
        attachments: body.attachments,
        text: body.text,
      };
    });
    const subject = header(record(raw[0]!.payload), 'Subject');
    return threadText(threadId, subject, messages);
  }
}

/** Cuts at most `max` characters without splitting a surrogate pair. */
function cutAt(value: string, max: number): string {
  if (value.length <= max) return value;
  let end = Math.max(0, max);
  const c = value.charCodeAt(end - 1);
  if (c >= 0xd800 && c <= 0xdbff) end -= 1;
  return value.slice(0, end);
}

/**
 * The thread as the model reads it, at most {@link THREAD_MAX_CHARS} characters: the newest messages that fit whole,
 * oldest first; when even the newest does not fit, its text is cut.
 */
export function threadText(
  threadId: string,
  subject: string,
  messages: readonly GmailThreadMessage[],
  max = THREAD_MAX_CHARS,
): string {
  const total = messages.length;
  const blocks = messages.map((m, i) => formatMessageBlock(m, i + 1, total));
  let used = 0;
  let first = total;
  while (first > 0 && used + blocks[first - 1]!.length + 1 <= max) {
    used += blocks[first - 1]!.length + 1;
    first -= 1;
  }
  if (first === total) {
    const last = messages[total - 1]!;
    const shell = formatMessageBlock({ ...last, text: '' }, total, total).length;
    const kept = { ...last, text: cutAt(last.text, max - shell - 1) };
    return `${threadHead(threadId, subject, total, 1, true)}\n\n${formatMessageBlock(kept, total, total)}`;
  }
  const shown = blocks.slice(first);
  return `${threadHead(threadId, subject, total, shown.length, false)}\n\n${shown.join('\n')}`;
}
