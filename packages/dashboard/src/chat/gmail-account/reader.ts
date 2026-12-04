/**
 * The two reads `mlx_gmail` may ask the host for, made here with an account's token the host keeps in memory: a
 * search of one account (the list, then each message's headers) and one thread as plain text. Only `GET` to `gmail.googleapis.com`; nothing here
 * can send, draft or change mail. Every answer is one text of the `result-text` writers; every failure is a
 * `GMAIL_ERROR` code, never Google's own text.
 */

import type { BrokerRequest } from '../gmail/broker-wire.js';
import { googleRequest, list, record, text, type GoogleReply } from '../gmail/http.js';
import { decodeEntities, header, messageMs, messageText, messageTime } from '../gmail/message.js';
import {
  formatErrorText,
  formatMessageBlock,
  formatSearchText,
  isGmailId,
  threadHead,
  type GmailErrorCode,
  type GmailSearchItem,
  type GmailThreadMessage,
  type GmailUnsearched,
} from '../gmail/result-text.js';

/** The thread text the model gets, headers and bodies together. */
export const THREAD_MAX_CHARS = 24_000;
/** A search text past this is not one the host passes on (headers are the senders' own). */
export const SEARCH_MAX_CHARS = 100_000;

export interface ReadDeps {
  fetch: typeof fetch;
  /** Gmail's origin, or a loopback test origin. */
  baseUrl: string;
  /** Ends every Google call of the read at once. */
  signal: AbortSignal;
  sleep?: (ms: number) => Promise<void>;
}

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

class ReadFailure extends Error {
  readonly code: GmailErrorCode;
  constructor(code: GmailErrorCode) {
    super(code);
    this.code = code;
  }
}

function failureCode(error: unknown): GmailErrorCode {
  return error instanceof ReadFailure ? error.code : 'gmail-error';
}

/** One search of one account: its results, newest first as Gmail lists them, or the error code. Never throws. */
export async function searchAccount(
  token: string,
  query: string,
  max: number,
  deps: ReadDeps,
): Promise<SearchHit[] | { error: GmailErrorCode }> {
  try {
    return await searchMail(token, query, max, deps);
  } catch (error) {
    return { error: failureCode(error) };
  }
}

/** One thread of one account as its result text (`account` named in it when given), or a `GMAIL_ERROR` text. */
export async function readThreadText(
  token: string,
  threadId: string,
  account: string | null,
  deps: ReadDeps,
): Promise<string> {
  try {
    return await readThread(token, threadId, account, deps);
  } catch (error) {
    return formatErrorText(failureCode(error));
  }
}

/** One account's search of `mlx_gmail` as its result text: what a single account answers. */
export async function readMail(
  request: Extract<BrokerRequest, { tool: 'gmail_search' | 'gmail_read' }>,
  token: string,
  deps: ReadDeps,
): Promise<string> {
  if (request.tool === 'gmail_read') return readThreadText(token, request.threadId, null, deps);
  const hits = await searchAccount(token, request.query, request.max, deps);
  if (!Array.isArray(hits)) return formatErrorText(hits.error);
  return searchText(
    request.query,
    hits.map(({ at: _at, ...hit }) => ({ ...hit, account: null })),
  );
}

/** The search text, or `gmail-error` past {@link SEARCH_MAX_CHARS}. */
export function searchText(
  query: string,
  items: ReadonlyArray<Omit<GmailSearchItem, 'n'>>,
  accounts: readonly string[] = [],
  unsearched: readonly GmailUnsearched[] = [],
): string {
  const out = formatSearchText(query, items, accounts, unsearched);
  return out.length > SEARCH_MAX_CHARS ? formatErrorText('gmail-error') : out;
}

/** A search result of one account, before it is numbered and tagged. `at`: its time in ms, for ordering only. */
export type SearchHit = Omit<GmailSearchItem, 'n' | 'account'> & { at: number | null };

async function get(
  token: string,
  path: string,
  query: ReadonlyArray<readonly [string, string]>,
  deps: ReadDeps,
): Promise<Record<string, unknown>> {
  const reply = await googleRequest({
    fetch: deps.fetch,
    sleep: deps.sleep,
    baseUrl: deps.baseUrl,
    method: 'GET',
    path,
    query,
    token,
    signal: deps.signal,
  });
  if (reply.kind !== 'response' || reply.status < 200 || reply.status > 299) throw new ReadFailure(replyCode(reply));
  const json = record(reply.json);
  if (json === null) throw new ReadFailure('gmail-error');
  return json;
}

async function searchMail(token: string, query: string, max: number, deps: ReadDeps): Promise<SearchHit[]> {
  const listed = await get(
    token,
    '/gmail/v1/users/me/messages',
    [
      ['q', query],
      ['maxResults', String(max)],
    ],
    deps,
  );
  const ids = list(listed.messages)
    .map(record)
    .map((m) => text(m?.id))
    .filter(isGmailId)
    .slice(0, max);
  return Promise.all(
    ids.map(async (id): Promise<SearchHit> => {
      const message = await get(
        token,
        `/gmail/v1/users/me/messages/${id}`,
        [
          ['format', 'metadata'],
          ['metadataHeaders', 'From'],
          ['metadataHeaders', 'To'],
          ['metadataHeaders', 'Subject'],
          ['metadataHeaders', 'Date'],
        ],
        deps,
      );
      const payload = record(message.payload);
      const threadId = text(message.threadId);
      return {
        id,
        threadId: isGmailId(threadId) ? threadId : id,
        unread: list(message.labelIds).includes('UNREAD'),
        from: header(payload, 'From'),
        to: header(payload, 'To'),
        date: messageTime(message),
        at: messageMs(message),
        subject: header(payload, 'Subject'),
        snippet: decodeEntities(text(message.snippet)),
      };
    }),
  );
}

async function readThread(token: string, threadId: string, account: string | null, deps: ReadDeps): Promise<string> {
  const thread = await get(token, `/gmail/v1/users/me/threads/${threadId}`, [['format', 'full']], deps);
  const raw = list(thread.messages)
    .map(record)
    .filter((m): m is Record<string, unknown> => m !== null);
  if (raw.length === 0) throw new ReadFailure('not-found');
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
  return threadText(threadId, subject, messages, THREAD_MAX_CHARS, account);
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
  account: string | null = null,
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
    return `${threadHead(threadId, subject, total, 1, true, account)}\n\n${formatMessageBlock(kept, total, total)}`;
  }
  const shown = blocks.slice(first);
  return `${threadHead(threadId, subject, total, shown.length, false, account)}\n\n${shown.join('\n')}`;
}
