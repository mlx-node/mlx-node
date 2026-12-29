/**
 * The four tools of the `mlx_imessage` server. `send_message` only drafts an outbound iMessage for user confirmation
 * in Portato; only the user's Send button in Portato sends a message. Arguments are read leniently where that is safe
 * (small models send camelCase or sloppy casing); every result is one text written by the `result-text` writers, and
 * every failure is an `IMESSAGE_ERROR` code: nothing is rethrown and nothing reaches stderr. This process holds no
 * secrets and touches no database or external host: each call is asked of the Portato host over its local socket with
 * the session's key (`broker-client.ts`), and the host answers with the result text.
 */

import { askBroker, type BrokerTarget } from './broker-client.js';
import { isKeyText, type IMessageBrokerRequest } from './broker-wire.js';
import type { McpToolHost } from './mcp.js';
import { formatErrorText } from './result-text.js';

export const DEFAULT_CHATS_LIMIT = 20;
export const MAX_CHATS_LIMIT = 50;
export const DEFAULT_MESSAGES_LIMIT = 30;
export const MAX_MESSAGES_LIMIT = 100;
export const DEFAULT_SEARCH_LIMIT = 20;
export const MAX_SEARCH_LIMIT = 50;
export const MAX_QUERY_CHARS = 500;
export const MAX_TEXT_CHARS = 20_000;
export const MAX_CALLS_IN_FLIGHT = 4;

const MAX_TARGET_CHARS = 500;
const MAX_CONTACT_CHARS = 320;
const MAX_DATE_CHARS = 100;
const MAX_PATH_CHARS = 2048;

export const TOOL_DEFINITIONS = [
  {
    name: 'list_chats',
    description:
      'List recent 1:1 and group iMessage/SMS/RCS conversations with resolved contact names and chat.guid. The "you:" line holds the name and addresses of the user.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        limit: {
          type: 'integer',
          minimum: 1,
          maximum: MAX_CHATS_LIMIT,
          description: `How many conversations to return. Default ${DEFAULT_CHATS_LIMIT}`,
        },
        query: {
          type: 'string',
          maxLength: MAX_QUERY_CHARS,
          description: 'Filter conversations by contact name, handle, or chat title',
        },
      },
    },
  },
  {
    name: 'get_messages',
    description: 'Fetch decoded message history and attachment metadata for a chat (chat.guid or contact handle).',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['chat_id'],
      properties: {
        chat_id: {
          type: 'string',
          minLength: 1,
          maxLength: MAX_TARGET_CHARS,
          description:
            'The chat.guid from list_chats, a contact handle (phone number or email), or "me" for the chat of the user with themself',
        },
        since: {
          type: 'string',
          maxLength: MAX_DATE_CHARS,
          description: 'Only include messages at or after this ISO-8601 date/time or relative offset',
        },
        limit: {
          type: 'integer',
          minimum: 1,
          maximum: MAX_MESSAGES_LIMIT,
          description: `How many messages to return. Default ${DEFAULT_MESSAGES_LIMIT}`,
        },
      },
    },
  },
  {
    name: 'search_messages',
    description: 'Search the local FTS5 message mirror with optional contact and date filters.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['query'],
      properties: {
        query: {
          type: 'string',
          minLength: 1,
          maxLength: MAX_QUERY_CHARS,
          description: 'Words to search for in message text',
        },
        contact: {
          type: 'string',
          maxLength: MAX_CONTACT_CHARS,
          description: 'Filter results to a specific contact name, phone number, email, or chat.guid',
        },
        date_range: {
          type: 'object',
          additionalProperties: false,
          description: 'Optional date range filter',
          properties: {
            since: {
              type: 'string',
              maxLength: MAX_DATE_CHARS,
              description: 'Start date/time (ISO-8601)',
            },
            until: {
              type: 'string',
              maxLength: MAX_DATE_CHARS,
              description: 'End date/time (ISO-8601)',
            },
          },
        },
        since: {
          type: 'string',
          maxLength: MAX_DATE_CHARS,
          description: 'Optional start date/time (ISO-8601)',
        },
        until: {
          type: 'string',
          maxLength: MAX_DATE_CHARS,
          description: 'Optional end date/time (ISO-8601)',
        },
        limit: {
          type: 'integer',
          minimum: 1,
          maximum: MAX_SEARCH_LIMIT,
          description: `How many matching messages to return. Default ${DEFAULT_SEARCH_LIMIT}`,
        },
      },
    },
  },
  {
    name: 'send_message',
    description:
      'Draft an outbound iMessage for user confirmation. The user can edit it and decides whether to send it in the Portato UI; this tool never sends without user confirmation.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['chat_id_or_handle', 'text'],
      properties: {
        chat_id_or_handle: {
          type: 'string',
          minLength: 1,
          maxLength: MAX_TARGET_CHARS,
          description: 'The chat.guid from list_chats, a recipient phone number or email handle, or "me" for the user',
        },
        text: {
          type: 'string',
          maxLength: MAX_TEXT_CHARS,
          description: 'The message text to draft',
        },
        attachment_path: {
          type: 'string',
          maxLength: MAX_PATH_CHARS,
          description: 'Optional absolute file path to attach',
        },
      },
    },
  },
] as const;

export interface IMessageConfig {
  /** The host's socket path or named pipe; '' when the env names none. */
  endpoint: string;
  /** The session's key; '' when the env holds none that reads as one. */
  key: string;
}

/** `MLX_IMESSAGE_ENDPOINT` and `MLX_IMESSAGE_KEY`. */
export function readIMessageConfig(env: NodeJS.ProcessEnv): IMessageConfig {
  const key = env.MLX_IMESSAGE_KEY ?? '';
  return { endpoint: env.MLX_IMESSAGE_ENDPOINT ?? '', key: isKeyText(key) ? key : '' };
}

function endsWith(value: string, suffix: string): boolean {
  return value.length >= suffix.length && value.slice(value.length - suffix.length) === suffix;
}

/**
 * Deletes the `MLX_IMESSAGE_*`, `MLX_GMAIL_*`, `MLX_BROWSER_*`, and `PORTATO_GOOGLE_*` variables, `XAI_API_KEY`, and
 * every name that ends in `_API_KEY`, `_TOKEN`, or `_SECRET`.
 */
export function scrubEnv(env: NodeJS.ProcessEnv): void {
  for (const name of Object.keys(env)) {
    if (
      name.startsWith('MLX_IMESSAGE_') ||
      name.startsWith('MLX_GMAIL_') ||
      name.startsWith('MLX_BROWSER_') ||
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

/** The value of the first key that is present and neither undefined nor null. */
function firstOf(r: Record<string, unknown>, keys: readonly string[]): unknown {
  for (const key of keys) {
    if (Object.hasOwn(r, key) && r[key] !== undefined && r[key] !== null) return r[key];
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

function hasNul(text: string): boolean {
  return text.indexOf('\0') !== -1;
}

function hasLineBreak(text: string): boolean {
  return text.indexOf('\n') !== -1 || text.indexOf('\r') !== -1;
}

/** Clamps a finite number or signed integer string to `1..max`; unreadable or absent values fall back to `fallback`. */
function parseLimit(value: unknown, fallback: number, max: number): number {
  let n: number | null = null;
  if (typeof value === 'number' && Number.isFinite(value)) {
    n = Math.trunc(value);
  } else if (typeof value === 'string') {
    const trimmed = value.trim();
    if (trimmed !== '') {
      const neg = trimmed[0] === '-';
      const digits = neg ? trimmed.slice(1) : trimmed;
      if (digitsOnly(digits)) {
        let start = 0;
        while (start < digits.length && digits.charCodeAt(start) === 48) start += 1;
        const significant = digits.slice(start);
        if (significant === '') n = 0;
        else if (significant.length > 9) return neg ? 1 : max;
        else n = neg ? -Number(significant) : Number(significant);
      }
    }
  }
  return n === null ? fallback : Math.min(max, Math.max(1, n));
}

/**
 * Reads an optional trimmed text field. Absent/null/empty returns `null`; non-string, over-cap, NUL, or disallowed
 * line break returns `false` (`bad-request`).
 */
function optionalText(value: unknown, maxChars: number, singleLine = false): string | null | false {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'string') return false;
  if (hasNul(value)) return false;
  const trimmed = value.trim();
  if (trimmed === '') return null;
  if (trimmed.length > maxChars) return false;
  if (singleLine && hasLineBreak(trimmed)) return false;
  return trimmed;
}

/**
 * Reads a required non-empty trimmed text field. Missing, empty, non-string, over-cap, NUL, or disallowed line break
 * returns `null` (`bad-request`).
 */
function requiredText(value: unknown, maxChars: number, singleLine = false): string | null {
  const parsed = optionalText(value, maxChars, singleLine);
  return typeof parsed === 'string' ? parsed : null;
}

/** Arguments for `list_chats`, or null on invalid input. */
export function listChatsArgs(args: unknown): { limit: number; query: string | null } | null {
  const r = args === undefined || args === null ? {} : record(args);
  if (r === null) return null;
  const query = optionalText(firstOf(r, ['query', 'search', 'filter']), MAX_QUERY_CHARS);
  if (query === false) return null;
  const limit = parseLimit(firstOf(r, ['limit', 'max']), DEFAULT_CHATS_LIMIT, MAX_CHATS_LIMIT);
  return { limit, query };
}

/** Arguments for `get_messages`, or null on invalid input. Accepts camelCase aliases like `chatId`. */
export function getMessagesArgs(args: unknown): { chatId: string; since: string | null; limit: number } | null {
  const r = record(args);
  if (r === null) return null;
  const chatId = requiredText(
    firstOf(r, ['chat_id', 'chatId', 'chat_guid', 'chatGuid', 'guid', 'id', 'handle']),
    MAX_TARGET_CHARS,
    true,
  );
  if (chatId === null) return null;
  const since = optionalText(firstOf(r, ['since', 'after']), MAX_DATE_CHARS, true);
  if (since === false) return null;
  const limit = parseLimit(firstOf(r, ['limit', 'max']), DEFAULT_MESSAGES_LIMIT, MAX_MESSAGES_LIMIT);
  return { chatId, since, limit };
}

/** Arguments for `search_messages`, or null on invalid input. Accepts `date_range` / `dateRange` and flat dates. */
export function searchMessagesArgs(
  args: unknown,
): { query: string; contact: string | null; since: string | null; until: string | null; limit: number } | null {
  const r = record(args);
  if (r === null) return null;
  const query = requiredText(firstOf(r, ['query', 'q']), MAX_QUERY_CHARS);
  if (query === null) return null;
  const contact = optionalText(firstOf(r, ['contact', 'handle', 'chat_id', 'chatId']), MAX_CONTACT_CHARS, true);
  if (contact === false) return null;

  let rangeSince: string | null = null;
  let rangeUntil: string | null = null;
  const rawRange = firstOf(r, ['date_range', 'dateRange']);
  if (rawRange !== undefined) {
    const dr = record(rawRange);
    if (dr === null) return null;
    const rs = optionalText(firstOf(dr, ['since', 'from', 'start']), MAX_DATE_CHARS, true);
    const ru = optionalText(firstOf(dr, ['until', 'to', 'end']), MAX_DATE_CHARS, true);
    if (rs === false || ru === false) return null;
    rangeSince = rs;
    rangeUntil = ru;
  }

  const topSince = optionalText(r.since, MAX_DATE_CHARS, true);
  const topUntil = optionalText(r.until, MAX_DATE_CHARS, true);
  if (topSince === false || topUntil === false) return null;

  const limit = parseLimit(firstOf(r, ['limit', 'max']), DEFAULT_SEARCH_LIMIT, MAX_SEARCH_LIMIT);
  return {
    query,
    contact,
    since: topSince ?? rangeSince,
    until: topUntil ?? rangeUntil,
    limit,
  };
}

const SEND_ATTACHMENT_KEYS = ['attachment_path', 'attachmentPath', 'attachment'] as const;

/**
 * Extracts the attachment path consistently across snake_case/camelCase aliases:
 * - Every provided non-null alias must be a valid single-line path string.
 * - Distinct non-empty values across aliases are rejected (`false` -> `bad-request`).
 * - Otherwise the first defined alias determines the effective value (`""` -> `null`).
 */
function parseAttachmentAliases(r: Record<string, unknown>): string | null | false {
  let firstDefined: string | null | undefined = undefined;
  let seenNonEmpty: string | null = null;
  for (const key of SEND_ATTACHMENT_KEYS) {
    if (!Object.hasOwn(r, key) || r[key] === undefined || r[key] === null) continue;
    const parsed = optionalText(r[key], MAX_PATH_CHARS, true);
    if (parsed === false) return false;
    if (firstDefined === undefined) firstDefined = parsed;
    if (parsed !== null) {
      if (seenNonEmpty !== null && seenNonEmpty !== parsed) return false;
      seenNonEmpty = parsed;
    }
  }
  return firstDefined ?? null;
}

/**
 * Arguments for `send_message`, or null on invalid input. Accepts aliases like `chatIdOrHandle`, `chatId`, `to`, and
 * `attachmentPath`.
 */
export function sendMessageArgs(args: unknown): { target: string; text: string; attachmentPath: string | null } | null {
  const r = record(args);
  if (r === null) return null;
  const target = requiredText(
    firstOf(r, [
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
    MAX_TARGET_CHARS,
    true,
  );
  if (target === null) return null;

  const attachmentPath = parseAttachmentAliases(r);
  if (attachmentPath === false) return null;

  const rawText = firstOf(r, ['text', 'message', 'body']);
  if (typeof rawText !== 'string' || hasNul(rawText) || rawText.length > MAX_TEXT_CHARS) return null;
  if (rawText.trim() === '' && attachmentPath === null) return null;

  return { target, text: rawText, attachmentPath };
}

export interface IMessageDeps {
  /** Asks the host for one iMessage operation; tests pass a fake. */
  ask: (target: BrokerTarget, request: IMessageBrokerRequest) => Promise<string>;
}

export const PRODUCTION_DEPS: IMessageDeps = { ask: (target, request) => askBroker(target, request) };

export class IMessageTools implements McpToolHost {
  private inFlight = 0;
  private readonly config: IMessageConfig;
  private readonly deps: IMessageDeps;

  constructor(config: IMessageConfig, deps: IMessageDeps = PRODUCTION_DEPS) {
    this.config = config;
    this.deps = deps;
  }

  definitions(): readonly unknown[] {
    return TOOL_DEFINITIONS;
  }

  async call(name: string, args: unknown): Promise<string> {
    let request: IMessageBrokerRequest | null = null;
    try {
      if (name === 'list_chats') {
        const parsed = listChatsArgs(args);
        if (parsed !== null) request = { tool: 'list_chats', limit: parsed.limit, query: parsed.query };
      } else if (name === 'get_messages') {
        const parsed = getMessagesArgs(args);
        if (parsed !== null) {
          request = { tool: 'get_messages', chatId: parsed.chatId, since: parsed.since, limit: parsed.limit };
        }
      } else if (name === 'search_messages') {
        const parsed = searchMessagesArgs(args);
        if (parsed !== null) {
          request = {
            tool: 'search_messages',
            query: parsed.query,
            contact: parsed.contact,
            since: parsed.since,
            until: parsed.until,
            limit: parsed.limit,
          };
        }
      } else if (name === 'send_message') {
        const parsed = sendMessageArgs(args);
        if (parsed !== null) {
          request = {
            tool: 'send_message',
            target: parsed.target,
            text: parsed.text,
            attachmentPath: parsed.attachmentPath,
          };
        }
      }
    } catch {
      return formatErrorText('bad-request');
    }
    if (request === null) return formatErrorText('bad-request');
    return this.run(request);
  }

  /** One call asked of the host, at most {@link MAX_CALLS_IN_FLIGHT} at a time; no key or endpoint is `unavailable`. */
  private async run(request: IMessageBrokerRequest): Promise<string> {
    if (this.config.endpoint === '' || this.config.key === '') return formatErrorText('unavailable');
    if (this.inFlight >= MAX_CALLS_IN_FLIGHT) return formatErrorText('rate-limited');
    this.inFlight += 1;
    try {
      return await this.deps.ask({ endpoint: this.config.endpoint, key: this.config.key }, request);
    } catch {
      return formatErrorText('imessage-error');
    } finally {
      this.inFlight -= 1;
    }
  }
}
