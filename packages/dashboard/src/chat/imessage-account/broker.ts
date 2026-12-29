/**
 * The host's side of `mlx_imessage`: a local socket that answers only the four scoped requests (`list_chats`,
 * `get_messages`, `search_messages`, and confirmation-gated `send_message` draft previews) for a live session key.
 * No request ever delivers an iMessage directly (Send stays the page's confirmation route).
 *
 * One endpoint per Control Panel run: a Unix domain socket `i-<random>.sock` in a 0700 folder of app data, or, when
 * that path exceeds the ~104-byte `sun_path` limit, in a fresh 0700 folder under the system temp folder (`mlxi-`); on
 * Windows a named pipe `\\.\pipe\mlx-imessage-<random>`.
 *
 * Fail-closed private-read gate: before returning private iMessage text to a session that has not yet been marked as
 * having read private data, the broker invokes `onPrivateRead(key)`. If the callback returns `false` or throws (for
 * example, if web-consent gates could not be armed), the broker clears `privateRead` and replaces the reply with
 * `formatErrorText('imessage-error')` so private iMessage text never reaches the model ungated.
 */

import { createHash, randomBytes } from 'node:crypto';
import { chmod, mkdir, mkdtemp, readdir, rm, unlink } from 'node:fs/promises';
import { connect, createServer, type Server, type Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  HOST_READ_MS,
  isKeyText,
  REQUEST_ARRIVE_MS,
  REQUEST_MAX_BYTES,
  replyLine,
  type IMessageBrokerRequest,
} from '../imessage/broker-wire.js';
import { formatErrorText } from '../imessage/result-text.js';
import type { KeyUse } from '../key-use.js';
import type { ChatMode } from '../types.js';

/** `sun_path` holds 104 bytes on macOS (108 on Linux) with its trailing NUL: a path stays at or under this. */
export const SOCKET_PATH_MAX = 103;
/** Reads answered at once; one more is told to slow down. */
export const READS_IN_FLIGHT_MAX = 16;

export const LIST_CHATS_LIMIT_MAX = 100;
export const MESSAGES_LIMIT_MAX = 200;
export const SEARCH_LIMIT_MAX = 100;

const QUERY_MAX_CHARS = 500;
const CHAT_ID_MAX_CHARS = 512;
const CONTACT_MAX_CHARS = 320;
const DATE_FILTER_MAX_CHARS = 128;
const TARGET_MAX_CHARS = 512;
const SEND_TEXT_MAX_CHARS = 20_000;
const ATTACHMENT_PATH_MAX_CHARS = 4_096;

const SOCKET_PREFIX = 'i-';
const SOCKET_SUFFIX = '.sock';

/** The endpoint of one run in `dir` (`id`: random hex), or null for a Unix path past {@link SOCKET_PATH_MAX}. */
export function imessageBrokerEndpoint(
  dir: string,
  id: string,
  platform: NodeJS.Platform = process.platform,
): string | null {
  if (platform === 'win32') return `\\\\.\\pipe\\mlx-imessage-${id}`;
  const path = join(dir, `${SOCKET_PREFIX}${id}${SOCKET_SUFFIX}`);
  return Buffer.byteLength(path) <= SOCKET_PATH_MAX ? path : null;
}

/** True when nothing listens on the socket `path` any more. */
function refused(path: string): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = connect(path);
    const done = (gone: boolean): void => {
      socket.destroy();
      resolve(gone);
    };
    socket.setTimeout(1_000, () => done(false));
    socket.once('connect', () => done(false));
    socket.once('error', (error: NodeJS.ErrnoException) =>
      done(error.code === 'ECONNREFUSED' || error.code === 'ENOENT'),
    );
  });
}

function plain(value: unknown): Record<string, unknown> | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null ? (value as Record<string, unknown>) : null;
}

function exactKeys(value: Record<string, unknown>, keys: readonly string[]): boolean {
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((k) => Object.hasOwn(value, k));
}

function hasControlChar(text: string): boolean {
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 0x20 || c === 0x7f) return true;
  }
  return false;
}

function hasNulChar(text: string): boolean {
  return text.includes('\0');
}

function boundedInt(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max;
}

function nonEmptyLineField(value: unknown, maxChars: number): string | null {
  if (typeof value !== 'string' || value.trim() === '' || hasControlChar(value)) return null;
  if (Array.from(value).length > maxChars) return null;
  return value;
}

function nullableLineField(value: unknown, maxChars: number): string | null | false {
  if (value === null) return null;
  const parsed = nonEmptyLineField(value, maxChars);
  return parsed === null ? false : parsed;
}

function nonEmptyQueryField(value: unknown, maxChars: number): string | null {
  if (typeof value !== 'string' || value.trim() === '' || hasNulChar(value)) return null;
  if (Array.from(value).length > maxChars) return null;
  return value;
}

function nullableQueryField(value: unknown, maxChars: number): string | null | false {
  if (value === null) return null;
  const parsed = nonEmptyQueryField(value, maxChars);
  return parsed === null ? false : parsed;
}

/** A request line as the host accepts it: exact `{ v: 1, key, request }` for one of the 4 tools; null otherwise. */
export function parseIMessageAsk(line: string): { key: string; request: IMessageBrokerRequest } | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return null;
  }
  const ask = plain(parsed);
  if (ask === null || !exactKeys(ask, ['v', 'key', 'request']) || ask.v !== 1 || !isKeyText(ask.key)) return null;
  const r = plain(ask.request);
  if (r === null) return null;

  if (r.tool === 'list_chats' && exactKeys(r, ['tool', 'limit', 'query'])) {
    if (!boundedInt(r.limit, 1, LIST_CHATS_LIMIT_MAX)) return null;
    const query = nullableQueryField(r.query, QUERY_MAX_CHARS);
    if (query === false) return null;
    return { key: ask.key, request: { tool: 'list_chats', limit: r.limit, query } };
  }

  if (r.tool === 'get_messages' && exactKeys(r, ['tool', 'chatId', 'since', 'limit'])) {
    const chatId = nonEmptyLineField(r.chatId, CHAT_ID_MAX_CHARS);
    const since = nullableLineField(r.since, DATE_FILTER_MAX_CHARS);
    if (chatId === null || since === false || !boundedInt(r.limit, 1, MESSAGES_LIMIT_MAX)) return null;
    return { key: ask.key, request: { tool: 'get_messages', chatId, since, limit: r.limit } };
  }

  if (r.tool === 'search_messages' && exactKeys(r, ['tool', 'query', 'contact', 'since', 'until', 'limit'])) {
    const query = nonEmptyQueryField(r.query, QUERY_MAX_CHARS);
    const contact = nullableLineField(r.contact, CONTACT_MAX_CHARS);
    const since = nullableLineField(r.since, DATE_FILTER_MAX_CHARS);
    const until = nullableLineField(r.until, DATE_FILTER_MAX_CHARS);
    if (
      query === null ||
      contact === false ||
      since === false ||
      until === false ||
      !boundedInt(r.limit, 1, SEARCH_LIMIT_MAX)
    ) {
      return null;
    }
    return {
      key: ask.key,
      request: { tool: 'search_messages', query, contact, since, until, limit: r.limit },
    };
  }

  if (r.tool === 'send_message' && exactKeys(r, ['tool', 'target', 'text', 'attachmentPath'])) {
    const target = nonEmptyLineField(r.target, TARGET_MAX_CHARS);
    const attachmentPath = nullableLineField(r.attachmentPath, ATTACHMENT_PATH_MAX_CHARS);
    if (target === null || attachmentPath === false) return null;
    if (typeof r.text !== 'string' || hasNulChar(r.text) || Array.from(r.text).length > SEND_TEXT_MAX_CHARS) {
      return null;
    }
    if (r.text.trim() === '' && attachmentPath === null) return null;
    return { key: ask.key, request: { tool: 'send_message', target, text: r.text, attachmentPath } };
  }

  return null;
}

function keyHash(key: string): string {
  return createHash('sha256').update(key, 'ascii').digest('hex');
}

/** Per-session host state for `mlx_imessage`: its mode and whether it has read private iMessage content. */
export class IMessageBrokerSession {
  readonly mode: ChatMode;
  readonly use: KeyUse;
  private readPrivate = false;

  constructor(mode: ChatMode, use: KeyUse) {
    this.mode = mode;
    this.use = use;
  }

  /** Whether this session has read private iMessage data since it started or was last cleared. */
  get hasReadPrivate(): boolean {
    return this.readPrivate;
  }

  markPrivateRead(): void {
    this.readPrivate = true;
  }

  clearPrivateRead(): void {
    this.readPrivate = false;
  }
}

export interface IMessageBrokerOptions {
  /** The app data folder the Unix socket goes in (0700). */
  dir: string;
  platform?: NodeJS.Platform;
  /** One call for a live key; `signal` aborts when the client disconnects, the budget ends, or the host quits. */
  answer: (session: IMessageBrokerSession, request: IMessageBrokerRequest, signal: AbortSignal) => Promise<string>;
  /**
   * Called right after a session's private read succeeds, before the socket reply reaches `mlx_imessage`.
   * Returning `false` (or throwing) clears `privateRead` and refuses to deliver the private text (fail closed).
   */
  onPrivateRead?: (key: string, mode: ChatMode) => boolean | void;
}

export class IMessageBroker {
  private readonly opts: IMessageBrokerOptions;
  private server: Server | null = null;
  private listening: Promise<string | null> | null = null;
  private path: string | null = null;
  private tempDir: string | null = null;
  /** By the key's SHA-256: the session it was issued to. */
  private readonly keys = new Map<string, { key: string; session: IMessageBrokerSession }>();
  private readonly sockets = new Set<Socket>();
  private reads = 0;
  private closed = false;

  constructor(options: IMessageBrokerOptions) {
    this.opts = options;
  }

  /** The socket path or pipe name; null before {@link listen} resolves or after {@link close}. */
  get endpoint(): string | null {
    return this.path;
  }

  /** Starts the endpoint once; resolves to it, or to null when it could not start. */
  listen(): Promise<string | null> {
    if (this.closed) return Promise.resolve(null);
    this.listening ??= this.start().catch(() => null);
    return this.listening;
  }

  /** A new key for a session of `mode`, or null while the endpoint is not up. */
  issue(mode: ChatMode, use: KeyUse = 'session'): string | null {
    if (this.closed || this.path === null) return null;
    const key = randomBytes(32).toString('hex');
    this.keys.set(keyHash(key), { key, session: new IMessageBrokerSession(mode, use) });
    return key;
  }

  revoke(key: string | null): void {
    if (key !== null) this.keys.delete(keyHash(key));
  }

  /** Revokes every key whose mode `drop` matches. */
  revokeWhere(drop: (mode: ChatMode) => boolean): void {
    for (const [hash, entry] of this.keys) if (drop(entry.session.mode)) this.keys.delete(hash);
  }

  /** The live keys: redaction needles. */
  liveKeys(): string[] {
    return [...this.keys.values()].map((entry) => entry.key);
  }

  /** Whether the live session holding `key` has read private iMessage data through the broker. */
  hasReadPrivate(key: string | null): boolean {
    if (key === null) return false;
    return this.keys.get(keyHash(key))?.session.hasReadPrivate === true;
  }

  /** Clears broker-level private-read state for `key` (e.g. after a rewind removes earlier iMessage reads). */
  clearPrivateRead(key: string | null): void {
    if (key === null) return;
    this.keys.get(keyHash(key))?.session.clearPrivateRead();
  }

  /** Revokes every key, closes every connection (aborting in-flight work), and removes the endpoint. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.keys.clear();
    await this.listening;
    const server = this.server;
    this.server = null;
    for (const socket of this.sockets) socket.destroy();
    if (server !== null) await new Promise<void>((resolve) => server.close(() => resolve()));
    if (this.path !== null && !this.path.startsWith('\\\\')) await unlink(this.path).catch(() => {});
    if (this.tempDir !== null) await rm(this.tempDir, { recursive: true, force: true }).catch(() => {});
    this.path = null;
    this.tempDir = null;
  }

  private async start(): Promise<string | null> {
    const platform = this.opts.platform ?? process.platform;
    const id = randomBytes(8).toString('hex');
    let path: string | null;
    if (platform === 'win32') path = imessageBrokerEndpoint(this.opts.dir, id, platform);
    else {
      await mkdir(this.opts.dir, { recursive: true, mode: 0o700 });
      await chmod(this.opts.dir, 0o700);
      for (const name of await readdir(this.opts.dir).catch(() => [] as string[])) {
        const old = join(this.opts.dir, name);
        if (name.startsWith(SOCKET_PREFIX) && name.endsWith(SOCKET_SUFFIX) && (await refused(old))) {
          await unlink(old).catch(() => {});
        }
      }
      path = imessageBrokerEndpoint(this.opts.dir, id, platform);
      if (path === null) {
        this.tempDir = await mkdtemp(join(tmpdir(), 'mlxi-'));
        await chmod(this.tempDir, 0o700);
        path = imessageBrokerEndpoint(this.tempDir, id, platform);
      }
    }
    if (path === null || this.closed) {
      if (this.tempDir !== null) {
        await rm(this.tempDir, { recursive: true, force: true }).catch(() => {});
        this.tempDir = null;
      }
      return null;
    }
    const server = createServer((socket) => this.connection(socket));
    server.on('error', () => {});
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject);
      server.listen(path, () => {
        server.removeListener('error', reject);
        resolve();
      });
    });
    if (platform !== 'win32') await chmod(path, 0o600);
    if (this.closed) {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      if (!path.startsWith('\\\\')) await unlink(path).catch(() => {});
      if (this.tempDir !== null) {
        await rm(this.tempDir, { recursive: true, force: true }).catch(() => {});
        this.tempDir = null;
      }
      return null;
    }
    this.server = server;
    this.path = path;
    return path;
  }

  private connection(socket: Socket): void {
    if (this.closed) {
      socket.destroy();
      return;
    }
    this.sockets.add(socket);
    const abort = new AbortController();
    const parts: Buffer[] = [];
    let size = 0;
    let taken = false;
    const arrive = setTimeout(() => socket.destroy(), REQUEST_ARRIVE_MS);
    socket.on('close', () => {
      clearTimeout(arrive);
      this.sockets.delete(socket);
      abort.abort();
    });
    socket.on('error', () => {});
    socket.on('data', (chunk: Buffer) => {
      if (taken) return;
      const end = chunk.indexOf(0x0a);
      const take = end === -1 ? chunk : chunk.subarray(0, end);
      size += take.length;
      if (size + 1 > REQUEST_MAX_BYTES) {
        socket.destroy();
        return;
      }
      parts.push(take);
      if (end === -1) return;
      taken = true;
      clearTimeout(arrive);
      void this.reply(socket, Buffer.concat(parts).toString('utf8'), abort.signal);
    });
  }

  private async reply(socket: Socket, line: string, gone: AbortSignal): Promise<void> {
    const ask = parseIMessageAsk(line);
    const entry = ask === null ? undefined : this.keys.get(keyHash(ask.key));
    let text: string;
    if (ask === null) text = formatErrorText('bad-request');
    else if (entry === undefined) text = formatErrorText('unavailable');
    else if (this.reads >= READS_IN_FLIGHT_MAX) text = formatErrorText('rate-limited');
    else {
      const wasRead = entry.session.hasReadPrivate;
      this.reads += 1;
      try {
        const signal = AbortSignal.any([gone, AbortSignal.timeout(HOST_READ_MS)]);
        text = await this.opts
          .answer(entry.session, ask.request, signal)
          .catch(() => formatErrorText('imessage-error'));
      } finally {
        this.reads -= 1;
      }
      // Fail-closed: re-check key is still live AFTER answer() resolves.
      // Preserve `IMESSAGE_ERROR needs-permissions` when live FDA revocation revoked this key during the call.
      if (!this.keys.has(keyHash(ask.key))) {
        if (text !== formatErrorText('needs-permissions')) {
          text = formatErrorText('unavailable');
        }
      } else if (!wasRead && entry.session.hasReadPrivate) {
        let allowed = true;
        try {
          allowed = this.opts.onPrivateRead?.(entry.key, entry.session.mode) !== false;
        } catch {
          allowed = false;
        }
        if (!allowed) {
          entry.session.clearPrivateRead();
          text = formatErrorText('imessage-error');
        }
      }
    }
    if (!socket.destroyed) socket.end(replyLine(text));
  }
}
