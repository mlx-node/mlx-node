/**
 * The host's side of `mlx_gmail`: a local socket that answers only the two reads (search, read a thread) and the
 * draft's account question for a live session key, and makes the Google calls itself with the tokens the host keeps
 * in memory. No Google token is ever written to disk or sent to the agent; no request can send or change mail (Send
 * stays the page's route).
 *
 * One endpoint per Control Panel run: a Unix domain socket `g-<random>.sock` in a 0700 folder of the app data, or,
 * when that path passes the ~104-byte `sun_path` limit, in a fresh 0700 folder under the system temp folder; on
 * Windows a named pipe `\\.\pipe\mlx-gmail-<random>`. A session that has Gmail gets its own 32-byte key in
 * `mlx_gmail`'s env; the key is revoked when the session ends, when Gmail turns off for its mode, on Disconnect and
 * at quit. A process of the same user can read that key (`ps eww`) and connect: it can then read mail, which is what
 * the tools allow already, and nothing more.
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
  type BrokerRequest,
} from '../gmail/broker-wire.js';
import { formatErrorText, isGmailId } from '../gmail/result-text.js';
import type { KeyUse } from '../key-use.js';
import type { ChatMode } from '../types.js';
import { isEmailText } from './settings.js';

/** `sun_path` holds 104 bytes on macOS (108 on Linux) with its trailing NUL: a path stays at or under this. */
export const SOCKET_PATH_MAX = 103;
/** Reads answered at once; one more is told to slow down. */
export const READS_IN_FLIGHT_MAX = 16;
const QUERY_MAX_CHARS = 500;
const RESULTS_MAX = 25;
/** Threads a session remembers the account of (from its searches and reads); the oldest go first. */
export const THREADS_REMEMBERED_MAX = 2_000;
const SOCKET_PREFIX = 'g-';
const SOCKET_SUFFIX = '.sock';

/** The endpoint of one run in `dir` (`id`: random hex), or null for a Unix path past {@link SOCKET_PATH_MAX}. */
export function brokerEndpoint(dir: string, id: string, platform: NodeJS.Platform = process.platform): string | null {
  if (platform === 'win32') return `\\\\.\\pipe\\mlx-gmail-${id}`;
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

/** A lowercased account address as `mlx_gmail` sends it, or null; anything else is not a request. */
function accountField(value: unknown): string | null | false {
  if (value === null) return null;
  if (typeof value !== 'string' || value !== value.toLowerCase() || !isEmailText(value)) return false;
  return value;
}

/** A request line as the host takes it: its key and one of the three tools, exactly; null for anything else. */
export function parseAsk(line: string): { key: string; request: BrokerRequest } | null {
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
  if (r.tool === 'gmail_search' && exactKeys(r, ['tool', 'query', 'max', 'account'])) {
    const { query, max } = r;
    const account = accountField(r.account);
    if (typeof query !== 'string' || query.trim() === '' || Array.from(query).length > QUERY_MAX_CHARS) return null;
    if (typeof max !== 'number' || !Number.isInteger(max) || max < 1 || max > RESULTS_MAX) return null;
    if (account === false) return null;
    return { key: ask.key, request: { tool: 'gmail_search', query, max, account } };
  }
  if (r.tool === 'gmail_read' && exactKeys(r, ['tool', 'threadId', 'account'])) {
    const account = accountField(r.account);
    if (typeof r.threadId !== 'string' || !isGmailId(r.threadId) || account === false) return null;
    return { key: ask.key, request: { tool: 'gmail_read', threadId: r.threadId, account } };
  }
  if (r.tool === 'gmail_draft' && exactKeys(r, ['tool', 'threadId', 'from'])) {
    const from = accountField(r.from);
    const threadId = r.threadId;
    if (threadId !== null && (typeof threadId !== 'string' || !isGmailId(threadId))) return null;
    if (from === false) return null;
    return { key: ask.key, request: { tool: 'gmail_draft', threadId, from } };
  }
  return null;
}

function keyHash(key: string): string {
  return createHash('sha256').update(key, 'ascii').digest('hex');
}

/** What the host knows of one session's `mlx_gmail`: its mode, whether it read mail, and the account of each thread it found or read. */
export class BrokerSession {
  readonly mode: ChatMode;
  readonly use: KeyUse;
  private readonly threads = new Map<string, string>();
  private readMail = false;

  constructor(mode: ChatMode, use: KeyUse) {
    this.mode = mode;
    this.use = use;
  }

  /** Whether this session has read mail (a search or thread read) since it started or last cleared. */
  get hasReadMail(): boolean {
    return this.readMail;
  }

  markMailRead(): void {
    this.readMail = true;
  }

  clearMailRead(): void {
    this.readMail = false;
  }

  /** The account a search or read of this session found `threadId` in. */
  threadAccount(threadId: string): string | null {
    return this.threads.get(threadId) ?? null;
  }

  remember(threadId: string, account: string): void {
    this.threads.delete(threadId);
    this.threads.set(threadId, account);
    if (this.threads.size > THREADS_REMEMBERED_MAX) {
      const oldest = this.threads.keys().next().value;
      if (oldest !== undefined) this.threads.delete(oldest);
    }
  }
}

export interface BrokerOptions {
  /** The app data folder the Unix socket goes in (0700). */
  dir: string;
  platform?: NodeJS.Platform;
  /** One call for a live key; `signal` aborts when the client goes, the budget ends, or the host quits. */
  answer: (session: BrokerSession, request: BrokerRequest, signal: AbortSignal) => Promise<string>;
  /**
   * Called right after a session's mail read succeeds, before the socket reply reaches `mlx_gmail`.
   * Returning `false` (or throwing) refuses to deliver the mail text (fail closed).
   */
  onMailRead?: (key: string, mode: ChatMode) => boolean | void;
}

export class GmailBroker {
  private readonly opts: BrokerOptions;
  private server: Server | null = null;
  private listening: Promise<string | null> | null = null;
  private path: string | null = null;
  private tempDir: string | null = null;
  /** By the key's SHA-256: the session it was issued to. */
  private readonly keys = new Map<string, { key: string; session: BrokerSession }>();
  private readonly sockets = new Set<Socket>();
  private reads = 0;
  private closed = false;

  constructor(options: BrokerOptions) {
    this.opts = options;
  }

  /** The socket path or pipe name; null before {@link listen} resolved, or when it failed. */
  get endpoint(): string | null {
    return this.path;
  }

  /** Starts the endpoint once; resolves to it, or to null when it could not start (then no session gets Gmail). */
  listen(): Promise<string | null> {
    if (this.closed) return Promise.resolve(null);
    this.listening ??= this.start().catch(() => null);
    return this.listening;
  }

  /** A new key for a session of `mode`, or null while the endpoint is not up. */
  issue(mode: ChatMode, use: KeyUse = 'session'): string | null {
    if (this.closed || this.path === null) return null;
    const key = randomBytes(32).toString('hex');
    this.keys.set(keyHash(key), { key, session: new BrokerSession(mode, use) });
    return key;
  }

  revoke(key: string | null): void {
    if (key !== null) this.keys.delete(keyHash(key));
  }

  /** Revokes every key whose mode `drop` names (Gmail turned off for it, Disconnect). */
  revokeWhere(drop: (mode: ChatMode) => boolean): void {
    for (const [hash, entry] of this.keys) if (drop(entry.session.mode)) this.keys.delete(hash);
  }

  /** The live keys: redaction needles. */
  liveKeys(): string[] {
    return [...this.keys.values()].map((entry) => entry.key);
  }

  /** Whether the live session holding `key` has read mail through the broker. */
  hasReadMail(key: string | null): boolean {
    if (key === null) return false;
    return this.keys.get(keyHash(key))?.session.hasReadMail === true;
  }

  /** Clears broker-level mail-read state for `key` (e.g. after a rewind removes earlier mail reads). */
  clearMailRead(key: string | null): void {
    if (key === null) return;
    this.keys.get(keyHash(key))?.session.clearMailRead();
  }

  /** Revokes every key, ends every connection (aborting its Google calls), and removes the endpoint. */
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
  }

  private async start(): Promise<string | null> {
    const platform = this.opts.platform ?? process.platform;
    const id = randomBytes(8).toString('hex');
    let path: string | null;
    if (platform === 'win32') path = brokerEndpoint(this.opts.dir, id, platform);
    else {
      await mkdir(this.opts.dir, { recursive: true, mode: 0o700 });
      await chmod(this.opts.dir, 0o700);
      // A socket node outlives a run that crashed; one another run still listens on stays.
      for (const name of await readdir(this.opts.dir).catch(() => [] as string[])) {
        const old = join(this.opts.dir, name);
        if (name.startsWith(SOCKET_PREFIX) && name.endsWith(SOCKET_SUFFIX) && (await refused(old)))
          await unlink(old).catch(() => {});
      }
      path = brokerEndpoint(this.opts.dir, id, platform);
      if (path === null) {
        this.tempDir = await mkdtemp(join(tmpdir(), 'mlxg-'));
        path = brokerEndpoint(this.tempDir, id, platform);
      }
    }
    if (path === null || this.closed) return null;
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
      server.close();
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
    const ask = parseAsk(line);
    const entry = ask === null ? undefined : this.keys.get(keyHash(ask.key));
    let text: string;
    if (ask === null) text = formatErrorText('bad-request');
    else if (entry === undefined) text = formatErrorText('needs-token');
    else if (this.reads >= READS_IN_FLIGHT_MAX) text = formatErrorText('rate-limited');
    else {
      const wasRead = entry.session.hasReadMail;
      this.reads += 1;
      try {
        const signal = AbortSignal.any([gone, AbortSignal.timeout(HOST_READ_MS)]);
        text = await this.opts.answer(entry.session, ask.request, signal).catch(() => formatErrorText('gmail-error'));
      } finally {
        this.reads -= 1;
      }
      // A key revoked while Google answered (Gmail turned off, Disconnect, quit) gets no mail.
      if (!this.keys.has(keyHash(ask.key))) text = formatErrorText('needs-token');
      else if (!wasRead && entry.session.hasReadMail) {
        let allowed = true;
        try {
          allowed = this.opts.onMailRead?.(entry.key, entry.session.mode) !== false;
        } catch {
          allowed = false;
        }
        if (!allowed) {
          entry.session.clearMailRead();
          text = formatErrorText('gmail-error');
        }
      }
    }
    if (!socket.destroyed) socket.end(replyLine(text));
  }
}
