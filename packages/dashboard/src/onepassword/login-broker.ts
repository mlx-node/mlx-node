/**
 * The host's side of `mlx_logins`: a local socket that answers `list_logins` and `fill_login` for a live session key.
 * The answer is what `answer` gives, read and written by the wire's exact shapes, so a reply can hold book ids,
 * titles, usernames, a host, `ok` or a reason, and the parts filled, never a value.
 *
 * One endpoint per Control Panel run: a Unix domain socket `l-<random>.sock` in a 0700 folder of the app data, or,
 * when that path passes the ~104-byte `sun_path` limit, in a fresh 0700 folder under the system temp folder; on
 * Windows a named pipe `\\.\pipe\mlx-logins-<random>`. A session that has `mlx_logins` gets its own 32-byte key in the
 * server's env; the key is revoked when the session ends, loads again, its agent exits, and at quit. A process of the
 * same user can read that key (`ps eww`) and connect: it can then list book logins and ask for a fill, which the user
 * must still approve, and nothing more.
 */

import { createHash, randomBytes } from 'node:crypto';
import { chmod, mkdir, mkdtemp, readdir, rm, unlink } from 'node:fs/promises';
import { connect, createServer, type Server, type Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  FILL_BUDGET_MS,
  LIST_BUDGET_MS,
  LOGINS_REQUEST_MAX,
  loginsFailure,
  parseLoginsAsk,
  REQUEST_ARRIVE_MS,
  replyLine,
  type LoginsAnswer,
  type LoginsRequest,
} from '../chat/logins/broker-wire.js';
import type { ChatMode } from '../chat/types.js';

/** `sun_path` holds 104 bytes on macOS (108 on Linux) with its trailing NUL: a path stays at or under this. */
export const SOCKET_PATH_MAX = 103;
/** Calls answered at once; one more is answered `busy`. */
export const CALLS_IN_FLIGHT_MAX = 16;
const SOCKET_PREFIX = 'l-';
const SOCKET_SUFFIX = '.sock';

/** The endpoint of one run in `dir` (`id`: random hex), or null for a Unix path past {@link SOCKET_PATH_MAX}. */
export function loginsEndpoint(dir: string, id: string, platform: NodeJS.Platform = process.platform): string | null {
  if (platform === 'win32') return `\\\\.\\pipe\\mlx-logins-${id}`;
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

function keyHash(key: string): string {
  return createHash('sha256').update(key, 'ascii').digest('hex');
}

/**
 * What the host knows of one session's `mlx_logins`: the mode it was issued for, the agent session it went to (null
 * until the host binds it, once the agent named the session), and the key itself, which never leaves the Control Panel.
 */
export interface LoginBrokerSession {
  readonly mode: ChatMode;
  readonly sessionId: string | null;
  readonly key: string;
}

/** The host's whole budget for one call of `tool`. */
export function budgetOf(tool: LoginsRequest['tool']): number {
  return tool === 'list_logins' ? LIST_BUDGET_MS : FILL_BUDGET_MS;
}

export interface LoginBrokerOptions {
  /** The app data folder the Unix socket goes in (0700). */
  dir: string;
  platform?: NodeJS.Platform;
  /**
   * One call for a live key. `signal` aborts when the client goes, the call's budget ends, the key is revoked, or the
   * host quits; past the budget the client is answered `timed_out` whatever `answer` does.
   */
  answer: (session: LoginBrokerSession, request: LoginsRequest, signal: AbortSignal) => Promise<LoginsAnswer>;
}

export class LoginBroker {
  private readonly opts: LoginBrokerOptions;
  private server: Server | null = null;
  private listening: Promise<string | null> | null = null;
  private path: string | null = null;
  private tempDir: string | null = null;
  /** By the key's SHA-256: the session it was issued to. */
  private readonly keys = new Map<string, { key: string; session: LoginBrokerSession }>();
  /** Each open connection and the abort of its call. */
  private readonly sockets = new Map<Socket, AbortController>();
  /** By the key's SHA-256: the abort of each of its calls still running. */
  private readonly running = new Map<string, Set<AbortController>>();
  private calls = 0;
  private closed = false;

  constructor(options: LoginBrokerOptions) {
    this.opts = options;
  }

  /** The socket path or pipe name; null before {@link listen} resolved, or when it failed. */
  get endpoint(): string | null {
    return this.path;
  }

  /** Starts the endpoint once; resolves to it, or to null when it could not start (then no session gets the server). */
  listen(): Promise<string | null> {
    if (this.closed) return Promise.resolve(null);
    this.listening ??= this.start().catch(() => null);
    return this.listening;
  }

  /** A new key for a session of `mode`, or null while the endpoint is not up. */
  issue(mode: ChatMode): string | null {
    if (this.closed || this.path === null) return null;
    const key = randomBytes(32).toString('hex');
    this.keys.set(keyHash(key), { key, session: { mode, sessionId: null, key } });
    return key;
  }

  /** The agent session a live key went to; a key that is not live stays unknown. */
  bind(key: string, sessionId: string): void {
    const entry = this.keys.get(keyHash(key));
    if (entry !== undefined) entry.session = { ...entry.session, sessionId };
  }

  /** The key reaches nothing more, and each of its calls still running is aborted. */
  revoke(key: string | null): void {
    if (key !== null) this.drop(keyHash(key));
  }

  /** Revokes every key whose mode `drop` names. */
  revokeWhere(drop: (mode: ChatMode) => boolean): void {
    for (const [hash, entry] of this.keys) if (drop(entry.session.mode)) this.drop(hash);
  }

  /** The live keys: redaction needles. */
  liveKeys(): string[] {
    return [...this.keys.values()].map((entry) => entry.key);
  }

  /** Revokes every key, ends every connection (aborting its call), and removes the endpoint. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.keys.clear();
    await this.listening;
    const server = this.server;
    this.server = null;
    // A destroyed socket says 'close' only after its handle closes, which can be after the server's own close: each
    // call is aborted here, so none is still running when this returns.
    for (const [socket, abort] of this.sockets) {
      abort.abort();
      socket.destroy();
    }
    if (server !== null) await new Promise<void>((resolve) => server.close(() => resolve()));
    if (this.path !== null && !this.path.startsWith('\\\\')) await unlink(this.path).catch(() => {});
    if (this.tempDir !== null) await rm(this.tempDir, { recursive: true, force: true }).catch(() => {});
    this.path = null;
  }

  private drop(hash: string): void {
    this.keys.delete(hash);
    for (const abort of this.running.get(hash) ?? []) abort.abort();
  }

  private async start(): Promise<string | null> {
    const platform = this.opts.platform ?? process.platform;
    const id = randomBytes(8).toString('hex');
    let path: string | null;
    if (platform === 'win32') path = loginsEndpoint(this.opts.dir, id, platform);
    else {
      await mkdir(this.opts.dir, { recursive: true, mode: 0o700 });
      await chmod(this.opts.dir, 0o700);
      // A socket node outlives a run that crashed; one another run still listens on stays.
      for (const name of await readdir(this.opts.dir).catch(() => [] as string[])) {
        const old = join(this.opts.dir, name);
        if (name.startsWith(SOCKET_PREFIX) && name.endsWith(SOCKET_SUFFIX) && (await refused(old)))
          await unlink(old).catch(() => {});
      }
      path = loginsEndpoint(this.opts.dir, id, platform);
      if (path === null) {
        this.tempDir = await mkdtemp(join(tmpdir(), 'mlxl-'));
        path = loginsEndpoint(this.tempDir, id, platform);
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
    const abort = new AbortController();
    this.sockets.set(socket, abort);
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
      if (size + 1 > LOGINS_REQUEST_MAX) {
        socket.destroy();
        return;
      }
      parts.push(take);
      if (end === -1) return;
      taken = true;
      clearTimeout(arrive);
      void this.reply(socket, Buffer.concat(parts).toString('utf8'), abort);
    });
  }

  private async reply(socket: Socket, line: string, gone: AbortController): Promise<void> {
    const ask = parseLoginsAsk(line);
    const entry = ask === null ? undefined : this.keys.get(keyHash(ask.key));
    let answer: LoginsAnswer;
    if (ask === null || entry === undefined) answer = loginsFailure('unavailable');
    else if (this.calls >= CALLS_IN_FLIGHT_MAX) answer = loginsFailure('busy');
    else {
      this.calls += 1;
      const hash = keyHash(ask.key);
      const running = this.running.get(hash) ?? new Set<AbortController>();
      running.add(gone);
      this.running.set(hash, running);
      let timer: ReturnType<typeof setTimeout> | undefined;
      const over = new Promise<LoginsAnswer>((resolve) => {
        timer = setTimeout(() => {
          gone.abort();
          resolve(loginsFailure('timed_out'));
        }, budgetOf(ask.request.tool));
      });
      try {
        const answered = Promise.resolve()
          .then(() => this.opts.answer(entry.session, ask.request, gone.signal))
          .catch((): LoginsAnswer => loginsFailure('unavailable'));
        answer = await Promise.race([answered, over]);
      } finally {
        clearTimeout(timer);
        this.calls -= 1;
        running.delete(gone);
        if (running.size === 0 && this.running.get(hash) === running) this.running.delete(hash);
      }
      // A key revoked while the call ran (its session ended, the app quits) gets nothing it asked for.
      if (!this.keys.has(hash)) answer = loginsFailure('unavailable');
    }
    if (!socket.destroyed) socket.end(replyLine(answer));
  }
}
