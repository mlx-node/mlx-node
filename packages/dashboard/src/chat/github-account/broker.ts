/**
 * The host's side of `mlx_github`: a local socket that answers the four read tools for a live session key and makes the
 * requests to GitHub itself. The token of the sign-in never crosses it, and no call can change anything on GitHub.
 *
 * One endpoint per run of the Control Panel: a Unix domain socket `h-<random>.sock` in a 0700 folder of the app data,
 * or, when that path is too long for a socket, in a new 0700 folder under the system's temp folder; on Windows a named
 * pipe `\\.\pipe\mlx-github-<random>`. A key is revoked when its session ends, when GitHub goes off and at quit. A
 * process of the same user can read that key and connect: it reaches what the session reaches, and nothing more.
 *
 * Fail closed: a text leaves only after {@link GithubBrokerOptions.gate} noted what kind it is. A gate that says false
 * or throws gives an error in place of the text.
 */

import { createHash, randomBytes } from 'node:crypto';
import { chmod, mkdir, mkdtemp, readdir, rm, unlink } from 'node:fs/promises';
import { connect, createServer, type Server, type Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  HOST_BUDGET_MS,
  parseAsk,
  replyLine,
  REQUEST_ARRIVE_MS,
  REQUEST_MAX_BYTES,
  type GithubAsk,
} from '../github/broker-wire.js';
import { errorText } from '../github/result-text.js';
import type { ChatMode } from '../types.js';
import type { GithubAnswer } from './answers.js';

/** A socket address holds 104 bytes on macOS (108 on Linux) with its final NUL: a path stays at or under this. */
export const SOCKET_PATH_MAX = 103;
/** Calls answered at once for all sessions, and for one key; one more is `busy`. */
export const CALLS_IN_FLIGHT_MAX = 16;
export const KEY_CALLS_MAX = 4;
const SOCKET_PREFIX = 'h-';
const SOCKET_SUFFIX = '.sock';

/** The endpoint of one run in `dir` (`id`: random hex), or null for a Unix path past {@link SOCKET_PATH_MAX}. */
export function githubEndpoint(dir: string, id: string, platform: NodeJS.Platform = process.platform): string | null {
  if (platform === 'win32') return `\\\\.\\pipe\\mlx-github-${id}`;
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

interface LiveKey {
  key: string;
  mode: ChatMode;
  /** The aborts of its calls still running. */
  running: Set<AbortController>;
}

export interface GithubBrokerOptions {
  /** The app data folder the Unix socket goes in. */
  dir: string;
  platform?: NodeJS.Platform;
  /** One call for a live key; `signal` aborts when the client goes, the key is revoked, or the budget ends. */
  answer: (ask: GithubAsk, signal: AbortSignal) => Promise<GithubAnswer>;
  /** Before a text of GitHub leaves; false: it must not go out. */
  gate: (key: string, reads: 'private' | 'text') => boolean;
  /** Why a key that is not live gets nothing. */
  offCode: () => 'off' | 'signed-out';
  /** The whole budget of one call. */
  budgetMs?: number;
}

export class GithubBroker {
  private readonly opts: GithubBrokerOptions;
  private server: Server | null = null;
  private listening: Promise<string | null> | null = null;
  private path: string | null = null;
  private tempDir: string | null = null;
  /** By the key's SHA-256. */
  private readonly keys = new Map<string, LiveKey>();
  /** Each open connection and the abort of its call. */
  private readonly sockets = new Map<Socket, AbortController>();
  private calls = 0;
  private closed = false;

  constructor(options: GithubBrokerOptions) {
    this.opts = options;
  }

  /** The socket path or pipe name; '' before {@link listen} resolved, or when it failed. */
  get endpoint(): string {
    return this.path ?? '';
  }

  /** Starts the endpoint once and resolves to it. Null when it could not start; the next call tries again. */
  listen(): Promise<string | null> {
    if (this.closed) return Promise.resolve(null);
    this.listening ??= this.start()
      .catch(() => null)
      .then((path) => {
        if (path === null) this.listening = null;
        return path;
      });
    return this.listening;
  }

  /** A new key, or null while the endpoint is not up. */
  issue(mode: ChatMode): string | null {
    if (this.closed || this.path === null) return null;
    const key = randomBytes(32).toString('hex');
    this.keys.set(keyHash(key), { key, mode, running: new Set() });
    return key;
  }

  /** The key reaches nothing more, and each of its calls still running is aborted. */
  revoke(key: string | null): void {
    if (key !== null) this.drop(keyHash(key));
  }

  /** Revokes every key whose mode `drop` names. */
  revokeWhere(drop: (mode: ChatMode) => boolean): void {
    for (const [hash, entry] of this.keys) if (drop(entry.mode)) this.drop(hash);
  }

  /** The live keys: redaction needles. */
  liveKeys(): string[] {
    return [...this.keys.values()].map((entry) => entry.key);
  }

  /** Revokes every key, ends every connection (aborting its call), and removes the endpoint. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.revokeWhere(() => true);
    await this.listening;
    const server = this.server;
    this.server = null;
    // A destroyed socket says 'close' only after its handle closes, which can be after the server's own close.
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
    const entry = this.keys.get(hash);
    this.keys.delete(hash);
    for (const abort of entry?.running ?? []) abort.abort();
  }

  private async start(): Promise<string | null> {
    const platform = this.opts.platform ?? process.platform;
    const path = await this.freshPath(randomBytes(8).toString('hex'), platform);
    if (path === null || this.closed) return null;
    const server = createServer((socket) => this.connection(socket));
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject);
      server.listen(path, () => {
        server.removeListener('error', reject);
        server.on('error', () => {});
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

  /** Where this run listens. Sockets of runs that crashed are removed; one another run still listens on stays. */
  private async freshPath(id: string, platform: NodeJS.Platform): Promise<string | null> {
    const { dir } = this.opts;
    if (platform === 'win32') return githubEndpoint(dir, id, platform);
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await chmod(dir, 0o700);
    for (const name of await readdir(dir).catch(() => [] as string[])) {
      const old = join(dir, name);
      if (name.startsWith(SOCKET_PREFIX) && name.endsWith(SOCKET_SUFFIX) && (await refused(old)))
        await unlink(old).catch(() => {});
    }
    const path = githubEndpoint(dir, id, platform);
    if (path !== null) return path;
    this.tempDir ??= await mkdtemp(join(tmpdir(), 'mlxh-'));
    return githubEndpoint(this.tempDir, id, platform);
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
      if (size + 1 > REQUEST_MAX_BYTES) {
        socket.destroy();
        return;
      }
      parts.push(take);
      if (end === -1) return;
      taken = true;
      clearTimeout(arrive);
      void this.reply(parseAsk(Buffer.concat(parts).toString('utf8')), abort).then((text) => {
        if (!socket.destroyed) socket.end(replyLine(text));
      });
    });
  }

  private async reply(ask: GithubAsk | null, gone: AbortController): Promise<string> {
    if (ask === null) return errorText('failed');
    const hash = keyHash(ask.key);
    const entry = this.keys.get(hash);
    if (entry === undefined) return errorText(this.opts.offCode());
    if (this.calls >= CALLS_IN_FLIGHT_MAX || entry.running.size >= KEY_CALLS_MAX) return errorText('busy');
    this.calls += 1;
    entry.running.add(gone);
    let answer: GithubAnswer;
    try {
      answer = await this.bounded(ask, gone);
    } finally {
      this.calls -= 1;
      entry.running.delete(gone);
    }
    // A key revoked while GitHub answered (GitHub went off, the session ended) gets nothing it asked for.
    if (!this.keys.has(hash)) return errorText(this.opts.offCode());
    // Nobody waits for the text of a cancelled call: it was not read, so nothing is noted.
    if (gone.signal.aborted && answer.reads !== 'nothing') return errorText('failed');
    return answer.reads === 'nothing' || this.allowed(entry.key, answer.reads) ? answer.text : errorText('failed');
  }

  /** The answer, or an error once the budget ends or the call is aborted, also when the work does not end then. */
  private async bounded(ask: GithubAsk, gone: AbortController): Promise<GithubAnswer> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const over = new Promise<GithubAnswer>((resolve) => {
      timer = setTimeout(() => {
        resolve({ text: errorText('timeout'), reads: 'nothing' });
        gone.abort();
      }, this.opts.budgetMs ?? HOST_BUDGET_MS);
      gone.signal.addEventListener('abort', () => resolve({ text: errorText('failed'), reads: 'nothing' }), {
        once: true,
      });
    });
    const answered = Promise.resolve()
      .then(() => this.opts.answer(ask, gone.signal))
      .catch((): GithubAnswer => ({ text: errorText('failed'), reads: 'nothing' }));
    try {
      return await Promise.race([answered, over]);
    } finally {
      clearTimeout(timer);
    }
  }

  private allowed(key: string, reads: 'private' | 'text'): boolean {
    try {
      return this.opts.gate(key, reads) === true;
    } catch {
      return false;
    }
  }
}
