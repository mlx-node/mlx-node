/**
 * The host's side of `mlx_personal`: a local socket that answers the tool calls of a live session key. What a call may
 * do comes from its key alone (the user's thread, or one background run), never from the model.
 *
 * One endpoint per run of the Control Panel: a Unix domain socket `p-<random>.sock` in a 0700 folder of the app data,
 * or, when that path is too long for a socket, in a new 0700 folder under the system's temp folder; on Windows a named
 * pipe `\\.\pipe\mlx-personal-<random>`. Each session of the Personal agent gets a 32-byte key in its server's env. The
 * key is revoked when the session ends, loads again or its agent exits, and when Personal goes off or the app quits. A
 * process of the same user can read that key and connect: it reaches what the session reaches, and nothing more.
 */

import { createHash, randomBytes } from 'node:crypto';
import { chmod, mkdir, mkdtemp, readdir, rm, unlink } from 'node:fs/promises';
import { connect, createServer, type Server, type Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  HOST_BUDGET_MS,
  parseAsk,
  PERSONAL_REQUEST_MAX,
  replyLine,
  REQUEST_ARRIVE_MS,
  type PersonalAsk,
} from '../chat/personal/broker-wire.js';
import { errorText } from '../chat/personal/result-text.js';
import type { KeyKind, PersonalTools } from './ports.js';

/** A socket address holds 104 bytes on macOS (108 on Linux) with its final NUL: a path stays at or under this. */
export const SOCKET_PATH_MAX = 103;
/** Calls answered at once for all sessions; one more is `busy`. */
export const CALLS_IN_FLIGHT_MAX = 16;
const SOCKET_PREFIX = 'p-';
const SOCKET_SUFFIX = '.sock';

/** The endpoint of one run in `dir` (`id`: random hex), or null for a Unix path past {@link SOCKET_PATH_MAX}. */
export function personalEndpoint(dir: string, id: string, platform: NodeJS.Platform = process.platform): string | null {
  if (platform === 'win32') return `\\\\.\\pipe\\mlx-personal-${id}`;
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
  kind: KeyKind;
  runId: string | null;
  /** Null until the host names the session the key went to. */
  sessionId: string | null;
}

export interface PersonalBrokerOptions {
  /** The app data folder the Unix socket goes in. */
  dir: string;
  tools: PersonalTools;
  platform?: NodeJS.Platform;
  /** The whole budget of one call. */
  budgetMs?: number;
}

export class PersonalBroker {
  private readonly opts: PersonalBrokerOptions;
  private server: Server | null = null;
  private listening: Promise<string | null> | null = null;
  private path: string | null = null;
  private tempDir: string | null = null;
  /** By the key's SHA-256. */
  private readonly keys = new Map<string, LiveKey>();
  /** Each open connection and the abort of its call. */
  private readonly sockets = new Map<Socket, AbortController>();
  /** By the key's SHA-256: the abort of each of its calls still running. */
  private readonly running = new Map<string, Set<AbortController>>();
  private calls = 0;
  private closed = false;

  constructor(options: PersonalBrokerOptions) {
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
  issue(kind: KeyKind, runId: string | null = null): string | null {
    if (this.closed || this.path === null) return null;
    const key = randomBytes(32).toString('hex');
    this.keys.set(keyHash(key), { key, kind, runId, sessionId: null });
    return key;
  }

  /** The agent session a live key went to; before that its calls are refused. */
  bind(key: string, sessionId: string): void {
    const entry = this.keys.get(keyHash(key));
    if (entry !== undefined) entry.sessionId = sessionId;
  }

  /** The key reaches nothing more, and each of its calls still running is aborted. */
  revoke(key: string | null): void {
    if (key !== null) this.drop(keyHash(key));
  }

  revokeAll(): void {
    for (const hash of this.keys.keys()) this.drop(hash);
  }

  /** The live keys: what no text for a page or a log may hold. */
  liveKeys(): string[] {
    return [...this.keys.values()].map((entry) => entry.key);
  }

  /** Revokes every key, ends every connection (aborting its call), and removes the endpoint. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.revokeAll();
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
    if (platform === 'win32') return personalEndpoint(dir, id, platform);
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await chmod(dir, 0o700);
    for (const name of await readdir(dir).catch(() => [] as string[])) {
      const old = join(dir, name);
      if (name.startsWith(SOCKET_PREFIX) && name.endsWith(SOCKET_SUFFIX) && (await refused(old)))
        await unlink(old).catch(() => {});
    }
    const path = personalEndpoint(dir, id, platform);
    if (path !== null) return path;
    this.tempDir ??= await mkdtemp(join(tmpdir(), 'mlxp-'));
    return personalEndpoint(this.tempDir, id, platform);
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
      if (size + 1 > PERSONAL_REQUEST_MAX) {
        socket.destroy();
        return;
      }
      parts.push(take);
      if (end === -1) return;
      taken = true;
      clearTimeout(arrive);
      void this.answer(parseAsk(Buffer.concat(parts).toString('utf8')), abort).then((text) => {
        if (!socket.destroyed) socket.end(replyLine(text));
      });
    });
  }

  private async answer(ask: PersonalAsk | null, gone: AbortController): Promise<string> {
    if (ask === null) return errorText('failed');
    const hash = keyHash(ask.key);
    const entry = this.keys.get(hash);
    if (entry === undefined || entry.sessionId === null) return errorText('off');
    if (this.calls >= CALLS_IN_FLIGHT_MAX) return errorText('busy');
    this.calls += 1;
    const running = this.running.get(hash) ?? new Set<AbortController>();
    running.add(gone);
    this.running.set(hash, running);
    const { kind, sessionId, runId } = entry;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const over = new Promise<string>((resolve) => {
      timer = setTimeout(() => {
        gone.abort();
        resolve(errorText('timeout'));
      }, this.opts.budgetMs ?? HOST_BUDGET_MS);
    });
    let text: string;
    try {
      const answered = Promise.resolve()
        .then(() => this.opts.tools.call({ kind, sessionId, runId, tool: ask.tool, args: ask.args }, gone.signal))
        .catch(() => errorText('failed'));
      text = await Promise.race([answered, over]);
    } finally {
      clearTimeout(timer);
      this.calls -= 1;
      running.delete(gone);
      if (running.size === 0 && this.running.get(hash) === running) this.running.delete(hash);
    }
    // A key revoked while the call ran (its session ended, Personal went off) gets nothing it asked for.
    return this.keys.has(hash) ? text : errorText('off');
  }
}
