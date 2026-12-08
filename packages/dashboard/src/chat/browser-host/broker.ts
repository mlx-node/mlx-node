/**
 * The host's side of `mlx_browser`: a local socket that runs a browser call for a live session key only when the
 * host allowed that exact call. Every allow (no card, a card, Bypass) mints a single-use grant `{tool, sig, origin,
 * owner}` here before the agent hears it; a call takes the oldest unused grant with its tool and signature, and that
 * grant names the owner (turn, wake or run) the call belongs to. A call with no grant is refused: a saved allow rule
 * (no ACP request reached the host) or a process that read the key from `ps eww` drives nothing.
 *
 * One endpoint per Control Panel run: a Unix domain socket `b-<random>.sock` in a 0700 folder of the app data, or, when
 * that path passes the ~104-byte `sun_path` limit, in a fresh 0700 folder under the system temp folder; on Windows a
 * named pipe `\\.\pipe\mlx-browser-<random>`. A session gets its own 32-byte key in `mlx_browser`'s env; the key is
 * revoked when the session ends and at quit. Calls of one key run one at a time, in arrival order (one tab).
 */

import { createHash, randomBytes } from 'node:crypto';
import { chmod, mkdir, mkdtemp, readdir, rm, unlink } from 'node:fs/promises';
import { connect, createServer, type Server, type Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { canonicalText, exactBrowserCall, isLoopbackHostname, type BrowserCall } from '../browser/args.js';
import {
  isKeyText,
  REQUEST_ARRIVE_MS,
  REQUEST_MAX_BYTES,
  replyLine,
  type BrokerReply,
} from '../browser/broker-wire.js';
import { formatErrorText, type BrowserErrorCode } from '../browser/result-text.js';
import type { ChatMode } from '../types.js';

/** `sun_path` holds 104 bytes on macOS (108 on Linux) with its trailing NUL: a path stays at or under this. */
export const SOCKET_PATH_MAX = 103;
/** Unused grants one key keeps; the oldest goes first. */
export const GRANTS_MAX = 64;
/** Calls one owner may make; the next is `step-limit`. The prompts say 20 and 40. */
export const STEPS_MAX: Readonly<Record<ChatMode, number>> = { chat: 25, work: 50 };
/** Calls of one key running or waiting; one more is refused. */
export const QUEUE_DEPTH_MAX = 8;
/** Keys with a call running or waiting; a call of one more key is refused. */
export const KEYS_IN_FLIGHT_MAX = 16;
const SOCKET_PREFIX = 'b-';
const SOCKET_SUFFIX = '.sock';

/** The endpoint of one run in `dir` (`id`: random hex), or null for a Unix path past {@link SOCKET_PATH_MAX}. */
export function brokerEndpoint(dir: string, id: string, platform: NodeJS.Platform = process.platform): string | null {
  if (platform === 'win32') return `\\\\.\\pipe\\mlx-browser-${id}`;
  const path = join(dir, `${SOCKET_PREFIX}${id}${SOCKET_SUFFIX}`);
  return Buffer.byteLength(path) <= SOCKET_PATH_MAX ? path : null;
}

/** The `sig` of a grant: SHA-256 hex of the call's canonical text (`args.ts`). */
export function callSignature(call: BrowserCall): string {
  return createHash('sha256').update(canonicalText(call), 'utf8').digest('hex');
}

/** What one allow covers: one call of `tool` with these exact values, for `owner`. */
export interface BrowserGrant {
  tool: BrowserCall['tool'];
  sig: string;
  /** For a click, type or press: the origin the user's OK (or the turn's) covered; MAIN checks the page against it. */
  origin: string | null;
  /** The turn id of a turn or wake, or `run:<runId>`. */
  owner: string;
}

/** One call the broker let through, as the service runs it. */
export interface BrowserJob {
  key: string;
  mode: ChatMode;
  conv: string;
  owner: string;
  origin: string | null;
  /** The conversation's stop generation when the broker took the call: MAIN refuses the call once it went up. */
  gen: number;
  call: BrowserCall;
}

/** Why a job's signal aborted: its owner ended or was stopped, its key was revoked, its client left, or the app quits. */
export type JobEnd = 'stopped' | 'revoked' | 'gone' | 'quit';

export interface BrowserBrokerOptions {
  /** The app data folder the Unix socket goes in (0700). */
  dir: string;
  platform?: NodeJS.Platform;
  /** The live session of a key: its conversation, and whether its model takes images now. */
  session(key: string): { conv: string; images: boolean } | null;
  /** `browser_open` of an address not on this computer: the session's address ledger allows it. */
  allowsOpen(key: string, url: string): boolean;
  /** The conversation's stop generation as MAIN told it last; 0 before any Stop or close. */
  gen(conv: string): number;
  /** Runs one job; `signal` aborts with a {@link JobEnd} reason. Never rejects. */
  run(job: BrowserJob, signal: AbortSignal): Promise<BrokerReply>;
}

interface Queued {
  job: BrowserJob;
  abort: AbortController;
  started: boolean;
  done: (reply: BrokerReply) => void;
}

class KeySession {
  readonly mode: ChatMode;
  grants: BrowserGrant[] = [];
  readonly steps = new Map<string, number>();
  /** Owners the user stopped (Stop, or the tab's close) until they end: each call of theirs answers `stopped`. */
  readonly stopped = new Map<string, string | null>();
  /** The first entry runs once `started`. */
  queue: Queued[] = [];

  constructor(mode: ChatMode) {
    this.mode = mode;
  }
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

/**
 * A request line as the host takes it: its key and one canonical call, exactly, to run (`request`) or to drop the
 * grant of (`retire`); null for anything else.
 */
export function parseAsk(line: string): { key: string; call: BrowserCall; retire?: true } | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return null;
  }
  const ask = plain(parsed);
  if (ask === null || ask.v !== 1 || !isKeyText(ask.key)) return null;
  const retire = exactKeys(ask, ['v', 'key', 'retire']);
  if (!retire && !exactKeys(ask, ['v', 'key', 'request'])) return null;
  const request = plain(retire ? ask.retire : ask.request);
  const call = request === null ? null : exactBrowserCall(request);
  if (call === null) return null;
  return retire ? { key: ask.key, call, retire } : { key: ask.key, call };
}

function keyHash(key: string): string {
  return createHash('sha256').update(key, 'ascii').digest('hex');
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

function errorReply(code: BrowserErrorCode, reason: string | null = null): BrokerReply {
  return { text: formatErrorText(code, reason), image: null };
}

/** The reply of a job that ended before it ran to its end. */
export function endedReply(end: unknown): BrokerReply {
  if (end === 'stopped') return errorReply('stopped');
  if (end === 'revoked') return errorReply('off');
  return errorReply('browser-error', 'the browser stopped answering');
}

function isLocalUrl(url: string): boolean {
  try {
    return isLoopbackHostname(new URL(url).hostname);
  } catch {
    return false;
  }
}

export class BrowserBroker {
  private readonly opts: BrowserBrokerOptions;
  private server: Server | null = null;
  private listening: Promise<string | null> | null = null;
  private path: string | null = null;
  private tempDir: string | null = null;
  /** By the key's SHA-256: the session it was issued to. */
  private readonly keys = new Map<string, { key: string; session: KeySession }>();
  private readonly sockets = new Set<Socket>();
  private closed = false;

  constructor(options: BrowserBrokerOptions) {
    this.opts = options;
  }

  /** The socket path or pipe name; null before {@link listen} resolved, or when it failed. */
  get endpoint(): string | null {
    return this.path;
  }

  /** Starts the endpoint once; resolves to it, or to null when it could not start (then no session gets the browser). */
  listen(): Promise<string | null> {
    if (this.closed) return Promise.resolve(null);
    this.listening ??= this.start().catch(() => null);
    return this.listening;
  }

  /** A new key for a session of `mode`, or null while the endpoint is not up. */
  issue(mode: ChatMode): string | null {
    if (this.closed || this.path === null) return null;
    const key = randomBytes(32).toString('hex');
    this.keys.set(keyHash(key), { key, session: new KeySession(mode) });
    return key;
  }

  /** The key's session is gone: its calls end (`off`) and it runs nothing more. */
  revoke(key: string | null): void {
    if (key === null) return;
    const hash = keyHash(key);
    const entry = this.keys.get(hash);
    if (entry === undefined) return;
    this.keys.delete(hash);
    this.abortJobs(entry.session, () => true, 'revoked');
  }

  /** The live keys: redaction needles. */
  liveKeys(): string[] {
    return [...this.keys.values()].map((entry) => entry.key);
  }

  /** Mints one grant; past {@link GRANTS_MAX} unused ones the oldest goes. False for a key that is not live. */
  grant(key: string, grant: BrowserGrant): boolean {
    const session = this.keys.get(keyHash(key))?.session;
    if (session === undefined) return false;
    session.grants.push({ tool: grant.tool, sig: grant.sig, origin: grant.origin, owner: grant.owner });
    if (session.grants.length > GRANTS_MAX) session.grants.splice(0, session.grants.length - GRANTS_MAX);
    return true;
  }

  /** Stop or close for `owner`: until it ends, every call it makes answers `stopped` with `reason`. */
  stopOwner(key: string, owner: string, reason: string | null): void {
    this.keys.get(keyHash(key))?.session.stopped.set(owner, reason);
  }

  /** Stop or close of `conv`'s tab: the owners of its calls still waiting here are stopped too. */
  stopWaiting(conv: string, reason: string | null): void {
    for (const { session } of this.keys.values()) {
      for (const queued of session.queue) {
        if (!queued.started && queued.job.conv === conv) session.stopped.set(queued.job.owner, reason);
      }
    }
  }

  /** `owner` ended: its grants, step count and stop go, and its calls waiting or running end `stopped`. */
  endOwner(key: string, owner: string): void {
    const session = this.keys.get(keyHash(key))?.session;
    if (session === undefined) return;
    session.grants = session.grants.filter((g) => g.owner !== owner);
    session.steps.delete(owner);
    session.stopped.delete(owner);
    this.abortJobs(session, (job) => job.owner === owner, 'stopped');
  }

  /** Ends every call and connection, revokes every key, and removes the endpoint. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    for (const entry of this.keys.values()) this.abortJobs(entry.session, () => true, 'quit');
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

  private abortJobs(session: KeySession, pick: (job: BrowserJob) => boolean, end: JobEnd): void {
    const waiting: Queued[] = [];
    for (const queued of session.queue) {
      if (!pick(queued.job)) continue;
      if (queued.started) queued.abort.abort(end);
      else waiting.push(queued);
    }
    if (waiting.length === 0) return;
    session.queue = session.queue.filter((q) => !waiting.includes(q));
    for (const queued of waiting) queued.done(endedReply(end));
  }

  private busyKeys(): number {
    let n = 0;
    for (const entry of this.keys.values()) if (entry.session.queue.length > 0) n += 1;
    return n;
  }

  private pump(session: KeySession): void {
    const head = session.queue[0];
    if (head === undefined || head.started) return;
    head.started = true;
    const signal = head.abort.signal;
    const { stopped } = session;
    const owner = head.job.owner;
    const ran = stopped.has(owner)
      ? Promise.resolve(errorReply('stopped', stopped.get(owner) ?? null))
      : this.opts.run(head.job, signal);
    void ran
      .catch(() => endedReply(signal.reason))
      .then((reply) => {
        const at = session.queue.indexOf(head);
        if (at !== -1) session.queue.splice(at, 1);
        head.done(reply);
        this.pump(session);
      });
  }

  private enqueue(session: KeySession, job: BrowserJob, gone: AbortSignal): Promise<BrokerReply> {
    return new Promise((resolve) => {
      const queued: Queued = { job, abort: new AbortController(), started: false, done: resolve };
      session.queue.push(queued);
      gone.addEventListener('abort', () => this.abortJobs(session, (j) => j === job, 'gone'), { once: true });
      this.pump(session);
    });
  }

  /**
   * The checks of one call in order: key, session, grant, steps, vision, ledger, queue. A retire of a live key drops
   * the grant its call would have used and answers nothing (null).
   */
  private async answer(line: string, gone: AbortSignal): Promise<BrokerReply | null> {
    const ask = parseAsk(line);
    if (ask === null) return errorReply('bad-request');
    const entry = this.keys.get(keyHash(ask.key));
    if (entry === undefined) return errorReply('off');
    if (ask.retire === true) {
      const sig = callSignature(ask.call);
      const at = entry.session.grants.findIndex((g) => g.tool === ask.call.tool && g.sig === sig);
      if (at !== -1) entry.session.grants.splice(at, 1);
      return null;
    }
    let facts: { conv: string; images: boolean } | null;
    try {
      facts = this.opts.session(ask.key);
    } catch {
      facts = null;
    }
    if (facts === null) return errorReply('off');
    const { session } = entry;
    let { call } = ask;
    const sig = callSignature(call);
    const at = session.grants.findIndex((g) => g.tool === call.tool && g.sig === sig);
    if (at === -1) return errorReply('consent-needed');
    const grant = session.grants.splice(at, 1)[0]!;
    const owner = grant.owner;
    if (session.stopped.has(owner)) return errorReply('stopped', session.stopped.get(owner) ?? null);
    const steps = (session.steps.get(owner) ?? 0) + 1;
    session.steps.set(owner, steps);
    if (steps > STEPS_MAX[session.mode]) return errorReply('step-limit');
    if (call.tool === 'browser_screenshot' && !facts.images) return errorReply('no-vision');
    if (call.tool === 'browser_open' && !isLocalUrl(call.url)) {
      const url = this.openUrl(ask.key, call.url);
      if (url === null) return errorReply('blocked', 'not from this chat');
      call = { tool: 'browser_open', url };
    }
    if (
      session.queue.length >= QUEUE_DEPTH_MAX ||
      (session.queue.length === 0 && this.busyKeys() >= KEYS_IN_FLIGHT_MAX)
    ) {
      return errorReply('browser-error', 'too many browser calls at once');
    }
    const job: BrowserJob = {
      key: ask.key,
      mode: session.mode,
      conv: facts.conv,
      owner,
      origin: grant.origin,
      gen: this.stamp(facts.conv),
      call,
    };
    const reply = await this.enqueue(session, job, gone);
    // A key revoked while the call ran (the session ended, quit) gets no page.
    return this.keys.has(keyHash(ask.key)) ? reply : errorReply('off');
  }

  /** The generation a call of `conv` carries: taken once, when the call is let through. */
  private stamp(conv: string): number {
    return this.opts.gen(conv);
  }

  private allowsOpen(key: string, url: string): boolean {
    try {
      return this.opts.allowsOpen(key, url);
    } catch {
      return false;
    }
  }

  /** The address `browser_open` sends: as asked, else without a fragment the ledger does not hold; null for neither. */
  private openUrl(key: string, url: string): string | null {
    if (this.allowsOpen(key, url)) return url;
    const bare = new URL(url);
    bare.hash = '';
    return bare.href !== url && this.allowsOpen(key, bare.href) ? bare.href : null;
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
        this.tempDir = await mkdtemp(join(tmpdir(), 'mlxb-'));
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
    const gone = new AbortController();
    const parts: Buffer[] = [];
    let size = 0;
    let taken = false;
    const arrive = setTimeout(() => socket.destroy(), REQUEST_ARRIVE_MS);
    socket.on('close', () => {
      clearTimeout(arrive);
      this.sockets.delete(socket);
      gone.abort('gone');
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
      void this.answer(Buffer.concat(parts).toString('utf8'), gone.signal).then((reply) => {
        if (socket.destroyed) return;
        if (reply === null) socket.end();
        else socket.end(replyLine(reply));
      });
    });
  }
}
