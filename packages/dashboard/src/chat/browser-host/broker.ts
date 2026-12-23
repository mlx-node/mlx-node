/**
 * The host's side of `mlx_browser`: a local socket that runs a browser call for a live session key only when the
 * host allowed that exact call. Every allow (no card, a card, Bypass) mints a single-use grant `{toolCallId, tool,
 * sig, origin, tab, seen, owner}` here before the agent hears it, under the tool call id of the ACP permission request it
 * answered, stamped with the conversation's stop generation of that moment. The moment the call's frame reaches
 * `mlx_browser` the call is booked: the frame names that tool call id (`_meta["x.ai/toolCallId"]`), and the booking
 * takes the grant minted under it only when the grant's tool and signature are the frame's call, so it names the
 * owner (turn, wake or run) the call belongs to and carries the grant's stop generation; no other grant is ever
 * matched. A Stop after the allow therefore refuses the call at MAIN however late its booking comes. In its turn the
 * call runs by its booking only; a cancel drops exactly that booking, and a cancel before the booking was sent books
 * nothing and spends the grant (`retire`). A call with no grant is refused, so a saved allow rule (no ACP request
 * reached the host) drives nothing. A process of the same user can read the key (`ps eww`) and, knowing a pending
 * call's tool call id and arguments from the session's history, could take that one allowed call, and its result,
 * before `mlx_browser` does; it cannot mint a grant or widen one.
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
  BOOK_WAIT_MS,
  isBookingId,
  isKeyText,
  isToolCallId,
  REQUEST_ARRIVE_MS,
  REQUEST_MAX_BYTES,
  replyLine,
  type BrokerReply,
} from '../browser/broker-wire.js';
import type { RefSeen } from '../browser/main-wire.js';
import { formatErrorText, RUN_PAUSED_REASON, type BrowserErrorCode } from '../browser/result-text.js';
import type { ListedMode } from '../types.js';

/** `sun_path` holds 104 bytes on macOS (108 on Linux) with its trailing NUL: a path stays at or under this. */
export const SOCKET_PATH_MAX = 103;
/** Unused grants one key keeps; the oldest goes first. */
export const GRANTS_MAX = 64;
/** Calls one owner may make; the next is `step-limit`. The prompts say 20 and 40. */
export const STEPS_MAX: Readonly<Record<ListedMode, number>> = { chat: 25, work: 50 };
/** Calls of one key running or waiting; one more is refused. */
export const QUEUE_DEPTH_MAX = 8;
/** Keys with a call running or waiting; a call of one more key is refused. */
export const KEYS_IN_FLIGHT_MAX = 16;
/**
 * A key with no call under way, no line and no call end for this long has no live `mlx_browser` behind its bookings:
 * a live one runs or drops its next booked call within its booking wait and the host's line wait. A Stop drops them.
 */
export const BOOKING_IDLE_MS = BOOK_WAIT_MS + REQUEST_ARRIVE_MS;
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

/** Optional extra cleanup when cancelling calls of an owner (e.g. Stop on a standalone helper). */
export interface CancelCallsOptions {
  /** Drop unused grants minted for `owner` so pre-Stop grants cannot reserve or run later. */
  dropGrants?: boolean;
  /** Pause `owner` (blocking any reservation/booking while stopping) until {@link BrowserBroker.resumeOwner} or {@link BrowserBroker.endOwner}. */
  pause?: boolean;
}

/** What one allow covers: the one call made under `toolCallId`, of `tool` with these exact values, for `owner`. */
export interface BrowserGrant {
  /** The `toolCallId` of the ACP permission request the allow answered; the call's frame names it in `_meta`. */
  toolCallId: string;
  tool: BrowserCall['tool'];
  sig: string;
  /** For a click, type or press: the origin the user's OK (or the turn's) covered; MAIN checks the page against it. */
  origin: string | null;
  /**
   * For a click, type or press: the agent tab it acts on (the one a ref came from), null when none was known; MAIN acts
   * on no other tab.
   */
  tab: number | null;
  /**
   * For a click or type: its ref's control as the list the model saw showed it, or the card the user allowed; null for
   * any other call, or a ref no list showed. MAIN acts only while the control still has this role and name.
   */
  seen: RefSeen | null;
  /** The turn id of a turn or wake, or `run:<runId>` or `helper:<childId>`. */
  owner: string;
  /** Optional shared step-budget key (e.g. a foreground helper charges its active spawning turn's step counter). */
  budget?: string;
  /**
   * Minted for a helper's request (`x.ai/requester`): the app does not know the helper's model, so a screenshot run
   * with it answers `no-vision`.
   */
  helper?: true;
  /**
   * Refusal-only grant (e.g. post-mail `browser_open` blocked at permission time): the broker immediately returns
   * `BROWSER_ERROR blocked` with this reason without navigating, checking the live ledger, or burning a step.
   */
  blocked?: string;
}

/** One call the broker let through, as the service runs it. */
export interface BrowserJob {
  key: string;
  mode: ListedMode;
  conv: string;
  owner: string;
  /** The `toolCallId` of the ACP permission request this job's grant answered (always set by {@link BrowserBroker}). */
  toolCallId?: string;
  origin: string | null;
  /** The agent tab a click, type or press acts on (its grant's). */
  tab: number | null;
  /** A click's or type's ref as its grant names it. */
  seen: RefSeen | null;
  /** The conversation's stop generation when the call was allowed (its grant minted): MAIN refuses it past that. */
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
  /** Runs one job; `signal` aborts with a {@link JobEnd} reason, `hard` on revoke, client disconnect, or quit. Never rejects. */
  run(job: BrowserJob, signal: AbortSignal, hard?: AbortSignal): Promise<BrokerReply>;
}

/** A call booked when its frame reached `mlx_browser`: the grant it took, with that grant's stop generation. */
interface Booking {
  toolCallId: string;
  call: BrowserCall;
  conv: string;
  owner: string;
  budget?: string;
  origin: string | null;
  tab: number | null;
  seen: RefSeen | null;
  helper: boolean;
  gen: number;
  /** Booked while its owner's run waited: it never runs, whatever comes after. */
  paused: boolean;
  /** Refusal-only booking: always returns `BROWSER_ERROR blocked` with this reason. */
  blocked?: string;
}

interface Queued {
  job: BrowserJob;
  stop: AbortController;
  hard: AbortController;
  started: boolean;
  done: (reply: BrokerReply) => void;
}

/** A grant as the broker keeps it: with the conversation's stop generation when it was minted. */
interface Granted extends BrowserGrant {
  gen: number;
}

class KeySession {
  readonly mode: ListedMode;
  /** By tool call id, oldest first: the grants no frame named yet. */
  readonly grants = new Map<string, Granted>();
  readonly steps = new Map<string, number>();
  /** Owners the user stopped (Stop, or the tab's close) until they end: each call of theirs answers `stopped`. */
  readonly stopped = new Map<string, string | null>();
  /**
   * Owners whose run waits (paused, failed, cancelled) until it is active again or ends: a call they book meanwhile
   * answers `stopped`. Apart from {@link stopped}: neither clears the other.
   */
  readonly paused = new Set<string>();
  /** By booking id: calls whose frames arrived and that have not run yet. */
  readonly booked = new Map<string, Booking>();
  /** When a line of this key arrived or a call of it ended last. */
  seen = 0;
  /** The first entry runs once `started`. */
  queue: Queued[] = [];

  constructor(mode: ListedMode) {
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

export type BrokerLine =
  | { key: string; reserve: string; toolCallId: string; call: BrowserCall }
  | { key: string; run: string }
  | { key: string; drop: string }
  | { key: string; retire: string };

/**
 * A request line as the host takes it, exactly: its key and a booking id, with a tool call id and one canonical call
 * to book (`reserve`), or to run (`run`) or drop (`drop`) that booking; or its key and the tool call id whose grant a
 * cancelled call spends (`retire`); null for anything else.
 */
export function parseAsk(line: string): BrokerLine | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return null;
  }
  const ask = plain(parsed);
  if (ask === null || ask.v !== 1 || !isKeyText(ask.key)) return null;
  if (exactKeys(ask, ['v', 'key', 'run'])) return isBookingId(ask.run) ? { key: ask.key, run: ask.run } : null;
  if (exactKeys(ask, ['v', 'key', 'drop'])) return isBookingId(ask.drop) ? { key: ask.key, drop: ask.drop } : null;
  if (exactKeys(ask, ['v', 'key', 'retire']))
    return isToolCallId(ask.retire) ? { key: ask.key, retire: ask.retire } : null;
  if (!exactKeys(ask, ['v', 'key', 'reserve', 'toolCallId', 'request']) || !isBookingId(ask.reserve)) return null;
  if (!isToolCallId(ask.toolCallId)) return null;
  const request = plain(ask.request);
  const call = request === null ? null : exactBrowserCall(request);
  return call === null ? null : { key: ask.key, reserve: ask.reserve, toolCallId: ask.toolCallId, call };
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
  issue(mode: ListedMode): string | null {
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

  /**
   * Mints one grant under its tool call id, with the conversation's stop generation now; past {@link GRANTS_MAX}
   * unused ones the oldest goes. False for a key that is not live or an id that is not one. A second allow under an id
   * whose grant no frame named yet mints nothing and drops that grant too: a frame cannot tell the two apart.
   */
  grant(key: string, grant: BrowserGrant): boolean {
    const session = this.keys.get(keyHash(key))?.session;
    const facts = this.facts(key);
    if (session === undefined || facts === null || !isToolCallId(grant.toolCallId)) return false;
    if (session.grants.delete(grant.toolCallId)) return false;
    session.grants.set(grant.toolCallId, {
      toolCallId: grant.toolCallId,
      tool: grant.tool,
      sig: grant.sig,
      origin: grant.origin,
      tab: grant.tab,
      seen: grant.seen,
      owner: grant.owner,
      ...(grant.budget === undefined ? {} : { budget: grant.budget }),
      ...(grant.helper === true ? { helper: true as const } : {}),
      ...(grant.blocked === undefined ? {} : { blocked: grant.blocked }),
      gen: this.opts.gen(facts.conv),
    });
    for (const id of session.grants.keys()) {
      if (session.grants.size <= GRANTS_MAX) break;
      session.grants.delete(id);
    }
    return true;
  }

  /** Stop or close for `owner`: until it ends, every call it makes answers `stopped` with `reason`. */
  stopOwner(key: string, owner: string, reason: string | null): void {
    this.keys.get(keyHash(key))?.session.stopped.set(owner, reason);
  }

  /**
   * Stop or close of `conv`'s tab: the owners of its calls still waiting are stopped too, those booked but still in
   * `mlx_browser`'s queue included. The bookings of a key idle past {@link BOOKING_IDLE_MS} are dropped instead: no
   * call of theirs will run. A booking made while its owner's run waited never runs either, nor does a call allowed
   * before the Stop that came before this one (its generation is below `gen`, the conversation's until now: MAIN
   * refuses it), so neither stops anyone. Returns each `[key, owner]` it stopped.
   */
  stopWaiting(conv: string, reason: string | null, gen: number): Array<[string, string]> {
    const hit: Array<[string, string]> = [];
    for (const { key, session } of this.keys.values()) {
      const stop = (owner: string): void => {
        session.stopped.set(owner, reason);
        hit.push([key, owner]);
      };
      for (const queued of session.queue) {
        if (!queued.started && queued.job.conv === conv && queued.job.gen >= gen) stop(queued.job.owner);
      }
      const live = session.queue.length > 0 || Date.now() - session.seen <= BOOKING_IDLE_MS;
      for (const [id, booking] of session.booked) {
        if (booking.conv !== conv) continue;
        if (!live) session.booked.delete(id);
        else if (!booking.paused && booking.gen >= gen) stop(booking.owner);
      }
    }
    return hit;
  }

  /**
   * A request to end `owner` (a run's or helper's Stop, which the agent may refuse): its bookings go and its calls
   * waiting or running end `stopped`; its grants, step count and stop stay until it ends unless `opts` drops unused
   * grants or pauses `owner` while stopping.
   */
  cancelCalls(key: string, owner: string, opts?: CancelCallsOptions): void {
    const session = this.keys.get(keyHash(key))?.session;
    if (session === undefined) return;
    if (opts?.dropGrants) {
      for (const [id, grant] of session.grants) if (grant.owner === owner) session.grants.delete(id);
    }
    if (opts?.pause) session.paused.add(owner);
    for (const [id, booking] of session.booked) if (booking.owner === owner) session.booked.delete(id);
    this.abortJobs(session, (job) => job.owner === owner, 'stopped');
  }

  /**
   * `owner`'s run waits (paused, failed, cancelled): as {@link cancelCalls}, and until {@link resumeOwner} or its end
   * a call it books, with a grant from before too, answers `stopped` and never runs.
   */
  pauseOwner(key: string, owner: string): void {
    const session = this.keys.get(keyHash(key))?.session;
    if (session === undefined) return;
    session.paused.add(owner);
    this.cancelCalls(key, owner);
  }

  /** `owner`'s run is active again: its new bookings may run. A stop stays. */
  resumeOwner(key: string, owner: string): void {
    this.keys.get(keyHash(key))?.session.paused.delete(owner);
  }

  /**
   * `owner` ended: its grants, bookings, step count, stop and pause go, and its calls waiting or running end `stopped`.
   */
  endOwner(key: string, owner: string): void {
    const session = this.keys.get(keyHash(key))?.session;
    if (session === undefined) return;
    for (const [id, grant] of session.grants) {
      if (grant.owner === owner) session.grants.delete(id);
      else if (grant.budget === owner) delete grant.budget;
    }
    for (const [id, booking] of session.booked) {
      if (booking.owner === owner) session.booked.delete(id);
      else if (booking.budget === owner) delete booking.budget;
    }
    session.steps.delete(owner);
    session.stopped.delete(owner);
    session.paused.delete(owner);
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
      if (queued.started) {
        if (end === 'stopped') {
          if (!queued.stop.signal.aborted) queued.stop.abort('stopped');
        } else {
          if (!queued.hard.signal.aborted) queued.hard.abort(end);
          if (!queued.stop.signal.aborted) queued.stop.abort(end);
        }
      } else {
        waiting.push(queued);
      }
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
    const signal = head.stop.signal;
    const hard = head.hard.signal;
    const { stopped } = session;
    const owner = head.job.owner;
    const ran = stopped.has(owner)
      ? Promise.resolve(errorReply('stopped', stopped.get(owner) ?? null))
      : this.opts.run(head.job, signal, hard);
    void ran
      .catch(() => endedReply(hard.aborted ? hard.reason : signal.reason))
      .then((reply) => {
        session.seen = Date.now();
        const at = session.queue.indexOf(head);
        if (at !== -1) session.queue.splice(at, 1);
        head.done(reply);
        this.pump(session);
      });
  }

  private enqueue(session: KeySession, job: BrowserJob, gone: AbortSignal): Promise<BrokerReply> {
    return new Promise((resolve) => {
      if (gone.aborted) {
        resolve(endedReply('gone'));
        return;
      }
      const queued: Queued = {
        job,
        stop: new AbortController(),
        hard: new AbortController(),
        started: false,
        done: resolve,
      };
      session.queue.push(queued);
      gone.addEventListener('abort', () => this.abortJobs(session, (j) => j === job, 'gone'), { once: true });
      this.pump(session);
    });
  }

  /**
   * The checks of one call in order: key, session, booking, stop, pause, steps, vision, ledger, queue. A booking, a
   * drop or a retire answers nothing (null).
   */
  private async answer(line: string, gone: AbortSignal): Promise<BrokerReply | null> {
    const ask = parseAsk(line);
    if (ask === null) return errorReply('bad-request');
    const entry = this.keys.get(keyHash(ask.key));
    if (entry === undefined) return errorReply('off');
    const { session } = entry;
    session.seen = Date.now();
    if ('reserve' in ask) {
      this.reserve(ask.key, session, ask.reserve, ask.toolCallId, ask.call);
      return null;
    }
    if ('drop' in ask) {
      session.booked.delete(ask.drop);
      return null;
    }
    if ('retire' in ask) {
      session.grants.delete(ask.retire);
      return null;
    }
    const facts = this.facts(ask.key);
    if (facts === null) return errorReply('off');
    const booking = session.booked.get(ask.run);
    if (booking === undefined) return errorReply('consent-needed');
    session.booked.delete(ask.run);
    const { owner, budget } = booking;
    if (session.stopped.has(owner)) return errorReply('stopped', session.stopped.get(owner) ?? null);
    if (booking.paused) return errorReply('stopped', RUN_PAUSED_REASON);
    const max = STEPS_MAX[session.mode];
    const ownerSteps = session.steps.get(owner) ?? 0;
    const budgetSteps = budget === undefined || budget === owner ? ownerSteps : (session.steps.get(budget) ?? 0);
    if (ownerSteps >= max || budgetSteps >= max) return errorReply('step-limit');
    if (booking.blocked !== undefined) return errorReply('blocked', booking.blocked);
    let { call } = booking;
    if (call.tool === 'browser_screenshot' && (booking.helper || !facts.images)) return errorReply('no-vision');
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
    session.steps.set(owner, ownerSteps + 1);
    if (budget !== undefined && budget !== owner) session.steps.set(budget, budgetSteps + 1);
    const job: BrowserJob = {
      key: ask.key,
      mode: session.mode,
      conv: booking.conv,
      owner,
      toolCallId: booking.toolCallId,
      origin: booking.origin,
      tab: booking.tab,
      seen: booking.seen,
      gen: booking.gen,
      call,
    };
    const reply = await this.enqueue(session, job, gone);
    // A key revoked while the call ran (the session ended, quit) gets no page.
    return this.keys.has(keyHash(ask.key)) ? reply : errorReply('off');
  }

  /**
   * Books `call` as `id`: it takes the grant minted under `toolCallId` when that grant is for this exact call, with the
   * stop generation of its allow, not of the booking's arrival. The grant is spent once a frame named its id, whatever
   * call that frame holds. No such grant (or no live session), no booking: the call then answers `consent-needed` (or
   * `off`).
   */
  private reserve(key: string, session: KeySession, id: string, toolCallId: string, call: BrowserCall): void {
    if (session.booked.has(id)) return;
    const facts = this.facts(key);
    if (facts === null) return;
    const grant = session.grants.get(toolCallId);
    if (grant === undefined) return;
    session.grants.delete(toolCallId);
    if (grant.tool !== call.tool || grant.sig !== callSignature(call)) return;
    session.booked.set(id, {
      toolCallId: grant.toolCallId,
      call,
      conv: facts.conv,
      owner: grant.owner,
      ...(grant.budget === undefined ? {} : { budget: grant.budget }),
      origin: grant.origin,
      tab: grant.tab,
      seen: grant.seen,
      helper: grant.helper === true,
      gen: grant.gen,
      paused: session.paused.has(grant.owner),
      ...(grant.blocked === undefined ? {} : { blocked: grant.blocked }),
    });
  }

  private facts(key: string): { conv: string; images: boolean } | null {
    try {
      return this.opts.session(key);
    } catch {
      return null;
    }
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
