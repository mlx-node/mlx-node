/**
 * MAIN's half of the 1Password helper: start it on the first call that needs it, relay each call and its answer, and
 * keep it up while the app runs. 1Password's approval holds per process and account, so a helper that came back is
 * one the user approves again; it is restarted after a crash anyway, so the next Connect finds it, with the same
 * crash-loop arithmetic as the Control Panel (`supervisor/state.ts`).
 *
 * MAIN answers `status` itself, from what the helper running now answered: when 1Password last answered a call of the
 * account (any op, a fill's reveal included). A new helper, a Forget, and an answer that says the approval is gone or
 * failed clear it, since the next call may ask again. It answers `switch` itself too, with
 * {@link OnePasswordHostDeps.probeSwitch}, so the read answers at once even while the helper waits on a prompt.
 *
 * A Forget with no helper running needs none and starts none. Every call that cannot be answered (the helper
 * stopped, gave up, or the app quits) gets `{kind: 'stopped'}` at once, never a hang; a save, an update or a make the
 * helper was posted gets `{kind: 'lost'}` instead, as 1Password may have saved it. Each call carries a deadline
 * ({@link HELPER_OP_MS}) the helper checks before it runs the call. While calls are open, {@link HELPER_STUCK_MS} with
 * no answer at all retires the helper: every open call gets that answer, the helper is killed, and the next call waits
 * for its exit and starts a fresh one; a save or an update is answered `stopped` at once instead, so the password the
 * person typed is never kept waiting. That exit is not a crash. A call that writes nothing (a reveal, a key read, a
 * Connect, a list, a usernames read or a describe) its caller cancels is answered at once while it waits for a helper;
 * once posted, the helper is told by its id and starts no SDK call for it from then on.
 *
 * A Forget (Remove of the account) first calls {@link OnePasswordHostDeps.forgot}, then answers every reveal and key
 * read of that account still open as cancelled, telling the helper of each one it was posted, so no reply of an earlier
 * Forget's read is passed on, and answers the same way every other call of it not yet posted; only then is the Forget
 * posted or answered. The helper itself runs no SDK call of an op asked before the Forget.
 *
 * A call answered {@link SLOW_CALL_MS} or more after it came is logged as one line of fixed words: its op, the reply's
 * kind or code, and the seconds it took.
 *
 * Electron-free: `utilityProcess` arrives through {@link OnePasswordHostDeps.spawn} (`onepassword-child.ts`).
 */

import {
  isHelperCode,
  readHelperAnswer,
  readHelperRequest,
  type HelperCancel,
  type HelperReply,
  type HelperRequest,
  type HelperSwitch,
} from '../onepassword/protocol.js';
import { SWITCH_UNKNOWN } from './onepassword-switch.js';
import {
  backoffDoublings,
  DEFAULT_RESTART_POLICY,
  FRESH_RESTART_STATE,
  restartAfter,
  stopCause,
  type RestartPolicy,
  type RestartState,
} from './supervisor/state.js';

export interface OnePasswordHelperChild {
  /** Throws when the channel is gone. */
  postMessage(message: unknown): void;
  kill(): void;
}

export interface OnePasswordHostDeps {
  /** Fork the helper. `onExit` fires once per child. Throws when the fork itself fails. */
  spawn(events: { onExit(code: number | null): void; onMessage(message: unknown): void }): OnePasswordHelperChild;
  now(): number;
  /** `setTimeout`, returning its cancel. */
  delay(fn: () => void, ms: number): () => void;
  /**
   * One fixed line of the helper's life (start, exit code, restart count, give up) or of a slow call (op, reply kind or
   * code, seconds); never an account, an item or a message.
   */
  log(line: string): void;
  /** A Forget of `account` came: called before the host ends its reveals and posts or answers the Forget. */
  forgot?(account: string): void;
  /** Whether 1Password runs and its SDK switch is on (`onepassword-switch.ts`). Absent: both `unknown`. */
  probeSwitch?(): Promise<HelperSwitch>;
}

export interface OnePasswordHost {
  /**
   * Relay one call; resolves with the helper's reply, `{kind: 'stopped'}`, or `{kind: 'lost'}`. Never rejects. Once
   * `cancel` aborts, a call that writes nothing still waiting for a helper is answered `timed-out` and never posted, and
   * the helper is told of one it was posted, so it starts no SDK call for it from then on; a write goes on.
   */
  call(request: unknown, cancel?: AbortSignal): Promise<unknown>;
  running(): boolean;
  /** Stop the helper and answer every open call. Idempotent. */
  dispose(): void;
}

export const HELPER_STOPPED = 'The 1Password helper stopped.';
export const HELPER_QUITTING = 'Portato is quitting.';
export const HELPER_BAD_CALL = 'The 1Password helper got a call it does not know.';
export const HELPER_NO_ANSWER =
  '1Password did not answer in 3 minutes. The next Connect starts a new 1Password helper.';

/**
 * How long a call is worth running. The helper runs one SDK call at a time, so a call can wait behind others; one still
 * queued when this passes is answered `timed-out` without reaching 1Password. The page gives up at 2 minutes too.
 */
export const HELPER_OP_MS = 2 * 60_000;

/**
 * How long the helper may answer nothing while calls are open. The SDK has no timer of its own: an approval waits
 * inside the 1Password library. One minute past the page's 2 keeps a prompt the person is still answering; silence
 * past that is taken as stuck. Every answer starts the wait again.
 */
export const HELPER_STUCK_MS = 3 * 60_000;

/** A call answered this long or more after it came is logged. */
export const SLOW_CALL_MS = 5_000;

/**
 * `utilityProcess.fork` options for the helper. `allowLoadingUnsignedLibraries` runs it from
 * `Portato Helper (Plugin).app`. No stdio: the SDK writes its own errors to stderr, and no SDK text may reach a log.
 */
export function helperForkOptions(env: Readonly<Record<string, string>>) {
  return {
    env: { ...env },
    stdio: 'ignore',
    serviceName: 'mlx-onepassword',
    allowLoadingUnsignedLibraries: true,
  } as const;
}

interface OpenCall {
  resolve(reply: unknown): void;
  op: HelperRequest['op'];
  account: string;
  /** The account's Forgets when the call came: a later one dropped the client that answers it. */
  forgets: number;
  /** The helper it was posted to; null while it waits for a retired helper's exit. */
  child: OnePasswordHelperChild | null;
  /** Kept only until it is posted: a posted call is never posted again, and a request may carry a typed password. */
  request: HelperRequest | null;
  /** Epoch ms when the call came. */
  at: number;
  /** Epoch ms, stamped when the call came. */
  deadline: number;
  /** Stops listening to the caller's cancel. */
  unlisten(): void;
}

/**
 * A call answered with one of these leaves no approval to count on: the next call may ask again. `failed` covers every
 * SDK error the helper cannot name (the words of a refused prompt are not known yet).
 */
const LAPSED_CODES: ReadonlySet<unknown> = new Set(['expired', 'link-off', 'channel', 'failed']);

/**
 * The ops that carry a password the person typed. MAIN may hold one only while its typed hold lasts, and a retired
 * helper's exit has no bound but the watchdog, so these are posted at once or answered `stopped`, never kept waiting.
 */
const TYPED_OPS: ReadonlySet<HelperRequest['op']> = new Set<HelperRequest['op']>(['create-login', 'update-password']);

/** The reads of a value: a Forget ends those of its account still open. */
const VALUE_READS: ReadonlySet<HelperRequest['op']> = new Set<HelperRequest['op']>([
  'reveal-login',
  'reveal-code',
  'resolve-key',
]);

/** The ops a caller may cancel: every one the helper runs that writes nothing. */
const CANCEL_OPS: ReadonlySet<HelperRequest['op']> = new Set<HelperRequest['op']>([
  ...VALUE_READS,
  'connect',
  'vaults',
  'items',
  'usernames',
  'describe',
]);

/** The answer to a cancelled read that never reached 1Password, as the helper gives it. */
const CANCELLED: HelperReply = { kind: 'code', code: 'timed-out' };

const NOT_LISTENING = (): void => {};

/** The ops that write to a vault: once posted, 1Password may save one before the helper answers. */
const WRITE_OPS: ReadonlySet<HelperRequest['op']> = new Set<HelperRequest['op']>([
  'create-login',
  'update-password',
  'make-login',
]);

function kindOf(reply: unknown): { kind: unknown; code: unknown } {
  if (typeof reply !== 'object' || reply === null) return { kind: null, code: null };
  const { kind, code } = reply as { kind?: unknown; code?: unknown };
  return { kind, code };
}

/** Every reply kind a call can get, keyed so a new one cannot be left out. */
const REPLY_KINDS: { readonly [Kind in HelperReply['kind']]: true } = {
  switch: true,
  status: true,
  ok: true,
  'sdk-error': true,
  stopped: true,
  code: true,
  vaults: true,
  items: true,
  usernames: true,
  item: true,
  'key-secret': true,
  'login-secret': true,
  'code-secret': true,
  created: true,
  made: true,
  lost: true,
};

/** What a slow call's line names its reply by: the code, else the kind; `other` for a shape the helper never sends. */
function replyWord(reply: unknown): string {
  const { kind, code } = kindOf(reply);
  if (kind === 'code') return isHelperCode(code) ? code : 'other';
  return typeof kind === 'string' && Object.hasOwn(REPLY_KINDS, kind) ? kind : 'other';
}

export function createOnePasswordHost(
  deps: OnePasswordHostDeps,
  policy: RestartPolicy = DEFAULT_RESTART_POLICY,
): OnePasswordHost {
  backoffDoublings(policy);
  let child: OnePasswordHelperChild | null = null;
  let spawnedAt = 0;
  let restart: RestartState = FRESH_RESTART_STATE;
  let cancelRestart: (() => void) | null = null;
  let gaveUp: string | null = null;
  let disposed = false;
  let nextId = 0;
  /** A helper killed for a stuck call, until it exits. */
  let retiring: OnePasswordHelperChild | null = null;
  let restarts = 0;
  const open = new Map<number, OpenCall>();
  /** The progress watchdog's cancel; set only while calls are open. */
  let cancelWatchdog: (() => void) | null = null;
  /** Epoch ms of each account's last call 1Password answered in the helper running now. */
  const approved = new Map<string, number>();
  const forgets = new Map<string, number>();

  /** What one answer of the helper running now says of its account's approval. */
  const note = (call: OpenCall, reply: unknown): void => {
    if (call.op === 'forget' || (forgets.get(call.account) ?? 0) !== call.forgets) return;
    const { kind, code } = kindOf(reply);
    // A write the helper answers `lost` met a broken channel or an error it cannot name, as `channel` and `failed` do.
    if (kind === 'sdk-error' || kind === 'lost' || (kind === 'code' && LAPSED_CODES.has(code))) {
      approved.delete(call.account);
    } else if (typeof kind === 'string' && kind !== 'code' && kind !== 'stopped')
      approved.set(call.account, deps.now());
  };

  const stopped = (message: string): HelperReply => ({ kind: 'stopped', message });

  const readSwitch = async (): Promise<HelperReply> => {
    let read = SWITCH_UNKNOWN;
    try {
      read = (await deps.probeSwitch?.()) ?? SWITCH_UNKNOWN;
    } catch {
      read = SWITCH_UNKNOWN;
    }
    return { kind: 'switch', app: read.app, sdk: read.sdk };
  };

  const stopWatchdog = (): void => {
    cancelWatchdog?.();
    cancelWatchdog = null;
  };

  const startWatchdog = (): void => {
    stopWatchdog();
    cancelWatchdog = deps.delay(() => {
      cancelWatchdog = null;
      silent();
    }, HELPER_STUCK_MS);
  };

  const answer = (id: number, reply: unknown): void => {
    const call = open.get(id);
    if (call === undefined) return;
    open.delete(id);
    call.unlisten();
    if (open.size === 0) stopWatchdog();
    const took = deps.now() - call.at;
    if (took >= SLOW_CALL_MS) {
      const seconds = (took / 1000).toFixed(1);
      deps.log(`[mlx] 1password ${call.op} answered ${replyWord(reply)} in ${seconds} s`);
    }
    call.resolve(reply);
  };

  /**
   * The caller no longer wants call `id`: one still waiting for a retired helper's exit is answered now; the helper it
   * was posted to is told, and its answer still ends the call.
   */
  const cancelCall = (id: number): void => {
    const call = open.get(id);
    if (call === undefined) return;
    if (call.request !== null) {
      answer(id, { ...CANCELLED });
      return;
    }
    if (call.child === null || call.child !== child) return;
    try {
      call.child.postMessage({ cancel: id } satisfies HelperCancel);
    } catch {
      // The channel closed: the helper's exit answers the call.
    }
  };

  /**
   * Cancels call `id` when `cancel` aborts; answers how to stop. Made out here, not in `call`: a closure made there
   * would keep `call`'s scope, and the typed password in it, alive while the call is open.
   */
  const listen = (cancel: AbortSignal, id: number): (() => void) => {
    const onAbort = (): void => cancelCall(id);
    cancel.addEventListener('abort', onAbort, { once: true });
    return () => cancel.removeEventListener('abort', onAbort);
  };

  /**
   * A Forget of `account`: each of its reads still open is answered cancelled now, and the helper told by its id; any
   * other call of it still waiting for a retired helper's exit is answered the same, so no later helper runs it.
   */
  const endReveals = (account: string): void => {
    for (const [id, call] of open) {
      if (call.account !== account) continue;
      if (VALUE_READS.has(call.op)) cancelCall(id);
      else if (call.request === null) continue;
      answer(id, { ...CANCELLED });
    }
  };

  /** The helper went, or never got the calls: a write it was posted is `lost`, every other call `stopped`. */
  const answerAll = (message: string): void => {
    for (const [id, call] of open) {
      const posted = call.request === null;
      answer(id, posted && WRITE_OPS.has(call.op) ? ({ kind: 'lost' } satisfies HelperReply) : stopped(message));
    }
  };

  const post = (id: number, call: OpenCall, target: OnePasswordHelperChild): void => {
    const { request } = call;
    if (request === null) return;
    call.child = target;
    try {
      target.postMessage({ id, request, deadline: call.deadline });
      call.request = null;
    } catch {
      // The channel closed under the call: its exit answers it, unless that already ran.
      answer(id, stopped(HELPER_STOPPED));
    }
  };

  const kill = (target: OnePasswordHelperChild): void => {
    try {
      target.kill();
    } catch {
      // Already gone.
    }
  };

  /**
   * No answer for {@link HELPER_STUCK_MS} with calls open: the helper they were posted to is taken as stuck. Calls that
   * only wait for a retired helper's exit get the same answer; that helper was killed already.
   */
  const silent = (): void => {
    const target = child;
    const posted = target !== null && [...open.values()].some((call) => call.child === target);
    if (!posted) {
      answerAll(HELPER_NO_ANSWER);
      return;
    }
    child = null;
    retiring = target;
    approved.clear();
    answerAll(HELPER_NO_ANSWER);
    deps.log('[mlx] 1password helper retired: a call had no answer in 3 minutes');
    kill(target);
  };

  /** Starts a fresh helper for the calls that waited on a retired one. */
  const resume = (): void => {
    const waiting = [...open.entries()].filter(([, call]) => call.child === null);
    if (waiting.length === 0) return;
    const target = child ?? (gaveUp === null ? spawn() : null);
    // The fresh helper gets its own full wait.
    if (target !== null) startWatchdog();
    for (const [id, call] of waiting) {
      if (target === null) answer(id, stopped(`The 1Password helper stopped: ${gaveUp ?? 'unknown'}.`));
      else post(id, call, target);
    }
  };

  const spawn = (): OnePasswordHelperChild | null => {
    cancelRestart?.();
    cancelRestart = null;
    let started: OnePasswordHelperChild;
    try {
      started = deps.spawn({
        onExit: (code) => {
          if (child === started) exited(code);
          else if (retiring === started) {
            retiring = null;
            deps.log(`[mlx] 1password helper exited (code ${String(code)}) after it was retired`);
            if (!disposed) resume();
          }
        },
        onMessage: (message) => {
          if (child !== started) return;
          const reply = readHelperAnswer(message);
          if (reply === null) return;
          const call = open.get(reply.id);
          if (call?.child === started) {
            note(call, reply.reply);
            answer(reply.id, reply.reply);
          }
          // Any answer shows the helper is moving: the calls still open get a full wait again.
          if (open.size > 0) startWatchdog();
        },
      });
    } catch {
      gaveUp = 'it could not be started';
      deps.log('[mlx] 1password helper could not be started');
      return null;
    }
    child = started;
    approved.clear();
    spawnedAt = deps.now();
    deps.log('[mlx] 1password helper started');
    return started;
  };

  const exited = (code: number | null): void => {
    child = null;
    approved.clear();
    answerAll(HELPER_STOPPED);
    if (disposed) return;
    const { decision, state } = restartAfter(policy, restart, { servedMs: deps.now() - spawnedAt, permanent: false });
    restart = state;
    if (decision.action === 'give-up') {
      gaveUp = stopCause(policy, false, `last exit code ${String(code)}`);
      deps.log(`[mlx] 1password helper stopped: ${gaveUp}`);
      return;
    }
    restarts += 1;
    deps.log(`[mlx] 1password helper exited (code ${String(code)}); restart ${restarts} in ${decision.delayMs} ms`);
    cancelRestart = deps.delay(() => {
      cancelRestart = null;
      if (!disposed && child === null && gaveUp === null) spawn();
    }, decision.delayMs);
  };

  return {
    call(raw: unknown, cancel?: AbortSignal): Promise<unknown> {
      const request = readHelperRequest(raw);
      if (request === null) return Promise.resolve(stopped(HELPER_BAD_CALL));
      if (disposed) return Promise.resolve(stopped(HELPER_QUITTING));
      if (request.op === 'switch') return readSwitch();
      const { op, account } = request;
      const cancellable = cancel !== undefined && CANCEL_OPS.has(op);
      if (cancellable && cancel.aborted) return Promise.resolve({ ...CANCELLED });
      if (op === 'status') {
        return Promise.resolve({ kind: 'status', okAt: approved.get(account) ?? null } satisfies HelperReply);
      }
      if (op === 'forget') {
        deps.forgot?.(account);
        approved.delete(account);
        forgets.set(account, (forgets.get(account) ?? 0) + 1);
        endReveals(account);
        if (child === null) return Promise.resolve({ kind: 'ok' } satisfies HelperReply);
      }
      if (gaveUp !== null) return Promise.resolve(stopped(`The 1Password helper stopped: ${gaveUp}.`));
      const target = retiring !== null ? null : (child ?? spawn());
      if (target === null && retiring === null) {
        return Promise.resolve(stopped(`The 1Password helper stopped: ${gaveUp ?? 'unknown'}.`));
      }
      if (target === null && TYPED_OPS.has(op)) return Promise.resolve(stopped(HELPER_STOPPED));
      nextId += 1;
      const id = nextId;
      const at = deps.now();
      return new Promise((resolve) => {
        const call: OpenCall = {
          resolve,
          op,
          account,
          forgets: forgets.get(account) ?? 0,
          child: null,
          request,
          at,
          deadline: at + HELPER_OP_MS,
          unlisten: NOT_LISTENING,
        };
        if (open.size === 0) startWatchdog();
        open.set(id, call);
        if (cancellable) call.unlisten = listen(cancel, id);
        // While a retired helper is still exiting, the call waits for its exit (`resume`).
        if (target !== null) post(id, call, target);
      });
    },
    running(): boolean {
      return child !== null;
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      cancelRestart?.();
      cancelRestart = null;
      stopWatchdog();
      const target = child;
      const old = retiring;
      child = null;
      retiring = null;
      approved.clear();
      answerAll(HELPER_QUITTING);
      if (target !== null) kill(target);
      if (old !== null) kill(old);
    },
  };
}
