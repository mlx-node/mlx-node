/**
 * MAIN's half of the 1Password helper (`src/main/onepassword-host.ts`): started lazily, calls relayed by id with a
 * deadline, every open call answered when the helper goes, restarted with the shared crash-loop arithmetic, given up
 * after the limit, a helper silent 3 minutes with calls open retired, and stopped on quit. A fake fork, a fake clock
 * and fake timers for the watchdog; no process starts.
 */

import { randomUUID } from 'node:crypto';
import { getHeapSnapshot } from 'node:v8';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  createOnePasswordHost,
  HELPER_BAD_CALL,
  HELPER_NO_ANSWER,
  HELPER_OP_MS,
  HELPER_QUITTING,
  HELPER_STOPPED,
  HELPER_STUCK_MS,
  helperForkOptions,
  SLOW_CALL_MS,
  type OnePasswordHostDeps,
} from '../src/main/onepassword-host.js';
import { crashLoopFailures, DEFAULT_RESTART_POLICY } from '../src/main/supervisor/state.js';

interface Child {
  posted: unknown[];
  killed: number;
  refuse: boolean;
  exit(code: number | null): void;
  answer(message: unknown): void;
}

function harness(
  options: {
    spawnThrows?: boolean;
    forgot?: (account: string) => void;
    probeSwitch?: OnePasswordHostDeps['probeSwitch'];
  } = {},
) {
  const children: Child[] = [];
  /** The restart timers, fired by hand; the watchdog runs on the fake clock. */
  const timers: Array<{ fn: () => void; ms: number; cancelled: boolean }> = [];
  const lines: string[] = [];
  const clock = { now: 10_000 };
  const deps: OnePasswordHostDeps = {
    spawn(events) {
      if (options.spawnThrows === true) throw new Error('fork failed');
      const child: Child = {
        posted: [],
        killed: 0,
        refuse: false,
        exit: (code) => events.onExit(code),
        answer: (message) => events.onMessage(message),
      };
      children.push(child);
      return {
        postMessage(message) {
          if (child.refuse) throw new Error('channel closed');
          child.posted.push(message);
        },
        kill() {
          child.killed += 1;
        },
      };
    },
    now: () => clock.now,
    delay(fn, ms) {
      if (ms === HELPER_STUCK_MS) {
        const handle = setTimeout(fn, ms);
        return () => clearTimeout(handle);
      }
      const timer = { fn, ms, cancelled: false };
      timers.push(timer);
      return () => {
        timer.cancelled = true;
      };
    },
    log: (line) => lines.push(line),
    forgot: options.forgot,
    probeSwitch: options.probeSwitch,
  };
  return {
    host: createOnePasswordHost(deps),
    children,
    timers,
    lines,
    clock,
    fire(): void {
      for (const timer of timers.splice(0)) if (!timer.cancelled) timer.fn();
    },
    /** `ms` pass on the fake clock. */
    pass(ms: number): void {
      clock.now += ms;
      vi.advanceTimersByTime(ms);
    },
    /** 3 minutes pass with no answer. */
    expire(): void {
      clock.now += HELPER_STUCK_MS;
      vi.advanceTimersByTime(HELPER_STUCK_MS);
    },
  };
}

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

const CONNECT = { op: 'connect', account: 'Personal' } as const;
const posted = (id: number, request: unknown, at: number) => ({ id, request, deadline: at + HELPER_OP_MS });

describe('start and relay', () => {
  it('starts nothing until a call needs it, then relays by id', async () => {
    const h = harness();
    expect(h.host.running()).toBe(false);
    expect(h.children).toHaveLength(0);
    const reply = h.host.call(CONNECT);
    expect(h.host.running()).toBe(true);
    expect(h.children[0]?.posted).toEqual([posted(1, CONNECT, 10_000)]);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    expect(await reply).toEqual({ kind: 'ok' });
  });

  it('keeps one helper for every call, and matches answers by id', async () => {
    const h = harness();
    const a = h.host.call(CONNECT);
    const b = h.host.call({ op: 'connect', account: 'Work' });
    expect(h.children).toHaveLength(1);
    h.children[0]?.answer({ id: 2, reply: { kind: 'sdk-error', name: null, message: 'b' } });
    h.children[0]?.answer({ id: 99, reply: { kind: 'ok' } });
    h.children[0]?.answer('noise');
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    expect(await Promise.all([a, b])).toEqual([{ kind: 'ok' }, { kind: 'sdk-error', name: null, message: 'b' }]);
  });

  it('answers a Forget with no helper itself, and starts none', async () => {
    const h = harness();
    expect(await h.host.call({ op: 'forget', account: 'Personal' })).toEqual({ kind: 'ok' });
    expect(h.children).toHaveLength(0);
  });

  it('refuses a call it does not know, before any start', async () => {
    const h = harness();
    expect(await h.host.call({ op: 'resolve', account: 'x' })).toEqual({ kind: 'stopped', message: HELPER_BAD_CALL });
    expect(h.children).toHaveLength(0);
  });

  it('relays the metadata ops, each stamped with its own deadline', async () => {
    const h = harness();
    const items = { op: 'items', account: 'Personal', kind: 'logins' } as const;
    const describeCall = { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'i1' } as const;
    void h.host.call(items);
    h.clock.now += 5_000;
    void h.host.call(describeCall);
    expect(h.children[0]?.posted).toEqual([posted(1, items, 10_000), posted(2, describeCall, 15_000)]);
  });

  it('answers at once when the channel refuses the post', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    const child = h.children[0];
    if (child === undefined) throw new Error('no child');
    child.refuse = true;
    expect(await h.host.call(CONNECT)).toEqual({ kind: 'stopped', message: HELPER_STOPPED });
  });
});

describe('crash and restart', () => {
  it('answers every open call when the helper exits, and starts it again after the backoff', async () => {
    const h = harness();
    const open = h.host.call(CONNECT);
    h.children[0]?.exit(1);
    expect(await open).toEqual({ kind: 'stopped', message: HELPER_STOPPED });
    expect(h.host.running()).toBe(false);
    // The first restart is at once, the next after 5 s, then doubling.
    expect(h.timers.map((timer) => timer.ms)).toEqual([0]);
    h.fire();
    expect(h.children).toHaveLength(2);
    expect(h.host.running()).toBe(true);
    h.children[1]?.exit(1);
    expect(h.timers.map((timer) => timer.ms)).toEqual([DEFAULT_RESTART_POLICY.backoffBaseMs]);
  });

  it('a call during the backoff starts the helper at once, and the timer then starts no second one', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    h.children[0]?.exit(1);
    void h.host.call(CONNECT);
    expect(h.children).toHaveLength(2);
    h.fire();
    expect(h.children).toHaveLength(2);
  });

  it('ignores the exit and answers of a helper it already replaced', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    const old = h.children[0];
    old?.exit(1);
    h.fire();
    const reply = h.host.call(CONNECT);
    old?.exit(1);
    old?.answer({ id: 2, reply: { kind: 'sdk-error', name: null, message: 'stale' } });
    expect(h.host.running()).toBe(true);
    h.children[1]?.answer({ id: 2, reply: { kind: 'ok' } });
    expect(await reply).toEqual({ kind: 'ok' });
  });

  it('gives up after the crash-loop limit and answers every later call with why', async () => {
    const h = harness();
    for (let i = 0; i < crashLoopFailures(DEFAULT_RESTART_POLICY); i += 1) {
      if (!h.host.running()) void h.host.call(CONNECT);
      h.children.at(-1)?.exit(9);
      h.fire();
    }
    expect(h.host.running()).toBe(false);
    const spawned = h.children.length;
    expect(spawned).toBe(crashLoopFailures(DEFAULT_RESTART_POLICY));
    const reply = (await h.host.call(CONNECT)) as { kind: string; message: string };
    expect(reply.kind).toBe('stopped');
    expect(reply.message).toContain('The 1Password helper stopped:');
    expect(h.children).toHaveLength(spawned);
    expect(h.lines.at(-1)).toContain('1password helper stopped');
  });

  it('counts a helper that served past probation as a fresh start', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    for (let i = 0; i < crashLoopFailures(DEFAULT_RESTART_POLICY) * 3; i += 1) {
      h.clock.now += DEFAULT_RESTART_POLICY.probationMs;
      h.children.at(-1)?.exit(1);
      expect(h.timers.at(-1)?.ms).toBe(0);
      h.fire();
    }
    expect(h.host.running()).toBe(true);
  });

  it('answers when the fork itself fails, and does not try again', async () => {
    const h = harness({ spawnThrows: true });
    const first = (await h.host.call(CONNECT)) as { kind: string; message: string };
    expect(first).toEqual({ kind: 'stopped', message: 'The 1Password helper stopped: it could not be started.' });
    expect(await h.host.call(CONNECT)).toEqual(first);
  });
});

describe('the progress watchdog', () => {
  it('after 3 minutes of silence answers every open call, retires the helper, and the next call waits for its exit', async () => {
    const h = harness();
    const first = h.host.call(CONNECT);
    const retry = h.host.call(CONNECT);
    h.expire();
    expect(await Promise.all([first, retry])).toEqual([
      { kind: 'stopped', message: HELPER_NO_ANSWER },
      { kind: 'stopped', message: HELPER_NO_ANSWER },
    ]);
    expect(h.children[0]?.killed).toBe(1);
    expect(h.host.running()).toBe(false);

    const next = h.host.call(CONNECT);
    expect(h.children).toHaveLength(1);
    expect(await h.host.call({ op: 'forget', account: 'Work' })).toEqual({ kind: 'ok' });
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    h.children[0]?.exit(null);
    // A retired helper's exit is not a crash: no restart timer, and the waiting call goes to a fresh helper.
    expect(h.timers).toEqual([]);
    expect(h.children).toHaveLength(2);
    expect(h.children[1]?.posted).toEqual([posted(3, CONNECT, 10_000 + HELPER_STUCK_MS)]);
    h.children[1]?.answer({ id: 3, reply: { kind: 'ok' } });
    expect(await next).toEqual({ kind: 'ok' });
    expect(h.lines).toEqual([
      '[mlx] 1password helper started',
      '[mlx] 1password connect answered stopped in 180.0 s',
      '[mlx] 1password connect answered stopped in 180.0 s',
      '[mlx] 1password helper retired: a call had no answer in 3 minutes',
      '[mlx] 1password helper exited (code null) after it was retired',
      '[mlx] 1password helper started',
    ]);
  });

  it('starts again on every answer, so a helper that keeps answering is never retired', async () => {
    const h = harness();
    const a = h.host.call(CONNECT);
    const b = h.host.call({ op: 'vaults', account: 'Personal' });
    const c = h.host.call({ op: 'vaults', account: 'Work' });
    h.pass(HELPER_STUCK_MS - 1_000);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    expect(await a).toEqual({ kind: 'ok' });
    h.pass(HELPER_STUCK_MS - 1_000);
    h.children[0]?.answer({ id: 2, reply: { kind: 'code', code: 'busy' } });
    h.pass(HELPER_STUCK_MS - 1_000);
    expect(h.children[0]?.killed).toBe(0);
    expect(h.host.running()).toBe(true);
    h.pass(1_000);
    expect(await b).toEqual({ kind: 'code', code: 'busy' });
    expect(await c).toEqual({ kind: 'stopped', message: HELPER_NO_ANSWER });
    expect(h.children[0]?.killed).toBe(1);
  });

  it('a new call does not start the wait again: only an answer does', async () => {
    const h = harness();
    const first = h.host.call(CONNECT);
    h.pass(HELPER_STUCK_MS - 1_000);
    const second = h.host.call({ op: 'vaults', account: 'Personal' });
    h.pass(1_000);
    expect(await Promise.all([first, second])).toEqual([
      { kind: 'stopped', message: HELPER_NO_ANSWER },
      { kind: 'stopped', message: HELPER_NO_ANSWER },
    ]);
    expect(h.children[0]?.killed).toBe(1);
  });

  it('does not run with no call open', async () => {
    const h = harness();
    const reply = h.host.call(CONNECT);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    expect(await reply).toEqual({ kind: 'ok' });
    expect(vi.getTimerCount()).toBe(0);
    h.pass(10 * HELPER_STUCK_MS);
    expect(h.children[0]?.killed).toBe(0);
    expect(h.host.running()).toBe(true);
    // The wait starts afresh with the next call.
    const later = h.host.call(CONNECT);
    h.pass(HELPER_STUCK_MS - 1);
    expect(h.children[0]?.killed).toBe(0);
    h.pass(1);
    expect(await later).toEqual({ kind: 'stopped', message: HELPER_NO_ANSWER });
  });

  it('a call waiting on a retired helper that never exits gets no answer after 3 minutes', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    h.expire();
    const waiting = h.host.call(CONNECT);
    h.expire();
    expect(await waiting).toEqual({ kind: 'stopped', message: HELPER_NO_ANSWER });
    expect(h.children).toHaveLength(1);
    expect(h.children[0]?.killed).toBe(1);
  });

  it('a fresh helper after a retire gets a full wait of its own', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    h.expire();
    const waiting = h.host.call(CONNECT);
    h.pass(HELPER_STUCK_MS - 1_000);
    h.children[0]?.exit(null);
    h.pass(HELPER_STUCK_MS - 1_000);
    expect(h.children[1]?.killed).toBe(0);
    h.children[1]?.answer({ id: 2, reply: { kind: 'ok' } });
    expect(await waiting).toEqual({ kind: 'ok' });
  });

  it('quit kills a retired helper that has not exited yet, and stops the watchdog', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    h.expire();
    const waiting = h.host.call(CONNECT);
    h.host.dispose();
    expect(await waiting).toEqual({ kind: 'stopped', message: HELPER_QUITTING });
    expect(h.children[0]?.killed).toBe(2);
    expect(vi.getTimerCount()).toBe(0);
    h.children[0]?.exit(null);
    expect(h.children).toHaveLength(1);
  });

  it('a crash answers every call and stops the watchdog', async () => {
    const h = harness();
    const open = h.host.call(CONNECT);
    h.children[0]?.exit(1);
    expect(await open).toEqual({ kind: 'stopped', message: HELPER_STOPPED });
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe('status: when 1Password last answered an account in the helper running now', () => {
  const STATUS = { op: 'status', account: 'Personal' } as const;
  const okAt = async (h: ReturnType<typeof harness>, account = 'Personal'): Promise<unknown> =>
    ((await h.host.call({ op: 'status', account })) as { okAt: unknown }).okAt;

  it('is answered by MAIN: no helper starts for it, and none is asked', async () => {
    const h = harness();
    expect(await h.host.call(STATUS)).toEqual({ kind: 'status', okAt: null });
    expect(h.children).toHaveLength(0);
    const connect = h.host.call(CONNECT);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    await connect;
    expect(await h.host.call(STATUS)).toEqual({ kind: 'status', okAt: 10_000 });
    expect(h.children[0]?.posted).toEqual([posted(1, CONNECT, 10_000)]);
  });

  it('moves with every call 1Password answers for the account, a Peek reveal and a book list included', async () => {
    const h = harness();
    const connect = h.host.call(CONNECT);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    await connect;
    h.clock.now += 9 * 60_000;
    const reveal = h.host.call({
      op: 'reveal-login',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'i1',
      origin: 'https://x.test',
    });
    h.children[0]?.answer({ id: 2, reply: { kind: 'login-secret', username: 'octo', password: 'pw' } });
    await reveal;
    expect(await okAt(h)).toBe(10_000 + 9 * 60_000);
    h.clock.now += 9 * 60_000;
    const list = h.host.call({ op: 'vaults', account: 'Personal' });
    h.children[0]?.answer({ id: 3, reply: { kind: 'vaults', vaults: [] } });
    await list;
    expect(await okAt(h)).toBe(10_000 + 18 * 60_000);
    expect(await okAt(h, 'Work')).toBeNull();
  });

  it('keeps it through an answer that never reached 1Password, and clears it on one that says the approval went', async () => {
    const h = harness();
    let id = 0;
    const reply = async (answer: unknown): Promise<void> => {
      const call = h.host.call({ op: 'vaults', account: 'Personal' });
      id += 1;
      h.children[0]?.answer({ id, reply: answer });
      await call;
    };
    await reply({ kind: 'vaults', vaults: [] });
    for (const code of ['busy', 'timed-out', 'rate-limited', 'not-found']) {
      h.clock.now += 1_000;
      await reply({ kind: 'code', code });
      expect(await okAt(h)).toBe(10_000);
    }
    for (const code of ['expired', 'link-off', 'channel', 'failed']) {
      await reply({ kind: 'vaults', vaults: [] });
      expect(await okAt(h)).not.toBeNull();
      await reply({ kind: 'code', code });
      expect(await okAt(h)).toBeNull();
    }
    const connect = h.host.call(CONNECT);
    id += 1;
    h.children[0]?.answer({ id, reply: { kind: 'sdk-error', name: 'DesktopSessionExpired', message: 'expired' } });
    await connect;
    expect(await okAt(h)).toBeNull();
  });

  it("is cleared by a write the helper answers lost, which stands for a broken channel or an error it can't name", async () => {
    const h = harness();
    const connect = h.host.call(CONNECT);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    await connect;
    const make = h.host.call({
      op: 'make-login',
      account: 'Personal',
      vaultId: null,
      title: 'example.com',
      username: null,
      url: 'https://example.com',
    });
    h.children[0]?.answer({ id: 2, reply: { kind: 'lost' } });
    expect(await make).toEqual({ kind: 'lost' });
    expect(await okAt(h)).toBeNull();
  });

  it('is cleared when the helper crashes, and stays so in the helper that comes back', async () => {
    const h = harness();
    const connect = h.host.call(CONNECT);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    await connect;
    h.children[0]?.exit(1);
    expect(await okAt(h)).toBeNull();
    h.fire();
    expect(h.children).toHaveLength(2);
    expect(await okAt(h)).toBeNull();
  });

  it('is cleared when a stuck helper is retired', async () => {
    const h = harness();
    const connect = h.host.call(CONNECT);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    await connect;
    void h.host.call({ op: 'vaults', account: 'Work' });
    h.expire();
    expect(h.children[0]?.killed).toBe(1);
    expect(await okAt(h)).toBeNull();
  });

  it('is cleared by a Forget, and an answer to a call made before it sets nothing', async () => {
    const h = harness();
    const connect = h.host.call(CONNECT);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    await connect;
    const before = h.host.call({ op: 'vaults', account: 'Personal' });
    const forget = h.host.call({ op: 'forget', account: 'Personal' });
    expect(await okAt(h)).toBeNull();
    h.children[0]?.answer({ id: 3, reply: { kind: 'ok' } });
    h.children[0]?.answer({ id: 2, reply: { kind: 'vaults', vaults: [] } });
    await Promise.all([before, forget]);
    expect(await okAt(h)).toBeNull();
    const after = h.host.call({ op: 'vaults', account: 'Personal' });
    h.children[0]?.answer({ id: 4, reply: { kind: 'vaults', vaults: [] } });
    await after;
    expect(await okAt(h)).toBe(10_000);
  });

  it('answers stopped once the app quits', async () => {
    const h = harness();
    h.host.dispose();
    expect(await h.host.call(STATUS)).toEqual({ kind: 'stopped', message: HELPER_QUITTING });
  });
});

describe("switch: MAIN's own read of the 1Password SDK switch", () => {
  const SWITCH = { op: 'switch' } as const;

  it('is answered by MAIN from the probe: no helper starts for it, and none is asked', async () => {
    let probes = 0;
    const h = harness({
      probeSwitch: () => {
        probes += 1;
        return Promise.resolve({ app: 'running', sdk: 'off' });
      },
    });
    expect(await h.host.call(SWITCH)).toEqual({ kind: 'switch', app: 'running', sdk: 'off' });
    expect(h.children).toHaveLength(0);
    const connect = h.host.call(CONNECT);
    expect(await h.host.call(SWITCH)).toEqual({ kind: 'switch', app: 'running', sdk: 'off' });
    expect(h.children[0]?.posted).toEqual([posted(1, CONNECT, 10_000)]);
    h.children[0]?.answer({ id: 1, reply: { kind: 'ok' } });
    await connect;
    expect(probes).toBe(2);
  });

  it('answers unknown with no probe, or when the probe fails, and writes no line', async () => {
    expect(await harness().host.call(SWITCH)).toEqual({ kind: 'switch', app: 'unknown', sdk: 'unknown' });
    const h = harness({ probeSwitch: () => Promise.reject(new Error('launchctl gone')) });
    expect(await h.host.call(SWITCH)).toEqual({ kind: 'switch', app: 'unknown', sdk: 'unknown' });
    expect(h.lines).toEqual([]);
  });

  it('answers while the helper is given up, and stopped once the app quits', async () => {
    const h = harness({ spawnThrows: true, probeSwitch: () => Promise.resolve({ app: 'closed', sdk: 'unknown' }) });
    await h.host.call(CONNECT);
    expect(await h.host.call(SWITCH)).toEqual({ kind: 'switch', app: 'closed', sdk: 'unknown' });
    h.host.dispose();
    expect(await h.host.call(SWITCH)).toEqual({ kind: 'stopped', message: HELPER_QUITTING });
  });
});

describe('logs', () => {
  it('forks the helper in the Plugin bundle with no stdio, so no SDK text reaches a log', () => {
    expect(helperForkOptions({ HOME: '/Users/me' })).toEqual({
      env: { HOME: '/Users/me' },
      stdio: 'ignore',
      serviceName: 'mlx-onepassword',
      allowLoadingUnsignedLibraries: true,
    });
  });

  it('writes only fixed lines: start, exit code, restart count, give up', async () => {
    const h = harness();
    const open = h.host.call(CONNECT);
    h.children[0]?.answer({ id: 1, reply: { kind: 'sdk-error', name: null, message: 'SDK words' } });
    await open;
    h.children[0]?.exit(1);
    h.fire();
    h.children[1]?.exit(2);
    expect(h.lines).toEqual([
      '[mlx] 1password helper started',
      '[mlx] 1password helper exited (code 1); restart 1 in 0 ms',
      '[mlx] 1password helper started',
      `[mlx] 1password helper exited (code 2); restart 2 in ${DEFAULT_RESTART_POLICY.backoffBaseMs} ms`,
    ]);
  });
});

describe('a slow call', () => {
  const ITEMS = { op: 'items', account: 'Secret Account', kind: 'logins' } as const;
  const LISTED = {
    kind: 'items',
    items: [
      {
        vaultId: 'vault-id-1',
        vault: 'Private vault',
        itemId: 'item-id-1',
        title: 'Bank title',
        category: 'login',
        websites: [],
        username: null,
      },
    ],
  };

  it(`answered ${SLOW_CALL_MS / 1000} s or more after it came writes one line: its op, its reply kind or code, its seconds`, async () => {
    const h = harness();
    const slow = h.host.call(ITEMS);
    h.pass(6_000);
    h.children[0]?.answer({ id: 1, reply: LISTED });
    expect(await slow).toEqual(LISTED);
    const coded = h.host.call({
      op: 'describe',
      account: 'Secret Account',
      vaultId: 'vault-id-1',
      itemId: 'item-id-1',
    });
    h.pass(SLOW_CALL_MS);
    h.children[0]?.answer({ id: 2, reply: { kind: 'code', code: 'timed-out' } });
    await coded;
    expect(h.lines).toEqual([
      '[mlx] 1password helper started',
      '[mlx] 1password items answered items in 6.0 s',
      '[mlx] 1password describe answered timed-out in 5.0 s',
    ]);
    for (const word of ['Secret Account', 'vault-id-1', 'item-id-1', 'Bank title', 'Private vault']) {
      expect(h.lines.join('\n')).not.toContain(word);
    }
  });

  it('writes nothing for a call answered sooner', async () => {
    const h = harness();
    const quick = h.host.call(ITEMS);
    h.pass(1_000);
    h.children[0]?.answer({ id: 1, reply: LISTED });
    await quick;
    const almost = h.host.call(ITEMS);
    h.pass(SLOW_CALL_MS - 1);
    h.children[0]?.answer({ id: 2, reply: LISTED });
    await almost;
    expect(h.lines).toEqual(['[mlx] 1password helper started']);
  });

  it('names a reply kind or a code it does not know as other, never its text', async () => {
    const h = harness();
    const odd = h.host.call(ITEMS);
    const coded = h.host.call(ITEMS);
    h.pass(7_000);
    h.children[0]?.answer({ id: 1, reply: { kind: 'S3CRET kind', value: 'S3CRET' } });
    h.children[0]?.answer({ id: 2, reply: { kind: 'code', code: 'S3CRET code' } });
    await Promise.all([odd, coded]);
    expect(h.lines.slice(1)).toEqual([
      '[mlx] 1password items answered other in 7.0 s',
      '[mlx] 1password items answered other in 7.0 s',
    ]);
  });
});

describe('quit', () => {
  it('kills the helper, answers open calls, cancels a restart, and refuses later calls', async () => {
    const h = harness();
    const open = h.host.call(CONNECT);
    h.host.dispose();
    expect(await open).toEqual({ kind: 'stopped', message: HELPER_QUITTING });
    expect(h.children[0]?.killed).toBe(1);
    h.children[0]?.exit(null);
    expect(h.timers).toEqual([]);
    expect(await h.host.call(CONNECT)).toEqual({ kind: 'stopped', message: HELPER_QUITTING });
    h.host.dispose();
    expect(h.children[0]?.killed).toBe(1);
  });

  it('cancels a pending restart', () => {
    const h = harness();
    void h.host.call(CONNECT);
    h.children[0]?.exit(1);
    h.host.dispose();
    h.fire();
    expect(h.children).toHaveLength(1);
  });
});

describe('a save, an update or a make the helper took and never answered', () => {
  const WRITES = [
    {
      op: 'create-login',
      account: 'Personal',
      vaultId: null,
      title: 'github.com',
      username: 'octo',
      password: 'typed',
      url: 'https://github.com',
    },
    {
      op: 'update-password',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'i1',
      password: 'typed',
      origin: 'https://github.com',
    },
    {
      op: 'make-login',
      account: 'Personal',
      vaultId: null,
      title: 'github.com',
      username: null,
      url: 'https://github.com',
    },
  ] as const;
  const READS = [
    CONNECT,
    { op: 'reveal-login', account: 'Personal', vaultId: 'v1', itemId: 'i1', origin: 'https://github.com' },
  ] as const;
  const ends: Array<[string, (h: ReturnType<typeof harness>) => void, string]> = [
    ['exits', (h) => h.children[0]?.exit(1), HELPER_STOPPED],
    ['is retired for silence', (h) => h.expire(), HELPER_NO_ANSWER],
    ['is stopped as the app quits', (h) => h.host.dispose(), HELPER_QUITTING],
  ];

  it.each(ends)('is lost, not stopped, when the helper %s: 1Password may have saved it', async (_, end, message) => {
    const h = harness();
    const writes = WRITES.map((request) => h.host.call(request));
    const reads = READS.map((request) => h.host.call(request));
    expect(h.children[0]?.posted).toHaveLength(WRITES.length + READS.length);
    end(h);
    expect(await Promise.all(writes)).toEqual(WRITES.map(() => ({ kind: 'lost' })));
    expect(await Promise.all(reads)).toEqual(READS.map(() => ({ kind: 'stopped', message })));
  });

  it('is stopped when it never reached a helper: its post failed, or it waited on a retired one', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    const child = h.children[0];
    if (child === undefined) throw new Error('no child');
    child.refuse = true;
    expect(await h.host.call(WRITES[2])).toEqual({ kind: 'stopped', message: HELPER_STOPPED });
    child.refuse = false;
    h.expire();
    const waiting = h.host.call(WRITES[2]);
    expect(child.posted).toHaveLength(1);
    h.host.dispose();
    expect(await waiting).toEqual({ kind: 'stopped', message: HELPER_QUITTING });
  });

  it('a save or an update that finds the helper retired and not yet gone is stopped at once, and never posted', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    h.expire();
    const answers: unknown[] = [];
    // Each carries a password the person typed: MAIN keeps none waiting on an exit only the watchdog bounds.
    for (const request of [WRITES[0], WRITES[1]]) void h.host.call(request).then((reply) => answers.push(reply));
    const made = h.host.call(WRITES[2]);
    for (let tick = 0; tick < 5; tick += 1) await Promise.resolve();
    expect(answers).toEqual([
      { kind: 'stopped', message: HELPER_STOPPED },
      { kind: 'stopped', message: HELPER_STOPPED },
    ]);
    expect(h.children).toHaveLength(1);

    // The retired helper exits: the fresh one gets the make, which carries no password, and nothing else.
    h.children[0]?.exit(null);
    expect(h.children[1]?.posted.map((message) => (message as { request: { op: string } }).request.op)).toEqual([
      'make-login',
    ]);
    const saved = h.host.call(WRITES[0]);
    expect(h.children[1]?.posted.map((message) => (message as { request: { op: string } }).request.op)).toEqual([
      'make-login',
      'create-login',
    ]);
    h.host.dispose();
    expect(await made).toEqual({ kind: 'lost' });
    expect(await saved).toEqual({ kind: 'lost' });
  });

  it("passes the helper's own answer on, and a late one after the call was answered lost is dropped", async () => {
    const h = harness();
    const made = h.host.call(WRITES[2]);
    h.children[0]?.answer({ id: 1, reply: { kind: 'code', code: 'refused' } });
    expect(await made).toEqual({ kind: 'code', code: 'refused' });
    const again = h.host.call(WRITES[2]);
    h.children[0]?.exit(1);
    h.children[0]?.answer({ id: 2, reply: { kind: 'made', vaultId: 'v1', itemId: 'i1', vault: 'P', password: 'p' } });
    expect(await again).toEqual({ kind: 'lost' });
  });
});

describe('a reveal its caller cancels', () => {
  const REVEAL = {
    op: 'reveal-login',
    account: 'Personal',
    vaultId: 'v1',
    itemId: 'i1',
    origin: 'https://github.com',
  } as const;
  const MAKE = {
    op: 'make-login',
    account: 'Personal',
    vaultId: null,
    title: 'github.com',
    username: 'octo',
    url: 'https://github.com',
  } as const;
  const SAVE = { ...MAKE, op: 'create-login', password: 'typed' } as const;

  it('tells the helper it was posted to, by id, and ends with the answer the helper gives', async () => {
    const h = harness();
    const cancel = new AbortController();
    const reply = h.host.call(REVEAL, cancel.signal);
    cancel.abort();
    cancel.abort();
    expect(h.children[0]?.posted).toEqual([posted(1, REVEAL, 10_000), { cancel: 1 }]);
    h.children[0]?.answer({ id: 1, reply: { kind: 'code', code: 'timed-out' } });
    expect(await reply).toEqual({ kind: 'code', code: 'timed-out' });
  });

  // Mutation: `resolve-key` left out of the ops a caller may cancel → the key read is posted and read anyway.
  it('takes a key read (resolve-key) as a reveal: cancelled before it came, or while it waits, it is never posted', async () => {
    const KEY = {
      op: 'resolve-key',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'exa',
      sectionId: null,
      fieldId: 'credential',
    } as const;
    const h = harness();
    const cancel = new AbortController();
    const reply = h.host.call(KEY, cancel.signal);
    cancel.abort();
    expect(h.children[0]?.posted).toEqual([posted(1, KEY, 10_000), { cancel: 1 }]);
    h.children[0]?.answer({ id: 1, reply: { kind: 'code', code: 'timed-out' } });
    expect(await reply).toEqual({ kind: 'code', code: 'timed-out' });
    expect(await h.host.call(KEY, cancel.signal)).toEqual({ kind: 'code', code: 'timed-out' });
    void h.host.call(CONNECT);
    h.expire();
    const later = new AbortController();
    const waiting = h.host.call(KEY, later.signal);
    later.abort();
    expect(await waiting).toEqual({ kind: 'code', code: 'timed-out' });
    h.children[0]?.exit(null);
    expect(h.children).toHaveLength(1);
    expect(h.children[0]?.posted.filter((message) => 'request' in (message as object))).toHaveLength(2);
  });

  it('answers one still waiting for a retired helper at once, and never posts it; one cancelled before it came is never posted', async () => {
    const h = harness();
    void h.host.call(CONNECT);
    h.expire();
    const cancel = new AbortController();
    const waiting = h.host.call({ ...REVEAL, op: 'reveal-code' }, cancel.signal);
    cancel.abort();
    expect(await waiting).toEqual({ kind: 'code', code: 'timed-out' });
    h.children[0]?.exit(null);
    expect(h.children).toHaveLength(1);
    const fresh = harness();
    expect(await fresh.host.call(REVEAL, cancel.signal)).toEqual({ kind: 'code', code: 'timed-out' });
    expect(fresh.children).toHaveLength(0);
  });

  it('says nothing more once the call was answered, and a write goes on whatever the signal says', async () => {
    const h = harness();
    const cancel = new AbortController();
    const reply = h.host.call(REVEAL, cancel.signal);
    h.children[0]?.answer({ id: 1, reply: { kind: 'code', code: 'not-found' } });
    expect(await reply).toEqual({ kind: 'code', code: 'not-found' });
    cancel.abort();
    const gone = new AbortController();
    gone.abort();
    const made = h.host.call(MAKE, gone.signal);
    const update = {
      op: 'update-password',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'i1',
      password: 'typed',
      origin: 'https://github.com',
    } as const;
    const updated = h.host.call(update, gone.signal);
    const other = new AbortController();
    const saved = h.host.call(SAVE, other.signal);
    other.abort();
    expect(h.children[0]?.posted.map((message) => Object.keys(message as object))).toEqual([
      ['id', 'request', 'deadline'],
      ['id', 'request', 'deadline'],
      ['id', 'request', 'deadline'],
      ['id', 'request', 'deadline'],
    ]);
    h.children[0]?.answer({ id: 2, reply: { kind: 'made', vaultId: 'v1', itemId: 'i1', vault: 'P', password: 'p' } });
    h.children[0]?.answer({ id: 3, reply: { kind: 'ok' } });
    h.children[0]?.answer({ id: 4, reply: { kind: 'created', vaultId: 'v1', itemId: 'i2', vault: 'P' } });
    expect((await made) as { kind: string }).toMatchObject({ kind: 'made' });
    expect(await updated).toEqual({ kind: 'ok' });
    expect(await saved).toEqual({ kind: 'created', vaultId: 'v1', itemId: 'i2', vault: 'P' });
  });
});

describe('a read that writes nothing, which its caller cancels (its Control Panel closed or exited)', () => {
  const READS = [
    { op: 'connect', account: 'Personal' },
    { op: 'vaults', account: 'Personal' },
    { op: 'items', account: 'Personal', kind: 'logins' },
    { op: 'usernames', account: 'Personal', items: [{ vaultId: 'v1', itemId: 'i1' }] },
    { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'i1' },
  ] as const;

  // Mutation: any of these left out of the ops a caller may cancel → it reads for nobody, a Connect prompts for nobody.
  it('is told to the helper once posted, answered at once while it waits for a retired helper, and never posted once cancelled before it came', async () => {
    for (const read of READS) {
      const h = harness();
      const cancel = new AbortController();
      const reply = h.host.call(read, cancel.signal);
      cancel.abort();
      expect(h.children[0]?.posted, read.op).toEqual([posted(1, read, 10_000), { cancel: 1 }]);
      h.children[0]?.answer({ id: 1, reply: { kind: 'code', code: 'timed-out' } });
      expect(await reply).toEqual({ kind: 'code', code: 'timed-out' });
      expect(await h.host.call(read, cancel.signal)).toEqual({ kind: 'code', code: 'timed-out' });
      void h.host.call(CONNECT);
      h.expire();
      const later = new AbortController();
      const waiting = h.host.call(read, later.signal);
      later.abort();
      expect(await waiting).toEqual({ kind: 'code', code: 'timed-out' });
      h.children[0]?.exit(null);
      expect(h.children).toHaveLength(1);
      expect(h.children[0]?.posted.filter((message) => 'request' in (message as object))).toHaveLength(2);
    }
  });

  it('a Forget still ends only the reveals and key reads of its account: a posted read of it goes on', async () => {
    const h = harness();
    const listed = h.host.call({ op: 'usernames', account: 'Personal', items: [{ vaultId: 'v1', itemId: 'i1' }] });
    void h.host.call({ op: 'forget', account: 'Personal' });
    expect(h.children[0]?.posted.map((message) => Object.keys(message as object))).toEqual([
      ['id', 'request', 'deadline'],
      ['id', 'request', 'deadline'],
    ]);
    h.children[0]?.answer({ id: 1, reply: { kind: 'code', code: 'timed-out' } });
    expect(await listed).toEqual({ kind: 'code', code: 'timed-out' });
  });
});

describe('a Forget of an account', () => {
  const reveal = (account: string, op: 'reveal-login' | 'reveal-code' = 'reveal-login') =>
    ({ op, account, vaultId: 'v1', itemId: 'i1', origin: 'https://github.com' }) as const;
  const FORGET = { op: 'forget', account: 'Personal' } as const;

  it('first tells MAIN, then answers each of its reveals as cancelled and tells the helper, then posts the Forget', async () => {
    const seen: Array<{ account: string; posted: number }> = [];
    const h = harness({ forgot: (account) => seen.push({ account, posted: h.children[0]?.posted.length ?? 0 }) });
    const login = h.host.call(reveal('Personal'));
    const code = h.host.call(reveal('Personal', 'reveal-code'));
    const other = h.host.call(reveal('Work'));
    const listed = h.host.call({ op: 'vaults', account: 'Personal' });
    const forget = h.host.call(FORGET);
    expect(seen).toEqual([{ account: 'Personal', posted: 4 }]);
    expect(h.children[0]?.posted.slice(4)).toEqual([{ cancel: 1 }, { cancel: 2 }, posted(5, FORGET, 10_000)]);
    expect(await login).toEqual({ kind: 'code', code: 'timed-out' });
    expect(await code).toEqual({ kind: 'code', code: 'timed-out' });
    // What 1Password answers for them later is not passed on; another account's reveal and any other op go on.
    h.children[0]?.answer({ id: 1, reply: { kind: 'login-secret', username: 'octo', password: 'S3CRET' } });
    h.children[0]?.answer({ id: 2, reply: { kind: 'code-secret', code: '482913' } });
    h.children[0]?.answer({ id: 3, reply: { kind: 'code', code: 'not-found' } });
    h.children[0]?.answer({ id: 4, reply: { kind: 'vaults', vaults: [] } });
    h.children[0]?.answer({ id: 5, reply: { kind: 'ok' } });
    expect(await other).toEqual({ kind: 'code', code: 'not-found' });
    expect(await listed).toEqual({ kind: 'vaults', vaults: [] });
    expect(await forget).toEqual({ kind: 'ok' });
  });

  it("ends the account's key read (resolve-key) as it does a reveal", async () => {
    const h = harness();
    const key = h.host.call({
      op: 'resolve-key',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'exa',
      sectionId: null,
      fieldId: 'credential',
    });
    void h.host.call(FORGET);
    expect(h.children[0]?.posted.slice(1)).toEqual([{ cancel: 1 }, posted(2, FORGET, 10_000)]);
    expect(await key).toEqual({ kind: 'code', code: 'timed-out' });
    h.children[0]?.answer({ id: 1, reply: { kind: 'key-secret', value: 'S3CRET-key' } });
  });

  it('answers a reveal still waiting for a retired helper as cancelled, never posted, with no helper started', async () => {
    const seen: string[] = [];
    const h = harness({ forgot: (account) => seen.push(account) });
    void h.host.call(CONNECT);
    h.expire();
    const waiting = h.host.call(reveal('Personal'));
    expect(await h.host.call(FORGET)).toEqual({ kind: 'ok' });
    expect(seen).toEqual(['Personal']);
    expect(await waiting).toEqual({ kind: 'code', code: 'timed-out' });
    h.children[0]?.exit(null);
    expect(h.children).toHaveLength(1);
    expect(h.children[0]?.posted).toEqual([posted(1, CONNECT, 10_000)]);
  });

  it("answers every call of the account still waiting for a retired helper, a Make included, and posts none to the next helper; another account's goes on", async () => {
    const h = harness();
    void h.host.call(CONNECT);
    h.expire();
    const make = {
      op: 'make-login',
      account: 'Personal',
      vaultId: null,
      title: 'github.com',
      username: 'octo',
      url: 'https://github.com',
    } as const;
    const waiting = [
      h.host.call(make),
      h.host.call({ op: 'vaults', account: 'Personal' }),
      h.host.call({ op: 'connect', account: 'Personal' }),
    ];
    const other = h.host.call({ op: 'vaults', account: 'Work' });
    const answers: unknown[] = [];
    for (const call of waiting) void call.then((reply) => answers.push(reply));
    expect(await h.host.call(FORGET)).toEqual({ kind: 'ok' });
    await Promise.resolve();
    expect(answers).toEqual(Array.from(waiting, () => ({ kind: 'code', code: 'timed-out' })));
    h.children[0]?.exit(null);
    expect(h.children).toHaveLength(2);
    expect(h.children[1]?.posted).toEqual([posted(5, { op: 'vaults', account: 'Work' }, 10_000 + HELPER_STUCK_MS)]);
    h.children[1]?.answer({ id: 5, reply: { kind: 'vaults', vaults: [] } });
    expect(await other).toEqual({ kind: 'vaults', vaults: [] });
  });
});

/**
 * Which of `needles` (each a string's char codes) a string in this process's heap holds, after the full collection a
 * heap snapshot starts with. The needles are searched as bytes, so the search makes no string of its own.
 */
async function heapHolds(needles: ReadonlyArray<readonly number[]>): Promise<number[]> {
  const bytes = needles.map((codes) => Buffer.from(codes));
  const longest = Math.max(...bytes.map((one) => one.length));
  const found = new Set<number>();
  let tail = Buffer.alloc(0);
  for await (const chunk of getHeapSnapshot()) {
    const joined = Buffer.concat([tail, chunk as Buffer]);
    bytes.forEach((one, at) => {
      if (joined.includes(one)) found.add(at);
    });
    tail = joined.subarray(Math.max(0, joined.length - longest + 1));
  }
  return [...found].sort((a, b) => a - b);
}

describe('a posted call keeps no copy of what it carries (I1)', () => {
  it("holds a save's typed password only until it is posted, even while the call stays open", async () => {
    const posted: number[] = [];
    const children: Array<{ exit(code: number | null): void; answer(message: unknown): void }> = [];
    const host = createOnePasswordHost({
      spawn(events) {
        children.push({ exit: (code) => events.onExit(code), answer: (message) => events.onMessage(message) });
        // Keeps the id only: a real channel copies the message to the helper and keeps nothing.
        return { postMessage: (message) => posted.push((message as { id: number }).id), kill: () => {} };
      },
      now: () => Date.now(),
      delay(fn, ms) {
        const timer = setTimeout(fn, ms);
        return () => clearTimeout(timer);
      },
      log: () => {},
    });
    const needles: number[][] = [];
    /** A save whose password the test knows only as char codes. */
    const save = (): Promise<unknown> => {
      const password = randomUUID();
      needles.push(Array.from(password, (ch) => ch.charCodeAt(0)));
      return host.call({
        op: 'create-login',
        account: 'Personal',
        vaultId: null,
        title: 'github.com',
        username: 'octo',
        password,
        url: 'https://github.com',
      });
    };
    const control = randomUUID();
    const controlCodes = Array.from(control, (ch) => ch.charCodeAt(0));

    const first = save();
    expect(posted).toEqual([1]);
    expect(await heapHolds([...needles, controlCodes])).toEqual([1]);

    // Retired for silence and not yet gone: a save now is stopped at once, and nothing keeps its password.
    vi.advanceTimersByTime(HELPER_STUCK_MS);
    expect(await first).toEqual({ kind: 'lost' });
    const second = save();
    expect(await second).toEqual({ kind: 'stopped', message: HELPER_STOPPED });
    expect(posted).toEqual([1]);
    expect(await heapHolds([...needles, controlCodes])).toEqual([2]);

    // Once it is gone, a save goes to the fresh helper.
    children[0]?.exit(null);
    const third = save();
    expect(posted).toEqual([1, 2]);
    expect(await heapHolds([...needles, controlCodes])).toEqual([3]);
    children[1]?.answer({ id: 2, reply: { kind: 'created', vaultId: 'v1', itemId: 'i1', vault: 'Personal' } });
    expect(await third).toEqual({ kind: 'created', vaultId: 'v1', itemId: 'i1', vault: 'Personal' });
    expect(control).toHaveLength(36);
    host.dispose();
  });
});
