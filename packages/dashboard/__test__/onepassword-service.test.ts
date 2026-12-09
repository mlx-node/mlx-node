/**
 * The 1Password service (`src/onepassword/service.ts`): detection kept 30 s, the CLI list kept 5 minutes, Connect
 * answering at once and ending from the helper's reply, the 2 minute cap, Cancel, one attempt at a time, Remove with
 * Forget, and the routes' input checks. A fake helper, a fake `op`, a fake clock; no 1Password is reached.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { ApiError } from '../src/api/errors.js';
import type { GitRun } from '../src/chat/work-git.js';
import type { StoredAccount } from '../src/onepassword/accounts.js';
import { CODE_NO_ANSWER } from '../src/onepassword/outcome.js';
import {
  accountParam,
  connectInput,
  NO_ANSWER_IN_TIME,
  OnePasswordService,
  type AccountList,
  type OnePasswordDeps,
} from '../src/onepassword/service.js';
import {
  ONEPASSWORD_IDLE_MS,
  type OnePasswordApp,
  type OnePasswordHelperReply,
  type OnePasswordHelperRequest,
} from '../src/onepassword/types.js';

const READY: OnePasswordApp = { state: 'ready', version: '8.11.4' };

interface Deferred {
  resolve: (reply: OnePasswordHelperReply) => void;
  reject: (error: unknown) => void;
}

/** The account file's rules in memory, so no disk wait sits between a reply and the state. */
class MemoryAccounts implements AccountList {
  kept: StoredAccount[] = [];
  list(): Promise<StoredAccount[]> {
    return Promise.resolve([...this.kept]);
  }
  put(account: StoredAccount): Promise<boolean> {
    const at = this.kept.findIndex((kept) => kept.id === account.id);
    if (at >= 0) this.kept[at] = { ...account, addedAt: this.kept[at]?.addedAt ?? account.addedAt };
    else this.kept.push(account);
    return Promise.resolve(true);
  }
  remove(id: string): Promise<boolean> {
    const before = this.kept.length;
    this.kept = this.kept.filter((account) => account.id !== id);
    return Promise.resolve(this.kept.length !== before);
  }
}

function harness(overrides: Partial<OnePasswordDeps> = {}) {
  const accounts = new MemoryAccounts();
  /** Every call but `status`, which MAIN answers from its own record (`okAt`). */
  const calls: OnePasswordHelperRequest[] = [];
  const open: Deferred[] = [];
  /** MAIN's record for `status`, kept as MAIN keeps it for the Connect replies these tests give. */
  const okAt = new Map<string, number>();
  let statusAsks = 0;
  let switchAsks = 0;
  let switchReply: unknown = { kind: 'switch', app: 'running', sdk: 'off' };
  let app: OnePasswordApp = READY;
  let detections = 0;
  const runs: Array<{ bin: string; args: readonly string[]; env: Readonly<Record<string, string>> }> = [];
  let opOut: GitRun = { ended: 'exit', code: 0, stdout: '[]', stderr: '' };
  const service = new OnePasswordService({
    platform: 'darwin',
    base: { HOME: '/Users/me', PATH: '/usr/bin' },
    home: '/Users/me',
    loginPath: Promise.resolve(null),
    storePath: '/nonexistent/onepassword.json',
    accounts,
    control: (request) => {
      if (request.op === 'switch') {
        switchAsks += 1;
        return Promise.resolve(switchReply);
      }
      if (request.op === 'status') {
        statusAsks += 1;
        return Promise.resolve({ kind: 'status', okAt: okAt.get(request.account) ?? null });
      }
      calls.push(request);
      if (request.op === 'forget') {
        okAt.delete(request.account);
        return Promise.resolve({ kind: 'ok' });
      }
      const noted = (reply: OnePasswordHelperReply): void => {
        if (reply.kind === 'ok') okAt.set(request.account, Date.now());
        else if (reply.kind === 'sdk-error' || (reply.kind === 'code' && reply.code === 'expired')) {
          okAt.delete(request.account);
        }
      };
      return new Promise((resolve, reject) =>
        open.push({
          resolve: (reply) => {
            noted(reply);
            resolve(reply);
          },
          reject,
        }),
      );
    },
    detect: () => {
      detections += 1;
      return Promise.resolve(app);
    },
    find: (name, path) => Promise.resolve(name === 'op' && path === '/usr/bin' ? '/usr/bin/op' : null),
    run: (bin, args, env) => {
      runs.push({ bin, args, env });
      return Promise.resolve(opOut);
    },
    now: () => Date.now(),
    ...overrides,
  });
  return {
    service,
    accounts,
    calls,
    open,
    okAt,
    statusAsks: () => statusAsks,
    switchAsks: () => switchAsks,
    setSwitch: (next: unknown) => {
      switchReply = next;
    },
    runs,
    detections: () => detections,
    setApp: (next: OnePasswordApp) => {
      app = next;
    },
    setOp: (next: GitRun) => {
      opOut = next;
    },
  };
}

beforeEach(() => {
  vi.useFakeTimers({ now: 1_000_000 });
});
afterEach(() => {
  vi.useRealTimers();
});

/** Let the service's promise chains run. */
async function settle(): Promise<void> {
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
  await vi.advanceTimersByTimeAsync(0);
}

describe('state and Check again', () => {
  it('keeps a detection 30 s and looks again on Check', async () => {
    const h = harness();
    expect(await h.service.state()).toMatchObject({ available: true, app: READY, accounts: [], attempt: null });
    await h.service.state();
    expect(h.detections()).toBe(1);
    await vi.advanceTimersByTimeAsync(30_000);
    h.setApp({ state: 'not-found', version: null });
    expect((await h.service.state()).app.state).toBe('not-found');
    expect(h.detections()).toBe(2);
    h.setApp(READY);
    expect((await h.service.check()).app.state).toBe('ready');
    expect(h.detections()).toBe(3);
  });

  it('says Connect is unavailable without the helper, and answers 503 on it', async () => {
    const h = harness({ control: undefined });
    expect((await h.service.state()).available).toBe(false);
    await expect(h.service.connect({ account: 'Personal' })).rejects.toMatchObject({ code: 'E_UNAVAILABLE' });
  });
});

describe('the CLI account list', () => {
  it('runs op once per 5 minutes with the built env, and keeps only address and UUID', async () => {
    const h = harness();
    h.setOp({
      ended: 'exit',
      code: 0,
      stdout: JSON.stringify([
        { url: 'my.1password.com', email: 'x@example.invalid', user_uuid: 'U1', account_uuid: 'A1' },
      ]),
      stderr: '',
    });
    expect(await h.service.cliAccounts()).toEqual({
      installed: true,
      accounts: [{ url: 'my.1password.com', accountUuid: 'A1' }],
    });
    await h.service.cliAccounts();
    expect(h.runs).toHaveLength(1);
    expect(h.runs[0]?.bin).toBe('/usr/bin/op');
    expect(h.runs[0]?.args).toEqual(['account', 'list', '--format', 'json']);
    expect(Object.keys(h.runs[0]?.env ?? {}).sort()).toEqual(['HOME', 'LC_ALL', 'NO_COLOR', 'PATH']);
    await vi.advanceTimersByTimeAsync(5 * 60_000);
    await h.service.cliAccounts();
    expect(h.runs).toHaveLength(2);
  });

  it('is installed with no accounts when op fails, and not installed when there is no op', async () => {
    const h = harness();
    h.setOp({ ended: 'timeout', code: null, stdout: '', stderr: '' });
    expect(await h.service.cliAccounts()).toEqual({ installed: true, accounts: [] });
    const none = harness({ find: () => Promise.resolve(null) });
    expect(await none.service.cliAccounts()).toEqual({ installed: false, accounts: [] });
    expect(none.runs).toEqual([]);
  });

  it('asks op again after Check', async () => {
    const h = harness();
    await h.service.cliAccounts();
    await h.service.check();
    await h.service.cliAccounts();
    expect(h.runs).toHaveLength(2);
  });
});

describe('Connect', () => {
  it('answers at once with the attempt waiting, then saves the account as allowed', async () => {
    const h = harness();
    const first = await h.service.connect({ account: 'Personal' });
    expect(first.attempt).toMatchObject({ account: 'Personal', label: 'Personal', url: null, phase: 'waiting' });
    expect(first.accounts).toEqual([]);
    expect(h.calls).toEqual([{ op: 'connect', account: 'Personal' }]);
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    const after = await h.service.state();
    expect(after.attempt).toMatchObject({ phase: 'allowed', message: null });
    expect(after.accounts).toEqual([{ id: 'Personal', label: 'Personal', url: null, status: 'allowed' }]);
    await vi.advanceTimersByTimeAsync(ONEPASSWORD_IDLE_MS);
    expect((await h.service.state()).accounts[0]?.status).toBe('asks');
  });

  it('labels a picked CLI account by its address and connects with its UUID', async () => {
    const h = harness();
    await h.service.connect({ account: 'A1', url: 'my.1password.com' });
    expect(h.calls).toEqual([{ op: 'connect', account: 'A1' }]);
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    expect((await h.service.state()).accounts).toEqual([
      { id: 'A1', label: 'my.1password.com', url: 'my.1password.com', status: 'allowed' },
    ]);
  });

  it('saves an expired answer as asks on next use', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.resolve({ kind: 'sdk-error', name: 'DesktopSessionExpired', message: 'session expired' });
    await settle();
    const state = await h.service.state();
    expect(state.attempt?.phase).toBe('expired');
    expect(state.accounts).toEqual([{ id: 'Personal', label: 'Personal', url: null, status: 'asks' }]);
  });

  it('shows unknown SDK text as no answer and saves nothing', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.resolve({ kind: 'sdk-error', name: null, message: 'brand new words' });
    await settle();
    const state = await h.service.state();
    expect(state.attempt).toMatchObject({ phase: 'no-answer', message: 'brand new words' });
    expect(state.accounts).toEqual([]);
  });

  it('reads a helper failure or a bad reply as no answer', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.reject(new Error('channel gone'));
    await settle();
    expect((await h.service.state()).attempt).toMatchObject({
      phase: 'no-answer',
      message: 'The 1Password helper did not answer.',
    });
    await h.service.connect({ account: 'Personal' });
    h.open[1]?.resolve({ kind: 'value', value: 'x' } as unknown as OnePasswordHelperReply);
    await settle();
    expect((await h.service.state()).attempt?.phase).toBe('no-answer');
  });

  it('saves an expired code as asks on next use, and shows any other code as no answer with fixed words', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.resolve({ kind: 'code', code: 'expired' });
    await settle();
    expect((await h.service.state()).accounts).toEqual([
      { id: 'Personal', label: 'Personal', url: null, status: 'asks' },
    ]);
    await h.service.connect({ account: 'Work' });
    h.open[1]?.resolve({ kind: 'code', code: 'timed-out' });
    await settle();
    const state = await h.service.state();
    expect(state.attempt).toMatchObject({ account: 'Work', phase: 'no-answer', message: CODE_NO_ANSWER });
    expect(state.accounts.map((account) => account.id)).toEqual(['Personal']);
  });

  it('reads a metadata reply to a Connect as a helper failure', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.resolve({ kind: 'vaults', vaults: [{ id: 'v1', title: 'Personal', personal: true }] });
    await settle();
    const state = await h.service.state();
    expect(state.attempt).toMatchObject({ phase: 'no-answer', message: 'The 1Password helper did not answer.' });
    expect(state.accounts).toEqual([]);
  });

  // Mutation: the save's result is dropped → the attempt reads allowed while no account is kept.
  it('shows a save that fails as no answer in fixed words, never allowed', async () => {
    const full = harness();
    full.accounts.put = () => Promise.resolve(false);
    await full.service.connect({ account: 'Personal' });
    full.open[0]?.resolve({ kind: 'ok' });
    await settle();
    const fullState = await full.service.state();
    expect(fullState.attempt).toMatchObject({
      phase: 'no-answer',
      message: 'Portato keeps up to 10 1Password accounts. Remove one, then press Retry.',
    });
    expect(fullState.accounts).toEqual([]);

    const broken = harness();
    broken.accounts.put = () =>
      Promise.reject(new Error("ENOSPC: no space left on device, open '/Users/me/.mlx-node/chat/onepassword.json'"));
    await broken.service.connect({ account: 'Personal' });
    broken.open[0]?.resolve({ kind: 'code', code: 'expired' });
    await settle();
    const brokenState = await broken.service.state();
    expect(brokenState.attempt).toMatchObject({
      phase: 'no-answer',
      message: 'Portato could not save the account. Press Retry to connect it again.',
    });
    expect(brokenState.accounts).toEqual([]);
  });

  it('ends a wait of 2 minutes as no answer; a late success then adds nothing', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    await vi.advanceTimersByTimeAsync(120_000);
    expect((await h.service.state()).attempt).toMatchObject({ phase: 'no-answer', message: NO_ANSWER_IN_TIME });
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    const state = await h.service.state();
    expect(state.attempt?.phase).toBe('no-answer');
    expect(state.accounts).toEqual([]);
  });

  it('joins a second press for the same account, and refuses another account while one waits', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    expect((await h.service.connect({ account: 'Personal' })).attempt?.phase).toBe('waiting');
    expect(h.calls).toHaveLength(1);
    await expect(h.service.connect({ account: 'Work' })).rejects.toMatchObject({
      code: 'E_CONFLICT',
      reason: 'onepassword-busy',
    });
  });

  it('two Connects at once: the same account joins, another account is busy, and one call goes out', async () => {
    const h = harness();
    const first = h.service.connect({ account: 'Personal' });
    const again = h.service.connect({ account: 'Personal' });
    const other = h.service.connect({ account: 'Work' });
    await expect(other).rejects.toMatchObject({ code: 'E_CONFLICT', reason: 'onepassword-busy' });
    const [a, b] = await Promise.all([first, again]);
    expect(a.attempt).toMatchObject({ account: 'Personal', phase: 'waiting' });
    expect(b.attempt?.seq).toBe(a.attempt?.seq);
    await settle();
    expect(h.calls).toEqual([{ op: 'connect', account: 'Personal' }]);
    expect((await h.service.state()).attempt).toMatchObject({ account: 'Personal', phase: 'waiting' });
  });

  it('starts nothing when the app is not ready', async () => {
    const h = harness();
    h.setApp({ state: 'too-old', version: '7.9.0' });
    const state = await h.service.connect({ account: 'Personal' });
    expect(state.app.state).toBe('too-old');
    expect(state.attempt).toBeNull();
    expect(h.calls).toEqual([]);
  });

  it('looks for the app again after the SDK says it is gone', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    const before = h.detections();
    h.open[0]?.resolve({ kind: 'sdk-error', name: null, message: '1Password desktop application not found' });
    await settle();
    const state = await h.service.state();
    expect(h.detections()).toBe(before + 1);
    expect(state.attempt).toMatchObject({ phase: 'no-answer', message: '1Password desktop application not found' });
  });
});

describe('Cancel and Remove', () => {
  it('Cancel ends the wait here only; the late answer adds no account', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    expect((await h.service.cancel()).attempt?.phase).toBe('cancelled');
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    const state = await h.service.state();
    expect(state.attempt?.phase).toBe('cancelled');
    expect(state.accounts).toEqual([]);
    expect(h.calls).toEqual([{ op: 'connect', account: 'Personal' }]);
  });

  it('a Cancel before the call goes out sends nothing', async () => {
    const h = harness();
    const connecting = h.service.connect({ account: 'Personal' });
    expect((await h.service.cancel()).attempt).toMatchObject({ account: 'Personal', phase: 'cancelled' });
    expect((await connecting).attempt?.phase).toBe('cancelled');
    await settle();
    expect(h.calls).toEqual([]);
  });

  it('Cancel while the answer is being saved returns the saved outcome', async () => {
    const h = harness();
    let release = (): void => {};
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const put = h.accounts.put.bind(h.accounts);
    h.accounts.put = async (account) => {
      await gate;
      return put(account);
    };
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    const cancelling = h.service.cancel();
    await settle();
    release();
    const answered = await cancelling;
    expect(answered.attempt?.phase).toBe('allowed');
    expect(answered.accounts).toEqual([{ id: 'Personal', label: 'Personal', url: null, status: 'allowed' }]);
    await settle();
    expect((await h.service.state()).attempt?.phase).toBe('allowed');
  });

  it('Cancel while a failing save runs returns no answer', async () => {
    const h = harness();
    let fail = (): void => {};
    h.accounts.put = () =>
      new Promise<boolean>((_resolve, reject) => {
        fail = () => reject(new Error('EACCES'));
      });
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    const cancelling = h.service.cancel();
    await settle();
    fail();
    const answered = await cancelling;
    expect(answered.attempt).toMatchObject({
      phase: 'no-answer',
      message: 'Portato could not save the account. Press Retry to connect it again.',
    });
    expect(answered.accounts).toEqual([]);
  });

  it('a cancelled Connect again for a kept account still marks it allowed', async () => {
    const h = harness();
    await h.accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    await h.service.connect({ account: 'Personal' });
    await h.service.cancel();
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    expect((await h.service.state()).accounts[0]?.status).toBe('allowed');
  });

  it('Remove forgets the account, tells the helper, and ends its Connect', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    await h.service.connect({ account: 'Personal' });
    const removed = await h.service.remove('Personal');
    expect(removed.accounts).toEqual([]);
    expect(removed.attempt).toBeNull();
    expect(h.calls.at(-1)).toEqual({ op: 'forget', account: 'Personal' });
    h.open[1]?.resolve({ kind: 'ok' });
    await settle();
    expect((await h.service.state()).accounts).toEqual([]);
    await expect(h.service.remove('Personal')).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
  });

  // Mutation: Remove ends the Connect only after its write → the answer's save runs after the remove and brings the
  // account back.
  it("a Connect's answer while Remove writes the account file saves nothing: the account stays removed", async () => {
    const h = harness();
    await h.accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    // One change after another, as the account file runs them; Remove's write waits on `gate`.
    let chain: Promise<unknown> = Promise.resolve();
    let release = (): void => {};
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const put = h.accounts.put.bind(h.accounts);
    const remove = h.accounts.remove.bind(h.accounts);
    const after = <T>(run: () => Promise<T>): Promise<T> => {
      const next = chain.then(run);
      chain = next.catch(() => {});
      return next;
    };
    h.accounts.put = (account) => after(() => put(account));
    h.accounts.remove = (id) =>
      after(async () => {
        await gate;
        return remove(id);
      });
    await h.service.connect({ account: 'Personal' });
    const removing = h.service.remove('Personal');
    await settle();
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    release();
    expect((await removing).accounts).toEqual([]);
    await settle();
    expect([h.accounts.kept, (await h.service.state()).accounts]).toEqual([[], []]);
  });
});

describe("the account's status, as MAIN keeps it", () => {
  it('says asks on next use once MAIN has no answer from the helper running now, as after a restart', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    expect((await h.service.state()).accounts[0]?.status).toBe('allowed');
    h.okAt.delete('Personal');
    expect((await h.service.state()).accounts[0]?.status).toBe('asks');
  });

  it('stays allowed past 10 minutes from Connect while 1Password keeps answering other calls', async () => {
    const h = harness();
    await h.service.connect({ account: 'Personal' });
    h.open[0]?.resolve({ kind: 'ok' });
    await settle();
    await vi.advanceTimersByTimeAsync(9 * 60_000);
    h.okAt.set('Personal', Date.now());
    await vi.advanceTimersByTimeAsync(3 * 60_000);
    expect((await h.service.state()).accounts[0]?.status).toBe('allowed');
    await vi.advanceTimersByTimeAsync(ONEPASSWORD_IDLE_MS);
    expect((await h.service.state()).accounts[0]?.status).toBe('asks');
  });

  it('asks MAIN once per kept account and reads a failed or unknown answer as asks on next use', async () => {
    const h = harness();
    await h.accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    await h.accounts.put({ id: 'Work', label: 'Work', url: null, addedAt: 1 });
    h.okAt.set('Personal', Date.now());
    expect((await h.service.state()).accounts.map((account) => account.status)).toEqual(['allowed', 'asks']);
    expect(h.statusAsks()).toBe(2);
    expect(h.calls).toEqual([]);
    const odd = harness({
      control: (request) =>
        request.op === 'status' && request.account === 'Personal'
          ? Promise.reject(new Error('channel gone'))
          : Promise.resolve({ kind: 'ok' }),
    });
    await odd.accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    await odd.accounts.put({ id: 'Work', label: 'Work', url: null, addedAt: 1 });
    expect((await odd.service.state()).accounts.map((account) => account.status)).toEqual(['asks', 'asks']);
  });
});

describe('the SDK switch, as MAIN reads it', () => {
  it('asks MAIN on every read, with no account, and passes its answer through', async () => {
    const h = harness();
    expect(await h.service.readSwitch()).toEqual({ app: 'running', sdk: 'off' });
    h.setSwitch({ kind: 'switch', app: 'running', sdk: 'on' });
    expect(await h.service.readSwitch()).toEqual({ app: 'running', sdk: 'on' });
    h.setSwitch({ kind: 'switch', app: 'closed', sdk: 'unknown' });
    expect(await h.service.readSwitch()).toEqual({ app: 'closed', sdk: 'unknown' });
    expect(h.switchAsks()).toBe(3);
    expect(h.calls).toEqual([]);
    expect(h.detections()).toBe(0);
  });

  it('reads a stopped helper, a bad shape, a failed call or no MAIN as unknown', async () => {
    const unknown = { app: 'unknown', sdk: 'unknown' };
    const h = harness();
    for (const reply of [
      { kind: 'stopped', message: 'The 1Password helper stopped.' },
      { kind: 'code', code: 'failed' },
      { kind: 'switch', app: 'running', sdk: 'maybe' },
      { kind: 'switch', app: 'open', sdk: 'on' },
      { kind: 'switch', app: 'running', sdk: 'on', extra: 1 },
      { kind: 'status', okAt: 1 },
      null,
    ]) {
      h.setSwitch(reply);
      expect(await h.service.readSwitch()).toEqual(unknown);
    }
    const failing = harness({ control: () => Promise.reject(new Error('channel gone')) });
    expect(await failing.service.readSwitch()).toEqual(unknown);
    expect(await harness({ control: undefined }).service.readSwitch()).toEqual(unknown);
  });
});

describe('route input', () => {
  it('takes {account} or {account, url} and nothing else', () => {
    expect(connectInput({ account: 'Personal' })).toEqual({ account: 'Personal' });
    expect(connectInput({ account: 'A1', url: 'my.1password.com' })).toEqual({
      account: 'A1',
      url: 'my.1password.com',
    });
    for (const body of [
      null,
      [],
      {},
      { account: '' },
      { account: ' x' },
      { account: 'x', url: 'https://x' },
      { account: 'x', extra: 1 },
    ]) {
      expect(() => connectInput(body)).toThrow(ApiError);
    }
  });

  it('reads an account path segment', () => {
    expect(accountParam('My Team')).toBe('My Team');
    expect(() => accountParam(undefined)).toThrow(ApiError);
    expect(() => accountParam('a\nb')).toThrow(ApiError);
  });
});
