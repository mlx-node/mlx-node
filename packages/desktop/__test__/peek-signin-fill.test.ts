/**
 * The fill half of MAIN's Peek sign-in coordinator (`src/main/peek-signin.ts`), over the real 1Password helper
 * (`src/onepassword/helper.ts`) and a fake SDK, with fake frames and guests and fake timers: every refusal, the value
 * held only between the helper's reply and `frame.send`, late replies dropped unread, the one-time code grant, Clear,
 * the targets an agent picks from, and the verdict on a submitted fill. Then the seam: the real helper behind the real host, the real coordinator, and
 * the fill the frame got read by the real `frame.cts`. The real `@1password/sdk` is never loaded here.
 */

import { randomUUID } from 'node:crypto';
import { getHeapSnapshot } from 'node:v8';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { codeForm } from '../../dashboard/ui/src/lib/peek-signin-view.js';
import * as PageTypes from '../../dashboard/ui/src/lib/peek-types.js';
import { createOnePasswordHost, HELPER_OP_MS } from '../src/main/onepassword-host.js';
import {
  createPeekSignin,
  type FrameHandle,
  type GuestHandle,
  PEEK_LOG,
  type PeekSignin,
  PUSH_DEBOUNCE_MS,
} from '../src/main/peek-signin.js';
import { SETTLE_MS, VERDICT_WINDOW_MS } from '../src/main/signin-verdict.js';
import { createOnePasswordHelper, type HelperClient, type HelperSdk, helperPort } from '../src/onepassword/helper.js';
import {
  CODE_GRANT_MS,
  FILL_WAIT_MS,
  type FilledPart,
  FRAME_ANSWER_MS,
  FRAME_CLEAR_CHANNEL,
  FRAME_FILL_CHANNEL,
  type FrameField,
  type FrameFill,
  type FrameForms,
  isPeekCode,
  PEEK_TITLE_MAX,
  type PeekCode,
  type PeekFlow,
  type PeekOwner,
  type PeekReply,
  type PeekRequest,
  type PeekSnapshot,
  readFrameFilled,
  readPeekRequest,
  readPeekSnapshot,
} from '../src/onepassword/peek-protocol.js';
import type { HelperRequest } from '../src/onepassword/protocol.js';
import type { FieldInfo } from '../src/preload/frame.cjs';
import { loadFramePreload } from './frame-preload-load.js';

const PASSWORD = 'S3CRET-pw-41d9';
const CODE = 'S3CRET-918273';

class DesktopSessionExpiredError extends Error {}
class RateLimitExceededError extends Error {}
class AuthExpiredError extends Error {}
class FakeAuth {
  constructor(readonly accountName: string) {}
}

interface FakeItem {
  id: string;
  title: string;
  category: string;
  websites: Array<{ url: string; label: string; autofillBehavior: string }>;
  fields: Array<{ id: string; title: string; fieldType: string; value: string; details?: unknown }>;
}

const site = (url: string, autofillBehavior = 'AnywhereOnWebsite') => ({ url, label: 'website', autofillBehavior });

function itemsFixture(): FakeItem[] {
  const password = { id: 'password', title: 'password', fieldType: 'Concealed', value: PASSWORD };
  return [
    {
      id: 'github',
      title: 'GitHub',
      category: 'Login',
      websites: [site('https://github.com')],
      fields: [
        { id: 'username', title: 'username', fieldType: 'Text', value: 'octo' },
        password,
        {
          id: 'otp',
          title: 'one-time password',
          fieldType: 'Totp',
          value: 'S3CRET-uri',
          details: { type: 'Otp', content: { code: CODE } },
        },
      ],
    },
    {
      id: 'gitlab',
      title: 'GitHub too',
      category: 'Login',
      websites: [site('https://github.com')],
      fields: [
        password,
        {
          id: 'otp',
          title: 'otp',
          fieldType: 'Totp',
          value: 'S3CRET-uri',
          details: { type: 'Otp', content: { code: CODE } },
        },
      ],
    },
    {
      id: 'linear',
      title: 'Linear',
      category: 'Login',
      websites: [site('https://linear.app', 'ExactDomain')],
      fields: [password],
    },
    {
      id: 'local',
      title: 'Local',
      category: 'Login',
      websites: [site('http://localhost:3000', 'ExactDomain'), site('http://localhost:4000', 'ExactDomain')],
      fields: [
        password,
        {
          id: 'otp',
          title: 'otp',
          fieldType: 'Totp',
          value: 'S3CRET-uri',
          details: { type: 'Otp', content: { code: CODE } },
        },
      ],
    },
    { id: 'nopass', title: 'No password', category: 'Login', websites: [site('https://github.com')], fields: [] },
    { id: 'card', title: 'Card', category: 'CreditCard', websites: [site('https://github.com')], fields: [password] },
  ];
}

/** A fake SDK whose calls answer at once, or wait while `hold()` is on until `release()`. */
function fakeSdk() {
  const calls: string[] = [];
  const waiting: Array<() => void> = [];
  const failures = new Map<string, unknown>();
  let holding = false;
  const answer = <T>(name: string, value: () => T): Promise<T> => {
    calls.push(name);
    return new Promise<T>((resolve, reject) => {
      const go = (): void => {
        if (failures.has(name)) {
          reject(failures.get(name));
          failures.delete(name);
          return;
        }
        try {
          resolve(value());
        } catch (error) {
          reject(error);
        }
      };
      if (holding) waiting.push(go);
      else go();
    });
  };
  const items = itemsFixture();
  /** An item as `items.get` and `items.getAll` answer it: every field with its value. */
  const whole = (item: (typeof items)[number], vaultId: string) => ({
    ...structuredClone(item),
    vaultId,
    sections: [],
    notes: 'S3CRET-notes',
    tags: [],
    version: 1,
    files: [],
  });
  const client: HelperClient = {
    vaults: { list: () => answer('vaults.list', () => [{ id: 'v1', title: 'Personal', vaultType: 'personal' }]) },
    items: {
      list: (vaultId) =>
        answer(`items.list ${vaultId}`, () =>
          items.map(({ fields: _fields, ...overview }) => ({ ...overview, vaultId })),
        ),
      get: (vaultId, itemId) =>
        answer(`items.get ${itemId}`, () => {
          const item = items.find((one) => one.id === itemId);
          if (item === undefined || vaultId !== 'v1') throw new Error('not found');
          return whole(item, vaultId);
        }),
      getAll: (vaultId, itemIds) =>
        answer(`items.getAll ${vaultId}`, () => ({
          individualResponses: itemIds.map((itemId) => {
            const item = items.find((one) => one.id === itemId);
            if (item === undefined || vaultId !== 'v1') return { error: { type: 'itemNotFound' } };
            return { content: whole(item, vaultId) };
          }),
        })),
      create: () => Promise.reject(new Error('no create here')),
      put: () => Promise.reject(new Error('no put here')),
    },
  };
  const sdk: HelperSdk<FakeAuth> = {
    createClient: () => answer('createClient', () => client),
    DesktopAuth: FakeAuth,
    DesktopSessionExpiredError,
    RateLimitExceededError,
    AuthExpiredError,
    Secrets: {
      generatePassword: () => {
        throw new Error('no password here');
      },
    },
  };
  const helper = createOnePasswordHelper({
    loadSdk: () => Promise.resolve(sdk),
    integrationVersion: '0.0.0',
    now: () => Date.now(),
  });
  return {
    helper,
    /** The SDK reads of an item so far. */
    reads: () => calls.filter((name) => name.startsWith('items.get')).length,
    hold(): void {
      holding = true;
    },
    release(): void {
      holding = false;
      for (const go of waiting.splice(0)) go();
    },
    fail(name: string, error: unknown): void {
      failures.set(name, error);
    },
  };
}

interface FakeFrame extends FrameHandle {
  at: string | null;
  sent: Array<{ channel: string; payload: unknown }>;
}

function fakeFrame(key: string, at: string | null, top = true): FakeFrame {
  const frame: FakeFrame = {
    key,
    top,
    at,
    sent: [],
    origin: () => frame.at,
    send(channel, payload): boolean {
      if (frame.at === null) return false;
      frame.sent.push({ channel, payload: structuredClone(payload) });
      return true;
    },
  };
  return frame;
}

interface FakeGuest extends GuestHandle {
  main: string | null;
  path: string | null;
  live: boolean;
  name: string;
}

function fakeGuest(id: number, main: string | null = 'https://github.com'): FakeGuest {
  const guest: FakeGuest = {
    id,
    main,
    path: main === null ? null : `${main}/login`,
    live: true,
    name: 'Sign in to GitHub',
    title: () => guest.name,
    mainOrigin: () => guest.main,
    mainPath: () => guest.path,
    alive: () => guest.live,
  };
  return guest;
}

const LOGIN: FrameForms = { v: 1, login: true, code: false, signup: false, signupGet: false, codeLength: null };
const SIGNUP: FrameForms = { v: 1, login: false, code: false, signup: true, signupGet: false, codeLength: null };
const CODE_FORM: FrameForms = { v: 1, login: false, code: true, signup: false, signupGet: false, codeLength: 6 };
const NONE_FORMS: FrameForms = { v: 1, login: false, code: false, signup: false, signupGet: false, codeLength: null };

type FillRequest = Extract<PeekRequest, { op: 'fill' }>;

function fillRequest(over: Partial<FillRequest> = {}): FillRequest {
  return {
    op: 'fill',
    guest: 7,
    frame: 'f1',
    origin: 'https://github.com',
    account: 'Personal',
    vaultId: 'v1',
    itemId: 'github',
    title: 'GitHub',
    step: 'login',
    owner: 'person',
    until: Date.now() + CODE_GRANT_MS,
    ...over,
  };
}

const codeRequest = (over: Partial<FillRequest> = {}): FillRequest =>
  fillRequest({ frame: 'c1', step: 'code', ...over });

const ALLOWED_LOG_LINES: readonly string[] = Object.values(PEEK_LOG);

let made: Array<{ signin: PeekSignin; logs: string[] }> = [];

function setup(helper?: (request: HelperRequest, cancel?: AbortSignal) => Promise<unknown>) {
  const f = fakeSdk();
  const pushed: PeekSnapshot[] = [];
  const logs: string[] = [];
  const asked: HelperRequest[] = [];
  const opened: string[] = [];
  const signin = createPeekSignin({
    helper: (request, cancel) => {
      asked.push(request);
      return helper?.(request, cancel) ?? f.helper.handle(request, Date.now() + HELPER_OP_MS, cancel);
    },
    now: () => Date.now(),
    delay: (fn, ms) => {
      const timer = setTimeout(fn, ms);
      return () => clearTimeout(timer);
    },
    push: (snapshot) => {
      pushed.push(structuredClone(snapshot));
    },
    pushField: () => {},
    log: (line) => {
      logs.push(line);
    },
    openApp: () => {
      opened.push('1Password');
    },
  });
  made.push({ signin, logs });
  const guest = fakeGuest(7);
  const frame = fakeFrame('f1', 'https://github.com');
  signin.report(guest, frame, LOGIN);
  return { f, signin, pushed, logs, asked, guest, frame, opened };
}

type Setup = ReturnType<typeof setup>;

/** Lets every promise that can settle without a timer settle. */
async function settle(): Promise<void> {
  for (let i = 0; i < 100; i += 1) await Promise.resolve();
}

function fillsOf(frame: FakeFrame): FrameFill[] {
  return frame.sent.filter((one) => one.channel === FRAME_FILL_CHANNEL).map((one) => one.payload as FrameFill);
}

/** The frame says it filled what its last fill asked for. */
function frameFilled(s: Setup, frame: FakeFrame, filled: FilledPart[], guest = 7): void {
  const fill = fillsOf(frame).at(-1);
  if (fill === undefined) throw new Error('the frame got no fill');
  s.signin.frameAnswer(guest, frame.key, { fillId: fill.fillId, filled });
}

/** A whole login fill of `github` into frame f1 of guest 7. */
async function loginFill(s: Setup, over: Partial<FillRequest> = {}): Promise<PeekReply> {
  const reply = s.signin.call(fillRequest(over));
  await settle();
  frameFilled(s, s.frame, ['username', 'password']);
  return reply;
}

function flowOf(s: Setup): PeekFlow | null {
  return s.signin.snapshot(7)?.flow ?? null;
}

function grantOf(s: Setup) {
  return s.signin
    .call({ op: 'targets' })
    .then((reply) => (reply.kind === 'targets' ? (reply.targets.find((one) => one.guest === 7)?.grant ?? null) : null));
}

beforeEach(() => {
  vi.useFakeTimers();
  made = [];
});

afterEach(() => {
  // I1 and I10: no value is held once a call settled, and every line logged is a fixed one.
  for (const { signin, logs } of made) {
    expect(signin.heldValues()).toBe(0);
    for (const line of logs) expect(ALLOWED_LOG_LINES).toContain(line);
  }
  vi.useRealTimers();
});

describe('a login fill', () => {
  it('sends the username and password to the one frame the approval showed, once, and leaves a grant', async () => {
    const s = setup();
    const request = fillRequest();
    const reply = s.signin.call(request);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.pushed.at(-1)?.flow).toEqual({ phase: 'waiting', title: 'GitHub', host: 'github.com', step: 'login' });
    await settle();
    expect(s.asked).toEqual([
      { op: 'reveal-login', account: 'Personal', vaultId: 'v1', itemId: 'github', origin: 'https://github.com' },
    ]);
    expect(s.frame.sent).toEqual([
      {
        channel: FRAME_FILL_CHANNEL,
        payload: {
          fillId: 'p1',
          origin: 'https://github.com',
          target: 'login',
          username: 'octo',
          password: PASSWORD,
          code: null,
          until: Date.now() + FRAME_ANSWER_MS,
        },
      },
    ]);
    expect(s.signin.heldValues()).toBe(0);
    // The grant ends with the approval's 2 minutes, not 2 minutes after the fill.
    const { until } = request;
    frameFilled(s, s.frame, ['username', 'password']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['username', 'password'] });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.pushed.at(-1)?.flow).toEqual({ phase: 'filled', title: 'GitHub', host: 'github.com', until });
    expect(await grantOf(s)).toEqual({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      title: 'GitHub',
      site: 'github.com',
      until,
      codeDone: false,
      owner: 'person',
    });
    expect(s.logs).toEqual([]);
  });

  it('fills a sign-up form too, and a login with no username', async () => {
    const s = setup();
    s.signin.report(s.guest, s.frame, SIGNUP);
    const reply = s.signin.call(fillRequest({ itemId: 'gitlab' }));
    await settle();
    expect(fillsOf(s.frame)).toMatchObject([{ username: null, password: PASSWORD }]);
    frameFilled(s, s.frame, ['password']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['password'] });
  });

  it('refuses, asking 1Password nothing and sending nothing, when the page or the frame is not the one approved', async () => {
    const cases: Array<[string, (s: Setup) => FillRequest, PeekCode]> = [
      ['an unknown page', () => fillRequest({ guest: 8 }), 'no-guest'],
      [
        'a page that is gone',
        (s) => {
          s.guest.live = false;
          return fillRequest();
        },
        'no-guest',
      ],
      ['an origin no login may fill', () => fillRequest({ origin: 'http://github.com' }), 'not-https'],
      ['the opaque origin', () => fillRequest({ origin: 'null' }), 'not-https'],
      ['an unknown frame', () => fillRequest({ frame: 'f9' }), 'no-frame'],
      [
        'a frame that is gone',
        (s) => {
          s.frame.at = null;
          return fillRequest();
        },
        'no-frame',
      ],
      ['another origin than the frame', () => fillRequest({ origin: 'https://gist.github.com' }), 'frame-moved'],
      [
        'a frame that moved since it reported',
        (s) => {
          s.frame.at = 'https://gist.github.com';
          return fillRequest({ origin: 'https://gist.github.com' });
        },
        'frame-moved',
      ],
      [
        'a frame with no login form',
        (s) => {
          s.signin.report(s.guest, s.frame, CODE_FORM);
          return fillRequest();
        },
        'no-form',
      ],
    ];
    for (const [name, request, code] of cases) {
      const s = setup();
      expect(await s.signin.call(request(s)), name).toEqual({ kind: 'refused', code });
      expect(s.asked, name).toEqual([]);
      expect(s.frame.sent, name).toEqual([]);
      expect(flowOf(s), name).toBeNull();
    }
  });

  it('takes one fill per page at a time', async () => {
    const s = setup();
    s.f.hold();
    const first = s.signin.call(fillRequest());
    await settle();
    expect(await s.signin.call(fillRequest())).toEqual({ kind: 'refused', code: 'busy' });
    expect(s.asked).toHaveLength(1);
    s.f.release();
    await settle();
    frameFilled(s, s.frame, ['username', 'password']);
    expect((await first).kind).toBe('filled');
    expect(fillsOf(s.frame)).toHaveLength(1);
  });

  it("answers 1Password's code, with no value anywhere, and shows it", async () => {
    const cases: Array<[Partial<FillRequest>, PeekCode]> = [
      [{ itemId: 'linear' }, 'not-for-site'],
      [{ itemId: 'nopass' }, 'no-field'],
      [{ itemId: 'card' }, 'not-allowed'],
      [{ itemId: 'gone' }, 'not-found'],
    ];
    for (const [over, code] of cases) {
      const s = setup();
      const reply = await s.signin.call(fillRequest(over));
      expect(reply).toEqual({ kind: 'refused', code });
      expect(s.frame.sent).toEqual([]);
      expect(flowOf(s)).toEqual({ phase: 'refused', title: 'GitHub', host: 'github.com', code });
      expect(await grantOf(s)).toBeNull();
    }
    const s = setup();
    s.f.fail('items.get github', new Error('IPC operation failed: -3 secret-ish'));
    const reply = await s.signin.call(fillRequest());
    expect(reply).toEqual({ kind: 'refused', code: 'link-off' });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(JSON.stringify([reply, s.pushed])).not.toContain('secret-ish');
  });

  it('answers failed for a reply it cannot read, a stopped helper, or a helper that threw', async () => {
    const replies: unknown[] = [
      { kind: 'stopped', message: 'The 1Password helper stopped.' },
      { kind: 'code-secret', code: CODE },
      { kind: 'login-secret', username: 'octo', password: '' },
      { kind: 'login-secret', username: 7, password: PASSWORD },
      { kind: 'login-secret', username: null, password: PASSWORD, extra: 1 },
      { kind: 'code', code: 'nope' },
      { kind: 'ok' },
      null,
      PASSWORD,
    ];
    for (const answer of replies) {
      const s = setup(() => Promise.resolve(answer));
      expect(await s.signin.call(fillRequest()), JSON.stringify(answer)).toEqual({ kind: 'refused', code: 'failed' });
      expect(s.frame.sent).toEqual([]);
    }
    const thrown = setup(() => Promise.reject(new Error(PASSWORD)));
    expect(await thrown.signin.call(fillRequest())).toEqual({ kind: 'refused', code: 'failed' });
    const sync = setup(() => {
      throw new Error(PASSWORD);
    });
    expect(await sync.signin.call(fillRequest())).toEqual({ kind: 'refused', code: 'failed' });
  });
});

describe('a reply that comes late never fills (I8)', () => {
  const cases: Array<[string, (s: Setup) => void, PeekCode]> = [
    ['timed out', () => vi.advanceTimersByTime(FILL_WAIT_MS), 'timed-out'],
    ['cancelled', (s) => void s.signin.call({ op: 'cancel', guest: 7 }), 'cancelled'],
    ['the page gone', (s) => s.signin.gone(7), 'no-guest'],
    ['the page navigated', (s) => s.signin.navigated(7), 'frame-moved'],
    ['its account removed', (s) => s.signin.forgot('Personal'), 'cancelled'],
  ];

  it.each(cases)('%s: the reply is dropped unread and the frame gets nothing', async (_name, end, code) => {
    const s = setup();
    s.f.hold();
    const reply = s.signin.call(fillRequest());
    await settle();
    end(s);
    expect(await reply).toEqual({ kind: 'refused', code });
    s.f.release();
    await settle();
    expect(s.frame.sent).toEqual([]);
    expect(s.logs).toEqual([PEEK_LOG.lateAnswer]);
    expect(s.signin.heldValues()).toBe(0);
  });

  it.each(cases)('%s: the reveal is cancelled, so 1Password reads nothing it has not read yet', async (_name, end) => {
    const signals: AbortSignal[] = [];
    const s = setup((_request, cancel) => {
      if (cancel !== undefined) signals.push(cancel);
      return new Promise(() => {});
    });
    void s.signin.call(fillRequest());
    await settle();
    expect(signals.map((signal) => signal.aborted)).toEqual([false]);
    end(s);
    await settle();
    expect(signals.map((signal) => signal.aborted)).toEqual([true]);
  });

  it("is not cancelled by another owner's cancel-fill, and the cancel after a reply that reached the frame stops nothing", async () => {
    const signals: AbortSignal[] = [];
    const s = setup((request, cancel) => {
      if (cancel !== undefined) signals.push(cancel);
      return s.f.helper.handle(request, Date.now() + HELPER_OP_MS);
    });
    s.f.hold();
    const reply = s.signin.call(fillRequest());
    await settle();
    await s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'agent:s9' });
    expect(signals.map((signal) => signal.aborted)).toEqual([false]);
    s.f.release();
    await settle();
    frameFilled(s, s.frame, ['username', 'password']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['username', 'password'] });
    expect(fillsOf(s.frame)).toHaveLength(1);
  });

  it('waits the whole FILL_WAIT_MS, not less', async () => {
    const s = setup();
    s.f.hold();
    let answered = false;
    void s.signin.call(fillRequest()).then(() => {
      answered = true;
    });
    await settle();
    vi.advanceTimersByTime(FILL_WAIT_MS - 1);
    await settle();
    expect(answered).toBe(false);
    vi.advanceTimersByTime(1);
    await settle();
    expect(answered).toBe(true);
  });

  it('a reply that comes FILL_WAIT_MS after the ask by the clock, before the timer ran, is dropped unread', async () => {
    for (const [late, code] of [
      [FILL_WAIT_MS - 1, null],
      [FILL_WAIT_MS, 'timed-out'],
    ] as const) {
      const s = setup();
      s.f.hold();
      const reply = s.signin.call(fillRequest());
      await settle();
      vi.setSystemTime(Date.now() + late);
      s.f.release();
      await settle();
      if (code === null) {
        frameFilled(s, s.frame, ['username', 'password']);
        expect(await reply).toEqual({ kind: 'filled', filled: ['username', 'password'] });
        continue;
      }
      expect(s.frame.sent).toEqual([]);
      expect(await reply).toEqual({ kind: 'refused', code });
      expect(flowOf(s)).toEqual({ phase: 'refused', title: 'GitHub', host: 'github.com', code });
      expect(await grantOf(s)).toBeNull();
      expect(s.signin.heldValues()).toBe(0);
    }
  });

  it('shows a cancelled fill as no flow, and a timed-out one as refused', async () => {
    const s = setup();
    s.f.hold();
    const cancelled = s.signin.call(fillRequest());
    await settle();
    expect(await s.signin.call({ op: 'cancel', guest: 7 })).toEqual({ kind: 'ok' });
    await cancelled;
    expect(flowOf(s)).toBeNull();
    const timed = s.signin.call(fillRequest());
    await settle();
    vi.advanceTimersByTime(FILL_WAIT_MS);
    await timed;
    expect(flowOf(s)).toEqual({ phase: 'refused', title: 'GitHub', host: 'github.com', code: 'timed-out' });
    s.f.release();
    await settle();
  });

  it("cancel-fill ends only the fill its owner asked for: an agent's call that went cannot end the person's", async () => {
    const s = setup();
    s.f.hold();
    const person = s.signin.call(fillRequest());
    await settle();
    expect(await s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'agent:session-1' })).toEqual({ kind: 'ok' });
    expect(flowOf(s)).toMatchObject({ phase: 'waiting' });
    expect(await s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'person' })).toEqual({ kind: 'ok' });
    expect(await person).toEqual({ kind: 'refused', code: 'cancelled' });

    const agent = s.signin.call(fillRequest({ owner: 'agent:session-1' }));
    await settle();
    expect(await s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'agent:session-2' })).toEqual({ kind: 'ok' });
    expect(flowOf(s)).toMatchObject({ phase: 'waiting' });
    expect(await s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'agent:session-1' })).toEqual({ kind: 'ok' });
    expect(await agent).toEqual({ kind: 'refused', code: 'cancelled' });
    expect(flowOf(s)).toBeNull();
    s.f.release();
    await settle();
    expect(s.frame.sent).toEqual([]);
    expect(s.logs).toEqual([PEEK_LOG.lateAnswer, PEEK_LOG.lateAnswer]);
    expect(s.signin.heldValues()).toBe(0);
    expect(await s.signin.call({ op: 'cancel-fill', guest: 99, owner: 'person' })).toEqual({ kind: 'ok' });
  });

  it("a Remove of another account ends nothing; of its account, drops the code's grant at once, before any answer", async () => {
    const s = setup();
    s.f.hold();
    const reply = s.signin.call(fillRequest());
    await settle();
    s.signin.forgot('Work');
    s.f.release();
    await settle();
    frameFilled(s, s.frame, ['username', 'password']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['username', 'password'] });
    s.signin.forgot('Work');
    expect(await grantOf(s)).toMatchObject({ account: 'Personal', itemId: 'github' });
    expect(flowOf(s)).toMatchObject({ phase: 'filled' });
    s.signin.forgot('Personal');
    const targets = s.signin.call({ op: 'targets' });
    expect(flowOf(s)).toBeNull();
    expect(await targets).toEqual({ kind: 'targets', targets: [expect.objectContaining({ guest: 7, grant: null })] });
    s.signin.report(s.guest, fakeFrame('c1', 'https://github.com'), CODE_FORM);
    expect(await s.signin.call(codeRequest())).toEqual({ kind: 'refused', code: 'no-grant' });
    expect(s.asked.map((one) => one.op)).toEqual(['reveal-login']);
  });

  // Mutations: `drop-grant` drops nothing, or any owner's grant → the agent's code fills after its turn ended, or
  // another session's end takes this one's grant.
  it("drop-grant drops only its owner's code grant: the code is refused after it, as after a Remove", async () => {
    const s = setup();
    const owner = 'agent:session-1';
    expect(await loginFill(s, { owner })).toEqual({ kind: 'filled', filled: ['username', 'password'] });
    for (const other of ['person', 'agent:session-2'] as const) {
      expect(await s.signin.call({ op: 'drop-grant', owner: other })).toEqual({ kind: 'ok' });
    }
    expect(await grantOf(s)).toMatchObject({ owner, codeDone: false });
    expect(flowOf(s)).toMatchObject({ phase: 'filled' });
    expect(await s.signin.call({ op: 'drop-grant', owner })).toEqual({ kind: 'ok' });
    expect(await grantOf(s)).toBeNull();
    expect(flowOf(s)).toBeNull();
    s.signin.report(s.guest, fakeFrame('c1', 'https://github.com'), CODE_FORM);
    expect(await s.signin.call(codeRequest({ owner }))).toEqual({ kind: 'refused', code: 'no-grant' });
    expect(s.asked.map((one) => one.op)).toEqual(['reveal-login']);
  });

  it('cancel and clear of a page with no fill are answered ok', async () => {
    const s = setup();
    expect(await s.signin.call({ op: 'cancel', guest: 7 })).toEqual({ kind: 'ok' });
    expect(await s.signin.call({ op: 'cancel', guest: 99 })).toEqual({ kind: 'ok' });
    expect(await s.signin.call({ op: 'clear', guest: 99 })).toEqual({ kind: 'ok' });
  });
});

describe("the approval's 2 minutes", () => {
  // Mutation: the reveal waits FILL_WAIT_MS from the fill, not to the fill's `until` → 1Password's answer after
  // `until` goes to the frame.
  it("lets the password out only before the approval's end, though the fill came later than the approval", async () => {
    const s = setup();
    s.f.hold();
    const reply = s.signin.call(fillRequest({ until: Date.now() + 30_000 }));
    await settle();
    vi.advanceTimersByTime(30_000);
    expect(await reply).toEqual({ kind: 'refused', code: 'timed-out' });
    s.f.release();
    await settle();
    expect(s.frame.sent).toEqual([]);
    expect(await grantOf(s)).toBeNull();
  });

  // Mutation: the grant runs CODE_GRANT_MS from the fill's end → it ends 2 minutes after the fill, not at `until`.
  it("ends the code's grant at the approval's end, not 2 minutes after the fill", async () => {
    const s = setup();
    const until = Date.now() + 60_000;
    s.f.hold();
    const reply = s.signin.call(fillRequest({ until }));
    await settle();
    vi.advanceTimersByTime(50_000);
    s.f.release();
    await settle();
    frameFilled(s, s.frame, ['username', 'password']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['username', 'password'] });
    expect(await grantOf(s)).toMatchObject({ until });
    vi.advanceTimersByTime(10_000);
    expect(await grantOf(s)).toBeNull();
  });

  // Mutation: MAIN takes the end as sent → a grant past its own 2 minutes, or a fill sent with an end gone by.
  it("takes an end at most CODE_GRANT_MS from MAIN's now, and refuses one gone by, asking 1Password nothing", async () => {
    const s = setup();
    const at = Date.now();
    expect(await loginFill(s, { until: at + 10 * 60_000 })).toEqual({
      kind: 'filled',
      filled: ['username', 'password'],
    });
    expect(await grantOf(s)).toMatchObject({ until: at + CODE_GRANT_MS });
    const asked = s.asked.length;
    expect(await s.signin.call(fillRequest({ until: Date.now() }))).toEqual({ kind: 'refused', code: 'timed-out' });
    expect(s.asked).toHaveLength(asked);
  });

  it("an agent's cancel-fill after the value reached the frame (its Stop) empties it and leaves no grant", async () => {
    const s = setup();
    const reply = s.signin.call(fillRequest({ owner: 'agent:session-1' }));
    await settle();
    expect(fillsOf(s.frame)).toHaveLength(1);
    await s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'agent:session-1' });
    expect(await reply).toEqual({ kind: 'refused', code: 'cancelled' });
    expect(s.frame.sent.map((one) => one.channel)).toEqual([FRAME_FILL_CHANNEL, FRAME_CLEAR_CHANNEL]);
    expect(await grantOf(s)).toBeNull();
  });
});

describe('the frame is checked again between the reply and the send', () => {
  const cases: Array<[string, (s: Setup) => void, PeekCode]> = [
    [
      'the frame is gone',
      (s) => {
        s.frame.at = null;
      },
      'no-frame',
    ],
    [
      'the frame now shows another origin',
      (s) => {
        s.frame.at = 'https://evil.test';
      },
      'frame-moved',
    ],
    [
      'the same frame reported forms from a new origin',
      (s) => {
        s.frame.at = 'https://gist.github.com';
        s.signin.report(s.guest, s.frame, LOGIN);
      },
      'frame-moved',
    ],
  ];

  it.each(cases)('%s: nothing is sent', async (_name, move, code) => {
    const s = setup();
    s.f.hold();
    const reply = s.signin.call(fillRequest());
    await settle();
    move(s);
    s.f.release();
    expect(await reply).toEqual({ kind: 'refused', code });
    expect(s.frame.sent).toEqual([]);
    expect(s.signin.heldValues()).toBe(0);
    expect(await grantOf(s)).toBeNull();
  });
});

describe("the frame's answer", () => {
  it('a refusal or no answer is shown as such, and leaves no grant', async () => {
    const cases: Array<[string, (s: Setup, fillId: string) => void, PeekCode]> = [
      ['another origin', (s, fillId) => s.signin.frameAnswer(7, 'f1', { fillId, refused: 'origin' }), 'frame-moved'],
      ['no field', (s, fillId) => s.signin.frameAnswer(7, 'f1', { fillId, refused: 'no-field' }), 'no-form'],
      [
        'filled without the password',
        (s, fillId) => s.signin.frameAnswer(7, 'f1', { fillId, filled: ['username'] }),
        'no-form',
      ],
      ['no answer', () => vi.advanceTimersByTime(FRAME_ANSWER_MS), 'no-frame'],
      [
        'an answer from another frame, or for another fill',
        (s, fillId) => {
          s.signin.frameAnswer(7, 'f2', { fillId, filled: ['password'] });
          s.signin.frameAnswer(8, 'f1', { fillId, filled: ['password'] });
          s.signin.frameAnswer(7, 'f1', { fillId: 'p99', filled: ['password'] });
          vi.advanceTimersByTime(FRAME_ANSWER_MS);
        },
        'no-frame',
      ],
    ];
    for (const [name, answer, code] of cases) {
      const s = setup();
      const reply = s.signin.call(fillRequest());
      await settle();
      answer(s, fillsOf(s.frame)[0]?.fillId ?? '');
      expect(await reply, name).toEqual({ kind: 'refused', code });
      expect(await grantOf(s), name).toBeNull();
      if (code === 'no-frame') expect(s.logs, name).toEqual([PEEK_LOG.noFrameAnswer]);
    }
  });

  it('an answer after the fill ended changes nothing', async () => {
    const s = setup();
    const reply = s.signin.call(fillRequest());
    await settle();
    vi.advanceTimersByTime(FRAME_ANSWER_MS);
    await reply;
    frameFilled(s, s.frame, ['username', 'password']);
    await settle();
    expect(flowOf(s)).toMatchObject({ phase: 'refused', code: 'no-frame' });
    expect(await grantOf(s)).toBeNull();
  });

  it('a fill that reached the frame but did not end filled is emptied once, even when the frame writes it late', async () => {
    const cases: Array<[string, (s: Setup, fillId: string) => void, PeekCode]> = [
      ['no answer in time', () => vi.advanceTimersByTime(FRAME_ANSWER_MS), 'no-frame'],
      ['another origin', (s, fillId) => s.signin.frameAnswer(7, 'f1', { fillId, refused: 'origin' }), 'frame-moved'],
      ['no field', (s, fillId) => s.signin.frameAnswer(7, 'f1', { fillId, refused: 'no-field' }), 'no-form'],
      [
        'filled without the password',
        (s, fillId) => s.signin.frameAnswer(7, 'f1', { fillId, filled: ['username'] }),
        'no-form',
      ],
    ];
    for (const [name, answer, code] of cases) {
      const s = setup();
      const reply = s.signin.call(fillRequest());
      await settle();
      answer(s, fillsOf(s.frame)[0]?.fillId ?? '');
      expect(await reply, name).toEqual({ kind: 'refused', code });
      expect(s.frame.sent, name).toEqual([
        { channel: FRAME_FILL_CHANNEL, payload: expect.objectContaining({ fillId: 'p1' }) },
        { channel: FRAME_CLEAR_CHANNEL, payload: { fillId: 'p1' } },
      ]);
      frameFilled(s, s.frame, ['username', 'password']);
      await s.signin.call({ op: 'clear', guest: 7 });
      expect(s.frame.sent, name).toHaveLength(2);
    }
  });

  it('a cancel after the value reached the page empties what was filled', async () => {
    const s = setup();
    const reply = s.signin.call(fillRequest());
    await settle();
    void s.signin.call({ op: 'cancel', guest: 7 });
    expect(await reply).toEqual({ kind: 'refused', code: 'cancelled' });
    expect(s.frame.sent.map((one) => one.channel)).toEqual([FRAME_FILL_CHANNEL, FRAME_CLEAR_CHANNEL]);
    expect(s.frame.sent[1]?.payload).toEqual({ fillId: 'p1' });
  });
});

describe('the one-time code grant', () => {
  /** A login fill on github.com, then a code form in frame c1 at `origin`. */
  async function filledThenCode(origin = 'https://github.com', over: Partial<FillRequest> = {}) {
    const s = setup();
    expect((await loginFill(s, over)).kind).toBe('filled');
    const frame = fakeFrame('c1', origin, false);
    s.signin.report(s.guest, frame, CODE_FORM);
    return { s, frame };
  }

  async function codeFill(s: Setup, frame: FakeFrame, over: Partial<FillRequest> = {}): Promise<PeekReply> {
    const reply = s.signin.call(codeRequest({ origin: frame.at ?? '', ...over }));
    await settle();
    if (fillsOf(frame).length > 0) frameFilled(s, frame, ['one-time code']);
    return reply;
  }

  it('lets the same owner fill the code once, on the same site, within the grant', async () => {
    const { s, frame } = await filledThenCode();
    const start = Date.now();
    vi.advanceTimersByTime(CODE_GRANT_MS - 1_000);
    expect(await codeFill(s, frame)).toEqual({ kind: 'filled', filled: ['one-time code'] });
    expect(fillsOf(frame)).toEqual([
      {
        fillId: 'p2',
        origin: 'https://github.com',
        target: 'code',
        username: null,
        password: null,
        code: CODE,
        until: Date.now() + FRAME_ANSWER_MS,
      },
    ]);
    expect(s.asked.at(-1)).toEqual({
      op: 'reveal-code',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      origin: 'https://github.com',
    });
    expect(flowOf(s)).toEqual({
      phase: 'code-filled',
      title: 'GitHub',
      host: 'github.com',
      until: start + CODE_GRANT_MS,
    });
    expect(await grantOf(s)).toMatchObject({ codeDone: true });

    const reads = s.f.reads();
    expect(await codeFill(s, frame)).toEqual({ kind: 'refused', code: 'no-grant' });
    expect(s.f.reads()).toBe(reads);
    expect(fillsOf(frame)).toHaveLength(1);
  });

  it('a subdomain of the same registrable domain is the same site', async () => {
    const { s, frame } = await filledThenCode('https://auth.github.com');
    expect(await codeFill(s, frame)).toEqual({ kind: 'filled', filled: ['one-time code'] });
  });

  it('refuses the code, asking 1Password nothing, past the grant, on another site, for another item or with no grant', async () => {
    const cases: Array<[string, () => Promise<{ s: Setup; frame: FakeFrame; over?: Partial<FillRequest> }>]> = [
      [
        'after CODE_GRANT_MS',
        async () => {
          const made = await filledThenCode();
          vi.advanceTimersByTime(CODE_GRANT_MS);
          return made;
        },
      ],
      [
        'the clock past the grant before its timer ran',
        async () => {
          const made = await filledThenCode();
          vi.setSystemTime(Date.now() + CODE_GRANT_MS);
          return made;
        },
      ],
      ['another registrable domain', () => filledThenCode('https://github.io')],
      ['another item', async () => ({ ...(await filledThenCode()), over: { itemId: 'gitlab' } })],
      ['another account', async () => ({ ...(await filledThenCode()), over: { account: 'Work' } })],
      [
        'no login fill first',
        async () => {
          const s = setup();
          const frame = fakeFrame('c1', 'https://github.com', false);
          s.signin.report(s.guest, frame, CODE_FORM);
          return { s, frame };
        },
      ],
      [
        'a login fill that failed',
        async () => {
          const s = setup();
          expect(await s.signin.call(fillRequest({ itemId: 'linear' }))).toMatchObject({ kind: 'refused' });
          const frame = fakeFrame('c1', 'https://github.com', false);
          s.signin.report(s.guest, frame, CODE_FORM);
          return { s, frame };
        },
      ],
    ];
    for (const [name, make] of cases) {
      const { s, frame, over } = await make();
      const reads = s.f.reads();
      expect(await codeFill(s, frame, over), name).toEqual({ kind: 'refused', code: 'no-grant' });
      expect(s.f.reads(), name).toBe(reads);
      expect(frame.sent, name).toEqual([]);
    }
  });

  it('belongs to whoever approved it', async () => {
    const cases: Array<[PeekOwner, PeekOwner, 'filled' | 'refused']> = [
      ['person', 'agent:s1', 'refused'],
      ['agent:s1', 'agent:s2', 'refused'],
      ['agent:s1', 'person', 'refused'],
      ['agent:s1', 'agent:s1', 'filled'],
      ['person', 'person', 'filled'],
    ];
    for (const [approved, using, kind] of cases) {
      const { s, frame } = await filledThenCode('https://github.com', { owner: approved });
      const asked = s.asked.length;
      const reply = await codeFill(s, frame, { owner: using });
      expect(reply.kind, `${approved} → ${using}`).toBe(kind);
      if (kind === 'refused') {
        expect(reply).toEqual({ kind: 'refused', code: 'no-grant' });
        expect(s.asked).toHaveLength(asked);
      }
    }
  });

  it('on loopback, the site is the exact origin', async () => {
    const s = setup();
    const page = fakeFrame('l1', 'http://localhost:3000');
    s.signin.report(s.guest, page, LOGIN);
    const login = s.signin.call(fillRequest({ frame: 'l1', origin: 'http://localhost:3000', itemId: 'local' }));
    await settle();
    frameFilled(s, page, ['password']);
    expect((await login).kind).toBe('filled');
    expect(await grantOf(s)).toMatchObject({ site: 'http://localhost:3000' });
    const other = fakeFrame('c1', 'http://localhost:4000', false);
    s.signin.report(s.guest, other, CODE_FORM);
    expect(await codeFill(s, other, { itemId: 'local' })).toEqual({ kind: 'refused', code: 'no-grant' });
    const same = fakeFrame('c2', 'http://localhost:3000', false);
    s.signin.report(s.guest, same, CODE_FORM);
    expect(await codeFill(s, same, { frame: 'c2', itemId: 'local' })).toEqual({
      kind: 'filled',
      filled: ['one-time code'],
    });
  });

  it('needs a code form in the frame', async () => {
    const { s } = await filledThenCode();
    expect(await s.signin.call(codeRequest({ frame: 'f1' }))).toEqual({ kind: 'refused', code: 'no-form' });
  });

  it('a code that comes back after the grant ended is not filled, and the code is not asked again', async () => {
    const { s, frame } = await filledThenCode();
    vi.advanceTimersByTime(CODE_GRANT_MS - 1_000);
    s.f.hold();
    const reply = s.signin.call(codeRequest());
    await settle();
    vi.advanceTimersByTime(1_000);
    s.f.release();
    expect(await reply).toEqual({ kind: 'refused', code: 'no-grant' });
    expect(frame.sent).toEqual([]);
  });

  it("a code 1Password answers once the grant's two minutes passed by the clock, before its timer ran, is not sent", async () => {
    for (const [late, kind] of [
      [-1, 'filled'],
      [0, 'refused'],
    ] as const) {
      const { s, frame } = await filledThenCode();
      const until = (await grantOf(s))?.until;
      if (until === undefined) throw new Error('the login fill left no grant');
      vi.setSystemTime(until - 1);
      s.f.hold();
      const reply = s.signin.call(codeRequest());
      await settle();
      expect(s.asked.at(-1)?.op).toBe('reveal-code');
      vi.setSystemTime(until + late);
      s.f.release();
      await settle();
      if (kind === 'filled') {
        frameFilled(s, frame, ['one-time code']);
        expect(await reply).toEqual({ kind: 'filled', filled: ['one-time code'] });
        continue;
      }
      expect(frame.sent).toEqual([]);
      expect(await reply).toEqual({ kind: 'refused', code: 'no-grant' });
      expect(s.signin.heldValues()).toBe(0);
    }
  });

  it('a code that reached MAIN uses the grant even when its frame moved before the send', async () => {
    const { s, frame } = await filledThenCode();
    s.f.hold();
    const reply = s.signin.call(codeRequest());
    await settle();
    frame.at = 'https://evil.test';
    s.f.release();
    expect(await reply).toEqual({ kind: 'refused', code: 'frame-moved' });
    expect(await grantOf(s)).toMatchObject({ codeDone: true });
    frame.at = 'https://github.com';
    s.signin.report(s.guest, frame, CODE_FORM);
    expect(await codeFill(s, frame)).toEqual({ kind: 'refused', code: 'no-grant' });
  });

  it('a helper code leaves the grant unused', async () => {
    const { s, frame } = await filledThenCode();
    s.f.fail('items.get github', new Error('IPC operation failed: -3'));
    expect(await codeFill(s, frame)).toEqual({ kind: 'refused', code: 'link-off' });
    expect(await codeFill(s, frame)).toEqual({ kind: 'filled', filled: ['one-time code'] });
  });

  it('is dropped by a main document on another site, kept on the same site, and pushes a snapshot when it ends', async () => {
    const { s } = await filledThenCode();
    s.guest.main = 'https://github.com';
    s.signin.navigated(7);
    expect(await grantOf(s)).toBeNull(); // no forms after a navigation: no target
    s.signin.report(s.guest, s.frame, LOGIN);
    expect(await grantOf(s)).not.toBeNull();
    s.guest.main = 'https://evil.test';
    s.signin.navigated(7);
    s.signin.report(s.guest, s.frame, LOGIN);
    expect(await grantOf(s)).toBeNull();

    const later = await filledThenCode();
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(later.s.pushed.at(-1)?.flow?.phase).toBe('filled');
    vi.advanceTimersByTime(CODE_GRANT_MS);
    expect(later.s.pushed.at(-1)?.flow).toBeNull();
    expect(await grantOf(later.s)).toBeNull();
  });

  it('is dropped with its page', async () => {
    const { s } = await filledThenCode();
    s.signin.gone(7);
    s.signin.report(s.guest, s.frame, LOGIN);
    expect(await grantOf(s)).toBeNull();
  });

  it("fills the code the page sends to any code form on the login's site, whatever the line names", async () => {
    // Password and code on one page: the line still says filled when the person moves to the code field.
    const mixed = setup();
    mixed.signin.report(mixed.guest, mixed.frame, { ...LOGIN, code: true, codeLength: 6 });
    expect((await loginFill(mixed)).kind).toBe('filled');
    expect(flowOf(mixed)?.phase).toBe('filled');
    expect(await codeFill(mixed, mixed.frame, { frame: 'f1' })).toEqual({ kind: 'filled', filled: ['one-time code'] });
    expect(fillsOf(mixed.frame).at(-1)).toMatchObject({ target: 'code', code: CODE });

    // Two code forms on the login's site: the code prompt names the first, the person focused the other.
    const { s } = await filledThenCode();
    const second = fakeFrame('c2', 'https://github.com', false);
    s.signin.report(s.guest, second, CODE_FORM);
    s.signin.submitted(7, 'f1');
    s.signin.report(s.guest, s.frame, NONE_FORMS);
    expect(flowOf(s)).toMatchObject({ phase: 'code', frame: 'c1' });
    expect(await codeFill(s, second, { frame: 'c2' })).toEqual({ kind: 'filled', filled: ['one-time code'] });
  });

  it('refuses for no grant before it asks 1Password or changes the line, so the page asks the person instead', async () => {
    const { s, frame } = await filledThenCode();
    expect(await codeFill(s, frame)).toEqual({ kind: 'filled', filled: ['one-time code'] });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const shown = flowOf(s);
    expect(shown?.phase).toBe('code-filled');
    const asked = s.asked.length;
    const pushed = s.pushed.length;
    const sent = frame.sent.length;
    expect(await codeFill(s, frame)).toEqual({ kind: 'refused', code: 'no-grant' });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.asked).toHaveLength(asked);
    expect(frame.sent).toHaveLength(sent);
    expect(flowOf(s)).toEqual(shown);
    expect(s.pushed).toHaveLength(pushed);
    expect(s.signin.heldValues()).toBe(0);
  });
});

describe("a code alone, on the person's sheet", () => {
  const onlyRequest = (over: Partial<FillRequest> = {}): FillRequest => codeRequest({ step: 'code-only', ...over });

  /** A page whose frame c1 at `origin` holds a code form, with no login fill before it. */
  function codePage(origin = 'https://github.com') {
    const s = setup();
    const frame = fakeFrame('c1', origin, false);
    s.signin.report(s.guest, frame, CODE_FORM);
    return { s, frame };
  }

  it('fills one code with no login fill before it, and leaves a grant with nothing left to fill', async () => {
    const { s, frame } = codePage();
    const request = onlyRequest();
    const reply = s.signin.call(request);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const waiting = s.pushed.at(-1)?.flow;
    expect(waiting).toEqual({ phase: 'waiting', title: 'GitHub', host: 'github.com', step: 'code-only' });
    expect(readPeekSnapshot(structuredClone(s.pushed.at(-1)))?.flow).toEqual(waiting);
    expect(PageTypes.readPeekSnapshot(structuredClone(s.pushed.at(-1)))?.flow).toEqual(waiting);
    await settle();
    expect(s.asked).toEqual([
      { op: 'reveal-code', account: 'Personal', vaultId: 'v1', itemId: 'github', origin: 'https://github.com' },
    ]);
    expect(fillsOf(frame)).toMatchObject([{ target: 'code', username: null, password: null, code: CODE }]);
    expect(s.frame.sent).toEqual([]);
    frameFilled(s, frame, ['one-time code']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['one-time code'] });
    expect(flowOf(s)).toEqual({ phase: 'code-filled', title: 'GitHub', host: 'github.com', until: request.until });
    expect(await grantOf(s)).toMatchObject({ itemId: 'github', site: 'github.com', codeDone: true, owner: 'person' });
    // One code: the approval covers no other, and a code prompt never follows it.
    const reads = s.f.reads();
    expect(await s.signin.call(codeRequest())).toEqual({ kind: 'refused', code: 'no-grant' });
    expect(s.f.reads()).toBe(reads);
    expect(fillsOf(frame)).toHaveLength(1);
    s.signin.report(s.guest, frame, CODE_FORM);
    expect(flowOf(s)?.phase).toBe('code-filled');
    vi.advanceTimersByTime(CODE_GRANT_MS);
    expect(flowOf(s)).toBeNull();
    expect(await grantOf(s)).toBeNull();
  });

  it("takes the place of a login's grant, whose code then needs its own approval", async () => {
    const s = setup();
    expect((await loginFill(s)).kind).toBe('filled');
    const frame = fakeFrame('c1', 'https://github.com', false);
    s.signin.report(s.guest, frame, CODE_FORM);
    const reply = s.signin.call(onlyRequest({ itemId: 'gitlab', title: 'GitHub too' }));
    await settle();
    frameFilled(s, frame, ['one-time code']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['one-time code'] });
    expect(await grantOf(s)).toMatchObject({ itemId: 'gitlab', codeDone: true });
    expect(await s.signin.call(codeRequest())).toEqual({ kind: 'refused', code: 'no-grant' });
  });

  it("is the person's only, and a code that rides a grant still needs one", async () => {
    const { s, frame } = codePage();
    for (const owner of ['agent:s1', 'agent:session-1'] as const) {
      expect(await s.signin.call(onlyRequest({ owner }))).toEqual({ kind: 'refused', code: 'not-allowed' });
    }
    expect(await s.signin.call(codeRequest())).toEqual({ kind: 'refused', code: 'no-grant' });
    expect(s.asked).toEqual([]);
    expect(frame.sent).toEqual([]);
    expect(flowOf(s)).toBeNull();
  });

  it('refuses, asking 1Password nothing, where any fill is refused', async () => {
    const cases: Array<[string, (s: Setup, frame: FakeFrame) => FillRequest, PeekCode]> = [
      ['an origin no login may fill', () => onlyRequest({ origin: 'http://github.com' }), 'not-https'],
      ['another origin than the frame', () => onlyRequest({ origin: 'https://gist.github.com' }), 'frame-moved'],
      [
        'a frame that moved since it reported',
        (_s, frame) => {
          frame.at = 'https://gist.github.com';
          return onlyRequest({ origin: 'https://gist.github.com' });
        },
        'frame-moved',
      ],
      ['a frame with no code form', () => onlyRequest({ frame: 'f1' }), 'no-form'],
      ['the approval over', () => onlyRequest({ until: Date.now() }), 'timed-out'],
    ];
    for (const [name, request, code] of cases) {
      const { s, frame } = codePage();
      expect(await s.signin.call(request(s, frame)), name).toEqual({ kind: 'refused', code });
      expect(s.asked, name).toEqual([]);
      expect(frame.sent, name).toEqual([]);
      expect(await grantOf(s), name).toBeNull();
    }
  });

  it("is refused by 1Password for a site the item does not list, and by the frame's move before the send", async () => {
    const other = codePage('https://github.io');
    expect(await other.s.signin.call(onlyRequest({ origin: 'https://github.io' }))).toEqual({
      kind: 'refused',
      code: 'not-for-site',
    });
    expect(other.frame.sent).toEqual([]);
    expect(await grantOf(other.s)).toBeNull();

    const { s, frame } = codePage();
    s.f.hold();
    const reply = s.signin.call(onlyRequest());
    await settle();
    frame.at = 'https://evil.test';
    s.f.release();
    expect(await reply).toEqual({ kind: 'refused', code: 'frame-moved' });
    expect(frame.sent).toEqual([]);
    expect(s.signin.heldValues()).toBe(0);
    expect(await grantOf(s)).toBeNull();
  });

  it('drops a late reply unread, and takes one fill per page at a time', async () => {
    const { s, frame } = codePage();
    s.f.hold();
    const reply = s.signin.call(onlyRequest());
    await settle();
    expect(await s.signin.call(onlyRequest())).toEqual({ kind: 'refused', code: 'busy' });
    expect(await s.signin.call({ op: 'cancel', guest: 7 })).toEqual({ kind: 'ok' });
    expect(await reply).toEqual({ kind: 'refused', code: 'cancelled' });
    s.f.release();
    await settle();
    expect(frame.sent).toEqual([]);
    expect(s.logs).toEqual([PEEK_LOG.lateAnswer]);
    expect(await grantOf(s)).toBeNull();
  });
});

describe('clear', () => {
  it('empties the fields of the last fill, drops the grant and the flow, once', async () => {
    const s = setup();
    await loginFill(s);
    expect(await s.signin.call({ op: 'clear', guest: 7 })).toEqual({ kind: 'ok' });
    expect(s.frame.sent.at(-1)).toEqual({ channel: FRAME_CLEAR_CHANNEL, payload: { fillId: 'p1' } });
    expect(await grantOf(s)).toBeNull();
    expect(flowOf(s)).toBeNull();
    await s.signin.call({ op: 'clear', guest: 7 });
    expect(s.frame.sent).toHaveLength(2);
  });

  it('sends nothing after a new main document', async () => {
    const s = setup();
    await loginFill(s);
    s.signin.navigated(7);
    await s.signin.call({ op: 'clear', guest: 7 });
    expect(s.frame.sent).toHaveLength(1);
  });

  // Mutation: Clear leaves the fill in flight running → 1Password's later answer writes the password after Clear.
  it('first stops the fill in flight, of any owner, so nothing it reveals reaches the page after Clear answers', async () => {
    for (const owner of ['person', 'agent:sess-a'] as const) {
      const s = setup();
      await loginFill(s);
      s.f.hold();
      let reply: PeekReply | null = null;
      void s.signin.call(fillRequest({ owner })).then((answer) => (reply = answer));
      await settle();
      expect(await s.signin.call({ op: 'clear', guest: 7 })).toEqual({ kind: 'ok' });
      await settle();
      expect(reply, owner).toEqual({ kind: 'refused', code: 'cancelled' });
      s.f.release();
      await settle();
      expect(fillsOf(s.frame), owner).toHaveLength(1);
      expect(s.frame.sent.at(-1), owner).toEqual({ channel: FRAME_CLEAR_CHANNEL, payload: { fillId: 'p1' } });
      expect(flowOf(s), owner).toBeNull();
    }

    // A fill whose value reached the page is emptied with it.
    const s = setup();
    let reply: PeekReply | null = null;
    void s.signin.call(fillRequest()).then((answer) => (reply = answer));
    await settle();
    expect(fillsOf(s.frame)).toHaveLength(1);
    await s.signin.call({ op: 'clear', guest: 7 });
    await settle();
    expect(reply).toEqual({ kind: 'refused', code: 'cancelled' });
    expect(s.frame.sent.map((one) => one.channel)).toEqual([FRAME_FILL_CHANNEL, FRAME_CLEAR_CHANNEL]);
    expect(await grantOf(s)).toBeNull();
  });
});

describe('clear-cancelled, which the page sends for a fill MAIN filled before its Cancel came', () => {
  const clearsOf = (frame: FakeFrame) => frame.sent.filter((one) => one.channel === FRAME_CLEAR_CHANNEL);

  /** The person's login fill ends filled, then the page's Cancel for it comes. */
  async function filledThenCancel(): Promise<Setup> {
    const s = setup();
    expect((await loginFill(s)).kind).toBe('filled');
    await s.signin.call({ op: 'cancel', guest: 7 });
    return s;
  }

  it('empties that fill, drops its grant and its notice', async () => {
    const s = await filledThenCancel();
    expect(await s.signin.call({ op: 'clear-cancelled', guest: 7 })).toEqual({ kind: 'ok' });
    expect(s.frame.sent.at(-1)).toEqual({ channel: FRAME_CLEAR_CHANNEL, payload: { fillId: 'p1' } });
    expect(await grantOf(s)).toBeNull();
    expect(flowOf(s)).toBeNull();
    await s.signin.call({ op: 'clear-cancelled', guest: 7 });
    expect(s.frame.sent).toHaveLength(2);
  });

  // Mutation: clear-cancelled clears what the page holds now → it stops or empties a later approved fill.
  it('leaves alone a fill approved after the Cancel, running or done, and a fill no Cancel came for', async () => {
    const running = await filledThenCancel();
    running.f.hold();
    const later = running.signin.call(fillRequest({ owner: 'agent:sess-a' }));
    await settle();
    await running.signin.call({ op: 'clear-cancelled', guest: 7 });
    running.f.release();
    await settle();
    frameFilled(running, running.frame, ['username', 'password']);
    expect(await later).toEqual({ kind: 'filled', filled: ['username', 'password'] });
    expect(clearsOf(running.frame)).toEqual([]);

    const done = await filledThenCancel();
    expect((await loginFill(done, { owner: 'agent:sess-a' })).kind).toBe('filled');
    await done.signin.call({ op: 'clear-cancelled', guest: 7 });
    expect(clearsOf(done.frame)).toEqual([]);
    expect(await grantOf(done)).toMatchObject({ owner: 'agent:sess-a' });

    const none = setup();
    await loginFill(none);
    await none.signin.call({ op: 'clear-cancelled', guest: 7 });
    expect(clearsOf(none.frame)).toEqual([]);
    expect(flowOf(none)).toMatchObject({ phase: 'filled' });
  });

  it("is not bound to an agent's fill a Cancel found done", async () => {
    const s = setup();
    expect((await loginFill(s, { owner: 'agent:sess-a' })).kind).toBe('filled');
    await s.signin.call({ op: 'cancel', guest: 7 });
    await s.signin.call({ op: 'clear-cancelled', guest: 7 });
    expect(clearsOf(s.frame)).toEqual([]);
  });
});

describe('targets', () => {
  it('lists every live page with a form, the last focused first, with its grant', async () => {
    const s = setup();
    await loginFill(s);
    s.signin.focused(7);
    vi.advanceTimersByTime(10);
    const other = fakeGuest(8, 'https://linear.app');
    other.name = 'x'.repeat(PEEK_TITLE_MAX + 10);
    s.signin.report(other, fakeFrame('g1', 'https://linear.app'), LOGIN);
    s.signin.focused(8);
    const empty = fakeGuest(9, 'https://example.com');
    s.signin.report(empty, fakeFrame('h1', 'https://example.com'), { ...LOGIN, login: false });
    const dead = fakeGuest(10);
    s.signin.report(dead, fakeFrame('d1', 'https://github.com'), LOGIN);
    dead.live = false;
    const reply = await s.signin.call({ op: 'targets' });
    if (reply.kind !== 'targets') throw new Error(reply.kind);
    expect(reply.targets.map((one) => [one.guest, one.grant?.itemId ?? null])).toEqual([
      [8, null],
      [7, 'github'],
    ]);
    expect(reply.targets[0]?.title).toHaveLength(PEEK_TITLE_MAX);
    expect(reply.targets[1]).toMatchObject({
      title: 'Sign in to GitHub',
      mainOrigin: 'https://github.com',
      forms: [{ frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'login', top: true }],
    });
    expect(reply.targets[1]!.focusedAt).toBeLessThan(reply.targets[0]!.focusedAt);
    expect(reply.targets.map((one) => one.httpLogin)).toEqual([false, false]);
    expect(JSON.stringify(reply)).not.toContain('S3CRET');
  });

  it('names a page whose plain http frame shows a login form, which no fill or snapshot ever uses', async () => {
    const s = setup();
    const targetsOf = async () => {
      const reply = await s.signin.call({ op: 'targets' });
      if (reply.kind !== 'targets') throw new Error(reply.kind);
      return reply.targets.filter((one) => one.guest !== 7).map((one) => [one.guest, one.forms, one.httpLogin]);
    };
    const http = fakeGuest(11, 'http://console.example.com');
    const top = fakeFrame('p1', 'http://console.example.com');
    s.signin.report(http, top, LOGIN);
    // A sign-up or code form on plain http, and a login form on loopback http, are not it.
    const other = fakeGuest(12, 'http://shop.example.net');
    s.signin.report(other, fakeFrame('q1', 'http://shop.example.net'), { ...SIGNUP, code: true });
    const local = fakeGuest(13, 'http://localhost:3000');
    s.signin.report(local, fakeFrame('l1', 'http://localhost:3000'), LOGIN);
    expect(await targetsOf()).toEqual([
      [11, [], true],
      [
        13,
        [{ frame: 'l1', origin: 'http://localhost:3000', host: 'localhost', kind: 'login', top: true, getForm: false }],
        false,
      ],
    ]);
    expect(s.signin.snapshot(11)).toMatchObject({ fillable: false, forms: [] });
    expect(await s.signin.call(fillRequest({ guest: 11, frame: 'p1', origin: 'http://console.example.com' }))).toEqual({
      kind: 'refused',
      code: 'not-https',
    });
    // The frame now holds another document, or reports no login form, or the page moves on: it no longer counts.
    top.at = 'https://console.example.com';
    expect((await targetsOf()).map(([guest]) => guest)).toEqual([13]);
    top.at = 'http://console.example.com';
    s.signin.report(http, top, LOGIN);
    s.signin.report(http, top, NONE_FORMS);
    expect((await targetsOf()).map(([guest]) => guest)).toEqual([13]);
    s.signin.report(http, top, LOGIN);
    s.signin.navigated(11);
    expect((await targetsOf()).map(([guest]) => guest)).toEqual([13]);
    expect(s.asked).toEqual([]);
  });
});

describe('after the filled form is submitted', () => {
  /** A login fill into f1 on github.com/login, then the frame's submit report. */
  async function submittedFill(): Promise<Setup> {
    const s = setup();
    expect((await loginFill(s)).kind).toBe('filled');
    s.signin.submitted(7, 'f1');
    return s;
  }

  /** The main frame commits a new document at `path`, whose frame then reports `forms`. */
  function navigate(s: Setup, path: string, forms: FrameForms, frame = s.frame): void {
    const url = new URL(path);
    s.guest.main = url.origin;
    s.guest.path = path;
    frame.at = url.origin;
    s.signin.navigated(7);
    s.signin.report(s.guest, frame, forms);
  }

  const clearsOf = (frame: FakeFrame) => frame.sent.filter((one) => one.channel === FRAME_CLEAR_CHANNEL);

  it('a new page with no login form for SETTLE_MS is signed in', async () => {
    const s = await submittedFill();
    vi.advanceTimersByTime(400);
    navigate(s, 'https://github.com/', NONE_FORMS);
    vi.advanceTimersByTime(SETTLE_MS - 1);
    expect(flowOf(s)).toBeNull();
    vi.advanceTimersByTime(1);
    expect(flowOf(s)).toEqual({ phase: 'signed-in', title: 'GitHub', host: 'github.com' });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.pushed.at(-1)?.flow?.phase).toBe('signed-in');
    expect(clearsOf(s.frame)).toEqual([]);
  });

  it('the same path with a login form again failed: what was filled is emptied once, and the grant goes', async () => {
    const s = await submittedFill();
    navigate(s, 'https://github.com/login', LOGIN);
    expect(flowOf(s)).toEqual({ phase: 'failed', title: 'GitHub', host: 'github.com' });
    expect(clearsOf(s.frame)).toEqual([{ channel: FRAME_CLEAR_CHANNEL, payload: { fillId: 'p1' } }]);
    expect(await grantOf(s)).toBeNull();
    s.signin.report(s.guest, s.frame, LOGIN);
    vi.advanceTimersByTime(VERDICT_WINDOW_MS);
    expect(clearsOf(s.frame)).toHaveLength(1);
    expect(flowOf(s)?.phase).toBe('failed');
  });

  it('a code form next asks for the code the grant still covers, and its fill goes as before', async () => {
    const s = await submittedFill();
    const code = fakeFrame('c1', 'https://github.com', false);
    navigate(s, 'https://github.com/sessions/two-factor', CODE_FORM, code);
    expect(flowOf(s)).toEqual({ phase: 'code', title: 'GitHub', host: 'github.com', frame: 'c1' });
    const reply = s.signin.call(codeRequest());
    await settle();
    frameFilled(s, code, ['one-time code']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['one-time code'] });
    expect(flowOf(s)?.phase).toBe('code-filled');
  });

  it('a code page reached through a step with no form, past the settle and the verdict window, still asks for the code', async () => {
    // GitHub with a passkey or GitHub Mobile: the password goes, a page with no form asks for those first, and the
    // person picks the authenticator app there.
    const s = await submittedFill();
    const step = fakeFrame('w1', 'https://github.com');
    navigate(s, 'https://github.com/sessions/two-factor/webauthn', NONE_FORMS, step);
    vi.advanceTimersByTime(SETTLE_MS);
    expect(flowOf(s)?.phase).toBe('signed-in');
    vi.advanceTimersByTime(VERDICT_WINDOW_MS);
    const code = fakeFrame('c1', 'https://github.com');
    navigate(s, 'https://github.com/sessions/two-factor/app', CODE_FORM, code);
    expect(flowOf(s)).toEqual({ phase: 'code', title: 'GitHub', host: 'github.com', frame: 'c1' });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.pushed.at(-1)?.flow).toEqual({ phase: 'code', title: 'GitHub', host: 'github.com', frame: 'c1' });
    const reply = s.signin.call(codeRequest());
    await settle();
    frameFilled(s, code, ['one-time code']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['one-time code'] });
    expect(flowOf(s)?.phase).toBe('code-filled');
    // The one code is used: a code form after it asks for nothing.
    s.signin.report(s.guest, code, NONE_FORMS);
    s.signin.report(s.guest, code, CODE_FORM);
    expect(flowOf(s)?.phase).toBe('code-filled');
  });

  it('a late code page asks for nothing once the grant ended, before any submit, or after a failed sign-in', async () => {
    const late = await submittedFill();
    navigate(late, 'https://github.com/sessions/two-factor/webauthn', NONE_FORMS);
    vi.advanceTimersByTime(CODE_GRANT_MS);
    navigate(late, 'https://github.com/sessions/two-factor/app', CODE_FORM);
    expect(flowOf(late)).toBeNull();
    // The person left the login page by a link: the filled form never went.
    const unsent = setup();
    expect((await loginFill(unsent)).kind).toBe('filled');
    navigate(unsent, 'https://github.com/sessions/two-factor/app', CODE_FORM);
    expect(flowOf(unsent)).toBeNull();
    const failed = await submittedFill();
    navigate(failed, 'https://github.com/login', LOGIN);
    expect(flowOf(failed)?.phase).toBe('failed');
    navigate(failed, 'https://github.com/sessions/two-factor/app', CODE_FORM);
    expect(flowOf(failed)).toBeNull();
  });

  it("a code prompt names the code form on the login's site, and the page's Fill code goes there, not to another site's", async () => {
    // The login goes into a github.com frame inside a shop's page; the shop's top page also has a code-like field.
    const s = setup();
    s.guest.main = 'https://shop.example';
    s.guest.path = 'https://shop.example/checkout';
    s.signin.navigated(7);
    const top = fakeFrame('top', 'https://shop.example');
    const login = fakeFrame('bank', 'https://github.com', false);
    s.signin.report(s.guest, top, NONE_FORMS);
    s.signin.report(s.guest, login, LOGIN);
    const filled = s.signin.call(fillRequest({ frame: 'bank' }));
    await settle();
    frameFilled(s, login, ['username', 'password']);
    expect((await filled).kind).toBe('filled');
    s.signin.submitted(7, 'bank');
    s.signin.report(s.guest, login, CODE_FORM);
    s.signin.report(s.guest, top, CODE_FORM);
    expect(flowOf(s)).toEqual({ phase: 'code', title: 'GitHub', host: 'github.com', frame: 'bank' });
    const page = PageTypes.readPeekSnapshot(structuredClone(s.signin.snapshot(7)));
    expect(page?.forms.map((one) => [one.frame, one.kind])).toEqual([
      ['top', 'code'],
      ['bank', 'code'],
    ]);
    const form = codeForm(page);
    expect(form).toMatchObject({ frame: 'bank', origin: 'https://github.com' });
    if (form === null) throw new Error('the page names no code form');
    expect(await s.signin.call(codeRequest({ frame: 'top', origin: 'https://shop.example' }))).toEqual({
      kind: 'refused',
      code: 'no-grant',
    });
    const reply = s.signin.call(codeRequest({ frame: form.frame, origin: form.origin }));
    await settle();
    frameFilled(s, login, ['one-time code']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['one-time code'] });
    expect(fillsOf(top)).toEqual([]);
  });

  it('a code prompt moves to the next code form on the login site when its frame loses the form', async () => {
    const s = await submittedFill();
    const first = fakeFrame('c1', 'https://github.com', false);
    navigate(s, 'https://github.com/sessions/two-factor', CODE_FORM, first);
    const second = fakeFrame('c2', 'https://github.com', false);
    s.signin.report(s.guest, second, CODE_FORM);
    expect(flowOf(s)).toMatchObject({ phase: 'code', frame: 'c1' });
    s.signin.report(s.guest, first, NONE_FORMS);
    expect(flowOf(s)).toMatchObject({ phase: 'code', frame: 'c2' });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.pushed.at(-1)?.flow).toMatchObject({ phase: 'code', frame: 'c2' });
  });

  it('a code prompt goes once no code form is left, with no new document; the grant stays', async () => {
    for (const leave of ['the form goes', 'the frame goes'] as const) {
      const s = await submittedFill();
      const code = fakeFrame('c1', 'https://github.com', false);
      navigate(s, 'https://github.com/sessions/two-factor', CODE_FORM, code);
      expect(flowOf(s)?.phase, leave).toBe('code');
      s.signin.report(s.guest, fakeFrame('f2', 'https://github.com', false), LOGIN);
      expect(flowOf(s)?.phase, leave).toBe('code');
      s.guest.path = 'https://github.com/dashboard';
      if (leave === 'the form goes') {
        s.signin.report(s.guest, code, NONE_FORMS);
      } else {
        code.at = null;
        s.signin.movedInPage(7);
      }
      expect(flowOf(s), leave).toBeNull();
      vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
      expect(s.pushed.at(-1)?.flow, leave).toBeNull();
      expect(await grantOf(s), leave).not.toBeNull();
    }
  });

  it('a filled login whose form goes before any submit shows nothing more, and one whose form stays keeps it; the grant stays', async () => {
    const cases: Array<[string, (s: Setup) => void]> = [
      ['no form', (s) => s.signin.report(s.guest, s.frame, NONE_FORMS)],
      ['a code form in its place', (s) => s.signin.report(s.guest, s.frame, CODE_FORM)],
      [
        'the frame is gone',
        (s) => {
          s.frame.at = null;
          s.signin.movedInPage(7);
        },
      ],
    ];
    for (const [name, leave] of cases) {
      const s = setup();
      expect((await loginFill(s)).kind, name).toBe('filled');
      s.signin.report(s.guest, s.frame, LOGIN);
      s.signin.report(s.guest, fakeFrame('f2', 'https://github.com', false), NONE_FORMS);
      expect(flowOf(s)?.phase, name).toBe('filled');
      leave(s);
      expect(s.signin.snapshot(7)?.flow ?? null, name).toBeNull();
      vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
      expect(s.pushed.at(-1)?.flow, name).toBeNull();
      s.signin.report(s.guest, fakeFrame('c1', 'https://github.com', false), CODE_FORM);
      expect(await grantOf(s), name).not.toBeNull();
    }

    const signup = setup();
    signup.signin.report(signup.guest, signup.frame, SIGNUP);
    const reply = signup.signin.call(fillRequest({ itemId: 'gitlab' }));
    await settle();
    frameFilled(signup, signup.frame, ['password']);
    expect((await reply).kind).toBe('filled');
    signup.signin.report(signup.guest, signup.frame, SIGNUP);
    expect(flowOf(signup)?.phase).toBe('filled');
  });

  it("a code form of another site neither ends the watch nor asks; the login site's code form after it asks", async () => {
    const s = await submittedFill();
    // A frame of another site (a captcha, an embed) shows a code-like field while the submitted form stays.
    s.signin.report(s.guest, fakeFrame('x1', 'https://captcha.example', false), CODE_FORM);
    expect(flowOf(s)?.phase).toBe('filled');
    // The page swaps its login form for the code form, in the same document.
    s.signin.report(s.guest, s.frame, CODE_FORM);
    expect(flowOf(s)).toEqual({ phase: 'code', title: 'GitHub', host: 'github.com', frame: 'f1' });
    const reply = s.signin.call(codeRequest({ frame: 'f1' }));
    await settle();
    frameFilled(s, s.frame, ['one-time code']);
    expect(await reply).toEqual({ kind: 'filled', filled: ['one-time code'] });
  });

  it('a code form back after its code fill was submitted ends the code-filled line; the next code needs its own sheet', async () => {
    for (const back of ['the same document', 'a new document'] as const) {
      const s = await submittedFill();
      const code = fakeFrame('c1', 'https://github.com', false);
      navigate(s, 'https://github.com/sessions/two-factor', CODE_FORM, code);
      const filled = s.signin.call(codeRequest());
      await settle();
      frameFilled(s, code, ['one-time code']);
      expect((await filled).kind, back).toBe('filled');
      s.signin.submitted(7, 'c1');
      if (back === 'the same document') {
        // The site did not take the code: its field goes while it checks, and comes back empty.
        s.signin.report(s.guest, code, NONE_FORMS);
        expect(flowOf(s)?.phase, back).toBe('code-filled');
        s.signin.report(s.guest, code, CODE_FORM);
      } else {
        navigate(s, 'https://github.com/sessions/two-factor', CODE_FORM, code);
      }
      expect(flowOf(s), back).toBeNull();
      vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
      expect(s.pushed.at(-1)?.flow, back).toBeNull();
      // The grant's one code went: no Fill code rides it again, before or after the window.
      const reads = s.f.reads();
      expect(await s.signin.call(codeRequest()), back).toEqual({ kind: 'refused', code: 'no-grant' });
      vi.advanceTimersByTime(VERDICT_WINDOW_MS);
      s.signin.report(s.guest, code, CODE_FORM);
      expect(flowOf(s), back).toBeNull();
      expect(s.f.reads(), back).toBe(reads);
      const only = s.signin.call(codeRequest({ step: 'code-only' }));
      await settle();
      frameFilled(s, code, ['one-time code']);
      expect(await only, back).toEqual({ kind: 'filled', filled: ['one-time code'] });
      expect(flowOf(s)?.phase, back).toBe('code-filled');
    }
  });

  it('a new focus at a code field of the frame whose code fill went ends the code-filled line, not one before the submit', async () => {
    const codeAt: FrameField = {
      role: 'code',
      start: true,
      rect: { x: 24, y: 300, width: 320, height: 36 },
      viewport: { width: 1280, height: 800 },
    };
    // A submitted login whose frame shows a code field too: its focus is no answer to a code that went.
    const mixed = setup();
    mixed.signin.report(mixed.guest, mixed.frame, { ...LOGIN, code: true, codeLength: 6 });
    expect((await loginFill(mixed)).kind).toBe('filled');
    mixed.signin.submitted(7, 'f1');
    mixed.signin.field(mixed.guest, mixed.frame, codeAt);
    expect(flowOf(mixed)?.phase).toBe('filled');

    const s = await submittedFill();
    const code = fakeFrame('c1', 'https://github.com', false);
    navigate(s, 'https://github.com/sessions/two-factor', { ...CODE_FORM, login: true }, code);
    const other = fakeFrame('c2', 'https://github.com', false);
    s.signin.report(s.guest, other, CODE_FORM);
    expect(flowOf(s)).toMatchObject({ phase: 'code', frame: 'c1' });
    const filled = s.signin.call(codeRequest());
    await settle();
    frameFilled(s, code, ['one-time code']);
    expect((await filled).kind).toBe('filled');
    // Before the submit, a focus of the field, the fill's own or the person's, is no sign the code was not taken.
    s.signin.field(s.guest, code, codeAt);
    s.signin.field(s.guest, code, { role: null });
    expect(flowOf(s)?.phase).toBe('code-filled');
    s.signin.submitted(7, 'c1');
    // Another frame's code field, a login field's focus, or a move of a focus that went on before: still the line.
    s.signin.field(s.guest, other, codeAt);
    s.signin.field(s.guest, code, { ...codeAt, role: 'username' });
    s.signin.field(s.guest, code, { ...codeAt, start: false });
    expect(flowOf(s)?.phase).toBe('code-filled');
    // The site swapped the field for an empty one within one scan: no forms report tells it, only the new focus.
    s.signin.field(s.guest, code, codeAt);
    expect(flowOf(s)).toBeNull();
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.pushed.at(-1)?.flow).toBeNull();
    // The code that went has its verdict: what the page does next gives none, and the grant's one code went.
    navigate(s, 'https://github.com/', NONE_FORMS, code);
    vi.advanceTimersByTime(SETTLE_MS);
    expect(flowOf(s)).toBeNull();
    s.signin.report(s.guest, code, CODE_FORM);
    const reads = s.f.reads();
    expect(await s.signin.call(codeRequest())).toEqual({ kind: 'refused', code: 'no-grant' });
    expect(s.f.reads()).toBe(reads);
    vi.advanceTimersByTime(VERDICT_WINDOW_MS);
    expect(flowOf(s)).toBeNull();
    const only = s.signin.call(codeRequest({ step: 'code-only' }));
    await settle();
    frameFilled(s, code, ['one-time code']);
    expect(await only).toEqual({ kind: 'filled', filled: ['one-time code'] });
  });

  it('a code form shows nothing once the grant cannot fill the code', async () => {
    const s = await submittedFill();
    vi.setSystemTime(Date.now() + CODE_GRANT_MS);
    navigate(s, 'https://github.com/sessions/two-factor', CODE_FORM, fakeFrame('c1', 'https://github.com', false));
    expect(flowOf(s)).toBeNull();
  });

  it('a page that does nothing readable within the window shows nothing', async () => {
    const s = await submittedFill();
    vi.advanceTimersByTime(VERDICT_WINDOW_MS - 1);
    expect(flowOf(s)?.phase).toBe('filled');
    vi.advanceTimersByTime(1);
    expect(flowOf(s)).toBeNull();
    expect(clearsOf(s.frame)).toEqual([]);
  });

  it('a move within the document to another path counts as leaving it; one within the path does not', async () => {
    const s = await submittedFill();
    s.guest.path = 'https://github.com/login';
    s.signin.movedInPage(7);
    s.signin.report(s.guest, s.frame, NONE_FORMS);
    vi.advanceTimersByTime(SETTLE_MS);
    expect(flowOf(s)?.phase).toBe('filled');

    const moved = await submittedFill();
    moved.guest.path = 'https://github.com/dashboard';
    moved.signin.movedInPage(7);
    vi.advanceTimersByTime(300);
    moved.signin.report(moved.guest, moved.frame, NONE_FORMS);
    vi.advanceTimersByTime(SETTLE_MS - 1);
    expect(flowOf(moved)?.phase).toBe('filled');
    vi.advanceTimersByTime(1);
    expect(flowOf(moved)?.phase).toBe('signed-in');
  });

  it('only a submit from the frame that was filled counts, and none before a fill', async () => {
    const s = setup();
    s.signin.submitted(7, 'f1');
    navigate(s, 'https://github.com/login', LOGIN);
    expect(flowOf(s)).toBeNull();

    const other = setup();
    expect((await loginFill(other)).kind).toBe('filled');
    other.signin.submitted(7, 'f9');
    navigate(other, 'https://github.com/login', LOGIN);
    expect(flowOf(other)).toBeNull();
    expect(clearsOf(other.frame)).toEqual([]);
  });

  it('a page that moves on before the submit gives no verdict', async () => {
    const s = setup();
    expect((await loginFill(s)).kind).toBe('filled');
    navigate(s, 'https://github.com/login', LOGIN);
    s.signin.submitted(7, 'f1');
    navigate(s, 'https://github.com/login', LOGIN);
    vi.advanceTimersByTime(VERDICT_WINDOW_MS);
    expect(flowOf(s)).toBeNull();
    expect(clearsOf(s.frame)).toEqual([]);
  });

  it('Clear, a new fill, or the page going ends the watch', async () => {
    const cleared = await submittedFill();
    await cleared.signin.call({ op: 'clear', guest: 7 });
    navigate(cleared, 'https://github.com/login', LOGIN);
    expect(flowOf(cleared)).toBeNull();
    expect(clearsOf(cleared.frame)).toHaveLength(1);

    const gone = await submittedFill();
    gone.signin.gone(7);
    vi.advanceTimersByTime(VERDICT_WINDOW_MS);
    expect(gone.signin.snapshot(7)).toBeNull();
  });
});

describe('a page that goes to another site', () => {
  it('while the code is still to come shows that the code stays behind, and drops the grant', async () => {
    const s = setup();
    expect((await loginFill(s)).kind).toBe('filled');
    s.guest.main = 'https://evil.test';
    s.guest.path = 'https://evil.test/verify';
    s.signin.navigated(7);
    expect(flowOf(s)).toEqual({ phase: 'left', title: 'GitHub', host: 'github.com' });
    s.signin.report(s.guest, fakeFrame('c1', 'https://evil.test', false), CODE_FORM);
    expect(await grantOf(s)).toBeNull();
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.pushed.at(-1)?.flow?.phase).toBe('left');
  });

  it('shows nothing once the code was filled, or past the grant, or on the same site', async () => {
    const done = setup();
    expect((await loginFill(done)).kind).toBe('filled');
    const code = fakeFrame('c1', 'https://github.com', false);
    done.signin.report(done.guest, code, CODE_FORM);
    const reply = done.signin.call(codeRequest());
    await settle();
    frameFilled(done, code, ['one-time code']);
    expect((await reply).kind).toBe('filled');
    done.guest.main = 'https://evil.test';
    done.signin.navigated(7);
    expect(flowOf(done)).toBeNull();

    const late = setup();
    expect((await loginFill(late)).kind).toBe('filled');
    vi.setSystemTime(Date.now() + CODE_GRANT_MS);
    late.guest.main = 'https://evil.test';
    late.signin.navigated(7);
    expect(flowOf(late)).toBeNull();

    const same = setup();
    expect((await loginFill(same)).kind).toBe('filled');
    same.guest.main = 'https://gist.github.com';
    same.signin.navigated(7);
    expect(flowOf(same)).toBeNull();
    same.signin.report(same.guest, same.frame, LOGIN);
    expect(await grantOf(same)).not.toBeNull();
  });
});

describe('Open in 1Password', () => {
  it('opens the app, once per ask, and answers ok', async () => {
    const s = setup();
    expect(await s.signin.call({ op: 'open-1password' })).toEqual({ kind: 'ok' });
    expect(s.opened).toEqual(['1Password']);
    expect(s.asked).toEqual([]);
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

/** A frame that keeps which channel it was sent and the fill id, never the payload. */
function blindFrame(key: string, at: string | null) {
  const frame = {
    key,
    top: true,
    at,
    sent: [] as Array<{ channel: string; fillId: unknown }>,
    origin: () => frame.at,
    send(channel: string, payload: unknown): boolean {
      if (frame.at === null) return false;
      frame.sent.push({ channel, fillId: (payload as { fillId?: unknown }).fillId });
      return true;
    },
  };
  return frame;
}

describe('MAIN keeps no value (I1)', () => {
  it('once each fill ends, filled, cancelled, unanswered, moved or answered late, no string in the heap is the value 1Password gave', async () => {
    const needles: number[][] = [];
    /** 1Password's answer: a new value each time, known to the test only as char codes. */
    const reveal =
      (late: number) =>
      (request: HelperRequest): Promise<unknown> => {
        const value = randomUUID();
        needles.push(Array.from(value, (ch) => ch.charCodeAt(0)));
        const reply =
          request.op === 'reveal-code'
            ? { kind: 'code-secret', code: value }
            : { kind: 'login-secret', username: 'octo', password: value };
        return late === 0 ? Promise.resolve(reply) : new Promise((resolve) => setTimeout(() => resolve(reply), late));
      };
    const run = async (late: number, end: (s: Setup, frame: ReturnType<typeof blindFrame>) => Promise<PeekReply>) => {
      const s = setup(reveal(late));
      const frame = blindFrame('b1', 'https://github.com');
      s.signin.report(s.guest, frame, LOGIN);
      return { reply: await end(s, frame), s, frame };
    };
    const answer = (s: Setup, frame: ReturnType<typeof blindFrame>, filled: FilledPart[]): void => {
      const fillId = frame.sent.at(-1)?.fillId;
      if (typeof fillId !== 'string') throw new Error('the frame got no fill');
      s.signin.frameAnswer(7, frame.key, { fillId, filled });
    };

    const filled = await run(0, async (s, frame) => {
      const reply = s.signin.call(fillRequest({ frame: 'b1' }));
      await settle();
      answer(s, frame, ['username', 'password']);
      return reply;
    });
    expect(filled.reply.kind).toBe('filled');
    const code = blindFrame('b2', 'https://github.com');
    filled.s.signin.report(filled.s.guest, code, CODE_FORM);
    const codeReply = filled.s.signin.call(codeRequest({ frame: 'b2' }));
    await settle();
    answer(filled.s, code, ['one-time code']);
    expect((await codeReply).kind).toBe('filled');

    const cancelled = await run(0, async (s) => {
      const reply = s.signin.call(fillRequest({ frame: 'b1' }));
      await settle();
      void s.signin.call({ op: 'cancel', guest: 7 });
      return reply;
    });
    const unanswered = await run(0, async (s) => {
      const reply = s.signin.call(fillRequest({ frame: 'b1' }));
      await settle();
      vi.advanceTimersByTime(FRAME_ANSWER_MS);
      return reply;
    });
    const moved = await run(0, async (s, frame) => {
      const reply = s.signin.call(fillRequest({ frame: 'b1' }));
      frame.at = 'https://evil.test';
      return reply;
    });
    const late = await run(1_000, async (s) => {
      const reply = s.signin.call(fillRequest({ frame: 'b1' }));
      await settle();
      void s.signin.call({ op: 'cancel', guest: 7 });
      const ended = await reply;
      vi.advanceTimersByTime(1_000);
      await settle();
      return ended;
    });
    expect([cancelled, unanswered, moved, late].map(({ reply }) => reply)).toEqual([
      { kind: 'refused', code: 'cancelled' },
      { kind: 'refused', code: 'no-frame' },
      { kind: 'refused', code: 'frame-moved' },
      { kind: 'refused', code: 'cancelled' },
    ]);
    expect(late.s.logs).toEqual([PEEK_LOG.lateAnswer]);
    expect(needles).toHaveLength(6);

    // A value the test still holds is found, so a value MAIN kept would be too.
    const control = randomUUID();
    const controlCodes = Array.from(control, (ch) => ch.charCodeAt(0));
    expect(await heapHolds([...needles, controlCodes])).toEqual([needles.length]);
    expect(control).toHaveLength(36);
  });
});

describe('the snapshots of a fill', () => {
  it('every one is read by MAIN and by the page, and none holds a value', async () => {
    const s = setup();
    s.f.hold();
    const refusedFill = s.signin.call(fillRequest());
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    vi.advanceTimersByTime(FILL_WAIT_MS);
    await refusedFill;
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    s.f.release();
    await settle();
    await loginFill(s);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const code = fakeFrame('c1', 'https://github.com', false);
    s.signin.report(s.guest, code, CODE_FORM);
    const codeReply = s.signin.call(codeRequest());
    await settle();
    frameFilled(s, code, ['one-time code']);
    await codeReply;
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.pushed.map((one) => one.flow?.phase ?? null)).toEqual(['waiting', 'refused', 'filled', 'code-filled']);
    for (const snapshot of s.pushed) {
      expect(readPeekSnapshot(structuredClone(snapshot))).toEqual(snapshot);
      expect(PageTypes.readPeekSnapshot(structuredClone(snapshot))).toEqual(snapshot);
    }
    expect(JSON.stringify(s.pushed)).not.toContain('S3CRET');
  });
});

describe('the peek wire', () => {
  it('reads a request with exactly its keys', () => {
    const good: PeekRequest[] = [
      { op: 'targets' },
      { op: 'open-1password' },
      { op: 'cancel', guest: 7 },
      { op: 'cancel-fill', guest: 7, owner: 'person' },
      { op: 'cancel-fill', guest: 7, owner: 'agent:session-1' },
      { op: 'clear', guest: 7 },
      { op: 'clear-cancelled', guest: 7 },
      { op: 'drop-grant', owner: 'agent:session-1' },
      { op: 'drop-grant', owner: 'person' },
      fillRequest(),
      fillRequest({ step: 'code', owner: 'agent:session-1', title: '' }),
      fillRequest({ step: 'code-only' }),
    ];
    for (const request of good) expect(readPeekRequest(structuredClone(request))).toEqual(request);
    for (const bad of [
      null,
      { op: 'targets', guest: 1 },
      { op: 'open-1password', itemId: 'github' },
      { op: 'cancel' },
      { op: 'cancel', guest: 0 },
      { op: 'cancel', guest: 7, owner: 'person' },
      { op: 'cancel-fill', guest: 7 },
      { op: 'cancel-fill', guest: 7, owner: 'agent:' },
      { op: 'cancel-fill', guest: 7, owner: 'person', extra: 1 },
      { op: 'drop-grant' },
      { op: 'drop-grant', owner: 'agent:' },
      { op: 'drop-grant', owner: 'agent:session-1', guest: 7 },
      { op: 'clear', guest: 1.5 },
      { op: 'clear-cancelled', guest: 7, cancelled: true },
      { op: 'reveal-login' },
      { ...fillRequest(), extra: 1 },
      { ...fillRequest(), password: PASSWORD },
      fillRequest({ owner: 'agent:' as PeekOwner }),
      fillRequest({ owner: `agent:${'s'.repeat(129)}` as PeekOwner }),
      fillRequest({ owner: 'someone' as PeekOwner }),
      fillRequest({ step: 'new-password' as 'login' }),
      fillRequest({ frame: '' }),
      fillRequest({ frame: 'f'.repeat(65) }),
      fillRequest({ origin: '' }),
      fillRequest({ account: '' }),
      fillRequest({ itemId: 'i\n1' }),
      fillRequest({ title: 't'.repeat(PEEK_TITLE_MAX + 1) }),
      fillRequest({ guest: -1 }),
      fillRequest({ until: -1 }),
      fillRequest({ until: 1.5 }),
      fillRequest({ until: '1' as unknown as number }),
      (({ until: _until, ...rest }) => rest)(fillRequest()),
    ]) {
      expect(readPeekRequest(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it('knows every code the page knows', () => {
    const codes: Record<PeekCode, true> = {
      'link-off': true,
      channel: true,
      expired: true,
      'rate-limited': true,
      refused: true,
      'not-found': true,
      'not-for-site': true,
      'not-https': true,
      'no-field': true,
      'not-allowed': true,
      unchanged: true,
      busy: true,
      'timed-out': true,
      failed: true,
      off: true,
      'no-guest': true,
      'no-frame': true,
      'frame-moved': true,
      'no-form': true,
      'get-form': true,
      'no-grant': true,
      cancelled: true,
    };
    for (const code of [...Object.keys(codes), 'nope', 'toString', '']) {
      expect(PageTypes.isPeekCode(code), code).toBe(isPeekCode(code));
    }
    expect(Object.keys(codes).every(isPeekCode)).toBe(true);
  });
});

/** GitHub's sign-in form as the real frame preload sees it. */
const GITHUB_FIELDS: FieldInfo[] = [
  {
    type: 'text',
    secret: false,
    autocomplete: 'username',
    name: 'login',
    id: 'login_field',
    label: 'Username or email address',
    placeholder: '',
    maxLength: -1,
    visible: true,
    readOnly: false,
    disabled: false,
    form: 0,
    getForm: false,
  },
  {
    type: 'password',
    secret: true,
    autocomplete: 'current-password',
    name: 'password',
    id: 'password',
    label: 'Password',
    placeholder: '',
    maxLength: -1,
    visible: true,
    readOnly: false,
    disabled: false,
    form: 0,
    getForm: false,
  },
];

/** The real helper behind the real host, whose child is played in this process, feeding the real coordinator. */
function seam() {
  const f = fakeSdk();
  const hostLogs: string[] = [];
  const host = createOnePasswordHost({
    spawn: (events) => {
      const port = helperPort(f.helper, (answer) => events.onMessage(structuredClone(answer)));
      return {
        postMessage(message: unknown): void {
          port(structuredClone(message));
        },
        kill(): void {},
      };
    },
    now: () => Date.now(),
    delay: (fn, ms) => {
      const timer = setTimeout(fn, ms);
      return () => clearTimeout(timer);
    },
    log: (line) => hostLogs.push(line),
    // As `src/main/index.ts` wires it.
    forgot: (account) => signin.forgot(account),
  });
  const pushed: PeekSnapshot[] = [];
  const logs: string[] = [];
  const signin = createPeekSignin({
    helper: (request, cancel) => host.call(request, cancel),
    now: () => Date.now(),
    delay: (fn, ms) => {
      const timer = setTimeout(fn, ms);
      return () => clearTimeout(timer);
    },
    push: (snapshot) => {
      pushed.push(structuredClone(snapshot));
    },
    pushField: () => {},
    log: (line) => logs.push(line),
    openApp: () => {
      throw new Error('no fill opens 1Password');
    },
  });
  made.push({ signin, logs });
  const guest = fakeGuest(7);
  const frame = fakeFrame('f1', 'https://github.com');
  return { f, host, hostLogs, signin, pushed, logs, guest, frame };
}

describe('the seam: helper, host, coordinator and frame', () => {
  it("the frame gets the login once, the real frame preload plans it into GitHub's form, and nothing else holds it", async () => {
    const s = seam();
    const frameCode = loadFramePreload();
    const forms = frameCode.formsReport(GITHUB_FIELDS);
    s.signin.report(s.guest, s.frame, forms);
    const reply = s.signin.call(fillRequest());
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    await settle();

    expect(s.frame.sent.map((one) => one.channel)).toEqual([FRAME_FILL_CHANNEL]);
    const fill = frameCode.readFrameFill(structuredClone(s.frame.sent[0]?.payload));
    if (fill === null) throw new Error('the frame refused the fill');
    const plan = frameCode.planFill(GITHUB_FIELDS, fill.target, frameCode.partsOf(fill));
    expect(plan).toEqual([
      { index: 0, part: 'username' },
      { index: 1, part: 'password' },
    ]);
    expect(frameCode.fillTexts(plan, fill)).toEqual([
      { index: 0, text: 'octo' },
      { index: 1, text: PASSWORD },
    ]);
    const answer = readFrameFilled(structuredClone(frameCode.fillAnswer(fill.fillId, plan)));
    if (answer === null) throw new Error('MAIN refused the answer');
    s.signin.frameAnswer(7, 'f1', answer);
    const filled = await reply;
    expect(filled).toEqual({ kind: 'filled', filled: ['username', 'password'] });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const targets = await s.signin.call({ op: 'targets' });

    expect(s.signin.heldValues()).toBe(0);
    for (const text of [filled, targets, s.pushed, s.logs, s.hostLogs].map((one) => JSON.stringify(one))) {
      expect(text).not.toContain(PASSWORD);
      expect(text).not.toContain('S3CRET');
    }
    expect(s.pushed.map((one) => one.flow?.phase)).toEqual(['waiting', 'filled']);
    s.host.dispose();
  });

  it('a fill stopped while its reveal waits in the helper reads no item: queued, or while its client is made', async () => {
    const stops: Array<[string, (s: ReturnType<typeof seam>) => Promise<unknown>, string]> = [
      ['a Cancel', (s) => s.signin.call({ op: 'cancel', guest: 7 }), 'cancelled'],
      [
        'a peer taking the session',
        (s) => s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'agent:s1' }),
        'cancelled',
      ],
      ['the page moving on', (s) => Promise.resolve(s.signin.navigated(7)), 'frame-moved'],
    ];
    for (const queued of [true, false]) {
      for (const [how, stop, code] of stops) {
        const s = seam();
        s.signin.report(s.guest, s.frame, LOGIN);
        s.f.hold();
        // Another call holds the helper's one SDK slot, or the reveal itself waits for 1Password to make the client.
        const before = queued ? s.host.call({ op: 'vaults', account: 'Personal' }) : null;
        const reply = s.signin.call(fillRequest({ owner: 'agent:s1' }));
        await settle();
        await stop(s);
        expect(await reply, `${how} queued=${String(queued)}`).toEqual({ kind: 'refused', code });
        s.f.release();
        await before;
        for (let i = 0; i < 5; i += 1) await settle();
        expect(s.f.reads(), `${how} queued=${String(queued)}`).toBe(0);
        expect(s.frame.sent.filter((one) => one.channel === FRAME_FILL_CHANNEL)).toEqual([]);
        s.host.dispose();
      }
    }
  });

  it('a Remove of the account while its reveal waits fills nothing: queued, or while 1Password reads the item', async () => {
    for (const reading of [false, true]) {
      const s = seam();
      s.signin.report(s.guest, s.frame, LOGIN);
      // The account's client is made; while 1Password reads, the reveal holds its one SDK slot.
      if (reading) await s.host.call({ op: 'vaults', account: 'Personal' });
      s.f.hold();
      const before = reading ? null : s.host.call({ op: 'vaults', account: 'Personal' });
      const reply = s.signin.call(fillRequest());
      await settle();
      const forget = s.host.call({ op: 'forget', account: 'Personal' });
      s.f.release();
      await before;
      for (let i = 0; i < 5; i += 1) await settle();
      expect(s.frame.sent, `reading=${String(reading)}`).toEqual([]);
      expect(s.f.reads(), `reading=${String(reading)}`).toBe(reading ? 1 : 0);
      expect(await forget).toEqual({ kind: 'ok' });
      vi.advanceTimersByTime(FRAME_ANSWER_MS);
      expect(await reply, `reading=${String(reading)}`).toEqual({ kind: 'refused', code: 'cancelled' });
      s.host.dispose();
    }
  });

  it('an item that lists another site fills nothing', async () => {
    const s = seam();
    s.signin.report(s.guest, s.frame, LOGIN);
    expect(await s.signin.call(fillRequest({ itemId: 'linear' }))).toEqual({ kind: 'refused', code: 'not-for-site' });
    expect(s.frame.sent).toEqual([]);
    s.host.dispose();
  });
});
