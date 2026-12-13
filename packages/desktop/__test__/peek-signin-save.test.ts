/**
 * The save half of MAIN's Peek sign-in coordinator (`src/main/peek-signin.ts`), with a scripted helper, fake frames and
 * guests, and fake timers: capture off drops a typed submit on arrival, a held login lives at most two minutes and only
 * while the page stays on its site, Save and Update send its password to the helper and keep nothing, and Make asks the
 * frame for its username, has the helper make and save a password, and fills the sign-up form. No snapshot or reply
 * holds the password.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { readPeekReply } from '../../dashboard/src/onepassword/peek-types.js';
import {
  createPeekSignin,
  type FrameHandle,
  type GuestHandle,
  loginTitle,
  PEEK_LOG,
  type PeekSignin,
} from '../src/main/peek-signin.js';
import {
  FILL_WAIT_MS,
  FRAME_ANSWER_MS,
  FRAME_ASK_USERNAME_CHANNEL,
  FRAME_CLEAR_CHANNEL,
  FRAME_FILL_CHANNEL,
  type FrameForms,
  type FrameSubmit,
  type PeekReply,
  type PeekRequest,
  readPeekRequest,
  readPeekSnapshot,
  SAVE_WAIT_MS,
  TYPED_HOLD_MS,
  USERNAME_ASK_MS,
} from '../src/onepassword/peek-protocol.js';
import type { HelperRequest } from '../src/onepassword/protocol.js';

const TYPED = 'S3CRET-typed-5e1a';
const MADE = 'S3CRET-made-90b2';

interface FakeFrame extends FrameHandle {
  at: string | null;
  sent: Array<{ channel: string; payload: unknown }>;
}

function fakeFrame(key: string, at: string | null): FakeFrame {
  const frame: FakeFrame = {
    key,
    top: true,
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
  live: boolean;
}

function fakeGuest(id: number, main: string | null): FakeGuest {
  const guest: FakeGuest = {
    id,
    main,
    live: true,
    title: () => 'Sign in',
    mainOrigin: () => guest.main,
    mainPath: () => (guest.main === null ? null : '/login'),
    alive: () => guest.live,
  };
  return guest;
}

const LOGIN: FrameForms = { v: 1, login: true, code: false, signup: false, signupGet: false, codeLength: null };
const SIGNUP: FrameForms = { v: 1, login: false, code: false, signup: true, signupGet: false, codeLength: null };

const SUBMIT: FrameSubmit = { kind: 'login', username: 'octo', password: TYPED };

/** What the helper answers each op by default. */
function answerOf(request: HelperRequest): unknown {
  switch (request.op) {
    case 'create-login':
      return { kind: 'created', vaultId: 'v1', itemId: 'new1', vault: 'Personal' };
    case 'make-login':
      return { kind: 'made', vaultId: 'v1', itemId: 'new1', vault: 'Personal', password: MADE };
    case 'update-password':
      return { kind: 'ok' };
    default:
      return { kind: 'code', code: 'failed' };
  }
}

const ALLOWED_LOG_LINES: readonly string[] = Object.values(PEEK_LOG);
let made: Array<{ signin: PeekSignin; logs: string[] }> = [];

function setup(origin = 'https://github.com', forms: FrameForms = LOGIN) {
  const asked: HelperRequest[] = [];
  const logs: string[] = [];
  const pushed: unknown[] = [];
  let answer: (request: HelperRequest) => Promise<unknown> = (request) => Promise.resolve(answerOf(request));
  const signin = createPeekSignin({
    helper: (request) => {
      asked.push(structuredClone(request));
      return answer(request);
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
    openApp: () => {},
  });
  made.push({ signin, logs });
  const guest = fakeGuest(7, origin);
  const frame = fakeFrame('f1', origin);
  signin.report(guest, frame, forms);
  return {
    signin,
    asked,
    pushed,
    guest,
    frame,
    /** The helper answers the next calls this way. */
    answer(next: (request: HelperRequest) => Promise<unknown>): void {
      answer = next;
    },
    capture: (on: boolean, neverSave: string[] = []): Promise<PeekReply> =>
      signin.call({ op: 'capture', on, neverSave }),
    submit: (submit: FrameSubmit = SUBMIT): void => signin.typedSubmit(guest, frame, submit),
    /** Save, of the login the page holds now unless `until` names another. */
    save: (vaultId: string | null = null, until = signin.snapshot(7)?.typed?.until ?? 0): Promise<PeekReply> =>
      signin.call({ op: 'save', guest: 7, account: 'Personal', vaultId, until }),
  };
}

type Setup = ReturnType<typeof setup>;

async function settle(): Promise<void> {
  for (let i = 0; i < 100; i += 1) await Promise.resolve();
}

const typedOf = (s: Setup) => s.signin.snapshot(7)?.typed ?? null;

beforeEach(() => {
  vi.useFakeTimers();
  made = [];
});

afterEach(() => {
  for (const { signin, logs } of made) {
    expect(signin.heldValues()).toBe(0);
    for (const line of logs) expect(ALLOWED_LOG_LINES).toContain(line);
  }
  vi.useRealTimers();
});

describe('capture', () => {
  it('drops a typed submit on arrival until the Control Panel turns it on, while off, and for a never-save site', async () => {
    const never = setup();
    never.submit();
    expect(never.signin.heldValues()).toBe(0);
    expect(typedOf(never)).toBeNull();

    const off = setup();
    expect(await off.capture(false)).toEqual({ kind: 'ok' });
    off.submit();
    expect(off.signin.heldValues()).toBe(0);

    const listed = setup('https://www.github.com');
    await listed.capture(true, ['github.com']);
    listed.submit();
    expect(listed.signin.heldValues()).toBe(0);

    const local = setup('http://localhost:3000');
    await local.capture(true, ['http://localhost:3000']);
    local.submit();
    expect(local.signin.heldValues()).toBe(0);
  });

  it('drops a submit from a frame that is not on a fillable origin, or of a guest that is gone', async () => {
    const s = setup();
    await s.capture(true);
    s.signin.typedSubmit(s.guest, fakeFrame('f2', 'http://github.com'), SUBMIT);
    s.signin.typedSubmit(s.guest, fakeFrame('f3', null), SUBMIT);
    expect(s.signin.heldValues()).toBe(0);
    s.guest.live = false;
    s.submit();
    expect(s.signin.heldValues()).toBe(0);
  });

  it('turned off, or with the site added to never-save, drops what it held', async () => {
    const s = setup();
    await s.capture(true);
    s.submit();
    expect(s.signin.heldValues()).toBe(1);
    await s.capture(true, ['github.com']);
    expect(s.signin.heldValues()).toBe(0);
    await s.capture(true);
    s.submit();
    await s.capture(false);
    expect(s.signin.heldValues()).toBe(0);
  });
});

describe('a held typed login', () => {
  it('shows where it was typed and the username, never the password, and goes after two minutes', async () => {
    const s = setup();
    await s.capture(true);
    s.submit();
    const until = Date.now() + TYPED_HOLD_MS;
    expect(s.signin.heldValues()).toBe(1);
    const snapshot = s.signin.snapshot(7);
    expect(snapshot?.typed).toEqual({ host: 'github.com', username: 'octo', until });
    expect(readPeekSnapshot(structuredClone(snapshot))).toEqual(snapshot);
    const typed = await s.signin.call({ op: 'typed', guest: 7 });
    expect(typed).toEqual({
      kind: 'typed',
      typed: { origin: 'https://github.com', host: 'github.com', username: 'octo', until },
    });
    expect(readPeekReply(structuredClone(typed))).toEqual(typed);
    vi.advanceTimersByTime(TYPED_HOLD_MS - 1);
    expect(s.signin.heldValues()).toBe(1);
    vi.advanceTimersByTime(1);
    expect(s.signin.heldValues()).toBe(0);
    expect(typedOf(s)).toBeNull();
    expect(await s.signin.call({ op: 'typed', guest: 7 })).toEqual({ kind: 'typed', typed: null });
    expect(JSON.stringify([s.pushed, snapshot, typed])).not.toContain(TYPED);
  });

  it('goes by the clock past its two minutes, before its timer ran', async () => {
    const expired = async (): Promise<{ s: Setup; shown: number }> => {
      const s = setup();
      await s.capture(true);
      s.submit();
      const shown = typedOf(s)?.until ?? 0;
      vi.setSystemTime(Date.now() + TYPED_HOLD_MS);
      return { s, shown };
    };

    const saved = await expired();
    expect(await saved.s.save(null, saved.shown)).toEqual({ kind: 'refused', code: 'timed-out' });
    expect(saved.s.asked).toEqual([]);
    expect(saved.s.signin.heldValues()).toBe(0);

    const updated = await expired();
    expect(
      await updated.s.signin.call({
        op: 'update',
        guest: 7,
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'i1',
        until: updated.shown,
      }),
    ).toEqual({ kind: 'refused', code: 'timed-out' });
    expect(updated.s.asked).toEqual([]);

    const read = await expired();
    expect(await read.s.signin.call({ op: 'typed', guest: 7 })).toEqual({ kind: 'typed', typed: null });
    expect(typedOf(read.s)).toBeNull();

    const counted = await expired();
    expect(counted.s.signin.heldValues()).toBe(0);
  });

  it('is one per page: a later submit takes its place', async () => {
    const s = setup();
    await s.capture(true);
    s.submit();
    s.submit({ kind: 'login', username: null, password: 'S3CRET-second' });
    expect(s.signin.heldValues()).toBe(1);
    expect(typedOf(s)?.username).toBeNull();
    await s.save();
    expect(s.asked.map((one) => (one.op === 'create-login' ? one.password : null))).toEqual(['S3CRET-second']);
  });

  it('is saved only while it is the one the person was shown: a later submit in its place is not', async () => {
    const s = setup();
    await s.capture(true);
    s.submit();
    const shown = typedOf(s)?.until ?? 0;
    vi.advanceTimersByTime(1);
    const other = fakeFrame('f2', 'https://evil.test');
    s.signin.typedSubmit(s.guest, other, { kind: 'login', username: 'mallory', password: 'S3CRET-other' });
    expect(typedOf(s)).toEqual({ host: 'evil.test', username: 'mallory', until: shown + 1 });
    expect(await s.save(null, shown)).toEqual({ kind: 'refused', code: 'timed-out' });
    expect(
      await s.signin.call({ op: 'update', guest: 7, account: 'Personal', vaultId: 'v1', itemId: 'i1', until: shown }),
    ).toEqual({ kind: 'refused', code: 'timed-out' });
    expect(s.asked).toEqual([]);
    // Nothing was taken: the later one is still offered.
    expect(s.signin.heldValues()).toBe(1);
    s.signin.gone(7);
  });

  it('stays while the page moves within its site, and goes when it leaves the site, the page goes, or Not now', async () => {
    const s = setup();
    await s.capture(true);
    s.submit();
    s.guest.main = 'https://gist.github.com';
    s.signin.navigated(7);
    expect(s.signin.heldValues()).toBe(1);
    s.guest.main = 'https://gitlab.com';
    s.signin.navigated(7);
    expect(s.signin.heldValues()).toBe(0);

    const t = setup();
    await t.capture(true);
    t.submit();
    t.signin.gone(7);
    expect(t.signin.heldValues()).toBe(0);

    const u = setup();
    await u.capture(true);
    u.submit();
    const shown = typedOf(u)?.until ?? 0;
    expect(await u.signin.call({ op: 'drop-typed', guest: 7, until: shown })).toEqual({ kind: 'ok' });
    expect(u.signin.heldValues()).toBe(0);
    expect(typedOf(u)).toBeNull();
  });

  it('stays on Not now or Never for the hold the line showed when a later submit took its place', async () => {
    const s = setup();
    await s.capture(true);
    s.submit();
    const shown = typedOf(s)?.until ?? 0;
    vi.advanceTimersByTime(1);
    s.signin.typedSubmit(s.guest, fakeFrame('f2', 'https://gitlab.com'), {
      kind: 'login',
      username: 'other',
      password: 'S3CRET-other',
    });
    expect(await s.signin.call({ op: 'drop-typed', guest: 7, until: shown })).toEqual({ kind: 'ok' });
    expect(typedOf(s)).toEqual({ host: 'gitlab.com', username: 'other', until: shown + 1 });
    expect(s.signin.heldValues()).toBe(1);
    s.signin.gone(7);
  });
});

describe('save and update', () => {
  it('sends the held login to the helper as a new login named for the site, and keeps nothing', async () => {
    const s = setup('https://www.github.com');
    await s.capture(true);
    s.submit();
    const reply = s.save();
    expect(s.signin.heldValues()).toBe(0);
    expect(typedOf(s)).toBeNull();
    expect(await reply).toEqual({
      kind: 'saved',
      saved: {
        vaultId: 'v1',
        itemId: 'new1',
        vault: 'Personal',
        title: 'github.com',
        username: 'octo',
        url: 'https://www.github.com',
      },
    });
    expect(s.asked).toEqual([
      {
        op: 'create-login',
        account: 'Personal',
        vaultId: null,
        title: 'github.com',
        username: 'octo',
        password: TYPED,
        url: 'https://www.github.com',
      },
    ]);
    expect(readPeekReply(structuredClone(await reply))).toEqual(await reply);
    expect(JSON.stringify(await reply)).not.toContain(TYPED);
  });

  it('drops the held login when the save fails too, and a second press finds nothing', async () => {
    for (const failure of [
      () => Promise.resolve({ kind: 'code', code: 'not-found' }),
      // The helper host's answer to a save that found the helper retired and not yet gone: it never reached 1Password.
      () => Promise.resolve({ kind: 'stopped', message: 'The 1Password helper stopped.' }),
      () => Promise.reject(new Error(TYPED)),
      () => Promise.resolve({ kind: 'created', vaultId: 'v1', itemId: '', vault: 'Personal' }),
      () => Promise.resolve({ kind: 'made', vaultId: 'v1', itemId: 'i', vault: 'P', password: TYPED }),
    ]) {
      const s = setup();
      await s.capture(true);
      s.submit();
      s.answer(failure);
      const until = typedOf(s)?.until ?? 0;
      const reply = await s.save('v2', until);
      expect(reply.kind).toBe('refused');
      expect(JSON.stringify(reply)).not.toContain(TYPED);
      expect(s.signin.heldValues()).toBe(0);
      expect(await s.save('v2', until)).toEqual({ kind: 'refused', code: 'timed-out' });
      expect(s.asked).toHaveLength(1);
    }
  });

  it("waits for 1Password's answer however long it takes, as 1Password may save the login meanwhile", async () => {
    const s = setup();
    await s.capture(true);
    s.submit();
    let release: () => void = () => {};
    s.answer((request) => new Promise((resolve) => (release = () => resolve(answerOf(request)))));
    let answered: PeekReply | null = null;
    const reply = s.save().then((one) => (answered = one));
    vi.advanceTimersByTime(FILL_WAIT_MS + TYPED_HOLD_MS);
    await settle();
    expect(answered).toBeNull();
    release();
    expect(await reply).toEqual(expect.objectContaining({ kind: 'saved' }));
  });

  it('answers lost, never a failure, past the save wait the helper host never lets pass', async () => {
    const s = setup();
    await s.capture(true);
    s.submit();
    s.answer(() => new Promise(() => {}));
    const reply = s.save();
    vi.advanceTimersByTime(SAVE_WAIT_MS);
    expect(await reply).toEqual({ kind: 'lost' });
    expect(await s.signin.call({ op: 'save', guest: 8, account: 'Personal', vaultId: null, until: 0 })).toEqual({
      kind: 'refused',
      code: 'no-guest',
    });
  });

  it('answers lost, never a failure, when the helper host says the helper went after it took the save or update', async () => {
    const lost = (): Promise<unknown> => Promise.resolve({ kind: 'lost' });
    const saving = setup();
    await saving.capture(true);
    saving.submit();
    saving.answer(lost);
    const saved = await saving.save();
    expect(saved).toEqual({ kind: 'lost' });
    expect(readPeekReply(structuredClone(saved))).toEqual({ kind: 'lost' });
    expect(saving.asked).toEqual([expect.objectContaining({ op: 'create-login' })]);
    // Taken, as for any save sent: a second Save has nothing to send.
    expect(typedOf(saving)).toBeNull();

    const updating = setup();
    await updating.capture(true);
    updating.submit();
    updating.answer(lost);
    const held = typedOf(updating)?.until ?? 0;
    expect(
      await updating.signin.call({
        op: 'update',
        guest: 7,
        account: 'P',
        vaultId: 'v1',
        itemId: 'github',
        until: held,
      }),
    ).toEqual({ kind: 'lost' });
    // A lost answer with more in it is no lost answer.
    const odd = setup();
    await odd.capture(true);
    odd.submit();
    odd.answer(() => Promise.resolve({ kind: 'lost', vaultId: 'v1' }));
    expect(await odd.save()).toEqual({ kind: 'refused', code: 'failed' });
  });

  it('update writes the held password into the named item for the origin it was typed at', async () => {
    const s = setup();
    await s.capture(true);
    s.submit();
    const until = typedOf(s)?.until ?? 0;
    const reply = await s.signin.call({
      op: 'update',
      guest: 7,
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      until,
    });
    expect(reply).toEqual({ kind: 'ok' });
    expect(s.asked).toEqual([
      {
        op: 'update-password',
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'github',
        password: TYPED,
        origin: 'https://github.com',
      },
    ]);
    const t = setup();
    await t.capture(true);
    t.submit();
    t.answer(() => Promise.resolve({ kind: 'code', code: 'not-allowed' }));
    const held = typedOf(t)?.until ?? 0;
    expect(
      await t.signin.call({ op: 'update', guest: 7, account: 'P', vaultId: 'v1', itemId: 'github', until: held }),
    ).toEqual({
      kind: 'refused',
      code: 'not-allowed',
    });
    expect(t.signin.heldValues()).toBe(0);
  });

  it('names a login for its host past a leading www.', () => {
    expect(loginTitle('www.example.com')).toBe('example.com');
    expect(loginTitle('example.com')).toBe('example.com');
    expect(loginTitle('localhost')).toBe('localhost');
    expect(loginTitle('www.')).toBe('www.');
  });
});

type MakeRequest = Extract<PeekRequest, { op: 'make' }>;
const MAKE: MakeRequest = {
  op: 'make',
  guest: 7,
  frame: 'f1',
  origin: 'https://github.com',
  account: 'Personal',
  vaultId: null,
};

function asksOf(frame: FakeFrame) {
  return frame.sent.filter((one) => one.channel === FRAME_ASK_USERNAME_CHANNEL).map((one) => one.payload);
}

function fillsOf(frame: FakeFrame) {
  return frame.sent.filter((one) => one.channel === FRAME_FILL_CHANNEL).map((one) => one.payload);
}

describe('make', () => {
  it('asks the frame for its username, has the helper make and save a password, and fills the sign-up form', async () => {
    const s = setup('https://github.com', SIGNUP);
    const reply = s.signin.call(MAKE);
    await settle();
    expect(asksOf(s.frame)).toEqual([{ fillId: 'p1' }]);
    s.signin.frameUsername(7, 'f1', { fillId: 'p1', username: 'me@example.com' });
    await settle();
    expect(s.asked).toEqual([
      {
        op: 'make-login',
        account: 'Personal',
        vaultId: null,
        title: 'github.com',
        username: 'me@example.com',
        url: 'https://github.com',
      },
    ]);
    expect(fillsOf(s.frame)).toEqual([
      {
        fillId: 'p1',
        origin: 'https://github.com',
        target: 'new-password',
        username: null,
        password: MADE,
        code: null,
        until: Date.now() + FRAME_ANSWER_MS,
      },
    ]);
    expect(s.signin.heldValues()).toBe(0);
    s.signin.frameAnswer(7, 'f1', { fillId: 'p1', filled: ['password'] });
    const answer = await reply;
    expect(answer).toEqual({
      kind: 'made',
      saved: {
        vaultId: 'v1',
        itemId: 'new1',
        vault: 'Personal',
        title: 'github.com',
        username: 'me@example.com',
        url: 'https://github.com',
      },
      code: null,
    });
    expect(readPeekReply(structuredClone(answer))).toEqual(answer);
    expect(JSON.stringify(answer)).not.toContain(MADE);
  });

  it('goes on with no username when the frame does not answer in time, and drops an answer for another fill', async () => {
    const s = setup('https://github.com', SIGNUP);
    const reply = s.signin.call(MAKE);
    await settle();
    s.signin.frameUsername(7, 'f2', { fillId: 'p1', username: 'wrong-frame' });
    s.signin.frameUsername(7, 'f1', { fillId: 'p9', username: 'wrong-fill' });
    vi.advanceTimersByTime(USERNAME_ASK_MS);
    await settle();
    expect(s.asked).toEqual([expect.objectContaining({ op: 'make-login', username: null })]);
    s.signin.frameAnswer(7, 'f1', { fillId: 'p1', filled: ['password'] });
    expect((await reply).kind).toBe('made');
  });

  it('answers where the login was saved, and clears the form, when the frame did not take the password', async () => {
    const s = setup('https://github.com', SIGNUP);
    const reply = s.signin.call(MAKE);
    await settle();
    s.signin.frameUsername(7, 'f1', { fillId: 'p1', username: null });
    await settle();
    s.signin.frameAnswer(7, 'f1', { fillId: 'p1', refused: 'no-field' });
    const answer = await reply;
    expect(answer).toEqual(expect.objectContaining({ kind: 'made', code: 'no-form' }));
    expect(s.frame.sent.at(-1)).toEqual({ channel: FRAME_CLEAR_CHANNEL, payload: { fillId: 'p1' } });

    const quiet = setup('https://github.com', SIGNUP);
    const unanswered = quiet.signin.call(MAKE);
    await settle();
    quiet.signin.frameUsername(7, 'f1', { fillId: 'p1', username: null });
    await settle();
    vi.advanceTimersByTime(FRAME_ANSWER_MS);
    expect(await unanswered).toEqual(expect.objectContaining({ kind: 'made', code: 'no-frame' }));
  });

  it('sends no password to a frame that moved while 1Password made it', async () => {
    const s = setup('https://github.com', SIGNUP);
    let release: (value: unknown) => void = () => {};
    s.answer((request) => new Promise((resolve) => (release = () => resolve(answerOf(request)))));
    const reply = s.signin.call(MAKE);
    await settle();
    s.signin.frameUsername(7, 'f1', { fillId: 'p1', username: null });
    await settle();
    s.frame.at = 'https://evil.test';
    release(null);
    expect(await reply).toEqual(expect.objectContaining({ kind: 'made', code: 'frame-moved' }));
    expect(fillsOf(s.frame)).toEqual([]);
  });

  it('refuses with no sign-up form, an unknown frame, a fill in flight, and passes a helper code on', async () => {
    const login = setup();
    expect(await login.signin.call(MAKE)).toEqual({ kind: 'refused', code: 'no-form' });
    const s = setup('https://github.com', SIGNUP);
    expect(await s.signin.call({ ...MAKE, frame: 'f9' })).toEqual({ kind: 'refused', code: 'no-frame' });
    const first = s.signin.call(MAKE);
    expect(await s.signin.call(MAKE)).toEqual({ kind: 'refused', code: 'busy' });
    expect(await s.signin.call({ op: 'cancel', guest: 7 })).toEqual({ kind: 'ok' });
    expect(await first).toEqual({ kind: 'refused', code: 'cancelled' });
    s.answer(() => Promise.resolve({ kind: 'code', code: 'not-found' }));
    const coded = s.signin.call(MAKE);
    await settle();
    s.signin.frameUsername(7, 'f1', { fillId: 'p2', username: null });
    expect(await coded).toEqual({ kind: 'refused', code: 'not-found' });
    expect(fillsOf(s.frame)).toEqual([]);
  });

  it('asks 1Password nothing for a sign-up form that declares GET: when the call comes, or once it said so while asked', async () => {
    const declared = setup('https://github.com', { ...SIGNUP, signupGet: true });
    expect(declared.signin.snapshot(7)?.forms).toEqual([
      { frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'signup', top: true, getForm: true },
    ]);
    expect(await declared.signin.call(MAKE)).toEqual({ kind: 'refused', code: 'get-form' });
    expect(asksOf(declared.frame)).toEqual([]);
    expect(declared.asked).toEqual([]);
    expect(fillsOf(declared.frame)).toEqual([]);

    const changed = setup('https://github.com', SIGNUP);
    const reply = changed.signin.call(MAKE);
    await settle();
    expect(asksOf(changed.frame)).toEqual([{ fillId: 'p1' }]);
    changed.signin.report(changed.guest, changed.frame, { ...SIGNUP, signupGet: true });
    changed.signin.frameUsername(7, 'f1', { fillId: 'p1', username: 'me@example.com' });
    expect(await reply).toEqual({ kind: 'refused', code: 'get-form' });
    expect(changed.asked).toEqual([]);
    expect(fillsOf(changed.frame)).toEqual([]);
    // The page is free again: the same form, now POST, makes.
    changed.signin.report(changed.guest, changed.frame, SIGNUP);
    const again = changed.signin.call(MAKE);
    await settle();
    changed.signin.frameUsername(7, 'f1', { fillId: 'p2', username: null });
    await settle();
    expect(changed.asked).toEqual([expect.objectContaining({ op: 'make-login' })]);
    changed.signin.frameAnswer(7, 'f1', { fillId: 'p2', filled: ['password'] });
    expect((await again).kind).toBe('made');
  });

  it('makes nothing for a frame that is not at the origin the sign-up menu showed, even if it reported a form there', async () => {
    const s = setup('https://github.com', SIGNUP);
    // The frame now holds another document, which reported a sign-up form of its own.
    s.frame.at = 'https://evil.test';
    s.signin.report(s.guest, s.frame, SIGNUP);
    expect(await s.signin.call(MAKE)).toEqual({ kind: 'refused', code: 'frame-moved' });
    expect(await s.signin.call({ ...MAKE, origin: 'http://github.com' })).toEqual({
      kind: 'refused',
      code: 'not-https',
    });
    expect(asksOf(s.frame)).toEqual([]);
    expect(s.asked).toEqual([]);
  });

  it('makes nothing for a frame that moved since it reported, even to the origin the request names', async () => {
    const s = setup('https://github.com', SIGNUP);
    s.frame.at = 'https://gist.github.com';
    const reply = s.signin.call({ ...MAKE, origin: 'https://gist.github.com' });
    await settle();
    vi.advanceTimersByTime(USERNAME_ASK_MS);
    await settle();
    expect(asksOf(s.frame)).toEqual([]);
    expect(s.asked).toEqual([]);
    expect(fillsOf(s.frame)).toEqual([]);
    expect(await reply).toEqual({ kind: 'refused', code: 'frame-moved' });
  });

  it('makes nothing when the frame moved while it said its username', async () => {
    const s = setup('https://github.com', SIGNUP);
    const reply = s.signin.call(MAKE);
    await settle();
    s.frame.at = 'https://evil.test';
    s.signin.frameUsername(7, 'f1', { fillId: 'p1', username: 'me@example.com' });
    expect(await reply).toEqual({ kind: 'refused', code: 'frame-moved' });
    expect(s.asked).toEqual([]);
  });

  it('once 1Password has the Make, waits for its answer and says where it saved the login, filling nothing when stopped meanwhile', async () => {
    const stops: Array<[string, (s: Setup) => void]> = [
      ['frame-moved', (s) => s.signin.navigated(7)],
      ['cancelled', (s) => void s.signin.call({ op: 'cancel', guest: 7 })],
      // The page's call for the Make ended (its connection was retired).
      ['cancelled', (s) => void s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'person' })],
      ['no-guest', (s) => s.signin.gone(7)],
      ['cancelled', (s) => s.signin.forgot('Personal')],
    ];
    for (const [code, stop] of stops) {
      const s = setup('https://github.com', SIGNUP);
      let release: () => void = () => {};
      s.answer((request) => new Promise((resolve) => (release = () => resolve(answerOf(request)))));
      const reply = s.signin.call(MAKE);
      await settle();
      s.signin.frameUsername(7, 'f1', { fillId: 'p1', username: 'me@example.com' });
      await settle();
      expect(s.asked).toEqual([expect.objectContaining({ op: 'make-login' })]);
      stop(s);
      vi.advanceTimersByTime(FILL_WAIT_MS);
      release();
      const answer = await reply;
      expect(answer).toEqual({
        kind: 'made',
        saved: {
          vaultId: 'v1',
          itemId: 'new1',
          vault: 'Personal',
          title: 'github.com',
          username: 'me@example.com',
          url: 'https://github.com',
        },
        code,
      });
      expect(fillsOf(s.frame)).toEqual([]);
      expect(JSON.stringify(answer)).not.toContain(MADE);
    }
  });

  it("is stopped by the person's cancel-fill, never by an agent's: before 1Password is asked nothing is made", async () => {
    const s = setup('https://github.com', SIGNUP);
    let answer: PeekReply | null = null;
    void s.signin.call(MAKE).then((reply) => (answer = reply));
    await settle();
    expect(await s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'agent:sess-a' })).toEqual({ kind: 'ok' });
    await settle();
    expect(answer).toBeNull();
    expect(await s.signin.call({ op: 'cancel-fill', guest: 7, owner: 'person' })).toEqual({ kind: 'ok' });
    await settle();
    expect(answer).toEqual({ kind: 'refused', code: 'cancelled' });
    expect(s.asked).toEqual([]);

    const agent = setup('https://github.com', SIGNUP);
    const made = agent.signin.call(MAKE);
    await settle();
    agent.signin.frameUsername(7, 'f1', { fillId: 'p1', username: null });
    await settle();
    void agent.signin.call({ op: 'cancel-fill', guest: 7, owner: 'agent:sess-a' });
    await settle();
    expect(fillsOf(agent.frame)).toEqual([expect.objectContaining({ fillId: 'p1', target: 'new-password' })]);
    agent.signin.frameAnswer(7, 'f1', { fillId: 'p1', filled: ['password'] });
    expect(await made).toEqual(expect.objectContaining({ kind: 'made', code: null }));
  });

  it('is stopped by a Remove of its account, never of another: before 1Password is asked nothing is made', async () => {
    const s = setup('https://github.com', SIGNUP);
    let answer: PeekReply | null = null;
    void s.signin.call(MAKE).then((reply) => (answer = reply));
    await settle();
    s.signin.forgot('Work');
    await settle();
    expect(answer).toBeNull();
    s.signin.forgot('Personal');
    await settle();
    expect(answer).toEqual({ kind: 'refused', code: 'cancelled' });
    s.signin.frameUsername(7, 'f1', { fillId: 'p1', username: 'me@example.com' });
    await settle();
    expect(s.asked).toEqual([]);
    expect(fillsOf(s.frame)).toEqual([]);
  });

  it('answers lost and fills nothing when the helper went after it took the Make, and frees the page for the next one', async () => {
    const s = setup('https://github.com', SIGNUP);
    s.answer(() => Promise.resolve({ kind: 'lost' }));
    const reply = s.signin.call(MAKE);
    await settle();
    s.signin.frameUsername(7, 'f1', { fillId: 'p1', username: 'me@example.com' });
    expect(await reply).toEqual({ kind: 'lost' });
    expect(s.asked).toEqual([expect.objectContaining({ op: 'make-login' })]);
    expect(fillsOf(s.frame)).toEqual([]);
    expect(s.frame.sent.filter((one) => one.channel === FRAME_CLEAR_CHANNEL)).toEqual([]);
    s.answer((request) => Promise.resolve(answerOf(request)));
    const next = s.signin.call(MAKE);
    await settle();
    s.signin.frameUsername(7, 'f1', { fillId: 'p2', username: null });
    await settle();
    s.signin.frameAnswer(7, 'f1', { fillId: 'p2', filled: ['password'] });
    expect(await next).toEqual(expect.objectContaining({ kind: 'made', code: null }));
  });

  it('still fills the form when 1Password answers past the fill wait', async () => {
    const s = setup('https://github.com', SIGNUP);
    let release: () => void = () => {};
    s.answer((request) => new Promise((resolve) => (release = () => resolve(answerOf(request)))));
    const reply = s.signin.call(MAKE);
    await settle();
    s.signin.frameUsername(7, 'f1', { fillId: 'p1', username: null });
    await settle();
    vi.advanceTimersByTime(FILL_WAIT_MS + 1);
    release();
    await settle();
    expect(fillsOf(s.frame)).toEqual([expect.objectContaining({ fillId: 'p1', target: 'new-password' })]);
    s.signin.frameAnswer(7, 'f1', { fillId: 'p1', filled: ['password'] });
    expect(await reply).toEqual(expect.objectContaining({ kind: 'made', code: null }));
  });

  it('crosses to MAIN with the origin the menu showed, and MAIN refuses one without it', () => {
    expect(readPeekRequest(structuredClone(MAKE))).toEqual(MAKE);
    const { origin: _origin, ...bare } = MAKE;
    expect(readPeekRequest(bare)).toBeNull();
    const save = { op: 'save', guest: 7, account: 'Personal', vaultId: null, until: 1 } as const;
    expect(readPeekRequest(structuredClone(save))).toEqual(save);
    for (const until of [undefined, -1, 1.5, '1', null]) {
      expect(readPeekRequest({ ...save, until })).toBeNull();
    }
  });
});
