/**
 * The agent's `fill_login` in the Control Panel (`AgentLogins.answer`), over a fake book, a fake Peek (MAIN's targets
 * and fill) and a fake card: no fill before the person answers, the code step with no card only on this session's own
 * live grant, which page and form a fill goes to and why none, every code MAIN can refuse with as the reason the model
 * reads, and the asks route's body. Timers are fake; nothing here opens a socket.
 */

import { afterEach, beforeEach, describe, expect, expectTypeOf, it, vi } from 'vite-plus/test';

import { loginAnswerInput } from '../src/api/handlers/onepassword-asks.js';
import type { LoginAsk, LoginAskAnswer } from '../src/chat/agent/agent-host.js';
import type { LoginReason } from '../src/chat/logins/broker-wire.js';
import type * as Server from '../src/chat/types.js';
import { AgentLogins, LOGIN_REASON_OF } from '../src/onepassword/agent-logins.js';
import type { LoginBrokerSession } from '../src/onepassword/login-broker.js';
import {
  PEEK_APPROVAL_MS,
  type PeekCode,
  type PeekFillInput,
  type PeekFillResult,
  type PeekForm,
  type PeekGrant,
  type PeekOwner,
  type PeekTarget,
} from '../src/onepassword/peek-types.js';
import type { BookLogin, PasswordBookState } from '../src/onepassword/types.js';
import type * as Page from '../ui/src/lib/chat-types.js';

const GRANT_MS = 2 * 60_000;
const T0 = Date.UTC(2026, 11, 9, 10, 0, 0);

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(T0);
});
afterEach(() => {
  vi.useRealTimers();
});

function login(over: Partial<BookLogin> = {}): BookLogin {
  return {
    id: 'pb_0000c10d',
    account: 'my.1password.com',
    vaultId: 'vault-1',
    itemId: 'item-cloud',
    title: 'Example Cloud',
    username: 'alex@example.com',
    vault: 'Personal',
    websites: [{ url: 'https://console.example.com', autofill: 'anywhere' }],
    methods: { password: true, otp: true, passkey: false },
    addedAt: 1,
    ...over,
  };
}

const CLOUD = login();
const OTHER = login({
  id: 'pb_0000beef',
  itemId: 'item-other',
  title: 'Other',
  username: 'sam',
  websites: [{ url: 'https://other.example.org', autofill: 'exact' }],
});

function form(over: Partial<PeekForm> = {}): PeekForm {
  return {
    frame: 'f1',
    origin: 'https://console.example.com',
    host: 'console.example.com',
    kind: 'login',
    top: true,
    getForm: false,
    ...over,
  };
}

function target(over: Partial<PeekTarget> = {}): PeekTarget {
  return {
    guest: 7,
    title: 'Example Cloud',
    mainOrigin: 'https://console.example.com',
    focusedAt: 10,
    forms: [form()],
    grant: null,
    httpLogin: false,
    ...over,
  };
}

function grant(over: Partial<PeekGrant> = {}): PeekGrant {
  return {
    account: CLOUD.account,
    vaultId: CLOUD.vaultId,
    itemId: CLOUD.itemId,
    title: CLOUD.title,
    site: 'example.com',
    until: Date.now() + GRANT_MS,
    codeDone: false,
    owner: 'agent:sess-a',
    ...over,
  };
}

interface Harness {
  logins: AgentLogins;
  asks: LoginAsk[];
  fills: Array<{ input: PeekFillInput; owner: PeekOwner | undefined }>;
  /** The approval's end each fill sent MAIN. */
  untils: Array<number | undefined>;
  /** What the next card answers. */
  answer: (next: LoginAskAnswer | (() => LoginAskAnswer)) => void;
  setTargets: (next: PeekTarget[]) => void;
  setFill: (next: PeekFillResult) => void;
  /** The next fill waits for its result, which `wait` hands out. */
  setFillWait: (wait: (resolve: (result: PeekFillResult) => void) => void) => void;
  setAgents: (on: boolean) => void;
  /** The sessions a paired peer had the last say in. */
  peerLed: Set<string>;
  /**
   * What the end or Stop of what each session's calls run for aborts, by key; a live one is made for a key with none,
   * and null is nothing live running.
   */
  stops: Map<string, AbortController | null>;
  /** The owners whose MAIN code grants the service dropped, in order. */
  dropped: PeekOwner[];
  /** The next card waits: it answers when the returned function is called. */
  hold: () => (answer: LoginAskAnswer) => void;
  /** The next look at MAIN's pages waits until the returned function is called. */
  holdTargets: () => () => void;
  /** The signal of each card and each fill, in order. */
  askSignals: AbortSignal[];
  fillSignals: AbortSignal[];
  /** Each fill end the service told a conversation's pages, in order. */
  ends: Array<{ sessionId: string; end: Server.LoginEnd }>;
}

/** Lets every awaited step of a call that waits on nothing run. */
async function settle(): Promise<void> {
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
}

function harness(book: BookLogin[] = [CLOUD, OTHER]): Harness {
  let agents = true;
  let targets: PeekTarget[] = [target()];
  let fillResult: PeekFillResult = { ok: true, filled: ['username', 'password'] };
  let fillWait: ((resolve: (result: PeekFillResult) => void) => void) | null = null;
  let next: LoginAskAnswer | (() => LoginAskAnswer) = 'fill';
  let holding = false;
  let targetsHeld: Promise<void> | null = null;
  const waiting: Array<(answer: LoginAskAnswer) => void> = [];
  const askSignals: AbortSignal[] = [];
  const fillSignals: AbortSignal[] = [];
  const asks: LoginAsk[] = [];
  const fills: Harness['fills'] = [];
  const untils: Harness['untils'] = [];
  const peerLed = new Set<string>();
  const stops = new Map<string, AbortController | null>();
  const dropped: PeekOwner[] = [];
  const ends: Harness['ends'] = [];
  const state = (): PasswordBookState => ({
    available: true,
    connected: true,
    settings: { peek: true, agents },
    logins: [],
    keys: [],
  });
  const logins = new AgentLogins({
    book: {
      state: () => Promise.resolve(state()),
      loginsFor: () => Promise.resolve([]),
      login: (id) => Promise.resolve(book.find((one) => one.id === id) ?? null),
      onAgentsChange: () => {},
    },
    brokerDir: '/nowhere',
    peek: {
      targets: async () => {
        await targetsHeld;
        return structuredClone(targets);
      },
      fill: (input, owner, signal, until) => {
        fills.push({ input: structuredClone(input), owner });
        untils.push(until);
        if (signal !== undefined) fillSignals.push(signal);
        const wait = fillWait;
        fillWait = null;
        if (wait !== null) return new Promise<PeekFillResult>((resolve) => wait(resolve));
        return Promise.resolve(structuredClone(fillResult));
      },
      dropGrant: (owner) => {
        dropped.push(owner);
        return Promise.resolve();
      },
    },
    ask: (_session, ask, signal) => {
      asks.push(structuredClone(ask));
      askSignals.push(signal);
      if (holding) return new Promise<LoginAskAnswer>((resolve) => waiting.push(resolve));
      return Promise.resolve(typeof next === 'function' ? next() : next);
    },
    peerLed: (session) => peerLed.has(session.key),
    stops: (session) => {
      if (!stops.has(session.key)) stops.set(session.key, new AbortController());
      return stops.get(session.key)?.signal ?? null;
    },
    ended: (sessionId, end) => ends.push({ sessionId, end }),
    now: () => Date.now(),
  });
  return {
    logins,
    asks,
    fills,
    untils,
    peerLed,
    stops,
    dropped,
    answer: (value) => {
      next = value;
    },
    setTargets: (value) => {
      targets = value;
    },
    setFill: (value) => {
      fillResult = value;
    },
    setFillWait: (wait) => {
      fillWait = wait;
    },
    setAgents: (on) => {
      agents = on;
    },
    hold: () => {
      holding = true;
      return (answer) => {
        holding = false;
        waiting.shift()?.(answer);
      };
    },
    holdTargets: () => {
      let release = (): void => {};
      targetsHeld = new Promise<void>((resolve) => {
        release = () => {
          targetsHeld = null;
          resolve();
        };
      });
      return release;
    },
    askSignals,
    fillSignals,
    ends,
  };
}

const SESSION_A: LoginBrokerSession = { mode: 'chat', sessionId: 'sess-a', key: 'a'.repeat(64) };
const SESSION_B: LoginBrokerSession = { mode: 'work', sessionId: 'sess-b', key: 'b'.repeat(64) };

function fillLogin(
  h: Harness,
  id = CLOUD.id,
  session = SESSION_A,
  reason: string | null = 'I need to sign in to download the November invoice.',
  signal = new AbortController().signal,
) {
  return h.logins.answer(session, { tool: 'fill_login', id, reason }, signal);
}

describe('fill_login: the card comes first', () => {
  it('fills only after Fill once, for this session, at the form and origin the card showed', async () => {
    const h = harness();
    const release = h.hold();
    const pending = fillLogin(h);
    await settle();
    expect(h.asks).toHaveLength(1);
    expect(h.fills).toEqual([]);
    release('fill');
    expect(await pending).toEqual({
      ok: true,
      filled: ['username', 'password'],
      site: 'console.example.com',
      title: 'Example Cloud',
    });
    expect(h.fills).toEqual([
      {
        input: {
          guest: 7,
          frame: 'f1',
          origin: 'https://console.example.com',
          pick: { book: CLOUD.id },
          step: 'login',
        },
        owner: 'agent:sess-a',
      },
    ]);
  });

  it('the card names the site, the tab, the reason and the login, and no value or 1Password id', async () => {
    const h = harness();
    await fillLogin(h);
    expect(h.asks).toEqual([
      {
        site: 'console.example.com',
        tab: 'Example Cloud',
        quote: 'I need to sign in to download the November invoice.',
        crossSite: null,
        title: 'Example Cloud',
        username: 'alex@example.com',
        vault: 'Personal',
        methods: ['password', 'otp'],
      },
    ]);
    const shown = JSON.stringify(h.asks);
    for (const hidden of ['vault-1', 'item-cloud', 'my.1password.com', 'pb_']) expect(shown).not.toContain(hidden);
  });

  it('a sign-in form in a frame of another site names the page it sits in; an empty tab title is none', async () => {
    const h = harness();
    h.setTargets([
      target({
        title: '',
        mainOrigin: 'https://shop.example.net',
        forms: [form({ frame: 'f2', top: false })],
      }),
    ]);
    await fillLogin(h, CLOUD.id, SESSION_A, null);
    expect(h.asks[0]).toMatchObject({ tab: null, quote: null, crossSite: 'shop.example.net' });
    h.setTargets([target({ mainOrigin: 'https://www.example.com', forms: [form({ top: false })] })]);
    await fillLogin(h);
    expect(h.asks[1]!.crossSite).toBeNull();
  });

  it('names the form and the page by their whole origin when they share a host on two ports or schemes', async () => {
    const dev = login({
      id: 'pb_0000d0e5',
      itemId: 'item-dev',
      websites: [{ url: 'http://localhost:4000', autofill: 'exact' }],
    });
    const h = harness([dev]);
    const frame = form({ frame: 'f-sub', origin: 'http://localhost:4000', host: 'localhost', top: false });
    h.setTargets([target({ mainOrigin: 'http://localhost:3000', forms: [frame] })]);
    await fillLogin(h, dev.id);
    expect(h.asks[0]).toMatchObject({ site: 'http://localhost:4000', crossSite: 'http://localhost:3000' });
    expect(h.fills.at(-1)?.input).toMatchObject({ frame: 'f-sub', origin: 'http://localhost:4000' });
    // Another host keeps the host names.
    h.setTargets([target({ mainOrigin: 'http://127.0.0.1:3000', forms: [frame] })]);
    await fillLogin(h, dev.id);
    expect(h.asks[1]).toMatchObject({ site: 'localhost', crossSite: '127.0.0.1' });
  });

  it('names both whole origins for a frame of the page’s own host on another port, though the site is the same', async () => {
    const shop = login({
      id: 'pb_0000a11e',
      itemId: 'item-shop',
      websites: [{ url: 'https://shop.example.com', autofill: 'anywhere' }],
    });
    const h = harness([shop]);
    const frame = form({
      frame: 'f-port',
      origin: 'https://shop.example.com:8443',
      host: 'shop.example.com',
      top: false,
    });
    h.setTargets([target({ mainOrigin: 'https://shop.example.com', forms: [frame] })]);
    await fillLogin(h, shop.id);
    expect(h.asks[0]).toMatchObject({
      site: 'https://shop.example.com:8443',
      crossSite: 'https://shop.example.com',
    });
    expect(h.fills.at(-1)?.input).toMatchObject({ frame: 'f-port', origin: 'https://shop.example.com:8443' });
    // A frame of the page's own origin, and one of another host on the site, keep the host alone.
    const same = form({ frame: 'f-same', origin: 'https://shop.example.com', host: 'shop.example.com', top: false });
    h.setTargets([target({ mainOrigin: 'https://shop.example.com', forms: [same] })]);
    await fillLogin(h, shop.id);
    expect(h.asks[1]).toMatchObject({ site: 'shop.example.com', crossSite: null });
    const sub = form({ frame: 'f-sub', origin: 'https://id.example.com', host: 'id.example.com', top: false });
    h.setTargets([target({ mainOrigin: 'https://shop.example.com', forms: [sub] })]);
    await fillLogin(h, shop.id);
    expect(h.asks[2]).toMatchObject({ site: 'id.example.com', crossSite: null });
  });

  it('Deny, a card closed with no answer, and the turn cap fill nothing', async () => {
    const h = harness();
    const cases: Array<[LoginAskAnswer, LoginReason]> = [
      ['deny', 'denied'],
      ['closed', 'not_answered'],
      ['too_many', 'too_many_asks'],
    ];
    for (const [answer, reason] of cases) {
      h.answer(answer);
      expect(await fillLogin(h)).toEqual({ ok: false, reason });
    }
    expect(h.asks).toHaveLength(3);
    expect(h.fills).toEqual([]);
  });

  it('a call that went away while the card waited fills nothing, even on Fill once', async () => {
    const h = harness();
    const gone = new AbortController();
    const release = h.hold();
    const pending = fillLogin(h, CLOUD.id, SESSION_A, null, gone.signal);
    await settle();
    expect(h.asks).toHaveLength(1);
    gone.abort();
    release('fill');
    expect(await pending).toEqual({ ok: false, reason: 'not_answered' });
    expect(h.fills).toEqual([]);
  });

  it('a second login asks again', async () => {
    const h = harness();
    h.setTargets([
      target(),
      target({
        guest: 8,
        title: 'Other',
        mainOrigin: 'https://other.example.org',
        focusedAt: 5,
        forms: [form({ frame: 'f9', origin: 'https://other.example.org', host: 'other.example.org' })],
      }),
    ]);
    await fillLogin(h);
    await fillLogin(h, OTHER.id);
    expect(h.asks.map((ask) => ask.site)).toEqual(['console.example.com', 'other.example.org']);
    expect(h.fills.map((one) => [one.input.guest, one.input.frame])).toEqual([
      [7, 'f1'],
      [8, 'f9'],
    ]);
  });

  it('picks the most recently focused page whose login form the login lists', async () => {
    const h = harness();
    // MAIN sends the pages most recently focused first.
    h.setTargets([
      target({
        guest: 3,
        focusedAt: 30,
        mainOrigin: 'https://eu.example.org',
        forms: [form({ frame: 'x', origin: 'https://eu.example.org', host: 'eu.example.org' })],
      }),
      target({ guest: 4, focusedAt: 20, forms: [form({ frame: 'g4' })] }),
      target({ guest: 5, focusedAt: 10, forms: [form({ frame: 'g5' })] }),
    ]);
    await fillLogin(h);
    expect(h.fills[0]!.input).toMatchObject({ guest: 4, frame: 'g4' });
  });
});

describe('fill_login: refused with no card', () => {
  it('answers agents_off, not_in_book, passkey_not_supported and unavailable before any look at Peek', async () => {
    const h = harness([CLOUD, login({ id: 'pb_0000aaaa', methods: { password: false, otp: false, passkey: true } })]);
    h.setAgents(false);
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'agents_off' });
    h.setAgents(true);
    expect(await fillLogin(h, 'pb_0000ffff')).toEqual({ ok: false, reason: 'not_in_book' });
    expect(await fillLogin(h, 'pb_0000aaaa')).toEqual({ ok: false, reason: 'passkey_not_supported' });
    expect(await fillLogin(h, CLOUD.id, { ...SESSION_A, sessionId: null })).toEqual({
      ok: false,
      reason: 'unavailable',
    });
    expect(h.asks).toEqual([]);
    expect(h.fills).toEqual([]);
  });

  // Mutation: drop the peer-led check in `#fill` → the code fills with this session's grant, and the login asks a card.
  it("is unavailable while a paired peer had the session's last say: no card, and no code with its live grant", async () => {
    const h = harness();
    h.peerLed.add(SESSION_A.key);
    h.setTargets([target({ forms: [form({ frame: 'c1', kind: 'code' }), form()], grant: grant() })]);
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'unavailable' });
    h.setTargets([target()]);
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'unavailable' });
    expect(h.asks).toEqual([]);
    expect(h.fills).toEqual([]);
    // Another session's turn, and this one once a turn on this device leads it again.
    expect(await fillLogin(h, CLOUD.id, SESSION_B)).toMatchObject({ ok: true });
    h.peerLed.delete(SESSION_A.key);
    expect(await fillLogin(h)).toMatchObject({ ok: true });
    expect(h.asks).toHaveLength(2);
  });

  // Mutation: drop the checks after the look at MAIN's pages and after the card → the code and the login fill.
  it("a peer's say that comes while the call waits on MAIN's pages or on the card fills nothing", async () => {
    const h = harness();
    h.setTargets([target({ forms: [form({ frame: 'c1', kind: 'code' }), form()], grant: grant() })]);
    const release = h.holdTargets();
    let pending = fillLogin(h);
    await settle();
    h.peerLed.add(SESSION_A.key);
    release();
    expect(await pending).toEqual({ ok: false, reason: 'unavailable' });
    h.peerLed.delete(SESSION_A.key);
    h.setTargets([target()]);
    const answer = h.hold();
    pending = fillLogin(h);
    await settle();
    expect(h.asks).toHaveLength(1);
    // The person on this Mac answers Fill once after the peer's say.
    h.peerLed.add(SESSION_A.key);
    answer('fill');
    expect(await pending).toEqual({ ok: false, reason: 'unavailable' });
    expect(h.fills).toEqual([]);
  });

  // Mutation: `peerTook` aborts nothing → the card stays open and the fill's signal never aborts.
  it("a peer taking the say closes the session's card and aborts its fill, and only that session's", async () => {
    const h = harness();
    const answer = h.hold();
    let pending = fillLogin(h);
    const other = fillLogin(h, CLOUD.id, SESSION_B);
    await settle();
    expect(h.asks).toHaveLength(2);
    h.logins.peerTook(SESSION_A.key);
    // The host closes a card whose signal aborts; here the person answers both.
    expect(h.askSignals.map((one) => one.aborted)).toEqual([true, false]);
    answer('fill');
    expect(await pending).toEqual({ ok: false, reason: 'unavailable' });
    answer('fill');
    expect(await other).toMatchObject({ ok: true });
    expect(h.fills.map((one) => one.owner)).toEqual(['agent:sess-b']);
    // The code step with this session's grant, while MAIN's pages are read.
    h.setTargets([target({ forms: [form({ frame: 'c1', kind: 'code' })], grant: grant() })]);
    const release = h.holdTargets();
    pending = fillLogin(h);
    await settle();
    h.logins.peerTook(SESSION_A.key);
    release();
    expect(await pending).toEqual({ ok: false, reason: 'unavailable' });
    expect(h.fills).toHaveLength(1);
    // A fill MAIN already has is cancelled through its signal; one MAIN did not fill answers unavailable.
    h.setTargets([target()]);
    let fillHeld: ((result: PeekFillResult) => void) | null = null;
    h.setFillWait((resolve) => {
      fillHeld = resolve;
    });
    pending = fillLogin(h);
    await settle();
    expect(h.fillSignals.at(-1)?.aborted).toBe(false);
    h.logins.peerTook(SESSION_A.key);
    expect(h.fillSignals.at(-1)?.aborted).toBe(true);
    fillHeld!({ ok: false, code: 'cancelled' });
    expect(await pending).toEqual({ ok: false, reason: 'unavailable' });
    // A key with no call, and none at all, are no-ops.
    h.logins.peerTook('c'.repeat(64));
    h.logins.peerTook(null);
  });

  // Mutation: `#fill` leaves `stops` out of the call's signal → the card and the fills below are not aborted.
  it('the end or Stop of what the call runs for closes its card and cancels the fill MAIN has, the code step too', async () => {
    const h = harness();
    const stop = new AbortController();
    h.stops.set(SESSION_A.key, stop);
    const answer = h.hold();
    let pending = fillLogin(h);
    await settle();
    stop.abort();
    expect(h.askSignals.map((one) => one.aborted)).toEqual([true]);
    answer('closed');
    expect(await pending).toEqual({ ok: false, reason: 'not_answered' });
    for (const targets of [[target()], [target({ forms: [form({ frame: 'c1', kind: 'code' })], grant: grant() })]]) {
      const next = new AbortController();
      h.stops.set(SESSION_A.key, next);
      h.setTargets(targets);
      let fillHeld: ((result: PeekFillResult) => void) | null = null;
      h.setFillWait((resolve) => {
        fillHeld = resolve;
      });
      pending = fillLogin(h);
      await settle();
      expect(h.fillSignals.at(-1)?.aborted).toBe(false);
      next.abort();
      expect(h.fillSignals.at(-1)?.aborted).toBe(true);
      fillHeld!({ ok: false, code: 'cancelled' });
      expect(await pending).toMatchObject({ ok: false });
    }
    expect(h.fills.map((one) => one.input.step)).toEqual(['login', 'code']);
  });

  // Mutations: `#fill` takes no tie (`stops` null) or a stopped one as a live call, or does not read `stops` again
  // before a fill → the code step below reaches MAIN with no live owner.
  it('with nothing live to run for, or once it ended or changed before the fill, MAIN is asked for no fill, the code step included', async () => {
    const h = harness();
    const code = [target({ forms: [form({ frame: 'c1', kind: 'code' })], grant: grant() })];
    for (const targets of [[target()], code]) {
      h.setTargets(targets);
      h.stops.set(SESSION_A.key, null);
      expect(await fillLogin(h)).toEqual({ ok: false, reason: 'not_answered' });
      const stopped = new AbortController();
      stopped.abort();
      h.stops.set(SESSION_A.key, stopped);
      expect(await fillLogin(h)).toEqual({ ok: false, reason: 'not_answered' });
    }
    expect([h.asks, h.fills]).toEqual([[], []]);

    // Stop while MAIN's pages are read: the code step stops before the fill.
    h.setTargets(code);
    const stop = new AbortController();
    h.stops.set(SESSION_A.key, stop);
    let release = h.holdTargets();
    let pending = fillLogin(h);
    await settle();
    stop.abort();
    release();
    expect(await pending).toEqual({ ok: false, reason: 'not_answered' });
    // The call outlived its turn and a new one runs: the new one's tie is not this call's.
    h.stops.set(SESSION_A.key, new AbortController());
    release = h.holdTargets();
    pending = fillLogin(h);
    await settle();
    h.stops.set(SESSION_A.key, new AbortController());
    release();
    expect(await pending).toEqual({ ok: false, reason: 'not_answered' });
    // The same for a Fill once answered after the turn that asked was replaced.
    h.setTargets([target()]);
    const answer = h.hold();
    pending = fillLogin(h);
    await settle();
    h.stops.set(SESSION_A.key, new AbortController());
    answer('fill');
    expect(await pending).toEqual({ ok: false, reason: 'not_answered' });
    expect(h.fills).toEqual([]);
  });

  // Mutations: no drop at the owner's end, or none when the end came before the fill answered → the grant stays.
  it("drops the session's code grant in MAIN when what its Fill once ran for ends, at once when that came first", async () => {
    const h = harness();
    const stop = new AbortController();
    h.stops.set(SESSION_A.key, stop);
    expect(await fillLogin(h)).toMatchObject({ ok: true });
    h.setTargets([target({ forms: [form({ frame: 'c1', kind: 'code' })], grant: grant() })]);
    h.setFill({ ok: true, filled: ['one-time code'] });
    expect(await fillLogin(h)).toMatchObject({ ok: true, filled: ['one-time code'] });
    expect(h.dropped).toEqual([]);
    stop.abort();
    expect(h.dropped).toEqual(['agent:sess-a']);

    const next = new AbortController();
    h.stops.set(SESSION_A.key, next);
    h.setTargets([target()]);
    let fillHeld: ((result: PeekFillResult) => void) | null = null;
    h.setFillWait((resolve) => {
      fillHeld = resolve;
    });
    const pending = fillLogin(h);
    await settle();
    next.abort();
    // MAIN filled before it heard the cancel.
    fillHeld!({ ok: true, filled: ['username', 'password'] });
    await pending;
    expect(h.dropped).toEqual(['agent:sess-a', 'agent:sess-a']);
  });

  it('no sign-in page, a login that lists only http, and a page of another site', async () => {
    const h = harness([
      CLOUD,
      login({ id: 'pb_0000aaaa', websites: [{ url: 'http://console.example.com', autofill: 'anywhere' }] }),
    ]);
    h.setTargets([]);
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'no_sign_in_page' });
    h.setTargets([target({ forms: [form({ kind: 'signup' })] })]);
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'no_sign_in_page' });
    // A code form of a site the login does not list is no sign-in for it.
    h.setTargets([
      target({ forms: [form({ kind: 'code', origin: 'https://eu.example.org', host: 'eu.example.org' })] }),
    ]);
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'no_sign_in_page' });
    h.setTargets([target()]);
    expect(await fillLogin(h, 'pb_0000aaaa')).toEqual({ ok: false, reason: 'not_https' });
    h.setTargets([
      target({
        mainOrigin: 'https://eu.example.org',
        forms: [form({ origin: 'https://eu.example.org', host: 'eu.example.org' })],
      }),
    ]);
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'login_not_for_this_site' });
    expect(h.asks).toEqual([]);
  });

  it('a page of plain http with a login form is not_https; a fillable login form elsewhere decides first', async () => {
    const h = harness();
    // MAIN lists the page with no form a login may fill, and says a plain http frame shows a login form.
    const http = target({ guest: 9, mainOrigin: 'http://console.example.com', forms: [], httpLogin: true });
    h.setTargets([http]);
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'not_https' });
    h.setTargets([
      http,
      target({
        mainOrigin: 'https://eu.example.org',
        forms: [form({ origin: 'https://eu.example.org', host: 'eu.example.org' })],
      }),
    ]);
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'login_not_for_this_site' });
    h.setTargets([http, target({ guest: 4 })]);
    await fillLogin(h);
    expect(h.fills.map((one) => one.input.guest)).toEqual([4]);
    expect(h.asks).toHaveLength(1);
  });
});

describe('fill_login: the one-time code', () => {
  it("fills the code with no card while this session's grant for the login lives and the page asks for a code", async () => {
    const h = harness();
    await fillLogin(h);
    h.setTargets([target({ forms: [form({ frame: 'c1', kind: 'code' })], grant: grant() })]);
    h.setFill({ ok: true, filled: ['one-time code'] });
    vi.advanceTimersByTime(GRANT_MS - 1);
    expect(await fillLogin(h)).toEqual({
      ok: true,
      filled: ['one-time code'],
      site: 'console.example.com',
      title: 'Example Cloud',
    });
    expect(h.asks).toHaveLength(1);
    expect(h.fills[1]).toEqual({
      input: { guest: 7, frame: 'c1', origin: 'https://console.example.com', pick: { book: CLOUD.id }, step: 'code' },
      owner: 'agent:sess-a',
    });
  });

  // Mutation: the login fill's `until` is taken when MAIN is asked, or the code's is not the grant's → a fill whose
  // approval was answered late, or a code step, sends MAIN another end.
  it("sends MAIN the approval's end: 2 minutes from Fill once, and the grant's own end for the code", async () => {
    const h = harness();
    const release = h.hold();
    const pending = fillLogin(h);
    await settle();
    vi.advanceTimersByTime(40_000);
    const approved = Date.now();
    release('fill');
    await pending;
    expect(h.untils).toEqual([approved + PEEK_APPROVAL_MS]);
    expect(PEEK_APPROVAL_MS).toBe(GRANT_MS);
    const until = Date.now() + 70_000;
    h.setTargets([target({ forms: [form({ frame: 'c1', kind: 'code' })], grant: grant({ until }) })]);
    await fillLogin(h);
    expect(h.fills.map((one) => one.input.step)).toEqual(['login', 'code']);
    expect(h.untils).toEqual([approved + PEEK_APPROVAL_MS, until]);
  });

  it('after 2 minutes the grant no longer counts: a sign-in form asks again', async () => {
    const h = harness();
    h.setTargets([target({ forms: [form({ frame: 'c1', kind: 'code' }), form()], grant: grant() })]);
    vi.advanceTimersByTime(GRANT_MS);
    await fillLogin(h);
    expect(h.asks).toHaveLength(1);
    expect(h.fills[0]!.input.step).toBe('login');
  });

  it('a code form of the login with no grant of this session to fill it is timed_out, with no card', async () => {
    const h = harness();
    const codeOnly = [form({ frame: 'c1', kind: 'code' })];
    // The 2 minutes ran out (MAIN lists no grant then), the code was filled, or the grant is another owner's.
    for (const kept of [
      null,
      grant({ codeDone: true }),
      grant({ owner: 'person' }),
      grant({ owner: 'agent:sess-b' }),
    ]) {
      h.setTargets([target({ forms: codeOnly, grant: kept })]);
      expect(await fillLogin(h)).toEqual({ ok: false, reason: 'timed_out' });
    }
    expect(h.asks).toEqual([]);
    expect(h.fills).toEqual([]);
  });

  it("the person's grant, another conversation's, another login's, a used one or one for another site skip nothing", async () => {
    const h = harness();
    const codeOnly = [form({ frame: 'c1', kind: 'code' }), form()];
    for (const other of [
      grant({ owner: 'person' }),
      grant({ owner: 'agent:sess-b' }),
      grant({ itemId: 'item-other' }),
      grant({ codeDone: true }),
      grant({ site: 'example.org' }),
    ]) {
      h.setTargets([target({ forms: codeOnly, grant: other })]);
      await fillLogin(h);
    }
    expect(h.asks).toHaveLength(5);
    expect(h.fills.every((one) => one.input.step === 'login')).toBe(true);
    // A grant from conversation A does not skip the card in conversation B.
    h.setTargets([target({ forms: codeOnly, grant: grant() })]);
    await fillLogin(h, CLOUD.id, SESSION_B);
    expect(h.asks).toHaveLength(6);
    expect(h.fills.at(-1)).toMatchObject({ owner: 'agent:sess-b', input: { step: 'login' } });
  });
});

/** Every code MAIN may answer, so a new code fails the test's typecheck until it has a row. */
const EVERY_CODE: Readonly<Record<PeekCode, true>> = {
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

describe('fill_login: what a refused fill tells the model', () => {
  it('maps every code as the plan table says', () => {
    expect(LOGIN_REASON_OF).toEqual({
      'not-for-site': 'login_not_for_this_site',
      'not-https': 'not_https',
      refused: 'onepassword_refused',
      failed: 'onepassword_refused',
      expired: 'onepassword_refused',
      'link-off': 'onepassword_refused',
      channel: 'onepassword_refused',
      'rate-limited': 'onepassword_refused',
      'no-field': 'onepassword_refused',
      'not-allowed': 'onepassword_refused',
      unchanged: 'onepassword_refused',
      off: 'agents_off',
      'not-found': 'not_in_1password',
      'no-frame': 'page_changed',
      'frame-moved': 'page_changed',
      'no-form': 'page_changed',
      'no-guest': 'page_changed',
      'get-form': 'password_in_address',
      busy: 'busy',
      'timed-out': 'timed_out',
      'no-grant': 'timed_out',
      cancelled: 'denied',
    });
  });

  it('a login that left the Password book while its card was open is not_in_book, not gone from 1Password', async () => {
    const book = [CLOUD, OTHER];
    const h = harness(book);
    // The fill finds the login gone: 1Password no longer has the item.
    h.setFill({ ok: false, code: 'not-found' });
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'not_in_1password' });
    // The person removed the login (or its account) before Fill once.
    const release = h.hold();
    const pending = fillLogin(h);
    await settle();
    book.splice(0, 1);
    release('fill');
    expect(await pending).toEqual({ ok: false, reason: 'not_in_book' });
  });

  it('answers each refusal with its reason and nothing else', async () => {
    const h = harness();
    for (const code of Object.keys(EVERY_CODE) as PeekCode[]) {
      h.setFill({ ok: false, code });
      expect(await fillLogin(h)).toEqual({ ok: false, reason: LOGIN_REASON_OF[code] });
    }
  });
});

describe('fill_login: the SDK switch off', () => {
  // Mutations: `#peekFill` tells no end, or tells one for another code → the matching line below fails.
  it('tells the model onepassword_refused and only the page link-off, on the login fill and on the code step', async () => {
    const h = harness();
    h.setFill({ ok: false, code: 'link-off' });
    expect(await fillLogin(h)).toEqual({ ok: false, reason: 'onepassword_refused' });
    expect(h.ends).toEqual([{ sessionId: 'sess-a', end: { at: T0, login: CLOUD.id, cause: 'link-off' } }]);
    // The code step on this session's own grant: no card.
    h.setTargets([target({ forms: [form({ frame: 'c1', kind: 'code' })], grant: grant() })]);
    vi.advanceTimersByTime(1_000);
    expect(await fillLogin(h, CLOUD.id, SESSION_A, null)).toEqual({ ok: false, reason: 'onepassword_refused' });
    expect(h.asks).toHaveLength(1);
    expect(h.fills.at(-1)?.input.step).toBe('code');
    expect(h.ends.at(-1)).toEqual({ sessionId: 'sess-a', end: { at: T0 + 1_000, login: CLOUD.id, cause: 'link-off' } });
  });

  it('tells the page nothing for a fill that filled or for any other refusal', async () => {
    const h = harness();
    for (const code of Object.keys(EVERY_CODE) as PeekCode[]) {
      if (code === 'link-off') continue;
      h.setFill({ ok: false, code });
      await fillLogin(h);
    }
    h.setFill({ ok: true, filled: ['username', 'password'] });
    await fillLogin(h);
    expect(h.fills).toHaveLength(Object.keys(EVERY_CODE).length);
    expect(h.ends).toEqual([]);
  });
});

describe('the asks route body', () => {
  it('takes exactly {choice: fill | deny}', () => {
    expect(loginAnswerInput({ choice: 'fill' })).toBe('fill');
    expect(loginAnswerInput({ choice: 'deny' })).toBe('deny');
    for (const bad of [null, [], 'fill', {}, { choice: 'always' }, { choice: 'fill', note: 'x' }]) {
      expect(() => loginAnswerInput(bad)).toThrow();
    }
  });
});

describe('the page copy of the sign-in card', () => {
  it('mirrors the server type exactly', () => {
    expectTypeOf<Page.LoginInteraction>().toEqualTypeOf<Server.LoginInteraction>();
    expectTypeOf<Page.LoginEnd>().toEqualTypeOf<Server.LoginEnd>();
  });
});
