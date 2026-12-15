/**
 * The sign-in card on the scripted fake agent: `askLogin` opens a `login` card owned by the live turn of the session
 * whose `mlx_logins` holds the key, `answerLogin` answers it, and every way it closes with no answer (the call gone,
 * the wait, nobody left to answer, the turn's end, the turn's cap) reads as no fill. The quote shows no secret. The
 * service routes both calls to the host of the conversation's mode, Chat and Work, marks both hosts stale when
 * "Agents can ask to sign in" flips, and hands a fill's link-off end to the conversation's pages.
 */

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it, vi } from 'vite-plus/test';

import {
  InteractionError,
  LOGIN_ASKS_PER_TURN_MAX,
  type AgentHost,
  type LoginAsk,
} from '../src/chat/agent/agent-host.js';
import { REDACTED } from '../src/chat/redact.js';
import type { LoginInteraction } from '../src/chat/types.js';
import { AgentLogins, type LoginsHooks, type LoginsSource } from '../src/onepassword/agent-logins.js';
import type { PeekFillInput, PeekTarget } from '../src/onepassword/peek-types.js';
import type { BookLogin } from '../src/onepassword/types.js';
import { applyConversationEvent, type ConversationState } from '../ui/src/lib/chat-store.js';
import { AcpPeer } from './helpers/acp-peer.js';
import {
  fakeHost,
  fakeService,
  noProviders,
  until,
  type FakeHost,
  type FakeService,
  type Json,
} from './helpers/chat-fake.js';

// A `ChatService` takes no `spawn`: an `AcpPeer` launch starts its agent in this process, any other the real one.
vi.mock('node:child_process', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:child_process')>();
  const { peerSpawn } = await import('./helpers/acp-peer.js');
  return { ...real, spawn: peerSpawn(real.spawn) };
});

const MODEL = 'qwen3.5-4b';
const NEEDLE = 'sk-NEEDLE-0123456789abcdef';

function source(): { source: LoginsSource; issued: string[]; took: string[]; hooks: () => LoginsHooks | null } {
  const issued: string[] = [];
  const took: string[] = [];
  let hooks: LoginsHooks | null = null;
  return {
    hooks: () => hooks,
    took,
    source: {
      serves: () => true,
      endpoint: '/r/logins/l.sock',
      issueKey: () => {
        const key = (issued.length + 1).toString(16).padStart(64, '0');
        issued.push(key);
        return key;
      },
      bindKey: () => {},
      revokeKey: () => {},
      peerTook: (key) => {
        if (key !== null) took.push(key);
      },
      fresh: () => Promise.resolve(),
      secretNeedles: () => [],
      attach: (next) => {
        hooks = next;
      },
    },
    issued,
  };
}

const ASK: LoginAsk = {
  site: 'console.example.com',
  tab: 'Example Cloud',
  quote: `Sign in to fetch the invoice with ${NEEDLE}`,
  crossSite: null,
  title: 'Example Cloud',
  username: 'alex@example.com',
  vault: 'Personal',
  methods: ['password', 'otp'],
};

/** Turns that wait for `gate-<n>` beside the record file: "first" on gate-1, "second" on gate-2. */
function held(scenario: Json, gates: string[]): void {
  const gate = (n: number): string => join(String(scenario.recordTo), '..', `gate-${n}`);
  const end = [{ text: 'Done.' }, { end: { stopReason: 'end_turn' } }];
  gates.push(gate(1), gate(2));
  scenario.prompts = [
    { match: 'first', steps: [{ holdOn: gate(1) }, ...end] },
    { match: 'second', steps: [{ holdOn: gate(2) }, ...end] },
  ];
}

function cards(fake: FakeHost): LoginInteraction[] {
  return fake.events.interactions.map((one) => one.interaction).filter((one) => one.kind === 'login');
}

function closedReason(fake: FakeHost, id: string): string | undefined {
  return fake.events.closed.find((one) => one.id === id)?.reason;
}

async function nextCard(fake: FakeHost, n: number): Promise<LoginInteraction> {
  await until(() => cards(fake).length >= n);
  return cards(fake)[n - 1]!;
}

describe('the sign-in card on the host', () => {
  it('opens on the live turn, answers Fill once and Deny, and every close with no answer reads closed', async () => {
    const s = source();
    const gates: string[] = [];
    const fake = await fakeHost('chat-gmail-web', {
      logins: s.source,
      providers: noProviders({ secretNeedles: () => [NEEDLE] }),
      timings: { loginAskMs: 400 },
      mutate: (scenario) => held(scenario, gates),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const key = s.issued[0]!;
      const live = (): AbortSignal => new AbortController().signal;
      // No turn yet: nothing to own the card.
      expect(await fake.host.askLogin(key, ASK, live())).toBe('closed');
      // A key no session holds.
      expect(await fake.host.askLogin('f'.repeat(64), ASK, live())).toBe('closed');
      expect(cards(fake)).toEqual([]);

      const first = fake.host.startTurn(sessionId, 'first', { modelId: MODEL });
      await until(() => fake.sent().some((m) => m.method === 'session/prompt'));

      const filled = fake.host.askLogin(key, ASK, live());
      const card1 = await nextCard(fake, 1);
      expect(card1).toMatchObject({
        kind: 'login',
        toolCallId: `login-ask:${card1.id}`,
        site: 'console.example.com',
        tab: 'Example Cloud',
        crossSite: null,
        title: 'Example Cloud',
        username: 'alex@example.com',
        vault: 'Personal',
        methods: ['password', 'otp'],
      });
      expect(card1.quote).toContain(REDACTED);
      expect(JSON.stringify(card1)).not.toContain(NEEDLE);
      // The person's answer to any other id, or to a card of another kind, is refused.
      expect(() => fake.host.answerLogin(sessionId, 'nope', 'fill')).toThrow(InteractionError);
      fake.host.answerLogin(sessionId, card1.id, 'fill');
      expect(await filled).toBe('fill');
      expect(closedReason(fake, card1.id)).toBe('answered');
      expect(() => fake.host.answerLogin(sessionId, card1.id, 'deny')).toThrow(InteractionError);

      const denied = fake.host.askLogin(key, ASK, live());
      const card2 = await nextCard(fake, 2);
      fake.host.answerLogin(sessionId, card2.id, 'deny');
      expect(await denied).toBe('deny');

      // The call went away (the agent stopped waiting).
      const gone = new AbortController();
      const cancelled = fake.host.askLogin(key, ASK, gone.signal);
      const card3 = await nextCard(fake, 3);
      gone.abort();
      expect(await cancelled).toBe('closed');
      expect(closedReason(fake, card3.id)).toBe('cancelled');

      // Nobody is left to answer.
      const nobody = fake.host.askLogin(key, ASK, live());
      const card4 = await nextCard(fake, 4);
      fake.host.denyOpen();
      expect(await nobody).toBe('closed');
      expect(closedReason(fake, card4.id)).toBe('expired');

      // The turn's cap: no card past it.
      expect(LOGIN_ASKS_PER_TURN_MAX).toBe(4);
      expect(await fake.host.askLogin(key, ASK, live())).toBe('too_many');
      expect(cards(fake)).toHaveLength(4);

      writeFileSync(gates[0]!, '');
      await first.done;

      // A new turn has its own cap; the wait runs out, and the turn's end withdraws the card it owned.
      const second = fake.host.startTurn(sessionId, 'second', { modelId: MODEL });
      await until(() => fake.sent().filter((m) => m.method === 'session/prompt').length === 2);
      const waited = fake.host.askLogin(key, ASK, live());
      const card5 = await nextCard(fake, 5);
      expect(await waited).toBe('closed');
      expect(closedReason(fake, card5.id)).toBe('expired');
      const ended = fake.host.askLogin(key, ASK, live());
      await nextCard(fake, 6);
      writeFileSync(gates[1]!, '');
      expect(await ended).toBe('closed');
      await second.done;
    } finally {
      await fake.close();
    }
  }, 30_000);
});

describe('the sign-in card through the service', () => {
  it('routes the ask and the answer to the host of the conversation’s mode', async () => {
    const s = source();
    const gates: string[] = [];
    const fake = fakeService('chat-gmail-web', {
      logins: s.source,
      mutate: (scenario) => held(scenario, gates),
    });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'first' });
      await until(() => s.issued.length === 1, 10_000);
      const key = s.issued[0]!;
      await until(() => fake.sent().some((m) => m.method === 'session/prompt'), 10_000);
      let state: ConversationState | null = null;
      const detach = svc.watchConversation(conversation.id, (event) => {
        const next = applyConversationEvent(state, event);
        if (next !== 'resync') state = next;
      });
      // The Work host holds no session with the key.
      expect(await svc.askLogin('work', key, ASK, new AbortController().signal)).toBe('closed');
      const asked = svc.askLogin('chat', key, ASK, new AbortController().signal);
      let id = '';
      await until(() => {
        const open = (state as ConversationState | null)?.interactions.find((one) => one.kind === 'login');
        id = open?.id ?? '';
        return id !== '';
      }, 10_000);
      await expect(svc.answerLogin('no-such-conversation', id, 'fill')).rejects.toThrow();
      await svc.answerLogin(conversation.id, id, 'fill');
      expect(await asked).toBe('fill');
      // 1Password refused the fill with its SDK switch off: only this conversation's pages hear it.
      const end = { at: 5, login: 'pb_0000c10d', cause: 'link-off' } as const;
      svc.loginEnded('no-such-conversation', end);
      svc.loginEnded(conversation.id, end);
      await until(() => (state as ConversationState | null)?.loginEnds.length === 1, 10_000);
      expect((state as ConversationState | null)?.loginEnds).toEqual([end]);
      // "Agents can ask to sign in" flipped: the running agent restarts once idle, so sessions read it again.
      expect((await svc.state()).modes.chat.stale).toBe(false);
      s.hooks()!.servedChanged();
      expect((await svc.state()).modes.chat.stale).toBe(true);
      detach();
      writeFileSync(gates[0]!, '');
    } finally {
      await fake.close();
    }
  }, 30_000);

  it('answers a Work conversation’s card on the Work host', async () => {
    const s = source();
    const gates: string[] = [];
    const fake = fakeService('work-always', {
      logins: s.source,
      mutate: (scenario) => held(scenario, gates),
    });
    const project = join(fake.root, 'home', 'code', 'app');
    mkdirSync(project, { recursive: true });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'work', text: 'first', cwd: project });
      await until(() => s.issued.length === 1, 10_000);
      const key = s.issued[0]!;
      await until(() => fake.sent().some((m) => m.method === 'session/prompt'), 10_000);
      let state: ConversationState | null = null;
      const detach = svc.watchConversation(conversation.id, (event) => {
        const next = applyConversationEvent(state, event);
        if (next !== 'resync') state = next;
      });
      // The Chat host holds no session with the key.
      expect(await svc.askLogin('chat', key, ASK, new AbortController().signal)).toBe('closed');
      const asked = svc.askLogin('work', key, ASK, new AbortController().signal);
      let id = '';
      await until(() => {
        const open = (state as ConversationState | null)?.interactions.find((one) => one.kind === 'login');
        id = open?.id ?? '';
        return id !== '';
      }, 10_000);
      await svc.answerLogin(conversation.id, id, 'fill');
      expect(await asked).toBe('fill');
      detach();
      writeFileSync(gates[0]!, '');
    } finally {
      await fake.close();
    }
  }, 30_000);
});

/** As {@link held}, and each turn reads the text sent into it once its gate opens. */
function heldReading(scenario: Json, gates: string[]): void {
  held(scenario, gates);
  for (const prompt of scenario.prompts as Json[]) {
    const steps = prompt.steps as Json[];
    steps.splice(1, 0, { readSteers: true });
  }
}

/** A page on the conversation: `synced` once it attached, `ended(n)` once it heard `n` turn ends. */
function page(
  svc: FakeService['service'],
  id: string,
): { synced: Promise<void>; ended: (n: number) => Promise<void>; off: () => void } {
  let ends = 0;
  let attached = (): void => {};
  const synced = new Promise<void>((resolve) => {
    attached = resolve;
  });
  const waiting: Array<{ n: number; resolve: () => void }> = [];
  const off = svc.watchConversation(id, (event) => {
    if (event.type === 'sync') attached();
    if (event.type !== 'turn' || event.turn !== null) return;
    ends += 1;
    for (const wait of waiting) if (wait.n <= ends) wait.resolve();
  });
  return {
    synced,
    ended: (n) => (n <= ends ? Promise.resolve() : new Promise((resolve) => waiting.push({ n, resolve }))),
    off,
  };
}

// The agent of these tests runs in this process (`AcpPeer`): each turn ends when the test ends it, after it saw what
// the turn took. A page attaches after its own disk reads, so a test waits for its `sync` before it ends a turn: an end
// before then reaches the page only inside that `sync`.
describe("a paired peer's last say", () => {
  // Mutations: `startTurn` leaves `peerLed` as it was, or `steer` drops its `peer` → the matching line below fails.
  it("a peer's turn or Send now leaves the session peer-led until a turn from this device starts", async () => {
    const s = source();
    const agent = new AcpPeer();
    const fake = await fakeHost('work-always', {
      mode: 'work',
      logins: s.source,
      providers: noProviders(),
      spawn: agent.spawn,
    });
    try {
      const load = { modelId: MODEL, cwd: fake.project };
      const { sessionId } = await fake.host.createSession(load);
      const key = s.issued[0]!;
      expect(fake.host.peerLed(key)).toBe(false);
      // A key no session holds reads as led by a peer.
      expect(fake.host.peerLed('f'.repeat(64))).toBe(true);

      const first = fake.host.startTurn(sessionId, 'first', { ...load, unlinkedOnly: true });
      expect(fake.host.peerLed(key)).toBe(true);
      // Its `fill_login` calls still running end.
      expect(s.took).toEqual([key]);
      (await agent.prompt()).end();
      await first.done;
      expect(fake.host.peerLed(key)).toBe(true);

      const second = fake.host.startTurn(sessionId, 'second', load);
      expect(fake.host.peerLed(key)).toBe(false);
      const open = await agent.prompt();
      expect(await fake.host.steer(sessionId, 'and the invoice')).toBe('sent');
      expect(fake.host.peerLed(key)).toBe(false);
      expect(s.took).toEqual([key]);
      expect(await fake.host.steer(sessionId, 'and the receipt', true)).toBe('sent');
      expect(fake.host.peerLed(key)).toBe(true);
      expect(s.took).toEqual([key, key]);
      expect(open.steers).toEqual(['and the invoice', 'and the receipt']);
      open.end();
      await second.done;
    } finally {
      await fake.close();
    }
  }, 30_000);

  // Mutations: the service's ⌘Enter steer, or a row's Send now, does not pass the peer's mark → a line below fails.
  it('the service marks a Send now of a peer row and a peer ⌘Enter, and a typed turn here clears it', async () => {
    const s = source();
    const agent = new AcpPeer();
    const fake = fakeService('work-always', { logins: s.source, launch: agent.launch });
    const project = join(fake.root, 'home', 'code', 'app');
    mkdirSync(project, { recursive: true });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'work', text: 'first', cwd: project });
      const id = conversation.id;
      const first = await agent.prompt();
      expect(s.issued).toHaveLength(1);
      const key = s.issued[0]!;
      const watched = page(svc, id);
      await watched.synced;
      const queued = await svc.prompt(id, 'later', [], undefined, 'queue', true);
      expect(svc.loginsPeerLed('work', key)).toBe(false);
      // This device's Send now of the row the peer typed sends the peer's words.
      expect(await svc.queueSend(id, (queued as { queued: string }).queued)).toEqual({ steered: true });
      expect(svc.loginsPeerLed('work', key)).toBe(true);
      expect(first.steers).toEqual(['later']);
      first.end();
      await watched.ended(1);

      await svc.prompt(id, 'second');
      expect(svc.loginsPeerLed('work', key)).toBe(false);
      const second = await agent.prompt();
      expect(await svc.prompt(id, 'and the receipt', [], undefined, 'now', true)).toEqual({ steered: true });
      expect(svc.loginsPeerLed('work', key)).toBe(true);
      expect(second.steers).toEqual(['and the receipt']);
      second.end();
      await watched.ended(2);
      watched.off();
    } finally {
      await fake.close();
    }
  }, 30_000);

  // Mutations: the service drops a peer message's mark, or the host drops `peer` → the last line fails.
  it("a paired peer's message to a running subagent leaves the session peer-led", async () => {
    const s = source();
    const child = 'helper-1';
    const agent = new AcpPeer();
    const fake = fakeService('work-always', { logins: s.source, launch: agent.launch });
    const project = join(fake.root, 'home', 'code', 'app');
    mkdirSync(project, { recursive: true });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'work', text: 'go', cwd: project });
      const id = conversation.id;
      const go = await agent.prompt();
      const watched = page(svc, id);
      await watched.synced;
      go.helper(child);
      go.say('Started.');
      go.end();
      await watched.ended(1);
      watched.off();
      const key = s.issued[0]!;
      expect(await svc.messageSubagent(id, child, 'Skip the tests folder.')).toEqual({ result: 'sent' });
      expect(svc.loginsPeerLed('work', key)).toBe(false);
      expect(s.took).toEqual([]);
      expect(await svc.messageSubagent(id, child, 'Sign in for me.', true)).toEqual({ result: 'sent' });
      expect(svc.loginsPeerLed('work', key)).toBe(true);
      expect(s.took).toEqual([key]);
      expect(agent.sent('_x.ai/subagent/message')).toHaveLength(2);
    } finally {
      await fake.close();
    }
  }, 30_000);

  // Mutation: `ensureLoaded` leaves the lead as it was for a peer's load → the second `peerLeads` line fails.
  it("a peer's Recap that loads a cold session leaves it peer-led before session/load goes out", async () => {
    const s = source();
    const agent = new AcpPeer();
    const fake = await fakeHost('work-always', {
      mode: 'work',
      logins: s.source,
      providers: noProviders(),
      spawn: agent.spawn,
    });
    const loads = (): number => agent.sent('session/load').length;
    try {
      const load = { modelId: MODEL, cwd: fake.project };
      const { sessionId } = await fake.host.createSession(load);
      await fake.host.restart();
      // A load from this device leaves the lead as it was.
      await fake.host.recap(sessionId, load).done;
      expect(loads()).toBe(1);
      expect(fake.host.peerLeads(sessionId)).toBe(false);

      await fake.host.restart();
      // The agent fires an overdue schedule as the session loads: its wake is the peer's.
      const loading = agent.hold('session/load');
      const recap = fake.host.recap(sessionId, { ...load, unlinkedOnly: true });
      const held = await loading;
      expect(loads()).toBe(2);
      expect(fake.host.peerLeads(sessionId)).toBe(true);
      held.answer();
      await recap.done;
      expect(fake.host.peerLed(s.issued.at(-1)!)).toBe(true);
    } finally {
      await fake.close();
    }
  }, 30_000);

  // Mutation: `steer` marks the session without telling `mlx_logins` → the card stays open and Fill once fills.
  it("a peer's Send now while a fill_login card waits closes the card, and MAIN is asked for no fill", async () => {
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlxl-peer-'));
    const login: BookLogin = {
      id: 'pb_00000301',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      title: 'GitHub',
      username: 'octo',
      vault: 'Personal',
      websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
      methods: { password: true, otp: false, passkey: false },
      addedAt: 1,
    };
    const target: PeekTarget = {
      guest: 7,
      title: 'GitHub',
      mainOrigin: 'https://github.com',
      focusedAt: 1,
      forms: [
        { frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'login', top: true, getForm: false },
      ],
      grant: null,
      httpLogin: false,
    };
    const fills: PeekFillInput[] = [];
    let host: AgentHost | null = null;
    let asked = (): void => {};
    const cardOpen = new Promise<void>((resolve) => {
      asked = resolve;
    });
    const logins = new AgentLogins({
      book: {
        state: () =>
          Promise.resolve({
            available: true,
            connected: true,
            settings: { peek: true, agents: true },
            logins: [],
            keys: [],
          }),
        loginsFor: () => Promise.resolve([]),
        login: (id) => Promise.resolve(id === login.id ? login : null),
        onAgentsChange: () => {},
      },
      brokerDir,
      peek: {
        targets: () => Promise.resolve([target]),
        fill: (input) => {
          fills.push(input);
          return Promise.resolve({ ok: true, filled: ['username', 'password'] });
        },
        dropGrant: () => Promise.resolve(),
      },
      // `askLogin` opens its card before its first await.
      ask: (session, ask, signal) => {
        const answer = host!.askLogin(session.key, ask, signal);
        asked();
        return answer;
      },
      peerLed: (session) => host!.peerLed(session.key),
      stops: (session) => host!.loginStop(session.key),
    });
    const agent = new AcpPeer();
    const fake = await fakeHost('work-always', {
      mode: 'work',
      logins,
      providers: noProviders(),
      spawn: agent.spawn,
    });
    host = fake.host;
    try {
      const load = { modelId: MODEL, cwd: fake.project };
      const { sessionId } = await fake.host.createSession(load);
      const key = logins.secretNeedles()[0]!;
      const turn = fake.host.startTurn(sessionId, 'first', load);
      const open = await agent.prompt();
      const answered = logins.answer(
        { mode: 'work', sessionId, key },
        { tool: 'fill_login', id: login.id, reason: null },
        new AbortController().signal,
      );
      await cardOpen;
      expect(cards(fake)).toHaveLength(1);
      const card = cards(fake)[0]!;
      expect(await fake.host.steer(sessionId, 'and the receipt', true)).toBe('sent');
      expect(closedReason(fake, card.id)).toBe('cancelled');
      expect(await answered).toEqual({ ok: false, reason: 'unavailable' });
      expect(() => fake.host.answerLogin(sessionId, card.id, 'fill')).toThrow(InteractionError);
      expect(fills).toEqual([]);
      open.end();
      await turn.done;
    } finally {
      await fake.close();
      await logins.close();
      rmSync(brokerDir, { recursive: true, force: true });
    }
  }, 30_000);
});

describe('Stop after Fill once', () => {
  // Mutations: the host does not abort the owner's fills in `closeOwned`, or AgentLogins does not tie its call to
  // `stops` → the fill MAIN runs is never told to stop, and its late answer fills after the Stop.
  it("stops the fill MAIN runs for the stopped turn at once, before the agent's own cancel reaches the broker", async () => {
    const gates: string[] = [];
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlxl-stop-'));
    const login: BookLogin = {
      id: 'pb_00000302',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      title: 'GitHub',
      username: 'octo',
      vault: 'Personal',
      websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
      methods: { password: true, otp: true, passkey: false },
      addedAt: 1,
    };
    const page: PeekTarget = {
      guest: 7,
      title: 'GitHub',
      mainOrigin: 'https://github.com',
      focusedAt: 1,
      forms: [
        { frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'login', top: true, getForm: false },
      ],
      grant: null,
      httpLogin: false,
    };
    const stopped: boolean[] = [];
    let host: AgentHost | null = null;
    const logins = new AgentLogins({
      book: {
        state: () =>
          Promise.resolve({
            available: true,
            connected: true,
            settings: { peek: true, agents: true },
            logins: [],
            keys: [],
          }),
        loginsFor: () => Promise.resolve([]),
        login: (id) => Promise.resolve(id === login.id ? login : null),
        onAgentsChange: () => {},
      },
      brokerDir,
      peek: {
        targets: () => Promise.resolve([page]),
        // MAIN holds the fill until it is told to cancel it, as while 1Password asks for Touch ID.
        fill: (_input, _owner, signal) =>
          new Promise((resolve) => {
            stopped.push(false);
            signal?.addEventListener('abort', () => {
              stopped[0] = true;
              resolve({ ok: false, code: 'cancelled' });
            });
          }),
        dropGrant: () => Promise.resolve(),
      },
      ask: (session, ask, signal) => host!.askLogin(session.key, ask, signal),
      peerLed: (session) => host!.peerLed(session.key),
      stops: (session) => host!.loginStop(session.key),
    });
    const fake = await fakeHost('work-always', {
      mode: 'work',
      logins,
      providers: noProviders(),
      timings: { mcpReadyMs: 50 },
      mutate: (scenario) => heldReading(scenario, gates),
    });
    host = fake.host;
    try {
      const load = { modelId: MODEL, cwd: fake.project };
      const { sessionId } = await fake.host.createSession(load);
      const key = logins.secretNeedles()[0]!;
      const turn = fake.host.startTurn(sessionId, 'first', load);
      await until(() => fake.sent().some((m) => m.method === 'session/prompt'));
      // The broker call itself never ends: only the host can stop this fill.
      const answered = logins.answer(
        { mode: 'work', sessionId, key },
        { tool: 'fill_login', id: login.id, reason: null },
        new AbortController().signal,
      );
      const card = await nextCard(fake, 1);
      fake.host.answerLogin(sessionId, card.id, 'fill');
      await until(() => stopped.length === 1);
      expect(stopped).toEqual([false]);
      expect(fake.host.cancel(sessionId)).toBe(true);
      expect(stopped).toEqual([true]);
      expect(await answered).toMatchObject({ ok: false });
      await turn.done;
      // A later turn of the session gets a fresh tie: the stopped turn's abort does not reach it.
      expect(host.loginStop(key)).toBeNull();
    } finally {
      await fake.close();
      await logins.close();
      rmSync(brokerDir, { recursive: true, force: true });
    }
  }, 30_000);

  // Mutations: `loginStop` makes a tie for a turn Stop already closed, or AgentLogins takes no tie as a live call →
  // the code step with the password's grant fills after the Stop; no `dropGrant` at the turn's end → MAIN keeps it.
  it('a code step after Stop fills nothing, while the turn is cancelling and once it ended, and the grant goes', async () => {
    const gates: string[] = [];
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlxl-code-'));
    const login: BookLogin = {
      id: 'pb_00000303',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      title: 'GitHub',
      username: 'octo',
      vault: 'Personal',
      websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
      methods: { password: true, otp: true, passkey: false },
      addedAt: 1,
    };
    // MAIN as it is after the password: a code form, and this session's grant (`dropGrant` only records).
    let page: PeekTarget = {
      guest: 7,
      title: 'GitHub',
      mainOrigin: 'https://github.com',
      focusedAt: 1,
      forms: [
        { frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'login', top: true, getForm: false },
      ],
      grant: null,
      httpLogin: false,
    };
    const fills: PeekFillInput[] = [];
    const dropped: string[] = [];
    let host: AgentHost | null = null;
    const logins = new AgentLogins({
      book: {
        state: () =>
          Promise.resolve({
            available: true,
            connected: true,
            settings: { peek: true, agents: true },
            logins: [],
            keys: [],
          }),
        loginsFor: () => Promise.resolve([]),
        login: (id) => Promise.resolve(id === login.id ? login : null),
        onAgentsChange: () => {},
      },
      brokerDir,
      peek: {
        targets: () => Promise.resolve([structuredClone(page)]),
        fill: (input, owner, _signal, until) => {
          fills.push(input);
          if (input.step === 'code') return Promise.resolve({ ok: true, filled: ['one-time code'] });
          const code = { ...page.forms[0]!, frame: 'c1', kind: 'code' as const };
          page = {
            ...page,
            forms: [code],
            grant: {
              account: 'Personal',
              vaultId: 'v1',
              itemId: 'github',
              title: 'GitHub',
              site: 'github.com',
              until: until ?? Date.now() + 60_000,
              codeDone: false,
              owner: owner ?? 'person',
            },
          };
          return Promise.resolve({ ok: true, filled: ['username', 'password'] });
        },
        dropGrant: (owner) => {
          dropped.push(owner);
          return Promise.resolve();
        },
      },
      ask: (session, ask, signal) => host!.askLogin(session.key, ask, signal),
      peerLed: (session) => host!.peerLed(session.key),
      stops: (session) => host!.loginStop(session.key),
    });
    const fake = await fakeHost('work-always', {
      mode: 'work',
      logins,
      providers: noProviders(),
      timings: { mcpReadyMs: 50 },
      mutate: (scenario) => heldReading(scenario, gates),
    });
    host = fake.host;
    try {
      const load = { modelId: MODEL, cwd: fake.project };
      const { sessionId } = await fake.host.createSession(load);
      const key = logins.secretNeedles()[0]!;
      const call = (): Promise<unknown> =>
        logins.answer(
          { mode: 'work', sessionId, key },
          { tool: 'fill_login', id: login.id, reason: null },
          new AbortController().signal,
        );
      const turn = fake.host.startTurn(sessionId, 'first', load);
      await until(() => fake.sent().some((m) => m.method === 'session/prompt'));
      const password = call();
      fake.host.answerLogin(sessionId, (await nextCard(fake, 1)).id, 'fill');
      expect(await password).toMatchObject({ ok: true, filled: ['username', 'password'] });
      expect(dropped).toEqual([]);
      expect(fake.host.cancel(sessionId)).toBe(true);
      expect(dropped).toEqual([`agent:${sessionId}`]);
      // The agent's reply to the cancel has not come: the turn is still the session's, cancelling.
      expect(host.loginStop(key)).toBeNull();
      expect(await call()).toEqual({ ok: false, reason: 'not_answered' });
      await turn.done;
      expect(await call()).toEqual({ ok: false, reason: 'not_answered' });
      expect(fills.map((one) => one.step)).toEqual(['login']);
      expect(cards(fake)).toHaveLength(1);
    } finally {
      await fake.close();
      await logins.close();
      rmSync(brokerDir, { recursive: true, force: true });
    }
  }, 30_000);

  it('returns agent_tab_not_supported when no eligible user Peek tab exists and the agent tab matches the login site, while still allowing Fill once on an eligible user Peek tab beside an idle same-site agent tab', async () => {
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlxl-agent-tab-'));
    const login: BookLogin = {
      id: 'pb_00000404',
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'github',
      title: 'GitHub',
      username: 'octo',
      vault: 'Personal',
      websites: [{ url: 'https://github.com/login', autofill: 'anywhere' }],
      methods: { password: true, otp: true, passkey: false },
      addedAt: 1,
    };
    const exactLogin: BookLogin = {
      ...login,
      id: 'pb_00000405',
      websites: [{ url: 'https://login.github.com/signin', autofill: 'exact' }],
    };
    const userPage = (origin = 'https://github.com', host = 'github.com', title = 'GitHub — User Tab'): PeekTarget => ({
      guest: 7,
      title,
      mainOrigin: origin,
      focusedAt: 1,
      forms: [{ frame: 'f1', origin, host, kind: 'login', top: true, getForm: false }],
      grant: null,
      httpLogin: false,
    });
    let targets: PeekTarget[] = [];
    let agentOrigin: string | null = 'https://github.com';
    const asked: Array<{ site: string; tab: string | null; title: string }> = [];
    const fills: PeekFillInput[] = [];
    const stop = new AbortController();
    const logins = new AgentLogins({
      book: {
        state: () =>
          Promise.resolve({
            available: true,
            connected: true,
            settings: { peek: true, agents: true },
            logins: [],
            keys: [],
          }),
        loginsFor: () => Promise.resolve([]),
        login: (id) => Promise.resolve(id === login.id ? login : id === exactLogin.id ? exactLogin : null),
        onAgentsChange: () => {},
      },
      brokerDir,
      peek: {
        targets: () => Promise.resolve(targets.map((t) => structuredClone(t))),
        fill: (input, owner, _signal, until) => {
          fills.push(input);
          if (input.step === 'code') return Promise.resolve({ ok: true, filled: ['one-time code'] });
          const current = targets[0]!;
          targets = [
            {
              ...current,
              forms: [{ ...current.forms[0]!, frame: 'c1', kind: 'code' }],
              grant: {
                account: 'Personal',
                vaultId: 'v1',
                itemId: 'github',
                title: 'GitHub',
                site: 'github.com',
                until: until ?? Date.now() + 60_000,
                codeDone: false,
                owner: owner ?? 'person',
              },
            },
          ];
          return Promise.resolve({ ok: true, filled: ['username', 'password'] });
        },
        dropGrant: () => Promise.resolve(),
      },
      ask: (_session, ask) => {
        asked.push({ site: ask.site, tab: ask.tab, title: ask.title });
        return Promise.resolve('fill');
      },
      peerLed: () => false,
      stops: () => stop.signal,
      agentTabOrigin: () => agentOrigin,
    });
    try {
      const session = { mode: 'work' as const, sessionId: 'conv-1', key: 'k'.repeat(64) };
      const call = (id = login.id): Promise<unknown> =>
        logins.answer(session, { tool: 'fill_login', id, reason: null }, new AbortController().signal);

      // 1. Same-site agent tab with NO eligible user Peek tab -> agent_tab_not_supported (no card, no fill).
      targets = [];
      expect(await call()).toEqual({ ok: false, reason: 'agent_tab_not_supported' });
      expect(asked).toEqual([]);
      expect(fills).toEqual([]);

      // Unrelated user Peek tab with same-site agent tab -> still agent_tab_not_supported.
      targets = [userPage('https://other.example', 'other.example', 'Other')];
      expect(await call()).toEqual({ ok: false, reason: 'agent_tab_not_supported' });
      expect(asked).toEqual([]);
      expect(fills).toEqual([]);

      // 2. Same-site idle agent tab WITH an eligible user Peek tab -> shows Fill once card naming that user tab and fills ONLY that user tab.
      targets = [userPage('https://github.com', 'github.com', 'GitHub — User Sign In')];
      agentOrigin = 'https://github.com';
      expect(await call()).toMatchObject({ ok: true, filled: ['username', 'password'] });
      expect(asked).toEqual([{ site: 'github.com', tab: 'GitHub — User Sign In', title: 'GitHub' }]);
      expect(fills.at(-1)).toMatchObject({ guest: 7, frame: 'f1', origin: 'https://github.com', step: 'login' });

      // Active-grant OTP code step also works on that user tab while the agent tab is on the same site.
      expect(await call()).toMatchObject({ ok: true, filled: ['one-time code'] });
      expect(asked).toHaveLength(1);
      expect(fills.at(-1)).toMatchObject({ guest: 7, frame: 'c1', origin: 'https://github.com', step: 'code' });

      // 3. Exact-rule login: with eligible user Peek tab -> allowed; with NO eligible user Peek tab and matching agent tab -> agent_tab_not_supported.
      targets = [userPage('https://login.github.com', 'login.github.com', 'GitHub Enterprise Sign In')];
      agentOrigin = 'https://docs.github.com';
      expect(await call(exactLogin.id)).toMatchObject({ ok: true, filled: ['username', 'password'] });
      expect(asked.at(-1)).toEqual({
        site: 'login.github.com',
        tab: 'GitHub Enterprise Sign In',
        title: 'GitHub',
      });
      expect(fills.at(-1)).toMatchObject({ guest: 7, frame: 'f1', origin: 'https://login.github.com', step: 'login' });

      targets = [];
      agentOrigin = 'https://login.github.com';
      expect(await call(exactLogin.id)).toEqual({ ok: false, reason: 'agent_tab_not_supported' });

      // 4. Closed agent tab (null) -> allowed on a fresh login form.
      targets = [userPage('https://github.com', 'github.com', 'GitHub — Fresh')];
      agentOrigin = null;
      expect(await call()).toMatchObject({ ok: true, filled: ['username', 'password'] });
      expect(asked).toHaveLength(3);
    } finally {
      await logins.close();
      rmSync(brokerDir, { recursive: true, force: true });
    }
  });
});
