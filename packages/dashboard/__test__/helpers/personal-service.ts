/**
 * Personal as the app has it, on a real store with its real clock, runner, tools and socket. The chat service, the
 * agent of a run, the engine, the web and MAIN are played, and time stands still until the test moves it.
 */

import { onTestFinished } from 'vite-plus/test';

import { ApiError } from '../../src/api/errors.js';
import { askPersonal } from '../../src/chat/personal/broker-client.js';
import type { SourceGap } from '../../src/chat/source-gap.js';
import type { TurnOutcome } from '../../src/chat/types.js';
import type {
  AccountsOn,
  PersonalCommand,
  PersonalControl,
  PersonalMainPort,
  Presence,
  ThreadHost,
  ThreadPrompt,
} from '../../src/personal/ports.js';
import { type PersonalDeps, PersonalService } from '../../src/personal/service.js';
import type { PersonalStart, PersonalState, ThreadPartBody } from '../../src/personal/types.js';
import { FakeChecker, FakeNotices, FakeRunHost, settle } from './personal-fakes.js';
import { START, tempDir } from './personal-store.js';

type ToolArgs = Record<string, string | number>;

interface FakeSession {
  id: string;
  created: Parameters<ThreadHost['create']>[0];
  /** What went to the agent with its hidden block, oldest first. */
  sent: Array<{ prompt: ThreadPrompt; note: string; modelId: string | null }>;
  queue: ThreadPrompt[];
  turn: { startedAt: number } | null;
  addresses: Set<string>;
  used: { used: number; window: number } | null;
  /** Of its tools. Null: the agent does not hold the session. */
  key: string | null;
  /** What it got servers for as it was made or loaded. */
  accounts: AccountsOn;
  isClosed: boolean;
  entries: ThreadPartBody['entries'];
}

/** The chat service of the thread: one session after the other, a queue, and no agent. */
export class FakeThread implements ThreadHost {
  readonly sessions = new Map<string, FakeSession>();
  /** What was asked of the host, in order: `create thread-1`, `close thread-1`, `stop`. */
  readonly calls: string[] = [];
  /** The next `create` fails with it. */
  failure: Error | null = null;
  /** `create` waits for it. */
  gate: Promise<void> | null = null;
  service!: PersonalService;
  /** The accounts that are connected and on now. */
  on: () => AccountsOn = () => ({ mail: [], messages: false, github: false });
  private made = 0;

  constructor(private readonly now: () => number) {}

  get last(): FakeSession {
    const session = [...this.sessions.values()].at(-1);
    if (session === undefined) throw new Error('no session was made');
    return session;
  }

  /** The hidden block of the newest message. */
  get note(): string {
    return this.last.sent.at(-1)?.note ?? '';
  }

  async create(input: Parameters<ThreadHost['create']>[0]): Promise<{ conversationId: string }> {
    const { failure, gate, service } = this;
    this.failure = null;
    await gate;
    if (failure !== null) throw failure;
    if (!service.agent.serves()) throw ApiError.unavailable('The agent does not start.');
    const id = `thread-${++this.made}`;
    this.calls.push(`create ${id}`);
    const key = await this.newKey(id);
    this.sessions.set(id, {
      id,
      created: input,
      sent: [],
      queue: [],
      turn: null,
      addresses: new Set(input.addresses),
      used: null,
      key,
      accounts: this.accountsNow(),
      isClosed: false,
      entries: [],
    });
    return { conversationId: id };
  }

  /** As the host asks: Personal says for which of them a session of the thread gets a server. */
  private accountsNow(): AccountsOn {
    const [on, may] = [this.on(), this.service.agent.sources()];
    return { mail: may.mail ? on.mail : [], messages: may.messages && on.messages, github: may.github && on.github };
  }

  private async newKey(id: string): Promise<string | null> {
    const { agent } = this.service;
    await agent.fresh();
    const key = agent.issueKey('thread');
    if (key !== null) agent.bindKey(key, id);
    return key;
  }

  async prompt(id: string, input: ThreadPrompt, modelId: string | null): ReturnType<ThreadHost['prompt']> {
    const session = this.sessions.get(id);
    if (session === undefined) throw ApiError.notFound('No such conversation.');
    if (!this.service.agent.serves()) throw ApiError.unavailable('The agent does not start.');
    if (session.turn !== null) {
      session.queue.push(input);
      return { queued: `q${session.queue.length}` };
    }
    // The process ended since: the session gets its tools again.
    if (session.key === null) {
      session.key = await this.newKey(id);
      session.accounts = this.accountsNow();
    }
    this.start(session, input, modelId);
    return { turnId: `t${session.sent.length}` };
  }

  private start(session: FakeSession, prompt: ThreadPrompt, modelId: string | null): void {
    const at = this.now();
    session.turn = { startedAt: at };
    const block = this.service.agent.note({ sessionId: session.id, first: session.sent.length === 0, prompt });
    for (const address of block?.addresses ?? []) session.addresses.add(address);
    session.sent.push({ prompt, note: block?.text ?? '', modelId });
    session.entries.push({ kind: 'user', ts: at, text: prompt.text, promptIndex: session.sent.length - 1 });
    this.service.events.sent({ conversationId: session.id, prompt, at });
    this.service.events.moved(session.id);
  }

  /** The turn that runs ends. After a whole answer the next message of the queue goes; after a stop the queue waits. */
  async answer(text: string, outcome: TurnOutcome = 'completed'): Promise<void> {
    const session = this.last;
    if (session.turn === null) throw new Error('no turn runs');
    session.turn = null;
    this.service.events.answered({ conversationId: session.id, text, outcome, at: this.now() });
    const next = outcome === 'completed' ? session.queue.shift() : undefined;
    if (next !== undefined) this.start(session, next, null);
    this.service.events.moved(session.id);
    await settle();
  }

  /** One call of `mlx_personal`, over the socket. */
  tool(tool: string, args: ToolArgs = {}): Promise<string> {
    return askPersonal(this.service.agent.endpoint, { key: this.last.key ?? 'none', tool, args });
  }

  context(id: string): { used: number; window: number } | null {
    return this.sessions.get(id)?.used ?? null;
  }

  busy(id: string): boolean {
    const session = this.sessions.get(id);
    return session !== undefined && (session.turn !== null || session.queue.length > 0);
  }

  turn(id: string): { startedAt: number } | null {
    return this.sessions.get(id)?.turn ?? null;
  }

  /** The sessions got a page, a search result or a pasted part. */
  isReading = false;

  hasRead(): boolean {
    return this.isReading;
  }

  addresses(id: string): readonly string[] {
    return [...(this.sessions.get(id)?.addresses ?? [])];
  }

  accounts(id: string): AccountsOn | null {
    const session = this.sessions.get(id);
    return session === undefined || session.key === null ? null : session.accounts;
  }

  async entries(id: string): ReturnType<ThreadHost['entries']> {
    const session = this.sessions.get(id);
    if (session === undefined) throw ApiError.notFound('No such conversation.');
    return { entries: session.entries, turns: [], transcriptError: null };
  }

  async close(id: string): Promise<void> {
    this.calls.push(`close ${id}`);
    if (this.busy(id)) throw ApiError.conflict('A turn runs.', 'conversation-busy');
    const session = this.sessions.get(id);
    if (session !== undefined) session.isClosed = true;
  }

  async remove(ids: readonly string[]): Promise<void> {
    for (const id of ids) {
      this.calls.push(`remove ${id}`);
      this.sessions.delete(id);
    }
  }

  async stop(): Promise<void> {
    this.calls.push('stop');
    for (const session of this.sessions.values()) {
      session.key = null;
      if (session.turn === null) continue;
      session.turn = null;
      const { events } = this.service;
      events.answered({ conversationId: session.id, text: '', outcome: 'interrupted', at: this.now() });
    }
  }

  async wipe(): Promise<void> {
    this.calls.push('wipe');
    this.sessions.clear();
  }
}

export class FakeMain implements PersonalMainPort {
  readonly told: PersonalControl[] = [];
  say: (command: PersonalCommand) => void = () => undefined;
  presence: (presence: Presence) => void = () => undefined;

  control(control: PersonalControl): void {
    this.told.push(control);
  }
  onCommand(listener: (command: PersonalCommand) => void): void {
    this.say = listener;
  }
  onPresence(listener: (presence: Presence) => void): void {
    this.presence = listener;
  }

  /** What MAIN knows of Personal now. */
  get state(): Extract<PersonalControl, { action: 'state' }> | undefined {
    return this.told.findLast((control) => control.action === 'state');
  }
  get isAwake(): boolean {
    return this.told.findLast((control) => control.action === 'awake')?.on ?? false;
  }
}

type EngineState = Awaited<ReturnType<PersonalDeps['engine']['state']>>;

export const HERE: Presence = { asleep: false, onBattery: false, locked: false, idleSeconds: 5 };

export const FIRST_RUN: PersonalStart = {
  userName: 'Mara',
  language: 'en',
  style: 'short',
  brief: { on: false, time: '08:00', days: 'daily', wishes: '' },
  quiet: { on: false, from: '22:00', to: '07:00' },
  learn: false,
};

export interface TestService {
  service: PersonalService;
  readonly dir: string;
  readonly clock: { now: number };
  thread: FakeThread;
  runs: FakeRunHost;
  notices: FakeNotices;
  checker: FakeChecker;
  main: FakeMain;
  /** What the deps answer now. */
  world: {
    web: string | null;
    model: string | null;
    elsewhere: boolean;
    zone: string;
    engine: EngineState;
    /** The accounts of the user that are connected and on for Personal. */
    accounts: AccountsOn;
    /** Why one is not among them. */
    gap: SourceGap;
  };
  /** The answers of the model to the app's own questions, one each. */
  answers: string[];
  states: PersonalState[];
  faults: string[];
  after(ms: number): Promise<void>;
  at(moment: number): Promise<void>;
  say(text: string, more?: Partial<ThreadPrompt>): ReturnType<PersonalService['prompt']>;
  /** Says it, and Personal answers. */
  talk(text: string, answer?: string): Promise<void>;
  /** The app ends and starts again on the same folder. The agent's sessions stay. */
  restart(): Promise<void>;
}

/** Everything that waits for the end of a burst of changes has come. */
export const pushed = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 130));

export async function testService(
  options: { start?: Partial<PersonalStart> | null; dir?: string; deps?: Partial<PersonalDeps> } = {},
): Promise<TestService> {
  const clock = { now: START };
  const beats = new Set<() => void>();
  /** No session of an earlier start has the name of a new one. */
  let starts = 0;
  const world: TestService['world'] = {
    web: '# Web rules',
    model: 'model-1',
    elsewhere: false,
    zone: 'Europe/Berlin',
    accounts: { mail: [], messages: false, github: false },
    gap: 'off',
    engine: {
      inference: 'ready',
      loading: [],
      resident: [{ modelId: 'model-1', sizeBytes: null }],
      answers: [{ modelId: 'model-1', inFlight: 0, maxConcurrent: 4, queued: 0, lastStart: null }],
      requests: [],
      models: [],
      defaultModelId: 'model-1',
      active: [],
    },
  };
  const dir = options.dir ?? tempDir();
  const make = (thread: FakeThread): void => {
    test.thread = thread;
    test.runs = new FakeRunHost();
    test.checker = new FakeChecker();
    test.main = new FakeMain();
    test.states = [];
    beats.clear();
    test.service = new PersonalService({
      dir,
      thread,
      runs: test.runs,
      notices: test.notices,
      main: test.main,
      checker: () => test.checker,
      engine: {
        endpoint: async () => ({ url: 'http://127.0.0.1:1', token: 't' }),
        remote: () => world.elsewhere,
        state: async () => world.engine,
        pressure: async () => 'normal',
        pictures: () => false,
        views: () => false,
      },
      webRules: () => world.web,
      startModel: () => world.model,
      engineElsewhere: () => world.elsewhere,
      sources: () => world.accounts,
      sourceGap: () => world.gap,
      secrets: () => [],
      changed: (state) => test.states.push(state),
      now: () => clock.now,
      every: (_ms, run) => {
        beats.add(run);
        return () => beats.delete(run);
      },
      send: async () => {
        const text = test.answers.shift();
        return text === undefined ? 'busy' : { text, stopReason: 'end_turn' };
      },
      computerZone: () => world.zone,
      onFault: (where) => test.faults.push(where),
      ...options.deps,
    });
    thread.service = test.service;
    thread.on = () => world.accounts;
  };
  const test: TestService = {
    service: undefined as unknown as PersonalService,
    dir,
    clock,
    thread: undefined as unknown as FakeThread,
    runs: new FakeRunHost(),
    notices: new FakeNotices(),
    checker: new FakeChecker(),
    main: new FakeMain(),
    world,
    answers: [],
    states: [],
    faults: [],
    after: (ms) => test.at(clock.now + ms),
    async at(moment) {
      clock.now = moment;
      for (const beat of beats) beat();
      await settle();
    },
    say: (text, more = {}) => test.service.prompt({ text, pasted: [], about: null, ...more }, false),
    async talk(text, answer = 'Fine.') {
      await test.say(text);
      await test.thread.answer(answer);
    },
    async restart() {
      await test.service.close();
      const next = new FakeThread(() => clock.now);
      // The agent keeps no session before its first message, and holds none of them until it loads it again.
      for (const [id, session] of test.thread.sessions) {
        if (session.sent.length > 0) next.sessions.set(id, Object.assign(session, { key: null }));
      }
      make(Object.assign(next, { made: 100 * ++starts }));
      await test.service.open();
      await settle();
    },
  };
  make(new FakeThread(() => clock.now));
  onTestFinished(() => test.service.close());
  await test.service.open();
  if (options.start !== null) test.service.start({ ...FIRST_RUN, ...options.start });
  await settle();
  return test;
}
