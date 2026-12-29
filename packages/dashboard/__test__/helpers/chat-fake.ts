/**
 * An `AgentHost` wired to the scripted fake agent in a throwaway root under the OS temp dir. No network, no real
 * agent, no real home: the Work agent home and the Work process home are temp folders too.
 */

import {
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { AgentSessionsReader } from '../../src/agent-sessions/reader.js';
import type { RunState } from '../../src/agent-sessions/run-state.js';
import { parseUpdates, type UpdateLine } from '../../src/agent-sessions/transcript.js';
import {
  AgentHost,
  type AgentLaunch,
  type AgentHostListener,
  type AgentHostOptions,
  type HostTimings,
  type McpClosed,
  type TurnResult,
} from '../../src/chat/agent/agent-host.js';
import type { InferenceEndpoint } from '../../src/chat/agent/endpoint.js';
import { ANSWER_TOKENS_DEFAULT } from '../../src/chat/answer-tokens.js';
import { NOW_NOTE_MARKER } from '../../src/chat/attachment-rule.js';
import { readWorkIndexSync, workIds } from '../../src/chat/index-file.js';
import { chatPaths, personalPaths, type ChatPaths } from '../../src/chat/paths.js';
import { MemorySecretStore, type SecretStore } from '../../src/chat/providers/secrets.js';
import { ProvidersService } from '../../src/chat/providers/service.js';
import type { ProviderSource } from '../../src/chat/providers/source.js';
import { ChatService, type ChatServiceOptions, type PersonalSide } from '../../src/chat/service.js';
import type {
  AgentModeState,
  ChatMode,
  CommandView,
  CompactionState,
  CompactOutcome,
  ConversationEvent,
  ConversationNotice,
  HookRunState,
  Interaction,
  LiveActivity,
  RecapEnd,
  RecapState,
  RunView,
  TurnEnd,
  TurnState,
} from '../../src/chat/types.js';
import type { WebResult } from '../../src/chat/web/result-text.js';
import type { KeyKind, PersonalAgentSource, ThreadEvents, ThreadPrompt } from '../../src/personal/ports.js';
import type { PersonalState } from '../../src/personal/types.js';
import { startFakeEngine, type EngineScript, type FakeEngine } from './fake-engine.js';

export const FAKE_AGENT = fileURLToPath(new URL('./fake-agent.mjs', import.meta.url));
export const SCENARIOS = fileURLToPath(new URL('../fixtures/chat-scenarios/', import.meta.url));
export const INFERENCE_TOKEN = 'tok-INFERENCE-0123456789abcdef';

export type Json = Record<string, unknown>;

export interface HostEvents {
  states: AgentModeState[];
  updates: Array<{ sessionId: string; line: UpdateLine }>;
  titles: Array<{ sessionId: string; title: string }>;
  turns: Array<{ sessionId: string; turn: TurnState | null }>;
  ends: Array<{ sessionId: string; result: TurnResult }>;
  interactions: Array<{ sessionId: string; interaction: Interaction }>;
  closed: Array<{ sessionId: string; id: string; reason: string }>;
  cold: string[][];
  web: Array<{ sessionId: string; result: WebResult }>;
  models: Array<{ sessionId: string; modelId: string }>;
  notices: Array<{ sessionId: string; notice: ConversationNotice }>;
  /** Each notice code the host cleared. */
  cleared: Array<{ sessionId: string; code: ConversationNotice['code'] }>;
  /** Work: sessions that passed their guard after `session/new` or `session/load`. */
  ready: string[];
  /** Work: automatic continues written to the agent. */
  continues: Array<{ sessionId: string; n: number }>;
  /** Every update line kind, automatic continue, compaction start and end, turn end and cold, in arrival order. */
  timeline: string[];
  /** Each compaction state change: the state, or null at its end (`end`: how a manual run ended). */
  compactions: Array<{ sessionId: string; compaction: CompactionState | null; end?: CompactOutcome }>;
  /** Each hook batch the agent waits on: its state at the start, then null at its end. */
  hookRuns: Array<{ sessionId: string; hookRun: HookRunState | null }>;
  /** Each recap wait: its start (the state), then null with how it ended. */
  recaps: Array<{ sessionId: string; recap: RecapState | null; end?: RecapEnd }>;
  /** Work: each change of a session's live workflow runs (the whole list). */
  runs: Array<{ sessionId: string; runs: RunView[] }>;
  /** Work: each run `state.json` the host read and sent on. */
  runStates: Array<{ sessionId: string; state: RunState; fileTs: number }>;
  /** Update lines and runs events, in the order the host sent them. */
  order: Array<
    { kind: 'update'; sessionId: string; line: UpdateLine } | { kind: 'runs'; sessionId: string; runs: RunView[] }
  >;
  /** Work: each live-facts event (helper progress), as the host sent it. */
  activity: Array<{ sessionId: string; live: LiveActivity }>;
  /** Each change of the commands a session may send, as the host sent it. */
  commands: Array<{ sessionId: string; commands: CommandView[] | null }>;
  /** Work: each MCP card that closed, with what its history line holds. */
  mcp: Array<{ sessionId: string; closed: McpClosed }>;
  /** Work: each "finished in the browser" of a page opened from a link card: the server's own name. */
  mcpDone: Array<{ sessionId: string; server: string }>;
  /** Each fork whose reply came after its soft deadline: the original and the copy. */
  forks: Array<{ sessionId: string; copyId: string }>;
}

/** An endpoint file model that is its own base, as an MLX folder with no build words in its name. */
export function endpointModel(name: string, path: string): InferenceEndpoint['models'][number] {
  return { name, path, base: name, variant: 'MLX', format: 'mlx' };
}

/** Personal as its page sees it, before anything happened. */
export function personalState(more: Partial<PersonalState> = {}): PersonalState {
  return {
    on: true,
    isSetUp: true,
    problem: null,
    agentName: 'Ada',
    zone: 'Europe/Berlin',
    isPaused: false,
    pausedUntil: null,
    conversationId: null,
    now: { turn: null, running: null, waiting: null, next: null },
    needs: 0,
    unread: [],
    notSet: null,
    engineElsewhere: null,
    sources: { mail: false, messages: false, github: false },
    rev: { thread: 0, messages: 0, jobs: 0, notes: 0, activity: 0, settings: 0 },
    ...more,
  };
}

/** The hidden block of a message as Personal writes it. */
export function nowBlock(words: string): string {
  return `${NOW_NOTE_MARKER}\n<now>\n${words}\n</now>`;
}

/** The rest of Personal, as the chat service and its agent host meet it: keys with no socket, and every event kept. */
export class FakePersonal implements PersonalSide {
  serves = true;
  /** The hidden block of the next messages; null sends none. */
  block: { text: string; addresses: string[] } | null = { text: nowBlock('The clock says 08:14.'), addresses: [] };
  /** The sentence that refuses a web call, or null. */
  refusal: (value: string) => string | null = () => null;
  readonly webCalls: Array<Parameters<PersonalAgentSource['refuseWeb']>[0]> = [];
  /** The accounts that a session of the thread gets. */
  accounts: PersonalState['sources'] = { mail: false, messages: false, github: false };
  /** How often a session did not start with their servers. */
  accountsFailed = 0;
  /** What a session read of an account, before the text went out. */
  readonly accountReads: Array<Parameters<PersonalAgentSource['readsAccount']>[0]> = [];
  /** The store takes the mark of such a session. */
  takesMark = true;
  /** Why no message may go to the agent now, or null. */
  stays: string | null = null;
  needles: string[] = [];
  /** How often a run was asked to end for the user. */
  madeWay = 0;
  current = personalState();
  readonly keys: Array<{ key: string; kind: KeyKind; runId: string | null; sessionId: string | null }> = [];
  readonly revoked: string[] = [];
  readonly notes: Array<{ sessionId: string; first: boolean; prompt: ThreadPrompt }> = [];
  /** What the store has of the user's typed words. */
  typed: string[] = [];
  readonly sent: Array<Parameters<ThreadEvents['sent']>[0]> = [];
  readonly answered: Array<Parameters<ThreadEvents['answered']>[0]> = [];
  readonly moved: string[] = [];
  readonly events: ThreadEvents = {
    sent: (input) => void this.sent.push(input),
    answered: (input) => void this.answered.push(input),
    moved: (id) => void this.moved.push(id),
  };
  readonly agent: PersonalAgentSource;

  constructor(more: Partial<PersonalAgentSource> = {}) {
    this.agent = {
      serves: () => this.serves,
      endpoint: '/tmp/fake-personal.sock',
      issueKey: (kind, runId = null) => {
        const key = `personal-key-${this.keys.length}`;
        this.keys.push({ key, kind, runId, sessionId: null });
        return key;
      },
      bindKey: (key, sessionId) => {
        for (const entry of this.keys) if (entry.key === key) entry.sessionId = sessionId;
      },
      revokeKey: (key) => {
        if (key !== null) this.revoked.push(key);
      },
      fresh: () => Promise.resolve(),
      threadSystem: ({ web, sources }) => {
        const on = Object.entries(sources).flatMap(([name, isOn]) => (isOn ? [`ACCOUNT ${name}`] : []));
        return ['PERSONAL THREAD SYSTEM', ...(web === null ? [] : [web]), ...on].join('\n');
      },
      sources: () => ({ ...this.accounts }),
      sourcesFailed: () => {
        this.accountsFailed += 1;
        this.accounts = { mail: false, messages: false, github: false };
      },
      readsAccount: (input) => {
        this.accountReads.push(input);
        return this.takesMark;
      },
      note: (input) => {
        this.notes.push(input);
        return this.block;
      },
      typed: () => this.typed,
      refuseSend: () => this.stays,
      refuseWeb: (input) => {
        this.webCalls.push(input);
        return this.refusal(input.value);
      },
      secretNeedles: () => this.needles,
      makeWay: () => {
        this.madeWay += 1;
        return Promise.resolve();
      },
      ...more,
    };
  }

  state(): PersonalState {
    return this.current;
  }

  /** The keys that still open something. */
  liveKeys(): string[] {
    return this.keys.map((entry) => entry.key).filter((key) => !this.revoked.includes(key));
  }
}

export interface FakeHostOptions {
  mode?: ChatMode;
  /** Personal: what its host asks for prompts, keys and the hidden block. */
  personal?: PersonalAgentSource;
  /** Personal: the server the agent starts (default: a script that does not exist, which the fake agent never starts). */
  personalServer?: AgentHostOptions['personalServer'];
  /** Work: the folder of a session, as the sessions reader finds it. */
  sessionDir?: (sessionId: string) => string | null;
  timings?: Partial<HostTimings>;
  /** The `models` of the endpoint file (default: one model). */
  endpointModels?: InferenceEndpoint['models'];
  /** The Auto-compact setting; every model on Auto when absent. */
  autoCompactTokens?: Readonly<Record<string, number>>;
  providers?: ProviderSource;
  mutate?: (scenario: Json) => void;
  /** How the fake engine answers (default: 200 to every select call). */
  engine?: EngineScript;
  /** Work: the permission mode, as the service passes it. */
  permission?: AgentHostOptions['permission'];
  onModeAllowed?: AgentHostListener['onModeAllowed'];
  onModeMarked?: AgentHostListener['onModeMarked'];
  onModeWithdrawn?: AgentHostListener['onModeWithdrawn'];
  /** Work: the never-allow rules, and what a rule deny tells the service. */
  never?: AgentHostOptions['never'];
  /** Work: what the host reads for the `pdf` of a `read-pdf` launch. */
  pdfFacts?: AgentHostOptions['pdfFacts'];
  onRuleDenied?: AgentHostListener['onRuleDenied'];
  onWebDenied?: AgentHostListener['onWebDenied'];
  /** Gmail: the source the host asks whether a session gets `mlx_gmail` (its server then is `gmailServer`). */
  gmail?: AgentHostOptions['gmail'];
  /** iMessage: the source the host asks whether a session gets `mlx_imessage`. */
  imessage?: AgentHostOptions['imessage'];
  /** External remote-control isolation predicate passed to `AgentHost`. */
  isIsolatedExternal?: AgentHostOptions['isIsolatedExternal'];
  /** Sign-in: the source the host asks whether a session gets `mlx_logins` (its server then is `loginsServer`). */
  logins?: AgentHostOptions['logins'];
  /** Added to the Work environment (`CDPATH`, …). */
  env?: Record<string, string>;
  loginPath?: AgentHostOptions['loginPath'];
  spawn?: AgentHostOptions['spawn'];
  /** Work: the temp roots Auto covers beside the Work folder, and whose files are yours there. */
  tempRoots?: AgentHostOptions['tempRoots'];
  uid?: number;
  login?: string;
  /** The host's clock (default `Date.now`). */
  now?: () => number;
  /** Replaces the endpoint read; gets the current endpoint holder. */
  readEndpoint?: (endpoint: { current: InferenceEndpoint | null }) => Promise<InferenceEndpoint | null>;
  /** The agent to start instead of the fake one. */
  launch?: AgentLaunch;
  /** Starts the engine the endpoint names instead of the fake engine (`engine` is then unused). */
  startEngine?: () => Promise<FakeEngine>;
  /** The `mlx_web` server (default: a script that does not exist, which the fake agent never starts). */
  webServer?: AgentHostOptions['webServer'];
  readLocalLive?: AgentHostOptions['readLocalLive'];
  memoryGuard?: AgentHostOptions['memoryGuard'];
}

export interface FakeHost {
  host: AgentHost;
  root: string;
  paths: ChatPaths;
  /** Work: a project folder inside the temp root. */
  project: string;
  /** Work: the temp agent home. */
  agentHome: string;
  events: HostEvents;
  endpoint: { current: InferenceEndpoint | null };
  /** The engine the endpoint names. */
  engine: FakeEngine;
  /** Every message the fake agent received, in order. */
  sent(): Json[];
  /** Every line the fake recorded (start lines included). */
  records(): Json[];
  close(): Promise<void>;
}

/** A provider source with no provider: the web tools answer `not-configured`. */
export function noProviders(overrides: Partial<ProviderSource> = {}): ProviderSource {
  return {
    chatWeb: () => ({ searchProvider: 'none', searchKey: '', fetchProvider: 'none', fetchKey: '' }),
    workPluginDirs: () => [],
    secretNeedles: () => [],
    keysKnown: () => true,
    refreshKeys: () => Promise.resolve(),
    keyNeedles: () => [],
    markKeyCheck: () => {},
    settled: () => Promise.resolve(),
    chatSkillReady: () => Promise.resolve(true),
    resolveLinked: () => Promise.resolve(),
    summary: () => ({ search: null, searchCheck: null, firecrawl: false, fetch: null, applyPending: false }),
    ...overrides,
  };
}

/** A fetch that never reaches the network: unit tests have none. */
export const NO_NETWORK: typeof fetch = () => Promise.reject(new Error('no network in tests'));

/** The real providers service on a memory store, with no network. */
export function memoryProviders(
  paths: ChatPaths,
  options: { secrets?: SecretStore; skillsDir?: string; fetch?: typeof fetch } = {},
): ProvidersService {
  return new ProvidersService({
    paths,
    secrets: options.secrets ?? new MemorySecretStore(),
    skillsDir: options.skillsDir,
    fetch: options.fetch ?? NO_NETWORK,
  });
}

export function readScenario(name: string): Json {
  return JSON.parse(readFileSync(join(SCENARIOS, `${name}.json`), 'utf8')) as Json;
}

export async function fakeHost(name: string, options: FakeHostOptions = {}): Promise<FakeHost> {
  const root = mkdtempSync(join(tmpdir(), 'mlx-chat-test-'));
  const paths = chatPaths(join(root, 'chat'));
  const project = join(root, 'project');
  const agentHome = join(root, 'agent-home');
  const userHome = join(root, 'home');
  for (const dir of [project, agentHome, userHome]) mkdirSync(dir, { recursive: true });
  const recordTo = join(root, 'record.jsonl');
  const scenario = { ...readScenario(name), recordTo };
  options.mutate?.(scenario);
  const scenarioPath = join(root, 'scenario.json');
  writeFileSync(scenarioPath, JSON.stringify(scenario));
  const engine = await (options.startEngine?.() ?? startFakeEngine(options.engine));
  const endpoint: { current: InferenceEndpoint | null } = {
    current: {
      version: 1,
      pid: process.pid,
      url: engine.url,
      token: INFERENCE_TOKEN,
      models: options.endpointModels ?? [endpointModel('qwen3.5-4b', '/models/qwen3.5-4b')],
    },
  };
  const events: HostEvents = {
    states: [],
    updates: [],
    titles: [],
    turns: [],
    ends: [],
    interactions: [],
    closed: [],
    cold: [],
    web: [],
    models: [],
    notices: [],
    cleared: [],
    ready: [],
    continues: [],
    timeline: [],
    compactions: [],
    hookRuns: [],
    recaps: [],
    runs: [],
    runStates: [],
    order: [],
    activity: [],
    commands: [],
    mcp: [],
    mcpDone: [],
    forks: [],
  };
  const mode = options.mode ?? 'chat';
  const host = new AgentHost({
    mode,
    paths,
    resolveLaunch: () =>
      options.launch ?? {
        command: process.execPath,
        args: [FAKE_AGENT, scenarioPath],
        source: 'test',
        tag: null,
        versionVerified: false,
      },
    readEndpoint:
      options.readEndpoint === undefined ? async () => endpoint.current : () => options.readEndpoint!(endpoint),
    providers: options.providers ?? noProviders(),
    clientVersion: '0.0.0-test',
    maxAnswerTokens: () => ANSWER_TOKENS_DEFAULT,
    autoCompactTokens: () => options.autoCompactTokens ?? {},
    chatSkills: { help: 'TEST CHAT HELP', web: 'TEST CHAT WEB' },
    webServer: options.webServer ?? { command: process.execPath, script: join(root, 'no-server.js') },
    personal: () => options.personal,
    personalServer: options.personalServer ?? { command: process.execPath, script: join(root, 'no-personal.js') },
    baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: userHome, ...options.env },
    agentHome,
    homeDir: userHome,
    username: 'tester',
    timings: { stopEofMs: 300, stopTermMs: 300, ...options.timings },
    ...(options.permission === undefined ? {} : { permission: options.permission }),
    ...(options.never === undefined ? {} : { never: options.never }),
    ...(options.pdfFacts === undefined ? {} : { pdfFacts: options.pdfFacts }),
    ...(options.gmail === undefined
      ? {}
      : { gmail: options.gmail, gmailServer: { command: process.execPath, script: join(root, 'no-gmail.js') } }),
    ...(options.imessage === undefined
      ? {}
      : {
          imessage: options.imessage,
          imessageServer: { command: process.execPath, script: join(root, 'no-imessage.js') },
        }),
    ...(options.isIsolatedExternal === undefined ? {} : { isIsolatedExternal: options.isIsolatedExternal }),
    ...(options.logins === undefined
      ? {}
      : { logins: options.logins, loginsServer: { command: process.execPath, script: join(root, 'no-logins.js') } }),
    ...(options.spawn === undefined ? {} : { spawn: options.spawn }),
    ...(options.loginPath === undefined ? {} : { loginPath: options.loginPath }),
    tempRoots: options.tempRoots ?? [],
    ...(options.uid === undefined ? {} : { uid: options.uid }),
    ...(options.login === undefined ? {} : { login: options.login }),
    ...(options.now === undefined ? {} : { now: options.now }),
    ...(options.sessionDir === undefined ? {} : { sessionDir: options.sessionDir }),
    ...(options.readLocalLive === undefined ? {} : { readLocalLive: options.readLocalLive }),
    ...(options.memoryGuard === undefined ? {} : { memoryGuard: options.memoryGuard }),
    listener: {
      onSessionReady: (sessionId) => events.ready.push(sessionId),
      ...(options.onModeAllowed === undefined ? {} : { onModeAllowed: options.onModeAllowed }),
      ...(options.onModeMarked === undefined ? {} : { onModeMarked: options.onModeMarked }),
      ...(options.onModeWithdrawn === undefined ? {} : { onModeWithdrawn: options.onModeWithdrawn }),
      ...(options.onRuleDenied === undefined ? {} : { onRuleDenied: options.onRuleDenied }),
      ...(options.onWebDenied === undefined ? {} : { onWebDenied: options.onWebDenied }),
      onState: (s) => events.states.push(s),
      onUpdate: (sessionId, line) => {
        events.updates.push({ sessionId, line });
        events.timeline.push(String(line.update.sessionUpdate));
        events.order.push({ kind: 'update', sessionId, line });
      },
      onAutoContinue: (sessionId, n) => {
        events.continues.push({ sessionId, n });
        events.timeline.push(`continue ${n}`);
      },
      onTitle: (sessionId, title) => events.titles.push({ sessionId, title }),
      onTurn: (sessionId, turn) => events.turns.push({ sessionId, turn }),
      onTurnEnd: (sessionId, result) => {
        events.ends.push({ sessionId, result });
        events.timeline.push('turn end');
      },
      onInteraction: (sessionId, interaction) => events.interactions.push({ sessionId, interaction }),
      onInteractionClosed: (sessionId, id, reason) => events.closed.push({ sessionId, id, reason }),
      onMcpClosed: (sessionId, closed) => events.mcp.push({ sessionId, closed }),
      onMcpDone: (sessionId, server) => events.mcpDone.push({ sessionId, server }),
      onCold: (ids) => {
        events.cold.push(ids);
        events.timeline.push('cold');
      },
      onWebResult: (sessionId, result) => events.web.push({ sessionId, result }),
      onModel: (sessionId, modelId) => events.models.push({ sessionId, modelId }),
      onNotice: (sessionId, notice) => events.notices.push({ sessionId, notice }),
      onNoticeCleared: (sessionId, code) => events.cleared.push({ sessionId, code }),
      onCompaction: (sessionId, compaction, end) => {
        events.compactions.push({ sessionId, compaction, ...(end === undefined ? {} : { end }) });
        events.timeline.push(compaction === null ? 'compaction end' : 'compaction start');
      },
      onHookRun: (sessionId, hookRun) => {
        events.hookRuns.push({ sessionId, hookRun });
        events.timeline.push(hookRun === null ? 'hook end' : 'hook start');
      },
      onRecap: (sessionId, recap, end) => {
        events.recaps.push({ sessionId, recap, ...(end === undefined ? {} : { end }) });
        events.timeline.push(recap === null ? `recap ${end ?? ''}` : 'recap start');
      },
      onRuns: (sessionId, runs) => {
        events.runs.push({ sessionId, runs });
        events.order.push({ kind: 'runs', sessionId, runs });
      },
      onRunState: (sessionId, state, fileTs) => events.runStates.push({ sessionId, state, fileTs }),
      onActivity: (sessionId, live) => events.activity.push({ sessionId, live }),
      onCommands: (sessionId, commands) => events.commands.push({ sessionId, commands }),
      onForkLanded: (sessionId, copyId) => events.forks.push({ sessionId, copyId }),
    },
  });
  const records = (): Json[] => readRecords(recordTo);
  return {
    host,
    root,
    paths,
    project,
    agentHome,
    events,
    endpoint,
    engine,
    records,
    sent: () =>
      records()
        .filter((r) => r.kind === 'in')
        .map((r) => r.msg as Json),
    close: async () => {
      await host.close();
      await engine.close();
      rmSync(root, { recursive: true, force: true });
    },
  };
}

/**
 * The lines of a fake agent's record file. The agent appends while the test reads, so a last line with no newline yet
 * is still being written and is left out.
 */
export function readRecords(path: string): Json[] {
  let text: string;
  try {
    text = readFileSync(path, 'utf8');
  } catch {
    return [];
  }
  return text
    .slice(0, text.lastIndexOf('\n') + 1)
    .split('\n')
    .filter((l) => l !== '')
    .map((l) => JSON.parse(l) as Json);
}

/** Waits until `check` holds, polling every 10 ms, at most `ms`. */
export async function until(check: () => boolean, ms = 3_000): Promise<void> {
  const end = Date.now() + ms;
  while (!check()) {
    if (Date.now() > end) throw new Error('condition not reached');
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

/** A page on a conversation: as the app's, it hears nothing from before its `sync`. */
export interface Page {
  /** Every event it got, the `sync` first. */
  readonly events: ConversationEvent[];
  /** Once it attached. */
  readonly synced: Promise<void>;
  /** Once it heard `n` turn ends after it attached. */
  ended(n: number): Promise<void>;
  /** How turn `turnId` ended: from its `turn` event, or from the `sync` when it ended before the page attached. */
  endOf(turnId: string): Promise<TurnEnd>;
  off(): void;
}

export function page(svc: ChatService, id: string): Page {
  const events: ConversationEvent[] = [];
  const ends: TurnEnd[] = [];
  const before: TurnEnd[] = [];
  let attached = (): void => {};
  const synced = new Promise<void>((resolve) => {
    attached = resolve;
  });
  const waiting = new Set<() => void>();
  const when = <T>(found: () => T | undefined): Promise<T> =>
    new Promise((resolve) => {
      const wake = (): void => {
        const value = found();
        if (value === undefined) return;
        waiting.delete(wake);
        resolve(value);
      };
      waiting.add(wake);
      wake();
    });
  const off = svc.watchConversation(id, (event) => {
    events.push(event);
    if (event.type === 'sync') {
      if (event.turn === null && event.lastEnd !== undefined) before.push(event.lastEnd);
      attached();
    }
    if (event.type === 'turn' && event.turn === null) {
      const { type: _type, seq: _seq, turn: _turn, ...end } = event;
      ends.push(end as TurnEnd);
    }
    for (const wake of waiting) wake();
  });
  return {
    events,
    synced,
    ended: (n) => when(() => (ends.length >= n ? true : undefined)).then(() => {}),
    endOf: (turnId) => when(() => [...ends, ...before].find((end) => end.turnId === turnId)),
    off,
  };
}

/** A stored `updates.jsonl` text that holds `n` turn ends or more. */
export function ended(n: number): (text: string) => boolean {
  return (text) => parseUpdates(text).transcript.filter((e) => e.kind === 'turn-end').length >= n;
}

/**
 * The texts of the stored `updates.jsonl` files under `root` that `keep` takes, once `ready` holds for one of them.
 * The agent stores a line after it sends it: a read right after a live event can miss that line.
 */
export async function storedWhen(
  root: string,
  keep: (path: string, text: string) => boolean,
  ready: (text: string) => boolean,
  ms = 5_000,
): Promise<string[]> {
  const read = (): string[] =>
    readdirSync(root, { recursive: true, encoding: 'utf8' })
      .filter((f) => f.endsWith('updates.jsonl'))
      .flatMap((f) => {
        const text = readFileSync(join(root, f), 'utf8');
        return keep(f, text) ? [text] : [];
      });
  await until(() => read().some(ready), ms);
  return read();
}

export interface FakeServiceOptions {
  /** Gmail of the service (default: none, Gmail reads as unavailable). */
  gmail?: ChatServiceOptions['gmail'];
  /** iMessage of the service (default: none, iMessage reads as unavailable). */
  imessage?: ChatServiceOptions['imessage'];
  /** GitHub: the source of `mlx_github`, for Personal only. */
  github?: ChatServiceOptions['github'];
  /** How the agent starts `mlx_imessage` (default: a dummy script path when `imessage` is set). */
  imessageServer?: ChatServiceOptions['imessageServer'];
  /** The agent tabs (default: none, no session gets `mlx_browser`). */
  browser?: ChatServiceOptions['browser'];
  /** The sign-in tools of the service (default: none, no session gets `mlx_logins`). */
  logins?: ChatServiceOptions['logins'];
  mutate?: (scenario: Json) => void;
  /** Built over the service's own paths; default: the memory store with no key. */
  providers?: (paths: ChatPaths) => ProvidersService;
  timings?: Partial<HostTimings>;
  /** The Chat skills folder (default: the package's own). */
  skillsDir?: string;
  createBudgetMs?: number;
  /** Delays every disk read of a session, as a busy database worker would. */
  readSessionDelayMs?: number;
  /** Awaited before every disk read of a session. */
  readSessionHold?: () => Promise<void>;
  /** How long Work questions wait for a page before they are denied. */
  pageGoneMs?: number;
  needlesWaitMs?: number;
  /** How the fake engine answers (default: 200 to every select call). */
  engine?: EngineScript;
  /** The `models` of the endpoint file (default: two models). */
  endpointModels?: InferenceEndpoint['models'];
  live?: ChatServiceOptions['live'];
  /** The temp roots Auto covers (default: none); `'default'` leaves the service's own default. */
  tempRoots?: ChatServiceOptions['tempRoots'] | 'default';
  /** The computer that runs the engine (default: the service's own reading). */
  engineHost?: ChatServiceOptions['engineHost'];
  /** Read at each service start (a Control Panel restart reads MAIN's ledger again). */
  appEnds?: () => ChatServiceOptions['appEnds'];
  onBusyChange?: ChatServiceOptions['onBusyChange'];
  /** What hears of requests, ends and viewers (default: none); made at each service start. */
  notices?: () => ChatServiceOptions['notices'];
  canReachPerson?: ChatServiceOptions['canReachPerson'];
  maxPicturesBase64?: ChatServiceOptions['maxPicturesBase64'];
  maxLivePicturesBase64?: ChatServiceOptions['maxLivePicturesBase64'];
  /** The service's clock (default: `Date.now`). */
  now?: () => number;
  /** The engine's trace rows, as the database worker reads them (default: none read). */
  readTraceCalls?: ChatServiceOptions['readTraceCalls'];
  /** The server's per-session size files (default: none read). */
  contextSizes?: string;
  /** The size on disk of a model path (default: the service's own disk read). */
  modelSize?: ChatServiceOptions['modelSize'];
  /** The agent to start instead of the fake one. */
  launch?: AgentLaunch;
  /** Starts the engine the endpoint names instead of the fake engine (`engine` is then unused). */
  startEngine?: () => Promise<FakeEngine>;
  /** The rest of Personal, attached to each service (default: none, so no session of Personal starts). */
  personal?: PersonalSide;
  /** The `mlx_personal` and `mlx_web` servers (default: scripts that do not exist). */
  personalServer?: ChatServiceOptions['personalServer'];
  webServer?: ChatServiceOptions['webServer'];
  /** Added to the environment the agents start from. */
  env?: Record<string, string>;
  /** The generated UI engine's loader (default: none, so views draw as code). */
  genui?: ChatServiceOptions['genui'];
}

export interface FakeService {
  service: ChatService;
  root: string;
  paths: ChatPaths;
  endpoint: { current: InferenceEndpoint | null };
  /** The engine the endpoint names; started before the first endpoint read answers. */
  engine(): Promise<FakeEngine>;
  /** The Chat agent home's reader, as the database worker has it. */
  reader: AgentSessionsReader;
  /** The reader of the agent home of Personal. */
  personalReader: AgentSessionsReader;
  sent(): Json[];
  records(): Json[];
  /** A new service over the same folders: a Control Panel restart. The old one must be closed first. */
  restart(): ChatService;
  close(): Promise<void>;
}

/** A `ChatService` on the fake agent in a throwaway root; sessions are read from disk as the worker reads them. */
export function fakeService(name: string, options: FakeServiceOptions = {}): FakeService {
  const root = mkdtempSync(join(tmpdir(), 'mlx-chat-svc-'));
  const paths = chatPaths(join(root, 'chat'));
  const userHome = join(root, 'home');
  mkdirSync(userHome, { recursive: true });
  const recordTo = join(root, 'record.jsonl');
  const scenario = { ...readScenario(name), recordTo };
  options.mutate?.(scenario);
  const scenarioPath = join(root, 'scenario.json');
  writeFileSync(scenarioPath, JSON.stringify(scenario));
  const unbound = 'http://127.0.0.1:9';
  const endpoint: { current: InferenceEndpoint | null } = {
    current: {
      version: 1,
      pid: process.pid,
      url: unbound,
      token: INFERENCE_TOKEN,
      models: options.endpointModels ?? [
        endpointModel('qwen3.5-4b', '/models/qwen3.5-4b'),
        endpointModel('qwen3.5-9b', '/models/qwen3.5-9b'),
      ],
    },
  };
  const engine = (options.startEngine?.() ?? startFakeEngine(options.engine)).then((started) => {
    if (endpoint.current?.url === unbound) endpoint.current = { ...endpoint.current, url: started.url };
    return started;
  });
  const reader = new AgentSessionsReader({ agentHome: paths.chatAgent, origin: 'chat' });
  const workReader = new AgentSessionsReader({ agentHome: join(root, 'agent-home') });
  const personalReader = new AgentSessionsReader({ agentHome: personalPaths(paths).chatAgent, origin: 'personal' });
  const providersOf = options.providers ?? ((p: ChatPaths) => memoryProviders(p, { skillsDir: options.skillsDir }));
  const make = (): ChatService => {
    const service = new ChatService({
      paths,
      readEndpoint: async () => {
        await engine;
        return endpoint.current;
      },
      ...(options.live === undefined ? {} : { live: options.live }),
      resolveAgent: () => ({
        launch: options.launch ?? {
          command: process.execPath,
          args: [FAKE_AGENT, scenarioPath],
          source: 'test',
          tag: null,
          versionVerified: false,
        },
        source: 'test',
        tag: null,
      }),
      readSession: async (id) => {
        if (options.readSessionDelayMs !== undefined) {
          await new Promise((resolve) => setTimeout(resolve, options.readSessionDelayMs));
        }
        await options.readSessionHold?.();
        const chat = reader.detail(id);
        if (chat !== null) return chat;
        // As the database worker: a Work row is a session of the Work agent home named in the Work index.
        const work = workReader.detail(id);
        if (work === null || !workIds(readWorkIndexSync(paths.conversations)).has(id)) return null;
        return { ...work, session: { ...work.session, origin: 'work' } };
      },
      readPersonalSession: async (id) => personalReader.detail(id),
      providers: providersOf(paths),
      clientVersion: '0.0.0-test',
      webServer: options.webServer ?? { command: process.execPath, script: join(root, 'no-server.js') },
      personalServer: options.personalServer ?? { command: process.execPath, script: join(root, 'no-personal.js') },
      skillsDir: options.skillsDir,
      baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: userHome, ...options.env },
      workAgentHome: join(root, 'agent-home'),
      homeDir: userHome,
      ...(options.tempRoots === 'default' ? {} : { tempRoots: options.tempRoots ?? [] }),
      engineHost: options.engineHost,
      username: 'tester',
      pageGoneMs: options.pageGoneMs,
      needlesWaitMs: options.needlesWaitMs,
      timings: { stopEofMs: 300, stopTermMs: 300, ...options.timings },
      flushMs: 5,
      stateCoalesceMs: 5,
      createBudgetMs: options.createBudgetMs,
      appEnds: options.appEnds?.(),
      onBusyChange: options.onBusyChange,
      notices: options.notices?.(),
      canReachPerson: options.canReachPerson,
      maxPicturesBase64: options.maxPicturesBase64,
      maxLivePicturesBase64: options.maxLivePicturesBase64,
      ...(options.now === undefined ? {} : { now: options.now }),
      ...(options.readTraceCalls === undefined ? {} : { readTraceCalls: options.readTraceCalls }),
      ...(options.contextSizes === undefined ? {} : { contextSizes: options.contextSizes }),
      ...(options.modelSize === undefined ? {} : { modelSize: options.modelSize }),
      ...(options.gmail === undefined ? {} : { gmail: options.gmail }),
      ...(options.github === undefined
        ? {}
        : {
            github: options.github,
            githubServer: { command: process.execPath, script: join(root, 'no-github.js') },
          }),
      ...(options.imessage === undefined
        ? {}
        : {
            imessage: options.imessage,
            imessageServer: options.imessageServer ?? {
              command: process.execPath,
              script: join(root, 'no-imessage.js'),
            },
          }),
      ...(options.browser === undefined
        ? {}
        : {
            browser: options.browser,
            browserServer: { command: process.execPath, script: join(root, 'no-browser.js') },
          }),
      ...(options.logins === undefined ? {} : { logins: options.logins }),
      ...(options.genui === undefined ? {} : { genui: options.genui }),
    });
    if (options.personal !== undefined) service.attachPersonal(options.personal);
    return service;
  };
  const records = (): Json[] => readRecords(recordTo);
  const fake: FakeService = {
    service: make(),
    root,
    paths,
    endpoint,
    engine: () => engine,
    reader,
    personalReader,
    records,
    sent: () =>
      records()
        .filter((r) => r.kind === 'in')
        .map((r) => r.msg as Json),
    restart: () => {
      fake.service = make();
      return fake.service;
    },
    close: async () => {
      await fake.service.close();
      await (await engine).close();
      rmSync(root, { recursive: true, force: true });
    },
  };
  return fake;
}

/** Sets every file and folder under `dir` to `when`: the session writers refuse files written in the last 30 s. */
export function ageTree(dir: string, when: number): void {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    const st = lstatSync(path);
    if (st.isSymbolicLink()) continue;
    if (st.isDirectory()) ageTree(path, when);
    utimesSync(path, new Date(when), new Date(when));
  }
}
