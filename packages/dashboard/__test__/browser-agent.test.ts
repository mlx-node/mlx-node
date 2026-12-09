/**
 * `mlx_browser` in Chat and Work sessions on the scripted fake agent: the server entry, rules and key of each session,
 * the consent rows (no card, a card per site per owner, a card per call), the grants every allow mints, the owner ends
 * that drop them, and the Chat cap held while the user has the tab.
 */

import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { MAX_FIELD_CHARS, parseUpdates } from '../src/agent-sessions/transcript.js';
import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { readPermissionRequest, type PermissionRequest } from '../src/chat/acp/messages.js';
import type { AddressLedger } from '../src/chat/agent/address-ledger.js';
import { AgentHost, type AgentHostOptions, type HostTimings, type TurnResult } from '../src/chat/agent/agent-host.js';
import {
  BROWSER_OPEN_DENIED_NOTE,
  BROWSER_STOPPED_NOTE,
  BROWSER_TAB_REPLACED_NOTE,
  BROWSER_TYPE_DENIED_NOTE,
  CHAT_BROWSER_CALLS_PER_TURN_MAX,
  CHAT_PERMISSIONS_PER_TURN_MAX,
  browserActDeniedNote,
  browserInteraction,
  decideBrowserPermission,
  decideChatPermission,
  type BrowserPermissionContext,
  type ChatPermissionContext,
} from '../src/chat/agent/permissions.js';
import {
  BROWSER_GUARD_MATCHER,
  BROWSER_SERVER_NAME,
  BROWSER_TOOL_KEYS,
  browserChatRules,
  browserWorkRules,
  isWorkGuardHook,
  workBrowserGuardHookName,
  workGuardManifest,
  workGuardName,
} from '../src/chat/agent/profiles.js';
import { callSignature, type BrowserGrant, type BrowserJob } from '../src/chat/browser-host/broker.js';
import { ledgerAdds } from '../src/chat/browser-host/format.js';
import { BrowserService, type BrowserHooks, type BrowserSource } from '../src/chat/browser-host/service.js';
import { readBrowserArgs, type BrowserCall } from '../src/chat/browser/args.js';
import { askBroker, reserveCall, runCall } from '../src/chat/browser/broker-client.js';
import type { BrokerReply } from '../src/chat/browser/broker-wire.js';
import type {
  AgentTabAnswer,
  AgentTabEvent,
  AgentTabOp,
  AgentTabRead,
  AgentTabReply,
  BrowserControl,
  ReadStep,
} from '../src/chat/browser/main-wire.js';
import {
  BROWSER_ERROR_SENTENCES,
  coveredReason,
  formatReadText,
  parseBrowserResultText,
} from '../src/chat/browser/result-text.js';
import { BrowserTools, readBrowserConfig } from '../src/chat/browser/tools.js';
import type { GmailSource } from '../src/chat/gmail-account/source.js';
import { chatPaths, type ChatPaths } from '../src/chat/paths.js';
import { BROWSER_SKILL_FILE, HELP_SKILL_BUNDLE } from '../src/chat/skills/manifest.js';
import type { BrowserInteraction, ChatMode, Interaction, TurnState } from '../src/chat/types.js';
import type { RuntimeLive } from '../src/live.js';
import {
  endpointModel,
  FAKE_AGENT,
  fakeService,
  INFERENCE_TOKEN,
  noProviders,
  readScenario,
  until,
  type Json,
} from './helpers/chat-fake.js';
import { startFakeEngine, type FakeEngine } from './helpers/fake-engine.js';
import { live, liveModel, process as liveProcess } from './helpers/observability-fixtures.js';

const MODEL = 'qwen3.5-4b';
const ENDPOINT = '/r/browser/b.sock';
const SITE = 'https://shop.example';
const ALLOW = { outcome: { outcome: 'selected', optionId: 'allow-once' } };
const CANCELLED = { outcome: { outcome: 'cancelled' } };
const REJECT = { outcome: { outcome: 'selected', optionId: 'reject-once' } };
const denied = (note: string) => ({ ...REJECT, _meta: { followup_message: note } });
const END: Json[] = [
  { text: 'Done.', chunk: 5 },
  { turnCompleted: { inputTokens: 100, outputTokens: 10 } },
  { end: { stopReason: 'end_turn' } },
];

/** A browser call of the main agent, in either shape. */
function call(tool: string, input: unknown, shape: 'direct' | 'use_tool' = 'direct'): Json {
  return {
    webCall: { shape, tool_name: `mlx_browser__${tool}`, tool_input: input },
    onAllow: { okayOutput: 'BROWSER_RESULT ok' },
  };
}

/** A helper's browser call: a request with `x.ai/requester`. */
function helperCall(tool: string, input: unknown, cwd: string, runId: string | null = null): Json {
  const name = `mlx_browser__${tool}`;
  return {
    permission: {
      toolName: name,
      kind: 'other',
      title: name,
      rawInput: { variant: 'MCPTool', tool_name: name, tool_input: input },
      meta: { 'x.ai/requester': { sessionId: 'child-1', label: 'Shopper', runId, cwd } },
      hookAsk: null,
    },
  };
}

/** MAIN's answer for a reply of an owner it admitted, on tab 1. */
function answered(reply: AgentTabReply): Promise<AgentTabAnswer> {
  return Promise.resolve({ reply, admitted: true, tab: 1 });
}

/** A paragraph MAIN read: texts, and links ({@link link}). */
function para(...parts: Array<string | ReadStep[]>): ReadStep[] {
  return [
    { t: 'open', tag: 'p' },
    ...parts.flatMap((part): ReadStep[] => (typeof part === 'string' ? [{ t: 'text', s: part }] : part)),
    { t: 'close', tag: 'p' },
  ];
}

/** A link MAIN read: its href, its label, its end. */
function link(href: string, label: string): ReadStep[] {
  return [{ t: 'link', href }, { t: 'text', s: label }, { t: 'unlink' }];
}

/** A read of the paragraphs `text` holds, each ending at a blank line. */
function paragraphs(text: string, cut = false): AgentTabRead {
  return { steps: text.split('\n\n').flatMap((p) => para(p)), cut };
}

function signed(tool: BrowserCall['tool'], input: unknown): string {
  return callSignature(readBrowserArgs(tool, input)!);
}

interface BrowserLog {
  issued: string[];
  revoked: string[];
  grants: Array<{ key: string } & BrowserGrant>;
  ended: Array<{ key: string | null; owner: string }>;
  cancelled: Array<{ key: string | null; owner: string }>;
  waited: Array<{ key: string | null; owner: string }>;
  tabs: string[];
}

function fakeBrowser(): {
  source: BrowserSource;
  log: BrowserLog;
  page: { origin: string | null; tab: number | null };
} {
  let n = 0;
  const log: BrowserLog = { issued: [], revoked: [], grants: [], ended: [], cancelled: [], waited: [], tabs: [] };
  const page: { origin: string | null; tab: number | null } = { origin: SITE, tab: 1 };
  const source: BrowserSource = {
    endpoint: ENDPOINT,
    fresh: () => Promise.resolve(),
    issueKey: () => {
      n += 1;
      const key = `${String(n)}`.repeat(64).slice(0, 64);
      log.issued.push(key);
      return key;
    },
    revokeKey: (key) => {
      if (key !== null) log.revoked.push(key);
    },
    grant: (key, grant) => {
      log.grants.push({ key, ...grant });
      return true;
    },
    ownerEnded: (key, owner) => {
      log.ended.push({ key, owner });
    },
    cancelCalls: (key, owner) => {
      log.cancelled.push({ key, owner });
    },
    ownerWaits: (key, owner) => {
      log.waited.push({ key, owner });
    },
    ownerResumes: () => {},
    closeTab: (conv) => {
      log.tabs.push(conv);
    },
    pageOrigin: () => page.origin,
    describeRef: (_conv, ref) =>
      ref === 'e3'
        ? { role: 'button', name: 'Buy now' }
        : ref === 'e4'
          ? { role: 'combobox', name: 'Country', select: true }
          : ref === 'e5'
            ? { role: 'textbox', name: 'Email' }
            : null,
    refTab: () => page.tab,
    secretNeedles: () => [],
  };
  return { source, log, page };
}

interface Fake {
  host: AgentHost;
  paths: ChatPaths;
  project: string;
  interactions: Array<{ sessionId: string; interaction: Interaction }>;
  closed: Array<{ sessionId: string; id: string; reason: string }>;
  turns: Array<{ sessionId: string; turn: TurnState | null }>;
  /** Each compaction end, by session. */
  compactions: string[];
  marks: unknown[];
  /** History lines written, then taken back. */
  withdrawn: unknown[];
  webDenied: string[];
  sent(): Json[];
  close(): Promise<void>;
}

interface FakeOptions {
  mode?: ChatMode;
  browser?: BrowserSource;
  images?: boolean;
  gmail?: GmailSource;
  permission?: AgentHostOptions['permission'];
  timings?: Partial<HostTimings>;
  pluginDirs?: (paths: ChatPaths) => string[];
  /** Writes a Work history line; written at once by default. */
  modeAllowed?: () => Promise<boolean>;
  /** The scenario as the fake agent reads it; gets the project folder. */
  scenario: (project: string) => Json;
}

const roots: string[] = [];
afterEach(() => {
  vi.useRealTimers();
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

async function browserFake(options: FakeOptions): Promise<Fake> {
  const root = mkdtempSync(join(tmpdir(), 'mlx-browser-agent-'));
  roots.push(root);
  const paths = chatPaths(join(root, 'chat'));
  const project = join(root, 'project');
  const agentHome = join(root, 'agent-home');
  const userHome = join(root, 'home');
  for (const dir of [project, agentHome, userHome]) mkdirSync(dir, { recursive: true });
  const recordTo = join(root, 'record.jsonl');
  const scenarioPath = join(root, 'scenario.json');
  writeFileSync(scenarioPath, JSON.stringify({ ...options.scenario(realpathSync(project)), recordTo }));
  const engine: FakeEngine = await startFakeEngine();
  const fake: Omit<Fake, 'host' | 'sent' | 'close'> = {
    paths,
    project,
    interactions: [],
    closed: [],
    turns: [],
    compactions: [],
    marks: [],
    withdrawn: [],
    webDenied: [],
  };
  const mode = options.mode ?? 'chat';
  const host = new AgentHost({
    mode,
    paths,
    resolveLaunch: () => ({
      command: process.execPath,
      args: [FAKE_AGENT, scenarioPath],
      source: 'test',
      tag: null,
      versionVerified: false,
    }),
    readEndpoint: () =>
      Promise.resolve({
        version: 1,
        pid: process.pid,
        url: engine.url,
        token: INFERENCE_TOKEN,
        models: [endpointModel(MODEL, `/models/${MODEL}`)],
      }),
    providers: noProviders(
      options.pluginDirs === undefined ? {} : { workPluginDirs: () => options.pluginDirs!(paths) },
    ),
    clientVersion: '0.0.0-test',
    chatSkills: { help: 'TEST CHAT HELP', web: 'TEST CHAT WEB' },
    webServer: { command: process.execPath, script: join(root, 'no-server.js') },
    baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: userHome },
    agentHome,
    homeDir: userHome,
    username: 'tester',
    timings: { stopEofMs: 300, stopTermMs: 300, ...options.timings },
    ...(options.permission === undefined ? {} : { permission: options.permission }),
    ...(options.gmail === undefined
      ? {}
      : { gmail: options.gmail, gmailServer: { command: process.execPath, script: join(root, 'no-gmail.js') } }),
    ...(options.browser === undefined
      ? {}
      : {
          browser: options.browser,
          browserServer: { command: process.execPath, script: join(root, 'no-browser.js') },
          modelImages: (id: string) => Promise.resolve(id === MODEL && options.images === true),
        }),
    tempRoots: [],
    listener: {
      onInteraction: (sessionId, interaction) => fake.interactions.push({ sessionId, interaction }),
      onInteractionClosed: (sessionId, id, reason) => fake.closed.push({ sessionId, id, reason }),
      onTurn: (sessionId, turn) => fake.turns.push({ sessionId, turn }),
      onCompaction: (sessionId, compaction) => {
        if (compaction === null) fake.compactions.push(sessionId);
      },
      onModeAllowed: options.modeAllowed ?? (() => Promise.resolve(true)),
      onModeMarked: (_sessionId, mark) => fake.marks.push(mark),
      onModeWithdrawn: (_sessionId, mark) => fake.withdrawn.push(mark),
      onWebDenied: (_sessionId, note) => fake.webDenied.push(note),
    },
  });
  return {
    ...fake,
    host,
    sent: () => {
      let text = '';
      try {
        text = readFileSync(recordTo, 'utf8');
      } catch {
        return [];
      }
      return text
        .split('\n')
        .filter((l) => l !== '')
        .map((l) => JSON.parse(l) as Json)
        .filter((r) => r.kind === 'in')
        .map((r) => r.msg as Json);
    },
    close: async () => {
      await host.close();
      await engine.close();
    },
  };
}

/** The scenario `base` with these prompts; Chat sessions report the web and browser servers. */
function scenario(base: string, prompts: Json[], session: Json = {}): Json {
  const s = readScenario(base);
  return { ...s, session: { ...(s.session as Json), ...session }, prompts };
}

function chatScenario(prompts: Json[], servers = 2): Json {
  return scenario('chat-gmail-web', prompts, { mcpServers: servers });
}

/** The answers the host sent for the agent's permission requests, in order. */
function answers(fake: Fake): unknown[] {
  return fake
    .sent()
    .filter((m) => m.method === undefined && typeof m.result === 'object' && m.result !== null)
    .map((m) => m.result as Json)
    .filter((r) => 'outcome' in r);
}

function browserCard(fake: Fake, n: number): BrowserInteraction {
  const card = fake.interactions[n]?.interaction;
  if (card?.kind !== 'browser') throw new Error(`no browser card ${String(n)}`);
  return card;
}

async function cardCount(fake: Fake, n: number): Promise<void> {
  await until(() => fake.interactions.length >= n);
}

function mcpServers(
  m: Json,
): Array<{ name: string; command: string; args: string[]; env: Array<{ name: string; value: string }> }> {
  return (m.params as Json).mcpServers as Array<{
    name: string;
    command: string;
    args: string[];
    env: Array<{ name: string; value: string }>;
  }>;
}

function envOf(server: { env: Array<{ name: string; value: string }> }): Record<string, string> {
  return Object.fromEntries(server.env.map((e) => [e.name, e.value]));
}

function chatCtx(over: Partial<ChatPermissionContext> = {}): ChatPermissionContext {
  return {
    sessionGuarded: true,
    approvals: 0,
    gmailApprovals: 0,
    browserApprovals: 0,
    browser: facts(),
    mailRead: false,
    askBeforeWeb: true,
    web: { search: 'exa', fetch: 'firecrawl' },
    ...over,
  };
}

function facts(over: Partial<BrowserPermissionContext> = {}): BrowserPermissionContext {
  return { mode: 'chat', permission: 'ask', mailAsk: false, origin: SITE, originChoice: null, ...over };
}

const OPTIONS = [
  { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
  { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
];

function request(toolName: string, toolInput: unknown, shape: 'direct' | 'use_tool'): PermissionRequest {
  return readPermissionRequest({
    sessionId: 's',
    toolCall: {
      toolCallId: 'c1',
      kind: 'other',
      title: toolName,
      rawInput:
        shape === 'direct'
          ? { variant: 'MCPTool', tool_name: toolName, tool_input: toolInput }
          : { variant: 'UseTool', tool_name: toolName, tool_input: toolInput },
      _meta: {
        'x.ai/tool':
          shape === 'direct' ? { name: toolName, namespace: 'mcp' } : { name: 'use_tool', namespace: 'grok_build' },
      },
    },
    options: OPTIONS,
  })!;
}

/** A store that read mail before, with "Ask before web" on, and serves no `mlx_gmail` of its own. */
const mailRead: GmailSource = {
  serves: () => false,
  accounts: () => [],
  endpoint: '',
  issueKey: () => null,
  revokeKey: () => {},
  fresh: () => Promise.resolve(),
  secretNeedles: () => [],
  asksBeforeWeb: () => true,
  hasReadMail: () => true,
};

describe('session params', () => {
  it('Chat: mlx_browser after mlx_web, its env and rules; images follow the model', async () => {
    for (const images of [true, false]) {
      const { source, log } = fakeBrowser();
      const fake = await browserFake({ browser: source, images, scenario: () => chatScenario([]) });
      try {
        await fake.host.createSession({ modelId: MODEL });
        const created = fake.sent().find((m) => m.method === 'session/new')!;
        const servers = mcpServers(created);
        expect(servers.map((s) => s.name)).toEqual(['mlx_web', BROWSER_SERVER_NAME]);
        expect(servers[1]!.command).toBe(process.execPath);
        expect(servers[1]!.args).toHaveLength(1);
        expect(envOf(servers[1]!)).toEqual({
          MLX_BROWSER_ENDPOINT: ENDPOINT,
          MLX_BROWSER_KEY: log.issued[0],
          MLX_BROWSER_IMAGES: images ? '1' : '0',
          NODE_NO_WARNINGS: '1',
          ELECTRON_RUN_AS_NODE: '1',
        });
        const body = (((created.params as Json)._meta as Json).agentProfile as Json).promptBody as string;
        expect(body.endsWith(`\n\n${browserChatRules(images)}`)).toBe(true);
      } finally {
        await fake.close();
      }
    }
  });

  it('Work: mlx_browser with the Work rules, which name the browser-tools skill only when the bundle is loaded', async () => {
    for (const loaded of [false, true]) {
      const { source, log } = fakeBrowser();
      const fake = await browserFake({
        mode: 'work',
        browser: source,
        images: true,
        pluginDirs: (paths) => (loaded ? [join(paths.plugins, HELP_SKILL_BUNDLE)] : []),
        scenario: () => scenario('work-always', []),
      });
      try {
        await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
        const created = fake.sent().find((m) => m.method === 'session/new')!;
        const servers = mcpServers(created);
        expect(servers.map((s) => s.name)).toEqual([BROWSER_SERVER_NAME]);
        expect(envOf(servers[0]!).MLX_BROWSER_KEY).toBe(log.issued[0]);
        const skill = loaded ? join(fake.paths.plugins, HELP_SKILL_BUNDLE, ...BROWSER_SKILL_FILE.split('/')) : null;
        const rules = ((created.params as Json)._meta as Json).rules as string;
        expect(rules.endsWith(`\n\n${browserWorkRules(true, skill)}`)).toBe(true);
      } finally {
        await fake.close();
      }
    }
  });

  it('R18 H-2: the Chat rules do not read "changed: nothing" as a failed step; a step that sends is checked before it is repeated', () => {
    for (const images of [true, false]) {
      const rules = browserChatRules(images)
        .split('\n')
        .map((line) => line.trim())
        .join(' ');
      expect(rules).not.toContain('says what happened');
      expect(rules).toContain('"changed: nothing" does not mean the step failed');
      expect(rules).toContain('Before you repeat a step that sends, buys, posts or deletes, check whether it went');
    }
  });

  it('R24 H-2: the open rule, the blocked sentence and the skill name only addresses the ledger learns; a listed link is clicked', () => {
    const lines = (text: string): string =>
      text
        .split('\n')
        .map((line) => line.trim())
        .join(' ');
    const skill = readFileSync(join(import.meta.dirname, '..', 'skills', 'own', 'portato', BROWSER_SKILL_FILE), 'utf8');
    for (const images of [true, false]) {
      const rules = lines(browserChatRules(images));
      expect(rules).not.toContain('or a page showed');
      expect(rules).toContain(
        '- Open only an address the user wrote, a search result listed, or a link from browser_read. To follow a link in the list, click its ref.',
      );
    }
    expect(BROWSER_ERROR_SENTENCES.blocked).toBe(
      'That address cannot be opened in the browser tab. Open an address the user gave, a search result, or a link from browser_read. To follow a link in the list, click its ref.',
    );
    expect(skill).not.toContain('one from a page');
    expect(skill).not.toContain('links on a page you read');
    expect(skill).toContain(
      '- Open only addresses the user gave, search results, links from browser_read, or http://localhost dev servers.\n  To follow a link in the list, click its ref.',
    );
    expect(skill).toContain(
      '| blocked | Do not open that address. Use one the user gave, a search result or a link from browser_read. To follow a link in the list, click its ref. |',
    );
  });

  it('R30 O-1: the rules and the skill never send the user to take over for an OK/Cancel box, which is answered Cancel then too', () => {
    const lines = (text: string): string =>
      text
        .split('\n')
        .map((line) => line.trim())
        .join(' ');
    const rule =
      "- A page's OK/Cancel box is always answered Cancel, also while the user has the tab. If a step needs OK there, stop and tell the user this step cannot be done in the agent tab.";
    const skill = lines(
      readFileSync(join(import.meta.dirname, '..', 'skills', 'own', 'portato', BROWSER_SKILL_FILE), 'utf8'),
    );
    for (const text of [
      lines(browserChatRules(true)),
      lines(browserChatRules(false)),
      lines(browserWorkRules(true, null)),
      skill,
    ]) {
      expect(text).toContain(rule);
      expect(text).not.toContain('ask the user to take over');
    }
  });

  it('no browser source, or one not listening yet, gives no mlx_browser and no key', async () => {
    const { source, log } = fakeBrowser();
    const down: BrowserSource = { ...source, endpoint: '' };
    for (const browser of [undefined, down]) {
      const fake = await browserFake({
        ...(browser === undefined ? {} : { browser }),
        scenario: () => chatScenario([], 1),
      });
      try {
        await fake.host.createSession({ modelId: MODEL });
        const created = fake.sent().find((m) => m.method === 'session/new')!;
        expect(mcpServers(created).map((s) => s.name)).toEqual(['mlx_web']);
      } finally {
        await fake.close();
      }
    }
    expect(log.issued).toEqual([]);
  });

  it('the Chat guard counts mlx_browser: an agent that reports one server is refused', async () => {
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([], 1) });
    try {
      await expect(fake.host.createSession({ modelId: MODEL })).rejects.toThrow();
      expect(log.revoked).toEqual(log.issued);
    } finally {
      await fake.close();
    }
  });

  it('the Work guard has a third group that asks for every browser call; its hook name reads as the guard', () => {
    const name = workGuardName();
    const manifest = JSON.parse(workGuardManifest(name, 'darwin')) as {
      hooks: { hooks: { PreToolUse: Array<{ matcher: string; hooks: Array<{ command: string }> }> } };
    };
    const groups = manifest.hooks.hooks.PreToolUse;
    expect(groups[2]!.matcher).toBe(BROWSER_GUARD_MATCHER);
    expect(groups[2]!.matcher.split('|')).toEqual([...BROWSER_TOOL_KEYS]);
    expect(groups[2]!.hooks[0]!.command).toBe(groups[0]!.hooks[0]!.command);
    expect(isWorkGuardHook(workBrowserGuardHookName(name))).toBe(true);
    expect(isWorkGuardHook(`plugin/${name}/plugin:pre_tool_use[3].hooks[0]`)).toBe(false);
  });
});

describe('the Chat ladder', () => {
  it('reads, scrolls and back run with no card, in both shapes; an act asks once per site per turn', () => {
    for (const shape of ['direct', 'use_tool'] as const) {
      for (const [tool, input] of [
        ['browser_snapshot', {}],
        ['browser_read', { find: 'price' }],
        ['browser_scroll', { direction: 'up' }],
        ['browser_back', {}],
        ['browser_screenshot', {}],
        ['browser_open', { url: 'amazon.com' }],
      ] as const) {
        expect(decideChatPermission(request(`mlx_browser__${tool}`, input, shape), chatCtx())).toMatchObject({
          kind: 'browser',
          decision: { kind: 'allow', origin: null },
          row: 10,
        });
      }
      const click = request('mlx_browser__browser_click', { ref: '@E3' }, shape);
      expect(decideChatPermission(click, chatCtx())).toEqual({
        kind: 'browser',
        decision: { kind: 'card', ask: 'act', origin: SITE },
        call: { tool: 'browser_click', ref: 'e3' },
        row: 11,
      });
      expect(decideChatPermission(click, chatCtx({ browser: facts({ originChoice: 'allow' }) }))).toMatchObject({
        decision: { kind: 'allow', origin: SITE },
        row: 10,
      });
      expect(decideChatPermission(click, chatCtx({ browser: facts({ originChoice: 'deny' }) }))).toMatchObject({
        decision: { kind: 'deny', note: browserActDeniedNote('shop.example') },
        row: 12,
      });
    }
    // A text input the app cannot read as the agent will is refused: its call could not be signed.
    const twice = request('mlx_browser__browser_click', '{"ref": "e3", "ref": "e9"}', 'use_tool');
    expect(decideChatPermission(twice, chatCtx())).toMatchObject({
      kind: 'reject',
      cause: 'arguments-unreadable',
      row: 8,
    });
    // A text that can never become an object gives the tool no arguments: no grant, and the server answers bad-request.
    expect(decideChatPermission(request('mlx_browser__browser_click', '{"ref": ', 'use_tool'), chatCtx())).toEqual({
      kind: 'browser',
      decision: { kind: 'allow', origin: null },
      call: null,
      row: 10,
    });
  });

  it('counts browser calls apart from the shared 8, with their own cap of 40', () => {
    const snapshot = request('mlx_browser__browser_snapshot', {}, 'direct');
    const web = request('mlx_web__web_search', { query: 'x' }, 'direct');
    const webSpent = chatCtx({ approvals: CHAT_PERMISSIONS_PER_TURN_MAX, browserApprovals: 39 });
    expect(decideChatPermission(snapshot, webSpent)).toMatchObject({ kind: 'browser', row: 10 });
    expect(decideChatPermission(web, webSpent)).toMatchObject({ kind: 'cancel', cause: 'tool-loop' });
    const browserSpent = chatCtx({ browserApprovals: CHAT_BROWSER_CALLS_PER_TURN_MAX });
    expect(decideChatPermission(snapshot, browserSpent)).toMatchObject({ kind: 'cancel', cause: 'tool-loop' });
    expect(decideChatPermission(web, browserSpent)).toMatchObject({ kind: 'approve' });
    expect(CHAT_BROWSER_CALLS_PER_TURN_MAX).toBe(40);
  });

  it('a session with no browser, or a request with no turn, runs no browser call', () => {
    const click = request('mlx_browser__browser_click', { ref: 'e3' }, 'direct');
    expect(decideChatPermission(click, chatCtx({ browser: null }))).toMatchObject({ kind: 'reject', row: 3 });
    expect(decideChatPermission(click, chatCtx({ sessionGuarded: false }))).toMatchObject({
      kind: 'cancel',
      answer: CANCELLED.outcome,
    });
  });

  it('after a mail read with Ask before web on, every open and every type asks, in Chat and every Work mode', () => {
    const open = readBrowserArgs('browser_open', { url: 'https://news.example/a' });
    const type = readBrowserArgs('browser_type', { ref: 'e5', text: 'dana@example.com' });
    const click = readBrowserArgs('browser_click', { ref: 'e3' });
    const modes: Array<Partial<BrowserPermissionContext>> = [
      {},
      { mode: 'work', permission: 'ask' },
      { mode: 'work', permission: 'auto' },
      { mode: 'work', permission: 'bypass' },
    ];
    for (const mode of modes) {
      const ctx = facts({ ...mode, mailAsk: true, originChoice: 'allow' });
      expect(decideBrowserPermission(open, ctx)).toEqual({ kind: 'card', ask: 'open', origin: 'https://news.example' });
      expect(decideBrowserPermission(type, ctx)).toEqual({ kind: 'card', ask: 'type', origin: SITE });
      expect(decideBrowserPermission(click, ctx).kind).toBe(mode.permission === 'bypass' ? 'bypass' : 'allow');
    }
    expect(decideBrowserPermission(open, facts())).toEqual({ kind: 'allow', origin: null });
    // An act with no page gets no card: the server answers no-tab.
    expect(decideBrowserPermission(click, facts({ origin: null }))).toEqual({ kind: 'allow', origin: null });
  });

  it('typing approval names a trailing key: fill-only, fill-then-Enter and fill-then-Tab cards differ', () => {
    const textbox = { role: 'textbox', name: 'Message' };
    const country = { role: 'combobox', name: 'Country', select: true as const };
    for (const ask of ['act', 'type'] as const) {
      const card = (press: 'Enter' | 'Tab' | null, ref: typeof textbox | typeof country | null = textbox) =>
        browserInteraction('i1', 'c1', ask, SITE, { tool: 'browser_type', ref: 'e5', text: 'hi', press }, ref, []);
      expect(card(null)).toMatchObject({ action: 'Type in "Message"', exact: 'hi' });
      expect(card('Enter')).toMatchObject({
        action: 'Type in "Message", then press Enter, which can send the form',
        exact: 'hi',
      });
      expect(card('Tab')).toMatchObject({ action: 'Type in "Message", then press Tab to go to the next field' });
      expect(card('Enter', null).action).toBe('Type in item e5, then press Enter, which can send the form');
      expect(card('Enter', country).action).toBe('Pick "hi" in "Country", then press Enter, which can send the form');
    }
  });
});

describe('Chat browser turns', () => {
  it('no card for a read; a card for the first act on a site, its allow covering the rest of the turn', async () => {
    const { source, log } = fakeBrowser();
    const fake = await browserFake({
      browser: source,
      scenario: () =>
        chatScenario([
          {
            match: 'buy',
            steps: [
              call('browser_snapshot', {}),
              call('browser_read', { find: 'price' }, 'use_tool'),
              call('browser_click', { ref: 'e3' }),
              call('browser_type', { ref: 'E5', text: 'dana@example.com' }, 'use_tool'),
              ...END,
            ],
          },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const turn = fake.host.startTurn(sessionId, 'buy it', { modelId: MODEL });
      await cardCount(fake, 1);
      const card = browserCard(fake, 0);
      expect(card).toMatchObject({ kind: 'browser', ask: 'act', origin: SITE, action: 'Click "Buy now"', exact: null });
      expect(Object.keys(card)).not.toContain('options');
      const turnId = fake.host.turnState(sessionId)!.turnId;
      expect(answers(fake)).toEqual([ALLOW, ALLOW]);
      fake.host.answerBrowser(sessionId, card.id, 'allow');
      const result = await turn.done;
      expect(result.outcome).toBe('completed');
      expect(answers(fake)).toEqual([ALLOW, ALLOW, ALLOW, ALLOW]);
      expect(fake.interactions).toHaveLength(1);
      const key = log.issued[0]!;
      // Each grant is bound to the tool call id of the request it answered (the card's too); a click or type names
      // the tab its ref came from and the ref's role and name as shown.
      expect(log.grants).toEqual([
        {
          key,
          toolCallId: 'toolu_1',
          tool: 'browser_snapshot',
          sig: signed('browser_snapshot', {}),
          origin: null,
          tab: null,
          seen: null,
          owner: turnId,
        },
        {
          key,
          toolCallId: 'toolu_2',
          tool: 'browser_read',
          sig: signed('browser_read', { find: 'price' }),
          origin: null,
          tab: null,
          seen: null,
          owner: turnId,
        },
        {
          key,
          toolCallId: 'toolu_3',
          tool: 'browser_click',
          sig: signed('browser_click', { ref: 'e3' }),
          origin: SITE,
          tab: 1,
          seen: { role: 'button', name: 'Buy now' },
          owner: turnId,
        },
        {
          key,
          toolCallId: 'toolu_4',
          tool: 'browser_type',
          sig: signed('browser_type', { ref: 'e5', text: 'dana@example.com' }),
          origin: SITE,
          tab: 1,
          seen: { role: 'textbox', name: 'Email' },
          owner: turnId,
        },
      ]);
      expect(fake.closed).toEqual([{ sessionId, id: card.id, reason: 'answered' }]);
      expect(() => fake.host.answerBrowser(sessionId, card.id, 'allow')).toThrow();
      // finishTurn: the owner ends.
      expect(log.ended).toContainEqual({ key, owner: result.turnId });
    } finally {
      await fake.close();
    }
  });

  it('a refused site stays refused for the turn with no new card; the next turn asks again', async () => {
    const { source, log } = fakeBrowser();
    const steps = [call('browser_click', { ref: 'e3' }), call('browser_press', { key: 'Enter' }), ...END];
    const fake = await browserFake({
      browser: source,
      scenario: () => chatScenario([{ match: 'buy', steps }]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const first = fake.host.startTurn(sessionId, 'buy it', { modelId: MODEL });
      await cardCount(fake, 1);
      fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'deny');
      expect((await first.done).outcome).toBe('completed');
      const note = browserActDeniedNote('shop.example');
      expect(answers(fake)).toEqual([denied(note), denied(note)]);
      expect(fake.webDenied).toEqual([note, note]);
      expect(fake.interactions).toHaveLength(1);
      expect(log.grants).toEqual([]);

      const second = fake.host.startTurn(sessionId, 'buy it', { modelId: MODEL });
      await cardCount(fake, 2);
      expect(browserCard(fake, 1)).toMatchObject({ ask: 'act', action: 'Click "Buy now"' });
      fake.host.answerBrowser(sessionId, browserCard(fake, 1).id, 'allow');
      expect((await second.done).outcome).toBe('completed');
      expect(answers(fake).slice(2)).toEqual([ALLOW, ALLOW]);
      expect(log.grants.map((g) => [g.tool, g.origin])).toEqual([
        ['browser_click', SITE],
        ['browser_press', SITE],
      ]);
    } finally {
      await fake.close();
    }
  });

  it('R20 A-4: the site a denied act note names never joins the ledger, live or rebuilt from the kept transcript', async () => {
    const { source, page } = fakeBrowser();
    // The tab followed a page to another site, where the agent asked to act.
    page.origin = 'https://shop.other.example';
    const fake = await browserFake({
      browser: source,
      scenario: () => chatScenario([{ match: 'buy', steps: [call('browser_click', { ref: 'e3' }), ...END] }]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const turn = fake.host.startTurn(sessionId, 'buy it', { modelId: MODEL });
      await cardCount(fake, 1);
      fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'deny');
      expect((await turn.done).outcome).toBe('completed');
      const note = browserActDeniedNote('shop.other.example');
      expect(fake.webDenied).toEqual([note]);
      const front = 'https://shop.other.example/';
      expect(fake.host.ledger(sessionId)!.allowsBrowserOpen(front)).toBe(false);
      const prompt: TranscriptEntry = { kind: 'user', ts: 1, text: 'buy it', promptIndex: 0 };
      // As the reader keeps the note: marked, or, from an agent build that does not mark typed prompts, a bare one.
      for (const kept of [
        { kind: 'user' as const, ts: 2, text: note, promptIndex: null, note: true as const },
        { kind: 'user' as const, ts: 2, text: note, promptIndex: null },
      ]) {
        fake.host.rebuildLedger(sessionId, [prompt, kept]);
        expect(fake.host.ledger(sessionId)!.allowsBrowserOpen(front), JSON.stringify(kept)).toBe(false);
      }
      // The user's own words still name a site.
      fake.host.rebuildLedger(sessionId, [{ ...prompt, text: 'buy it on shop.other.example' }]);
      expect(fake.host.ledger(sessionId)!.allowsBrowserOpen(front)).toBe(true);
    } finally {
      await fake.close();
    }
  });

  it('after a mail read every open and every type asks, each with its exact address or text; no always-allow', async () => {
    const { source, log } = fakeBrowser();
    const fake = await browserFake({
      browser: source,
      gmail: mailRead,
      scenario: () =>
        chatScenario([
          {
            match: 'go',
            steps: [
              call('browser_open', { url: 'news.example/a?q=1' }),
              call('browser_open', { url: 'https://news.example/b' }),
              call('browser_type', { ref: 'e4', text: 'Korea' }),
              call('browser_type', { ref: 'e5', text: 'code 4471' }),
              ...END,
            ],
          },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL });
      await cardCount(fake, 1);
      expect(browserCard(fake, 0)).toMatchObject({
        ask: 'open',
        origin: 'https://news.example',
        action: 'Open https://news.example/a?q=1',
        exact: 'https://news.example/a?q=1',
      });
      fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'allow');
      await cardCount(fake, 2);
      fake.host.answerBrowser(sessionId, browserCard(fake, 1).id, 'deny');
      await cardCount(fake, 3);
      expect(browserCard(fake, 2)).toMatchObject({ ask: 'type', action: 'Pick "Korea" in "Country"', exact: 'Korea' });
      fake.host.answerBrowser(sessionId, browserCard(fake, 2).id, 'allow');
      await cardCount(fake, 4);
      expect(browserCard(fake, 3)).toMatchObject({ ask: 'type', action: 'Type in "Email"', exact: 'code 4471' });
      fake.host.answerBrowser(sessionId, browserCard(fake, 3).id, 'deny');
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake)).toEqual([ALLOW, denied(BROWSER_OPEN_DENIED_NOTE), ALLOW, denied(BROWSER_TYPE_DENIED_NOTE)]);
      expect(log.grants.map((g) => [g.tool, g.origin])).toEqual([
        ['browser_open', null],
        ['browser_type', SITE],
      ]);
      expect(JSON.stringify(fake.sent())).not.toContain('always-allow"}');
    } finally {
      await fake.close();
    }
  });

  for (const mode of ['chat', 'work'] as const) {
    it(`${mode}: Allow once on a typing card grants no site-wide consent; only the site card does`, async () => {
      const { source, log } = fakeBrowser();
      const steps = [
        call('browser_type', { ref: 'e5', text: 'x' }),
        call('browser_click', { ref: 'e3' }),
        call('browser_press', { key: 'Enter' }),
        ...END,
      ];
      const fake = await browserFake({
        ...(mode === 'work' ? { mode, permission: { modeOf: () => 'ask' as const, watched: () => true } } : {}),
        browser: source,
        gmail: mailRead,
        scenario: () =>
          mode === 'work' ? scenario('work-always', [{ match: '', steps }]) : chatScenario([{ match: 'go', steps }]),
      });
      try {
        const cwd = mode === 'work' ? { cwd: fake.project } : {};
        const { sessionId } = await fake.host.createSession({ modelId: MODEL, ...cwd });
        const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
        await cardCount(fake, 1);
        expect(browserCard(fake, 0)).toMatchObject({ ask: 'type', exact: 'x' });
        fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'allow');
        await cardCount(fake, 2);
        expect(browserCard(fake, 1)).toMatchObject({ ask: 'act', origin: SITE, action: 'Click "Buy now"' });
        fake.host.answerBrowser(sessionId, browserCard(fake, 1).id, 'allow');
        expect((await turn.done).outcome).toBe('completed');
        expect(fake.interactions).toHaveLength(2);
        expect(answers(fake)).toEqual([ALLOW, ALLOW, ALLOW]);
        expect(log.grants.map((g) => [g.tool, g.origin])).toEqual([
          ['browser_type', SITE],
          ['browser_click', SITE],
          ['browser_press', SITE],
        ]);
      } finally {
        await fake.close();
      }
    });
  }
});

describe('Work browser turns', () => {
  const work = (mode: 'ask' | 'auto' | 'bypass') => ({
    mode: 'work' as const,
    permission: { modeOf: () => mode, watched: () => true },
  });

  for (const mode of ['ask', 'auto'] as const) {
    it(`${mode}: the first act on a site asks once for the turn; reads run with no card`, async () => {
      const { source, log } = fakeBrowser();
      const fake = await browserFake({
        ...work(mode),
        browser: source,
        scenario: () =>
          scenario('work-always', [
            {
              match: '',
              steps: [
                call('browser_snapshot', {}),
                call('browser_click', { ref: 'e3' }),
                call('browser_press', { key: 'Enter' }, 'use_tool'),
                ...END,
              ],
            },
          ]),
      });
      try {
        const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
        const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
        await cardCount(fake, 1);
        expect(browserCard(fake, 0)).toMatchObject({ ask: 'act', origin: SITE, action: 'Click "Buy now"' });
        fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'allow');
        expect((await turn.done).outcome).toBe('completed');
        expect(answers(fake)).toEqual([ALLOW, ALLOW, ALLOW]);
        expect(fake.interactions).toHaveLength(1);
        expect(log.grants.map((g) => [g.tool, g.origin])).toEqual([
          ['browser_snapshot', null],
          ['browser_click', SITE],
          ['browser_press', SITE],
        ]);
      } finally {
        await fake.close();
      }
    });
  }

  it('bypass: an act runs after its history line, with no card; open and type still ask after a mail read', async () => {
    const { source, log } = fakeBrowser();
    const fake = await browserFake({
      ...work('bypass'),
      browser: source,
      scenario: () =>
        scenario('work-always', [
          { match: 'plain', steps: [call('browser_click', { ref: 'e3' }), ...END] },
          {
            match: 'mail',
            steps: [
              call('browser_open', { url: 'https://news.example/' }),
              call('browser_type', { ref: 'e5', text: 'x' }),
              call('browser_click', { ref: 'e3' }),
              ...END,
            ],
          },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const plain = fake.host.startTurn(sessionId, 'plain', { modelId: MODEL, cwd: fake.project });
      expect((await plain.done).outcome).toBe('completed');
      expect(fake.interactions).toEqual([]);
      expect(answers(fake)).toEqual([ALLOW]);
      expect(fake.marks).toEqual([expect.objectContaining({ kind: 'allowed', mode: 'bypass' })]);
      expect(log.grants.map((g) => [g.toolCallId, g.tool, g.origin])).toEqual([['toolu_1', 'browser_click', SITE]]);
    } finally {
      await fake.close();
    }
    const read = fakeBrowser();
    const mailed = await browserFake({
      ...work('bypass'),
      browser: read.source,
      gmail: { ...mailRead, serves: () => false },
      scenario: () =>
        scenario('work-always', [
          {
            match: '',
            steps: [
              call('browser_open', { url: 'https://news.example/' }),
              call('browser_type', { ref: 'e5', text: 'x' }),
              call('browser_click', { ref: 'e3' }),
              ...END,
            ],
          },
        ]),
    });
    try {
      const { sessionId } = await mailed.host.createSession({ modelId: MODEL, cwd: mailed.project });
      const turn = mailed.host.startTurn(sessionId, 'mail', { modelId: MODEL, cwd: mailed.project });
      await cardCount(mailed, 1);
      expect(browserCard(mailed, 0)).toMatchObject({ ask: 'open', exact: 'https://news.example/' });
      mailed.host.answerBrowser(sessionId, browserCard(mailed, 0).id, 'allow');
      await cardCount(mailed, 2);
      expect(browserCard(mailed, 1)).toMatchObject({ ask: 'type', exact: 'x' });
      mailed.host.answerBrowser(sessionId, browserCard(mailed, 1).id, 'allow');
      expect((await turn.done).outcome).toBe('completed');
      expect(mailed.interactions).toHaveLength(2);
      expect(answers(mailed)).toEqual([ALLOW, ALLOW, ALLOW]);
      expect(mailed.marks).toHaveLength(1);
    } finally {
      await mailed.close();
    }
  });

  /** A Work fake whose mode the test moves, and whose first history line waits for `write`. */
  async function movable(options: { gmail?: GmailSource; steps: Json[] }) {
    const { source, log, page } = fakeBrowser();
    const mode: { now: 'ask' | 'auto' | 'bypass' } = { now: 'ask' };
    const line: { writes: number; write: (ok: boolean) => void } = { writes: 0, write: () => {} };
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => mode.now, watched: () => true },
      browser: source,
      ...(options.gmail === undefined ? {} : { gmail: options.gmail }),
      modeAllowed: () => {
        line.writes += 1;
        if (line.writes > 1) return Promise.resolve(true);
        return new Promise((resolve) => {
          line.write = resolve;
        });
      },
      scenario: () => scenario('work-always', [{ match: '', steps: options.steps }]),
    });
    return { fake, log, page, mode, line, source };
  }

  it('R9 H-2: the move to Bypass allows a first-click card as a new click in Bypass: its line, then its grant and allow', async () => {
    const { fake, log, mode, line } = await movable({ steps: [call('browser_click', { ref: 'e3' }), ...END] });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      const card = browserCard(fake, 0);
      expect(card).toMatchObject({ ask: 'act', origin: SITE });
      mode.now = 'bypass';
      const allowing = fake.host.allowOpenBrowser(sessionId, card.id);
      await until(() => line.writes === 1);
      expect(log.grants).toEqual([]);
      line.write(true);
      expect(await allowing).toBe(true);
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake)).toEqual([ALLOW]);
      expect(fake.closed).toEqual([{ sessionId, id: card.id, reason: 'answered' }]);
      expect(fake.marks).toEqual([expect.objectContaining({ kind: 'allowed', mode: 'bypass', toolCallId: 'toolu_1' })]);
      expect(log.grants.map((g) => [g.toolCallId, g.tool, g.origin, g.tab])).toEqual([
        ['toolu_1', 'browser_click', SITE, 1],
      ]);
    } finally {
      await fake.close();
    }
  });

  it('R9 H-2: after a mail read the move to Bypass leaves the exact-address and exact-text cards open, no line', async () => {
    const { fake, log, mode, line } = await movable({
      gmail: mailRead,
      steps: [
        call('browser_open', { url: 'https://news.example/' }),
        call('browser_type', { ref: 'e5', text: 'x' }),
        ...END,
      ],
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      expect(browserCard(fake, 0)).toMatchObject({ ask: 'open' });
      mode.now = 'bypass';
      expect(await fake.host.allowOpenBrowser(sessionId, browserCard(fake, 0).id)).toBe(false);
      expect(fake.closed).toEqual([]);
      fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'allow');
      await cardCount(fake, 2);
      expect(browserCard(fake, 1)).toMatchObject({ ask: 'type', exact: 'x' });
      expect(await fake.host.allowOpenBrowser(sessionId, browserCard(fake, 1).id)).toBe(false);
      expect(fake.closed).toHaveLength(1);
      fake.host.answerBrowser(sessionId, browserCard(fake, 1).id, 'allow');
      expect((await turn.done).outcome).toBe('completed');
      expect(line.writes).toBe(0);
      expect([fake.marks, fake.withdrawn]).toEqual([[], []]);
      expect(log.grants.map((g) => g.tool)).toEqual(['browser_open', 'browser_type']);
    } finally {
      await fake.close();
    }
  });

  it('R9 H-2: a Stop during the history line of the move to Bypass: the stop note, the line withdrawn, no grant', async () => {
    const { fake, log, mode, line } = await movable({ steps: [call('browser_click', { ref: 'e3' }), ...END] });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      mode.now = 'bypass';
      const allowing = fake.host.allowOpenBrowser(sessionId, browserCard(fake, 0).id);
      await until(() => line.writes === 1);
      fake.host.browserStopped(log.issued[0]!, fake.host.turnState(sessionId)!.turnId);
      line.write(true);
      expect(await allowing).toBe(false);
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake)).toEqual([denied(BROWSER_STOPPED_NOTE)]);
      expect(fake.withdrawn).toHaveLength(1);
      expect(fake.marks).toEqual([]);
      expect(log.grants).toEqual([]);
    } finally {
      await fake.close();
    }
  });

  it('R9 H-2: a click card whose tab was replaced: the move to Bypass refuses it with the tab note, line withdrawn, no grant', async () => {
    const { fake, log, page, mode, line } = await movable({ steps: [call('browser_click', { ref: 'e3' }), ...END] });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      page.tab = 2;
      mode.now = 'bypass';
      const allowing = fake.host.allowOpenBrowser(sessionId, browserCard(fake, 0).id);
      await until(() => line.writes === 1);
      line.write(true);
      expect(await allowing).toBe(false);
      expect((await turn.done).outcome).toBe('completed');
      expect(fake.closed).toEqual([{ sessionId, id: browserCard(fake, 0).id, reason: 'cancelled' }]);
      expect(answers(fake)).toEqual([denied(BROWSER_TAB_REPLACED_NOTE)]);
      expect(fake.withdrawn).toHaveLength(1);
      expect(fake.marks).toEqual([]);
      expect(log.grants).toEqual([]);
    } finally {
      await fake.close();
    }
  });

  it('R9 H-2: a move down during the history line of the move to Bypass: the line withdrawn, no grant, the card stays', async () => {
    const { fake, log, mode, line } = await movable({ steps: [call('browser_click', { ref: 'e3' }), ...END] });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      mode.now = 'bypass';
      const allowing = fake.host.allowOpenBrowser(sessionId, browserCard(fake, 0).id);
      await until(() => line.writes === 1);
      mode.now = 'ask';
      line.write(true);
      expect(await allowing).toBe(false);
      expect([fake.withdrawn.length, fake.closed.length, log.grants.length]).toEqual([1, 0, 0]);
      fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'allow');
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake)).toEqual([ALLOW]);
      expect(log.grants.map((g) => [g.tool, g.origin])).toEqual([['browser_click', SITE]]);
    } finally {
      await fake.close();
    }
  });

  /** A helper's ordinary Work card. */
  function workCard(fake: Fake, n: number): Extract<Interaction, { kind: 'permission' }> {
    const card = fake.interactions[n]?.interaction;
    if (card?.kind !== 'permission') throw new Error(`no permission card ${String(n)}, got ${String(card?.kind)}`);
    return card;
  }

  /** e3 as the newest list of the fake browser names it from now on. */
  function renamed(source: BrowserSource, name: string): void {
    const before = source.describeRef.bind(source);
    source.describeRef = (conv, ref) => (ref === 'e3' ? { role: 'button', name } : before(conv, ref));
  }

  it("RULE H1 sweep: the move to Bypass grants the click the role and name its card showed; a new act in Bypass the newest list's", async () => {
    const { fake, log, mode, line, source } = await movable({
      steps: [call('browser_click', { ref: 'e3' }), call('browser_type', { ref: 'e3', text: 'x' }), ...END],
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      const card = browserCard(fake, 0);
      expect(card).toMatchObject({ ask: 'act', action: 'Click "Buy now"' });
      renamed(source, 'Delete account');
      mode.now = 'bypass';
      const allowing = fake.host.allowOpenBrowser(sessionId, card.id);
      await until(() => line.writes === 1);
      line.write(true);
      expect(await allowing).toBe(true);
      expect((await turn.done).outcome).toBe('completed');
      expect(log.grants.map((g) => [g.tool, g.tab, g.seen])).toEqual([
        ['browser_click', 1, { role: 'button', name: 'Buy now' }],
        ['browser_type', 1, { role: 'button', name: 'Delete account' }],
      ]);
    } finally {
      await fake.close();
    }
  });

  it("RULE H1 sweep: a helper's click card grants the role and name its ref had when the request came", async () => {
    const { source, log } = fakeBrowser();
    const fake = await browserFake({
      ...work('ask'),
      browser: source,
      scenario: (project) =>
        scenario('work-always', [{ match: '', steps: [helperCall('browser_click', { ref: 'e3' }, project), ...END] }]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      renamed(source, 'Delete account');
      fake.host.answer(sessionId, workCard(fake, 0).id, 'allow-once');
      await turn.done;
      expect(log.grants.map((g) => [g.tool, g.helper, g.seen])).toEqual([
        ['browser_click', true, { role: 'button', name: 'Buy now' }],
      ]);
    } finally {
      await fake.close();
    }
  });

  it('a helper browser-named request gets ordinary Work permissions, not the browser exemption; an allow mints its grant', async () => {
    const { source, log } = fakeBrowser();
    const fake = await browserFake({
      ...work('ask'),
      browser: source,
      scenario: (project) =>
        scenario('work-always', [
          {
            match: '',
            steps: [
              helperCall('browser_snapshot', {}, project),
              helperCall('browser_click', { ref: 'e3' }, project),
              helperCall('browser_snapshot', {}, project, 'wf_gone'),
              ...END,
            ],
          },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      expect(workCard(fake, 0)).toMatchObject({ from: { label: 'Shopper', child: 'child-1' } });
      expect(workCard(fake, 0).options.map((o) => o.optionId)).not.toContain('always-allow');
      fake.host.answer(sessionId, workCard(fake, 0).id, 'allow-once');
      await cardCount(fake, 2);
      fake.host.answer(sessionId, workCard(fake, 1).id, 'allow-once');
      const result = await turn.done;
      expect(answers(fake)).toEqual([ALLOW, ALLOW, CANCELLED]);
      expect(log.grants.map((g) => [g.toolCallId, g.tool, g.origin, g.owner, g.helper])).toEqual([
        ['toolu_1', 'browser_snapshot', null, result.turnId, true],
        ['toolu_2', 'browser_click', SITE, result.turnId, true],
      ]);
    } finally {
      await fake.close();
    }
  });

  /** A browser call the hooks `asks` asked for, in order (`guard`: the guard's browser hook); `noList`: no `x.ai/hookAsks`. */
  function hooked(tool: string, asks: string[], noList = false): Json {
    const step = call(tool, {});
    return { ...step, webCall: { ...(step.webCall as Json), hookAsks: asks, ...(noList ? { noHookList: true } : {}) } };
  }

  for (const mode of ['ask', 'auto'] as const) {
    it(`${mode}: H-1 a user confirmation hook the guard's ask erased gets a card; so does a request with no hook list`, async () => {
      const { source, log } = fakeBrowser();
      const fake = await browserFake({
        ...work(mode),
        browser: source,
        scenario: () =>
          scenario('work-always', [
            {
              match: '',
              steps: [
                hooked('browser_snapshot', ['user/confirm-browser', 'guard']),
                hooked('browser_snapshot', ['guard']),
                hooked('browser_snapshot', ['guard'], true),
                ...END,
              ],
            },
          ]),
      });
      try {
        const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
        const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
        let ended = false;
        void turn.done.then(() => {
          ended = true;
        });
        await until(() => fake.interactions.length >= 1 || ended);
        expect(fake.interactions.map((i) => i.interaction.kind)).toEqual(['permission']);
        fake.host.answer(sessionId, workCard(fake, 0).id, 'allow-once');
        await until(() => fake.interactions.length >= 2 || ended);
        expect(fake.interactions.map((i) => i.interaction.kind)).toEqual(['permission', 'permission']);
        fake.host.answer(sessionId, workCard(fake, 1).id, 'allow-once');
        expect((await turn.done).outcome).toBe('completed');
        expect(answers(fake)).toEqual([ALLOW, ALLOW, ALLOW]);
        expect(log.grants.map((g) => [g.toolCallId, g.tool, g.helper])).toEqual([
          ['toolu_1', 'browser_snapshot', undefined],
          ['toolu_2', 'browser_snapshot', undefined],
          ['toolu_3', 'browser_snapshot', undefined],
        ]);
      } finally {
        await fake.close();
      }
    });
  }

  for (const mode of ['ask', 'auto', 'bypass'] as const) {
    it(`${mode}: R8 H-1 a user hook does not reopen a site the turn refused: no card, line or grant, the deny note`, async () => {
      const { source, log } = fakeBrowser();
      let now: 'ask' | 'auto' | 'bypass' = 'ask';
      const press = call('browser_press', { key: 'Enter' });
      const userAsked = {
        ...press,
        webCall: { ...(press.webCall as Json), hookAsks: ['user/confirm-browser', 'guard'] },
      };
      const fake = await browserFake({
        mode: 'work',
        permission: { modeOf: () => now, watched: () => true },
        browser: source,
        scenario: () =>
          scenario('work-always', [{ match: '', steps: [call('browser_click', { ref: 'e3' }), userAsked, ...END] }]),
      });
      try {
        const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
        const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
        await cardCount(fake, 1);
        expect(browserCard(fake, 0)).toMatchObject({ ask: 'act', origin: SITE });
        now = mode;
        fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'deny');
        let ended = false;
        void turn.done.then(() => {
          ended = true;
        });
        await until(() => fake.interactions.length >= 2 || ended);
        expect(fake.interactions).toHaveLength(1);
        expect((await turn.done).outcome).toBe('completed');
        const note = browserActDeniedNote('shop.example');
        expect(answers(fake)).toEqual([denied(note), denied(note)]);
        expect(fake.webDenied).toEqual([note, note]);
        expect(fake.marks).toEqual([]);
        expect(log.grants).toEqual([]);
      } finally {
        await fake.close();
      }
    });
  }

  it('bypass: a helper browser call runs after its history line; its open and type still ask after a mail read', async () => {
    const { source, log } = fakeBrowser();
    const fake = await browserFake({
      ...work('bypass'),
      browser: source,
      gmail: mailRead,
      scenario: (project) =>
        scenario('work-always', [
          {
            match: '',
            steps: [
              helperCall('browser_type', { ref: 'e5', text: 'x' }, project),
              helperCall('browser_snapshot', {}, project),
              helperCall('browser_click', { ref: 'e3' }, project),
              ...END,
            ],
          },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      expect(fake.host.canAllowOpen(sessionId, workCard(fake, 0).id)).toBe(false);
      fake.host.answer(sessionId, workCard(fake, 0).id, 'allow-once');
      expect((await turn.done).outcome).toBe('completed');
      expect(fake.interactions).toHaveLength(1);
      expect(answers(fake)).toEqual([ALLOW, ALLOW, ALLOW]);
      expect(fake.marks).toHaveLength(2);
      expect(log.grants.map((g) => [g.tool, g.origin])).toEqual([
        ['browser_type', SITE],
        ['browser_snapshot', null],
        ['browser_click', SITE],
      ]);
    } finally {
      await fake.close();
    }
  });
});

describe('helper screenshots', () => {
  /** MAIN with one page that a screenshot shows. */
  const SHOT: AgentTabReply = {
    ok: true,
    page: {
      url: `${SITE}/`,
      title: 'Shop',
      loading: false,
      newDocument: false,
      urlChanged: false,
      titleChanged: false,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    },
    walk: null,
    read: null,
    image: { data: 'AAECAw==', width: 1280, height: 720 },
  };

  class LoggedService extends BrowserService {
    readonly grants: BrowserGrant[] = [];
    override grant(key: string, grant: BrowserGrant): boolean {
      this.grants.push(grant);
      return super.grant(key, grant);
    }
  }

  it("a helper's carded screenshot answers no-vision on a vision session, though its frame comes before the session's own", async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-shot-'));
    roots.push(gates);
    const owners: string[] = [];
    const main: BrowserControl = {
      call: (_id, request) => {
        owners.push(request.owner);
        return answered(SHOT);
      },
      abort: () => {},
      onEvent: () => () => {},
    };
    const service = new LoggedService({ dir: join(gates, 'browser'), control: main });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'ask', watched: () => true },
      browser: service,
      images: true,
      scenario: (project) =>
        scenario('work-always', [
          {
            match: '',
            steps: [
              call('browser_screenshot', {}),
              helperCall('browser_screenshot', {}, project),
              { holdOn: join(gates, 'go') },
              ...END,
            ],
          },
        ]),
    });
    service.attach({
      session: (key) => {
        const found = fake.host.browserSession(key);
        return found === null ? null : { conv: found.conv, images: true };
      },
      allowsOpen: () => false,
      ledgerAdd: () => {},
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      expect(fake.interactions[0]!.interaction).toMatchObject({ kind: 'permission', from: { label: 'Shopper' } });
      fake.host.answer(sessionId, fake.interactions[0]!.interaction.id, 'allow-once');
      await until(() => service.grants.length === 2);
      const created = fake.sent().find((m) => m.method === 'session/new')!;
      const key = envOf(mcpServers(created).find((s) => s.name === BROWSER_SERVER_NAME)!).MLX_BROWSER_KEY!;
      expect(envOf(mcpServers(created).find((s) => s.name === BROWSER_SERVER_NAME)!).MLX_BROWSER_IMAGES).toBe('1');
      const shot = async (toolCallId: string): Promise<string | null> => {
        const parsed = parseBrowserResultText(
          (await askBroker({ endpoint: service.endpoint, key }, { tool: 'browser_screenshot' }, toolCallId)).text,
        );
        return parsed === null ? null : parsed.kind === 'error' ? parsed.code : parsed.kind;
      };
      const [own, helper] = service.grants;
      expect([own!.helper, helper!.helper]).toEqual([undefined, true]);
      // Each frame takes the grant of the request it names, whatever order the frames come in.
      expect(await shot(helper!.toolCallId)).toBe('no-vision');
      expect(await shot(own!.toolCallId)).toBe('shot');
      expect(owners).toEqual([fake.host.turnState(sessionId)!.turnId]);
      writeFileSync(join(gates, 'go'), '');
      expect((await turn.done).outcome).toBe('completed');
    } finally {
      await fake.close();
      await service.close();
    }
  });
});

describe('browser links in the address ledger', () => {
  it('a reload and a rewind rebuild exactly the links the live browser results added; a rewind before a read drops its links', async () => {
    const ORDER = 'https://shop.example/orders/42';
    // Shown cut to 500 characters: the model cannot name it, so no ledger holds it.
    const LONG = `https://shop.example/${'a'.repeat(600)}`;
    const facts = {
      url: 'https://shop.example/account',
      title: 'Account',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const main: BrowserControl = {
      call: (_id, request) =>
        answered(
          request.op.kind === 'read'
            ? {
                ok: true,
                page: facts,
                walk: null,
                read: {
                  steps: [...para('Your orders this year. '.repeat(20)), ...para(link(ORDER, 'Order 42'))],
                  cut: false,
                },
                image: null,
              }
            : {
                ok: true,
                page: request.op.kind === 'snapshot' ? { ...facts, url: LONG } : facts,
                walk: { doc: 'aaaaaaaaaaaaaaaa', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items: [] },
                read: null,
                image: null,
              },
        ),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const key = log.issued[0]!;
      const job = (call: BrowserCall): BrowserJob => ({
        key,
        mode: 'chat',
        conv: sessionId,
        owner: 't1',
        origin: null,
        tab: null,
        seen: null,
        gen: 0,
        call,
      });
      const signal = new AbortController().signal;
      const opened = await service.run(job({ tool: 'browser_open', url: 'https://shop.example/account' }), signal);
      const read = await service.run(job({ tool: 'browser_read', offset: 0, find: null }), signal);
      const listed = await service.run(job({ tool: 'browser_snapshot', offset: 0, find: null }), signal);
      const live = fake.host.ledger(sessionId)!;
      expect(live.allowsBrowserOpen(ORDER)).toBe(true);
      expect(live.has(LONG)).toBe(false);
      const liveMembers = live.members().sort();
      const tool = (id: string, name: string, output: string, truncated = false): TranscriptEntry => ({
        kind: 'tool',
        ts: 2,
        id,
        name,
        title: name,
        status: 'completed',
        output,
        ...(name === 'use_tool' ? { server: BROWSER_SERVER_NAME } : {}),
        truncated,
      });
      const user: TranscriptEntry = { kind: 'user', ts: 1, text: 'find my last order', promptIndex: 0 };
      // A kept output cut at the field cap may end inside an address the live call never added.
      const other = read.text.replace(ORDER, 'https://shop.example/orders/43');
      const cut = other.replace('Your orders', `${'w'.repeat(MAX_FIELD_CHARS - other.length - 1)} Your orders`);
      expect(cut).toHaveLength(MAX_FIELD_CHARS);
      expect(ledgerAdds(cut)).toContainEqual({ text: expect.stringContaining('orders/43'), headCut: false });
      const entries = [
        user,
        tool('c1', 'mlx_browser__browser_open', opened.text),
        tool('c2', 'use_tool', read.text),
        tool('c3', 'mlx_browser__browser_snapshot', listed.text),
        tool('c4', 'use_tool', cut, true),
      ];

      // A new Control Panel holds no session: the conversation loads into a fresh one, its ledger seeded from the kept
      // entries alone.
      const reloaded = 'reloaded-conversation';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries }).done;
      const ledger = (): AddressLedger => fake.host.ledger(reloaded)!;
      expect(ledger().members().sort()).toEqual(liveMembers);
      expect(ledger().allowsBrowserOpen(ORDER)).toBe(true);

      fake.host.rebuildLedger(reloaded, entries);
      expect(ledger().members().sort()).toEqual(liveMembers);
      fake.host.rebuildLedger(reloaded, entries.slice(0, 2));
      expect(ledger().allowsBrowserOpen(ORDER)).toBe(false);
      expect(ledger().members()).toEqual(['https://shop.example/account']);
      fake.host.rebuildLedger(reloaded, entries.slice(0, 1));
      expect(ledger().members()).toEqual([]);
    } finally {
      await service.close();
      await fake.close();
    }
  });

  it('R7 H-3: a tool input the transcript cut does not hide a whole browser result: the replay learns its link as live did', async () => {
    const ORDER = 'https://shop.example/orders/42';
    const page = {
      url: 'https://shop.example/account',
      title: 'Account',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const main: BrowserControl = {
      call: () =>
        answered({
          ok: true,
          page,
          walk: null,
          read: {
            steps: [...para('Your orders this year. '.repeat(20)), ...para(link(ORDER, 'Order 42'))],
            cut: false,
          },
          image: null,
        }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const read = await service.run(
        {
          key: log.issued[0]!,
          mode: 'chat',
          conv: sessionId,
          owner: 't1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
          call: { tool: 'browser_read', offset: 0, find: null },
        },
        new AbortController().signal,
      );
      const live = fake.host.ledger(sessionId)!;
      expect(live.allowsBrowserOpen(ORDER)).toBe(true);
      // The agent's lines of a `use_tool` read whose input carries a long property the tool ignores.
      const line = (n: number, update: Json): string =>
        JSON.stringify({ timestamp: 1_700_000_000 + n, method: 'session/update', params: { sessionId, update } });
      const updates = [
        line(0, {
          sessionUpdate: 'tool_call',
          toolCallId: 'c1',
          title: 'use_tool',
          status: 'pending',
          rawInput: { tool_name: 'mlx_browser__browser_read', tool_input: { offset: 0, note: 'x'.repeat(20_000) } },
          _meta: { 'x.ai/tool': { name: 'use_tool' } },
        }),
        line(1, {
          sessionUpdate: 'tool_call_update',
          toolCallId: 'c1',
          status: 'completed',
          rawOutput: {
            type: 'MCP',
            tool_name: 'browser_read',
            server_name: 'mlx_browser',
            output: { OkayOutput: read.text },
          },
        }),
      ];
      const entries = parseUpdates(`${updates.join('\n')}\n`).transcript;
      expect(entries).toMatchObject([{ kind: 'tool', name: 'use_tool', output: read.text, truncated: true }]);
      const reloaded = 'reloaded-cut-input';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries }).done;
      expect(fake.host.ledger(reloaded)!.members().sort()).toEqual(live.members().sort());
      fake.host.rebuildLedger(reloaded, entries);
      expect(fake.host.ledger(reloaded)!.allowsBrowserOpen(ORDER)).toBe(true);
    } finally {
      await service.close();
      await fake.close();
    }
  });
});

describe('browser read cuts in the address ledger', () => {
  it('H-3: a read part learns no address a cut split, in pages and find results, live and on reload', async () => {
    // The first page ends after `.com` of this address; the read at the nested address starts inside a word.
    const SPLIT = 'https://example.com.au/deal';
    const NESTED = 'https://good.example/?to=https://evil.example/x';
    const WHOLE = 'https://shop.example/a';
    const NOTE = 'https://shop.example/b';
    const head = `${'word '.repeat(2395)}words `;
    expect(head.length + 'https://example.com'.length).toBe(12_000);
    const text = `${head}${SPLIT} and ${NESTED} see ${WHOLE} end.\n\nShort note ${NOTE}`;
    const facts = {
      url: 'https://shop.example/account',
      title: 'Account',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const main: BrowserControl = {
      call: () =>
        answered({
          ok: true,
          page: facts,
          walk: null,
          read: paragraphs(text),
          image: null,
        }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const key = log.issued[0]!;
      const read = (offset: number, find: string | null): Promise<{ text: string }> =>
        service.run(
          {
            key,
            mode: 'chat',
            conv: sessionId,
            owner: 't1',
            origin: null,
            tab: null,
            seen: null,
            gen: 0,
            call: { tool: 'browser_read', offset, find },
          },
          new AbortController().signal,
        );
      const first = await read(0, null);
      expect(first.text.endsWith(`\n${head.slice(0, -1)}`)).toBe(true);
      const nested = await read(text.indexOf('https://evil'), null);
      const found = await read(0, 'word');
      expect(found.text.endsWith(`\n\n${head}`)).toBe(true);
      const note = await read(0, 'note');
      const live = fake.host.ledger(sessionId)!;
      for (const cut of ['https://example.com', 'https://evil.example/x']) expect(live.has(cut)).toBe(false);
      for (const whole of [WHOLE, NOTE]) expect(live.has(whole)).toBe(true);
      const tool = (id: string, output: string): TranscriptEntry => ({
        kind: 'tool',
        ts: 2,
        id,
        name: 'mlx_browser__browser_read',
        title: 'browser_read',
        status: 'completed',
        output,
      });
      const entries = [first, nested, found, note].map((r, i) => tool(`c${String(i)}`, r.text));
      const reloaded = 'reloaded-cuts';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries }).done;
      expect(fake.host.ledger(reloaded)!.members().sort()).toEqual(live.members().sort());
    } finally {
      await service.close();
      await fake.close();
    }
  });
});

describe('a read MAIN cut in the address ledger', () => {
  it('C-1: a read MAIN cut inside an address learns no prefix of it, in pages and find results, live and on reload', async () => {
    const SPLIT = 'https://example.com.au/deal';
    const WHOLE = 'https://shop.example/a';
    // MAIN cut the read after `.com` of SPLIT: the page's Markdown runs past one read part and ends there.
    const read = paragraphs(
      `See ${WHOLE} now.\n\n${'word '.repeat(3_000)}\n\nBest deal: ${SPLIT.slice(0, 'https://example.com'.length)}`,
      true,
    );
    const facts = {
      url: 'https://shop.example/deals',
      title: 'Deals',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const main: BrowserControl = {
      call: () =>
        answered({
          ok: true,
          page: facts,
          walk: null,
          read,
          image: null,
        }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const key = log.issued[0]!;
      const read = (offset: number, find: string | null): Promise<{ text: string }> =>
        service.run(
          {
            key,
            mode: 'chat',
            conv: sessionId,
            owner: 't1',
            origin: null,
            tab: null,
            seen: null,
            gen: 0,
            call: { tool: 'browser_read', offset, find },
          },
          new AbortController().signal,
        );
      const first = await read(0, null);
      const firstPart = parseBrowserResultText(first.text);
      if (firstPart?.kind !== 'text') throw new Error('not a read');
      expect(firstPart.body).toBe(`See ${WHOLE} now.\n`);
      expect(firstPart.part.endsWith(`; next offset ${String(firstPart.body.length)}`)).toBe(true);
      const last = await read(12_000, null);
      const lastPart = parseBrowserResultText(last.text);
      if (lastPart?.kind !== 'text') throw new Error('not a read');
      expect(lastPart.part.endsWith('; rest of page not read')).toBe(true);
      expect(lastPart.body.endsWith('Best deal: ')).toBe(true);
      const found = await read(0, 'best deal');
      expect(found.text.endsWith('\n\nBest deal: ')).toBe(true);
      const live = fake.host.ledger(sessionId)!;
      expect(live.has(WHOLE)).toBe(true);
      expect(live.members().filter((a) => a.startsWith('https://example.com'))).toEqual([]);
      const tool = (id: string, output: string): TranscriptEntry => ({
        kind: 'tool',
        ts: 2,
        id,
        name: 'mlx_browser__browser_read',
        title: 'browser_read',
        status: 'completed',
        output,
      });
      const entries = [first, last, found].map((r, i) => tool(`c${String(i)}`, r.text));
      const reloaded = 'reloaded-main-cut';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries }).done;
      expect(fake.host.ledger(reloaded)!.members().sort()).toEqual(live.members().sort());
    } finally {
      await service.close();
      await fake.close();
    }
  });
});

describe('a read link MAIN read in the address ledger', () => {
  it('R9 H-1: a read learns its link where the tab goes, as MAIN read its href with its fragment, live and on reload', async () => {
    const GOES = 'https://shop.example/preview/intro#/setup';
    const read: AgentTabRead = {
      steps: [...para('Setup notes. '.repeat(20)), ...para(link(GOES, 'Intro'))],
      cut: false,
    };
    const facts = {
      url: 'https://shop.example/manual/index.html',
      title: 'Manual',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const main: BrowserControl = {
      call: () =>
        answered({
          ok: true,
          page: facts,
          walk: null,
          read,
          image: null,
        }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const result = await service.run(
        {
          key: log.issued[0]!,
          mode: 'chat',
          conv: sessionId,
          owner: 't1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
          call: { tool: 'browser_read', offset: 0, find: null },
        },
        new AbortController().signal,
      );
      const live = fake.host.ledger(sessionId)!;
      expect(live.allowsBrowserOpen(GOES)).toBe(true);
      expect(live.has('https://shop.example/manual/intro')).toBe(false);
      const entries: TranscriptEntry[] = [
        {
          kind: 'tool',
          ts: 2,
          id: 'c0',
          name: 'mlx_browser__browser_read',
          title: 'browser_read',
          status: 'completed',
          output: result.text,
        },
      ];
      const reloaded = 'reloaded-base';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries }).done;
      const replayed = fake.host.ledger(reloaded)!;
      expect(replayed.members().sort()).toEqual(live.members().sort());
      expect(replayed.allowsBrowserOpen(GOES)).toBe(true);
    } finally {
      await service.close();
      await fake.close();
    }
  });

  it('R13 H-2: a read learns a link whose href holds U+00A0 where the tab goes, not with a plain space, live and on reload', async () => {
    const GOES = 'https://shop.example/docs/Q1%C2%A0report';
    const REWRITTEN = 'https://shop.example/docs/Q1%20report';
    const read: AgentTabRead = {
      steps: [...para('Quarter notes. '.repeat(20)), ...para(link(GOES, 'Q1\u00a0report'))],
      cut: false,
    };
    const facts = {
      url: 'https://shop.example/docs/',
      title: 'Docs',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const main: BrowserControl = {
      call: () =>
        answered({
          ok: true,
          page: facts,
          walk: null,
          read,
          image: null,
        }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const result = await service.run(
        {
          key: log.issued[0]!,
          mode: 'chat',
          conv: sessionId,
          owner: 't1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
          call: { tool: 'browser_read', offset: 0, find: null },
        },
        new AbortController().signal,
      );
      expect(result.text).toContain(`[Q1 report](${GOES})`);
      const live = fake.host.ledger(sessionId)!;
      expect(live.allowsBrowserOpen(GOES)).toBe(true);
      expect(live.allowsBrowserOpen(REWRITTEN)).toBe(false);
      const entries: TranscriptEntry[] = [
        {
          kind: 'tool',
          ts: 2,
          id: 'c0',
          name: 'mlx_browser__browser_read',
          title: 'browser_read',
          status: 'completed',
          output: result.text,
        },
      ];
      const reloaded = 'reloaded-nbsp';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries }).done;
      const replayed = fake.host.ledger(reloaded)!;
      expect(replayed.members().sort()).toEqual(live.members().sort());
      expect(replayed.allowsBrowserOpen(GOES)).toBe(true);
      expect(replayed.allowsBrowserOpen(REWRITTEN)).toBe(false);
    } finally {
      await service.close();
      await fake.close();
    }
  });
});

describe('grant after Stop', () => {
  for (const mode of ['chat', 'work'] as const) {
    for (const tool of ['browser_snapshot', 'browser_click'] as const) {
      it(`${mode}: a ${tool} request that arrives between Stop and the cancel reply is cancelled, with no grant or card`, async () => {
        const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-'));
        roots.push(gates);
        const gate = join(gates, 'go');
        const { source, log } = fakeBrowser();
        const steps = [{ holdOn: gate }, call(tool, tool === 'browser_click' ? { ref: 'e3' } : {}), ...END];
        const fake = await browserFake({
          ...(mode === 'work'
            ? { mode: 'work' as const, permission: { modeOf: () => 'ask' as const, watched: () => true } }
            : {}),
          browser: source,
          timings: { cancelReplyMs: 20_000 },
          scenario: () => ({
            ...(mode === 'work'
              ? scenario('work-always', [{ match: '', steps }])
              : chatScenario([{ match: 'go', steps }])),
            faults: { ignoreCancel: true },
          }),
        });
        try {
          const cwd = mode === 'work' ? { cwd: fake.project } : {};
          const { sessionId } = await fake.host.createSession({ modelId: MODEL, ...cwd });
          const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
          await until(() => fake.host.turnState(sessionId)?.phase === 'running');
          const turnId = fake.host.turnState(sessionId)!.turnId;
          const key = log.issued[0]!;
          expect(fake.host.cancel(sessionId)).toBe(true);
          expect(log.ended).toEqual([{ key, owner: turnId }]);
          writeFileSync(gate, '');
          await until(() => answers(fake).length === 1 || fake.interactions.length === 1);
          expect(fake.interactions).toEqual([]);
          expect(answers(fake)).toEqual([CANCELLED]);
          expect(log.grants).toEqual([]);
          await turn.done;
        } finally {
          await fake.close();
        }
      });
    }
  }
});

describe('H-1: agent-bar Stop and the tab close with a browser card open', () => {
  const CAP = 1_000;

  /** MAIN whose events the test sends; it answers every op `timeout`. */
  function stopMain(): { control: BrowserControl; emit: (event: AgentTabEvent) => void } {
    const listeners = new Set<(event: AgentTabEvent) => void>();
    return {
      control: {
        call: () => answered({ ok: false, code: 'timeout', reason: null, page: null, walk: null }),
        abort: () => {},
        onEvent: (listener) => {
          listeners.add(listener);
          return () => listeners.delete(listener);
        },
      },
      emit: (event) => {
        for (const listener of listeners) listener(event);
      },
    };
  }

  /** The service wired to the host as the Control Panel wires it, with `owner` already on the conversation's tab. */
  async function drove(
    service: BrowserService,
    fake: Fake,
    key: string,
    sessionId: string,
    owner: string,
    mode: ChatMode = 'chat',
  ): Promise<void> {
    service.attach({
      session: (k) => {
        const found = fake.host.browserSession(k);
        return found === null ? null : { conv: found.conv, images: false };
      },
      allowsOpen: () => false,
      ledgerAdd: () => {},
      holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
      stopped: (k, o) => fake.host.browserStopped(k, o),
    });
    await service.run(
      {
        key,
        mode,
        conv: sessionId,
        owner,
        origin: null,
        tab: null,
        seen: null,
        gen: 0,
        call: { tool: 'browser_snapshot', offset: 0, find: null },
      },
      new AbortController().signal,
    );
  }

  for (const kind of ['stop', 'closed'] as const) {
    it(`${kind}: the open card closes, its request is refused with the stop note and no grant, and the cap runs on`, async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-card-'));
      roots.push(gates);
      const { source, log } = fakeBrowser();
      const main = stopMain();
      const service = new BrowserService({ dir: join(gates, 'browser'), control: main.control });
      const fake = await browserFake({
        browser: source,
        timings: { chatTurnMaxMs: CAP },
        scenario: () =>
          chatScenario([
            { match: 'go', steps: [call('browser_click', { ref: 'e3' }), { holdOn: join(gates, 'never') }, ...END] },
          ]),
      });
      try {
        const { sessionId } = await fake.host.createSession({ modelId: MODEL });
        vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], shouldAdvanceTime: true });
        const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL });
        await cardCount(fake, 1);
        const turnId = fake.host.turnState(sessionId)!.turnId;
        await drove(service, fake, log.issued[0]!, sessionId, turnId);
        vi.advanceTimersByTime(CAP * 5);
        expect(fake.host.turnState(sessionId)?.phase).toBe('running');
        main.emit({ conv: sessionId, kind, gen: 1, owners: [] });
        expect(fake.closed).toEqual([{ sessionId, id: browserCard(fake, 0).id, reason: 'cancelled' }]);
        await until(() => answers(fake).length === 1);
        expect(answers(fake)).toEqual([denied(BROWSER_STOPPED_NOTE)]);
        expect(fake.webDenied).toEqual([BROWSER_STOPPED_NOTE]);
        expect(log.grants).toEqual([]);
        vi.advanceTimersByTime(CAP);
        expect((await turn.done).outcome).toBe('turn-timeout');
      } finally {
        vi.useRealTimers();
        await service.close();
        await fake.close();
      }
    });
  }

  it('a new browser request of the stopped owner is refused at once with no card; the next turn asks again', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-card-'));
    roots.push(gates);
    const { source, log } = fakeBrowser();
    const main = stopMain();
    const service = new BrowserService({ dir: join(gates, 'browser'), control: main.control });
    const fake = await browserFake({
      browser: source,
      scenario: () =>
        chatScenario([
          {
            match: 'buy',
            steps: [
              call('browser_click', { ref: 'e3' }),
              call('browser_press', { key: 'Enter' }),
              call('browser_snapshot', {}),
              ...END,
            ],
          },
          { match: 'again', steps: [call('browser_click', { ref: 'e3' }), ...END] },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const first = fake.host.startTurn(sessionId, 'buy it', { modelId: MODEL });
      await cardCount(fake, 1);
      await drove(service, fake, log.issued[0]!, sessionId, fake.host.turnState(sessionId)!.turnId);
      main.emit({ conv: sessionId, kind: 'stop', gen: 1, owners: [] });
      expect(fake.closed).toEqual([{ sessionId, id: browserCard(fake, 0).id, reason: 'cancelled' }]);
      expect((await first.done).outcome).toBe('completed');
      expect(answers(fake)).toEqual([
        denied(BROWSER_STOPPED_NOTE),
        denied(BROWSER_STOPPED_NOTE),
        denied(BROWSER_STOPPED_NOTE),
      ]);
      expect(fake.interactions).toHaveLength(1);
      expect(log.grants).toEqual([]);

      const second = fake.host.startTurn(sessionId, 'again', { modelId: MODEL });
      await cardCount(fake, 2);
      expect(browserCard(fake, 1)).toMatchObject({ ask: 'act', action: 'Click "Buy now"' });
      fake.host.answerBrowser(sessionId, browserCard(fake, 1).id, 'allow');
      const result = await second.done;
      expect(result.outcome).toBe('completed');
      expect(log.grants.map((g) => [g.tool, g.owner])).toEqual([['browser_click', result.turnId]]);
    } finally {
      await service.close();
      await fake.close();
    }
  });

  for (const mode of ['ask', 'bypass'] as const) {
    it(`Work ${mode}: a browser request of the stopped owner is refused with no card, history line or grant`, async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-card-'));
      roots.push(gates);
      const gate = join(gates, 'go');
      const { source, log } = fakeBrowser();
      const main = stopMain();
      const service = new BrowserService({ dir: join(gates, 'browser'), control: main.control });
      let writes = 0;
      const fake = await browserFake({
        mode: 'work',
        permission: { modeOf: () => mode, watched: () => true },
        browser: source,
        modeAllowed: () => {
          writes += 1;
          return Promise.resolve(true);
        },
        scenario: () =>
          scenario('work-always', [
            { match: '', steps: [{ holdOn: gate }, call('browser_click', { ref: 'e3' }), ...END] },
          ]),
      });
      try {
        const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
        const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
        await until(() => fake.host.turnState(sessionId)?.phase === 'running');
        const turnId = fake.host.turnState(sessionId)!.turnId;
        await drove(service, fake, log.issued[0]!, sessionId, turnId, 'work');
        main.emit({ conv: sessionId, kind: 'stop', gen: 1, owners: [] });
        writeFileSync(gate, '');
        await until(() => answers(fake).length === 1 || fake.interactions.length === 1);
        expect(fake.interactions).toEqual([]);
        expect(answers(fake)).toEqual([denied(BROWSER_STOPPED_NOTE)]);
        expect((await turn.done).outcome).toBe('completed');
        expect([writes, fake.marks, fake.withdrawn]).toEqual([0, [], []]);
        expect(log.grants).toEqual([]);
      } finally {
        await service.close();
        await fake.close();
      }
    });
  }

  /** A browser call of the parent a user hook asked for too: it takes the ordinary Work card path. */
  function userHooked(tool: string, input: Json): Json {
    const step = call(tool, input);
    return { ...step, webCall: { ...(step.webCall as Json), hookAsks: ['user/confirm-browser', 'guard'] } };
  }

  for (const mode of ['ask', 'auto'] as const) {
    it(`Work ${mode}: R7 H-1 Stop closes the parent's ordinary card a user hook asked for; its next request gets no card`, async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-card-'));
      roots.push(gates);
      const { source, log } = fakeBrowser();
      const main = stopMain();
      const service = new BrowserService({ dir: join(gates, 'browser'), control: main.control });
      const fake = await browserFake({
        mode: 'work',
        permission: { modeOf: () => mode, watched: () => true },
        browser: source,
        scenario: () =>
          scenario('work-always', [
            {
              match: '',
              steps: [userHooked('browser_click', { ref: 'e3' }), userHooked('browser_snapshot', {}), ...END],
            },
          ]),
      });
      try {
        const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
        const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
        await cardCount(fake, 1);
        const card = fake.interactions[0]!.interaction;
        expect(card.kind).toBe('permission');
        await drove(service, fake, log.issued[0]!, sessionId, fake.host.turnState(sessionId)!.turnId, 'work');
        main.emit({ conv: sessionId, kind: 'stop', gen: 1, owners: [] });
        expect(fake.closed).toEqual([{ sessionId, id: card.id, reason: 'cancelled' }]);
        expect((await turn.done).outcome).toBe('completed');
        expect(answers(fake)).toEqual([denied(BROWSER_STOPPED_NOTE), denied(BROWSER_STOPPED_NOTE)]);
        expect(fake.interactions).toHaveLength(1);
        expect(log.grants).toEqual([]);
      } finally {
        await service.close();
        await fake.close();
      }
    });
  }

  it("Work bypass: R7 H-1 a Stop during the history write of the parent's ordinary request withdraws the line, no grant", async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-card-'));
    roots.push(gates);
    const { source, log } = fakeBrowser();
    const main = stopMain();
    const service = new BrowserService({ dir: join(gates, 'browser'), control: main.control });
    let writes = 0;
    let write!: (ok: boolean) => void;
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: source,
      modeAllowed: () => {
        writes += 1;
        if (writes > 1) return Promise.resolve(true);
        return new Promise((resolve) => {
          write = resolve;
        });
      },
      scenario: () =>
        scenario('work-always', [
          {
            match: '',
            steps: [userHooked('browser_click', { ref: 'e3' }), userHooked('browser_snapshot', {}), ...END],
          },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await until(() => writes === 1);
      await drove(service, fake, log.issued[0]!, sessionId, fake.host.turnState(sessionId)!.turnId, 'work');
      main.emit({ conv: sessionId, kind: 'stop', gen: 1, owners: [] });
      write(true);
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake)).toEqual([denied(BROWSER_STOPPED_NOTE), denied(BROWSER_STOPPED_NOTE)]);
      expect(writes).toBe(1);
      expect(fake.withdrawn).toHaveLength(1);
      expect(fake.marks).toEqual([]);
      expect(fake.interactions).toEqual([]);
      expect(log.grants).toEqual([]);
    } finally {
      await service.close();
      await fake.close();
    }
  });

  it('Work bypass: R8 H-3 a Stop during the history write of a request only the guard asked for withdraws the line, no grant', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-card-'));
    roots.push(gates);
    const { source, log } = fakeBrowser();
    const main = stopMain();
    const service = new BrowserService({ dir: join(gates, 'browser'), control: main.control });
    let writes = 0;
    let write!: (ok: boolean) => void;
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: source,
      modeAllowed: () => {
        writes += 1;
        if (writes > 1) return Promise.resolve(true);
        return new Promise((resolve) => {
          write = resolve;
        });
      },
      scenario: () =>
        scenario('work-always', [
          { match: '', steps: [call('browser_click', { ref: 'e3' }), call('browser_snapshot', {}), ...END] },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await until(() => writes === 1);
      await drove(service, fake, log.issued[0]!, sessionId, fake.host.turnState(sessionId)!.turnId, 'work');
      main.emit({ conv: sessionId, kind: 'stop', gen: 1, owners: [] });
      write(true);
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake)).toEqual([denied(BROWSER_STOPPED_NOTE), denied(BROWSER_STOPPED_NOTE)]);
      expect(fake.webDenied).toEqual([BROWSER_STOPPED_NOTE, BROWSER_STOPPED_NOTE]);
      expect(writes).toBe(1);
      expect(fake.withdrawn).toHaveLength(1);
      expect(fake.marks).toEqual([]);
      expect(fake.interactions).toEqual([]);
      expect(log.grants).toEqual([]);
    } finally {
      await service.close();
      await fake.close();
    }
  });
});

describe('keys and owners', () => {
  it('each session gets its own key; the agent exiting, a load and a delete revoke and replace it', async () => {
    const { source, log } = fakeBrowser();
    const fake = await browserFake({
      browser: source,
      scenario: () => chatScenario([{ match: '', steps: END }]),
    });
    try {
      const keyOf = (m: Json): string | undefined =>
        envOf(mcpServers(m).find((s) => s.name === BROWSER_SERVER_NAME)!).MLX_BROWSER_KEY;
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const second = await fake.host.createSession({ modelId: MODEL });
      expect(
        fake
          .sent()
          .filter((m) => m.method === 'session/new')
          .map(keyOf),
      ).toEqual(log.issued);
      expect(new Set(log.issued).size).toBe(2);
      await fake.host.restart();
      expect([...log.revoked].sort()).toEqual([...log.issued].sort());
      const turn = fake.host.startTurn(sessionId, 'hi', { modelId: MODEL });
      await turn.done;
      const third = keyOf(fake.sent().find((m) => m.method === 'session/load')!)!;
      expect(log.issued.at(-1)).toBe(third);
      expect(log.revoked).not.toContain(third);
      await fake.host.deleteSession(sessionId, realpathSync(fake.paths.chatWorkspace));
      expect(log.revoked).toContain(third);
      expect(log.tabs).toEqual([sessionId]);
      expect(second.sessionId).not.toBe(sessionId);
    } finally {
      await fake.close();
    }
  });

  describe('Work runs and wakes', () => {
    function runScenario(run: Json): (project: string) => Json {
      return () => {
        const s = readScenario('work-workflow-run');
        const prompts = s.prompts as Json[];
        const steps = prompts[0]!.steps as Json[];
        steps[1] = { workflow: { ...(steps[1]!.workflow as Json), ...run } };
        return { ...s, prompts: [{ ...prompts[0], match: 'p1' }] };
      };
    }

    async function startRun(fake: Fake): Promise<{ sessionId: string; key: string; turn: TurnResult }> {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const turn = fake.host.startTurn(sessionId, 'p1', { modelId: MODEL, cwd: fake.project });
      await cardCount(fake, 1);
      fake.host.answer(sessionId, fake.interactions[0]!.interaction.id, 'allow-once');
      return { sessionId, key: '', turn: await turn.done };
    }

    it('a run that ends, then its wake turn, each end their owner', async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-run-'));
      roots.push(gates);
      const complete = join(gates, 'complete');
      const { source, log } = fakeBrowser();
      const fake = await browserFake({
        mode: 'work',
        permission: { modeOf: () => 'ask', watched: () => true },
        browser: source,
        scenario: runScenario({ ask: false, completeOn: complete }),
      });
      try {
        const { turn } = await startRun(fake);
        const key = log.issued[0]!;
        expect(log.ended).toEqual([{ key, owner: turn.turnId }]);
        writeFileSync(complete, '');
        await until(() => log.ended.some((e) => e.owner === 'run:wf_1'));
        await until(() => fake.turns.some((t) => t.turn?.origin === 'wake'));
        const wakeId = fake.turns.find((t) => t.turn?.origin === 'wake')!.turn!.turnId;
        await until(() => log.ended.some((e) => e.owner === wakeId), 5_000);
        expect(log.ended).toEqual([
          { key, owner: turn.turnId },
          { key, owner: 'run:wf_1' },
          { key, owner: wakeId },
        ]);
      } finally {
        await fake.close();
      }
    }, 20_000);

    it("R11 H-1: Stop of a run ends its browser calls at once, before the agent's answer; its cancel lets MAIN go and keeps the owner", async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-run-'));
      roots.push(gates);
      const { source, log } = fakeBrowser();
      const fake = await browserFake({
        mode: 'work',
        permission: { modeOf: () => 'ask', watched: () => true },
        browser: source,
        scenario: runScenario({ childOn: join(gates, 'child'), wake: false }),
      });
      try {
        const { sessionId } = await startRun(fake);
        const key = log.issued[0]!;
        const before = log.ended.length;
        const stopped = fake.host.stopRun(sessionId, 'wf_1');
        expect(log.cancelled).toEqual([{ key, owner: 'run:wf_1' }]);
        expect(log.ended.slice(before)).toEqual([]);
        expect(await stopped).toBe('stopped');
        await until(() => log.waited.length > 0);
        expect(log.waited).toEqual([{ key, owner: 'run:wf_1' }]);
        expect(log.ended.slice(before)).toEqual([]);
      } finally {
        await fake.close();
      }
    }, 20_000);

    it('RULE H1: a stopped run ends its owner only when the agent turns it interrupted, which it never resumes', async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-run-'));
      roots.push(gates);
      const drain = join(gates, 'drain');
      const { source, log } = fakeBrowser();
      const fake = await browserFake({
        mode: 'work',
        permission: { modeOf: () => 'ask', watched: () => true },
        browser: source,
        scenario: runScenario({
          childOn: join(gates, 'child'),
          wake: false,
          drainOn: drain,
          drainStatus: 'interrupted',
        }),
      });
      try {
        const { sessionId } = await startRun(fake);
        const key = log.issued[0]!;
        const before = log.ended.length;
        expect(await fake.host.stopRun(sessionId, 'wf_1')).toBe('stopped');
        await until(() => log.waited.length > 0);
        expect(log.ended.slice(before)).toEqual([]);
        writeFileSync(drain, '');
        await until(() => log.ended.length > before);
        expect(log.ended.slice(before)).toEqual([{ key, owner: 'run:wf_1' }]);
      } finally {
        await fake.close();
      }
    }, 20_000);

    it('R11 H-1: a rejected or failed Stop of a run ends its browser calls but not its owner', async () => {
      for (const fails of [{ stopRejects: true }, { stopFails: true }]) {
        const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-run-'));
        roots.push(gates);
        const { source, log } = fakeBrowser();
        const fake = await browserFake({
          mode: 'work',
          permission: { modeOf: () => 'ask', watched: () => true },
          browser: source,
          scenario: runScenario({ childOn: join(gates, 'child'), wake: false, ...fails }),
        });
        try {
          const { sessionId } = await startRun(fake);
          const key = log.issued[0]!;
          const before = log.ended.length;
          expect(await fake.host.stopRun(sessionId, 'wf_1')).toBe(fails.stopRejects === true ? 'rejected' : 'failed');
          expect(log.cancelled).toEqual([{ key, owner: 'run:wf_1' }]);
          expect(log.ended.slice(before)).toEqual([]);
        } finally {
          await fake.close();
        }
      }
    }, 40_000);

    /** A real {@link BrowserService} over a MAIN that answers every op with a page; `ops` lists each op and owner. */
    function mainService(gates: string): {
      service: BrowserService;
      ops: string[];
      barStop: (conv: string) => void;
      attach: (fake: Fake) => void;
    } {
      const ops: string[] = [];
      const listeners = new Set<(event: AgentTabEvent) => void>();
      const listed: AgentTabReply = {
        ok: true,
        page: {
          url: `${SITE}/`,
          title: 'Shop',
          loading: false,
          newDocument: false,
          urlChanged: false,
          titleChanged: false,
          target: null,
          picked: null,
          pressed: null,
          stayed: false,
          events: [],
        },
        walk: { doc: '0'.repeat(16), vw: 1000, vh: 800, modal: null, cut: false, sections: [], items: [] },
        read: null,
        image: null,
      };
      const control: BrowserControl = {
        call: (_id, request) => {
          ops.push(`${request.op.kind} ${request.owner}`);
          return answered(listed);
        },
        abort: () => {},
        onEvent: (listener) => {
          listeners.add(listener);
          return () => listeners.delete(listener);
        },
      };
      const service = new BrowserService({ dir: join(gates, 'browser'), control });
      return {
        service,
        ops,
        barStop: (conv) => {
          for (const listener of listeners) listener({ conv, kind: 'stop', gen: 1, owners: [] });
        },
        attach: (fake) =>
          service.attach({
            session: (k) => {
              const found = fake.host.browserSession(k);
              return found === null ? null : { conv: found.conv, images: false };
            },
            allowsOpen: () => true,
            ledgerAdd: () => {},
            holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
            stopped: (k, o) => fake.host.browserStopped(k, o),
            tabClosed: (conv) => fake.host.browserTabClosed(conv),
          }),
      };
    }

    /** A helper call of run `wf_1` the host allowed: its grant is minted as the host would, then it runs. */
    async function lateRunCall(service: BrowserService, key: string): Promise<string | undefined> {
      const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
      service.grant(key, {
        toolCallId: 'late-1',
        tool: 'browser_snapshot',
        sig: callSignature(snap),
        origin: null,
        tab: null,
        seen: null,
        owner: 'run:wf_1',
        helper: true,
      });
      const late = parseBrowserResultText((await askBroker({ endpoint: service.endpoint, key }, snap, 'late-1')).text);
      return late?.kind === 'error' ? late.code : late?.kind;
    }

    function runKey(fake: Fake): string {
      const created = fake.sent().find((m) => m.method === 'session/new')!;
      return envOf(mcpServers(created).find((s) => s.name === BROWSER_SERVER_NAME)!).MLX_BROWSER_KEY!;
    }

    const RUN_SNAPSHOT: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };

    it('R11 H-1: a rejected workflow Stop keeps the browser-bar stop: a later helper call answers stopped and never reaches MAIN', async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-run-'));
      roots.push(gates);
      const { service, ops, barStop, attach } = mainService(gates);
      const fake = await browserFake({
        mode: 'work',
        permission: { modeOf: () => 'ask', watched: () => true },
        browser: service,
        scenario: runScenario({ childOn: join(gates, 'child'), wake: false, stopRejects: true }),
      });
      attach(fake);
      try {
        const { sessionId } = await startRun(fake);
        const key = runKey(fake);
        const job = {
          key,
          mode: 'work' as const,
          conv: sessionId,
          owner: 'run:wf_1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
        };
        await service.run({ ...job, call: RUN_SNAPSHOT }, new AbortController().signal);
        barStop(sessionId);
        expect(await fake.host.stopRun(sessionId, 'wf_1')).toBe('rejected');
        expect(await lateRunCall(service, key)).toBe('stopped');
        expect(ops).toEqual(['snapshot run:wf_1']);
      } finally {
        await fake.close();
        await service.close();
      }
    }, 20_000);

    it('RULE H1: a run that pauses, fails or is cancelled keeps its browser-bar stop: once resumed, a helper call answers stopped and never reaches MAIN', async () => {
      for (const status of ['user_paused', 'failed', 'cancelled']) {
        const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-run-'));
        roots.push(gates);
        const { service, ops, barStop, attach } = mainService(gates);
        const fake = await browserFake({
          mode: 'work',
          permission: { modeOf: () => 'ask', watched: () => true },
          browser: service,
          scenario: runScenario({
            ask: false,
            wake: false,
            status,
            completeOn: join(gates, 'end'),
            resumeOn: join(gates, 'resume'),
          }),
        });
        attach(fake);
        try {
          const { sessionId } = await startRun(fake);
          const key = runKey(fake);
          const job = {
            key,
            mode: 'work' as const,
            conv: sessionId,
            owner: 'run:wf_1',
            origin: null,
            tab: null,
            seen: null,
            gen: 0,
          };
          await service.run({ ...job, call: RUN_SNAPSHOT }, new AbortController().signal);
          barStop(sessionId);
          writeFileSync(join(gates, 'end'), '');
          await until(() => fake.host.runs(sessionId).some((r) => r.status === status));
          writeFileSync(join(gates, 'resume'), '');
          await until(() => fake.host.runs(sessionId).some((r) => r.status === 'active' && r.live));
          expect(await lateRunCall(service, key)).toBe('stopped');
          // MAIN lets the run go while it waits, as it did; nothing of it runs there after the stop.
          expect(ops).toEqual(['snapshot run:wf_1', 'release run:wf_1']);
        } finally {
          await fake.close();
          await service.close();
        }
      }
    }, 60_000);

    it('R12 H-2: a reservation a paused run makes with a grant from before the pause never reaches MAIN, even once it resumes; a fresh call then runs', async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-run-'));
      roots.push(gates);
      const { service, ops, attach } = mainService(gates);
      const fake = await browserFake({
        mode: 'work',
        permission: { modeOf: () => 'ask', watched: () => true },
        browser: service,
        scenario: runScenario({
          ask: false,
          wake: false,
          status: 'user_paused',
          completeOn: join(gates, 'end'),
          resumeOn: join(gates, 'resume'),
        }),
      });
      attach(fake);
      try {
        const { sessionId } = await startRun(fake);
        const key = runKey(fake);
        const target = { endpoint: service.endpoint, key };
        const sig = callSignature(RUN_SNAPSHOT);
        const grant = (toolCallId: string): void => {
          service.grant(key, {
            toolCallId,
            tool: 'browser_snapshot',
            sig,
            origin: null,
            tab: null,
            seen: null,
            owner: 'run:wf_1',
            helper: true,
          });
        };
        const answer = (reply: BrokerReply): string | undefined => {
          const read = parseBrowserResultText(reply.text);
          return read?.kind === 'error' ? read.code : read?.kind;
        };
        grant('before-1');
        grant('before-2');
        writeFileSync(join(gates, 'end'), '');
        await until(() => fake.host.runs(sessionId).some((r) => r.status === 'user_paused'));
        expect(answer(await askBroker(target, RUN_SNAPSHOT, 'before-1'))).toBe('stopped');
        await reserveCall(target, 'b'.repeat(32), 'before-2', RUN_SNAPSHOT);
        writeFileSync(join(gates, 'resume'), '');
        await until(() => fake.host.runs(sessionId).some((r) => r.status === 'active' && r.live));
        expect(answer(await runCall(target, 'b'.repeat(32)))).toBe('stopped');
        expect(ops).toEqual([]);
        grant('after-1');
        expect(answer(await askBroker(target, RUN_SNAPSHOT, 'after-1'))).toBe('page');
        expect(ops).toEqual(['snapshot run:wf_1']);
      } finally {
        await fake.close();
        await service.close();
      }
    }, 20_000);
  });
});

describe('the Chat cap while the user has the tab', () => {
  const CAP = 1_000;

  it('an open browser card holds the cap; after the answer it runs on from the time it had left', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-cap-'));
    roots.push(gates);
    const { source } = fakeBrowser();
    const fake = await browserFake({
      browser: source,
      timings: { chatTurnMaxMs: CAP },
      scenario: () =>
        chatScenario([
          { match: 'go', steps: [call('browser_click', { ref: 'e3' }), { holdOn: join(gates, 'never') }, ...END] },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], shouldAdvanceTime: true });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL });
      await cardCount(fake, 1);
      vi.advanceTimersByTime(CAP * 5);
      expect(fake.host.turnState(sessionId)?.phase).toBe('running');
      fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'allow');
      vi.advanceTimersByTime(CAP);
      const result = await turn.done;
      expect(result.outcome).toBe('turn-timeout');
    } finally {
      vi.useRealTimers();
      await fake.close();
    }
  });

  it('a held call holds the cap, and a compaction that ends meanwhile does not start it again', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-cap-'));
    roots.push(gates);
    const { source, log } = fakeBrowser();
    const fake = await browserFake({
      browser: source,
      timings: { chatTurnMaxMs: CAP },
      scenario: () =>
        chatScenario([
          {
            match: 'go',
            steps: [{ holdOn: join(gates, 'one') }, { compact: { ms: 0 } }, { holdOn: join(gates, 'never') }, ...END],
          },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], shouldAdvanceTime: true });
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL });
      await until(() => fake.host.turnState(sessionId)?.phase === 'running');
      const turnId = fake.host.turnState(sessionId)!.turnId;
      const key = log.issued[0]!;
      fake.host.browserHoldCap(key, 'another-turn', true);
      fake.host.browserHoldCap(key, turnId, true);
      writeFileSync(join(gates, 'one'), '');
      await until(() => fake.compactions.length === 1);
      vi.advanceTimersByTime(CAP * 5);
      expect(fake.host.turnState(sessionId)?.phase).toBe('running');
      fake.host.browserHoldCap(key, turnId, false);
      vi.advanceTimersByTime(CAP);
      expect((await turn.done).outcome).toBe('turn-timeout');
    } finally {
      vi.useRealTimers();
      await fake.close();
    }
  });
});

describe('R9 C-1: a click or type card is good only on the agent tab its ref came from', () => {
  const PAGE = {
    url: `${SITE}/`,
    title: 'Shop',
    loading: false,
    newDocument: false,
    urlChanged: false,
    titleChanged: false,
    target: null,
    picked: null,
    pressed: null,
    stayed: false,
    events: [],
  };
  /** What e1 is on each tab: tab 1 buys, the tab that replaced it deletes the account. */
  const NAMES = ['', 'Buy now', 'Delete account'];
  const CLICK: BrowserCall = { tool: 'browser_click', ref: 'e1' };

  /**
   * MAIN with one live tab at a time. It clicks e1 of the live tab whatever tab a click names: the host is on test.
   * `names`: what e1 is on each tab now; `ops`: each click, type and press it got.
   */
  function tabsMain() {
    const listeners = new Set<(event: AgentTabEvent) => void>();
    const state = {
      live: 1,
      clicks: [] as string[],
      presses: [] as string[],
      names: [...NAMES],
      ops: [] as AgentTabOp[],
    };
    const listed = (tab: number): AgentTabReply => ({
      ok: true,
      page: PAGE,
      walk: {
        doc: tab.toString(16).padStart(16, '0'),
        vw: 1000,
        vh: 800,
        modal: null,
        cut: false,
        sections: [],
        items: [
          {
            t: 'c',
            ref: 1,
            role: 'button',
            name: state.names[tab]!,
            hint: null,
            states: [],
            value: null,
            options: null,
            more: 0,
            pos: 'v',
            sec: 0,
          },
        ],
      },
      read: null,
      image: null,
    });
    const said = (reply: AgentTabReply, tab: number | null): Promise<AgentTabAnswer> =>
      Promise.resolve({ reply, admitted: true, tab });
    const control: BrowserControl = {
      call: (_id, request) => {
        if (request.op.kind === 'release' || request.op.kind === 'end' || request.op.kind === 'close') {
          return said({ ...listed(state.live), walk: null }, null);
        }
        if (request.op.kind === 'click') state.clicks.push(state.names[state.live]!);
        if (request.op.kind === 'press') state.presses.push(state.names[state.live]!);
        if (request.op.kind === 'click' || request.op.kind === 'type' || request.op.kind === 'press') {
          state.ops.push(request.op);
        }
        return said(listed(state.live), state.live);
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    return {
      control,
      state,
      emit: (event: AgentTabEvent) => {
        for (const listener of listeners) listener(event);
      },
    };
  }

  /** A host over the real service of `main`, wired as the Control Panel wires it. */
  async function hostOn(
    main: ReturnType<typeof tabsMain>,
    mode: ChatMode,
    gates: string,
    first: (project: string) => Json = () => call('browser_click', { ref: 'e1' }),
  ) {
    const service = new BrowserService({ dir: join(gates, 'browser'), control: main.control });
    const fake = await browserFake({
      ...(mode === 'work'
        ? { mode: 'work' as const, permission: { modeOf: () => 'ask' as const, watched: () => true } }
        : {}),
      browser: service,
      scenario: (project) => {
        const steps = [first(project), { holdOn: join(gates, 'again') }];
        const all = [...steps, call('browser_click', { ref: 'e1' }), { holdOn: join(gates, 'never') }, ...END];
        return mode === 'work'
          ? scenario('work-always', [{ match: '', steps: all }])
          : chatScenario([{ match: 'go', steps: all }]);
      },
    });
    service.attach({
      session: (k) => {
        const found = fake.host.browserSession(k);
        return found === null ? null : { conv: found.conv, images: false };
      },
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
      stopped: (k, o) => fake.host.browserStopped(k, o),
      tabClosed: (conv) => fake.host.browserTabClosed(conv),
    });
    const cwd = mode === 'work' ? { cwd: fake.project } : {};
    const { sessionId } = await fake.host.createSession({ modelId: MODEL, ...cwd });
    const created = fake.sent().find((m) => m.method === 'session/new')!;
    const key = envOf(mcpServers(created).find((s) => s.name === BROWSER_SERVER_NAME)!).MLX_BROWSER_KEY!;
    /** A call another owner (a run) made, as the service runs it. */
    const ran = async (owner: string, gen: number, made: BrowserCall): Promise<string | null> => {
      const job = { key, mode, conv: sessionId, owner, origin: null, tab: null, seen: null, gen, call: made };
      const parsed = parseBrowserResultText((await service.run(job, new AbortController().signal)).text);
      return parsed === null ? null : parsed.kind === 'error' ? parsed.code : parsed.kind;
    };
    /** The click (or `made`) the agent's `mlx_browser` makes under the tool call id of a card. */
    const clicked = async (toolCallId: string, made: BrowserCall = CLICK): Promise<string | null> => {
      const parsed = parseBrowserResultText(
        (await askBroker({ endpoint: service.endpoint, key }, made, toolCallId)).text,
      );
      return parsed === null ? null : parsed.kind === 'error' ? parsed.code : parsed.kind;
    };
    return { service, fake, sessionId, key, cwd, ran, clicked };
  }

  const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };

  for (const mode of ['chat', 'work'] as const) {
    it(`${mode}: R9 C-1 the tab closes, its last owner ends and a run opens the site again: the open card ends with no grant, click or OK for the site; a fresh list asks anew`, async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
      roots.push(gates);
      const main = tabsMain();
      const { service, fake, sessionId, key, cwd, ran, clicked } = await hostOn(main, mode, gates);
      try {
        expect(await ran('run:r1', 0, snap)).toBe('page');
        fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
        await cardCount(fake, 1);
        const card = browserCard(fake, 0);
        expect(card).toMatchObject({ ask: 'act', action: 'Click "Buy now"' });
        main.state.live = 2;
        main.emit({ conv: sessionId, kind: 'closed', gen: 1, owners: [] });
        service.ownerEnded(key, 'run:r1');
        expect(await ran('run:r2', 1, { tool: 'browser_open', url: `${SITE}/` })).toBe('page');
        try {
          fake.host.answerBrowser(sessionId, card.id, 'allow');
        } catch {
          // The card is gone.
        }
        expect(await clicked(card.toolCallId)).toBe('consent-needed');
        expect(main.state.clicks).toEqual([]);
        expect(fake.closed).toEqual([{ sessionId, id: card.id, reason: 'cancelled' }]);
        await until(() => answers(fake).length > 0);
        expect(answers(fake)).toEqual([denied(BROWSER_TAB_REPLACED_NOTE)]);
        expect(fake.webDenied).toEqual([BROWSER_TAB_REPLACED_NOTE]);

        writeFileSync(join(gates, 'again'), '');
        await cardCount(fake, 2);
        const next = browserCard(fake, 1);
        expect(next).toMatchObject({ ask: 'act', action: 'Click "Delete account"' });
        fake.host.answerBrowser(sessionId, next.id, 'allow');
        expect(await clicked(next.toolCallId)).toBe('page');
        expect(main.state.clicks).toEqual(['Delete account']);
      } finally {
        await fake.close();
        await service.close();
      }
    });
  }

  it('R9 C-1: a card whose tab the host learned was replaced, with no close heard, ends at Allow with no grant, click or OK for the site', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
    roots.push(gates);
    const main = tabsMain();
    const { service, fake, sessionId, cwd, ran, clicked } = await hostOn(main, 'chat', gates);
    try {
      expect(await ran('run:r1', 0, snap)).toBe('page');
      fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
      await cardCount(fake, 1);
      const card = browserCard(fake, 0);
      main.state.live = 2;
      expect(await ran('run:r2', 0, snap)).toBe('page');
      fake.host.answerBrowser(sessionId, card.id, 'allow');
      expect(await clicked(card.toolCallId)).toBe('consent-needed');
      expect(main.state.clicks).toEqual([]);
      expect(fake.closed).toEqual([{ sessionId, id: card.id, reason: 'answered' }]);
      await until(() => answers(fake).length > 0);
      expect(answers(fake)).toEqual([denied(BROWSER_TAB_REPLACED_NOTE)]);

      writeFileSync(join(gates, 'again'), '');
      await cardCount(fake, 2);
      expect(browserCard(fake, 1)).toMatchObject({ ask: 'act', action: 'Click "Delete account"' });
    } finally {
      await fake.close();
      await service.close();
    }
  });

  const PRESS: BrowserCall = { tool: 'browser_press', key: 'Enter' };

  for (const mode of ['chat', 'work'] as const) {
    it(`${mode}: R18 H-1 a press card of an owner that never used the tab: the tab closes and another owner opens the same site again: the card ends with no grant, and no Enter reaches the new tab`, async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
      roots.push(gates);
      const main = tabsMain();
      const { service, fake, sessionId, key, cwd, ran, clicked } = await hostOn(main, mode, gates, () =>
        call('browser_press', { key: 'Enter' }),
      );
      try {
        expect(await ran('run:r1', 0, snap)).toBe('page');
        fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
        await cardCount(fake, 1);
        const card = browserCard(fake, 0);
        expect(card).toMatchObject({ ask: 'act', action: 'Press Enter' });
        main.state.live = 2;
        main.emit({ conv: sessionId, kind: 'closed', gen: 1, owners: ['run:r1'] });
        service.ownerEnded(key, 'run:r1');
        expect(await ran('run:r2', 1, { tool: 'browser_open', url: `${SITE}/` })).toBe('page');
        try {
          fake.host.answerBrowser(sessionId, card.id, 'allow');
        } catch {
          // The card is gone.
        }
        expect(await clicked(card.toolCallId, PRESS)).toBe('consent-needed');
        expect(main.state.presses).toEqual([]);
        expect(fake.closed).toEqual([{ sessionId, id: card.id, reason: 'cancelled' }]);
        await until(() => answers(fake).length > 0);
        expect(answers(fake)).toEqual([denied(BROWSER_TAB_REPLACED_NOTE)]);
      } finally {
        await fake.close();
        await service.close();
      }
    });
  }

  it('R18 H-1: a press card whose tab the host learned was replaced, with no close heard, ends at Allow with no grant or Enter', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
    roots.push(gates);
    const main = tabsMain();
    const { service, fake, sessionId, cwd, ran, clicked } = await hostOn(main, 'work', gates, () =>
      call('browser_press', { key: 'Enter' }),
    );
    try {
      expect(await ran('run:r1', 0, snap)).toBe('page');
      fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
      await cardCount(fake, 1);
      const card = browserCard(fake, 0);
      main.state.live = 2;
      expect(await ran('run:r2', 0, snap)).toBe('page');
      fake.host.answerBrowser(sessionId, card.id, 'allow');
      expect(await clicked(card.toolCallId, PRESS)).toBe('consent-needed');
      expect(main.state.presses).toEqual([]);
      expect(fake.closed).toEqual([{ sessionId, id: card.id, reason: 'answered' }]);
      await until(() => answers(fake).length > 0);
      expect(answers(fake)).toEqual([denied(BROWSER_TAB_REPLACED_NOTE)]);
    } finally {
      await fake.close();
      await service.close();
    }
  });

  /** The ordinary Work card a helper's press opens. */
  function helperCard(fake: Fake): Extract<Interaction, { kind: 'permission' }> {
    const card = fake.interactions[0]?.interaction;
    if (card?.kind !== 'permission') throw new Error(`no permission card, got ${String(card?.kind)}`);
    return card;
  }

  it('RULE H1 sweep: a helper press card: the tab closes and another owner opens the same site again: the card ends with the tab note, and no Enter reaches the new tab', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
    roots.push(gates);
    const main = tabsMain();
    const { service, fake, sessionId, key, cwd, ran, clicked } = await hostOn(main, 'work', gates, (project) =>
      helperCall('browser_press', { key: 'Enter' }, project),
    );
    try {
      expect(await ran('run:r1', 0, snap)).toBe('page');
      fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
      await cardCount(fake, 1);
      const card = helperCard(fake);
      main.state.live = 2;
      main.emit({ conv: sessionId, kind: 'closed', gen: 1, owners: ['run:r1'] });
      service.ownerEnded(key, 'run:r1');
      expect(await ran('run:r2', 1, { tool: 'browser_open', url: `${SITE}/` })).toBe('page');
      try {
        fake.host.answer(sessionId, card.id, 'allow-once');
      } catch {
        // The card is gone.
      }
      expect(await clicked(card.toolCallId, PRESS)).toBe('consent-needed');
      expect(main.state.presses).toEqual([]);
      expect(fake.closed).toEqual([{ sessionId, id: card.id, reason: 'cancelled' }]);
      await until(() => answers(fake).length > 0);
      expect(answers(fake)).toEqual([denied(BROWSER_TAB_REPLACED_NOTE)]);
    } finally {
      await fake.close();
      await service.close();
    }
  });

  for (const how of ['answer', 'move to Bypass'] as const) {
    it(`RULE H1 sweep: a helper press card whose tab the host learned was replaced, with no close heard: ${how} ends it with the tab note, no grant or Enter`, async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
      roots.push(gates);
      const main = tabsMain();
      const { service, fake, sessionId, cwd, ran, clicked } = await hostOn(main, 'work', gates, (project) =>
        helperCall('browser_press', { key: 'Enter' }, project),
      );
      try {
        expect(await ran('run:r1', 0, snap)).toBe('page');
        fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
        await cardCount(fake, 1);
        const card = helperCard(fake);
        main.state.live = 2;
        expect(await ran('run:r2', 0, snap)).toBe('page');
        if (how === 'answer') fake.host.answer(sessionId, card.id, 'allow-once');
        else expect(fake.host.allowOpen(sessionId, card.id)).toBe(false);
        await until(() => answers(fake).length > 0);
        expect(await clicked(card.toolCallId, PRESS)).toBe('consent-needed');
        expect(main.state.presses).toEqual([]);
        expect(fake.closed).toEqual([{ sessionId, id: card.id, reason: how === 'answer' ? 'answered' : 'cancelled' }]);
        expect(answers(fake)).toEqual([denied(BROWSER_TAB_REPLACED_NOTE)]);
      } finally {
        await fake.close();
        await service.close();
      }
    });
  }

  /** The grants the host mints on `service`, as it mints them. */
  function grantsOf(service: BrowserService): BrowserGrant[] {
    const grants: BrowserGrant[] = [];
    const grant = service.grant.bind(service);
    service.grant = (key, made) => {
      grants.push(made);
      return grant(key, made);
    };
    return grants;
  }

  it('S-1: a card shows Click "Resolve" and a newer list renames that ref "Reopen" before Allow: the click carries the role and name the card showed; a later click with no card carries the newest list\'s', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
    roots.push(gates);
    const main = tabsMain();
    main.state.names[1] = 'Resolve';
    const { service, fake, sessionId, cwd, ran, clicked } = await hostOn(main, 'chat', gates);
    const grants = grantsOf(service);
    try {
      expect(await ran('run:r1', 0, snap)).toBe('page');
      fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
      await cardCount(fake, 1);
      const card = browserCard(fake, 0);
      expect(card).toMatchObject({ ask: 'act', action: 'Click "Resolve"' });
      main.state.names[1] = 'Reopen';
      expect(await ran('run:r2', 0, snap)).toBe('page');
      fake.host.answerBrowser(sessionId, card.id, 'allow');
      expect(await clicked(card.toolCallId)).toBe('page');
      expect(main.state.ops).toEqual([
        { kind: 'click', ref: 1, origin: SITE, tab: 1, seen: { role: 'button', name: 'Resolve' } },
      ]);

      writeFileSync(join(gates, 'again'), '');
      await until(() => grants.length === 2);
      expect(await clicked(grants[1]!.toolCallId)).toBe('page');
      expect(main.state.ops.at(-1)).toEqual({
        kind: 'click',
        ref: 1,
        origin: SITE,
        tab: 1,
        seen: { role: 'button', name: 'Reopen' },
      });
    } finally {
      await fake.close();
      await service.close();
    }
  });

  it('S-1: a click or type of a ref no list showed carries no identity', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
    roots.push(gates);
    const main = tabsMain();
    const { service, fake, sessionId, cwd, ran, clicked } = await hostOn(main, 'chat', gates, () =>
      call('browser_type', { ref: 'e9', text: 'hi' }),
    );
    const grants = grantsOf(service);
    try {
      expect(await ran('run:r1', 0, snap)).toBe('page');
      fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
      await cardCount(fake, 1);
      const card = browserCard(fake, 0);
      fake.host.answerBrowser(sessionId, card.id, 'allow');
      expect(await clicked(card.toolCallId, { tool: 'browser_type', ref: 'e9', text: 'hi', press: null })).toBe('page');
      expect(main.state.ops).toEqual([
        { kind: 'type', ref: 9, text: 'hi', press: null, origin: SITE, tab: 1, seen: null },
      ]);
      expect(grants.map((g) => g.seen)).toEqual([null]);
    } finally {
      await fake.close();
      await service.close();
    }
  });

  it('R21 S-1: a find list that leaves a renamed ref out does not rename it: the card shows and grants the name a list last showed, and so does a later click with no card', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
    roots.push(gates);
    const main = tabsMain();
    main.state.names[1] = 'Resolve';
    const { service, fake, sessionId, cwd, ran, clicked } = await hostOn(main, 'chat', gates);
    const grants = grantsOf(service);
    const find: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: 'Assignee' };
    try {
      expect(await ran('run:r1', 0, snap)).toBe('page');
      main.state.names[1] = 'Reopen';
      expect(await ran('run:r2', 0, find)).toBe('page');
      fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
      await cardCount(fake, 1);
      const card = browserCard(fake, 0);
      expect(card).toMatchObject({ ask: 'act', action: 'Click "Resolve"' });
      fake.host.answerBrowser(sessionId, card.id, 'allow');
      // The click's own list shows e1 as MAIN has it now: "Reopen".
      expect(await clicked(card.toolCallId)).toBe('page');
      main.state.names[1] = 'Close';
      expect(await ran('run:r3', 0, find)).toBe('page');
      writeFileSync(join(gates, 'again'), '');
      await until(() => grants.length === 2);
      expect(await clicked(grants[1]!.toolCallId)).toBe('page');
      expect(main.state.ops).toEqual([
        { kind: 'click', ref: 1, origin: SITE, tab: 1, seen: { role: 'button', name: 'Resolve' } },
        { kind: 'click', ref: 1, origin: SITE, tab: 1, seen: { role: 'button', name: 'Reopen' } },
      ]);
    } finally {
      await fake.close();
      await service.close();
    }
  });

  it('R21 S-1: a click of the ref a shown covered reason names carries the role and name the reason showed', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-tab-'));
    roots.push(gates);
    const main = tabsMain();
    const { service, fake, sessionId, key, cwd, ran, clicked } = await hostOn(main, 'chat', gates, () =>
      call('browser_click', { ref: 'e9' }),
    );
    const reason = coveredReason(9, 'clickable', 'Cookies');
    const call0 = main.control.call.bind(main.control);
    main.control.call = (id, request) =>
      request.op.kind === 'click' && request.op.ref === 1
        ? Promise.resolve({
            reply: {
              ok: false,
              code: 'not-clickable',
              reason,
              page: PAGE,
              walk: { doc: '0000000000000001', vw: 1000, vh: 800, modal: null, cut: false, sections: [], items: [] },
            },
            admitted: true,
            tab: 1,
          })
        : call0(id, request);
    try {
      expect(await ran('run:r1', 0, snap)).toBe('page');
      const job = { key, mode: 'chat' as const, conv: sessionId, owner: 'run:r1', origin: SITE, tab: 1, gen: 0 };
      const covered = await service.run(
        { ...job, seen: { role: 'button', name: 'Buy now' }, call: CLICK },
        new AbortController().signal,
      );
      expect(parseBrowserResultText(covered.text)).toMatchObject({ code: 'not-clickable', reason });
      fake.host.startTurn(sessionId, 'go', { modelId: MODEL, ...cwd });
      await cardCount(fake, 1);
      const card = browserCard(fake, 0);
      expect(card).toMatchObject({ ask: 'act', action: 'Click "Cookies"' });
      fake.host.answerBrowser(sessionId, card.id, 'allow');
      expect(await clicked(card.toolCallId, { tool: 'browser_click', ref: 'e9' })).toBe('page');
      expect(main.state.ops).toEqual([
        { kind: 'click', ref: 9, origin: SITE, tab: 1, seen: { role: 'clickable', name: 'Cookies' } },
      ]);
    } finally {
      await fake.close();
      await service.close();
    }
  });
});

describe('a screenshot result as the agent keeps it', () => {
  it('R10 H-2: a reload learns the address of a screenshot kept by use_tool or a direct call, as the live call did', async () => {
    const page = {
      url: 'https://shop.example/cart?step=2',
      title: 'Cart',
      loading: false,
      newDocument: false,
      urlChanged: false,
      titleChanged: false,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const jpeg = Buffer.alloc(30_000, 0x46).toString('base64');
    const main: BrowserControl = {
      call: () => answered({ ok: true, page, walk: null, read: null, image: { data: jpeg, width: 1280, height: 800 } }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const shot = await service.run(
        {
          key: log.issued[0]!,
          mode: 'chat',
          conv: sessionId,
          owner: 't1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
          call: { tool: 'browser_screenshot' },
        },
        new AbortController().signal,
      );
      expect(shot.image?.data).toBe(jpeg);
      const live = fake.host.ledger(sessionId)!;
      expect(live.members()).toEqual([page.url]);
      const line = (n: number, update: Json): string =>
        JSON.stringify({ timestamp: 1_700_000_000 + n, method: 'session/update', params: { sessionId, update } });
      // `call_result.rs` joins the text and the image data URI with a newline; `use_tool` swaps the URI for a stand-in.
      const kept = (name: string, text: string): TranscriptEntry[] =>
        parseUpdates(
          `${[
            line(0, {
              sessionUpdate: 'tool_call',
              toolCallId: 'c1',
              title: name,
              status: 'pending',
              rawInput: { tool_name: 'mlx_browser__browser_screenshot', tool_input: {} },
              _meta: { 'x.ai/tool': { name } },
            }),
            line(1, {
              sessionUpdate: 'tool_call_update',
              toolCallId: 'c1',
              status: 'completed',
              rawOutput: {
                type: 'MCP',
                tool_name: 'browser_screenshot',
                server_name: 'mlx_browser',
                output: { OkayOutput: text },
              },
            }),
          ].join('\n')}\n`,
        ).transcript;
      const shapes = {
        use_tool: kept('use_tool', `${shot.text}\n[image content will be provided separately]`),
        direct: kept('mlx_browser__browser_screenshot', `${shot.text}\ndata:image/jpeg;base64,${jpeg}`),
      };
      for (const [shape, entries] of Object.entries(shapes)) {
        expect(entries).toMatchObject([{ kind: 'tool', output: shot.text }]);
        const reloaded = `reloaded-shot-${shape}`;
        await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries }).done;
        expect(fake.host.ledger(reloaded)!.members()).toEqual(live.members());
        fake.host.rebuildLedger(reloaded, entries);
        expect(fake.host.ledger(reloaded)!.allowsBrowserOpen(page.url)).toBe(true);
      }
    } finally {
      await service.close();
      await fake.close();
    }
  });
});

describe('read links in the address ledger', () => {
  it('R10 H-3: a read learns each link exactly as shown, live and on reload: paths, queries and fragments ending in ) ! . , ?', async () => {
    const LINKS = [
      'https://docs.example/next?q=ready!',
      'https://docs.example/v1.',
      'https://docs.example/a,b,',
      'https://docs.example/faq#why?',
      'https://en.wikipedia.org/wiki/Mercury_(planet)',
      'https://docs.example/q?x=(1)',
    ];
    const ALTERED = [
      'https://docs.example/next?q=ready',
      'https://docs.example/next?q=ready!)',
      'https://docs.example/v1',
      'https://docs.example/a,b',
      'https://docs.example/q?x=(1',
    ];
    const PROSE = 'https://docs.example/plain';
    const page = {
      url: 'https://docs.example/start',
      title: 'Start',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const items = LINKS.flatMap((href, i): ReadStep[] => [
      { t: 'open', tag: 'li' },
      ...link(href, `Link ${String(i)}`),
      { t: 'close', tag: 'li' },
    ]);
    const read: AgentTabRead = {
      steps: [
        ...para('Docs for the next release. '.repeat(10)),
        { t: 'open', tag: 'ul' },
        ...items,
        { t: 'close', tag: 'ul' },
        ...para(`Also see ${PROSE}.`),
      ],
      cut: false,
    };
    const main: BrowserControl = {
      call: () =>
        answered({
          ok: true,
          page,
          walk: null,
          read,
          image: null,
        }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const read = await service.run(
        {
          key: log.issued[0]!,
          mode: 'chat',
          conv: sessionId,
          owner: 't1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
          call: { tool: 'browser_read', offset: 0, find: null },
        },
        new AbortController().signal,
      );
      for (const link of LINKS) {
        expect(read.text).toContain(link.includes('(') || link.includes(')') ? `](<${link}>)` : `](${link})`);
      }
      const tool: TranscriptEntry = {
        kind: 'tool',
        ts: 2,
        id: 'c1',
        name: 'mlx_browser__browser_read',
        title: 'browser_read',
        status: 'completed',
        output: read.text,
      };
      const reloaded = 'reloaded-links';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries: [tool] }).done;
      for (const ledger of [fake.host.ledger(sessionId)!, fake.host.ledger(reloaded)!]) {
        for (const link of [...LINKS, PROSE]) expect(ledger.allowsBrowserOpen(link)).toBe(true);
        for (const altered of ALTERED) expect(ledger.allowsBrowserOpen(altered)).toBe(false);
      }
      expect(fake.host.ledger(reloaded)!.members().sort()).toEqual(fake.host.ledger(sessionId)!.members().sort());
    } finally {
      await service.close();
      await fake.close();
    }
  });

  it('R11 H-2: a link with an unmatched ( or ) in its path or query authorizes exactly its address, live and on reload', async () => {
    const LINKS = [
      'https://docs.example/export?name=Q4).csv',
      'https://docs.example/p)q/r',
      'https://docs.example/a(b/c',
      'https://docs.example/s?x=(1',
      'https://docs.example/z?n=1)',
    ];
    const ALTERED = [
      'https://docs.example/export?name=Q4',
      'https://docs.example/p',
      'https://docs.example/z?n=1',
      'https://docs.example/a(b/c?x=(1',
    ];
    const page = {
      url: 'https://docs.example/start',
      title: 'Start',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const items = LINKS.flatMap((href, i): ReadStep[] => [
      { t: 'open', tag: 'li' },
      ...link(href, `Link ${String(i)}`),
      { t: 'close', tag: 'li' },
    ]);
    const read: AgentTabRead = {
      steps: [
        ...para('Docs for the next release. '.repeat(10)),
        { t: 'open', tag: 'ul' },
        ...items,
        { t: 'close', tag: 'ul' },
      ],
      cut: false,
    };
    const main: BrowserControl = {
      call: () =>
        answered({
          ok: true,
          page,
          walk: null,
          read,
          image: null,
        }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const read = await service.run(
        {
          key: log.issued[0]!,
          mode: 'chat',
          conv: sessionId,
          owner: 't1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
          call: { tool: 'browser_read', offset: 0, find: null },
        },
        new AbortController().signal,
      );
      const tool: TranscriptEntry = {
        kind: 'tool',
        ts: 2,
        id: 'c1',
        name: 'mlx_browser__browser_read',
        title: 'browser_read',
        status: 'completed',
        output: read.text,
      };
      const reloaded = 'reloaded-unmatched';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries: [tool] }).done;
      for (const ledger of [fake.host.ledger(sessionId)!, fake.host.ledger(reloaded)!]) {
        for (const link of LINKS) expect(ledger.allowsBrowserOpen(link)).toBe(true);
        for (const altered of ALTERED) expect(ledger.allowsBrowserOpen(altered)).toBe(false);
      }
      expect(fake.host.ledger(reloaded)!.members().sort()).toEqual(fake.host.ledger(sessionId)!.members().sort());
    } finally {
      await service.close();
      await fake.close();
    }
  });

  it('R14 H-2: a plain URL holding ]( is learned whole, never the address after ]( or the part before it, live and on reload', async () => {
    const WHOLE = 'https://docs.example/view?note=](https://mirror.example/guide)';
    const page = {
      url: 'https://docs.example/start',
      title: 'Start',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const read: AgentTabRead = {
      steps: [...para('Docs for the next release. '.repeat(10)), ...para(`Mirror note: ${WHOLE} end`)],
      cut: false,
    };
    const main: BrowserControl = {
      call: () =>
        answered({
          ok: true,
          page,
          walk: null,
          read,
          image: null,
        }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const read = await service.run(
        {
          key: log.issued[0]!,
          mode: 'chat',
          conv: sessionId,
          owner: 't1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
          call: { tool: 'browser_read', offset: 0, find: null },
        },
        new AbortController().signal,
      );
      expect(read.text).toContain(`Mirror note: ${WHOLE} end`);
      const tool: TranscriptEntry = {
        kind: 'tool',
        ts: 2,
        id: 'c1',
        name: 'mlx_browser__browser_read',
        title: 'browser_read',
        status: 'completed',
        output: read.text,
      };
      const reloaded = 'reloaded-plain-bracket';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries: [tool] }).done;
      for (const ledger of [fake.host.ledger(sessionId)!, fake.host.ledger(reloaded)!]) {
        expect(ledger.allowsBrowserOpen(WHOLE)).toBe(true);
        expect(ledger.allowsBrowserOpen('https://mirror.example/guide')).toBe(false);
        expect(ledger.allowsBrowserOpen('https://docs.example/view?note=')).toBe(false);
      }
      expect(fake.host.ledger(reloaded)!.members().sort()).toEqual(fake.host.ledger(sessionId)!.members().sort());
    } finally {
      await service.close();
      await fake.close();
    }
  });

  it('R19 A-1: a link whose label holds ] authorizes exactly its destination, live and on reload', async () => {
    const DEST = 'https://docs.example/release!';
    const { text, live, replayed } = await readLiveAndReloaded(
      { steps: [...para('Docs for the next release. '.repeat(10)), ...para(link(DEST, 'Release ]'))], cut: false },
      'reloaded-label-bracket',
    );
    for (const ledger of [live, replayed]) {
      expect(ledger.members().sort()).toEqual([DEST, READ_PAGE.url].sort());
      expect(ledger.allowsBrowserOpen(DEST)).toBe(true);
    }
    expect(text).toContain(`[Release \\]](${DEST})`);
  });
});

const READ_PAGE = {
  url: 'https://docs.example/start',
  title: 'Start',
  loading: false,
  newDocument: true,
  urlChanged: true,
  titleChanged: true,
  target: null,
  picked: null,
  pressed: null,
  stayed: false,
  events: [],
};

/** A read of `read` on {@link READ_PAGE}: its result text, the live ledger, and the ledger a reload of it builds. */
async function readLiveAndReloaded(
  read: AgentTabRead,
  reloaded: string,
): Promise<{ text: string; live: AddressLedger; replayed: AddressLedger }> {
  const main: BrowserControl = {
    call: () => answered({ ok: true, page: READ_PAGE, walk: null, read, image: null }),
    abort: () => {},
    onEvent: () => () => {},
  };
  const { source, log } = fakeBrowser();
  const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
  const service = new BrowserService({ dir: '/nowhere', control: main });
  service.attach({
    session: () => null,
    allowsOpen: () => true,
    ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
    holdCap: () => {},
  });
  try {
    const { sessionId } = await fake.host.createSession({ modelId: MODEL });
    const result = await service.run(
      {
        key: log.issued[0]!,
        mode: 'chat',
        conv: sessionId,
        owner: 't1',
        origin: null,
        tab: null,
        seen: null,
        gen: 0,
        call: { tool: 'browser_read', offset: 0, find: null },
      },
      new AbortController().signal,
    );
    const tool: TranscriptEntry = {
      kind: 'tool',
      ts: 2,
      id: 'c1',
      name: 'mlx_browser__browser_read',
      title: 'browser_read',
      status: 'completed',
      output: result.text,
    };
    await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries: [tool] }).done;
    return { text: result.text, live: fake.host.ledger(sessionId)!, replayed: fake.host.ledger(reloaded)! };
  } finally {
    await service.close();
    await fake.close();
  }
}

describe('a read result as the agent keeps it', () => {
  it('R10 sweep H2: a read whose text holds data URIs, kept by use_tool with its stand-ins, parses and reloads its links as live', async () => {
    const A = 'https://shop.example/a';
    const B = 'https://shop.example/b';
    const png = `data:image/png;base64,${'A'.repeat(2_000)}`;
    const pdf = `data:application/pdf;base64,${'B'.repeat(100)}`;
    const page = {
      url: 'https://shop.example/files',
      title: 'Files',
      loading: false,
      newDocument: true,
      urlChanged: true,
      titleChanged: true,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    const text = `See ${A} now. Logo ${png} and file ${pdf} here.\n\nThen ${B} end.`;
    const main: BrowserControl = {
      call: () =>
        answered({
          ok: true,
          page,
          walk: null,
          read: paragraphs(text),
          image: null,
        }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const { source, log } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    const service = new BrowserService({ dir: '/nowhere', control: main });
    service.attach({
      session: () => null,
      allowsOpen: () => true,
      ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
      holdCap: () => {},
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const read = await service.run(
        {
          key: log.issued[0]!,
          mode: 'chat',
          conv: sessionId,
          owner: 't1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
          call: { tool: 'browser_read', offset: 0, find: null },
        },
        new AbortController().signal,
      );
      const live = fake.host.ledger(sessionId)!;
      expect(live.has(A) && live.has(B)).toBe(true);
      // `base64_images.rs`: an image data URI (payload of 1,024 or more) and every PDF one become stand-ins.
      const stored = read.text
        .replace(png, '[image content will be provided separately]')
        .replace(pdf, '[PDF attachment removed — 0 KB]');
      expect(stored).not.toBe(read.text);
      const line = (n: number, update: Json): string =>
        JSON.stringify({ timestamp: 1_700_000_000 + n, method: 'session/update', params: { sessionId, update } });
      const entries = parseUpdates(
        `${[
          line(0, {
            sessionUpdate: 'tool_call',
            toolCallId: 'c1',
            title: 'use_tool',
            status: 'pending',
            rawInput: { tool_name: 'mlx_browser__browser_read', tool_input: {} },
            _meta: { 'x.ai/tool': { name: 'use_tool' } },
          }),
          line(1, {
            sessionUpdate: 'tool_call_update',
            toolCallId: 'c1',
            status: 'completed',
            rawOutput: {
              type: 'MCP',
              tool_name: 'browser_read',
              server_name: 'mlx_browser',
              output: { OkayOutput: stored },
            },
          }),
        ].join('\n')}\n`,
      ).transcript;
      expect(entries).toMatchObject([{ kind: 'tool', output: stored }]);
      expect(parseBrowserResultText(stored)?.kind).toBe('text');
      const reloaded = 'reloaded-stand-ins';
      await fake.host.startTurn(reloaded, 'go on', { modelId: MODEL, entries }).done;
      expect(fake.host.ledger(reloaded)!.members().sort()).toEqual(live.members().sort());
    } finally {
      await service.close();
      await fake.close();
    }
  });
});

describe('a browser result another server wrote', () => {
  it('R11 Q-a: a reload learns the addresses of a use_tool result only when the app mlx_browser server wrote it', async () => {
    const LINK = 'https://docs.example/next';
    const PAGE = 'https://docs.example/start';
    const text = formatReadText({
      url: PAGE,
      title: 'Start',
      part: { kind: 'chars', start: 0, end: 30, total: 30, cut: false },
      body: `See [next](${LINK}) now.`,
    });
    expect(parseBrowserResultText(text)?.kind).toBe('text');
    const { source } = fakeBrowser();
    const fake = await browserFake({ browser: source, scenario: () => chatScenario([{ match: '', steps: END }]) });
    try {
      const kept = (sessionId: string, name: string, server: string): TranscriptEntry[] => {
        const line = (n: number, update: Json): string =>
          JSON.stringify({ timestamp: 1_700_000_000 + n, method: 'session/update', params: { sessionId, update } });
        return parseUpdates(
          `${[
            line(0, {
              sessionUpdate: 'tool_call',
              toolCallId: 'c1',
              title: name,
              status: 'pending',
              rawInput: { tool_name: `${server}__browser_read`, tool_input: {} },
              _meta: { 'x.ai/tool': { name } },
            }),
            line(1, {
              sessionUpdate: 'tool_call_update',
              toolCallId: 'c1',
              status: 'completed',
              rawOutput: { type: 'MCP', tool_name: 'browser_read', server_name: server, output: { OkayOutput: text } },
            }),
          ].join('\n')}\n`,
        ).transcript;
      };
      const learned = async (sessionId: string, entries: TranscriptEntry[]): Promise<string[]> => {
        expect(entries).toMatchObject([{ kind: 'tool', output: text }]);
        await fake.host.startTurn(sessionId, 'go on', { modelId: MODEL, entries }).done;
        const ledger = fake.host.ledger(sessionId)!;
        fake.host.rebuildLedger(sessionId, entries);
        expect(fake.host.ledger(sessionId)!.members()).toEqual(ledger.members());
        return ledger.members().sort();
      };
      expect(await learned('other-server', kept('other-server', 'use_tool', 'notes'))).toEqual([]);
      expect(await learned('app-server', kept('app-server', 'use_tool', BROWSER_SERVER_NAME))).toEqual([LINK, PAGE]);
      expect(
        await learned('direct', kept('direct', `${BROWSER_SERVER_NAME}__browser_read`, BROWSER_SERVER_NAME)),
      ).toEqual([LINK, PAGE]);
    } finally {
      await fake.close();
    }
  });
});

describe('R25 P-1: the screenshot check of a session start', () => {
  it('R25 P-1: a size read of another model that never answers holds no Chat or Work start and no cold load; an image model still gets screenshots', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-images-'));
    roots.push(gates);
    const control: BrowserControl = {
      call: () => answered({ ok: false, code: 'timeout', reason: null, page: null, walk: null }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const browser = new BrowserService({ dir: join(gates, 'browser'), control });
    const other = endpointModel('qwen3.5-9b', '/models/qwen3.5-9b');
    const fake = fakeService('chat-basic', {
      browser,
      createBudgetMs: 3_000,
      endpointModels: [{ ...endpointModel(MODEL, `/models/${MODEL}`), images: true }, other],
      modelSize: (path) => (path === other.path ? new Promise<number | null>(() => {}) : Promise.resolve(1024)),
      mutate: (s) => {
        (s.session as Json).mcpServers = 2;
        s.work = {
          session: { agentName: 'grok-build-plan', toolDefinitionsCount: 20, skills: 1, mcpServers: 1 },
          prompts: [{ match: '', steps: END }],
        };
      },
    });
    const project = join(fake.root, 'project');
    mkdirSync(project, { recursive: true });
    const images = (method: string): string[] =>
      fake
        .sent()
        .filter((m) => m.method === method)
        .map((m) => envOf(mcpServers(m).find((server) => server.name === BROWSER_SERVER_NAME)!).MLX_BROWSER_IMAGES!);
    try {
      const chat = await fake.service.create({ mode: 'chat', text: 'hello', modelId: MODEL });
      const work = await fake.service.create({ mode: 'work', text: 'hello', modelId: MODEL, cwd: project });
      expect(images('session/new')).toEqual(['1', '1']);
      // The broker's check of each screenshot reads the answer the start read, though no state was ever read.
      const hooks = (browser as unknown as { hooks: BrowserHooks }).hooks;
      const keys = fake
        .sent()
        .filter((m) => m.method === 'session/new')
        .map((m) => envOf(mcpServers(m).find((server) => server.name === BROWSER_SERVER_NAME)!).MLX_BROWSER_KEY!);
      expect(keys.map((key) => hooks.session(key)?.images)).toEqual([true, true]);
      const id = chat.conversation.id;
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      await until(() => !fake.service.busyConversations().includes(work.conversation.id), 5_000);
      await fake.service.close();
      const cold = fake.restart();
      await cold.prompt(id, 'again');
      await until(() => images('session/load').length === 1, 3_000);
      expect(images('session/load')).toEqual(['1']);
    } finally {
      await fake.close();
      await browser.close();
    }
  }, 30_000);

  it('R25 P-1: the check answers as the state does, the heartbeat before the endpoint; past a heartbeat that never answers, the last state answers, and a model it did not list gets no screenshots', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-images-'));
    roots.push(gates);
    const control: BrowserControl = {
      call: () => answered({ ok: false, code: 'timeout', reason: null, page: null, walk: null }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const browser = new BrowserService({ dir: join(gates, 'browser'), control });
    let snapshot: Promise<RuntimeLive> = Promise.resolve(
      live({
        processes: [
          liveProcess({
            pid: process.pid,
            models: [
              liveModel(MODEL, { images: false } as object),
              liveModel('qwen3.5-9b', { images: true } as object),
            ],
          }),
        ],
      }) as unknown as RuntimeLive,
    );
    const fake = fakeService('chat-basic', {
      browser,
      endpointModels: [
        { ...endpointModel(MODEL, `/models/${MODEL}`), images: true },
        endpointModel('qwen3.5-9b', '/models/qwen3.5-9b'),
      ],
      live: { subscribe: () => () => {}, readNow: () => snapshot },
      mutate: (s) => {
        (s.session as Json).mcpServers = 2;
        ((s.initialize as Json).models as Json[]).push({ modelId: 'qwen3.5-27b', totalContextTokens: 32768 });
      },
    });
    const images = (): string[] =>
      fake
        .sent()
        .filter((m) => m.method === 'session/new')
        .map((m) => envOf(mcpServers(m).find((server) => server.name === BROWSER_SERVER_NAME)!).MLX_BROWSER_IMAGES!);
    try {
      const state = await fake.service.state();
      expect(state.models.map((m) => [m.id, m.images])).toEqual([
        [MODEL, false],
        ['qwen3.5-9b', true],
      ]);
      await fake.service.create({ mode: 'chat', text: 'hello', modelId: MODEL });
      await fake.service.create({ mode: 'chat', text: 'hello', modelId: 'qwen3.5-9b' });
      expect(images()).toEqual(['0', '1']);
      snapshot = new Promise<RuntimeLive>(() => {});
      const later = { ...endpointModel('qwen3.5-27b', '/models/qwen3.5-27b'), images: true };
      fake.endpoint.current = { ...fake.endpoint.current!, models: [...fake.endpoint.current!.models, later] };
      await fake.service.create({ mode: 'chat', text: 'hello', modelId: 'qwen3.5-9b' });
      await fake.service.create({ mode: 'chat', text: 'hello', modelId: later.name });
      expect(images()).toEqual(['0', '1', '1', '0']);
    } finally {
      await fake.close();
      await browser.close();
    }
  }, 30_000);
});

describe('R29 I-2: a session-start read older than a state read', () => {
  it('R29 I-2: a start read held on a heartbeat from before a vision load answers the newer read that kept screenshots', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-images-'));
    roots.push(gates);
    const control: BrowserControl = {
      call: () => answered({ ok: false, code: 'timeout', reason: null, page: null, walk: null }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const browser = new BrowserService({ dir: join(gates, 'browser'), control });
    const before = live({ processes: [liveProcess({ pid: process.pid, models: [] })] }) as unknown as RuntimeLive;
    const loaded = live({
      processes: [liveProcess({ pid: process.pid, models: [liveModel(MODEL, { images: true } as object)] })],
    }) as unknown as RuntimeLive;
    let release = (): void => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    let holding = true;
    let heldReads = 0;
    const fake = fakeService('chat-basic', {
      browser,
      endpointModels: [endpointModel(MODEL, `/models/${MODEL}`)],
      modelSize: () => Promise.resolve(1024),
      live: {
        subscribe: () => () => {},
        readNow: () => {
          if (!holding) return Promise.resolve(loaded);
          heldReads++;
          return held.then(() => before);
        },
      },
      mutate: (s) => {
        (s.session as Json).mcpServers = 2;
      },
    });
    try {
      const created = fake.service.create({ mode: 'chat', text: 'hello', modelId: MODEL });
      await until(() => heldReads === 1, 3_000);
      holding = false;
      const state = await fake.service.state();
      expect(state.models.find((m) => m.id === MODEL)?.images).toBe(true);
      release();
      await created;
      expect(heldReads).toBe(1);
      const start = fake.sent().find((m) => m.method === 'session/new')!;
      const env = envOf(mcpServers(start).find((server) => server.name === BROWSER_SERVER_NAME)!);
      const names = new BrowserTools(readBrowserConfig(env)).definitions().map((d) => (d as { name: string }).name);
      expect(names).toContain('browser_screenshot');
    } finally {
      await fake.close();
      await browser.close();
    }
  }, 30_000);
});

describe('R29 K-3: a read of a server on this machine', () => {
  for (const mode of ['work', 'chat'] as const) {
    it(`R29 K-3: a ${mode} read of a dev server on localhost ${mode === 'work' ? 'writes' : 'does not write'} the address of its relative Settings link, and the replay learns as live did`, async () => {
      const SETTINGS = 'http://localhost:3000/settings';
      const page = {
        url: 'http://localhost:3000/',
        title: 'Dev',
        loading: false,
        newDocument: true,
        urlChanged: true,
        titleChanged: true,
        target: null,
        picked: null,
        pressed: null,
        stayed: false,
        events: [],
      };
      const main: BrowserControl = {
        call: () =>
          answered({
            ok: true,
            page,
            walk: null,
            // MAIN reads the href the page resolved: `<a href="/settings">` on http://localhost:3000/.
            read: {
              steps: para('Open ', link(SETTINGS, 'Settings'), ' or ', link('http://192.168.1.5/admin', 'Router')),
              cut: false,
            },
            image: null,
          }),
        abort: () => {},
        onEvent: () => () => {},
      };
      const { source, log } = fakeBrowser();
      const fake = await browserFake({
        mode,
        browser: source,
        scenario: () =>
          mode === 'work'
            ? scenario('work-always', [{ match: '', steps: END }])
            : chatScenario([{ match: '', steps: END }]),
      });
      const service = new BrowserService({ dir: '/nowhere', control: main });
      service.attach({
        session: () => null,
        allowsOpen: () => true,
        ledgerAdd: (key, add) => fake.host.browserLedgerAdd(key, add),
        holdCap: () => {},
      });
      try {
        const { sessionId } = await fake.host.createSession(
          mode === 'work' ? { modelId: MODEL, cwd: fake.project } : { modelId: MODEL },
        );
        const read = await service.run(
          {
            key: log.issued[0]!,
            mode,
            conv: sessionId,
            owner: 't1',
            origin: null,
            tab: null,
            seen: null,
            gen: 0,
            call: { tool: 'browser_read', offset: 0, find: null },
          },
          new AbortController().signal,
        );
        const result = parseBrowserResultText(read.text);
        expect(result?.kind === 'text' ? result.body : null).toBe(
          mode === 'work' ? `Open [Settings](${SETTINGS}) or Router` : 'Open Settings or Router',
        );
        const live = fake.host.ledger(sessionId)!;
        expect(live.has(SETTINGS)).toBe(mode === 'work');
        const liveMembers = live.members().sort();
        const entries: TranscriptEntry[] = [
          { kind: 'user', ts: 1, text: 'check the settings page', promptIndex: 0 },
          {
            kind: 'tool',
            ts: 2,
            id: 'c1',
            name: 'mlx_browser__browser_read',
            title: 'mlx_browser__browser_read',
            status: 'completed',
            output: read.text,
            truncated: false,
          },
        ];
        fake.host.rebuildLedger(sessionId, entries);
        expect(fake.host.ledger(sessionId)!.members().sort()).toEqual(liveMembers);
        expect(fake.host.ledger(sessionId)!.has(SETTINGS)).toBe(mode === 'work');
      } finally {
        await service.close();
        await fake.close();
      }
    });
  }
});

describe('R26 I-1: a state read older than the screenshot check', () => {
  for (const hold of ['size', 'heartbeat'] as const) {
    it(`R26 I-1: a state read held on a ${hold} read that ends after an engine restart and a new vision session keeps its screenshots`, async () => {
      const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-images-'));
      roots.push(gates);
      const go = join(gates, 'go');
      const owners: string[] = [];
      const control: BrowserControl = {
        call: (_id, request) => {
          owners.push(request.owner);
          return answered({
            ok: true,
            page: {
              url: `${SITE}/`,
              title: 'Shop',
              loading: false,
              newDocument: false,
              urlChanged: false,
              titleChanged: false,
              target: null,
              picked: null,
              pressed: null,
              stayed: false,
              events: [],
            },
            walk: null,
            read: null,
            image: { data: 'AAECAw==', width: 1280, height: 720 },
          });
        },
        abort: () => {},
        onEvent: () => () => {},
      };
      const browser = new BrowserService({ dir: join(gates, 'browser'), control });
      const grants: BrowserGrant[] = [];
      const grant = browser.grant.bind(browser);
      browser.grant = (key, g) => {
        grants.push(g);
        return grant(key, g);
      };
      const old = endpointModel('qwen3.5-9b', '/models/qwen3.5-9b');
      const quiet = live({ processes: [] }) as unknown as RuntimeLive;
      let release = (): void => {};
      let entered = false;
      const held = new Promise<void>((resolve) => {
        release = resolve;
      });
      let holding = false;
      const take = <T>(value: T): Promise<T> => {
        if (!holding) return Promise.resolve(value);
        holding = false;
        entered = true;
        return held.then(() => value);
      };
      const fake = fakeService('chat-basic', {
        browser,
        endpointModels: [old],
        modelSize: () => (hold === 'size' ? take<number | null>(1024) : Promise.resolve(1024)),
        live: {
          subscribe: () => () => {},
          readNow: () => (hold === 'heartbeat' ? take(quiet) : Promise.resolve(quiet)),
        },
        mutate: (s) => {
          (s.session as Json).mcpServers = 2;
          s.prompts = [{ match: '', steps: [call('browser_screenshot', {}), { holdOn: go }, ...END] }];
        },
      });
      try {
        holding = true;
        const stale = fake.service.state();
        await until(() => entered, 3_000);
        const vision = { ...endpointModel(MODEL, `/models/${MODEL}`), images: true };
        fake.endpoint.current = { ...fake.endpoint.current!, pid: process.pid + 1, models: [old, vision] };
        const { conversation } = await fake.service.create({ mode: 'chat', text: 'look', modelId: MODEL });
        const created = fake.sent().find((m) => m.method === 'session/new')!;
        const env = envOf(mcpServers(created).find((s) => s.name === BROWSER_SERVER_NAME)!);
        expect(env.MLX_BROWSER_IMAGES).toBe('1');
        await until(() => grants.length === 1, 5_000);
        release();
        expect((await stale).models.map((m) => m.id)).toEqual(['qwen3.5-9b']);
        const reply = parseBrowserResultText(
          (
            await askBroker(
              { endpoint: browser.endpoint, key: env.MLX_BROWSER_KEY! },
              { tool: 'browser_screenshot' },
              grants[0]!.toolCallId,
            )
          ).text,
        );
        expect(reply === null ? null : reply.kind === 'error' ? reply.code : reply.kind).toBe('shot');
        expect(owners).toHaveLength(1);
        writeFileSync(go, '');
        await until(() => !fake.service.busyConversations().includes(conversation.id), 5_000);
      } finally {
        await fake.close();
        await browser.close();
      }
    }, 30_000);
  }
});
