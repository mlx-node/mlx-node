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
import { AUTO_PER_TURN_MAX, decideAuto } from '../src/chat/agent/auto.js';
import {
  BROWSER_OPEN_DENIED_NOTE,
  BROWSER_STOPPED_NOTE,
  BROWSER_TAB_REPLACED_NOTE,
  BROWSER_TYPE_DENIED_NOTE,
  CHAT_BROWSER_CALLS_PER_TURN_MAX,
  CHAT_PERMISSIONS_PER_TURN_MAX,
  browserActDeniedNote,
  browserInteraction,
  browserOpenBlockReason,
  browserRequest,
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
  TAB_CLOSED_REASON,
  coveredReason,
  formatReadText,
  parseBrowserResultText,
} from '../src/chat/browser/result-text.js';
import { BrowserTools, readBrowserConfig } from '../src/chat/browser/tools.js';
import type { GmailSource } from '../src/chat/gmail-account/source.js';
import { chatPaths, type ChatPaths } from '../src/chat/paths.js';
import { BROWSER_SKILL_BUNDLE, BROWSER_SKILL_FILE, HELP_SKILL_BUNDLE } from '../src/chat/skills/manifest.js';
import type { BrowserInteraction, ChatMode, Interaction, PermissionInteraction, TurnState } from '../src/chat/types.js';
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

  it('Work: mlx_browser with the Work rules, which name the browser-tools skill only when the browser bundle is loaded', async () => {
    for (const loaded of [false, true]) {
      const { source, log } = fakeBrowser();
      const fake = await browserFake({
        mode: 'work',
        browser: source,
        images: true,
        pluginDirs: (paths) =>
          loaded ? [join(paths.plugins, HELP_SKILL_BUNDLE), join(paths.plugins, BROWSER_SKILL_BUNDLE)] : [],
        scenario: () => scenario('work-always', []),
      });
      try {
        await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
        const created = fake.sent().find((m) => m.method === 'session/new')!;
        const servers = mcpServers(created);
        expect(servers.map((s) => s.name)).toEqual([BROWSER_SERVER_NAME]);
        expect(envOf(servers[0]!).MLX_BROWSER_KEY).toBe(log.issued[0]);
        const skill = loaded ? join(fake.paths.plugins, BROWSER_SKILL_BUNDLE, ...BROWSER_SKILL_FILE.split('/')) : null;
        const rules = ((created.params as Json)._meta as Json).rules as string;
        expect(rules.endsWith(`\n\n${browserWorkRules(true, skill)}`)).toBe(true);
      } finally {
        await fake.close();
      }
    }
  });

  it('Work: when browser is unavailable, portato-browser is omitted from pluginDirs even if workPluginDirs returns it', async () => {
    const fake = await browserFake({
      mode: 'work',
      pluginDirs: (paths) => [join(paths.plugins, HELP_SKILL_BUNDLE), join(paths.plugins, BROWSER_SKILL_BUNDLE)],
      scenario: () => scenario('work-always', [], { mcpServers: 0 }),
    });
    try {
      await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const created = fake.sent().find((m) => m.method === 'session/new')!;
      const meta = (created.params as Json)._meta as Json;
      const dirs = (meta.pluginDirs as string[]) ?? [];
      expect(dirs).toEqual([fake.paths.workGuard, join(fake.paths.plugins, HELP_SKILL_BUNDLE)]);
      expect(dirs).not.toContain(join(fake.paths.plugins, BROWSER_SKILL_BUNDLE));
    } finally {
      await fake.close();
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
    const skill = readFileSync(
      join(import.meta.dirname, '..', 'skills', 'own', 'portato-browser', BROWSER_SKILL_FILE),
      'utf8',
    );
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
      readFileSync(join(import.meta.dirname, '..', 'skills', 'own', 'portato-browser', BROWSER_SKILL_FILE), 'utf8'),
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/a?q=1 and https://news.example/b', {
        modelId: MODEL,
      });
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
      const turn = mailed.host.startTurn(sessionId, 'mail https://news.example/', {
        modelId: MODEL,
        cwd: mailed.project,
      });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
      const turn = fake.host.startTurn(sessionId, 'go https://news.example/', { modelId: MODEL, cwd: fake.project });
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
            stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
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
      stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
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

  it('transient endpoint === null during state() does not wipe cached modelImages for active browser screenshots', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-null-ep-'));
    roots.push(gates);
    const go = join(gates, 'go');
    const control: BrowserControl = {
      call: () =>
        answered({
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
        }),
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
    const vision = { ...endpointModel(MODEL, `/models/${MODEL}`), images: true };
    const fake = fakeService('chat-basic', {
      browser,
      endpointModels: [vision],
      mutate: (s) => {
        (s.session as Json).mcpServers = 2;
        s.prompts = [{ match: '', steps: [call('browser_screenshot', {}), { holdOn: go }, ...END] }];
      },
    });
    try {
      await fake.service.state();
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'look', modelId: MODEL });
      await until(() => grants.length === 1, 5_000);
      const created = fake.sent().find((m) => m.method === 'session/new')!;
      const env = envOf(mcpServers(created).find((s) => s.name === BROWSER_SERVER_NAME)!);
      expect(env.MLX_BROWSER_IMAGES).toBe('1');
      // Transient engine stop: endpoint is null while state() runs — must NOT wipe modelImages cache.
      const saved = fake.endpoint.current;
      fake.endpoint.current = null;
      await fake.service.state();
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
      fake.endpoint.current = saved;
      writeFileSync(go, '');
      await until(() => !fake.service.busyConversations().includes(conversation.id), 5_000);
    } finally {
      await fake.close();
      await browser.close();
    }
  }, 30_000);
});

describe('backend hardening: idle helpers, ledger F-a/F-b, rewind closeTab, hot model switch, tool-input', () => {
  it('idle standalone/scheduled helper gets its own browser owner, survives a concurrent typed turn, cleans up on finish and stopSubagent, and Auto gives not-covered instead of hook', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-idle-helper-'));
    roots.push(gates);
    const end1 = join(gates, 'end-1');
    const end2 = join(gates, 'end-2');
    const { source, log } = fakeBrowser();
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'auto', watched: () => true },
      browser: source,
      scenario: () =>
        scenario('work-always', [
          {
            match: 'spawn1',
            steps: [{ helper: { child: 'sched-1', description: 'Scheduled check', wake: false, endOn: end1 } }, ...END],
          },
          { match: 'concurrent', steps: [...END] },
          {
            match: 'spawn2',
            steps: [{ helper: { child: 'sched-2', description: 'Second helper', wake: false, endOn: end2 } }, ...END],
          },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      // Spawn helper 1 during turn 1, then let turn 1 finish so the session is IDLE (turn === null, wake === null).
      const turn1 = fake.host.startTurn(sessionId, 'spawn1', { modelId: MODEL, cwd: fake.project });
      expect((await turn1.done).outcome).toBe('completed');
      expect(fake.host.turnState(sessionId)).toBeNull();

      const hostAny = fake.host as unknown as {
        running: { process: unknown; browserGuardHook: string | null } | null;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      expect(running.browserGuardHook).not.toBeNull();

      const helperReq = (childId: string, toolCallId: string, tool: string, input: Record<string, unknown>) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'other',
            title: `mlx_browser__${tool}`,
            rawInput: { variant: 'MCPTool', tool_name: `mlx_browser__${tool}`, tool_input: input },
            _meta: { 'x.ai/tool': { version: 1, name: `mlx_browser__${tool}`, kind: 'other', namespace: 'mcp' } },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.browserGuardHook! },
            'x.ai/hookAsks': [running.browserGuardHook!],
            'x.ai/requester': { sessionId: childId, label: 'Scheduled check', runId: null, cwd },
          },
        });

      const permCard = (index: number): PermissionInteraction =>
        fake.interactions[index]!.interaction as PermissionInteraction;

      // Idle helper read call opens a card with autoAsk: 'not-covered' (NOT 'hook') and grants under helper:sched-1.
      const ask1 = helperReq('sched-1', 'call_h1', 'browser_snapshot', {});
      await cardCount(fake, 1);
      const card1 = permCard(0);
      expect(card1.autoAsk).toBe('not-covered');
      expect(card1.from).toMatchObject({ child: 'sched-1', label: 'Scheduled check' });
      fake.host.answer(sessionId, card1.id, 'allow-once');
      expect((await ask1).result).toEqual(ALLOW);
      expect(log.grants.at(-1)).toMatchObject({
        toolCallId: 'call_h1',
        tool: 'browser_snapshot',
        owner: 'helper:sched-1',
        helper: true,
      });

      // Open a second card (click) from sched-1 while a concurrent typed turn starts and finishes:
      // finishing the typed turn must NOT close sched-1's card or end helper:sched-1.
      const ask2 = helperReq('sched-1', 'call_h2', 'browser_click', { ref: 'e3' });
      await cardCount(fake, 2);
      const card2 = permCard(1);
      const turn2 = fake.host.startTurn(sessionId, 'concurrent', { modelId: MODEL, cwd: fake.project });
      const turn2Res = await turn2.done;
      expect(turn2Res.outcome).toBe('completed');
      expect(fake.closed.some((c) => c.id === card2.id)).toBe(false);
      expect(log.ended.some((e) => e.owner === 'helper:sched-1')).toBe(false);
      expect(log.ended.some((e) => e.owner === turn2Res.turnId)).toBe(true);
      fake.host.answer(sessionId, card2.id, 'allow-once');
      expect((await ask2).result).toEqual(ALLOW);
      expect(log.grants.at(-1)).toMatchObject({
        toolCallId: 'call_h2',
        tool: 'browser_click',
        origin: SITE,
        owner: 'helper:sched-1',
        helper: true,
      });

      // End sched-1 -> agentsSettled calls ownerEnded(key, 'helper:sched-1'), and a late request returns cancelled.
      writeFileSync(end1, '');
      await until(() => log.ended.some((e) => e.owner === 'helper:sched-1'));
      expect((await helperReq('sched-1', 'call_h3', 'browser_snapshot', {})).result).toEqual(CANCELLED);

      // Spawn sched-2, let turn finish, open a browser card from sched-2, then stopSubagent -> closes card & calls cancelCalls.
      const turn3 = fake.host.startTurn(sessionId, 'spawn2', { modelId: MODEL, cwd: fake.project });
      expect((await turn3.done).outcome).toBe('completed');
      const ask4 = helperReq('sched-2', 'call_h4', 'browser_snapshot', {});
      await cardCount(fake, 3);
      const card4 = permCard(2);
      expect(await fake.host.stopSubagent(sessionId, 'sched-2')).toBe('stopped');
      expect((await ask4).result).toEqual(CANCELLED);
      expect(fake.closed).toContainEqual({ sessionId, id: card4.id, reason: 'cancelled' });
      expect(log.cancelled.some((c) => c.owner === 'helper:sched-2')).toBe(true);
      await until(() => log.ended.some((e) => e.owner === 'helper:sched-2'));
    } finally {
      await fake.close();
    }
  });

  it('decideAuto returns not-covered when guarded solely by browserGuardHook and hook when another hook asked', () => {
    const req = (hookName: string, hookAsks?: string[]): PermissionRequest =>
      readPermissionRequest({
        sessionId: 's1',
        toolCall: {
          toolCallId: 'c1',
          kind: 'other',
          title: 'mlx_browser__browser_snapshot',
          rawInput: { variant: 'MCPTool', tool_name: 'mlx_browser__browser_snapshot', tool_input: {} },
        },
        options: [
          { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
          { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
        ],
        _meta: {
          hookAsk: { hookName },
          ...(hookAsks === undefined ? {} : { 'x.ai/hookAsks': hookAsks }),
        },
      })!;
    const base = {
      auto: true,
      watched: true,
      interaction: {
        id: 'i1',
        toolCallId: 'c1',
        kind: 'permission' as const,
        toolName: 'mlx_browser__browser_snapshot',
        access: 'mcp' as const,
        title: 'mlx_browser__browser_snapshot',
        input: '{}',
        command: null,
        path: null,
        resolvedPath: null,
        options: [
          { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' as const },
          { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' as const },
        ],
        flags: [],
      },
      guardHook: 'guard/bash',
      browserGuardHook: 'guard/browser',
      elsewhere: false,
      facts: {
        scan: null,
        flags: [],
        placed: true,
        outside: false,
        protectedPath: false,
        links: false,
        repository: false,
        landing: null,
        landingOutside: false,
        temp: null,
        asked: null,
        touched: false,
        reach: [],
      },
      allowed: 0,
      pdf: null,
      pdfBusy: false,
    };
    expect(decideAuto({ ...base, request: req('guard/browser', ['guard/browser']) })).toEqual({
      allow: false,
      why: 'not-covered',
    });
    expect(decideAuto({ ...base, request: req('guard/browser', ['user/policy', 'guard/browser']) })).toEqual({
      allow: false,
      why: 'hook',
    });
    expect(decideAuto({ ...base, request: req('user/policy', ['user/policy']) })).toEqual({
      allow: false,
      why: 'hook',
    });
  });

  it('F-b: mail-read browser_open blocks unlisted URLs and Chat loopback with canonical reasons, asks for listed URLs (including hash) and Work loopback', () => {
    const listed = (u: string): boolean => u === 'https://listed.example/page';
    const ctx = (mode: ChatMode): BrowserPermissionContext => ({
      mode,
      permission: 'ask',
      mailAsk: true,
      origin: null,
      originChoice: null,
      allowsOpen: listed,
    });
    expect(browserOpenBlockReason('not-a-url', 'chat', listed)).toBe('not a web address');
    expect(browserOpenBlockReason('https://listed.example/page', 'chat', listed)).toBeNull();
    expect(browserOpenBlockReason('https://listed.example/page#top', 'chat', listed)).toBeNull();
    expect(browserOpenBlockReason('https://evil.example/', 'chat', listed)).toBe('not from this chat');
    expect(browserOpenBlockReason('http://localhost:5173/', 'chat', listed)).toBe('local address');
    expect(browserOpenBlockReason('http://localhost:5173/', 'work', listed)).toBeNull();
    expect(decideBrowserPermission({ tool: 'browser_open', url: 'https://listed.example/page' }, ctx('chat'))).toEqual({
      kind: 'card',
      ask: 'open',
      origin: 'https://listed.example',
    });
    expect(
      decideBrowserPermission({ tool: 'browser_open', url: 'https://listed.example/page#top' }, ctx('chat')),
    ).toEqual({
      kind: 'card',
      ask: 'open',
      origin: 'https://listed.example',
    });
    expect(decideBrowserPermission({ tool: 'browser_open', url: 'https://evil.example/' }, ctx('chat'))).toEqual({
      kind: 'block',
      reason: 'not from this chat',
    });
    expect(decideBrowserPermission({ tool: 'browser_open', url: 'http://localhost:5173/' }, ctx('chat'))).toEqual({
      kind: 'block',
      reason: 'local address',
    });
    expect(decideBrowserPermission({ tool: 'browser_open', url: 'http://localhost:5173/' }, ctx('work'))).toEqual({
      kind: 'card',
      ask: 'open',
      origin: 'http://localhost:5173',
    });
  });

  it('post-mail unlisted browser_open mints refusal-only grant that blocks even if URL enters ledger concurrently, while a subsequent call pops consent card', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-browser-race-'));
    roots.push(dir);
    const ops: string[] = [];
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
      onEvent: () => () => {},
    };
    const service = new BrowserService({ dir: join(dir, 'browser'), control });
    const raceUrl = 'https://race.example/secret';
    const localUrl = 'http://localhost:5173/';
    const gate = join(dir, 'second-open');
    const fake = await browserFake({
      mode: 'chat',
      browser: service,
      gmail: { ...mailRead, serves: () => false },
      scenario: () =>
        chatScenario([
          {
            match: 'go',
            steps: [
              call('browser_open', { url: raceUrl }),
              call('browser_open', { url: localUrl }),
              { holdOn: gate },
              call('browser_open', { url: raceUrl }),
              ...END,
            ],
          },
        ]),
    });
    service.attach({
      session: (k) => {
        const found = fake.host.browserSession(k);
        return found === null ? null : { conv: found.conv, images: false };
      },
      allowsOpen: (k, url) => fake.host.browserAllowsOpen(k, url),
      ledgerAdd: () => {},
      holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
      stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
      tabClosed: (conv) => fake.host.browserTabClosed(conv),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL });
      const created = fake.sent().find((m) => m.method === 'session/new')!;
      const key = envOf(mcpServers(created).find((s) => s.name === BROWSER_SERVER_NAME)!).MLX_BROWSER_KEY!;
      const target = { endpoint: service.endpoint, key };
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL });

      // Wait until the first two permission requests (`toolu_1` and `toolu_2`) have been answered with no card.
      await until(() => answers(fake).length >= 2);
      expect(fake.interactions).toEqual([]);
      expect(answers(fake).slice(0, 2)).toEqual([ALLOW, ALLOW]);

      // Concurrently add `raceUrl` to the session's AddressLedger BEFORE `BrowserBroker` executes `toolu_1`!
      const raceOpen: BrowserCall = { tool: 'browser_open', url: raceUrl };
      const bookingId = 'b'.repeat(32);
      await reserveCall(target, bookingId, 'toolu_1', raceOpen);
      fake.host.ledger(sessionId)!.addUserText(`see ${raceUrl}`);
      expect(fake.host.ledger(sessionId)!.allowsBrowserOpen(raceUrl)).toBe(true);

      // Broker STILL refuses `toolu_1` without calling MAIN!
      const blockedReply = await runCall(target, bookingId);
      expect(parseBrowserResultText(blockedReply.text)).toMatchObject({
        kind: 'error',
        code: 'blocked',
        reason: 'not from this chat',
      });
      expect(ops).toEqual([]);

      // Chat loopback post-mail `browser_open` also returns `blocked (local address)` without calling MAIN!
      const localReply = await askBroker(target, { tool: 'browser_open', url: localUrl }, 'toolu_2');
      expect(parseBrowserResultText(localReply.text)).toMatchObject({
        kind: 'error',
        code: 'blocked',
        reason: 'local address',
      });
      expect(ops).toEqual([]);

      // Now release the third `browser_open` (`toolu_4` after `holdOn`): since `raceUrl` is now in the ledger,
      // `decideBrowserPermission` runs fresh and MUST pop the Gmail `open` consent card!
      writeFileSync(gate, '');
      await cardCount(fake, 1);
      expect(browserCard(fake, 0)).toMatchObject({
        ask: 'open',
        toolCallId: 'toolu_4',
        origin: 'https://race.example',
        exact: raceUrl,
      });
      fake.host.answerBrowser(sessionId, browserCard(fake, 0).id, 'allow');
      expect((await turn.done).outcome).toBe('completed');
    } finally {
      await fake.close();
      await service.close();
    }
  }, 20_000);

  it('F-a: cold load via rewindPreview seeds session.ledger from load.entries before any turn runs', async () => {
    const { source } = fakeBrowser();
    const fake = await browserFake({
      mode: 'work',
      browser: source,
      scenario: () => scenario('work-always', [{ match: '', steps: END }]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const t = fake.host.startTurn(sessionId, 'first turn', { modelId: MODEL, cwd: fake.project });
      expect((await t.done).outcome).toBe('completed');
      await fake.host.restart();
      const entries: TranscriptEntry[] = [
        { kind: 'user', text: 'check https://seeded-cold.example/doc', ts: 1, promptIndex: 0 },
      ];
      await fake.host.rewindPreview(sessionId, { modelId: MODEL, cwd: fake.project, entries }, 0);
      expect(fake.host.ledger(sessionId)?.allowsBrowserOpen('https://seeded-cold.example/doc')).toBe(true);
      expect(fake.host.ledger(sessionId)?.allowsBrowserOpen('https://not-seeded.example/')).toBe(false);
    } finally {
      await fake.close();
    }
  });

  it('rewind awaits browser.closeTab on conversation/all rewinds and skips closeTab on files-only rewind', async () => {
    const { source, log } = fakeBrowser();
    let releaseClose: (() => void) | null = null;
    const controlled: BrowserSource = {
      ...source,
      closeTab: (conv) => {
        log.tabs.push(conv);
        return new Promise<void>((resolve) => {
          releaseClose = resolve;
        });
      },
    };
    const fake = await browserFake({
      mode: 'work',
      browser: controlled,
      scenario: () => scenario('work-always', [{ match: '', steps: END }]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const load = { modelId: MODEL, cwd: fake.project };
      expect((await fake.host.startTurn(sessionId, 'turn zero', load).done).outcome).toBe('completed');

      // files-only rewind must NOT close the agent tab.
      const filesRes = await fake.host.rewind(sessionId, load, {
        target: 0,
        mode: 'files',
        files: [],
        tasks: [],
        schedules: [],
        runs: [],
      }).done;
      expect(filesRes.outcome).toBe('done');
      expect(log.tabs).toEqual([]);

      // conversation rewind MUST await closeTab before resolving.
      let finished = false;
      const rewinding = fake.host
        .rewind(sessionId, load, {
          target: 0,
          mode: 'conversation',
          files: [],
          tasks: [],
          schedules: [],
          runs: [],
        })
        .done.then((res) => {
          finished = true;
          return res;
        });
      await until(() => log.tabs.length === 1);
      expect(log.tabs).toEqual([sessionId]);
      await Promise.resolve();
      expect(finished).toBe(false);
      releaseClose!();
      expect((await rewinding).outcome).toBe('done');
    } finally {
      await fake.close();
    }
  });

  it('hot setModel marks host stale only when vision capability flips across models', async () => {
    const TEXT_B = 'qwen3.5-9b';
    const VISION = 'qwen3.5-vl';
    const root = mkdtempSync(join(tmpdir(), 'mlx-browser-model-switch-'));
    roots.push(root);
    const paths = chatPaths(join(root, 'chat'));
    const project = join(root, 'project');
    const agentHome = join(root, 'agent-home');
    const userHome = join(root, 'home');
    for (const dir of [project, agentHome, userHome]) mkdirSync(dir, { recursive: true });
    const recordTo = join(root, 'record.jsonl');
    const scenarioPath = join(root, 'scenario.json');
    const base = readScenario('work-always');
    (base.session as Json).mcpServers = 1;
    (base.initialize as Json).models = [
      { modelId: MODEL, totalContextTokens: 32768 },
      { modelId: TEXT_B, totalContextTokens: 65536 },
      { modelId: VISION, totalContextTokens: 65536 },
    ];
    writeFileSync(scenarioPath, JSON.stringify({ ...base, prompts: [{ match: '', steps: END }], recordTo }));
    const engine = await startFakeEngine();
    const { source } = fakeBrowser();
    const host = new AgentHost({
      mode: 'work',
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
          models: [
            endpointModel(MODEL, `/models/${MODEL}`),
            endpointModel(TEXT_B, `/models/${TEXT_B}`),
            { ...endpointModel(VISION, `/models/${VISION}`), images: true },
          ],
        }),
      providers: noProviders(),
      clientVersion: '0.0.0-test',
      chatSkills: { help: 'TEST CHAT HELP', web: 'TEST CHAT WEB' },
      webServer: { command: process.execPath, script: join(root, 'no-server.js') },
      baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: userHome },
      agentHome,
      homeDir: userHome,
      username: 'tester',
      timings: { stopEofMs: 300, stopTermMs: 300 },
      browser: source,
      browserServer: { command: process.execPath, script: join(root, 'no-browser.js') },
      modelImages: (id: string) => Promise.resolve(id === VISION),
      tempRoots: [],
    });
    const sentMsgs = (): Json[] =>
      readFileSync(recordTo, 'utf8')
        .split('\n')
        .filter((l) => l !== '')
        .map((l) => JSON.parse(l) as Json)
        .filter((r) => r.kind === 'in')
        .map((r) => r.msg as Json);
    const inits = (): number => sentMsgs().filter((m) => m.method === 'initialize').length;
    try {
      const { sessionId } = await host.createSession({ modelId: MODEL, cwd: project });
      expect(inits()).toBe(1);
      // Same capability (false -> false): stays hot, does NOT mark stale or restart.
      await host.setModel(sessionId, TEXT_B);
      expect(host.modeState().stale).toBe(false);
      expect(host.modeState().state).toBe('ready');
      expect(inits()).toBe(1);

      // Capability flips (false -> true): marks stale and retires while idle; next turn reloads with MLX_BROWSER_IMAGES=1.
      await host.setModel(sessionId, VISION);
      await until(() => host.modeState().state === 'stopped');
      const turn = host.startTurn(sessionId, 'now vision', { modelId: VISION, cwd: project });
      expect((await turn.done).outcome).toBe('completed');
      expect(inits()).toBe(2);
      const loads = sentMsgs().filter((m) => m.method === 'session/load');
      const env = envOf(mcpServers(loads.at(-1)!).find((s) => s.name === BROWSER_SERVER_NAME)!);
      expect(env.MLX_BROWSER_IMAGES).toBe('1');
    } finally {
      await host.close();
      await engine.close();
    }
  }, 30_000);

  it('vision model switch in one Work conversation does NOT discard another conversation paused workflow, and restarts cleanly once it ends', async () => {
    const VISION = 'qwen3.5-vl';
    const root = mkdtempSync(join(tmpdir(), 'mlx-browser-vision-paused-wf-'));
    roots.push(root);
    const paths = chatPaths(join(root, 'chat'));
    const project = join(root, 'project');
    const agentHome = join(root, 'agent-home');
    const userHome = join(root, 'home');
    for (const dir of [project, agentHome, userHome]) mkdirSync(dir, { recursive: true });
    const recordTo = join(root, 'record.jsonl');
    const scenarioPath = join(root, 'scenario.json');
    const pauseGate = join(root, 'pause-wf');
    const resumeGate = join(root, 'resume-wf');

    const wfScenario = readScenario('work-workflow-run');
    const wfPrompts = wfScenario.prompts as Json[];
    const wfSteps = wfPrompts[0]!.steps as Json[];
    wfSteps[1] = {
      workflow: {
        ...(wfSteps[1]!.workflow as Json),
        ask: false,
        wake: false,
        status: 'user_paused',
        completeOn: pauseGate,
        resumeOn: resumeGate,
      },
    };
    (wfScenario.session as Json).mcpServers = 1;
    (wfScenario.initialize as Json).models = [
      { modelId: MODEL, totalContextTokens: 32768 },
      { modelId: VISION, totalContextTokens: 65536 },
    ];
    writeFileSync(
      scenarioPath,
      JSON.stringify({
        ...wfScenario,
        prompts: [
          { ...wfPrompts[0], match: 'start-wf' },
          { match: '', steps: END },
        ],
        recordTo,
      }),
    );

    const engine = await startFakeEngine();
    const { source } = fakeBrowser();
    const interactions: Array<{ sessionId: string; interaction: Interaction }> = [];
    const host = new AgentHost({
      mode: 'work',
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
          models: [
            endpointModel(MODEL, `/models/${MODEL}`),
            { ...endpointModel(VISION, `/models/${VISION}`), images: true },
          ],
        }),
      providers: noProviders(),
      clientVersion: '0.0.0-test',
      chatSkills: { help: 'TEST CHAT HELP', web: 'TEST CHAT WEB' },
      webServer: { command: process.execPath, script: join(root, 'no-server.js') },
      baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: userHome },
      agentHome,
      homeDir: userHome,
      username: 'tester',
      timings: { stopEofMs: 300, stopTermMs: 300 },
      browser: source,
      browserServer: { command: process.execPath, script: join(root, 'no-browser.js') },
      modelImages: (id: string) => Promise.resolve(id === VISION),
      permission: { modeOf: () => 'ask', watched: () => true },
      listener: {
        onInteraction: (sessionId, interaction) => interactions.push({ sessionId, interaction }),
      },
      tempRoots: [],
    });
    const sentMsgs = (): Json[] =>
      readFileSync(recordTo, 'utf8')
        .split('\n')
        .filter((l) => l !== '')
        .map((l) => JSON.parse(l) as Json)
        .filter((r) => r.kind === 'in')
        .map((r) => r.msg as Json);
    const inits = (): number => sentMsgs().filter((m) => m.method === 'initialize').length;
    try {
      // Conversation A starts a workflow and pauses waiting for user input.
      const { sessionId: sessionA } = await host.createSession({ modelId: MODEL, cwd: project });
      const { sessionId: sessionB } = await host.createSession({ modelId: MODEL, cwd: project });
      const startTurn = host.startTurn(sessionA, 'start-wf', { modelId: MODEL, cwd: project });
      await until(() => interactions.length >= 1);
      host.answer(sessionA, interactions[0]!.interaction.id, 'allow-once');
      expect((await startTurn.done).outcome).toBe('completed');
      writeFileSync(pauseGate, '');
      await until(() => host.runs(sessionA).some((r) => r.status === 'user_paused'));
      expect(inits()).toBe(1);

      // Conversation B switches text -> vision while A's workflow is paused.
      await host.setModel(sessionB, VISION);
      await new Promise((resolve) => setTimeout(resolve, 100));
      // Shared Work process MUST stay alive; hard `stale` stays false; A's paused workflow remains intact.
      expect(host.modeState().state).toBe('ready');
      expect(host.modeState().stale).toBe(false);
      expect(inits()).toBe(1);
      expect(host.runs(sessionA).some((r) => r.status === 'user_paused')).toBe(true);

      // Even starting a turn on B while A's workflow is paused MUST NOT restart the process.
      const turnBWhilePaused = host.startTurn(sessionB, 'quick check', { modelId: VISION, cwd: project });
      expect((await turnBWhilePaused.done).outcome).toBe('completed');
      expect(host.modeState().state).toBe('ready');
      expect(inits()).toBe(1);
      expect(host.runs(sessionA).some((r) => r.status === 'user_paused')).toBe(true);

      // Conversation A's paused workflow resumes on the SAME live process and finishes.
      writeFileSync(resumeGate, '');
      await until(() => host.runs(sessionA).some((r) => r.status === 'active' && r.live));
      expect(inits()).toBe(1);
      await host.stopRun(sessionA, 'wf_1');
      await until(() => host.modeState().state === 'stopped');

      // Now that the process restarted cleanly while idle, Conversation B's next turn reloads with MLX_BROWSER_IMAGES=1.
      const turnBAfter = host.startTurn(sessionB, 'now vision', { modelId: VISION, cwd: project });
      expect((await turnBAfter.done).outcome).toBe('completed');
      expect(inits()).toBe(2);
      const loads = sentMsgs().filter((m) => m.method === 'session/load');
      const env = envOf(mcpServers(loads.at(-1)!).find((s) => s.name === BROWSER_SERVER_NAME)!);
      expect(env.MLX_BROWSER_IMAGES).toBe('1');
    } finally {
      await host.close();
      await engine.close();
    }
  }, 30_000);

  it('browserRequest parses use_tool string JSON with boolean submit on browser_type and 1-element key array on browser_press', () => {
    const mk = (toolName: string, toolInput: string): PermissionRequest =>
      readPermissionRequest({
        sessionId: 's1',
        toolCall: {
          toolCallId: 'c1',
          kind: 'other',
          title: 'use_tool',
          rawInput: { variant: 'UseTool', tool_name: toolName, tool_input: toolInput },
          _meta: { 'x.ai/tool': { version: 1, name: 'use_tool', kind: 'other', namespace: 'grok_build' } },
        },
        options: [
          { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
          { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
        ],
      })!;
    expect(browserRequest(mk('mlx_browser__browser_type', '{"ref":"e1","text":"hi","submit":true}'))).toMatchObject({
      call: { tool: 'browser_type', ref: 'e1', text: 'hi', press: 'Enter' },
    });
    expect(browserRequest(mk('mlx_browser__browser_press', '{"key":["Enter"]}'))).toMatchObject({
      call: { tool: 'browser_press', key: 'Enter' },
    });
  });

  it('stopSubagent on a standalone helper drops pre-Stop grants immediately and keeps them dead even if _x.ai/subagent/cancel fails, while allowing fresh approvals after failure', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-helper-'));
    roots.push(gates);
    const end1 = join(gates, 'end-1');
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlxb-stop-helper-'));
    roots.push(brokerDir);
    const mainOps: AgentTabOp[] = [];
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://shop.example/',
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
      walk: { doc: 'aaaaaaaaaaaaaaaa', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items: [] },
      read: null,
      image: null,
    };
    const control: BrowserControl = {
      call: (_id, req) => {
        if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') mainOps.push(req.op);
        return Promise.resolve({ reply: page, admitted: true, tab: 1 });
      },
      abort: () => {},
      onEvent: () => () => {},
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'ask', watched: () => true },
      browser: service,
      timings: { subagentCancelMs: 120 },
      scenario: () => {
        const s = scenario('work-always', [
          {
            match: 'spawn',
            steps: [{ helper: { child: 'h-stop', description: 'Helper', wake: false, endOn: end1 } }, ...END],
          },
        ]);
        s.faults = { hangOn: '_x.ai/subagent/cancel' };
        return s;
      },
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: (k, url) => fake.host.browserAllowsOpen(k, url),
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      expect((await fake.host.startTurn(sessionId, 'spawn', { modelId: MODEL, cwd: fake.project }).done).outcome).toBe(
        'completed',
      );
      const hostAny = fake.host as unknown as {
        running: { process: unknown; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const key = hostAny.sessions.get(sessionId)!.browserKey!;
      const target = { endpoint: service.endpoint, key };
      const snapCall: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };

      const askHelperSnap = (toolCallId: string) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'other',
            title: 'mlx_browser__browser_snapshot',
            rawInput: { variant: 'MCPTool', tool_name: 'mlx_browser__browser_snapshot', tool_input: {} },
            _meta: {
              'x.ai/tool': { version: 1, name: 'mlx_browser__browser_snapshot', kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.browserGuardHook! },
            'x.ai/hookAsks': [running.browserGuardHook!],
            'x.ai/requester': { sessionId: 'h-stop', label: 'Helper', runId: null, cwd },
          },
        });

      // Approve a browser_snapshot for h-stop -> grant minted under toolCallId 'call_pre_stop', not yet reserved.
      const ask1 = askHelperSnap('call_pre_stop');
      await cardCount(fake, 1);
      fake.host.answer(sessionId, fake.interactions[0]!.interaction.id, 'allow-once');
      expect((await ask1).result).toEqual(ALLOW);

      // Start stopSubagent (which hangs until subagentCancelMs and returns 'failed').
      const stopping = fake.host.stopSubagent(sessionId, 'h-stop');

      // While _x.ai/subagent/cancel is in flight, the pre-Stop grant MUST NOT reserve or reach MAIN.
      await reserveCall(target, 'a'.repeat(32), 'call_pre_stop', snapCall);
      const inFlightReply = await runCall(target, 'a'.repeat(32));
      expect(parseBrowserResultText(inFlightReply.text)).toMatchObject({ kind: 'error', code: 'consent-needed' });
      expect(mainOps).toHaveLength(0);

      // Once _x.ai/subagent/cancel fails, stopSubagent returns 'failed' and resumes the owner.
      expect(await stopping).toBe('failed');

      // The stale pre-Stop grant MUST STILL be rejected.
      await reserveCall(target, 'b'.repeat(32), 'call_pre_stop', snapCall);
      const afterFailReply = await runCall(target, 'b'.repeat(32));
      expect(parseBrowserResultText(afterFailReply.text)).toMatchObject({ kind: 'error', code: 'consent-needed' });
      expect(mainOps).toHaveLength(0);

      // A freshly approved call AFTER the failed Stop CAN reserve and reach MAIN.
      const ask2 = askHelperSnap('call_post_fail');
      await cardCount(fake, 2);
      fake.host.answer(sessionId, fake.interactions[1]!.interaction.id, 'allow-once');
      expect((await ask2).result).toEqual(ALLOW);
      const freshReply = await askBroker(target, snapCall, 'call_post_fail');
      expect(parseBrowserResultText(freshReply.text)?.kind).toBe('page');
      expect(mainOps).toHaveLength(1);

      writeFileSync(end1, '');
    } finally {
      await fake.close();
      await service.close();
    }
  }, 20_000);

  it('standalone helper spawned during an active typed turn shares the turn Auto approval limit while active, then uses session.bg once the turn finishes', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-auto-helper-limit-'));
    roots.push(gates);
    const holdTurn = join(gates, 'hold-turn');
    const endHelper = join(gates, 'end-helper');
    const { source } = fakeBrowser();
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'auto', watched: () => true },
      browser: source,
      scenario: () =>
        scenario('work-always', [
          {
            match: 'active-turn',
            steps: [
              { helper: { child: 'h-active', description: 'Active helper', wake: false, endOn: endHelper } },
              { holdOn: holdTurn },
              ...END,
            ],
          },
        ]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; guardHook: string | null } | null;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };

      // Start typed turn that spawns h-active and stays alive on holdOn.
      const turn = fake.host.startTurn(sessionId, 'active-turn', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-active'));
      const running = hostAny.running!;
      expect(running.guardHook).not.toBeNull();

      const bashReq = (toolCallId: string, requester?: { sessionId: string; label: string }) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'execute',
            title: 'Execute `true`',
            rawInput: { variant: 'Bash', command: 'true', description: 'run', is_background: false },
            _meta: { 'x.ai/tool': { version: 1, name: 'run_terminal_command', kind: 'execute', namespace: 'builtin' } },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.guardHook! },
            'x.ai/hookAsks': [running.guardHook!],
            ...(requester === undefined ? {} : { 'x.ai/requester': { ...requester, runId: null, cwd } }),
          },
        });

      // Consume 60 approvals from the main agent and 40 approvals from h-active -> hits AUTO_PER_TURN_MAX (100) together.
      const mainHalf = Math.floor(AUTO_PER_TURN_MAX * 0.6);
      const helperHalf = AUTO_PER_TURN_MAX - mainHalf;
      for (let i = 0; i < mainHalf; i++) {
        expect((await bashReq(`call_m_${i}`)).result).toEqual(ALLOW);
      }
      for (let i = 0; i < helperHalf; i++) {
        expect((await bashReq(`call_h_${i}`, { sessionId: 'h-active', label: 'Active helper' })).result).toEqual(ALLOW);
      }
      expect(fake.interactions).toHaveLength(0);

      // The 101st call from h-active while the spawning turn is still active MUST open a card with autoAsk: 'many'.
      const overCap = bashReq('call_h_over', { sessionId: 'h-active', label: 'Active helper' });
      await cardCount(fake, 1);
      const overCard = fake.interactions[0]!.interaction as PermissionInteraction;
      expect(overCard.autoAsk).toBe('many');
      fake.host.answer(sessionId, overCard.id, 'reject-once', 'wait');
      await overCap;

      // Finish the typed turn normally while h-active outlives it -> h-active now uses session.bg and gets Auto-approved.
      writeFileSync(holdTurn, '');
      expect((await turn.done).outcome).toBe('completed');
      expect(fake.host.turnState(sessionId)).toBeNull();
      expect((await bashReq('call_h_after', { sessionId: 'h-active', label: 'Active helper' })).result).toEqual(ALLOW);

      writeFileSync(endHelper, '');
    } finally {
      await fake.close();
    }
  }, 30_000);

  it('runRewind retries browser.closeTab once and reports browserCloseFailed when both attempts fail', async () => {
    const { source } = fakeBrowser();
    let results: Array<boolean | Error> = [false, true];
    let calls = 0;
    const controlled: BrowserSource = {
      ...source,
      closeTab: (): Promise<boolean> => {
        calls += 1;
        const next = results.shift() ?? true;
        if (next instanceof Error) return Promise.reject(next);
        return Promise.resolve(next);
      },
    };
    const fake = await browserFake({
      mode: 'work',
      browser: controlled,
      scenario: () => scenario('work-always', [{ match: '', steps: END }]),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const load = { modelId: MODEL, cwd: fake.project };
      expect((await fake.host.startTurn(sessionId, 'turn one', load).done).outcome).toBe('completed');

      // First attempt returns false, retry returns true -> succeeds cleanly without browserCloseFailed.
      const okRes = await fake.host.rewind(sessionId, load, {
        target: 0,
        mode: 'conversation',
        files: [],
        tasks: [],
        schedules: [],
        runs: [],
      }).done;
      expect(calls).toBe(2);
      expect(okRes).toEqual({ outcome: 'done', restored: 0 });

      // Both attempts fail (false, then throw) -> returns done with browserCloseFailed: true.
      expect((await fake.host.startTurn(sessionId, 'turn two', load).done).outcome).toBe('completed');
      calls = 0;
      results = [false, new Error('ipc closed')];
      const failRes = await fake.host.rewind(sessionId, load, {
        target: 0,
        mode: 'conversation',
        files: [],
        tasks: [],
        schedules: [],
        runs: [],
      }).done;
      expect(calls).toBe(2);
      expect(failRes).toEqual({ outcome: 'done', restored: 0, browserCloseFailed: true });
    } finally {
      await fake.close();
    }
  });

  it('hot text->vision setModel is not killed by model_changed or idle timer before delayed _x.ai/session/info completes, and retires only after setModel settles', async () => {
    const VISION = 'qwen3.5-vl';
    const root = mkdtempSync(join(tmpdir(), 'mlx-browser-setmodel-race-'));
    roots.push(root);
    const paths = chatPaths(join(root, 'chat'));
    const project = join(root, 'project');
    const agentHome = join(root, 'agent-home');
    const userHome = join(root, 'home');
    for (const dir of [project, agentHome, userHome]) mkdirSync(dir, { recursive: true });
    const recordTo = join(root, 'record.jsonl');
    const scenarioPath = join(root, 'scenario.json');
    const base = readScenario('work-always');
    (base.session as Json).mcpServers = 1;
    // `fake-agent` emits `model_changed` during `session/set_model` and delays subsequent `_x.ai/session/info` by 500ms.
    (base.session as Json).infoLateMs = 500;
    (base.initialize as Json).models = [
      { modelId: MODEL, totalContextTokens: 32768 },
      { modelId: VISION, totalContextTokens: 65536 },
    ];
    writeFileSync(
      scenarioPath,
      JSON.stringify({
        ...base,
        prompts: [
          { match: 'switch-a', steps: [{ modelChanged: VISION }, ...END] },
          { match: '', steps: END },
        ],
        recordTo,
      }),
    );
    const engine = await startFakeEngine();
    const { source } = fakeBrowser();
    const modelChanges: Array<{ sessionId: string; modelId: string }> = [];
    const coldEvents: string[][] = [];
    const host = new AgentHost({
      mode: 'work',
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
          models: [
            endpointModel(MODEL, `/models/${MODEL}`),
            { ...endpointModel(VISION, `/models/${VISION}`), images: true },
          ],
        }),
      providers: noProviders(),
      clientVersion: '0.0.0-test',
      chatSkills: { help: 'TEST CHAT HELP', web: 'TEST CHAT WEB' },
      webServer: { command: process.execPath, script: join(root, 'no-server.js') },
      baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: userHome },
      agentHome,
      homeDir: userHome,
      username: 'tester',
      timings: { idleStopMs: 80, stopEofMs: 300, stopTermMs: 300 },
      browser: source,
      browserServer: { command: process.execPath, script: join(root, 'no-browser.js') },
      modelImages: (id: string) => Promise.resolve(id === VISION),
      listener: {
        onModel: (sessionId, modelId) => modelChanges.push({ sessionId, modelId }),
        onCold: (ids) => coldEvents.push(ids),
      },
      tempRoots: [],
    });
    const sentMsgs = (): Json[] =>
      readFileSync(recordTo, 'utf8')
        .split('\n')
        .filter((l) => l !== '')
        .map((l) => JSON.parse(l) as Json)
        .filter((r) => r.kind === 'in')
        .map((r) => r.msg as Json);
    const inits = (): number => sentMsgs().filter((m) => m.method === 'initialize').length;
    try {
      const { sessionId: sessionA } = await host.createSession({ modelId: MODEL, cwd: project });
      const { sessionId: sessionB } = await host.createSession({ modelId: MODEL, cwd: project });
      expect(inits()).toBe(1);

      let setModelSettled = false;
      const switching = host.setModel(sessionB, VISION).then(() => {
        setModelSettled = true;
      });

      // Wait until `session/set_model` replied (emitting `model_changed`) and delayed `_x.ai/session/info` is in flight.
      await until(
        () =>
          sentMsgs().filter(
            (m) => m.method === '_x.ai/session/info' && (m.params as Json | undefined)?.sessionId === sessionB,
          ).length === 2,
      );

      // While `sessionB`'s `_x.ai/session/info` is still pending, `sessionA` receives a live `model_changed` -> VISION
      // (triggering `syncBrowserImages` -> `browserImagesStale = true`) and finishes its turn (`idleStep()` ->
      // `restartIfIdle()`), and we also wait past `idleStopMs`. Neither may retire process #1 mid-`setModel`.
      const turnA = host.startTurn(sessionA, 'switch-a', { modelId: MODEL, cwd: project });
      expect((await turnA.done).outcome).toBe('completed');
      expect(modelChanges).toContainEqual({ sessionId: sessionA, modelId: VISION });
      await new Promise((resolve) => setTimeout(resolve, 100));
      expect(setModelSettled).toBe(false);
      expect(host.modeState().state).toBe('ready');
      expect(coldEvents).toEqual([]);
      expect(inits()).toBe(1);

      // `setModel` resolves cleanly (no `agent-crashed`), and `_x.ai/session/info` completed on process #1.
      await switching;
      expect(setModelSettled).toBe(true);
      expect(inits()).toBe(1);
      expect(
        sentMsgs().filter(
          (m) => m.method === '_x.ai/session/info' && (m.params as Json | undefined)?.sessionId === sessionB,
        ),
      ).toHaveLength(2);

      // Only AFTER `setModel` settles does the idle process retire; next turn reloads with MLX_BROWSER_IMAGES=1.
      await until(() => host.modeState().state === 'stopped');
      const turn = host.startTurn(sessionB, 'now vision', { modelId: VISION, cwd: project });
      expect((await turn.done).outcome).toBe('completed');
      expect(inits()).toBe(2);
      const loads = sentMsgs().filter((m) => m.method === 'session/load');
      const env = envOf(mcpServers(loads.at(-1)!).find((s) => s.name === BROWSER_SERVER_NAME)!);
      expect(env.MLX_BROWSER_IMAGES).toBe('1');
    } finally {
      await host.close();
      await engine.close();
    }
  }, 30_000);

  it('overlapping and repeated stopSubagent calls deduplicate RPCs and never clear stopping or resume the browser owner after Stop succeeds', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-dedup-'));
    roots.push(gates);
    const end1 = join(gates, 'end-1');
    const cancelEnd1 = join(gates, 'cancel-end-1');
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlxb-stop-dedup-'));
    roots.push(brokerDir);
    const mainOps: AgentTabOp[] = [];
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://shop.example/',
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
      walk: { doc: 'aaaaaaaaaaaaaaaa', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items: [] },
      read: null,
      image: null,
    };
    const control: BrowserControl = {
      call: (_id, req) => {
        if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') mainOps.push(req.op);
        return Promise.resolve({ reply: page, admitted: true, tab: 1 });
      },
      abort: () => {},
      onEvent: () => () => {},
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const cancelCallsSpy = vi.spyOn(service, 'cancelCalls');
    const ownerResumesSpy = vi.spyOn(service, 'ownerResumes');
    const fake = await browserFake({
      mode: 'work',
      // Bypass mode ensures any accidental clearing of stopping/pause would auto-grant a helper browser call.
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: service,
      scenario: () => {
        const s = scenario('work-always', [
          {
            match: 'spawn',
            steps: [
              {
                helper: { child: 'h-dedup', description: 'Helper', wake: false, endOn: end1, cancelEndOn: cancelEnd1 },
              },
              ...END,
            ],
          },
        ]);
        s.faults = { delayMs: { '_x.ai/subagent/cancel': 150 } };
        return s;
      },
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: (k, url) => fake.host.browserAllowsOpen(k, url),
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      expect((await fake.host.startTurn(sessionId, 'spawn', { modelId: MODEL, cwd: fake.project }).done).outcome).toBe(
        'completed',
      );
      const hostAny = fake.host as unknown as {
        running: {
          process: { client: { requestSoft: (method: string, params: unknown, ms: number) => Promise<unknown> } };
          browserGuardHook: string | null;
        } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const key = hostAny.sessions.get(sessionId)!.browserKey!;
      const target = { endpoint: service.endpoint, key };
      const snapCall: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };

      // Fire two overlapping stopSubagent calls before the delayed `_x.ai/subagent/cancel` settles.
      const stop1 = fake.host.stopSubagent(sessionId, 'h-dedup');
      const stop2 = fake.host.stopSubagent(sessionId, 'h-dedup');
      expect(await Promise.all([stop1, stop2])).toEqual(['stopped', 'stopped']);

      // Exactly ONE `_x.ai/subagent/cancel` RPC and ONE `cancelCalls` pause were sent; `ownerResumes` was never called.
      expect(fake.sent().filter((m) => m.method === '_x.ai/subagent/cancel')).toHaveLength(1);
      expect(cancelCallsSpy).toHaveBeenCalledTimes(1);
      expect(ownerResumesSpy).not.toHaveBeenCalled();

      // Before `subagent_finished` arrives, helper is still tracked as stopping; even if a repeat Stop RPC fails,
      // it MUST NOT clear stopping, call `cancelCalls` redundantly, or resume the browser owner.
      expect(fake.host.liveActivity(sessionId).agents).toMatchObject([{ childId: 'h-dedup', stopping: true }]);
      const origRequestSoft = running.process.client.requestSoft.bind(running.process.client);
      running.process.client.requestSoft = () => Promise.reject(new Error('timeout'));
      expect(await fake.host.stopSubagent(sessionId, 'h-dedup')).toBe('failed');
      expect(cancelCallsSpy).toHaveBeenCalledTimes(1);
      expect(fake.host.liveActivity(sessionId).agents).toMatchObject([{ childId: 'h-dedup', stopping: true }]);
      expect(ownerResumesSpy).not.toHaveBeenCalled();

      // Even in Bypass mode, a browser call from the stopped helper is cancelled and cannot mint a grant or reach MAIN.
      const lateAsk = await hostAny.onRequest(running.process, 'session/request_permission', {
        sessionId,
        toolCall: {
          toolCallId: 'call_after_stop',
          kind: 'other',
          title: 'mlx_browser__browser_snapshot',
          rawInput: { variant: 'MCPTool', tool_name: 'mlx_browser__browser_snapshot', tool_input: {} },
          _meta: {
            'x.ai/tool': { version: 1, name: 'mlx_browser__browser_snapshot', kind: 'other', namespace: 'mcp' },
          },
        },
        options: [
          { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
          { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
        ],
        _meta: {
          hookAsk: { hookName: running.browserGuardHook! },
          'x.ai/hookAsks': [running.browserGuardHook!],
          'x.ai/requester': { sessionId: 'h-dedup', label: 'Helper', runId: null, cwd },
        },
      });
      expect(lateAsk.result).toEqual(CANCELLED);
      await reserveCall(target, 'c'.repeat(32), 'call_after_stop', snapCall);
      const brokerReply = await runCall(target, 'c'.repeat(32));
      expect(parseBrowserResultText(brokerReply.text)).toMatchObject({ kind: 'error', code: 'consent-needed' });
      expect(mainOps).toHaveLength(0);

      // If `subagent_finished` was missed, a repeat Stop reconciles via `_x.ai/subagent/cancel` (`already_finished`),
      // drops the stale helper, and unsticks the session without ever calling `ownerResumes`.
      running.process.client.requestSoft = (_method, params) =>
        Promise.resolve({
          result: {
            subagentId: (params as { subagentId: string }).subagentId,
            cancelled: false,
            outcome: { kind: 'already_finished', status: 'cancelled' },
          },
        });
      expect(await fake.host.stopSubagent(sessionId, 'h-dedup')).toBe('not-live');
      expect(fake.host.liveActivity(sessionId).agents).toEqual([]);
      expect(ownerResumesSpy).not.toHaveBeenCalled();
      running.process.client.requestSoft = origRequestSoft;
      writeFileSync(cancelEnd1, '');
      expect(await fake.host.stopSubagent(sessionId, 'h-dedup')).toBe('not-live');
    } finally {
      await fake.close();
      await service.close();
    }
  }, 20_000);

  it('agent-bar Stop in Work Bypass stops live standalone helpers and helpers spawned later in the stopped turn, while the next turn and its helpers browse cleanly', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-stop-helpers-'));
    roots.push(gates);
    const end1 = join(gates, 'end-1');
    const spawn2 = join(gates, 'spawn-2');
    const end2 = join(gates, 'end-2');
    const endTurn1 = join(gates, 'end-turn-1');
    const end3 = join(gates, 'end-3');
    const endTurn2 = join(gates, 'end-turn-2');
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlxb-stop-helpers-'));
    roots.push(brokerDir);
    const mainOps: Array<{ owner: string; kind: AgentTabOp['kind'] }> = [];
    const listeners = new Set<(event: AgentTabEvent) => void>();
    const emitEvent = (event: AgentTabEvent): void => {
      for (const listener of listeners) listener(event);
    };
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://shop.example/',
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
      walk: {
        doc: 'aaaaaaaaaaaaaaaa',
        vw: 1280,
        vh: 800,
        modal: null,
        cut: false,
        sections: [],
        items: [
          {
            t: 'c',
            ref: 3,
            role: 'button',
            name: 'Buy now',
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
    };
    const control: BrowserControl = {
      call: (_id, req) => {
        if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') {
          mainOps.push({ owner: req.owner, kind: req.op.kind });
        }
        return Promise.resolve({ reply: page, admitted: true, tab: 1 });
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: service,
      scenario: () =>
        scenario('work-always', [
          {
            match: 'turn-1',
            steps: [
              { helper: { child: 'h-1', description: 'Live helper before Stop', wake: false, endOn: end1 } },
              { holdOn: spawn2 },
              { helper: { child: 'h-2', description: 'Helper spawned after Stop', wake: false, endOn: end2 } },
              { holdOn: endTurn1 },
              ...END,
            ],
          },
          {
            match: 'turn-2',
            steps: [
              { helper: { child: 'h-3', description: 'Next turn helper', wake: false, endOn: end3 } },
              { holdOn: endTurn2 },
              ...END,
            ],
          },
        ]),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const key = hostAny.sessions.get(sessionId)!.browserKey!;
      const target = { endpoint: service.endpoint, key };

      const askBrowser = (toolCallId: string, tool: string, input: Json, childId: string | null) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'other',
            title: `mlx_browser__${tool}`,
            rawInput: { variant: 'MCPTool', tool_name: `mlx_browser__${tool}`, tool_input: input },
            _meta: {
              'x.ai/tool': { version: 1, name: `mlx_browser__${tool}`, kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.browserGuardHook! },
            'x.ai/hookAsks': [running.browserGuardHook!],
            ...(childId === null
              ? {}
              : { 'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd } }),
          },
        });

      const openCall: BrowserCall = { tool: 'browser_open', url: 'https://shop.example/' };
      const clickCall: BrowserCall = { tool: 'browser_click', ref: 'e3' };

      // 1. Start Turn 1; live helper h-1 spawns during Turn 1 and has NOT yet called any browser tool.
      const turn1 = fake.host.startTurn(sessionId, 'turn-1', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-1'));
      const turn1Id = fake.host.turnState(sessionId)!.turnId;

      // Parent Turn 1 opens a page in the agent tab.
      expect(
        (await askBrowser('call_parent_open', 'browser_open', { url: 'https://shop.example/' }, null)).result,
      ).toEqual(ALLOW);
      const openReply = await askBroker(target, openCall, 'call_parent_open');
      expect(parseBrowserResultText(openReply.text)?.kind).toBe('page');
      expect(mainOps).toEqual([{ owner: turn1Id, kind: 'open' }]);

      // 2. User presses Stop on the agent bar -> parent turn and live helper h-1 are stopped.
      emitEvent({ conv: sessionId, kind: 'stop', gen: 1, owners: [] });

      // 3. h-1 makes its FIRST browser calls in Work Bypass -> broker returns `stopped` and NEVER reaches MAIN.
      expect((await askBrowser('call_h1_click', 'browser_click', { ref: 'e3' }, 'h-1')).result).toEqual(ALLOW);
      const h1Click = await askBroker(target, clickCall, 'call_h1_click');
      expect(parseBrowserResultText(h1Click.text)).toMatchObject({ kind: 'error', code: 'stopped' });

      expect(
        (await askBrowser('call_h1_open', 'browser_open', { url: 'https://shop.example/' }, 'h-1')).result,
      ).toEqual(ALLOW);
      const h1Open = await askBroker(target, openCall, 'call_h1_open');
      expect(parseBrowserResultText(h1Open.text)).toMatchObject({ kind: 'error', code: 'stopped' });
      expect(mainOps).toHaveLength(1);

      // 4. Stopped Turn 1 spawns a SECOND helper h-2 while still active -> h-2 MUST ALSO answer `stopped` at the broker.
      writeFileSync(spawn2, '');
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-2'));

      expect(
        (await askBrowser('call_h2_open', 'browser_open', { url: 'https://shop.example/' }, 'h-2')).result,
      ).toEqual(ALLOW);
      const h2Open = await askBroker(target, openCall, 'call_h2_open');
      expect(parseBrowserResultText(h2Open.text)).toMatchObject({ kind: 'error', code: 'stopped' });
      expect(mainOps).toHaveLength(1);

      // 5. End h-1, h-2, and Turn 1; then Turn 2 and its new helper h-3 MUST browse cleanly again.
      writeFileSync(end1, '');
      writeFileSync(end2, '');
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);
      writeFileSync(endTurn1, '');
      expect((await turn1.done).outcome).toBe('completed');

      const turn2 = fake.host.startTurn(sessionId, 'turn-2', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-3'));
      const turn2Id = fake.host.turnState(sessionId)!.turnId;

      expect(
        (await askBrowser('call_parent2_open', 'browser_open', { url: 'https://shop.example/' }, null)).result,
      ).toEqual(ALLOW);
      const open2Reply = await askBroker(target, openCall, 'call_parent2_open');
      expect(parseBrowserResultText(open2Reply.text)?.kind).toBe('page');

      expect((await askBrowser('call_h3_click', 'browser_click', { ref: 'e3' }, 'h-3')).result).toEqual(ALLOW);
      const h3Click = await askBroker(target, clickCall, 'call_h3_click');
      expect(parseBrowserResultText(h3Click.text)?.kind).toBe('page');
      expect(mainOps).toEqual([
        { owner: turn1Id, kind: 'open' },
        { owner: turn2Id, kind: 'open' },
        { owner: 'helper:h-3', kind: 'click' },
      ]);

      writeFileSync(end3, '');
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);
      writeFileSync(endTurn2, '');
      expect((await turn2.done).outcome).toBe('completed');
    } finally {
      await fake.close();
      await service.close();
    }
  }, 20_000);

  it('tab close while a standalone helper drove the tab propagates TAB_CLOSED_REASON to sibling helpers, the parent turn, and later helpers spawned by that turn', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-close-helper-'));
    roots.push(gates);
    const endA = join(gates, 'end-a');
    const endB = join(gates, 'end-b');
    const spawnC = join(gates, 'spawn-c');
    const endC = join(gates, 'end-c');
    const endTurn = join(gates, 'end-turn');
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlxb-close-helper-'));
    roots.push(brokerDir);
    const mainOps: Array<{ owner: string; kind: AgentTabOp['kind'] }> = [];
    const listeners = new Set<(event: AgentTabEvent) => void>();
    const emitEvent = (event: AgentTabEvent): void => {
      for (const listener of listeners) listener(event);
    };
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://shop.example/',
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
      walk: { doc: 'aaaaaaaaaaaaaaaa', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items: [] },
      read: null,
      image: null,
    };
    const control: BrowserControl = {
      call: (_id, req) => {
        if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') {
          mainOps.push({ owner: req.owner, kind: req.op.kind });
        }
        return Promise.resolve({ reply: page, admitted: true, tab: 1 });
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: service,
      scenario: () =>
        scenario('work-always', [
          {
            match: 'go',
            steps: [
              { helper: { child: 'h-a', description: 'Helper A', wake: false, endOn: endA } },
              { helper: { child: 'h-b', description: 'Helper B', wake: false, endOn: endB } },
              { holdOn: spawnC },
              { helper: { child: 'h-c', description: 'Helper C', wake: false, endOn: endC } },
              { holdOn: endTurn },
              ...END,
            ],
          },
        ]),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const key = hostAny.sessions.get(sessionId)!.browserKey!;
      const target = { endpoint: service.endpoint, key };

      const askBrowser = (toolCallId: string, tool: string, input: Json, childId: string | null) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'other',
            title: `mlx_browser__${tool}`,
            rawInput: { variant: 'MCPTool', tool_name: `mlx_browser__${tool}`, tool_input: input },
            _meta: {
              'x.ai/tool': { version: 1, name: `mlx_browser__${tool}`, kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.browserGuardHook! },
            'x.ai/hookAsks': [running.browserGuardHook!],
            ...(childId === null
              ? {}
              : { 'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd } }),
          },
        });

      const openCall: BrowserCall = { tool: 'browser_open', url: 'https://shop.example/' };
      const turn = fake.host.startTurn(sessionId, 'go', { modelId: MODEL, cwd: fake.project });
      await until(
        () =>
          fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-a') &&
          fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-b'),
      );

      // Only h-a drives the tab; parent turn and sibling h-b have not touched the browser yet.
      expect(
        (await askBrowser('call_ha_open', 'browser_open', { url: 'https://shop.example/' }, 'h-a')).result,
      ).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_ha_open')).text)?.kind).toBe('page');
      expect(mainOps).toEqual([{ owner: 'helper:h-a', kind: 'open' }]);

      // User closes the agent tab -> TAB_CLOSED_REASON propagates to h-b, the spawning parent turn, and later helper h-c.
      emitEvent({ conv: sessionId, kind: 'closed', gen: 1, owners: [] });

      expect(
        (await askBrowser('call_hb_open', 'browser_open', { url: 'https://shop.example/' }, 'h-b')).result,
      ).toEqual(ALLOW);
      const hbReply = await askBroker(target, openCall, 'call_hb_open');
      expect(parseBrowserResultText(hbReply.text)).toMatchObject({
        kind: 'error',
        code: 'stopped',
        reason: TAB_CLOSED_REASON,
      });

      // Parent turn is also stopped and refused immediately at permission time with no grant.
      expect(
        (await askBrowser('call_parent_open', 'browser_open', { url: 'https://shop.example/' }, null)).result,
      ).toEqual(denied(BROWSER_STOPPED_NOTE));

      // Helper h-c spawned later by the same turn inherits TAB_CLOSED_REASON.
      writeFileSync(spawnC, '');
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-c'));
      expect(
        (await askBrowser('call_hc_open', 'browser_open', { url: 'https://shop.example/' }, 'h-c')).result,
      ).toEqual(ALLOW);
      const hcReply = await askBroker(target, openCall, 'call_hc_open');
      expect(parseBrowserResultText(hcReply.text)).toMatchObject({
        kind: 'error',
        code: 'stopped',
        reason: TAB_CLOSED_REASON,
      });
      expect(mainOps).toHaveLength(1);

      writeFileSync(endA, '');
      writeFileSync(endB, '');
      writeFileSync(endC, '');
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);
      writeFileSync(endTurn, '');
      expect((await turn.done).outcome).toBe('completed');
    } finally {
      await fake.close();
      await service.close();
    }
  }, 20_000);

  it('cancelTurn closes pending cards, aborts queued jobs, and stops subsequent browser calls for helpers spawned by that turn without affecting helpers from completed turns', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-cancel-turn-helper-'));
    roots.push(gates);
    const endBg = join(gates, 'end-bg');
    const end1 = join(gates, 'end-1');
    const spawnLate = join(gates, 'spawn-late');
    const endLate = join(gates, 'end-late');
    const endTurn2 = join(gates, 'end-turn2');
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlxb-cancel-turn-helper-'));
    roots.push(brokerDir);
    const mainOps: Array<{ owner: string; kind: AgentTabOp['kind'] }> = [];
    let holdParentOpen = false;
    let releaseParentOpen: (() => void) | null = null;
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://shop.example/',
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
      walk: {
        doc: 'aaaaaaaaaaaaaaaa',
        vw: 1280,
        vh: 800,
        modal: null,
        cut: false,
        sections: [],
        items: [
          {
            t: 'c',
            ref: 3,
            role: 'button',
            name: 'Buy',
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
    };
    const control: BrowserControl = {
      call: (_id, req) => {
        if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') {
          mainOps.push({ owner: req.owner, kind: req.op.kind });
        }
        if (holdParentOpen && req.op.kind === 'open' && !req.owner.startsWith('helper:')) {
          holdParentOpen = false;
          return new Promise((resolve) => {
            releaseParentOpen = () => resolve({ reply: page, admitted: true, tab: 1 });
          });
        }
        return Promise.resolve({ reply: page, admitted: true, tab: 1 });
      },
      abort: () => {},
      onEvent: () => () => {},
    };
    let permissionMode: 'ask' | 'bypass' = 'bypass';
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => permissionMode, watched: () => true },
      browser: service,
      timings: { cancelReplyMs: 20_000 },
      scenario: () => ({
        ...scenario('work-always', [
          {
            match: 'turn-1',
            steps: [{ helper: { child: 'h-bg', description: 'Background helper', wake: false, endOn: endBg } }, ...END],
          },
          {
            match: 'turn-2',
            steps: [
              { helper: { child: 'h-1', description: 'Turn-2 helper', wake: false, endOn: end1 } },
              { holdOn: spawnLate },
              { helper: { child: 'h-late', description: 'Late helper during cancel', wake: false, endOn: endLate } },
              { holdOn: endTurn2 },
              ...END,
            ],
          },
        ]),
        faults: { ignoreCancel: true },
      }),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const key = hostAny.sessions.get(sessionId)!.browserKey!;
      const target = { endpoint: service.endpoint, key };

      const askBrowser = (toolCallId: string, tool: string, input: Json, childId: string | null) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'other',
            title: `mlx_browser__${tool}`,
            rawInput: { variant: 'MCPTool', tool_name: `mlx_browser__${tool}`, tool_input: input },
            _meta: {
              'x.ai/tool': { version: 1, name: `mlx_browser__${tool}`, kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.browserGuardHook! },
            'x.ai/hookAsks': [running.browserGuardHook!],
            ...(childId === null
              ? {}
              : { 'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd } }),
          },
        });

      const openCall: BrowserCall = { tool: 'browser_open', url: 'https://shop.example/' };
      const clickCall: BrowserCall = { tool: 'browser_click', ref: 'e3' };

      // 1. Turn 1 spawns h-bg and finishes normally (finishTurn): h-bg must still browse cleanly after Turn 1 completes.
      const turn1 = fake.host.startTurn(sessionId, 'turn-1', { modelId: MODEL, cwd: fake.project });
      expect((await turn1.done).outcome).toBe('completed');
      expect(fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-bg')).toBe(true);

      expect(
        (await askBrowser('call_hbg_open', 'browser_open', { url: 'https://shop.example/' }, 'h-bg')).result,
      ).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_hbg_open')).text)?.kind).toBe('page');
      expect(mainOps).toEqual([{ owner: 'helper:h-bg', kind: 'open' }]);

      // 2. Turn 2 starts and spawns h-1 while h-bg is still alive.
      const turn2 = fake.host.startTurn(sessionId, 'turn-2', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-1'));
      const turn2Id = fake.host.turnState(sessionId)!.turnId;

      // Hold parent Turn 2's browser_open in MAIN so h-1's approved browser_click waits queued in the broker.
      holdParentOpen = true;
      expect(
        (await askBrowser('call_parent2_open', 'browser_open', { url: 'https://shop.example/' }, null)).result,
      ).toEqual(ALLOW);
      const parentOpenPromise = askBroker(target, openCall, 'call_parent2_open');
      await until(() => releaseParentOpen !== null);

      // h-1 gets an approved browser_click that queues behind parent's in-flight call, plus an unused grant.
      expect((await askBrowser('call_h1_queued', 'browser_click', { ref: 'e3' }, 'h-1')).result).toEqual(ALLOW);
      await reserveCall(target, '1'.repeat(32), 'call_h1_queued', clickCall);
      const h1QueuedPromise = runCall(target, '1'.repeat(32));
      const brokerKeys = (service as unknown as { broker: { keys: Map<string, { session: { queue: unknown[] } }> } })
        .broker.keys;
      await until(() => [...brokerKeys.values()].some((entry) => entry.session.queue.length >= 2));
      expect((await askBrowser('call_h1_unused', 'browser_click', { ref: 'e3' }, 'h-1')).result).toEqual(ALLOW);

      // Switch to Ask so h-1 also has a pending permission card open when Stop is pressed.
      permissionMode = 'ask';
      const h1CardPromise = askBrowser('call_h1_card', 'browser_click', { ref: 'e3' }, 'h-1');
      await until(() => fake.interactions.some((i) => i.interaction.toolCallId === 'call_h1_card'));
      const h1Card = fake.interactions.find((i) => i.interaction.toolCallId === 'call_h1_card')!.interaction;

      // 3. User clicks Stop (cancelTurn): h-1's card closes, queued click aborts (`stopped`) without reaching MAIN,
      //    unused grant is dropped, and subsequent calls from h-1 or late-spawned h-late never reach MAIN.
      expect(fake.host.cancel(sessionId)).toBe(true);

      expect((await h1CardPromise).result).toEqual(CANCELLED);
      expect(fake.closed).toContainEqual({ sessionId, id: h1Card.id, reason: 'cancelled' });

      const h1QueuedReply = await h1QueuedPromise;
      expect(parseBrowserResultText(h1QueuedReply.text)).toMatchObject({ kind: 'error', code: 'stopped' });

      releaseParentOpen!();
      await parentOpenPromise;

      // Unused grant from before Stop was revoked and never reaches MAIN.
      const h1UnusedReply = await askBroker(target, clickCall, 'call_h1_unused');
      expect(parseBrowserResultText(h1UnusedReply.text)?.kind).toBe('error');

      // Fresh browser call from h-1 in Bypass is rejected at the host permission gate (`cancelled`), mints no grant, and never reaches MAIN.
      permissionMode = 'bypass';
      expect((await askBrowser('call_h1_fresh', 'browser_click', { ref: 'e3' }, 'h-1')).result).toEqual(CANCELLED);
      const h1FreshReply = await askBroker(target, clickCall, 'call_h1_fresh');
      expect(parseBrowserResultText(h1FreshReply.text)?.kind).toBe('error');

      // Late helper h-late spawned while Turn 2 is still cancelling inherits cancellation and never reaches MAIN.
      writeFileSync(spawnLate, '');
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-late'));
      expect(
        (await askBrowser('call_hlate_open', 'browser_open', { url: 'https://shop.example/' }, 'h-late')).result,
      ).toEqual(CANCELLED);
      const hLateReply = await askBroker(target, openCall, 'call_hlate_open');
      expect(parseBrowserResultText(hLateReply.text)?.kind).toBe('error');

      // Meanwhile h-bg (from normally completed Turn 1) is unaffected and keeps browsing cleanly.
      expect((await askBrowser('call_hbg_click', 'browser_click', { ref: 'e3' }, 'h-bg')).result).toEqual(ALLOW);
      const hbgClickReply = await askBroker(target, clickCall, 'call_hbg_click');
      expect(parseBrowserResultText(hbgClickReply.text)?.kind).toBe('page');

      expect(mainOps).toEqual([
        { owner: 'helper:h-bg', kind: 'open' },
        { owner: turn2Id, kind: 'open' },
        { owner: 'helper:h-bg', kind: 'click' },
      ]);

      writeFileSync(end1, '');
      writeFileSync(endLate, '');
      writeFileSync(endBg, '');
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);
      writeFileSync(endTurn2, '');
      await turn2.done;
    } finally {
      await fake.close();
      await service.close();
    }
  }, 20_000);

  it('cancelTurn rejects Bash, file edit, and in-flight Bypass approvals for helpers spawned by the cancelled turn and late-spawned helpers while completed-turn background helpers still run', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-cancel-turn-helper-tools-'));
    roots.push(gates);
    const endBg = join(gates, 'end-bg');
    const end1 = join(gates, 'end-1');
    const spawnLate = join(gates, 'spawn-late');
    const endLate = join(gates, 'end-late');
    const endTurn2 = join(gates, 'end-turn2');
    let holdModeWrite = false;
    let releaseModeWrite: ((ok: boolean) => void) | null = null;
    const { source } = fakeBrowser();
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: source,
      timings: { cancelReplyMs: 20_000 },
      modeAllowed: () => {
        if (!holdModeWrite) return Promise.resolve(true);
        holdModeWrite = false;
        return new Promise<boolean>((resolve) => {
          releaseModeWrite = resolve;
        });
      },
      scenario: () => ({
        ...scenario('work-always', [
          {
            match: 'turn-1',
            steps: [{ helper: { child: 'h-bg', description: 'Background helper', wake: false, endOn: endBg } }, ...END],
          },
          {
            match: 'turn-2',
            steps: [
              { helper: { child: 'h-1', description: 'Turn-2 helper', wake: false, endOn: end1 } },
              { holdOn: spawnLate },
              { helper: { child: 'h-late', description: 'Late helper during cancel', wake: false, endOn: endLate } },
              { holdOn: endTurn2 },
              ...END,
            ],
          },
        ]),
        faults: { ignoreCancel: true },
      }),
    });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; guardHook: string | null } | null;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      expect(running.guardHook).not.toBeNull();

      const askBash = (toolCallId: string, childId: string | null) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'execute',
            title: 'Execute `echo hi`',
            rawInput: { variant: 'Bash', command: 'echo hi', description: 'run', is_background: false },
            _meta: { 'x.ai/tool': { version: 1, name: 'run_terminal_command', kind: 'execute', namespace: 'builtin' } },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.guardHook! },
            'x.ai/hookAsks': [running.guardHook!],
            ...(childId === null
              ? {}
              : { 'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd } }),
          },
        });

      const askEdit = (toolCallId: string, childId: string | null) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'edit',
            title: 'Edit `notes.txt`',
            rawInput: {
              variant: 'Edit',
              file_path: join(cwd, 'notes.txt'),
              old_string: 'a',
              new_string: 'b',
            },
            _meta: { 'x.ai/tool': { version: 1, name: 'edit_file', kind: 'edit', namespace: 'builtin' } },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.guardHook! },
            'x.ai/hookAsks': [running.guardHook!],
            ...(childId === null
              ? {}
              : { 'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd } }),
          },
        });

      // 1. Turn 1 spawns h-bg and finishes normally (finishTurn).
      const turn1 = fake.host.startTurn(sessionId, 'turn-1', { modelId: MODEL, cwd: fake.project });
      expect((await turn1.done).outcome).toBe('completed');
      expect(fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-bg')).toBe(true);

      // 2. Turn 2 starts and spawns h-1 while agent cancellation is delayed (`ignoreCancel: true`).
      const turn2 = fake.host.startTurn(sessionId, 'turn-2', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-1'));

      // Start an in-flight Bypass Bash approval for h-1 paused inside `writeLine` (`onModeAllowed`).
      holdModeWrite = true;
      const inFlightBash = askBash('call_h1_inflight_bash', 'h-1');
      await until(() => releaseModeWrite !== null);

      // 3. User clicks Stop (`cancel(sessionId)`): marks Turn 2 and h-1 cancelled.
      expect(fake.host.cancel(sessionId)).toBe(true);

      // Completing the paused Bypass history write MUST fail `asks()`, withdraw the mark, and return CANCELLED.
      releaseModeWrite!(true);
      expect((await inFlightBash).result).toEqual(CANCELLED);
      expect(fake.withdrawn).toHaveLength(1);
      expect(fake.withdrawn[0]).toMatchObject({ toolCallId: 'call_h1_inflight_bash' });

      // 4. While Turn 2 cancellation is still delayed, parent and h-1 Bash & Edit requests ALL return CANCELLED (NOT ALLOW).
      expect((await askBash('call_parent_bash', null)).result).toEqual(CANCELLED);
      expect((await askBash('call_h1_bash', 'h-1')).result).toEqual(CANCELLED);
      expect((await askEdit('call_h1_edit', 'h-1')).result).toEqual(CANCELLED);

      // 5. Late helper h-late spawned during the cancelled Turn 2 ALSO gets CANCELLED for Bash and Edit.
      writeFileSync(spawnLate, '');
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-late'));
      expect((await askBash('call_hlate_bash', 'h-late')).result).toEqual(CANCELLED);
      expect((await askEdit('call_hlate_edit', 'h-late')).result).toEqual(CANCELLED);

      // 6. Background helper h-bg whose spawning turn finished normally STILL gets ALLOW in Bypass.
      expect((await askBash('call_hbg_bash', 'h-bg')).result).toEqual(ALLOW);

      writeFileSync(end1, '');
      writeFileSync(endLate, '');
      writeFileSync(endBg, '');
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);
      writeFileSync(endTurn2, '');
      await turn2.done;
    } finally {
      await fake.close();
    }
  }, 20_000);

  it('cancelTurn on an active foreground Work turn cancels its own child helper without cancelling an unrelated scheduled helper regardless of notification order', async () => {
    for (const order of ['spawn-then-fired', 'fired-then-spawn', 'spawn-cancel-then-fired'] as const) {
      const gates = mkdtempSync(join(tmpdir(), `mlx-sched-cancel-${order}-`));
      roots.push(gates);
      const endChild = join(gates, 'end-child');
      const endTurn = join(gates, 'end-turn');
      const brokerDir = mkdtempSync(join(tmpdir(), `mlxb-sched-cancel-${order}-`));
      roots.push(brokerDir);
      const mainOps: Array<{ owner: string; kind: AgentTabOp['kind'] }> = [];
      const page: AgentTabReply = {
        ok: true,
        page: {
          url: 'https://shop.example/',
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
        walk: {
          doc: 'bbbbbbbbbbbbbbbb',
          vw: 1280,
          vh: 800,
          modal: null,
          cut: false,
          sections: [],
          items: [],
        },
        read: null,
        image: null,
      };
      const control: BrowserControl = {
        call: (_id, req) => {
          if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') {
            mainOps.push({ owner: req.owner, kind: req.op.kind });
          }
          return Promise.resolve({ reply: page, admitted: true, tab: 1 });
        },
        abort: () => {},
        onEvent: () => () => {},
      };
      const service = new BrowserService({ dir: brokerDir, control });
      const fake = await browserFake({
        mode: 'work',
        permission: { modeOf: () => 'bypass', watched: () => true },
        browser: service,
        timings: { cancelReplyMs: 20_000 },
        scenario: () => ({
          ...scenario('work-always', [
            {
              match: 'fg-turn',
              steps: [
                { helper: { child: 'h-child', description: 'Turn child helper', wake: false, endOn: endChild } },
                { holdOn: endTurn },
                ...END,
              ],
            },
          ]),
          faults: { ignoreCancel: true },
        }),
      });
      try {
        service.attach({
          session: (k) => {
            const found = fake.host.browserSession(k);
            return found === null ? null : { conv: found.conv, images: false };
          },
          allowsOpen: () => true,
          ledgerAdd: () => {},
          holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
          stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
          tabClosed: (conv) => fake.host.browserTabClosed(conv),
        });
        const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
        const cwd = realpathSync(fake.project);
        const hostAny = fake.host as unknown as {
          running: { process: unknown; guardHook: string | null; browserGuardHook: string | null } | null;
          sessions: Map<string, { browserKey: string | null }>;
          onNotification: (proc: unknown, method: string, params: unknown) => void;
          onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
        };
        const running = hostAny.running!;
        const key = hostAny.sessions.get(sessionId)!.browserKey!;
        const target = { endpoint: service.endpoint, key };

        const askBrowser = (toolCallId: string, childId: string | null) =>
          hostAny.onRequest(running.process, 'session/request_permission', {
            sessionId,
            toolCall: {
              toolCallId,
              kind: 'other',
              title: 'mlx_browser__browser_open',
              rawInput: {
                variant: 'MCPTool',
                tool_name: 'mlx_browser__browser_open',
                tool_input: { url: 'https://shop.example/' },
              },
              _meta: {
                'x.ai/tool': { version: 1, name: 'mlx_browser__browser_open', kind: 'other', namespace: 'mcp' },
              },
            },
            options: [
              { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
              { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
            ],
            _meta: {
              hookAsk: { hookName: running.browserGuardHook! },
              'x.ai/hookAsks': [running.browserGuardHook!],
              ...(childId === null
                ? {}
                : { 'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd } }),
            },
          });

        const askBash = (toolCallId: string, childId: string | null) =>
          hostAny.onRequest(running.process, 'session/request_permission', {
            sessionId,
            toolCall: {
              toolCallId,
              kind: 'execute',
              title: 'Execute `echo ok`',
              rawInput: { variant: 'Bash', command: 'echo ok', description: 'run', is_background: false },
              _meta: {
                'x.ai/tool': { version: 1, name: 'run_terminal_command', kind: 'execute', namespace: 'builtin' },
              },
            },
            options: [
              { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
              { optionId: 'reject-once', name: 'Deny', kind: 'reject_once' },
            ],
            _meta: {
              hookAsk: { hookName: running.guardHook! },
              'x.ai/hookAsks': [running.guardHook!],
              ...(childId === null
                ? {}
                : { 'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd } }),
            },
          });

        const emitSchedSpawned = (): void => {
          hostAny.onNotification(running.process, '_x.ai/session/update', {
            sessionId,
            update: {
              sessionUpdate: 'subagent_spawned',
              subagent_id: 'sub-sched',
              child_session_id: 'h-sched',
              parent_session_id: sessionId,
              description: 'Scheduled job',
            },
          });
        };
        const emitSchedFired = (): void => {
          hostAny.onNotification(running.process, '_x.ai/scheduled_task_fired', {
            sessionId,
            update: {
              sessionUpdate: 'scheduled_task_fired',
              task_id: 'sched-1',
              prompt: 'Scheduled job',
              human_schedule: 'every 5m',
              next_fire_at: '2026-11-25T14:10:00Z',
              subagent_id: 'sub-sched',
            },
          });
        };
        const emitSchedFinished = (): void => {
          hostAny.onNotification(running.process, '_x.ai/session/update', {
            sessionId,
            update: {
              sessionUpdate: 'subagent_finished',
              subagent_id: 'sub-sched',
              child_session_id: 'h-sched',
            },
          });
        };

        const openCall: BrowserCall = { tool: 'browser_open', url: 'https://shop.example/' };
        const turn = fake.host.startTurn(sessionId, 'fg-turn', { modelId: MODEL, cwd: fake.project });
        await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-child'));

        if (order === 'spawn-then-fired') {
          emitSchedSpawned();
          emitSchedFired();
          expect(fake.host.cancel(sessionId)).toBe(true);
        } else if (order === 'fired-then-spawn') {
          emitSchedFired();
          emitSchedSpawned();
          expect(fake.host.cancel(sessionId)).toBe(true);
        } else {
          emitSchedSpawned();
          expect(fake.host.cancel(sessionId)).toBe(true);
          emitSchedFired();
        }

        // Foreground turn and its own spawned child `h-child` are cancelled for both browser and tool permissions.
        expect((await askBrowser('call_fg_browser', null)).result).toEqual(CANCELLED);
        expect((await askBash('call_fg_bash', null)).result).toEqual(CANCELLED);
        expect((await askBrowser('call_child_browser', 'h-child')).result).toEqual(CANCELLED);
        expect((await askBash('call_child_bash', 'h-child')).result).toEqual(CANCELLED);
        expect(parseBrowserResultText((await askBroker(target, openCall, 'call_child_browser')).text)?.kind).toBe(
          'error',
        );

        // Unrelated scheduled helper `h-sched` keeps both its browser calls and tool permissions cleanly.
        expect((await askBash('call_sched_bash', 'h-sched')).result).toEqual(ALLOW);
        expect((await askBrowser('call_sched_browser', 'h-sched')).result).toEqual(ALLOW);
        expect(parseBrowserResultText((await askBroker(target, openCall, 'call_sched_browser')).text)?.kind).toBe(
          'page',
        );
        expect(mainOps).toEqual([{ owner: 'helper:h-sched', kind: 'open' }]);

        emitSchedFinished();
        writeFileSync(endChild, '');
        await until(() => fake.host.liveActivity(sessionId).agents.length === 0);
        writeFileSync(endTurn, '');
        await turn.done;
      } finally {
        await fake.close();
        await service.close();
      }
    }
  }, 30_000);

  it('Peek Stop on a scheduled helper tab also stops an overlapping foreground Work turn, while a subsequent turn can browse again', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-br-pstop-'));
    roots.push(dir);
    const brokerDir = join(dir, 'broker');
    mkdirSync(brokerDir, { recursive: true, mode: 0o700 });
    const endTurn1 = join(dir, 'end-turn-1');
    const endTurn2 = join(dir, 'end-turn-2');
    const listeners = new Set<(event: AgentTabEvent) => void>();
    const mainOps: Array<{ owner: string; kind: string }> = [];
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://shop.example/',
        title: 'Shop',
        loading: false,
        newDocument: true,
        urlChanged: true,
        titleChanged: true,
        target: null,
        picked: null,
        pressed: null,
        stayed: false,
        events: [],
      },
      walk: {
        doc: 'bbbbbbbbbbbbbbbb',
        vw: 1280,
        vh: 800,
        modal: null,
        cut: false,
        sections: [],
        items: [],
      },
      read: null,
      image: null,
    };
    const control: BrowserControl = {
      call: (_id, req) => {
        if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') {
          mainOps.push({ owner: req.owner, kind: req.op.kind });
        }
        return Promise.resolve({ reply: page, admitted: true, tab: 1 });
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: service,
      scenario: () =>
        scenario('work-always', [
          { match: 'fg-1', steps: [{ holdOn: endTurn1 }, ...END] },
          { match: 'fg-2', steps: [{ holdOn: endTurn2 }, ...END] },
        ]),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onNotification: (proc: unknown, method: string, params: unknown) => void;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const key = hostAny.sessions.get(sessionId)!.browserKey!;
      const target = { endpoint: service.endpoint, key };
      const hook = running.browserGuardHook!;
      const openCall: BrowserCall = { tool: 'browser_open', url: 'https://shop.example/' };

      const askOpen = (toolCallId: string, childId: string | null) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            title: 'mlx_browser__browser_open',
            kind: 'other',
            rawInput: {
              variant: 'MCPTool',
              tool_name: 'mlx_browser__browser_open',
              tool_input: { url: 'https://shop.example/' },
            },
            _meta: {
              'x.ai/tool': { version: 1, name: 'mlx_browser__browser_open', kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: hook },
            'x.ai/hookAsks': [hook],
            ...(childId === null
              ? {}
              : { 'x.ai/requester': { sessionId: childId, label: 'Scheduled', runId: null, cwd } }),
          },
        });

      // Scheduled helper fires while idle and opens the agent tab.
      hostAny.onNotification(running.process, '_x.ai/scheduled_task_fired', {
        sessionId,
        update: {
          sessionUpdate: 'scheduled_task_fired',
          task_id: 'sched-peek',
          prompt: 'Scheduled check',
          human_schedule: 'every 5m',
          next_fire_at: '2026-11-25T14:10:00Z',
          subagent_id: 'sub-sched-peek',
        },
      });
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_spawned',
          subagent_id: 'sub-sched-peek',
          child_session_id: 'h-sched-peek',
          parent_session_id: sessionId,
          description: 'Scheduled check',
        },
      });
      expect((await askOpen('call_sched_open', 'h-sched-peek')).result).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_sched_open')).text)?.kind).toBe('page');
      expect(mainOps).toEqual([{ owner: 'helper:h-sched-peek', kind: 'open' }]);

      // An unrelated foreground turn starts (has NOT browsed yet), then the user clicks Peek Stop.
      const turn1 = fake.host.startTurn(sessionId, 'fg-1', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.turnState(sessionId)?.phase === 'running');
      for (const listener of listeners) {
        listener({ conv: sessionId, kind: 'stop', gen: 1, owners: ['helper:h-sched-peek'] });
      }

      // The overlapping foreground turn is also stopped and cannot reopen the tab in the same turn.
      const fgReply = await askOpen('call_fg1_open', null);
      expect(fgReply.result).toMatchObject({ outcome: { outcome: 'selected', optionId: 'reject-once' } });
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_fg1_open')).text)?.kind).toBe('error');
      expect(mainOps).toHaveLength(1);

      // Finish the scheduled helper and turn 1; turn 2 can browse cleanly again.
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_finished',
          subagent_id: 'sub-sched-peek',
          child_session_id: 'h-sched-peek',
        },
      });
      writeFileSync(endTurn1, '');
      await turn1.done;

      const turn2 = fake.host.startTurn(sessionId, 'fg-2', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.turnState(sessionId)?.phase === 'running');
      expect((await askOpen('call_fg2_open', null)).result).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_fg2_open')).text)?.kind).toBe('page');
      expect(mainOps).toHaveLength(2);
      writeFileSync(endTurn2, '');
      await turn2.done;
    } finally {
      await fake.close();
      await service.close();
    }
  }, 30_000);

  it('retained schedule firing during an active rewind cannot approve shell/edit/browser tools, and closing an idle tab stops a live helper that has not yet browsed', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-br-r11-'));
    roots.push(dir);
    const brokerDir = join(dir, 'broker');
    mkdirSync(brokerDir, { recursive: true, mode: 0o700 });
    const endTurn1 = join(dir, 'end-turn-1');
    const endTurn2 = join(dir, 'end-turn-2');
    const endHelper = join(dir, 'end-helper');
    const listeners = new Set<(event: AgentTabEvent) => void>();
    const mainOps: Array<{ owner: string; kind: string }> = [];
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://shop.example/',
        title: 'Shop',
        loading: false,
        newDocument: true,
        urlChanged: true,
        titleChanged: true,
        target: null,
        picked: null,
        pressed: null,
        stayed: false,
        events: [],
      },
      walk: { doc: 'bbbbbbbbbbbbbbbb', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items: [] },
      read: null,
      image: null,
    };
    const control: BrowserControl = {
      call: (_id, req) => {
        if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') {
          mainOps.push({ owner: req.owner, kind: req.op.kind });
        }
        return Promise.resolve({ reply: page, admitted: true, tab: 1 });
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: service,
      scenario: () =>
        scenario('work-always', [
          {
            match: 't1',
            steps: [
              { helper: { child: 'h-idle-bg', description: 'Bg helper', wake: false, endOn: endHelper } },
              { holdOn: endTurn1 },
              ...END,
            ],
          },
          { match: 't2', steps: [{ holdOn: endTurn2 }, ...END] },
        ]),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; guardHook: string | null; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null; op: unknown }>;
        onNotification: (proc: unknown, method: string, params: unknown) => void;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const session = hostAny.sessions.get(sessionId)!;
      const key = session.browserKey!;
      const target = { endpoint: service.endpoint, key };
      const openCall: BrowserCall = { tool: 'browser_open', url: 'https://shop.example/' };

      const askOpen = (toolCallId: string, childId: string | null) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            title: 'mlx_browser__browser_open',
            kind: 'other',
            rawInput: {
              variant: 'MCPTool',
              tool_name: 'mlx_browser__browser_open',
              tool_input: { url: 'https://shop.example/' },
            },
            _meta: {
              'x.ai/tool': { version: 1, name: 'mlx_browser__browser_open', kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.browserGuardHook! },
            'x.ai/hookAsks': [running.browserGuardHook!],
            ...(childId === null ? {} : { 'x.ai/requester': { sessionId: childId, label: 'Bg', runId: null, cwd } }),
          },
        });
      const askBash = (toolCallId: string, childId: string) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'execute',
            title: 'Execute `echo ok`',
            rawInput: { variant: 'Bash', command: 'echo ok', description: 'run', is_background: false },
            _meta: { 'x.ai/tool': { version: 1, name: 'run_terminal_command', kind: 'execute', namespace: 'builtin' } },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.guardHook! },
            'x.ai/hookAsks': [running.guardHook!],
            'x.ai/requester': { sessionId: childId, label: 'Scheduled', runId: null, cwd },
          },
        });

      // Part 1: Turn 1 opens the tab and finishes, leaving `h-idle-bg` live without having browsed yet.
      const turn1 = fake.host.startTurn(sessionId, 't1', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-idle-bg'));
      expect((await askOpen('call_t1_open', null)).result).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_t1_open')).text)?.kind).toBe('page');
      writeFileSync(endTurn1, '');
      await turn1.done;

      // User closes the now-idle agent tab (owners: []).
      for (const listener of listeners) {
        listener({ conv: sessionId, kind: 'closed', gen: 1, owners: [] });
      }
      // `h-idle-bg` cannot recreate the closed tab in Work Bypass.
      expect((await askOpen('call_bg_reopen', 'h-idle-bg')).result).toEqual(ALLOW);
      const bgReopen = parseBrowserResultText((await askBroker(target, openCall, 'call_bg_reopen')).text);
      expect(bgReopen).toMatchObject({ kind: 'error', code: 'stopped', reason: 'the tab was closed' });
      expect(mainOps).toHaveLength(1);

      writeFileSync(endHelper, '');
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);

      // Part 2: A retained schedule fires while a rewind op holds `session.op`.
      session.op = { kind: 'rewind', stopping: false, sent: false };
      hostAny.onNotification(running.process, '_x.ai/scheduled_task_fired', {
        sessionId,
        update: {
          sessionUpdate: 'scheduled_task_fired',
          task_id: 'sched-rewind',
          prompt: 'Scheduled write',
          human_schedule: 'every 5m',
          next_fire_at: '2026-11-25T14:10:00Z',
          subagent_id: 'sub-sched-rewind',
        },
      });
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_spawned',
          subagent_id: 'sub-sched-rewind',
          child_session_id: 'h-sched-rewind',
          parent_session_id: sessionId,
          description: 'Scheduled write',
        },
      });
      expect((await askBash('call_sched_rewind_bash', 'h-sched-rewind')).result).toEqual(CANCELLED);
      expect((await askOpen('call_sched_rewind_open', 'h-sched-rewind')).result).toEqual(CANCELLED);
      session.op = null;
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_finished',
          subagent_id: 'sub-sched-rewind',
          child_session_id: 'h-sched-rewind',
        },
      });

      // Next turn can browse cleanly again.
      const turn2 = fake.host.startTurn(sessionId, 't2', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.turnState(sessionId)?.phase === 'running');
      expect((await askOpen('call_t2_open', null)).result).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_t2_open')).text)?.kind).toBe('page');
      expect(mainOps).toHaveLength(2);
      writeFileSync(endTurn2, '');
      await turn2.done;
    } finally {
      await fake.close();
      await service.close();
    }
  }, 30_000);

  it('foreground helpers share their spawning turn 50-step budget and keep their own count if they outlive it, while scheduled helpers stay separate', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-helper-budget-'));
    roots.push(gates);
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlx-b-'));
    roots.push(brokerDir);
    const endTurn1 = join(gates, 'end-turn-1');
    const endFgHelper = join(gates, 'end-fg-helper');
    const endTurn2 = join(gates, 'end-turn-2');
    const endBgHelper = join(gates, 'end-bg-helper');
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://docs.example/',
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
      },
      walk: { doc: 'cccccccccccccccc', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items: [] },
      read: null,
      image: null,
    };
    const control: BrowserControl = {
      call: () => Promise.resolve({ reply: page, admitted: true, tab: 1 }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: service,
      scenario: () =>
        scenario('work-always', [
          {
            match: 't1',
            steps: [
              { helper: { child: 'h-fg', description: 'Foreground helper', wake: false, endOn: endFgHelper } },
              { holdOn: endTurn1 },
              ...END,
            ],
          },
          {
            match: 't2',
            steps: [
              { helper: { child: 'h-bg', description: 'Background helper', wake: false, endOn: endBgHelper } },
              { holdOn: endTurn2 },
              ...END,
            ],
          },
        ]),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onNotification: (proc: unknown, method: string, params: unknown) => void;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const session = hostAny.sessions.get(sessionId)!;
      const target = { endpoint: service.endpoint, key: session.browserKey! };
      const snapCall: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
      const askSnap = (toolCallId: string, childId: string | null) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            title: 'mlx_browser__browser_snapshot',
            kind: 'other',
            rawInput: {
              variant: 'MCPTool',
              tool_name: 'mlx_browser__browser_snapshot',
              tool_input: {},
            },
            _meta: {
              'x.ai/tool': { version: 1, name: 'mlx_browser__browser_snapshot', kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.browserGuardHook! },
            'x.ai/hookAsks': [running.browserGuardHook!],
            ...(childId === null
              ? {}
              : { 'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd } }),
          },
        });

      // Part 1: Turn 1 (30 steps) + foreground helper (20 steps) exhaust the shared 50-step Work budget.
      const turn1 = fake.host.startTurn(sessionId, 't1', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-fg'));
      for (let i = 0; i < 30; i += 1) {
        const callId = `call_t1_snap_${String(i)}`;
        expect((await askSnap(callId, null)).result).toEqual(ALLOW);
        expect(parseBrowserResultText((await askBroker(target, snapCall, callId)).text)?.kind).toBe('page');
      }
      for (let i = 0; i < 20; i += 1) {
        const callId = `call_fg_snap_${String(i)}`;
        expect((await askSnap(callId, 'h-fg')).result).toEqual(ALLOW);
        expect(parseBrowserResultText((await askBroker(target, snapCall, callId)).text)?.kind).toBe('page');
      }
      // Step 51 from either the helper or the parent turn hits step-limit.
      expect((await askSnap('call_fg_over', 'h-fg')).result).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, snapCall, 'call_fg_over')).text)).toMatchObject({
        kind: 'error',
        code: 'step-limit',
      });
      expect((await askSnap('call_t1_over', null)).result).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, snapCall, 'call_t1_over')).text)).toMatchObject({
        kind: 'error',
        code: 'step-limit',
      });

      // An independent scheduled helper firing during the exhausted turn keeps its own budget.
      hostAny.onNotification(running.process, '_x.ai/scheduled_task_fired', {
        sessionId,
        update: {
          sessionUpdate: 'scheduled_task_fired',
          task_id: 'sched-budget',
          prompt: 'Scheduled check',
          human_schedule: 'every 5m',
          next_fire_at: '2026-11-25T14:10:00Z',
          subagent_id: 'sub-sched-budget',
        },
      });
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_spawned',
          subagent_id: 'sub-sched-budget',
          child_session_id: 'h-sched-budget',
          parent_session_id: sessionId,
          description: 'Scheduled check',
        },
      });
      expect((await askSnap('call_sched_ok', 'h-sched-budget')).result).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, snapCall, 'call_sched_ok')).text)?.kind).toBe('page');
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_finished',
          subagent_id: 'sub-sched-budget',
          child_session_id: 'h-sched-budget',
        },
      });
      writeFileSync(endFgHelper, '');
      writeFileSync(endTurn1, '');
      await turn1.done;
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);

      // Part 2: A helper that uses 40 steps during Turn 2 and outlives Turn 2 keeps those 40 steps (only 10 left).
      const turn2 = fake.host.startTurn(sessionId, 't2', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-bg'));
      for (let i = 0; i < 40; i += 1) {
        const callId = `call_bg_pre_${String(i)}`;
        expect((await askSnap(callId, 'h-bg')).result).toEqual(ALLOW);
        expect(parseBrowserResultText((await askBroker(target, snapCall, callId)).text)?.kind).toBe('page');
      }
      writeFileSync(endTurn2, '');
      await turn2.done;
      for (let i = 0; i < 10; i += 1) {
        const callId = `call_bg_post_${String(i)}`;
        expect((await askSnap(callId, 'h-bg')).result).toEqual(ALLOW);
        expect(parseBrowserResultText((await askBroker(target, snapCall, callId)).text)?.kind).toBe('page');
      }
      expect((await askSnap('call_bg_over', 'h-bg')).result).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, snapCall, 'call_bg_over')).text)).toMatchObject({
        kind: 'error',
        code: 'step-limit',
      });
      writeFileSync(endBgHelper, '');
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);
    } finally {
      await fake.close();
      await service.close();
    }
  }, 30_000);

  it('interrupted Work turn cancels its spawned helper even without cancelTurn while preserving independent scheduled helpers', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-interrupted-helper-'));
    roots.push(gates);
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlx-bi-'));
    roots.push(brokerDir);
    const endFgHelper = join(gates, 'end-fg-helper');
    const endTurn1 = join(gates, 'end-turn-1');
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://docs.example/',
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
      },
      walk: { doc: 'dddddddddddddddd', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items: [] },
      read: null,
      image: null,
    };
    const control: BrowserControl = {
      call: () => Promise.resolve({ reply: page, admitted: true, tab: 1 }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: service,
      scenario: () =>
        scenario('work-always', [
          {
            match: 't1',
            steps: [
              { helper: { child: 'h-int-fg', description: 'Fg helper', wake: false, endOn: endFgHelper } },
              { holdOn: endTurn1 },
              { end: { stopReason: 'cancelled' } },
            ],
          },
        ]),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; guardHook: string | null; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onNotification: (proc: unknown, method: string, params: unknown) => void;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const askBash = (toolCallId: string, childId: string) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'execute',
            title: 'Execute `echo ok`',
            rawInput: { variant: 'Bash', command: 'echo ok', description: 'run', is_background: false },
            _meta: { 'x.ai/tool': { version: 1, name: 'run_terminal_command', kind: 'execute', namespace: 'builtin' } },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.guardHook! },
            'x.ai/hookAsks': [running.guardHook!],
            'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd },
          },
        });
      const askSnap = (toolCallId: string, childId: string) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            title: 'mlx_browser__browser_snapshot',
            kind: 'other',
            rawInput: { variant: 'MCPTool', tool_name: 'mlx_browser__browser_snapshot', tool_input: {} },
            _meta: {
              'x.ai/tool': { version: 1, name: 'mlx_browser__browser_snapshot', kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.browserGuardHook! },
            'x.ai/hookAsks': [running.browserGuardHook!],
            'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd },
          },
        });

      const turn1 = fake.host.startTurn(sessionId, 't1', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-int-fg'));

      // Fire an independent scheduled helper during the same turn.
      hostAny.onNotification(running.process, '_x.ai/scheduled_task_fired', {
        sessionId,
        update: {
          sessionUpdate: 'scheduled_task_fired',
          task_id: 'sched-int',
          prompt: 'Scheduled check',
          human_schedule: 'every 5m',
          next_fire_at: '2026-11-25T14:10:00Z',
          subagent_id: 'sub-sched-int',
        },
      });
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_spawned',
          subagent_id: 'sub-sched-int',
          child_session_id: 'h-sched-int',
          parent_session_id: sessionId,
          description: 'Scheduled check',
        },
      });

      // Turn 1 ends via agent-reported `cancelled` (no `cancelTurn` call from host -> `interrupted`).
      writeFileSync(endTurn1, '');
      expect((await turn1.done).outcome).toBe('interrupted');

      // Surviving helper spawned by the interrupted turn is rejected for both Bash and browser calls.
      expect((await askBash('call_int_fg_bash', 'h-int-fg')).result).toEqual(CANCELLED);
      expect((await askSnap('call_int_fg_snap', 'h-int-fg')).result).toEqual(CANCELLED);

      // Independent scheduled helper is unaffected.
      expect((await askBash('call_int_sched_bash', 'h-sched-int')).result).toEqual(ALLOW);
      expect((await askSnap('call_int_sched_snap', 'h-sched-int')).result).toEqual(ALLOW);

      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_finished',
          subagent_id: 'sub-sched-int',
          child_session_id: 'h-sched-int',
        },
      });
      writeFileSync(endFgHelper, '');
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);
    } finally {
      await fake.close();
      await service.close();
    }
  }, 30_000);

  it('vision model switch in one Work conversation defers soft retirement while another conversation runs rewindPreview', async () => {
    const VISION = 'qwen3.5-vl';
    const root = mkdtempSync(join(tmpdir(), 'mlx-browser-preview-hold-'));
    roots.push(root);
    const project = join(root, 'project');
    const userHome = join(root, 'home');
    const agentHome = join(root, 'agent-home');
    mkdirSync(project, { recursive: true });
    mkdirSync(userHome, { recursive: true });
    mkdirSync(agentHome, { recursive: true });
    const paths = chatPaths(join(root, 'chat'));
    const recordTo = join(root, 'record.jsonl');
    const scenarioPath = join(root, 'scenario.json');
    const base = readScenario('work-always');
    (base.session as Json).mcpServers = 1;
    (base.initialize as Json).models = [
      { modelId: MODEL, totalContextTokens: 32768 },
      { modelId: VISION, totalContextTokens: 65536 },
    ];
    (base as Json).faults = { delayMs: { '_x.ai/rewind/execute': 250 } };
    writeFileSync(scenarioPath, JSON.stringify({ ...base, prompts: [{ match: '', steps: END }], recordTo }));
    const engine = await startFakeEngine();
    const { source } = fakeBrowser();
    const host = new AgentHost({
      mode: 'work',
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
          models: [
            endpointModel(MODEL, `/models/${MODEL}`),
            { ...endpointModel(VISION, `/models/${VISION}`), images: true },
          ],
        }),
      providers: noProviders(),
      clientVersion: '0.0.0-test',
      chatSkills: { help: 'TEST CHAT HELP', web: 'TEST CHAT WEB' },
      webServer: { command: process.execPath, script: join(root, 'no-server.js') },
      baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: userHome },
      agentHome,
      homeDir: userHome,
      username: 'tester',
      timings: { stopEofMs: 300, stopTermMs: 300 },
      browser: source,
      browserServer: { command: process.execPath, script: join(root, 'no-browser.js') },
      modelImages: (id: string) => Promise.resolve(id === VISION),
      tempRoots: [],
    });
    try {
      const convA = await host.createSession({ modelId: MODEL, cwd: project });
      const convB = await host.createSession({ modelId: MODEL, cwd: project });
      expect((await host.startTurn(convA.sessionId, 'first', { modelId: MODEL, cwd: project }).done).outcome).toBe(
        'completed',
      );
      // Start delayed rewindPreview on convA, then immediately flip convB to a vision model.
      const previewPromise = host.rewindPreview(convA.sessionId, { modelId: MODEL, cwd: project }, 0);
      await host.setModel(convB.sessionId, VISION);
      // Shared Work process stays alive while convA's rewindPreview completes.
      expect(host.modeState().state).toBe('ready');
      const preview = await previewPromise;
      expect('files' in preview || 'refused' in preview).toBe(true);
      // Once rewindPreview finishes, the deferred soft browser-images retirement runs cleanly.
      await until(() => host.modeState().state === 'stopped');
    } finally {
      await host.close();
      await engine.close();
    }
  }, 30_000);

  it('terminal Deny on a foreground Work turn immediately blocks and cancels its spawned helpers while keeping completed-turn and scheduled helpers eligible', async () => {
    const gates = mkdtempSync(join(tmpdir(), 'mlx-browser-deny-helper-'));
    roots.push(gates);
    const brokerDir = mkdtempSync(join(tmpdir(), 'mlx-bd-'));
    roots.push(brokerDir);
    const endCompletedHelper = join(gates, 'end-completed-helper');
    const endDeniedHelper = join(gates, 'end-denied-helper');
    const endTurn2 = join(gates, 'end-turn-2');
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://docs.example/',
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
      },
      walk: { doc: 'eeeeeeeeeeeeeeee', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items: [] },
      read: null,
      image: null,
    };
    const control: BrowserControl = {
      call: () => Promise.resolve({ reply: page, admitted: true, tab: 1 }),
      abort: () => {},
      onEvent: () => () => {},
    };
    const service = new BrowserService({ dir: brokerDir, control });
    let mode: 'ask' | 'auto' | 'bypass' = 'ask';
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => mode, watched: () => true },
      browser: service,
      scenario: () =>
        scenario('work-always', [
          {
            match: 't1',
            steps: [
              { helper: { child: 'h-ok-bg', description: 'Bg helper', wake: false, endOn: endCompletedHelper } },
              ...END,
            ],
          },
          {
            match: 't2',
            steps: [
              { helper: { child: 'h-deny-fg', description: 'Fg helper', wake: false, endOn: endDeniedHelper } },
              { holdOn: endTurn2 },
              { end: { stopReason: 'cancelled' } },
            ],
          },
        ]),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; guardHook: string | null; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onNotification: (proc: unknown, method: string, params: unknown) => void;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const askBash = (toolCallId: string, childId: string | null) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            kind: 'execute',
            title: 'Execute `echo ok`',
            rawInput: { variant: 'Bash', command: 'echo ok', description: 'run', is_background: false },
            _meta: { 'x.ai/tool': { version: 1, name: 'run_terminal_command', kind: 'execute', namespace: 'builtin' } },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: running.guardHook! },
            'x.ai/hookAsks': [running.guardHook!],
            ...(childId === null
              ? {}
              : { 'x.ai/requester': { sessionId: childId, label: 'Helper', runId: null, cwd } }),
          },
        });

      // Turn 1 completes normally, leaving `h-ok-bg` running in the background.
      expect((await fake.host.startTurn(sessionId, 't1', { modelId: MODEL, cwd: fake.project }).done).outcome).toBe(
        'completed',
      );
      expect(fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-ok-bg')).toBe(true);

      // Turn 2 spawns `h-deny-fg` and opens a permission card for the parent turn in Ask mode.
      const turn2 = fake.host.startTurn(sessionId, 't2', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.liveActivity(sessionId).agents.some((a) => a.childId === 'h-deny-fg'));

      // Also fire an independent scheduled helper during Turn 2.
      hostAny.onNotification(running.process, '_x.ai/scheduled_task_fired', {
        sessionId,
        update: {
          sessionUpdate: 'scheduled_task_fired',
          task_id: 'sched-deny',
          prompt: 'Scheduled check',
          human_schedule: 'every 5m',
          next_fire_at: '2026-11-25T14:10:00Z',
          subagent_id: 'sub-sched-deny',
        },
      });
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_spawned',
          subagent_id: 'sub-sched-deny',
          child_session_id: 'h-sched-deny',
          parent_session_id: sessionId,
          description: 'Scheduled check',
        },
      });

      // Open a permission card for the helper itself AND a second sibling card for the same helper.
      const helperAsk = askBash('call_helper_deny', 'h-deny-fg');
      const siblingAsk = askBash('call_helper_sibling', 'h-deny-fg');
      await until(() => fake.interactions.filter((i) => i.interaction.kind === 'permission').length === 2);
      const helperCard = fake.interactions.find(
        (i) => i.interaction.kind === 'permission' && i.interaction.toolCallId === 'call_helper_deny',
      )!.interaction;

      // User presses plain Deny on the helper's own card, then switches to Bypass.
      fake.host.answer(sessionId, helperCard.id, 'reject-once');
      // The answered helper card receives the selected `reject-once` outcome (NOT swallowed as `cancelled`),
      // while the sibling card is immediately cancelled.
      expect((await helperAsk).result).toEqual({
        outcome: { outcome: 'selected', optionId: 'reject-once' },
      });
      expect((await siblingAsk).result).toEqual(CANCELLED);
      mode = 'bypass';

      // Immediately after Deny (before Turn 2 even finishes), `h-deny-fg` is rejected in Bypass.
      expect((await askBash('call_fg_during_deny', 'h-deny-fg')).result).toEqual(CANCELLED);

      // Finish Turn 2 (`outcome: 'denied'`).
      writeFileSync(endTurn2, '');
      expect((await turn2.done).outcome).toBe('denied');

      // After Turn 2 finishes, `h-deny-fg` remains rejected, while `h-ok-bg` and `h-sched-deny` still run.
      expect((await askBash('call_fg_after_deny', 'h-deny-fg')).result).toEqual(CANCELLED);
      expect((await askBash('call_bg_ok', 'h-ok-bg')).result).toEqual(ALLOW);
      expect((await askBash('call_sched_ok', 'h-sched-deny')).result).toEqual(ALLOW);

      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: {
          sessionUpdate: 'subagent_finished',
          subagent_id: 'sub-sched-deny',
          child_session_id: 'h-sched-deny',
        },
      });
      writeFileSync(endCompletedHelper, '');
      writeFileSync(endDeniedHelper, '');
      await until(() => fake.host.liveActivity(sessionId).agents.length === 0);
    } finally {
      await fake.close();
      await service.close();
    }
  }, 30_000);

  it('Peek Stop while a workflow run owns the tab stops an overlapping foreground Work turn, closes its browser card, and blocks Bypass reopen until the next turn', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-br-pstop-run-'));
    roots.push(dir);
    const brokerDir = join(dir, 'broker');
    mkdirSync(brokerDir, { recursive: true, mode: 0o700 });
    const endTurn1 = join(dir, 'end-turn-1');
    const endTurn2 = join(dir, 'end-turn-2');
    const listeners = new Set<(event: AgentTabEvent) => void>();
    const mainOps: Array<{ owner: string; kind: string }> = [];
    let mode: 'ask' | 'bypass' = 'bypass';
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://shop.example/',
        title: 'Shop',
        loading: false,
        newDocument: true,
        urlChanged: true,
        titleChanged: true,
        target: null,
        picked: null,
        pressed: null,
        stayed: false,
        events: [],
      },
      walk: {
        doc: 'cccccccccccccccc',
        vw: 1280,
        vh: 800,
        modal: null,
        cut: false,
        sections: [],
        items: [
          {
            t: 'c',
            ref: 1,
            role: 'button',
            name: 'Buy',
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
    };
    const control: BrowserControl = {
      call: (_id, req) => {
        if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') {
          mainOps.push({ owner: req.owner, kind: req.op.kind });
        }
        return Promise.resolve({ reply: page, admitted: true, tab: 1 });
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => mode, watched: () => true },
      browser: service,
      scenario: () =>
        scenario('work-always', [
          { match: 'fg-1', steps: [{ holdOn: endTurn1 }, ...END] },
          { match: 'fg-2', steps: [{ holdOn: endTurn2 }, ...END] },
        ]),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onNotification: (proc: unknown, method: string, params: unknown) => void;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const key = hostAny.sessions.get(sessionId)!.browserKey!;
      const target = { endpoint: service.endpoint, key };
      const hook = running.browserGuardHook!;
      const openCall: BrowserCall = { tool: 'browser_open', url: 'https://shop.example/' };

      const askBrowser = (
        toolCallId: string,
        tool: 'browser_open' | 'browser_click',
        toolInput: Record<string, unknown>,
        requester: { sessionId: string; label: string; runId: string | null; cwd: string } | null,
      ) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            title: `mlx_browser__${tool}`,
            kind: 'other',
            rawInput: {
              variant: 'MCPTool',
              tool_name: `mlx_browser__${tool}`,
              tool_input: toolInput,
            },
            _meta: {
              'x.ai/tool': { version: 1, name: `mlx_browser__${tool}`, kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: hook },
            'x.ai/hookAsks': [hook],
            ...(requester === null ? {} : { 'x.ai/requester': requester }),
          },
        });

      // Workflow run `r1` becomes active and opens the agent tab.
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: { sessionUpdate: 'workflow_updated', run_id: 'r1', revision: 1, name: 'research', status: 'active' },
      });
      expect(
        (
          await askBrowser(
            'call_run_open',
            'browser_open',
            { url: 'https://shop.example/' },
            { sessionId: 'h-run-1', label: 'Run worker', runId: 'r1', cwd },
          )
        ).result,
      ).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_run_open')).text)?.kind).toBe('page');
      expect(mainOps).toEqual([{ owner: 'run:r1', kind: 'open' }]);

      // Foreground Work turn opens a browser click card in Ask mode while `run:r1` owns the tab.
      mode = 'ask';
      const turn1 = fake.host.startTurn(sessionId, 'fg-1', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.turnState(sessionId)?.phase === 'running');
      const fgClick = askBrowser('call_fg1_click', 'browser_click', { ref: 'e1' }, null);
      await cardCount(fake, 1);
      const clickCard = browserCard(fake, 0);
      expect(clickCard).toMatchObject({ ask: 'act', action: 'Click "Buy"' });

      // User clicks Peek Stop (`kind: 'stop'`, `reason: null`) while `run:r1` owns the tab.
      for (const listener of listeners) {
        listener({ conv: sessionId, kind: 'stop', gen: 1, owners: ['run:r1'] });
      }

      // The overlapping foreground turn's browser card closes with BROWSER_STOPPED_NOTE.
      expect((await fgClick).result).toEqual(denied(BROWSER_STOPPED_NOTE));
      expect(fake.closed).toEqual([{ sessionId, id: clickCard.id, reason: 'cancelled' }]);
      expect(fake.webDenied).toContain(BROWSER_STOPPED_NOTE);

      // Even after switching to Bypass, the stopped foreground turn cannot reopen the tab.
      mode = 'bypass';
      expect(
        (await askBrowser('call_fg1_reopen', 'browser_open', { url: 'https://shop.example/' }, null)).result,
      ).toEqual(denied(BROWSER_STOPPED_NOTE));
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_fg1_reopen')).text)?.kind).toBe('error');
      expect(mainOps).toHaveLength(1);

      // End `r1` and turn 1; turn 2 can browse cleanly again.
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: { sessionUpdate: 'workflow_updated', run_id: 'r1', revision: 2, name: 'research', status: 'completed' },
      });
      writeFileSync(endTurn1, '');
      await turn1.done;

      const turn2 = fake.host.startTurn(sessionId, 'fg-2', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.turnState(sessionId)?.phase === 'running');
      expect(
        (await askBrowser('call_fg2_open', 'browser_open', { url: 'https://shop.example/' }, null)).result,
      ).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_fg2_open')).text)?.kind).toBe('page');
      expect(mainOps).toHaveLength(2);
      writeFileSync(endTurn2, '');
      await turn2.done;
    } finally {
      await fake.close();
      await service.close();
    }
  }, 30_000);

  it('Peek Stop while a foreground Work turn owns the tab also stops an overlapping live workflow run in session.runs', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-br-pstop-fg-run-'));
    roots.push(dir);
    const brokerDir = join(dir, 'broker');
    mkdirSync(brokerDir, { recursive: true, mode: 0o700 });
    const endTurn1 = join(dir, 'end-turn-1');
    const listeners = new Set<(event: AgentTabEvent) => void>();
    const mainOps: Array<{ owner: string; kind: string }> = [];
    const page: AgentTabReply = {
      ok: true,
      page: {
        url: 'https://shop.example/',
        title: 'Shop',
        loading: false,
        newDocument: true,
        urlChanged: true,
        titleChanged: true,
        target: null,
        picked: null,
        pressed: null,
        stayed: false,
        events: [],
      },
      walk: {
        doc: 'dddddddddddddddd',
        vw: 1280,
        vh: 800,
        modal: null,
        cut: false,
        sections: [],
        items: [],
      },
      read: null,
      image: null,
    };
    const control: BrowserControl = {
      call: (_id, req) => {
        if (req.op.kind !== 'release' && req.op.kind !== 'end' && req.op.kind !== 'close') {
          mainOps.push({ owner: req.owner, kind: req.op.kind });
        }
        return Promise.resolve({ reply: page, admitted: true, tab: 1 });
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const service = new BrowserService({ dir: brokerDir, control });
    const fake = await browserFake({
      mode: 'work',
      permission: { modeOf: () => 'bypass', watched: () => true },
      browser: service,
      scenario: () => scenario('work-always', [{ match: 'fg-1', steps: [{ holdOn: endTurn1 }, ...END] }]),
    });
    try {
      service.attach({
        session: (k) => {
          const found = fake.host.browserSession(k);
          return found === null ? null : { conv: found.conv, images: false };
        },
        allowsOpen: () => true,
        ledgerAdd: () => {},
        holdCap: (k, o, on) => fake.host.browserHoldCap(k, o, on),
        stopped: (k, o, reason) => fake.host.browserStopped(k, o, reason),
        tabClosed: (conv) => fake.host.browserTabClosed(conv),
      });
      const { sessionId } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
      const cwd = realpathSync(fake.project);
      const hostAny = fake.host as unknown as {
        running: { process: unknown; browserGuardHook: string | null } | null;
        sessions: Map<string, { browserKey: string | null }>;
        onNotification: (proc: unknown, method: string, params: unknown) => void;
        onRequest: (proc: unknown, method: string, params: unknown) => Promise<{ result: unknown }>;
      };
      const running = hostAny.running!;
      const key = hostAny.sessions.get(sessionId)!.browserKey!;
      const target = { endpoint: service.endpoint, key };
      const hook = running.browserGuardHook!;
      const openCall: BrowserCall = { tool: 'browser_open', url: 'https://shop.example/' };

      const askOpen = (
        toolCallId: string,
        requester: { sessionId: string; label: string; runId: string | null; cwd: string } | null,
      ) =>
        hostAny.onRequest(running.process, 'session/request_permission', {
          sessionId,
          toolCall: {
            toolCallId,
            title: 'mlx_browser__browser_open',
            kind: 'other',
            rawInput: {
              variant: 'MCPTool',
              tool_name: 'mlx_browser__browser_open',
              tool_input: { url: 'https://shop.example/' },
            },
            _meta: {
              'x.ai/tool': { version: 1, name: 'mlx_browser__browser_open', kind: 'other', namespace: 'mcp' },
            },
          },
          options: [
            { optionId: 'allow-once', name: 'Allow once', kind: 'allow_once' },
            { optionId: 'reject-once', name: 'Reject', kind: 'reject_once' },
          ],
          _meta: {
            hookAsk: { hookName: hook },
            'x.ai/hookAsks': [hook],
            ...(requester === null ? {} : { 'x.ai/requester': requester }),
          },
        });

      // Workflow run `r1` is live in `session.runs` (has NOT browsed yet), while foreground turn `turn1` opens the tab.
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: { sessionUpdate: 'workflow_updated', run_id: 'r1', revision: 1, name: 'research', status: 'active' },
      });
      const turn1 = fake.host.startTurn(sessionId, 'fg-1', { modelId: MODEL, cwd: fake.project });
      await until(() => fake.host.turnState(sessionId)?.phase === 'running');
      const turn1Id = fake.host.turnState(sessionId)!.turnId;
      expect((await askOpen('call_fg1_open', null)).result).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_fg1_open')).text)?.kind).toBe('page');
      expect(mainOps).toEqual([{ owner: turn1Id, kind: 'open' }]);

      // User clicks Peek Stop (`kind: 'stop'`, `reason: null`) while the foreground turn owns the tab.
      for (const listener of listeners) {
        listener({ conv: sessionId, kind: 'stop', gen: 1, owners: [turn1Id] });
      }

      // The overlapping live workflow run `r1` is also stopped and cannot open the tab at the broker.
      expect(
        (await askOpen('call_run1_open', { sessionId: 'h-run-1', label: 'Run worker', runId: 'r1', cwd })).result,
      ).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_run1_open')).text)).toMatchObject({
        kind: 'error',
        code: 'stopped',
      });
      expect(mainOps).toHaveLength(1);

      // Finish `r1` and turn 1; a fresh run `r2` can browse cleanly.
      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: { sessionUpdate: 'workflow_updated', run_id: 'r1', revision: 2, name: 'research', status: 'completed' },
      });
      writeFileSync(endTurn1, '');
      await turn1.done;

      hostAny.onNotification(running.process, '_x.ai/session/update', {
        sessionId,
        update: { sessionUpdate: 'workflow_updated', run_id: 'r2', revision: 1, name: 'next', status: 'active' },
      });
      expect(
        (await askOpen('call_run2_open', { sessionId: 'h-run-2', label: 'Run worker', runId: 'r2', cwd })).result,
      ).toEqual(ALLOW);
      expect(parseBrowserResultText((await askBroker(target, openCall, 'call_run2_open')).text)?.kind).toBe('page');
      expect(mainOps).toHaveLength(2);
    } finally {
      await fake.close();
      await service.close();
    }
  }, 30_000);
});
