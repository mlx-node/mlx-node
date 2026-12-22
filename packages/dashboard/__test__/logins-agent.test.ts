/**
 * How `mlx_logins` reaches the agent: the Chat and Work session params with and without it (the server entry, the
 * rules, and the pinned tool timeout, kept by `session/load`), the Chat guard's server count, Chat approving the two
 * tools in both call shapes, Work allowing them once with no card and never with an "always" option, and each
 * session's key: issued at create and load, revoked when the create fails, the agent exits, a load replaces it, or
 * the session goes.
 */

import { realpathSync } from 'node:fs';

import { describe, expect, it } from 'vite-plus/test';

import { readPermissionRequest, type PermissionRequest } from '../src/chat/acp/messages.js';
import { decideChatPermission, loginsCall, workLoginsAnswer } from '../src/chat/agent/permissions.js';
import {
  chatPrompt,
  chatSessionParams,
  gmailChatRules,
  loadSessionParams,
  LOGINS_SERVER_NAME,
  LOGINS_TOOL_KEYS,
  LOGINS_TOOL_TIMEOUT_MS,
  loginsChatRules,
  loginsWorkRules,
  NO_WEB,
  WORK_GUARD_PREFIX,
  workGuardHookName,
  workSessionParams,
  type ChatWebEnv,
} from '../src/chat/agent/profiles.js';
import { readToolInputText, webInputKeys } from '../src/chat/agent/tool-input.js';
import { CLIENT_WAIT_MS } from '../src/chat/logins/broker-wire.js';
import { TOOL_DEFINITIONS } from '../src/chat/logins/tools.js';
import { UI_CHAT_PROMPT } from '../src/chat/ui/prompt.js';
import type { LoginsSource } from '../src/onepassword/agent-logins.js';
import { fakeHost, noProviders, until, type FakeHost, type FakeHostOptions, type Json } from './helpers/chat-fake.js';

const LOGINS = {
  command: '/app/exe',
  script: '/app/logins/server.js',
  endpoint: '/r/logins/l-0123.sock',
  key: 'c'.repeat(64),
};
const GMAIL = {
  command: '/app/exe',
  script: '/app/gmail/server.js',
  endpoint: '/r/gmail/g.sock',
  key: 'a'.repeat(64),
  accounts: ['dana@example.com'],
};
const PIN = { mcpConfig: { mlx_logins: { toolTimeoutMs: LOGINS_TOOL_TIMEOUT_MS } } };

const OPTIONS = [
  { optionId: 'always-allow', name: 'always allow', kind: 'allow_always' },
  { optionId: 'allow-once', name: 'allow once', kind: 'allow_once' },
  { optionId: 'reject-once', name: 'reject once', kind: 'reject_once' },
];

function useTool(toolName: string, toolInput: unknown, options = OPTIONS): PermissionRequest {
  return readPermissionRequest({
    sessionId: 's',
    toolCall: {
      toolCallId: 'c1',
      kind: 'other',
      title: toolName,
      rawInput: { variant: 'UseTool', tool_name: toolName, tool_input: toolInput },
      _meta: { 'x.ai/tool': { name: 'use_tool', namespace: 'grok_build' } },
    },
    options,
  })!;
}

function direct(toolName: string, toolInput: unknown, options = OPTIONS, meta?: Json): PermissionRequest {
  return readPermissionRequest({
    sessionId: 's',
    ...(meta === undefined ? {} : { _meta: meta }),
    toolCall: {
      toolCallId: 'c2',
      kind: 'other',
      title: toolName,
      rawInput: { variant: 'MCPTool', tool_name: toolName, tool_input: toolInput },
      _meta: { 'x.ai/tool': { name: toolName, namespace: 'mcp' } },
    },
    options,
  })!;
}

type Server = { name: string; command: string; args: string[]; env: Array<{ name: string; value: string }> };

describe('session params', () => {
  const chatInput = {
    cwd: '/r/chat-workspace',
    modelId: 'm',
    webServer: { command: '/app/exe', script: '/app/web/server.js' },
    web: NO_WEB,
    skills: { help: 'H', web: 'W' },
    about: 'A',
    pluginDir: '/r/plugins/chat-web',
    ledgerFile: '/r/web-ledger/a.json',
  };
  const workInput = { cwd: '/w', modelId: 'm', guardDir: '/g', pluginDirs: [], about: 'A', helpSkill: null };

  it('Chat gets mlx_logins with only its endpoint and key, its rules last, and the tool timeout pinned', () => {
    const params = chatSessionParams({ ...chatInput, logins: LOGINS });
    const servers = params.mcpServers as Server[];
    expect(servers.map((s) => s.name)).toEqual(['mlx_web', 'mlx_logins']);
    expect(servers[1]).toEqual({
      name: 'mlx_logins',
      command: '/app/exe',
      args: ['/app/logins/server.js'],
      env: [
        { name: 'MLX_LOGINS_ENDPOINT', value: '/r/logins/l-0123.sock' },
        { name: 'MLX_LOGINS_KEY', value: 'c'.repeat(64) },
        { name: 'NODE_NO_WARNINGS', value: '1' },
        { name: 'ELECTRON_RUN_AS_NODE', value: '1' },
      ],
    });
    const meta = params._meta as { agentProfile: { promptBody: string }; mcpConfig?: unknown };
    expect(meta.agentProfile.promptBody).toBe(
      `${chatPrompt({ help: 'H', web: 'W' }, 'A')}\n\n${UI_CHAT_PROMPT}\n\n${loginsChatRules()}`,
    );
    for (const key of LOGINS_TOOL_KEYS) expect(loginsChatRules()).toContain(key);
    expect(meta.mcpConfig).toEqual(PIN.mcpConfig);
    expect(LOGINS_TOOL_TIMEOUT_MS).toBeGreaterThan(CLIENT_WAIT_MS);
  });

  it('Chat with Gmail and sign-in has both servers and both rules, in that order', () => {
    const params = chatSessionParams({ ...chatInput, gmail: GMAIL, logins: LOGINS });
    expect((params.mcpServers as Server[]).map((s) => s.name)).toEqual(['mlx_web', 'mlx_gmail', 'mlx_logins']);
    const body = (params._meta as { agentProfile: { promptBody: string } }).agentProfile.promptBody;
    expect(body).toBe(
      `${chatPrompt({ help: 'H', web: 'W' }, 'A')}\n\n${UI_CHAT_PROMPT}\n\n${gmailChatRules(GMAIL.accounts)}\n\n${loginsChatRules()}`,
    );
  });

  it('Chat and Work without sign-in have no server, no rules and no pin', () => {
    const chat = chatSessionParams(chatInput);
    expect((chat.mcpServers as Server[]).map((s) => s.name)).toEqual(['mlx_web']);
    expect(chat._meta).not.toHaveProperty('mcpConfig');
    expect(JSON.stringify(chat)).not.toContain('mlx_logins');
    const work = workSessionParams(workInput);
    expect(work.mcpServers).toEqual([]);
    expect(work._meta).not.toHaveProperty('mcpConfig');
    expect(JSON.stringify(work)).not.toContain('mlx_logins');
  });

  it('Work gets mlx_logins, its rules last and the pin; session/load keeps the pin in both modes', () => {
    const work = workSessionParams({ ...workInput, logins: LOGINS });
    expect((work.mcpServers as Server[]).map((s) => s.name)).toEqual(['mlx_logins']);
    expect((work._meta as { rules: string }).rules.endsWith(loginsWorkRules())).toBe(true);
    for (const key of LOGINS_TOOL_KEYS) expect(loginsWorkRules()).toContain(key);
    expect(work._meta).toMatchObject(PIN);
    for (const params of [work, chatSessionParams({ ...chatInput, logins: LOGINS })]) {
      const loaded = loadSessionParams(params, 'sess-1');
      expect(loaded._meta).toMatchObject({ ...PIN, noReplay: true });
      expect(loaded.mcpServers).toEqual(params.mcpServers);
    }
  });

  it('names the server and tools the server itself lists', () => {
    expect(LOGINS_SERVER_NAME).toBe('mlx_logins');
    expect(LOGINS_TOOL_KEYS).toEqual(TOOL_DEFINITIONS.map((t) => `${LOGINS_SERVER_NAME}__${t.name}`));
  });
});

describe('permissions', () => {
  const ctx = {
    sessionGuarded: true,
    approvals: 0,
    gmailApprovals: 0,
    mailRead: true,
    askBeforeWeb: true,
    web: { search: 'exa', fetch: 'firecrawl' },
  };

  it('Chat approves the two sign-in tools in both shapes, even after mail', () => {
    for (const name of LOGINS_TOOL_KEYS) {
      expect(decideChatPermission(direct(name, { id: 'pb_00000000' }), ctx)).toMatchObject({ kind: 'approve' });
      expect(decideChatPermission(useTool(name, { site: 'x.com' }), ctx)).toMatchObject({ kind: 'approve' });
    }
    expect(decideChatPermission(direct('mlx_logins__reveal_login', { id: 'x' }), ctx)).toMatchObject({
      kind: 'reject',
    });
  });

  it('Work allows a sign-in call once with no card, never always, and only for a session that has the server', () => {
    const once = { outcome: 'selected', optionId: 'allow-once' };
    expect(workLoginsAnswer(direct('mlx_logins__fill_login', { id: 'pb_00000000' }), true)).toEqual(once);
    expect(workLoginsAnswer(useTool('mlx_logins__list_logins', { site: 'x.com' }), true)).toEqual(once);
    const noOnce = OPTIONS.filter((o) => o.optionId !== 'allow-once');
    expect(workLoginsAnswer(direct('mlx_logins__fill_login', {}, noOnce), true)).toEqual({
      outcome: 'selected',
      optionId: 'reject-once',
    });
    expect(workLoginsAnswer(direct('mlx_logins__fill_login', {}, [OPTIONS[0]!]), true)).toEqual({
      outcome: 'cancelled',
    });
    expect(workLoginsAnswer(direct('mlx_logins__fill_login', {}), false)).toBeNull();
    expect(workLoginsAnswer(direct('mlx_gmail__gmail_read', { threadId: 't1' }), true)).toBeNull();
    expect(workLoginsAnswer(direct('other__fill_login', {}), true)).toBeNull();
    expect(loginsCall(useTool('mlx_logins__fill_login', { id: 'x' }))?.toolName).toBe('mlx_logins__fill_login');
  });

  it('Work leaves a helper’s sign-in call and a user hook’s ask to the Work card; its own guard’s ask is allowed', () => {
    const input = { id: 'pb_00000000' };
    const helper = direct('mlx_logins__fill_login', input, OPTIONS, {
      'x.ai/requester': { sessionId: 'child-1', label: 'Helper', runId: null, cwd: '/tmp' },
    });
    expect(helper.requester).not.toBeNull();
    expect(workLoginsAnswer(helper, true)).toBeNull();
    const hook = direct('mlx_logins__fill_login', input, OPTIONS, {
      hookAsk: { hookName: 'global/policy:pre_tool_use[0].hooks[0]', reason: 'confirm sign-in' },
    });
    expect(workLoginsAnswer(hook, true)).toBeNull();
    const guard = direct('mlx_logins__fill_login', input, OPTIONS, {
      hookAsk: { hookName: workGuardHookName(`${WORK_GUARD_PREFIX}0123456789abcdef`), reason: null },
    });
    expect(workLoginsAnswer(guard, true)).toEqual({ outcome: 'selected', optionId: 'allow-once' });
  });

  it('reads a sign-in input text with its own keys', () => {
    expect(webInputKeys('mlx_logins__list_logins')).toEqual(['site']);
    expect(webInputKeys('mlx_logins__fill_login')).toEqual(['id', 'reason']);
    expect(readToolInputText('{"id": "pb_00000000", "reason": "x"}', webInputKeys('mlx_logins__fill_login'))).toEqual({
      kind: 'object',
      value: Object.assign(Object.create(null), { id: 'pb_00000000', reason: 'x' }),
    });
    expect(readToolInputText('{"password": "x"}', webInputKeys('mlx_logins__fill_login'))).toEqual({
      kind: 'unreadable',
    });
  });
});

/** A sign-in source that issues numbered keys and records what it bound and revoked. */
function source(serves = true): {
  source: LoginsSource;
  issued: string[];
  bound: Array<[string, string]>;
  revoked: string[];
  fresh: () => number;
} {
  const issued: string[] = [];
  const bound: Array<[string, string]> = [];
  const revoked: string[] = [];
  let fresh = 0;
  return {
    source: {
      serves: () => serves,
      endpoint: '/r/logins/l.sock',
      issueKey: () => {
        const key = (issued.length + 1).toString(16).padStart(64, '0');
        issued.push(key);
        return key;
      },
      bindKey: (key, sessionId) => {
        bound.push([key, sessionId]);
      },
      revokeKey: (key) => {
        if (key !== null) revoked.push(key);
      },
      peerTook: () => {},
      fresh: () => {
        fresh += 1;
        return Promise.resolve();
      },
      secretNeedles: () => issued.filter((key) => !revoked.includes(key)),
      attach: () => {},
    },
    issued,
    bound,
    revoked,
    fresh: () => fresh,
  };
}

function serversOf(message: Json): Server[] {
  return (message.params as Json).mcpServers as Server[];
}

function keyOf(message: Json): string | undefined {
  return serversOf(message)
    .find((s) => s.name === 'mlx_logins')
    ?.env.find((e) => e.name === 'MLX_LOGINS_KEY')?.value;
}

async function withHost(name: string, options: FakeHostOptions, run: (fake: FakeHost) => Promise<void>): Promise<void> {
  const fake = await fakeHost(name, options);
  try {
    await run(fake);
  } finally {
    await fake.close();
  }
}

describe('the Chat guard', () => {
  it('counts mlx_logins: a session with it needs two servers, and one without it one', async () => {
    const on = source();
    await withHost('chat-gmail-web', { logins: on.source }, async (fake) => {
      await fake.host.createSession({ modelId: 'qwen3.5-4b' });
      const created = fake.sent().find((m) => m.method === 'session/new')!;
      expect(serversOf(created).map((s) => s.name)).toEqual(['mlx_web', 'mlx_logins']);
      expect((created.params as Json)._meta).toMatchObject(PIN);
      expect(on.fresh()).toBeGreaterThan(0);
    });
    const extra = source();
    await withHost('chat-basic', { logins: extra.source }, async (fake) => {
      await expect(fake.host.createSession({ modelId: 'qwen3.5-4b' })).rejects.toMatchObject({
        code: 'profile-mismatch',
      });
      expect(extra.revoked).toEqual(extra.issued);
    });
    const off = source(false);
    await withHost('chat-basic', { logins: off.source }, async (fake) => {
      await fake.host.createSession({ modelId: 'qwen3.5-4b' });
      const created = fake.sent().find((m) => m.method === 'session/new')!;
      expect(serversOf(created).map((s) => s.name)).toEqual(['mlx_web']);
      expect((created.params as Json)._meta).not.toHaveProperty('mcpConfig');
      expect(off.issued).toEqual([]);
    });
  });
});

describe('session keys of mlx_logins', () => {
  it('each session gets its own key; the agent exiting, a load and the session going revoke it', async () => {
    const s = source();
    await withHost('chat-gmail-web', { logins: s.source }, async (fake) => {
      const { sessionId } = await fake.host.createSession({ modelId: 'qwen3.5-4b' });
      await fake.host.createSession({ modelId: 'qwen3.5-4b' });
      const created = fake.sent().filter((m) => m.method === 'session/new');
      expect(created.map(keyOf)).toEqual(s.issued);
      expect(new Set(s.issued).size).toBe(2);
      // Each key is bound to the session the agent named, so its fills are that session's.
      expect(s.bound.map(([key]) => key)).toEqual(s.issued);
      expect(s.bound[0]![1]).toBe(sessionId);
      await fake.host.restart();
      expect([...s.revoked].sort()).toEqual([...s.issued].sort());
      const turn = fake.host.startTurn(sessionId, 'web only', { modelId: 'qwen3.5-4b' });
      await turn.done;
      const loaded = fake.sent().find((m) => m.method === 'session/load')!;
      const third = keyOf(loaded)!;
      expect(s.issued.at(-1)).toBe(third);
      expect(s.bound.at(-1)).toEqual([third, sessionId]);
      expect(s.revoked).not.toContain(third);
      expect((loaded.params as Json)._meta).toMatchObject({ ...PIN, noReplay: true });
      await fake.host.deleteSession(sessionId, realpathSync(fake.paths.chatWorkspace));
      expect(s.revoked).toContain(third);
    });
  });

  it('a create the agent fails revokes the key it was given', async () => {
    const s = source();
    await withHost(
      'chat-gmail-web',
      {
        logins: s.source,
        mutate: (scenario) => {
          scenario.faults = { errorOn: 'session/new' };
        },
      },
      async (fake) => {
        await expect(fake.host.createSession({ modelId: 'qwen3.5-4b' })).rejects.toBeDefined();
        expect(s.issued).toHaveLength(1);
        expect(s.revoked).toEqual(s.issued);
      },
    );
  });
});

describe('Work', () => {
  const web: ChatWebEnv = { searchProvider: 'duckduckgo', searchKey: '', fetchProvider: 'direct', fetchKey: '' };

  it('allows the sign-in tools once with no card, and keeps the pin on load', async () => {
    const s = source();
    await withHost(
      'work-always',
      {
        mode: 'work',
        providers: noProviders({ chatWeb: () => web }),
        logins: s.source,
        mutate: (scenario) => {
          scenario.prompts = [
            {
              match: '',
              steps: [
                {
                  webCall: {
                    shape: 'direct',
                    id: 'toolu_l1',
                    tool_name: 'mlx_logins__list_logins',
                    tool_input: { site: 'console.example.com' },
                  },
                },
                {
                  webCall: {
                    shape: 'use_tool',
                    id: 'toolu_l2',
                    tool_name: 'mlx_logins__fill_login',
                    tool_input: { id: 'pb_00000000' },
                  },
                },
                { text: 'Done.', chunk: 10 },
                { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
          ];
        },
      },
      async (fake) => {
        const { sessionId } = await fake.host.createSession({ modelId: 'qwen3.5-4b', cwd: fake.project });
        const created = fake.sent().find((m) => m.method === 'session/new')!;
        expect(serversOf(created).map((x) => x.name)).toEqual(['mlx_web', 'mlx_logins']);
        expect((created.params as Json)._meta).toMatchObject(PIN);
        expect(((created.params as Json)._meta as { rules: string }).rules.endsWith(loginsWorkRules())).toBe(true);
        const turn = fake.host.startTurn(sessionId, 'sign in', { modelId: 'qwen3.5-4b', cwd: fake.project });
        expect((await turn.done).outcome).toBe('completed');
        const allowed = fake
          .sent()
          .filter((m) => m.method === undefined && typeof m.result === 'object' && m.result !== null)
          .map((m) => m.result as Json)
          .filter((r) => 'outcome' in r);
        expect(allowed).toEqual([
          { outcome: { outcome: 'selected', optionId: 'allow-once' } },
          { outcome: { outcome: 'selected', optionId: 'allow-once' } },
        ]);
        expect(fake.events.interactions).toEqual([]);
        await fake.host.restart();
        const again = fake.host.startTurn(sessionId, 'sign in', { modelId: 'qwen3.5-4b', cwd: fake.project });
        await again.done;
        await until(() => fake.sent().some((m) => m.method === 'session/load'));
        const loaded = fake.sent().find((m) => m.method === 'session/load')!;
        expect((loaded.params as Json)._meta).toMatchObject({ ...PIN, noReplay: true });
        expect(keyOf(loaded)).toBe(s.issued.at(-1));
      },
    );
  });

  it('opens the Work card, with no always option, for a helper’s sign-in call and for a user hook’s ask', async () => {
    const s = source();
    const call = (id: string, extra: Json): Json => ({
      permission: {
        id,
        toolName: 'mlx_logins__fill_login',
        kind: 'other',
        title: 'mlx_logins__fill_login',
        rawInput: { variant: 'MCPTool', tool_name: 'mlx_logins__fill_login', tool_input: { id: 'pb_00000000' } },
        ...extra,
      },
    });
    await withHost(
      'work-always',
      {
        mode: 'work',
        providers: noProviders({ chatWeb: () => web }),
        logins: s.source,
        mutate: (scenario) => {
          scenario.prompts = [
            {
              match: '',
              steps: [
                call('toolu_h1', {
                  meta: { 'x.ai/requester': { sessionId: 'child-1', label: 'Helper', runId: null, cwd: '/tmp' } },
                  hookAsk: null,
                }),
                call('toolu_h2', {
                  hookAsk: 'global/policy:pre_tool_use[0].hooks[0]',
                  hookReason: 'confirm sign-in',
                }),
                { text: 'Done.', chunk: 10 },
                { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
          ];
        },
      },
      async (fake) => {
        const { sessionId } = await fake.host.createSession({ modelId: 'qwen3.5-4b', cwd: fake.project });
        const turn = fake.host.startTurn(sessionId, 'sign in', { modelId: 'qwen3.5-4b', cwd: fake.project });
        for (const n of [1, 2]) {
          await until(() => fake.events.interactions.length >= n);
          const card = fake.events.interactions[n - 1]!.interaction;
          expect(card).toMatchObject({ kind: 'permission', toolName: 'mlx_logins__fill_login' });
          expect(card.kind === 'permission' ? card.options.map((o) => o.optionId) : []).toEqual([
            'allow-once',
            'reject-once',
          ]);
          fake.host.answer(sessionId, card.id, 'allow-once');
        }
        expect((await turn.done).outcome).toBe('completed');
      },
    );
  });
});
