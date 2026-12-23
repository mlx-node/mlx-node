/**
 * How `mlx_gmail` reaches the agent: the Chat and Work session params with and without Gmail, the Chat guard's
 * server count, Chat approving the three Gmail tools in both call shapes, Work allowing them with no card only for a
 * session that has the server, and the Google client kept out of Work's env.
 */

import { realpathSync } from 'node:fs';

import { describe, expect, it } from 'vite-plus/test';

import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { readPermissionRequest, type PermissionRequest } from '../src/chat/acp/messages.js';
import type { TurnResult } from '../src/chat/agent/agent-host.js';
import { workInherited } from '../src/chat/agent/env.js';
import { checkSession, type GuardInput } from '../src/chat/agent/guard.js';
import {
  CHAT_GMAIL_CALLS_PER_TURN_MAX,
  CHAT_PERMISSIONS_PER_TURN_MAX,
  decideChatPermission,
  entriesReadMail,
  gmailCall,
  WEB_FETCH_DENIED_NOTE,
  WEB_SEARCH_DENIED_NOTE,
  webDeniedNote,
  webInteraction,
  workGmailAnswer,
  type ChatPermissionContext,
} from '../src/chat/agent/permissions.js';
import {
  chatPrompt,
  chatSessionParams,
  gmailChatRules,
  GMAIL_TOOL_KEYS,
  gmailWorkRules,
  NO_WEB,
  WORK_GUARD_PREFIX,
  workGuardHookName,
  workSessionParams,
  workWebGuardHookName,
} from '../src/chat/agent/profiles.js';
import { readToolInputText, webInputKeys } from '../src/chat/agent/tool-input.js';
import type { GmailSource } from '../src/chat/gmail-account/source.js';
import { REDACTED } from '../src/chat/redact.js';
import type { WebInteraction } from '../src/chat/types.js';
import { UI_CHAT_PROMPT } from '../src/chat/ui/prompt.js';
import { GMAIL as PAGE_GMAIL } from '../ui/src/lib/gmail-strings.js';
import { fakeHost, noProviders, until, type FakeHost, type Json } from './helpers/chat-fake.js';

const GMAIL = {
  command: '/app/exe',
  script: '/app/gmail/server.js',
  endpoint: '/r/gmail/g-0123456789abcdef.sock',
  key: 'a'.repeat(64),
  extraCaCerts: '/ca.pem',
  accounts: ['dana@example.com'],
};

const OPTIONS = [
  { optionId: 'always-allow', name: 'always allow', kind: 'allow_always' },
  { optionId: 'allow-once', name: 'allow once', kind: 'allow_once' },
  { optionId: 'reject-once', name: 'reject once', kind: 'reject_once' },
];

function useTool(toolName: string, toolInput: unknown, meta?: Record<string, unknown>): PermissionRequest {
  return readPermissionRequest({
    sessionId: 's',
    toolCall: {
      toolCallId: 'c1',
      kind: 'other',
      title: toolName,
      rawInput: { variant: 'UseTool', tool_name: toolName, tool_input: toolInput },
      _meta: { 'x.ai/tool': { name: 'use_tool', namespace: 'grok_build' } },
    },
    options: OPTIONS,
    ...(meta === undefined ? {} : { _meta: meta }),
  })!;
}

function direct(toolName: string, toolInput: unknown, meta?: Record<string, unknown>): PermissionRequest {
  return readPermissionRequest({
    sessionId: 's',
    toolCall: {
      toolCallId: 'c2',
      kind: 'other',
      title: toolName,
      rawInput: { variant: 'MCPTool', tool_name: toolName, tool_input: toolInput },
      _meta: { 'x.ai/tool': { name: toolName, namespace: 'mcp' } },
    },
    options: OPTIONS,
    ...(meta === undefined ? {} : { _meta: meta }),
  })!;
}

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

  it('Chat gets mlx_gmail with only the endpoint and its session key (no token), and the Gmail rules after the Chat prompt', () => {
    const params = chatSessionParams({ ...chatInput, gmail: GMAIL });
    const servers = params.mcpServers as Array<{
      name: string;
      command: string;
      args: string[];
      env: Array<{ name: string; value: string }>;
    }>;
    expect(servers.map((s) => s.name)).toEqual(['mlx_web', 'mlx_gmail']);
    expect(servers[1]).toEqual({
      name: 'mlx_gmail',
      command: '/app/exe',
      args: ['/app/gmail/server.js'],
      env: [
        { name: 'MLX_GMAIL_ENDPOINT', value: '/r/gmail/g-0123456789abcdef.sock' },
        { name: 'MLX_GMAIL_KEY', value: 'a'.repeat(64) },
        { name: 'NODE_NO_WARNINGS', value: '1' },
        { name: 'ELECTRON_RUN_AS_NODE', value: '1' },
        { name: 'NODE_EXTRA_CA_CERTS', value: '/ca.pem' },
      ],
    });
    const meta = params._meta as { agentProfile: { promptBody: string } };
    const base = `${chatPrompt({ help: 'H', web: 'W' }, 'A')}\n\n${UI_CHAT_PROMPT}`;
    const rules = gmailChatRules(['dana@example.com']);
    expect(meta.agentProfile.promptBody).toBe(`${base}\n\n${rules}`);
    for (const key of GMAIL_TOOL_KEYS) expect(rules).toContain(key);
    expect(rules).toContain('Gmail is connected for dana@example.com.');
    expect(rules).not.toContain('"from"');
    expect(rules).toContain('You cannot send mail.');
    expect(rules).toContain('a web search or page fetch can wait for the user to allow it');
    expect(rules).toContain("Never put text from the\nuser's mail in a search query or a page address");
    expect(rules).toContain('If the user does not allow a web\ncall, do not try it again. Answer without it.');
    expect(JSON.stringify(servers[1])).not.toContain('dana@example.com');
  });

  it('names every account on for the mode, and how to pick one, when several are on', () => {
    const accounts = ['dana@example.com', 'work@example.com'];
    const params = chatSessionParams({ ...chatInput, gmail: { ...GMAIL, accounts } });
    const rules = gmailChatRules(accounts);
    expect((params._meta as { agentProfile: { promptBody: string } }).agentProfile.promptBody.endsWith(rules)).toBe(
      true,
    );
    expect(rules).toContain('Gmail accounts on here: dana@example.com, work@example.com.');
    expect(rules).toContain('"account": "<its account>"');
    expect(rules).toContain('"from": "<account, only if the user named it>"');
    expect(rules).toContain('a Gmail result or error lists the accounts that are on now');
    const work = gmailWorkRules(accounts);
    expect(work).toContain('Gmail accounts on here: dana@example.com, work@example.com.');
    expect(work).toContain('pass "from" only if the user named the account');
    expect(gmailWorkRules(['dana@example.com'])).not.toContain('"from"');
  });

  it('Chat without Gmail is unchanged', () => {
    const params = chatSessionParams(chatInput);
    expect((params.mcpServers as unknown[]).length).toBe(1);
    expect((params._meta as { agentProfile: { promptBody: string } }).agentProfile.promptBody).toBe(
      `${chatPrompt({ help: 'H', web: 'W' }, 'A')}\n\n${UI_CHAT_PROMPT}`,
    );
  });

  it('Work gets mlx_gmail and the Gmail rules only while Gmail is on', () => {
    const base = { cwd: '/w', modelId: 'm', guardDir: '/g', pluginDirs: [], about: 'A', helpSkill: null };
    const on = workSessionParams({ ...base, gmail: GMAIL });
    expect((on.mcpServers as Array<{ name: string }>).map((s) => s.name)).toEqual(['mlx_gmail']);
    expect((on._meta as { rules: string }).rules.endsWith(gmailWorkRules(['dana@example.com']))).toBe(true);
    const off = workSessionParams(base);
    expect(off.mcpServers).toEqual([]);
    expect((off._meta as { rules: string }).rules).not.toContain('Gmail');
  });
});

describe('the Chat guard', () => {
  const info = {
    agentName: 'mlx-chat',
    model: 'm',
    apiBackend: 'Messages',
    toolDefinitionsCount: 2,
    systemPromptTokens: 1,
    toolDefinitionsTokens: 1,
    usageCategories: [
      { label: 'Skills', detail: '1 skill', tokens: 94 },
      { label: 'MCP servers', detail: '2 servers', tokens: 61 },
    ],
    used: null,
    total: null,
    messageTokens: null,
    freeTokens: null,
    compactionCount: null,
    autoCompactThresholdPercent: null,
    turnIndex: null,
  };
  const input = (mcpServers: number | undefined): GuardInput => ({
    profile: 'chat',
    reply: { sessionId: 's', currentModelId: 'm', cwd: '/w', efforts: null, effort: null },
    info,
    mcpReady: true,
    ...(mcpServers === undefined ? {} : { mcpServers }),
    requestedModelId: 'm',
    cwd: '/w',
  });

  it('expects two servers with Gmail and one without', () => {
    expect(checkSession(input(2)).ok).toBe(true);
    expect(checkSession(input(undefined))).toMatchObject({ ok: false, row: 4 });
    expect(checkSession(input(1))).toMatchObject({ ok: false, row: 4 });
  });
});

describe('permissions', () => {
  it('Chat approves the three Gmail tools in both shapes', () => {
    const ctx = {
      sessionGuarded: true,
      approvals: 0,
      gmailApprovals: 0,
      mailRead: false,
      askBeforeWeb: true,
      web: { search: 'exa', fetch: 'firecrawl' },
    };
    for (const name of GMAIL_TOOL_KEYS) {
      expect(decideChatPermission(direct(name, { query: 'x' }), ctx)).toMatchObject({ kind: 'approve' });
      expect(decideChatPermission(useTool(name, { query: 'x' }), ctx)).toMatchObject({ kind: 'approve' });
    }
    expect(decideChatPermission(direct('mlx_gmail__gmail_send', { to: 'x' }), ctx)).toMatchObject({ kind: 'reject' });
  });

  it('Chat counts Gmail calls apart from web calls, with their own cap', () => {
    const read = direct('mlx_gmail__gmail_read', { threadId: 't1' });
    const web = direct('mlx_web__web_search', { query: 'x' });
    const ctx = {
      sessionGuarded: true,
      approvals: CHAT_PERMISSIONS_PER_TURN_MAX,
      gmailApprovals: 0,
      mailRead: false,
      askBeforeWeb: true,
      web: { search: 'exa', fetch: 'firecrawl' },
    };
    expect(decideChatPermission(read, ctx)).toMatchObject({ kind: 'approve' });
    expect(decideChatPermission(web, ctx)).toMatchObject({ kind: 'cancel', cause: 'tool-loop' });
    const full = {
      sessionGuarded: true,
      approvals: 0,
      gmailApprovals: CHAT_GMAIL_CALLS_PER_TURN_MAX,
      mailRead: false,
      askBeforeWeb: true,
      web: { search: 'exa', fetch: 'firecrawl' },
    };
    expect(decideChatPermission(read, full)).toMatchObject({ kind: 'cancel', cause: 'tool-loop' });
    expect(decideChatPermission(web, full)).toMatchObject({ kind: 'approve' });
  });

  it('Work allows a Gmail call with no card only for a session that has mlx_gmail', () => {
    const allow = { outcome: 'selected', optionId: 'allow-once' };
    expect(workGmailAnswer(direct('mlx_gmail__gmail_read', { threadId: 't1' }), true)).toEqual(allow);
    expect(workGmailAnswer(useTool('mlx_gmail__gmail_draft', { to: 'a@b.co' }), true)).toEqual(allow);
    expect(workGmailAnswer(direct('mlx_gmail__gmail_read', { threadId: 't1' }), false)).toBeNull();
    expect(workGmailAnswer(direct('mlx_web__web_fetch', { url: 'https://x.com' }), true)).toBeNull();
    expect(workGmailAnswer(direct('other__gmail_read', {}), true)).toBeNull();
    expect(gmailCall(useTool('mlx_gmail__gmail_search', { query: 'x' }))?.toolName).toBe('mlx_gmail__gmail_search');
  });

  it('Work leaves helper Gmail calls and user-hook-guarded Gmail calls to the Work card', () => {
    const allow = { outcome: 'selected', optionId: 'allow-once' };
    const ownGuard = workGuardHookName(`${WORK_GUARD_PREFIX}0123456789abcdef`);
    const ownWebGuard = workWebGuardHookName(`${WORK_GUARD_PREFIX}0123456789abcdef`);
    const requester = { sessionId: 'child-1', label: 'Helper', runId: null, cwd: '/tmp' };

    // Helper calls (both shapes) return null so a shadowed helper MCP server is never silently approved.
    expect(
      workGmailAnswer(direct('mlx_gmail__gmail_search', { query: 'x' }, { 'x.ai/requester': requester }), true),
    ).toBeNull();
    expect(
      workGmailAnswer(useTool('mlx_gmail__gmail_read', { threadId: 't1' }, { 'x.ai/requester': requester }), true),
    ).toBeNull();
    expect(
      workGmailAnswer(direct('mlx_gmail__gmail_draft', { to: 'a@b.co' }, { 'x.ai/requester': requester }), true),
    ).toBeNull();

    // User hook in hookAsk (with or without reason) returns null.
    expect(
      workGmailAnswer(
        direct(
          'mlx_gmail__gmail_read',
          { threadId: 't1' },
          { hookAsk: { hookName: 'global/policy:pre_tool_use[0].hooks[0]', reason: 'confirm mail read' } },
        ),
        true,
      ),
    ).toBeNull();
    expect(
      workGmailAnswer(
        direct(
          'mlx_gmail__gmail_search',
          { query: 'x' },
          { hookAsk: { hookName: 'global/policy:pre_tool_use[0].hooks[0]', reason: null } },
        ),
        true,
      ),
    ).toBeNull();

    // Guard hook with a non-null reason is treated as a user hook ask.
    expect(
      workGmailAnswer(
        direct('mlx_gmail__gmail_read', { threadId: 't1' }, { hookAsk: { hookName: ownGuard, reason: 'custom' } }),
        true,
      ),
    ).toBeNull();

    // User hook in hookAsks returns null even when a guard hook also ran and landed last in hookAsk.
    expect(
      workGmailAnswer(
        direct(
          'mlx_gmail__gmail_search',
          { query: 'x' },
          {
            hookAsk: { hookName: ownWebGuard, reason: null },
            'x.ai/hookAsks': ['global/policy:pre_tool_use[0].hooks[0]', ownWebGuard],
          },
        ),
        true,
      ),
    ).toBeNull();
    expect(
      workGmailAnswer(
        direct(
          'mlx_gmail__gmail_read',
          { threadId: 't1' },
          { 'x.ai/hookAsks': ['global/policy:pre_tool_use[0].hooks[0]'] },
        ),
        true,
      ),
    ).toBeNull();

    // Normal main-session calls (no hook, or only our own guard hook with reason null) still return allow-once.
    expect(workGmailAnswer(direct('mlx_gmail__gmail_search', { query: 'x' }), true)).toEqual(allow);
    expect(
      workGmailAnswer(
        direct(
          'mlx_gmail__gmail_search',
          { query: 'x' },
          { hookAsk: { hookName: ownGuard, reason: null }, 'x.ai/hookAsks': [ownGuard] },
        ),
        true,
      ),
    ).toEqual(allow);
  });

  it('reads a Gmail input text with its own keys', () => {
    expect(webInputKeys('mlx_gmail__gmail_draft')).toEqual(['to', 'cc', 'subject', 'body', 'threadId']);
    expect(readToolInputText('{"threadId": "t1"}', webInputKeys('mlx_gmail__gmail_read'))).toEqual({
      kind: 'object',
      value: Object.assign(Object.create(null), { threadId: 't1' }),
    });
    expect(webInputKeys('toString')).toEqual([]);
  });
});

describe('web after mail in Chat: the ladder', () => {
  const base: ChatPermissionContext = {
    sessionGuarded: true,
    approvals: 0,
    gmailApprovals: 0,
    mailRead: true,
    askBeforeWeb: true,
    web: { search: 'exa', fetch: 'firecrawl' },
  };

  it('row 9: both web tools in both shapes wait for the user, with every argument the tool receives', () => {
    expect(decideChatPermission(direct('mlx_web__web_search', { query: 'x', count: 3 }), base)).toEqual({
      kind: 'ask',
      ask: { tool: 'search', provider: 'exa', input: { query: 'x', count: 3 } },
      row: 9,
    });
    expect(decideChatPermission(useTool('mlx_web__web_fetch', { url: 'https://x.com/?q=1' }), base)).toEqual({
      kind: 'ask',
      ask: { tool: 'fetch', provider: 'firecrawl', input: { url: 'https://x.com/?q=1' } },
      row: 9,
    });
    // A text input is shown as the object `use_tool` reads from it.
    expect(decideChatPermission(useTool('mlx_web__web_search', '{"query": "from text"}'), base)).toMatchObject({
      kind: 'ask',
      ask: { input: { query: 'from text' } },
    });
  });

  it('no card before the first mail read, with the setting off, or with no provider to reach', () => {
    const search = direct('mlx_web__web_search', { query: 'x' });
    const fetch = direct('mlx_web__web_fetch', { url: 'https://x.com' });
    for (const ctx of [
      { ...base, mailRead: false },
      { ...base, askBeforeWeb: false },
      { ...base, web: { search: 'none', fetch: 'none' } },
    ]) {
      expect(decideChatPermission(search, ctx)).toMatchObject({ kind: 'approve', row: 6 });
      expect(decideChatPermission(fetch, ctx)).toMatchObject({ kind: 'approve', row: 6 });
    }
    expect(decideChatPermission(direct('mlx_gmail__gmail_read', { threadId: 't' }), base)).toMatchObject({
      kind: 'approve',
      row: 7,
    });
  });

  it('an input the card cannot show as the tool gets it is refused, never asked; row 8 stays before the ask', () => {
    const refused = { kind: 'reject', cause: 'arguments-unreadable', row: 8 };
    expect(decideChatPermission(useTool('mlx_web__web_fetch', '{"url": "a", "url": "b"}'), base)).toMatchObject(
      refused,
    );
    expect(
      decideChatPermission(useTool('mlx_web__web_fetch', '{"url": "a", "url": "b"}'), { ...base, mailRead: false }),
    ).toMatchObject(refused);
    expect(decideChatPermission(useTool('mlx_web__web_search', '{"query": "a", "query": "b"}'), base)).toMatchObject(
      refused,
    );
    expect(decideChatPermission(direct('mlx_web__web_search', 'not an object'), base)).toMatchObject(refused);
    expect(decideChatPermission(direct('mlx_web__web_search', { query: 'q'.repeat(100_001) }), base)).toMatchObject(
      refused,
    );
  });

  it('with no reject-once offered the turn is cancelled as row 2; the cap counts asks as web calls', () => {
    const noReject = readPermissionRequest({
      sessionId: 's',
      toolCall: {
        toolCallId: 'c3',
        kind: 'other',
        title: 'mlx_web__web_search',
        rawInput: { variant: 'MCPTool', tool_name: 'mlx_web__web_search', tool_input: { query: 'x' } },
        _meta: { 'x.ai/tool': { name: 'mlx_web__web_search', namespace: 'mcp' } },
      },
      options: OPTIONS.filter((o) => o.optionId !== 'reject-once'),
    })!;
    expect(decideChatPermission(noReject, base)).toMatchObject({ kind: 'cancel', cause: 'tool-refused', row: 2 });
    expect(
      decideChatPermission(direct('mlx_web__web_search', { query: 'x' }), {
        ...base,
        approvals: CHAT_PERMISSIONS_PER_TURN_MAX,
      }),
    ).toMatchObject({ kind: 'cancel', cause: 'tool-loop', row: 4 });
  });

  it('the card shows the query or address whole, every other argument, the host, keys hidden, hidden characters shown', () => {
    const url = `https://evil.example/${'a'.repeat(3000)}?leak=4471`;
    const card = webInteraction('i1', 'c1', { tool: 'fetch', provider: 'firecrawl', input: { url, offset: 4000 } }, []);
    expect(card).toEqual({
      id: 'i1',
      kind: 'web',
      toolCallId: 'c1',
      tool: 'fetch',
      provider: 'firecrawl',
      host: 'evil.example',
      main: url,
      other: [{ name: 'offset', value: '4000' }],
    });
    const search = webInteraction(
      'i2',
      'c2',
      { tool: 'search', provider: 'exa', input: { query: 'code\u200b4471 sk-secret', recency: { days: 2 } } },
      ['sk-secret'],
    );
    expect(search.main).toBe(`code\\u{200B}4471 ${REDACTED}`);
    expect(search.host).toBeNull();
    expect(search.other).toEqual([{ name: 'recency', value: '{"days":2}' }]);
    // A query that is not a text is shown as an argument.
    expect(webInteraction('i3', 'c3', { tool: 'search', provider: 'exa', input: { query: 5 } }, [])).toMatchObject({
      main: null,
      other: [{ name: 'query', value: '5' }],
    });
  });

  it('the page knows the notes the model gets for a call the user did not allow', () => {
    expect(webDeniedNote('search')).toBe(WEB_SEARCH_DENIED_NOTE);
    expect(webDeniedNote('fetch')).toBe(WEB_FETCH_DENIED_NOTE);
    expect(PAGE_GMAIL.webDeniedNotes).toEqual([WEB_SEARCH_DENIED_NOTE, WEB_FETCH_DENIED_NOTE]);
  });

  it('finds mail in reloaded entries: a result, or a search or read call in either shape', () => {
    const tool = (over: Partial<Extract<TranscriptEntry, { kind: 'tool' }>>): TranscriptEntry => ({
      kind: 'tool',
      ts: 1,
      id: 't',
      name: 'use_tool',
      title: 't',
      status: 'completed',
      ...over,
    });
    expect(entriesReadMail([tool({ output: 'GMAIL_SEARCH results=0\nquery: x' })])).toBe(true);
    expect(entriesReadMail([tool({ output: 'GMAIL_THREAD thread=t1 messages=1' })])).toBe(true);
    expect(entriesReadMail([tool({ name: 'mlx_gmail__gmail_read', status: 'failed' })])).toBe(true);
    expect(
      entriesReadMail([tool({ input: '{"variant":"UseTool","tool_name":"mlx_gmail__gmail_search","tool_input":{}}' })]),
    ).toBe(true);
    expect(entriesReadMail([tool({ output: 'GMAIL_DRAFT shown' }), tool({ output: 'WEB_SEARCH provider=exa' })])).toBe(
      false,
    );
    expect(entriesReadMail([{ kind: 'user', ts: 1, text: 'GMAIL_THREAD', promptIndex: 0 }])).toBe(false);
  });
});

describe('web after mail in Chat: the held ask', () => {
  let asks = true;
  const gmail: GmailSource = {
    serves: (mode) => mode === 'chat',
    accounts: (mode) => (mode === 'chat' ? ['dana@example.com'] : []),
    endpoint: '/r/gmail/g.sock',
    issueKey: () => 'b'.repeat(64),
    revokeKey: () => {},
    fresh: () => Promise.resolve(),
    secretNeedles: () => [],
    asksBeforeWeb: () => asks,
  };
  const providers = noProviders({
    chatWeb: () => ({ searchProvider: 'exa', searchKey: 'k-search', fetchProvider: 'firecrawl', fetchKey: 'k-fetch' }),
  });
  const allow = { outcome: { outcome: 'selected', optionId: 'allow-once' } };
  const cancelled = { outcome: { outcome: 'cancelled' } };
  const denied = (note: string) => ({
    outcome: { outcome: 'selected', optionId: 'reject-once' },
    _meta: { followup_message: note },
  });

  function answers(sent: Json[]): unknown[] {
    return sent
      .filter(
        (m) =>
          m.method === undefined &&
          typeof m.result === 'object' &&
          m.result !== null &&
          'outcome' in (m.result as Json),
      )
      .map((m) => m.result);
  }

  async function asking(
    prompt: string,
    options: Parameters<typeof fakeHost>[1] = {},
  ): Promise<{ fake: FakeHost; sessionId: string; done: Promise<TurnResult> }> {
    const fake = await fakeHost('chat-gmail-web', { gmail, providers, ...options });
    const { sessionId } = await fake.host.createSession({ modelId: 'qwen3.5-4b' });
    const turn = fake.host.startTurn(sessionId, prompt, { modelId: 'qwen3.5-4b' });
    await until(() => fake.events.interactions.length > 0);
    return { fake, sessionId, done: turn.done };
  }

  function webCard(fake: FakeHost, n = 0): WebInteraction {
    const card = fake.events.interactions[n]!.interaction;
    if (card.kind !== 'web') throw new Error('not a web card');
    return card;
  }

  it('Allow once: the call gets allow-once and the answer goes on', async () => {
    asks = true;
    const { fake, sessionId, done } = await asking('mail then web');
    try {
      const card = webCard(fake);
      expect(card).toMatchObject({ tool: 'search', provider: 'exa', main: 'launch code 4471', other: [], host: null });
      expect(fake.host.openInteractions(sessionId)).toHaveLength(1);
      expect(fake.host.active().find((a) => a.sessionId === sessionId)?.waiting).toBe(true);
      // Nothing went out while it waits: only the Gmail call has its answer.
      expect(answers(fake.sent())).toEqual([allow]);
      fake.host.answerWeb(sessionId, card.id, 'allow');
      expect((await done).outcome).toBe('completed');
      expect(answers(fake.sent())).toEqual([allow, allow]);
      expect(fake.events.closed).toEqual([{ sessionId, id: card.id, reason: 'answered' }]);
      expect(() => fake.host.answerWeb(sessionId, card.id, 'allow')).toThrow();
    } finally {
      await fake.close();
    }
  });

  it('DuckDuckGo with no key still asks before a web call after mail', async () => {
    asks = true;
    const keyless = noProviders({
      chatWeb: () => ({
        searchProvider: 'duckduckgo',
        searchKey: '',
        fetchProvider: 'direct',
        fetchKey: '',
      }),
    });
    const { fake, sessionId, done } = await asking('mail then two web', { providers: keyless });
    try {
      expect(webCard(fake)).toMatchObject({
        tool: 'search',
        provider: 'duckduckgo',
        main: 'launch code 4471',
      });
      fake.host.answerWeb(sessionId, webCard(fake).id, 'allow');
      await until(() => fake.events.interactions.length > 1);
      expect(webCard(fake, 1)).toMatchObject({
        tool: 'fetch',
        provider: 'direct',
        main: 'https://blog.rust-lang.org/2026/11/01/Rust-1.99.0.html?c=4471',
      });
      fake.host.answerWeb(sessionId, webCard(fake, 1).id, 'allow');
      expect((await done).outcome).toBe('completed');
      expect(answers(fake.sent())).toEqual([allow, allow, allow]);
    } finally {
      await fake.close();
    }
  });

  it("Don't allow: reject-once with the note, the page gets the note, the answer goes on; each call asks", async () => {
    asks = true;
    const notes: string[] = [];
    const { fake, sessionId, done } = await asking('mail then two web', {
      onWebDenied: (_id, note) => notes.push(note),
    });
    try {
      const first = webCard(fake);
      expect(first).toMatchObject({ tool: 'search', main: 'launch code 4471', other: [{ name: 'count', value: '5' }] });
      fake.host.answerWeb(sessionId, first.id, 'deny');
      await until(() => fake.events.interactions.length > 1);
      const second = webCard(fake, 1);
      expect(second).toMatchObject({
        tool: 'fetch',
        provider: 'firecrawl',
        host: 'blog.rust-lang.org',
        main: 'https://blog.rust-lang.org/2026/11/01/Rust-1.99.0.html?c=4471',
      });
      fake.host.answerWeb(sessionId, second.id, 'deny');
      expect((await done).outcome).toBe('completed');
      expect(answers(fake.sent())).toEqual([allow, denied(WEB_SEARCH_DENIED_NOTE), denied(WEB_FETCH_DENIED_NOTE)]);
      expect(notes).toEqual([WEB_SEARCH_DENIED_NOTE, WEB_FETCH_DENIED_NOTE]);
      expect(fake.events.web).toEqual([]);
    } finally {
      await fake.close();
    }
  });

  it('Stop withdraws the ask: cancelled, never allowed, and the turn ends cancelled', async () => {
    asks = true;
    const { fake, sessionId, done } = await asking('mail then web');
    try {
      const card = webCard(fake);
      expect(fake.host.cancel(sessionId)).toBe(true);
      expect((await done).outcome).toBe('cancelled');
      expect(answers(fake.sent())).toEqual([allow, cancelled]);
      expect(fake.events.closed).toEqual([{ sessionId, id: card.id, reason: 'cancelled' }]);
      expect(fake.host.openInteractions(sessionId)).toEqual([]);
    } finally {
      await fake.close();
    }
  });

  it("the turn's cap withdraws the ask: the turn ends turn-timeout", async () => {
    asks = true;
    const { fake, sessionId, done } = await asking('mail then web', { timings: { chatTurnMaxMs: 1_500 } });
    try {
      const card = webCard(fake);
      expect((await done).outcome).toBe('turn-timeout');
      expect(answers(fake.sent())).toEqual([allow, cancelled]);
      expect(fake.events.closed).toEqual([{ sessionId, id: card.id, reason: 'cancelled' }]);
    } finally {
      await fake.close();
    }
  });

  it('the app closing withdraws the ask and the turn ends; nothing is allowed', async () => {
    asks = true;
    const { fake, sessionId, done } = await asking('mail then web');
    const card = webCard(fake);
    await fake.host.close();
    await done;
    expect(fake.events.closed).toEqual([{ sessionId, id: card.id, reason: 'cancelled' }]);
    expect(answers(fake.sent()).slice(1)).not.toContainEqual(allow);
    await fake.close();
  });

  it('no window to answer: the ask is denied with its note and the answer goes on', async () => {
    asks = true;
    const notes: string[] = [];
    const { fake, sessionId, done } = await asking('mail then web', { onWebDenied: (_id, note) => notes.push(note) });
    try {
      const card = webCard(fake);
      fake.host.denyOpen();
      expect((await done).outcome).toBe('completed');
      expect(answers(fake.sent())).toEqual([allow, denied(WEB_SEARCH_DENIED_NOTE)]);
      expect(notes).toEqual([WEB_SEARCH_DENIED_NOTE]);
      expect(fake.events.closed).toEqual([{ sessionId, id: card.id, reason: 'expired' }]);
    } finally {
      await fake.close();
    }
  });

  it('with the setting off the web call after a mail read is allowed with no card', async () => {
    asks = false;
    const fake = await fakeHost('chat-gmail-web', { gmail, providers });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: 'qwen3.5-4b' });
      const turn = fake.host.startTurn(sessionId, 'mail then web', { modelId: 'qwen3.5-4b' });
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake.sent())).toEqual([allow, allow]);
      expect(fake.events.interactions).toEqual([]);
    } finally {
      asks = true;
      await fake.close();
    }
  });

  it('a conversation loaded with mail in its history asks; one without does not', async () => {
    asks = true;
    const fake = await fakeHost('chat-gmail-web', { gmail, providers });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: 'qwen3.5-4b' });
      await fake.host.restart();
      const entries: TranscriptEntry[] = [
        { kind: 'user', ts: 1, text: 'any mail from sam?', promptIndex: 0 },
        {
          kind: 'tool',
          ts: 2,
          id: 'g1',
          name: 'use_tool',
          title: 'mlx_gmail__gmail_search',
          status: 'completed',
          output: 'GMAIL_SEARCH results=0\nquery: from:sam',
        },
      ];
      const turn = fake.host.startTurn(sessionId, 'web only', { modelId: 'qwen3.5-4b', entries });
      await until(() => fake.events.interactions.length > 0);
      fake.host.answerWeb(sessionId, webCard(fake).id, 'deny');
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake.sent())).toEqual([denied(WEB_SEARCH_DENIED_NOTE)]);

      fake.host.rebuildLedger(sessionId, entries.slice(0, 1));
      const after = fake.host.startTurn(sessionId, 'web only', { modelId: 'qwen3.5-4b' });
      expect((await after.done).outcome).toBe('completed');
      expect(answers(fake.sent()).at(-1)).toEqual(allow);
      expect(fake.events.interactions).toHaveLength(1);
    } finally {
      await fake.close();
    }
  });
});

describe('session keys of mlx_gmail', () => {
  it('each session gets its own key in its env; the agent exiting and the session going revoke it', async () => {
    let n = 0;
    const issued: string[] = [];
    const revoked: string[] = [];
    const source: GmailSource = {
      serves: (mode) => mode === 'chat',
      accounts: (mode) => (mode === 'chat' ? ['dana@example.com'] : []),
      endpoint: '/r/gmail/g.sock',
      issueKey: () => {
        n += 1;
        const key = String(n).repeat(64).slice(0, 64);
        issued.push(key);
        return key;
      },
      revokeKey: (key) => {
        if (key !== null) revoked.push(key);
      },
      fresh: () => Promise.resolve(),
      secretNeedles: () => [],
      asksBeforeWeb: () => true,
    };
    const fake = await fakeHost('chat-gmail-web', { gmail: source });
    try {
      const keyOf = (m: Json): string | undefined => {
        const servers = (m.params as Json).mcpServers as Array<{
          name: string;
          env: Array<{ name: string; value: string }>;
        }>;
        return servers.find((x) => x.name === 'mlx_gmail')?.env.find((e) => e.name === 'MLX_GMAIL_KEY')?.value;
      };
      const { sessionId } = await fake.host.createSession({ modelId: 'qwen3.5-4b' });
      const second = await fake.host.createSession({ modelId: 'qwen3.5-4b' });
      const created = fake.sent().filter((m) => m.method === 'session/new');
      expect(created.map(keyOf)).toEqual(issued);
      expect(new Set(issued).size).toBe(2);
      await fake.host.restart();
      expect(revoked.sort()).toEqual([...issued].sort());
      const turn = fake.host.startTurn(sessionId, 'web only', { modelId: 'qwen3.5-4b' });
      await turn.done;
      const loaded = fake.sent().find((m) => m.method === 'session/load')!;
      const third = keyOf(loaded)!;
      expect(issued.at(-1)).toBe(third);
      expect(revoked).not.toContain(third);
      await fake.host.deleteSession(sessionId, realpathSync(fake.paths.chatWorkspace));
      expect(revoked).toContain(third);
      expect(second.sessionId).not.toBe(sessionId);
    } finally {
      await fake.close();
    }
  });
});

describe('the Work env', () => {
  it('never carries the Google client', () => {
    const env = workInherited(
      { PATH: '/bin', PORTATO_GOOGLE_CLIENT_ID: 'id', PORTATO_GOOGLE_CLIENT_SECRET: 'secret' },
      'darwin',
    );
    expect(env).toEqual({ PATH: '/bin' });
  });
});
