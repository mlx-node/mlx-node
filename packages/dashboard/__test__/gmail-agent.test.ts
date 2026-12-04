/**
 * How `mlx_gmail` reaches the agent: the Chat and Work session params with and without Gmail, the Chat guard's
 * server count, Chat approving the three Gmail tools in both call shapes, Work allowing them with no card only for a
 * session that has the server, and the Google client kept out of Work's env.
 */

import { realpathSync } from 'node:fs';

import { describe, expect, it } from 'vite-plus/test';

import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { readPermissionRequest, type PermissionRequest } from '../src/chat/acp/messages.js';
import { workInherited } from '../src/chat/agent/env.js';
import { checkSession, type GuardInput } from '../src/chat/agent/guard.js';
import {
  CHAT_GMAIL_CALLS_PER_TURN_MAX,
  CHAT_PERMISSIONS_PER_TURN_MAX,
  decideChatPermission,
  entriesReadMail,
  gmailCall,
  WEB_OFF_NOTE,
  workGmailAnswer,
} from '../src/chat/agent/permissions.js';
import {
  chatPrompt,
  chatSessionParams,
  GMAIL_CHAT_RULES,
  GMAIL_TOOL_KEYS,
  GMAIL_WORK_RULES,
  NO_WEB,
  workSessionParams,
} from '../src/chat/agent/profiles.js';
import { readToolInputText, webInputKeys } from '../src/chat/agent/tool-input.js';
import type { GmailSource } from '../src/chat/gmail-account/source.js';
import { GMAIL as PAGE_GMAIL } from '../ui/src/lib/gmail-strings.js';
import { fakeHost, type Json } from './helpers/chat-fake.js';

const GMAIL = {
  command: '/app/exe',
  script: '/app/gmail/server.js',
  endpoint: '/r/gmail/g-0123456789abcdef.sock',
  key: 'a'.repeat(64),
  extraCaCerts: '/ca.pem',
};

const OPTIONS = [
  { optionId: 'always-allow', name: 'always allow', kind: 'allow_always' },
  { optionId: 'allow-once', name: 'allow once', kind: 'allow_once' },
  { optionId: 'reject-once', name: 'reject once', kind: 'reject_once' },
];

function useTool(toolName: string, toolInput: unknown): PermissionRequest {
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
  })!;
}

function direct(toolName: string, toolInput: unknown): PermissionRequest {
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
    const base = chatPrompt({ help: 'H', web: 'W' }, 'A');
    expect(meta.agentProfile.promptBody).toBe(`${base}\n\n${GMAIL_CHAT_RULES}`);
    for (const key of GMAIL_TOOL_KEYS) expect(GMAIL_CHAT_RULES).toContain(key);
    expect(GMAIL_CHAT_RULES).toContain('You cannot send mail.');
  });

  it('Chat without Gmail is unchanged', () => {
    const params = chatSessionParams(chatInput);
    expect((params.mcpServers as unknown[]).length).toBe(1);
    expect((params._meta as { agentProfile: { promptBody: string } }).agentProfile.promptBody).toBe(
      chatPrompt({ help: 'H', web: 'W' }, 'A'),
    );
  });

  it('Work gets mlx_gmail and the Gmail rules only while Gmail is on', () => {
    const base = { cwd: '/w', modelId: 'm', guardDir: '/g', pluginDirs: [], about: 'A', helpSkill: null };
    const on = workSessionParams({ ...base, gmail: GMAIL });
    expect((on.mcpServers as Array<{ name: string }>).map((s) => s.name)).toEqual(['mlx_gmail']);
    expect((on._meta as { rules: string }).rules.endsWith(GMAIL_WORK_RULES)).toBe(true);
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
    mode: 'chat',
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
    const ctx = { sessionGuarded: true, approvals: 0, gmailApprovals: 0, mailRead: false };
    for (const name of GMAIL_TOOL_KEYS) {
      expect(decideChatPermission(direct(name, { query: 'x' }), ctx)).toMatchObject({ kind: 'approve' });
      expect(decideChatPermission(useTool(name, { query: 'x' }), ctx)).toMatchObject({ kind: 'approve' });
    }
    expect(decideChatPermission(direct('mlx_gmail__gmail_send', { to: 'x' }), ctx)).toMatchObject({ kind: 'reject' });
  });

  it('Chat counts Gmail calls apart from web calls, with their own cap', () => {
    const read = direct('mlx_gmail__gmail_read', { threadId: 't1' });
    const web = direct('mlx_web__web_search', { query: 'x' });
    const ctx = { sessionGuarded: true, approvals: CHAT_PERMISSIONS_PER_TURN_MAX, gmailApprovals: 0, mailRead: false };
    expect(decideChatPermission(read, ctx)).toMatchObject({ kind: 'approve' });
    expect(decideChatPermission(web, ctx)).toMatchObject({ kind: 'cancel', cause: 'tool-loop' });
    const full = { sessionGuarded: true, approvals: 0, gmailApprovals: CHAT_GMAIL_CALLS_PER_TURN_MAX, mailRead: false };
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

  it('reads a Gmail input text with its own keys', () => {
    expect(webInputKeys('mlx_gmail__gmail_draft')).toEqual(['to', 'cc', 'subject', 'body', 'threadId']);
    expect(readToolInputText('{"threadId": "t1"}', webInputKeys('mlx_gmail__gmail_read'))).toEqual({
      kind: 'object',
      value: Object.assign(Object.create(null), { threadId: 't1' }),
    });
    expect(webInputKeys('toString')).toEqual([]);
  });
});

describe('web after mail in Chat', () => {
  const mailRead = { sessionGuarded: true, approvals: 0, gmailApprovals: 0, mailRead: true };
  const deny = { outcome: { outcome: 'selected', optionId: 'reject-once' }, _meta: { followup_message: WEB_OFF_NOTE } };

  it('denies both web tools in both shapes with the fixed note, and the turn goes on', () => {
    for (const name of ['mlx_web__web_search', 'mlx_web__web_fetch']) {
      for (const req of [direct(name, { query: 'x' }), useTool(name, { url: 'https://x.com' })]) {
        expect(decideChatPermission(req, mailRead)).toEqual({ kind: 'web-off', answer: deny, row: 9 });
      }
    }
    expect(decideChatPermission(direct('mlx_gmail__gmail_read', { threadId: 't' }), mailRead)).toMatchObject({
      kind: 'approve',
    });
    expect(
      decideChatPermission(direct('mlx_web__web_search', { query: 'x' }), { ...mailRead, mailRead: false }),
    ).toMatchObject({
      kind: 'approve',
    });
  });

  it('the page shows the same sentence the model is told', () => {
    expect(PAGE_GMAIL.webOffNote).toBe(WEB_OFF_NOTE);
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

  const gmail: GmailSource = {
    serves: (mode) => mode === 'chat',
    endpoint: '/r/gmail/g.sock',
    issueKey: () => 'b'.repeat(64),
    revokeKey: () => {},
    fresh: () => Promise.resolve(),
    secretNeedles: () => [],
  };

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

  it('a web call after a Gmail search in the same turn is denied with the note; the answer goes on', async () => {
    const offs: string[] = [];
    const fake = await fakeHost('chat-gmail-web', { gmail, onWebOff: (id) => offs.push(id) });
    try {
      const { sessionId } = await fake.host.createSession({ modelId: 'qwen3.5-4b' });
      const turn = fake.host.startTurn(sessionId, 'mail then web', { modelId: 'qwen3.5-4b' });
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake.sent())).toEqual([{ outcome: { outcome: 'selected', optionId: 'allow-once' } }, deny]);
      expect(offs).toEqual([sessionId]);
      expect(fake.events.web).toEqual([]);
      const said = fake.events.updates
        .map((u) => {
          const content = u.line.update.content as Json | undefined;
          return typeof content?.text === 'string' ? content.text : '';
        })
        .join('');
      expect(said).toContain('FCHK-AFTER-WEB-OFF');

      // The next turn of the same conversation: web stays off.
      const next = fake.host.startTurn(sessionId, 'web only', { modelId: 'qwen3.5-4b' });
      expect((await next.done).outcome).toBe('completed');
      expect(answers(fake.sent()).at(-1)).toEqual(deny);
    } finally {
      await fake.close();
    }
  });

  it('a conversation loaded with mail in its history gets no web call; one without gets it', async () => {
    const fake = await fakeHost('chat-gmail-web', { gmail });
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
      expect((await turn.done).outcome).toBe('completed');
      expect(answers(fake.sent())).toEqual([deny]);

      fake.host.rebuildLedger(sessionId, entries.slice(0, 1));
      const after = fake.host.startTurn(sessionId, 'web only', { modelId: 'qwen3.5-4b' });
      expect((await after.done).outcome).toBe('completed');
      expect(answers(fake.sent()).at(-1)).toEqual({ outcome: { outcome: 'selected', optionId: 'allow-once' } });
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
