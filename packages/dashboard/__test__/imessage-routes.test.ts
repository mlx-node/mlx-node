/**
 * End-to-end integration tests for the iMessage wiring across Portato:
 * - All 11 `/api/imessage*` routes through `createDashboardRuntime`
 * - Strict zero-regex input validation on every route body, query, and path param
 * - `imessageControl` privacy pane dispatch and `ChatHostState.imessage` propagation
 * - Remote peer scoping (`createRemoteScopedRuntime`) blocking host-only permissions & remote-control config while
 *   allowing read/sync/switches/chats/draft routes
 * - `profiles`, `tool-input`, `permissions`, `AgentHost`, `ChatService`, `NoticeTracker`, and Self-chat remote control
 */

import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { readPermissionRequest, type PermissionRequest } from '../src/chat/acp/messages.js';
import {
  CHAT_IMESSAGE_CALLS_PER_TURN_MAX,
  decideChatPermission,
  entriesReadIMessage,
  imessageCall,
  imessageReadCall,
  updateReadsIMessage,
  workIMessageAnswer,
  type ChatPermissionContext,
} from '../src/chat/agent/permissions.js';
import {
  chatSessionParams,
  IMESSAGE_SERVER_NAME,
  IMESSAGE_TOOL_KEYS,
  imessageMcpServer,
  NO_WEB,
  workSessionParams,
} from '../src/chat/agent/profiles.js';
import { readToolInputText, webInputKeys } from '../src/chat/agent/tool-input.js';
import { MemoryGmailSecretStore } from '../src/chat/gmail-account/secrets.js';
import { GmailService } from '../src/chat/gmail-account/service.js';
import { hashCanonicalParticipants } from '../src/chat/imessage-account/chatdb.js';
import { validateAttachmentForSend } from '../src/chat/imessage-account/media.js';
import { unixMsToAppleNs } from '../src/chat/imessage-account/normalize.js';
import { type ExecFileError, type ExecFileFn, PRIVACY_URLS } from '../src/chat/imessage-account/permissions.js';
import {
  SEND_ATTACH_BY_GUID_SCRIPT,
  SEND_ATTACH_BY_PARTICIPANT_SCRIPT,
  SEND_TEXT_BY_GUID_SCRIPT,
  SEND_TEXT_BY_PARTICIPANT_SCRIPT,
} from '../src/chat/imessage-account/sender.js';
import { IMessageService } from '../src/chat/imessage-account/service.js';
import type {
  IMessageChatSummary,
  IMessageDraftReply,
  IMessageDraftsResponse,
  IMessageState,
} from '../src/chat/imessage-account/types.js';
import { formatChatsText, formatDraftText, formatSearchHitsText } from '../src/chat/imessage/result-text.js';
import { chatPaths } from '../src/chat/paths.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import type { ProvidersService } from '../src/chat/providers/service.js';
import type { PersonalSide } from '../src/chat/service.js';
import type { Interaction } from '../src/chat/types.js';
import { NoticeTracker } from '../src/notices/tracker.js';
import type { Notice, NoticeEvent } from '../src/notices/types.js';
import { createRemoteScopedRuntime, type PeerRuntime } from '../src/remote/scope.js';
import { createDashboardRuntime, type ApiCall, type DashboardRuntime } from '../src/runtime.js';
import {
  fakeHost,
  FakePersonal,
  fakeService,
  type FakeService,
  type Json,
  memoryProviders,
  page,
  until,
} from './helpers/chat-fake.js';
import { DEFAULT_ENGINE_SCRIPT, SELECT_PATH } from './helpers/fake-engine.js';

const tempDirs: string[] = [];
const chmodRestore: string[] = [];
const runtimes: DashboardRuntime[] = [];
const fakeServices: FakeService[] = [];
const imessageServices: IMessageService[] = [];
const gmailServices: GmailService[] = [];

function makeTempDir(prefix = 'mlx-imsg-routes-'): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  for (const rt of runtimes.splice(0)) await rt.close();
  for (const fake of fakeServices.splice(0)) await fake.close();
  for (const svc of imessageServices.splice(0)) await svc.close();
  for (const g of gmailServices.splice(0)) await g.close();
  for (const p of chmodRestore.splice(0)) {
    try {
      chmodSync(p, 0o600);
    } catch {
      // Ignore already-deleted paths.
    }
  }
  for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function seedChatDraftSession(
  chatRoot: string,
  conversationId: string,
  drafts: ReadonlyArray<{
    callId: string;
    target: string;
    chatGuid: string | null;
    handle: string | null;
    recipient: string | null;
    text: string;
    attachmentPath: string | null;
    attachmentSha256?: string | null;
    participantsSha256?: string | null;
    rawToolInput?: Record<string, unknown>;
  }>,
): void {
  const dir = join(chatPaths(chatRoot).chatSessions, 'chat-cwd', conversationId);
  mkdirSync(dir, { recursive: true });
  const nowIso = new Date().toISOString();
  writeFileSync(
    join(dir, 'summary.json'),
    JSON.stringify({
      info: { id: conversationId, cwd: '/tmp/chat' },
      session_summary: 'Drafts test',
      created_at: nowIso,
      updated_at: nowIso,
      last_active_at: nowIso,
      num_messages: 2,
      num_chat_messages: 2,
      current_model_id: 'qwen3.5-4b',
    }),
  );
  const lines: string[] = [];
  let seq = 0;
  for (const d of drafts) {
    const toolInput: Record<string, unknown> = d.rawToolInput ?? {
      chat_id_or_handle: d.target,
      text: d.text,
      ...(d.attachmentPath !== null ? { attachment_path: d.attachmentPath } : {}),
    };
    lines.push(
      JSON.stringify({
        timestamp: Math.floor(Date.now() / 1000),
        method: 'session/update',
        params: {
          sessionId: conversationId,
          update: {
            sessionUpdate: 'tool_call',
            toolCallId: d.callId,
            title: 'mlx_imessage__send_message',
            rawInput: { variant: 'UseTool', tool_name: 'mlx_imessage__send_message', tool_input: toolInput },
            _meta: {
              'x.ai/tool': {
                version: 1,
                name: 'use_tool',
                kind: 'use_tool',
                namespace: 'grok_build',
                label: 'Use Tool',
                read_only: false,
              },
            },
          },
          _meta: { eventId: `ev-${++seq}`, agentTimestampMs: Date.now() },
        },
      }),
    );
    lines.push(
      JSON.stringify({
        timestamp: Math.floor(Date.now() / 1000),
        method: 'session/update',
        params: {
          sessionId: conversationId,
          update: {
            sessionUpdate: 'tool_call_update',
            toolCallId: d.callId,
            status: 'completed',
            rawOutput: {
              type: 'MCP',
              server_name: IMESSAGE_SERVER_NAME,
              tool_name: 'send_message',
              output: {
                OkayOutput: formatDraftText({
                  target: d.target,
                  chatGuid: d.chatGuid,
                  handle: d.handle,
                  recipient: d.recipient,
                  attachment: d.attachmentPath,
                  attachmentSha256: d.attachmentSha256 ?? null,
                  participantsSha256: d.participantsSha256 ?? null,
                }),
              },
            },
          },
          _meta: { eventId: `ev-${++seq}`, agentTimestampMs: Date.now() },
        },
      }),
    );
  }
  writeFileSync(join(dir, 'updates.jsonl'), `${lines.join('\n')}\n`);
}

function createSyntheticChatDb(dbPath: string, baseMs = 1_750_000_000_000): void {
  mkdirSync(join(dbPath, '..'), { recursive: true });
  const db = new DatabaseSync(dbPath);
  try {
    db.exec(`
      PRAGMA journal_mode = WAL;
      CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id TEXT NOT NULL, service TEXT NOT NULL DEFAULT 'iMessage');
      CREATE TABLE chat (
        ROWID INTEGER PRIMARY KEY,
        guid TEXT NOT NULL,
        chat_identifier TEXT NOT NULL,
        display_name TEXT DEFAULT '',
        service_name TEXT DEFAULT 'iMessage',
        account_login TEXT DEFAULT '',
        style INTEGER DEFAULT 45
      );
      CREATE TABLE chat_handle_join (chat_id INTEGER NOT NULL, handle_id INTEGER NOT NULL);
      CREATE TABLE message (
        ROWID INTEGER PRIMARY KEY,
        guid TEXT NOT NULL,
        text TEXT,
        attributedBody BLOB,
        handle_id INTEGER DEFAULT 0,
        date INTEGER DEFAULT 0,
        date_edited INTEGER DEFAULT 0,
        date_retracted INTEGER DEFAULT 0,
        is_from_me INTEGER DEFAULT 0,
        service TEXT DEFAULT 'iMessage',
        item_type INTEGER DEFAULT 0,
        associated_message_type INTEGER DEFAULT 0,
        associated_message_emoji TEXT,
        thread_originator_guid TEXT
      );
      CREATE TABLE chat_message_join (chat_id INTEGER NOT NULL, message_id INTEGER NOT NULL);
      CREATE TABLE attachment (
        ROWID INTEGER PRIMARY KEY,
        guid TEXT NOT NULL,
        filename TEXT,
        transfer_name TEXT,
        mime_type TEXT,
        uti TEXT,
        total_bytes INTEGER DEFAULT 0,
        is_sticker INTEGER DEFAULT 0
      );
      CREATE TABLE message_attachment_join (message_id INTEGER NOT NULL, attachment_id INTEGER NOT NULL);
    `);

    db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (?, ?, ?)').run(1, '+15551234567', 'iMessage');
    db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (?, ?, ?)').run(2, 'me@icloud.com', 'iMessage');

    db.prepare(
      'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
    ).run(1, 'iMessage;-;+15551234567', '+15551234567', 'Alice', 'iMessage', 'E:me@icloud.com', 45);
    db.prepare(
      'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
    ).run(2, 'iMessage;-;me@icloud.com', 'me@icloud.com', 'Me', 'iMessage', 'E:me@icloud.com', 45);

    db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(1, 1);
    db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(2, 2);

    const insMsg = db.prepare(
      "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, ?, ?, ?, 'iMessage')",
    );
    const insJoin = db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (?, ?)');
    insMsg.run(1, 'msg-1', 'Espresso at 9am?', 1, unixMsToAppleNs(baseMs), 0);
    insJoin.run(1, 1);
    insMsg.run(2, 'msg-2', '/ai old history before arming', 2, unixMsToAppleNs(baseMs + 60_000), 1);
    insJoin.run(2, 2);
  } finally {
    db.close();
  }
}

interface MockExec {
  automationCode: string;
  contactsCode: string;
  sendBehavior: 'ok' | 'timeout' | 'no-automation';
  sends: Array<{ script: 'chat-guid' | 'participant'; args: readonly string[] }>;
  execFile: ExecFileFn;
}

function createMockExec(): MockExec {
  const mock: MockExec = {
    automationCode: '0',
    contactsCode: '3',
    sendBehavior: 'ok',
    sends: [],
    execFile: async (file, args, options) => {
      if (file === '/usr/bin/open') return { stdout: '', stderr: '' };
      const input = options?.input ?? '';
      if (input.includes('AEDeterminePermissionToAutomateTarget')) {
        return { stdout: `${mock.automationCode}\n`, stderr: '' };
      }
      if (input.includes('enumerateContactsWithFetchRequestErrorUsingBlock')) {
        return { stdout: JSON.stringify({ authorized: false, entries: [] }), stderr: '' };
      }
      if (input.includes('CNContactStore')) {
        return { stdout: `${mock.contactsCode}\n`, stderr: '' };
      }
      if (
        input === SEND_TEXT_BY_GUID_SCRIPT ||
        input === SEND_ATTACH_BY_GUID_SCRIPT ||
        input === SEND_TEXT_BY_PARTICIPANT_SCRIPT ||
        input === SEND_ATTACH_BY_PARTICIPANT_SCRIPT
      ) {
        const script =
          input === SEND_TEXT_BY_GUID_SCRIPT || input === SEND_ATTACH_BY_GUID_SCRIPT ? 'chat-guid' : 'participant';
        mock.sends.push({ script, args: args.slice(1) });
        if (mock.sendBehavior === 'timeout') {
          const err = new Error('timed out') as ExecFileError;
          err.killed = true;
          err.signal = 'SIGTERM';
          throw err;
        }
        if (mock.sendBehavior === 'no-automation') {
          const err = new Error('Not authorized to send Apple events to Messages. (-1743)') as ExecFileError;
          err.stderr = 'Not authorized to send Apple events to Messages. (-1743)';
          throw err;
        }
        return { stdout: 'MLX_OK\n', stderr: '' };
      }
      throw new Error(`unexpected execFile: ${file}`);
    },
  };
  return mock;
}

function startRuntime(opts: {
  platform?: NodeJS.Platform;
  seedDb?: boolean;
  mockExec?: MockExec;
  controls?: Array<{ action: string; url?: string }>;
  now?: () => number;
}): { rt: DashboardRuntime; base: string; chatDb: string; mock: MockExec } {
  const base = makeTempDir();
  const homeDir = join(base, 'home');
  const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
  if (opts.seedDb === true) createSyntheticChatDb(chatDb);
  const mock = opts.mockExec ?? createMockExec();
  const rt = createDashboardRuntime({
    dbPath: ':memory:',
    inProcessWorker: true,
    tracesDir: join(base, 'traces'),
    modelsDir: join(base, 'models'),
    runtimeDir: join(base, 'runtime'),
    supervisorPath: join(base, 'supervisor.json'),
    agentHome: join(base, 'agent-home'),
    chat: {
      root: join(base, 'chat'),
      homeDir,
      tempRoots: [],
      secrets: new MemorySecretStore(),
      readEndpoint: async () => null,
      gmail: {
        client: null,
        secrets: new MemoryGmailSecretStore(),
        fetch: () => Promise.reject(new TypeError('no network in tests')),
      },
      imessage: {
        platform: opts.platform ?? 'darwin',
        chatDb,
        execFile: mock.execFile,
        now: opts.now,
        syncDebounceMs: 50,
        fallbackSweepMs: 60_000,
      },
    },
    ...(opts.controls === undefined
      ? {}
      : { imessageControl: (message: { action: string; url?: string }) => opts.controls!.push(message) }),
  });
  runtimes.push(rt);
  return { rt, base, chatDb, mock };
}

const OPTIONS = [
  { optionId: 'always-allow', name: 'always allow', kind: 'allow_always' },
  { optionId: 'allow-once', name: 'allow once', kind: 'allow_once' },
  { optionId: 'reject-once', name: 'reject once', kind: 'reject_once' },
];

function useToolReq(toolName: string, toolInput: Record<string, unknown>): PermissionRequest {
  return readPermissionRequest({
    sessionId: 's',
    toolCall: {
      toolCallId: 'toolu_imsg_1',
      kind: 'other',
      title: toolName,
      rawInput: { variant: 'UseTool', tool_name: toolName, tool_input: toolInput },
      _meta: {
        'x.ai/tool': {
          version: 1,
          name: 'use_tool',
          kind: 'use_tool',
          namespace: 'grok_build',
          label: 'Use Tool',
          read_only: false,
        },
      },
    },
    options: OPTIONS,
  })!;
}

function directReq(toolName: string, toolInput: Record<string, unknown>, options = OPTIONS): PermissionRequest {
  return readPermissionRequest({
    sessionId: 's',
    toolCall: {
      toolCallId: 'toolu_imsg_2',
      kind: 'other',
      title: toolName,
      rawInput: { variant: 'MCPTool', tool_name: toolName, tool_input: toolInput },
      _meta: {
        'x.ai/tool': { version: 1, name: toolName, kind: 'other', namespace: 'mcp', label: 'Tool', read_only: false },
      },
    },
    options,
  })!;
}

describe('iMessage API routes through DashboardRuntime', () => {
  it('reports unavailable on non-macOS and mirrors state into ChatHostState.imessage', async () => {
    const { rt } = startRuntime({ platform: 'linux', seedDb: false });
    const res = await rt.call({ method: 'GET', path: '/api/imessage' });
    if (!res.ok) throw new Error(res.message);
    expect(res.body).toMatchObject({
      status: 'unavailable',
      unavailableReason: 'not-macos',
      useInChat: false,
      useInWork: false,
      askBeforeWeb: true,
    });
    const hostState = await rt.context.chat!.state();
    expect(hostState.imessage).toMatchObject({ status: 'unavailable', unavailableReason: 'not-macos' });
  });

  it('exercises all 11 /api/imessage* routes end to end with server-side draft verification and FDA gating', async () => {
    const controls: Array<{ action: string; url?: string }> = [];
    const { rt, base, chatDb, mock } = startRuntime({ platform: 'darwin', seedDb: true, controls });

    const approvedAttach = join(base, 'approved-receipt.txt');
    const injectedAttach = join(base, 'injected-secret.txt');
    writeFileSync(approvedAttach, 'receipt');
    writeFileSync(injectedAttach, 'secret');

    seedChatDraftSession(join(base, 'chat'), 'conv-1', [
      {
        callId: 'call_send_1',
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        text: 'See you at 9!',
        attachmentPath: null,
      },
      {
        callId: 'call_attach_1',
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        text: 'With attachment',
        attachmentPath: approvedAttach,
      },
      {
        callId: 'call_timeout_1',
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        text: 'Did this go?',
        attachmentPath: null,
      },
      {
        callId: 'call_discard_1',
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        text: 'Discard me',
        attachmentPath: null,
      },
    ]);

    // 1. GET /api/imessage (before opt-in or explicit sync: ready with zero mirrored chats)
    const stateRes = await rt.call({ method: 'GET', path: '/api/imessage' });
    if (!stateRes.ok) throw new Error(stateRes.message);
    const initial = stateRes.body as IMessageState;
    expect(initial.status).toBe('ready');
    expect(initial.permissions.fullDiskAccess).toBe('granted');
    expect(initial.sync.chatCount).toBe(0);
    expect(initial.detectedSelfChats).toEqual([]);

    // 2. POST /api/imessage/permissions/open -> dispatches exact macOS privacy URLs via imessageControl
    for (const pane of ['full-disk-access', 'automation', 'contacts'] as const) {
      const openRes = await rt.call({ method: 'POST', path: '/api/imessage/permissions/open', body: { pane } });
      expect(openRes.ok).toBe(true);
    }
    expect(controls).toEqual([
      { action: 'open', url: PRIVACY_URLS['full-disk-access'] },
      { action: 'open', url: PRIVACY_URLS.automation },
      { action: 'open', url: PRIVACY_URLS.contacts },
    ]);

    // 3. POST /api/imessage/permissions/prompt
    mock.automationCode = '0';
    mock.contactsCode = '3';
    const promptAuto = await rt.call({
      method: 'POST',
      path: '/api/imessage/permissions/prompt',
      body: { permission: 'automation' },
    });
    expect(promptAuto).toMatchObject({ ok: true, body: { permissions: { automation: 'granted' } } });
    const promptContacts = await rt.call({
      method: 'POST',
      path: '/api/imessage/permissions/prompt',
      body: { permission: 'contacts' },
    });
    expect(promptContacts).toMatchObject({ ok: true, body: { permissions: { contacts: 'granted' } } });

    // 4. POST /api/imessage/sync (explicit user sync indexes chats and detects self-chats)
    const syncRes = await rt.call({ method: 'POST', path: '/api/imessage/sync' });
    expect(syncRes).toMatchObject({
      ok: true,
      body: {
        status: 'ready',
        sync: { chatCount: 2, messageCount: 2 },
        detectedSelfChats: [{ guid: 'iMessage;-;me@icloud.com' }],
      },
    });

    // 5. PUT /api/imessage/switches
    const swRes = await rt.call({
      method: 'PUT',
      path: '/api/imessage/switches',
      body: { useInChat: true, useInWork: true, useInPersonal: true, askBeforeWeb: false },
    });
    expect(swRes).toMatchObject({
      ok: true,
      body: { useInChat: true, useInWork: true, useInPersonal: true, askBeforeWeb: false },
    });
    expect((await rt.context.chat!.state()).imessage).toMatchObject({
      useInChat: true,
      useInWork: true,
      askBeforeWeb: false,
    });

    // 6. PUT /api/imessage/remote-control
    const rcRes = await rt.call({
      method: 'PUT',
      path: '/api/imessage/remote-control',
      body: {
        enabled: true,
        mode: 'allowlist',
        selfChatGuid: 'iMessage;-;me@icloud.com',
        allowedHandles: ['+15551234567'],
        triggerPrefix: '/bot',
        debounceMs: 1800,
        targetAgent: 'chat',
      },
    });
    expect(rcRes).toMatchObject({
      ok: true,
      body: {
        remoteControl: {
          enabled: true,
          mode: 'allowlist',
          selfChatGuid: 'iMessage;-;me@icloud.com',
          allowedHandles: ['+15551234567'],
          triggerPrefix: '/bot',
          debounceMs: 1800,
          targetAgent: 'chat',
        },
      },
    });

    // 7. GET /api/imessage/chats (with and without limit/query)
    const allChats = await rt.call({ method: 'GET', path: '/api/imessage/chats' });
    if (!allChats.ok) throw new Error(allChats.message);
    expect((allChats.body as { chats: IMessageChatSummary[] }).chats).toHaveLength(2);
    const filteredChats = await rt.call({ method: 'GET', path: '/api/imessage/chats?limit=1&query=Alice' });
    if (!filteredChats.ok) throw new Error(filteredChats.message);
    expect((filteredChats.body as { chats: IMessageChatSummary[] }).chats.map((c) => c.guid)).toEqual([
      'iMessage;-;+15551234567',
    ]);

    // 8. GET /api/imessage/conversations/:id/drafts
    const emptyDrafts = await rt.call({ method: 'GET', path: '/api/imessage/conversations/conv-1/drafts' });
    expect(emptyDrafts).toMatchObject({ ok: true, body: { drafts: {} } });

    // 9. POST /api/imessage/conversations/:id/drafts/:call/send
    // 9a. Forged draft (not in transcript) fails with not-found
    const forgedRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-1/drafts/call_forged/send',
      body: { target: 'iMessage;-;+15551234567', text: 'Forged!' },
    });
    expect(forgedRes).toMatchObject({ ok: false, code: 'E_NOT_FOUND', reason: 'not-found' });
    expect(mock.sends).toHaveLength(0);

    // 9b. Injecting an attachment not present in the original draft fails with bad-attachment
    const injectedRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-1/drafts/call_send_1/send',
      body: { target: 'iMessage;-;+15551234567', text: 'See you at 9!', attachmentPath: injectedAttach },
    });
    expect(injectedRes).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', reason: 'bad-attachment' });
    expect(mock.sends).toHaveLength(0);

    // 9c. Clearing an existing draft's attachment (null) succeeds and sends text only
    const clearedAttachRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-1/drafts/call_attach_1/send',
      body: {
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        text: 'Removed attachment',
        attachmentPath: null,
      },
    });
    expect(clearedAttachRes).toMatchObject({
      ok: true,
      body: { draft: { state: 'sent', text: 'Removed attachment', attachmentPath: null } },
    });
    expect(mock.sends).toHaveLength(1);

    // 9d. Verified send succeeds (text editable)
    const sendRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-1/drafts/call_send_1/send',
      body: { target: 'iMessage;-;+15551234567', text: 'See you at 9!' },
    });
    if (!sendRes.ok) throw new Error(sendRes.message);
    const sendBody = sendRes.body as IMessageDraftReply;
    expect(sendBody.draft).toMatchObject({ state: 'sent', text: 'See you at 9!' });
    expect(sendBody.imessage.sendsEnded).toBe(4);
    expect(mock.sends).toHaveLength(2);

    // Duplicate send is blocked with already-sent
    const dupRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-1/drafts/call_send_1/send',
      body: { target: 'iMessage;-;+15551234567', text: 'See you at 9!' },
    });
    expect(dupRes).toMatchObject({ ok: false, code: 'E_CONFLICT', reason: 'already-sent' });

    // 10. POST /api/imessage/conversations/:id/drafts/:call/discard
    const discardRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-1/drafts/call_discard_1/discard',
    });
    expect(discardRes).toMatchObject({ ok: true, body: { draft: { state: 'discarded' } } });

    // 11. Uncertain timeout -> unknown -> POST /api/imessage/conversations/:id/drafts/:call/not-sent
    mock.sendBehavior = 'timeout';
    const uncertainRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-1/drafts/call_timeout_1/send',
      body: { target: 'iMessage;-;+15551234567', text: 'Did this go?' },
    });
    expect(uncertainRes).toMatchObject({ ok: true, body: { draft: { state: 'unknown' } } });
    const blockedRetry = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-1/drafts/call_timeout_1/send',
      body: { target: 'iMessage;-;+15551234567', text: 'Did this go?' },
    });
    expect(blockedRetry).toMatchObject({ ok: false, code: 'E_CONFLICT', reason: 'needs-check' });

    const reopenRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-1/drafts/call_timeout_1/not-sent',
    });
    expect(reopenRes.ok).toBe(true);
    const afterReopenRes = await rt.call({ method: 'GET', path: '/api/imessage/conversations/conv-1/drafts' });
    if (!afterReopenRes.ok) throw new Error(afterReopenRes.message);
    const afterReopen = afterReopenRes.body as IMessageDraftsResponse;
    expect(afterReopen.drafts.call_timeout_1).toBeUndefined();
    expect(afterReopen.drafts.call_send_1?.state).toBe('sent');
    expect(afterReopen.drafts.call_discard_1?.state).toBe('discarded');

    // 12. Revoking Full Disk Access closes mirror and causes GET /api/imessage/chats to return E_FORBIDDEN
    chmodSync(chatDb, 0o000);
    chmodRestore.push(chatDb);
    const revokedChatsRes = await rt.call({ method: 'GET', path: '/api/imessage/chats' });
    expect(revokedChatsRes).toMatchObject({ ok: false, code: 'E_FORBIDDEN', reason: 'needs-permissions' });
  });

  it('strictly binds draft send attachments to broker preview and rejects conflicting attachment aliases', async () => {
    const { rt, base, mock } = startRuntime({ platform: 'darwin', seedDb: true });
    const approvedAttach = join(base, 'approved.txt');
    const secretAttach = join(base, 'secret-passwd.txt');
    writeFileSync(approvedAttach, 'approved');
    writeFileSync(secretAttach, 'secret');

    seedChatDraftSession(join(base, 'chat'), 'conv-attach-bind', [
      {
        // Case A: conflicting `attachment_path: ""` + `attachmentPath: secretAttach`, broker preview showed NO attachment.
        callId: 'call_blank_conflict',
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        text: 'Hello',
        attachmentPath: null,
        rawToolInput: {
          chat_id_or_handle: 'iMessage;-;+15551234567',
          text: 'Hello',
          attachment_path: '',
          attachmentPath: secretAttach,
        },
      },
      {
        // Case B: raw input has attachment_path, but broker preview showed NO attachment -> NEVER authorize any attachment!
        callId: 'call_no_preview_attach',
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        text: 'Hello',
        attachmentPath: null,
        rawToolInput: {
          chat_id_or_handle: 'iMessage;-;+15551234567',
          text: 'Hello',
          attachment_path: secretAttach,
        },
      },
      {
        // Case C: two conflicting non-empty aliases in raw tool input even with a preview -> invalid draft!
        callId: 'call_two_nonempty_conflict',
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        text: 'Hello',
        attachmentPath: approvedAttach,
        rawToolInput: {
          chat_id_or_handle: 'iMessage;-;+15551234567',
          text: 'Hello',
          attachment_path: approvedAttach,
          attachmentPath: secretAttach,
        },
      },
    ]);

    // Case A: sending with secretAttach MUST be rejected (never authorized by fallback alias)!
    expect(
      await rt.call({
        method: 'POST',
        path: '/api/imessage/conversations/conv-attach-bind/drafts/call_blank_conflict/send',
        body: {
          target: 'iMessage;-;+15551234567',
          chatGuid: 'iMessage;-;+15551234567',
          text: 'Hello',
          attachmentPath: secretAttach,
        },
      }),
    ).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', reason: 'bad-attachment' });

    // Case B: preview with no attachment rejects any attachment on send!
    expect(
      await rt.call({
        method: 'POST',
        path: '/api/imessage/conversations/conv-attach-bind/drafts/call_no_preview_attach/send',
        body: {
          target: 'iMessage;-;+15551234567',
          chatGuid: 'iMessage;-;+15551234567',
          text: 'Hello',
          attachmentPath: secretAttach,
        },
      }),
    ).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', reason: 'bad-attachment' });

    // Case C: conflicting non-empty aliases invalidate the draft completely!
    expect(
      await rt.call({
        method: 'POST',
        path: '/api/imessage/conversations/conv-attach-bind/drafts/call_two_nonempty_conflict/send',
        body: {
          target: 'iMessage;-;+15551234567',
          chatGuid: 'iMessage;-;+15551234567',
          text: 'Hello',
          attachmentPath: approvedAttach,
        },
      }),
    ).toMatchObject({ ok: false, code: 'E_NOT_FOUND', reason: 'not-found' });

    expect(mock.sends).toHaveLength(0);
  });

  it('binds attachment SHA-256 per immutable draft tool output so approving v2 in Draft 2 never allows Draft 1 to send v2', async () => {
    const { rt, base, mock } = startRuntime({ platform: 'darwin', seedDb: true });
    const sharedAttach = join(base, 'quarterly-report.txt');

    writeFileSync(sharedAttach, 'version-1-approved-bytes');
    const v1 = validateAttachmentForSend(sharedAttach);
    if (!v1.ok) throw new Error('expected valid v1 attachment');

    writeFileSync(sharedAttach, 'version-2-replaced-bytes');
    const v2 = validateAttachmentForSend(sharedAttach);
    if (!v2.ok) throw new Error('expected valid v2 attachment');
    expect(v2.sha256).not.toBe(v1.sha256);

    seedChatDraftSession(join(base, 'chat'), 'conv-per-draft-sha', [
      {
        callId: 'call_draft_v1',
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        text: 'Sending v1',
        attachmentPath: sharedAttach,
        attachmentSha256: v1.sha256,
      },
      {
        callId: 'call_draft_v2',
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        text: 'Sending v2',
        attachmentPath: sharedAttach,
        attachmentSha256: v2.sha256,
      },
    ]);

    // File on disk is currently v2: confirming Draft 1 MUST fail with bad-attachment even though Draft 2 approved v2!
    const draft1Res = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-per-draft-sha/drafts/call_draft_v1/send',
      body: {
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        text: 'Sending v1',
        attachmentPath: sharedAttach,
      },
    });
    expect(draft1Res).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', reason: 'bad-attachment' });
    expect(mock.sends).toHaveLength(0);

    // Confirming Draft 2 succeeds and delivers v2 bytes!
    const draft2Res = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-per-draft-sha/drafts/call_draft_v2/send',
      body: {
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        text: 'Sending v2',
        attachmentPath: sharedAttach,
      },
    });
    expect(draft2Res).toMatchObject({ ok: true, body: { draft: { state: 'sent', attachmentPath: sharedAttach } } });
    expect(mock.sends).toHaveLength(2);
    expect(readFileSync(mock.sends[1]!.args[1]!, 'utf8')).toBe('version-2-replaced-bytes');
  });

  it('fails closed with bad-target when a group chat adds a participant between draft creation and route send', async () => {
    const { rt, base, chatDb, mock } = startRuntime({ platform: 'darwin', seedDb: true });

    // Seed a group chat (chat_id = 3, Launch Crew) with {Alice (+15551234567), Bob (bob@example.com)}.
    const dbInit = new DatabaseSync(chatDb);
    try {
      dbInit.prepare('INSERT INTO handle (ROWID, id, service) VALUES (3, ?, ?)').run('bob@example.com', 'iMessage');
      dbInit
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (3, ?, ?, ?, ?, ?, 43)',
        )
        .run('iMessage;+;chat-grp-1', 'chat-grp-1', 'Launch Crew', 'iMessage', 'E:me@icloud.com');
      dbInit.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (3, 1)').run();
      dbInit.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (3, 3)').run();
    } finally {
      dbInit.close();
    }

    const participantsHash = hashCanonicalParticipants(['+15551234567', 'bob@example.com']);
    seedChatDraftSession(join(base, 'chat'), 'conv-group-sha', [
      {
        callId: 'call_grp_verified',
        target: 'Launch Crew',
        chatGuid: 'iMessage;+;chat-grp-1',
        handle: null,
        recipient: 'Launch Crew (group: Alice, bob@example.com)',
        text: 'Launch at noon',
        attachmentPath: null,
        participantsSha256: participantsHash,
      },
      {
        callId: 'call_grp_no_hash',
        target: 'Launch Crew',
        chatGuid: 'iMessage;+;chat-grp-1',
        handle: null,
        recipient: 'Launch Crew (group: Alice, bob@example.com)',
        text: 'Legacy unhashed group draft',
        attachmentPath: null,
        participantsSha256: null,
      },
    ]);

    // Sync once so mirror knows the group chat.
    await rt.call({ method: 'POST', path: '/api/imessage/sync' });

    // 1. Add Charlie to chat_handle_join in chat.db BEFORE user clicks Send!
    const dbAdd = new DatabaseSync(chatDb);
    try {
      dbAdd.prepare('INSERT INTO handle (ROWID, id, service) VALUES (4, ?, ?)').run('+15557778888', 'iMessage');
      dbAdd.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (3, 4)').run();
    } finally {
      dbAdd.close();
    }

    const mutatedRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-group-sha/drafts/call_grp_verified/send',
      body: { target: 'Launch Crew', chatGuid: 'iMessage;+;chat-grp-1', text: 'Launch at noon' },
    });
    expect(mutatedRes).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', reason: 'bad-target' });
    expect(mock.sends).toHaveLength(0);

    // 2. Group draft lacking participants_sha256 fails closed even after restoring original membership.
    const dbRestore = new DatabaseSync(chatDb);
    try {
      dbRestore.prepare('DELETE FROM chat_handle_join WHERE chat_id = 3 AND handle_id = 4').run();
    } finally {
      dbRestore.close();
    }
    const missingHashRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-group-sha/drafts/call_grp_no_hash/send',
      body: { target: 'Launch Crew', chatGuid: 'iMessage;+;chat-grp-1', text: 'Legacy unhashed group draft' },
    });
    expect(missingHashRes).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', reason: 'bad-target' });
    expect(mock.sends).toHaveLength(0);

    // 3. Verified group draft sends cleanly once live participants match {Alice, Bob}.
    const okRes = await rt.call({
      method: 'POST',
      path: '/api/imessage/conversations/conv-group-sha/drafts/call_grp_verified/send',
      body: { target: 'Launch Crew', chatGuid: 'iMessage;+;chat-grp-1', text: 'Launch at noon' },
    });
    expect(okRes).toMatchObject({ ok: true, body: { draft: { state: 'sent', chatGuid: 'iMessage;+;chat-grp-1' } } });
    expect(mock.sends).toHaveLength(1);
    expect(mock.sends[0]).toEqual({ script: 'chat-guid', args: ['iMessage;+;chat-grp-1', 'Launch at noon'] });
  });

  it('validates all route bodies, queries, and params strictly', async () => {
    const { rt } = startRuntime({ platform: 'darwin', seedDb: true });

    // No-body routes reject extra fields
    expect(await rt.call({ method: 'GET', path: '/api/imessage', body: { x: 1 } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'POST', path: '/api/imessage/sync', body: { x: 1 } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });

    // permissions/open
    expect(await rt.call({ method: 'POST', path: '/api/imessage/permissions/open', body: {} })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(
      await rt.call({ method: 'POST', path: '/api/imessage/permissions/open', body: { pane: 'microphone' } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({
        method: 'POST',
        path: '/api/imessage/permissions/open',
        body: { pane: 'contacts', extra: true },
      }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });

    // permissions/prompt
    expect(
      await rt.call({
        method: 'POST',
        path: '/api/imessage/permissions/prompt',
        body: { permission: 'full-disk-access' },
      }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });

    // switches
    expect(await rt.call({ method: 'PUT', path: '/api/imessage/switches', body: {} })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'PUT', path: '/api/imessage/switches', body: { useInChat: 'yes' } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(
      await rt.call({ method: 'PUT', path: '/api/imessage/switches', body: { useInChat: true, extra: 1 } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });

    // remote-control
    expect(await rt.call({ method: 'PUT', path: '/api/imessage/remote-control', body: {} })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(
      await rt.call({ method: 'PUT', path: '/api/imessage/remote-control', body: { debounceMs: 500 } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({ method: 'PUT', path: '/api/imessage/remote-control', body: { debounceMs: 5000 } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({ method: 'PUT', path: '/api/imessage/remote-control', body: { debounceMs: 2000.5 } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({ method: 'PUT', path: '/api/imessage/remote-control', body: { mode: 'everyone' } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({ method: 'PUT', path: '/api/imessage/remote-control', body: { targetAgent: 'work' } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({ method: 'PUT', path: '/api/imessage/remote-control', body: { triggerPrefix: '/ai\n' } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({
        method: 'PUT',
        path: '/api/imessage/remote-control',
        body: { allowedHandles: Array.from({ length: 33 }, (_, i) => `+1555000${String(i).padStart(4, '0')}`) },
      }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });

    // chats query
    expect(await rt.call({ method: 'GET', path: '/api/imessage/chats?limit=0' })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'GET', path: '/api/imessage/chats?limit=501' })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'GET', path: '/api/imessage/chats?limit=abc' })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'GET', path: '/api/imessage/chats?unknown=1' })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'GET', path: '/api/imessage/chats?limit=5&limit=10' })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });

    // drafts send & params
    const sendPath = '/api/imessage/conversations/conv-1/drafts/call_1/send';
    expect(await rt.call({ method: 'POST', path: sendPath, body: { target: 'a' } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'POST', path: sendPath, body: { target: '', text: 'hi' } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(
      await rt.call({ method: 'POST', path: sendPath, body: { target: 'a', text: 'hi', bcc: 'x' } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({ method: 'POST', path: sendPath, body: { target: 'a', text: 'x'.repeat(20_001) } }),
    ).toMatchObject({ code: 'E_PAYLOAD_TOO_LARGE' });
    expect(
      await rt.call({ method: 'POST', path: '/api/imessage/conversations/a.b/drafts/call_1/send', body: {} }),
    ).toMatchObject({ code: 'E_NOT_FOUND' });
    expect(
      await rt.call({ method: 'POST', path: '/api/imessage/conversations/conv-1/drafts/bad%20call/discard' }),
    ).toMatchObject({ code: 'E_NOT_FOUND' });
  });
});

describe('createRemoteScopedRuntime for iMessage', () => {
  it('blocks permissions/*, switches, remote-control, sync, chats, and draft send while allowing read, drafts list, discard, and not-sent', async () => {
    const forwarded: ApiCall[] = [];
    const peerStub: PeerRuntime = {
      call: async () => ({ ok: true, status: 200, body: {} }),
      callPeer: async (apiCall) => {
        forwarded.push(apiCall);
        return { ok: true, status: 200, body: { method: apiCall.method, path: apiCall.path } };
      },
      subscribe: () => () => {},
      watchLive: () => () => {},
    };
    const scoped = createRemoteScopedRuntime(peerStub);

    for (const blocked of [
      { method: 'POST', path: '/api/imessage/permissions/open', body: { pane: 'full-disk-access' } },
      { method: 'POST', path: '/api/imessage/permissions/prompt', body: { permission: 'automation' } },
      { method: 'PUT', path: '/api/imessage/switches', body: { useInChat: true } },
      { method: 'PUT', path: '/api/imessage/remote-control', body: { enabled: true } },
      { method: 'POST', path: '/api/imessage/sync' },
      { method: 'GET', path: '/api/imessage/chats?limit=10' },
      {
        method: 'POST',
        path: '/api/imessage/conversations/conv-1/drafts/call_1/send',
        body: { target: '+15551234567', text: 'Hi' },
      },
      { method: 'POST', path: '/api/imessage/chats/../permissions/open', body: { pane: 'contacts' } },
      { method: 'PUT', path: '/api/imessage/switches/../remote-control', body: { enabled: true } },
      {
        method: 'POST',
        path: '/api/imessage/conversations/conv-1/drafts/call_1/discard/../send',
        body: { target: '+15551234567', text: 'Hi' },
      },
    ]) {
      expect(await scoped.call(blocked)).toEqual({
        ok: false,
        status: 403,
        code: 'E_FORBIDDEN',
        message: 'This iMessage action can only be performed on the host Mac.',
      });
    }
    expect(forwarded).toEqual([]);

    for (const allowed of [
      { method: 'GET', path: '/api/imessage' },
      { method: 'GET', path: '/api/imessage/conversations/conv-1/drafts' },
      { method: 'POST', path: '/api/imessage/conversations/conv-1/drafts/call_1/discard' },
      { method: 'POST', path: '/api/imessage/conversations/conv-1/drafts/call_1/not-sent' },
    ]) {
      expect(await scoped.call(allowed)).toEqual({
        ok: true,
        status: 200,
        body: { method: allowed.method, path: allowed.path },
      });
    }
    expect(forwarded).toHaveLength(4);
  });
});

describe('iMessage profiles, tool-input, and permissions', () => {
  it('wires mlx_imessage server, env, and rules into chatSessionParams and workSessionParams', () => {
    const imsg = {
      command: '/usr/local/bin/node',
      script: '/app/imessage/server.js',
      endpoint: '/tmp/i.sock',
      key: 'a'.repeat(64),
    };
    expect(imessageMcpServer(imsg)).toEqual({
      name: IMESSAGE_SERVER_NAME,
      command: imsg.command,
      args: [imsg.script],
      env: [
        { name: 'MLX_IMESSAGE_ENDPOINT', value: imsg.endpoint },
        { name: 'MLX_IMESSAGE_KEY', value: imsg.key },
        { name: 'NODE_NO_WARNINGS', value: '1' },
        { name: 'ELECTRON_RUN_AS_NODE', value: '1' },
      ],
    });

    const chatParams = chatSessionParams({
      cwd: '/tmp/chat',
      modelId: 'qwen3.5-4b',
      webServer: { command: 'node', script: 'web.js' },
      web: NO_WEB,
      skills: { help: 'help body', web: 'web body' },
      about: 'about',
      pluginDir: '/tmp/plugin',
      ledgerFile: '/tmp/ledger.json',
      imessage: imsg,
    });
    const chatServers = chatParams.mcpServers as Array<{ name: string }>;
    expect(chatServers.map((s) => s.name)).toContain(IMESSAGE_SERVER_NAME);
    const chatPrompt = ((chatParams._meta as Record<string, unknown>).agentProfile as Record<string, unknown>)
      .promptBody as string;
    expect(chatPrompt).toContain('# iMessage tools');
    expect(chatPrompt).toContain('mlx_imessage__send_message');

    const workParams = workSessionParams({
      cwd: '/tmp/work',
      modelId: 'qwen3.5-4b',
      guardDir: '/tmp/guard',
      pluginDirs: [],
      about: 'about',
      helpSkill: null,
      web: {
        server: { command: 'node', script: 'web.js' },
        config: { searchProvider: 'duckduckgo', searchKey: '', fetchProvider: 'none', fetchKey: '' },
        ledgerFile: '/tmp/ledger.json',
      },
      imessage: imsg,
    });
    const workServers = workParams.mcpServers as Array<{ name: string }>;
    expect(workServers.map((s) => s.name)).toContain(IMESSAGE_SERVER_NAME);
    const workRules = (workParams._meta as Record<string, unknown>).rules as string;
    expect(workRules).toContain('mlx_imessage__list_chats');
    expect(workRules).toContain('After you read mail, a web search or page fetch can wait');
  });

  it('parses mlx_imessage tool inputs and enforces Chat/Work permissions & read detection', () => {
    for (const key of IMESSAGE_TOOL_KEYS) {
      expect(webInputKeys(key).length).toBeGreaterThan(0);
    }
    expect(
      readToolInputText(
        '{"chat_id_or_handle":"+15551234567","text":"hi","attachment_path":"/tmp/a.png"}',
        webInputKeys('mlx_imessage__send_message'),
      ),
    ).toEqual({
      kind: 'object',
      value: { chat_id_or_handle: '+15551234567', text: 'hi', attachment_path: '/tmp/a.png' },
    });

    const listReq = useToolReq('mlx_imessage__list_chats', { limit: 10 });
    const getReq = directReq('mlx_imessage__get_messages', { chat_id: 'iMessage;-;+15551234567' });
    const draftReq = directReq('mlx_imessage__send_message', { chat_id_or_handle: '+15551234567', text: 'Hi' });

    expect(imessageCall(listReq)?.toolName).toBe('mlx_imessage__list_chats');
    expect(imessageCall(getReq)?.toolName).toBe('mlx_imessage__get_messages');
    expect(imessageReadCall(listReq)).toBe(true);
    expect(imessageReadCall(getReq)).toBe(true);
    expect(imessageReadCall(draftReq)).toBe(false);

    const baseCtx: ChatPermissionContext = {
      sessionGuarded: true,
      approvals: 0,
      gmailApprovals: 0,
      imessageApprovals: 0,
      mailRead: false,
      askBeforeWeb: true,
      web: { search: 'exa', fetch: 'firecrawl' },
    };
    expect(decideChatPermission(listReq, baseCtx)).toEqual({
      kind: 'approve',
      answer: { outcome: 'selected', optionId: 'allow-once' },
      row: 7,
    });
    expect(decideChatPermission(listReq, { ...baseCtx, imessageApprovals: CHAT_IMESSAGE_CALLS_PER_TURN_MAX })).toEqual({
      kind: 'cancel',
      answer: { outcome: 'cancelled' },
      cause: 'tool-loop',
      cancelTurn: true,
      row: 4,
    });

    // Work auto-approves session's own calls, refuses helpers and user hook asks
    expect(workIMessageAnswer(getReq, true)).toEqual({ outcome: 'selected', optionId: 'allow-once' });
    expect(workIMessageAnswer(getReq, false)).toBeNull();
    expect(
      workIMessageAnswer({ ...getReq, requester: { label: 'Helper', sessionId: 'c1', runId: null, cwd: '/w' } }, true),
    ).toBeNull();
    expect(
      workIMessageAnswer({ ...getReq, hookAsk: { hookName: 'global/policy', reason: 'confirm' } }, true),
    ).toBeNull();

    // Live update & transcript detection
    expect(
      updateReadsIMessage({
        sessionUpdate: 'tool_call',
        rawInput: { variant: 'UseTool', tool_name: 'mlx_imessage__search_messages', tool_input: { query: 'hi' } },
      }),
    ).toBe(true);
    expect(
      updateReadsIMessage({
        sessionUpdate: 'tool_call_update',
        rawOutput: {
          type: 'MCP',
          server_name: IMESSAGE_SERVER_NAME,
          tool_name: 'list_chats',
          output: { OkayOutput: formatChatsText([]) },
        },
      }),
    ).toBe(true);
    // Draft containing resolved local chatGuid/recipient metadata MUST mark privateRead on both live updates and reload/rewind!
    expect(
      updateReadsIMessage({
        sessionUpdate: 'tool_call_update',
        rawOutput: {
          type: 'MCP',
          server_name: IMESSAGE_SERVER_NAME,
          tool_name: 'send_message',
          output: {
            OkayOutput: formatDraftText({
              target: '+15551234567',
              chatGuid: 'iMessage;-;+15551234567',
              handle: '+15551234567',
              recipient: 'Alice',
              attachment: null,
            }),
          },
        },
      }),
    ).toBe(true);
    // Unresolved raw-handle draft (neither chatGuid nor recipient) does NOT read private iMessage metadata.
    expect(
      updateReadsIMessage({
        sessionUpdate: 'tool_call_update',
        rawOutput: {
          type: 'MCP',
          server_name: IMESSAGE_SERVER_NAME,
          tool_name: 'send_message',
          output: {
            OkayOutput: formatDraftText({
              target: '+15559990000',
              chatGuid: null,
              handle: '+15559990000',
              recipient: null,
              attachment: null,
            }),
          },
        },
      }),
    ).toBe(false);

    const searchEntry = {
      kind: 'tool',
      ts: 1,
      id: 'c1',
      name: 'use_tool',
      title: 'search',
      status: 'completed',
      output: formatSearchHitsText('hi', []),
    } as TranscriptEntry;
    const resolvedDraftEntry = {
      kind: 'tool',
      ts: 2,
      id: 'c2',
      name: 'mlx_imessage__send_message',
      title: 'send',
      status: 'completed',
      output: formatDraftText({
        target: '+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice',
        attachment: null,
      }),
    } as TranscriptEntry;
    const recipientOnlyDraftEntry = {
      kind: 'tool',
      ts: 3,
      id: 'c3',
      name: 'mlx_imessage__send_message',
      title: 'send',
      status: 'completed',
      output: formatDraftText({
        target: 'Diana New',
        chatGuid: null,
        handle: '+15554443333',
        recipient: 'Diana New',
        attachment: null,
      }),
    } as TranscriptEntry;
    const guidOnlyDraftEntry = {
      kind: 'tool',
      ts: 4,
      id: 'c4',
      name: 'mlx_imessage__send_message',
      title: 'send',
      status: 'completed',
      output: formatDraftText({
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: null,
        attachment: null,
      }),
    } as TranscriptEntry;
    const unresolvedDraftEntry = {
      kind: 'tool',
      ts: 5,
      id: 'c5',
      name: 'mlx_imessage__send_message',
      title: 'send',
      status: 'completed',
      output: formatDraftText({
        target: '+15559990000',
        chatGuid: null,
        handle: '+15559990000',
        recipient: null,
        attachment: null,
      }),
    } as TranscriptEntry;
    expect(entriesReadIMessage([searchEntry])).toBe(true);
    expect(entriesReadIMessage([resolvedDraftEntry])).toBe(true);
    expect(entriesReadIMessage([recipientOnlyDraftEntry])).toBe(true);
    expect(entriesReadIMessage([guidOnlyDraftEntry])).toBe(true);
    expect(entriesReadIMessage([unresolvedDraftEntry])).toBe(false);
  });
});

describe('ChatService + AgentHost + NoticeTracker + RemoteControl integration', () => {
  it('Chat: reading iMessage gates web calls; Always allow persists imessage.askBeforeWeb=false without touching Gmail', async () => {
    const dir = makeTempDir('mlx-imsg-chat-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    createSyntheticChatDb(chatDb);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
    });
    imessageServices.push(imessage);
    await imessage.start();
    await imessage.setSwitches({ useInChat: true });

    const gmail = new GmailService({
      paths: { settings: paths.gmail, brokerDir: paths.gmailBroker, drafts: paths.gmailDrafts },
      client: null,
      secrets: new MemoryGmailSecretStore(),
    });
    gmailServices.push(gmail);

    const secrets = new MemorySecretStore();
    await secrets.set('exa', 'exa-key-0123456789abcdef');
    let providers: ProvidersService | null = null;

    const fake = fakeService('chat-gmail-web', {
      providers: (p) => (providers = memoryProviders(p, { secrets })),
      gmail,
      imessage,
      mutate: (scenario) => {
        (scenario.session as Json).mcpServers = 2;
        scenario.prompts = [
          {
            match: 'imessage then web',
            steps: [
              {
                webCall: {
                  shape: 'use_tool',
                  id: 'toolu_imsg_read',
                  tool_name: 'mlx_imessage__get_messages',
                  tool_input: { chat_id: 'iMessage;-;+15551234567' },
                },
                onAllow: { okayOutput: formatChatsText([]) },
              },
              {
                webCall: {
                  shape: 'use_tool',
                  id: 'toolu_web_1',
                  tool_name: 'mlx_web__web_search',
                  tool_input: { query: 'espresso time' },
                },
                onAllow: { okayOutput: 'WEB_SEARCH results=0' },
              },
              {
                webCall: {
                  shape: 'use_tool',
                  id: 'toolu_web_2',
                  tool_name: 'mlx_web__web_search',
                  tool_input: { query: 'second search' },
                },
                onAllow: { okayOutput: 'WEB_SEARCH results=0' },
              },
              { text: 'Checked.', chunk: 8 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    fakeServices.push(fake);
    await providers!.select({ search: 'exa' });

    const { conversation } = await fake.service.create({ mode: 'chat', text: 'imessage then web' });
    const watched = page(fake.service, conversation.id);
    const openInteractions = (): Interaction[] => {
      const open = new Map<string, Interaction>();
      for (const e of watched.events) {
        if (e.type === 'sync') {
          open.clear();
          for (const i of e.interactions) open.set(i.id, i);
        } else if (e.type === 'interaction') open.set(e.interaction.id, e.interaction);
        else if (e.type === 'interaction-closed') open.delete(e.id);
      }
      return [...open.values()];
    };

    await until(() => openInteractions().length === 1, 10_000);
    const card = openInteractions()[0]!;
    expect(card).toMatchObject({
      kind: 'web',
      tool: 'search',
      provider: 'exa',
      main: 'espresso time',
      readSources: ['imessage'],
    });

    await fake.service.answer(conversation.id, card.id, { web: 'always' });
    expect(imessage.asksBeforeWeb()).toBe(false);
    expect(JSON.parse(readFileSync(paths.imessage, 'utf8'))).toMatchObject({ askBeforeWeb: false });
    // Gmail was never read and stays untouched.
    expect(gmail.asksBeforeWeb()).toBe(true);

    await watched.ended(1);
    watched.off();
  }, 15_000);

  it('Chat: Gmail-only read discloses readSources=[gmail] and Always allow leaves iMessage untouched; reading both discloses both', async () => {
    // Part A: Gmail-only read -> card carries readSources: ['gmail'] and Always allow leaves imessage.askBeforeWeb=true.
    const dirA = makeTempDir('mlx-imsg-gmail-only-');
    const pathsA = chatPaths(join(dirA, 'chat'));
    const homeDirA = join(dirA, 'home');
    const chatDbA = join(homeDirA, 'Library', 'Messages', 'chat.db');
    createSyntheticChatDb(chatDbA);
    const mockA = createMockExec();

    const imessageA = new IMessageService({
      paths: {
        settings: pathsA.imessage,
        mirrorDb: pathsA.imessageMirror,
        brokerDir: pathsA.imessageBroker,
        drafts: pathsA.imessageDrafts,
        chatDb: chatDbA,
        homeDir: homeDirA,
      },
      platform: 'darwin',
      execFile: mockA.execFile,
    });
    imessageServices.push(imessageA);
    await imessageA.start();
    await imessageA.setSwitches({ useInChat: true });

    const gmailA = new GmailService({
      paths: { settings: pathsA.gmail, brokerDir: pathsA.gmailBroker, drafts: pathsA.gmailDrafts },
      client: null,
      secrets: new MemoryGmailSecretStore(),
    });
    gmailServices.push(gmailA);

    const secretsA = new MemorySecretStore();
    await secretsA.set('exa', 'exa-key-0123456789abcdef');
    let providersA: ProvidersService | null = null;

    const fakeA = fakeService('chat-gmail-web', {
      providers: (p) => (providersA = memoryProviders(p, { secrets: secretsA })),
      gmail: gmailA,
      imessage: imessageA,
      mutate: (scenario) => {
        (scenario.session as Json).mcpServers = 2;
      },
    });
    fakeServices.push(fakeA);
    await providersA!.select({ search: 'exa' });

    const { conversation: convA } = await fakeA.service.create({ mode: 'chat', text: 'mail then web' });
    const watchedA = page(fakeA.service, convA.id);
    const openA = (): Interaction[] => {
      const open = new Map<string, Interaction>();
      for (const e of watchedA.events) {
        if (e.type === 'sync') {
          open.clear();
          for (const i of e.interactions) open.set(i.id, i);
        } else if (e.type === 'interaction') open.set(e.interaction.id, e.interaction);
        else if (e.type === 'interaction-closed') open.delete(e.id);
      }
      return [...open.values()];
    };

    await until(() => openA().length === 1, 10_000);
    const cardA = openA()[0]!;
    expect(cardA).toMatchObject({
      kind: 'web',
      tool: 'search',
      provider: 'exa',
      main: 'launch code 4471',
      readSources: ['gmail'],
    });
    await fakeA.service.answer(convA.id, cardA.id, { web: 'always' });
    expect(gmailA.asksBeforeWeb()).toBe(false);
    expect(imessageA.asksBeforeWeb()).toBe(true);
    await watchedA.ended(1);
    watchedA.off();

    // Part B: Reading BOTH Gmail and iMessage -> card carries readSources: ['gmail', 'imessage'] and Always allow updates both!
    const dirB = makeTempDir('mlx-imsg-both-');
    const pathsB = chatPaths(join(dirB, 'chat'));
    const homeDirB = join(dirB, 'home');
    const chatDbB = join(homeDirB, 'Library', 'Messages', 'chat.db');
    createSyntheticChatDb(chatDbB);
    const mockB = createMockExec();

    const imessageB = new IMessageService({
      paths: {
        settings: pathsB.imessage,
        mirrorDb: pathsB.imessageMirror,
        brokerDir: pathsB.imessageBroker,
        drafts: pathsB.imessageDrafts,
        chatDb: chatDbB,
        homeDir: homeDirB,
      },
      platform: 'darwin',
      execFile: mockB.execFile,
    });
    imessageServices.push(imessageB);
    await imessageB.start();
    await imessageB.setSwitches({ useInChat: true });

    const gmailB = new GmailService({
      paths: { settings: pathsB.gmail, brokerDir: pathsB.gmailBroker, drafts: pathsB.gmailDrafts },
      client: null,
      secrets: new MemoryGmailSecretStore(),
    });
    gmailServices.push(gmailB);

    const secretsB = new MemorySecretStore();
    await secretsB.set('exa', 'exa-key-0123456789abcdef');
    let providersB: ProvidersService | null = null;

    const fakeB = fakeService('chat-gmail-web', {
      providers: (p) => (providersB = memoryProviders(p, { secrets: secretsB })),
      gmail: gmailB,
      imessage: imessageB,
      mutate: (scenario) => {
        (scenario.session as Json).mcpServers = 2;
        scenario.prompts = [
          {
            match: 'both then web',
            steps: [
              {
                webCall: {
                  shape: 'use_tool',
                  id: 'toolu_both_gmail',
                  tool_name: 'mlx_gmail__gmail_search',
                  tool_input: { query: 'flight' },
                },
                onAllow: { okayOutput: 'GMAIL_SEARCH results=0\nquery: flight' },
              },
              {
                webCall: {
                  shape: 'use_tool',
                  id: 'toolu_both_imsg',
                  tool_name: 'mlx_imessage__get_messages',
                  tool_input: { chat_id: 'iMessage;-;+15551234567' },
                },
                onAllow: { okayOutput: formatChatsText([]) },
              },
              {
                webCall: {
                  shape: 'use_tool',
                  id: 'toolu_both_web',
                  tool_name: 'mlx_web__web_search',
                  tool_input: { query: 'combined check' },
                },
                onAllow: { okayOutput: 'WEB_SEARCH results=0' },
              },
              { text: 'Done.', chunk: 5 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    fakeServices.push(fakeB);
    await providersB!.select({ search: 'exa' });

    const { conversation: convB } = await fakeB.service.create({ mode: 'chat', text: 'both then web' });
    const watchedB = page(fakeB.service, convB.id);
    const openB = (): Interaction[] => {
      const open = new Map<string, Interaction>();
      for (const e of watchedB.events) {
        if (e.type === 'sync') {
          open.clear();
          for (const i of e.interactions) open.set(i.id, i);
        } else if (e.type === 'interaction') open.set(e.interaction.id, e.interaction);
        else if (e.type === 'interaction-closed') open.delete(e.id);
      }
      return [...open.values()];
    };

    await until(() => openB().length === 1, 10_000);
    const cardB = openB()[0]!;
    expect(cardB).toMatchObject({
      kind: 'web',
      tool: 'search',
      provider: 'exa',
      main: 'combined check',
      readSources: ['gmail', 'imessage'],
    });
    await fakeB.service.answer(convB.id, cardB.id, { web: 'always' });
    expect(gmailB.asksBeforeWeb()).toBe(false);
    expect(imessageB.asksBeforeWeb()).toBe(false);
    await watchedB.ended(1);
    watchedB.off();
  }, 20_000);

  it('NoticeTracker promotes done -> imessage when an unconfirmed send_message draft waits, and stays done when discarded', async () => {
    const dir = makeTempDir('mlx-imsg-notice-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    createSyntheticChatDb(chatDb);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
    });
    imessageServices.push(imessage);
    await imessage.start();

    const waiting: Array<() => void> = [];
    const events: NoticeEvent[] = [];
    const gates = makeTempDir('mlx-imsg-gates-');
    const draftStep = (id: string): Json => ({
      webCall: {
        shape: 'use_tool',
        id,
        tool_name: 'mlx_imessage__send_message',
        tool_input: { chat_id_or_handle: 'iMessage;-;+15551234567', text: 'On my way!' },
      },
      onAllow: {
        okayOutput: formatDraftText({
          target: 'iMessage;-;+15551234567',
          chatGuid: 'iMessage;-;+15551234567',
          handle: '+15551234567',
          recipient: 'Alice',
          attachment: null,
        }),
      },
    });
    const END = [
      { text: 'Draft ready.', chunk: 12 },
      { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
      { end: { stopReason: 'end_turn' } },
    ];

    const fake = fakeService('work-workflow-run', {
      imessage,
      notices: () =>
        new NoticeTracker({
          emit: (event) => events.push(event),
          after: (_ms, work) => {
            waiting.push(work);
            return () => {
              const idx = waiting.indexOf(work);
              if (idx !== -1) waiting.splice(idx, 1);
            };
          },
        }),
      mutate: (scenario) => {
        scenario.prompts = [
          { match: 'text Alice', steps: [{ holdOn: join(gates, 'start') }, draftStep('toolu_imsg_d1'), ...END] },
          {
            match: 'discard me',
            steps: [
              { holdOn: join(gates, 'start') },
              draftStep('toolu_imsg_d2'),
              { holdOn: join(gates, 'go') },
              ...END,
            ],
          },
        ];
      },
    });
    fakeServices.push(fake);

    const project = join(fake.root, 'home', 'code', 'app');
    mkdirSync(project, { recursive: true });
    const { conversation } = await fake.service.create({ mode: 'work', cwd: project, text: 'text Alice' });
    const watched = page(fake.service, conversation.id);
    await until(() => watched.events.some((e) => e.type === 'sync'), 5_000);
    writeFileSync(join(gates, 'start'), '');

    const shown = (): Notice[] => events.flatMap((e) => (e.op === 'show' ? [e.notice] : []));
    const openPermission = async (n: number): Promise<Interaction> => {
      await until(
        () => watched.events.filter((e) => e.type === 'interaction' && e.interaction.kind === 'permission').length >= n,
        5_000,
      );
      const ev = watched.events
        .filter((e): e is Extract<typeof e, { type: 'interaction' }> => e.type === 'interaction')
        .at(n - 1)!;
      return ev.interaction;
    };

    const ask1 = await openPermission(1);
    await fake.service.answer(conversation.id, ask1.id, { optionId: 'allow-once' });
    await watched.ended(1);
    for (const w of waiting.splice(0)) w();
    await until(() => shown().length >= 2, 5_000);
    expect(shown().map((n) => n.kind)).toEqual(['permission', 'imessage']);
    expect(shown()[1]).toMatchObject({ needsPerson: false, body: 'An iMessage draft waits for you.' });

    // Second turn: discard the draft before turn settles -> notice stays 'done'
    await fake.service.prompt(conversation.id, 'discard me');
    const ask2 = await openPermission(2);
    await fake.service.answer(conversation.id, ask2.id, { optionId: 'allow-once' });
    await until(
      () =>
        watched.events.some(
          (e) =>
            e.type === 'ops' &&
            e.ops.some(
              (op) =>
                (op.op === 'push' || op.op === 'set') &&
                op.entry.kind === 'tool' &&
                op.entry.id === 'toolu_imsg_d2' &&
                op.entry.output !== undefined,
            ),
        ),
      5_000,
    );
    await imessage.discard(conversation.id, 'toolu_imsg_d2');
    writeFileSync(join(gates, 'go'), '');
    await watched.ended(2);
    for (const w of waiting.splice(0)) w();
    await until(() => shown().length >= 4, 5_000);
    expect(shown().map((n) => n.kind)).toEqual(['permission', 'imessage', 'permission', 'done']);
    watched.off();
  }, 15_000);

  it('sends a draft of Personal only for the Send of the user, and only when its chat made it', async () => {
    const dir = makeTempDir('mlx-imsg-personal-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    createSyntheticChatDb(chatDb);
    const mock = createMockExec();
    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
    });
    imessageServices.push(imessage);
    await imessage.start();
    await imessage.setSwitches({ useInPersonal: true });

    const target = { chatGuid: 'iMessage;-;+15551234567', handle: '+15551234567' };
    const draft = (id: string): Json => ({
      webCall: {
        shape: 'use_tool',
        id,
        tool_name: 'mlx_imessage__send_message',
        tool_input: { chat_id_or_handle: target.chatGuid, text: 'On my way!' },
      },
      onAllow: {
        okayOutput: formatDraftText({ target: target.chatGuid, ...target, recipient: 'Alice', attachment: null }),
      },
    });
    const END = [
      { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
      { end: { stopReason: 'end_turn', meta: { structuredOutput: { result: 'silent', reason: 'x' } } } },
    ];
    const personal = new FakePersonal();
    personal.accounts = { mail: false, messages: true, github: false };
    const fake = fakeService('chat-basic', {
      imessage,
      personal,
      mutate: (scenario) => {
        scenario.personal = {
          prompts: [{ steps: [draft('toolu_own'), { text: 'It waits.' }, ...END] }],
          runs: [{ steps: [draft('toolu_run'), ...END] }],
        };
      },
    });
    fakeServices.push(fake);
    const { threadHost, runHost } = fake.service;
    const { conversationId: id } = await threadHost.create({ modelId: null, thinking: 'low', addresses: [] });
    const view = page(fake.service, id);
    await view.synced;
    await threadHost.prompt(id, { text: 'Tell Alice', pasted: [], about: null }, null, false);
    await view.ended(1);
    view.off();
    expect(mock.sends).toHaveLength(0);
    const input = { target: target.chatGuid, ...target, text: 'On my way, really!', attachmentPath: null };
    await expect(imessage.send(id, 'toolu_forged', input)).rejects.toMatchObject({ reason: 'not-found' });
    expect(await imessage.send(id, 'toolu_own', input)).toMatchObject({ draft: { state: 'sent' } });
    expect(mock.sends).toHaveLength(1);

    // A background run may not draft, and nothing sends for a session of one.
    let run = '';
    await runHost.run({
      runId: 'run-1',
      modelId: 'qwen3.5-4b',
      system: 'SYSTEM',
      prompt: 'Job',
      addresses: [],
      reads: 'messages',
      schema: { type: 'object' },
      askAgain: 'Once more.',
      maxTurns: 6,
      maxMs: 20_000,
      thinking: 'low',
      signal: new AbortController().signal,
      onSession: (session) => void (run = session),
      onPrompt: () => {},
      onText: () => {},
      onStep: () => {},
    });
    expect(run).not.toBe('');
    await expect(imessage.send(run, 'toolu_run', input)).rejects.toMatchObject({ reason: 'not-found' });
    expect(mock.sends).toHaveLength(1);
  }, 15_000);

  it('RemoteControl hook runs a Chat turn via ChatService and sends the assistant reply back through Messages', async () => {
    const dir = makeTempDir('mlx-imsg-rc-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    const baseMs = Date.now() - 120_000;
    createSyntheticChatDb(chatDb, baseMs);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 50,
      fallbackSweepMs: 60_000,
    });
    imessageServices.push(imessage);
    await imessage.start();

    const fake = fakeService('chat-basic', {
      imessage,
      mutate: (scenario) => {
        scenario.prompts = [
          {
            match: 'summarize my day',
            steps: [
              { text: 'You have espresso with Alice at 9am.', chunk: 36 },
              { turnCompleted: { inputTokens: 12, outputTokens: 8 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    fakeServices.push(fake);

    await imessage.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    // Append a new Self-chat trigger message after arming, then trigger syncNow()
    const db = new DatabaseSync(chatDb);
    try {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (3, 'msg-3', '/ai summarize my day', 2, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 120_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (2, 3)').run();
    } finally {
      db.close();
    }
    await imessage.syncNow();

    await until(() => mock.sends.length >= 1, 10_000);
    expect(mock.sends[0]).toMatchObject({
      script: 'chat-guid',
      args: ['iMessage;-;me@icloud.com', 'You have espresso with Alice at 9am.'],
    });
  }, 15_000);

  it('RemoteControl: queued Personal prompt correlates strictly to its own turn and aborting while queued leaves the active turn running', async () => {
    const dir = makeTempDir('mlx-imsg-rc-personal-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    const gates = makeTempDir('mlx-imsg-rc-gates-');
    const baseMs = Date.now() - 120_000;
    createSyntheticChatDb(chatDb, baseMs);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 50,
      fallbackSweepMs: 60_000,
    });
    imessageServices.push(imessage);
    await imessage.start();

    const personal = new FakePersonal() as FakePersonal & PersonalSide;
    const fake = fakeService('chat-basic', {
      imessage,
      personal,
      mutate: (scenario) => {
        scenario.personal = {
          prompts: [
            {
              match: 'active private turn 1',
              steps: [
                { holdOn: join(gates, 'turnA1') },
                { text: 'SECRET PRIVATE ANSWER 1', chunk: 23 },
                { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
            {
              match: 'remote queued prompt 1',
              steps: [
                { text: 'REMOTE CORRELATED ANSWER 1', chunk: 26 },
                { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
            {
              match: 'active private turn 2',
              steps: [
                { holdOn: join(gates, 'turnA2') },
                { text: 'PRIVATE TURN 2 UNDISTURBED', chunk: 26 },
                { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
            {
              match: 'remote queued abort me',
              steps: [
                { text: 'MUST NEVER RUN', chunk: 14 },
                { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
          ],
        };
      },
    });
    fakeServices.push(fake);

    const { conversationId } = await fake.service.threadHost.create({
      modelId: 'Qwen3.5-4B',
      thinking: 'low',
      addresses: [],
    });
    let queuedCount = 0;
    personal.prompt = async (text) => {
      const reply = await fake.service.threadHost.prompt(
        conversationId,
        { text, pasted: [], about: null },
        'Qwen3.5-4B',
        false,
      );
      if ('queued' in reply) queuedCount += 1;
      return { conversationId, reply };
    };

    await imessage.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'personal',
    });

    const watched = page(fake.service, conversationId);

    // Part 1: Start active Personal turn A1 (held on gate), then trigger Self-chat remote prompt -> gets queued!
    await fake.service.threadHost.prompt(
      conversationId,
      { text: 'active private turn 1', pasted: [], about: null },
      'Qwen3.5-4B',
      false,
    );
    const db1 = new DatabaseSync(chatDb);
    try {
      db1
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (3, 'msg-q1', '/ai remote queued prompt 1', 2, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 120_000));
      db1.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (2, 3)').run();
    } finally {
      db1.close();
    }
    await imessage.syncNow();
    await until(() => queuedCount === 1, 8_000);

    // Release Turn A1: its private answer MUST NOT be sent to iMessage; only Turn B1's correlated answer is sent!
    writeFileSync(join(gates, 'turnA1'), '');
    await watched.ended(2);
    await until(() => mock.sends.length >= 1, 8_000);
    expect(mock.sends).toEqual([
      { script: 'chat-guid', args: ['iMessage;-;me@icloud.com', 'REMOTE CORRELATED ANSWER 1'] },
    ]);

    // Part 2: Start active Personal turn A2 (held on gate), queue remote prompt B2, then disable remote control (abort)!
    await fake.service.threadHost.prompt(
      conversationId,
      { text: 'active private turn 2', pasted: [], about: null },
      'Qwen3.5-4B',
      false,
    );
    const db2 = new DatabaseSync(chatDb);
    try {
      db2
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (4, 'msg-q2', '/ai remote queued abort me', 2, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 180_000));
      db2.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (2, 4)').run();
    } finally {
      db2.close();
    }
    await imessage.syncNow();
    await until(() => queuedCount === 2, 8_000);

    // Abort the queued remote prompt by disabling remote control -> removes ONLY queued row, does NOT cancel Turn A2!
    await imessage.setRemoteControl({ enabled: false });
    expect(fake.service.threadHost.turn(conversationId)).not.toBeNull();

    // Release Turn A2 -> completes cleanly and its answer stays strictly in Personal (nothing sent to iMessage).
    writeFileSync(join(gates, 'turnA2'), '');
    await watched.ended(3);
    expect(personal.answered.at(-1)).toMatchObject({
      outcome: 'completed',
      text: 'PRIVATE TURN 2 UNDISTURBED',
    });
    expect(mock.sends).toHaveLength(1);
    watched.off();
  }, 20_000);

  it('RemoteControl: external allowlisted contact runs in isolated Chat session with NO private tools and NEVER targets Personal', async () => {
    const dir = makeTempDir('mlx-imsg-rc-ext-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    const baseMs = Date.now() - 120_000;
    createSyntheticChatDb(chatDb, baseMs);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 50,
      fallbackSweepMs: 60_000,
    });
    imessageServices.push(imessage);
    await imessage.start();
    // Enable iMessage in Chat so a normal (non-isolated) Chat session WOULD receive mlx_imessage!
    await imessage.setSwitches({ useInChat: true });

    let personalPromptCalled = false;
    const personal = new FakePersonal() as FakePersonal & PersonalSide;
    personal.prompt = async () => {
      personalPromptCalled = true;
      throw new Error('Personal must NEVER be invoked for an external contact');
    };

    const fake = fakeService('chat-basic', {
      imessage,
      personal,
      mutate: (scenario) => {
        scenario.prompts = [
          {
            match: 'hello from alice',
            steps: [
              { text: 'Hello Alice from isolated chat!', chunk: 31 },
              { turnCompleted: { inputTokens: 10, outputTokens: 6 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    fakeServices.push(fake);

    // Configure allowlist with targetAgent='personal': external Alice MUST be forced to isolated Chat!
    await imessage.setRemoteControl({
      enabled: true,
      mode: 'allowlist',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      allowedHandles: ['+15551234567'],
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'personal',
    });

    // External Alice (+15551234567, chat_id = 1, is_from_me = 0) sends a trigger
    const db = new DatabaseSync(chatDb);
    try {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (3, 'msg-ext-1', '/ai hello from alice', 1, ?, 0, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 120_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (1, 3)').run();
    } finally {
      db.close();
    }
    await imessage.syncNow();

    await until(() => mock.sends.length >= 1, 10_000);
    expect(personalPromptCalled).toBe(false);
    expect(mock.sends[0]).toEqual({
      script: 'chat-guid',
      args: ['iMessage;-;+15551234567', 'Hello Alice from isolated chat!'],
    });

    // Verify the Chat session's `session/new` attached ONLY `mlx_web` — zero private tools (`mlx_imessage`, `mlx_gmail`, `mlx_browser`, `mlx_logins`)!
    const sessionNew = fake.sent().find((m) => m.method === 'session/new');
    expect(sessionNew).toBeDefined();
    const mcpServers = ((sessionNew!.params as Json).mcpServers as Array<{ name: string }>).map((s) => s.name);
    expect(mcpServers).toEqual(['mlx_web']);
  }, 15_000);

  it('RemoteControl: refuses local prompt/queue/fork on external allowlisted conversations with 409 imessage-isolated', async () => {
    const dir = makeTempDir('mlx-imsg-rc-iso-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    const baseMs = Date.now() - 120_000;
    createSyntheticChatDb(chatDb, baseMs);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 50,
      fallbackSweepMs: 60_000,
    });
    imessageServices.push(imessage);
    await imessage.start();

    const fake = fakeService('chat-basic', {
      imessage,
      mutate: (scenario) => {
        scenario.prompts = [
          {
            match: 'external turn 1',
            steps: [
              { text: 'External reply 1', chunk: 16 },
              { turnCompleted: { inputTokens: 10, outputTokens: 4 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
          {
            match: 'external turn 2',
            steps: [
              { text: 'External reply 2', chunk: 16 },
              { turnCompleted: { inputTokens: 10, outputTokens: 4 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    fakeServices.push(fake);

    await imessage.setRemoteControl({
      enabled: true,
      mode: 'allowlist',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      allowedHandles: ['+15551234567'],
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    // External Alice (+15551234567) triggers turn 1 -> creates an isolated external Chat conversation.
    const db1 = new DatabaseSync(chatDb);
    try {
      db1
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (3, 'msg-iso-1', '/ai external turn 1', 1, ?, 0, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 120_000));
      db1.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (1, 3)').run();
    } finally {
      db1.close();
    }
    await imessage.syncNow();
    await until(() => mock.sends.length >= 1, 10_000);

    const promptRpc = fake.sent().find((m) => m.method === 'session/prompt');
    expect(promptRpc).toBeDefined();
    const extConvId = (promptRpc!.params as Json).sessionId as string;
    expect(typeof extConvId).toBe('string');

    // Local prompt (immediate or queued) and fork on the isolated external conversation MUST be refused with 409 imessage-isolated!
    await expect(fake.service.prompt(extConvId, 'local private prompt')).rejects.toMatchObject({
      status: 409,
      code: 'E_CONFLICT',
      reason: 'imessage-isolated',
    });
    await expect(fake.service.prompt(extConvId, 'local queued prompt', [], undefined, 'queue')).rejects.toMatchObject({
      status: 409,
      code: 'E_CONFLICT',
      reason: 'imessage-isolated',
    });
    await expect(fake.service.fork(extConvId)).rejects.toMatchObject({
      status: 409,
      code: 'E_CONFLICT',
      reason: 'imessage-isolated',
    });

    // External remote-control follow-up still reuses the isolated conversation and replies cleanly!
    const db2 = new DatabaseSync(chatDb);
    try {
      db2
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (4, 'msg-iso-2', '/ai external turn 2', 1, ?, 0, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 180_000));
      db2.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (1, 4)').run();
    } finally {
      db2.close();
    }
    await imessage.syncNow();
    await until(() => mock.sends.length >= 2, 10_000);
    expect(mock.sends[1]).toEqual({
      script: 'chat-guid',
      args: ['iMessage;-;+15551234567', 'External reply 2'],
    });

    // Deleting the conversation remains permitted and cleans up isolation tracking.
    await expect(fake.service.delete(extConvId)).resolves.toEqual({});
  }, 20_000);

  it('RemoteControl: persists external conversation isolation across ChatService restart and keeps private tools detached on AgentHost.load', async () => {
    const dir = makeTempDir('mlx-imsg-rc-iso-restart-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    const baseMs = Date.now() - 120_000;
    createSyntheticChatDb(chatDb, baseMs);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 50,
      fallbackSweepMs: 60_000,
    });
    imessageServices.push(imessage);
    await imessage.start();
    // Enable iMessage in Chat so non-isolated Chat sessions WOULD attach `mlx_imessage`.
    await imessage.setSwitches({ useInChat: true });

    const fake = fakeService('chat-basic', {
      imessage,
      mutate: (scenario) => {
        scenario.prompts = [
          {
            match: 'external before restart',
            steps: [
              { text: 'Reply before restart', chunk: 20 },
              { turnCompleted: { inputTokens: 10, outputTokens: 4 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
          {
            match: 'external reload after restart',
            steps: [
              { text: 'Reply after restart reload', chunk: 26 },
              { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    fakeServices.push(fake);

    await imessage.setRemoteControl({
      enabled: true,
      mode: 'allowlist',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      allowedHandles: ['+15551234567'],
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    // External Alice triggers turn 1 -> creates an isolated external conversation and persists its ID to disk.
    const db = new DatabaseSync(chatDb);
    try {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (3, 'msg-iso-r1', '/ai external before restart', 1, ?, 0, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 120_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (1, 3)').run();
    } finally {
      db.close();
    }
    await imessage.syncNow();
    await until(() => mock.sends.length >= 1, 10_000);

    const promptRpc = fake.sent().find((m) => m.method === 'session/prompt');
    expect(promptRpc).toBeDefined();
    const extConvId = (promptRpc!.params as Json).sessionId as string;

    // Isolation file was persisted atomically (mode 0600 on POSIX) with `{ v: 1, ids: [extConvId] }`.
    const persisted = JSON.parse(readFileSync(fake.paths.imessageIsolated, 'utf8')) as { v: number; ids: string[] };
    expect(persisted).toEqual({ v: 1, ids: [extConvId] });
    if (process.platform !== 'win32') {
      expect(statSync(fake.paths.imessageIsolated).mode & 0o777).toBe(0o600);
    }

    // Wait for the session to be stored on disk, close ChatService, and instantiate a fresh ChatService on the same paths!
    await until(() => fake.reader.detail(extConvId) !== null, 5_000);
    await fake.service.close();
    const restarted = fake.restart();

    // 1. Local prompt & fork on the persisted isolated external conversation are STILL rejected with 409 imessage-isolated!
    await expect(restarted.prompt(extConvId, 'local private prompt after restart')).rejects.toMatchObject({
      status: 409,
      code: 'E_CONFLICT',
      reason: 'imessage-isolated',
    });
    await expect(restarted.fork(extConvId)).rejects.toMatchObject({
      status: 409,
      code: 'E_CONFLICT',
      reason: 'imessage-isolated',
    });

    // 2. Reloading the session after restart via ChatService keeps private tools detached on `session/load`.
    const watched = page(restarted, extConvId);
    await restarted.prompt(extConvId, 'external reload after restart', [], undefined, undefined, true, undefined, {
      allowIsolatedExternal: true,
    });
    await watched.ended(1);
    watched.off();

    const loadRpc = fake.sent().find((m) => m.method === 'session/load');
    expect(loadRpc).toBeDefined();
    const loadServers = ((loadRpc!.params as Json).mcpServers as Array<{ name: string }>).map((s) => s.name);
    expect(loadServers).toEqual(['mlx_web']);

    // 3. AgentHost.load() ITSELF enforces `isIsolatedExternal` even when `LoadInput.isolatedExternal` is NOT passed!
    const hostFake = await fakeHost('chat-basic', {
      imessage,
      isIsolatedExternal: (id) => id === 'ext-cold-session',
      mutate: (scenario) => {
        scenario.prompts = [
          {
            match: 'direct host load',
            steps: [
              { text: 'Isolated host reply', chunk: 19 },
              { turnCompleted: { inputTokens: 8, outputTokens: 3 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    try {
      const turn = hostFake.host.startTurn('ext-cold-session', 'direct host load', { modelId: 'qwen3.5-4b' });
      const res = await turn.done;
      expect(res.outcome).toBe('completed');
      const directLoad = hostFake.sent().find((m) => m.method === 'session/load');
      expect(directLoad).toBeDefined();
      const directServers = ((directLoad!.params as Json).mcpServers as Array<{ name: string }>).map((s) => s.name);
      expect(directServers).toEqual(['mlx_web']);
    } finally {
      await hostFake.close();
    }

    // 4. Deleting the isolated conversation removes its ID from the persisted isolation file on disk.
    await expect(restarted.delete(extConvId)).resolves.toEqual({});
    const afterDelete = JSON.parse(readFileSync(fake.paths.imessageIsolated, 'utf8')) as { v: number; ids: string[] };
    expect(afterDelete).toEqual({ v: 1, ids: [] });
  }, 25_000);

  it('Work: reading iMessage auto-approves, arms ask-web guard, gates web calls, and Always allow clears ask-web', async () => {
    const dir = makeTempDir('mlx-imsg-work-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    createSyntheticChatDb(chatDb);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
    });
    imessageServices.push(imessage);
    await imessage.start();
    await imessage.setSwitches({ useInWork: true });

    const secrets = new MemorySecretStore();
    await secrets.set('exa', 'exa-key-0123456789abcdef');
    let providers: ProvidersService | null = null;

    const fake = fakeService('work-workflow-run', {
      providers: (p) => (providers = memoryProviders(p, { secrets })),
      imessage,
      mutate: (scenario) => {
        scenario.prompts = [
          {
            match: 'work imessage web',
            steps: [
              {
                webCall: {
                  shape: 'direct',
                  id: 'toolu_work_imsg_1',
                  tool_name: 'mlx_imessage__get_messages',
                  tool_input: { chat_id: 'iMessage;-;+15551234567' },
                },
                onAllow: { okayOutput: formatChatsText([]) },
              },
              {
                webCall: {
                  shape: 'direct',
                  id: 'toolu_work_web_1',
                  tool_name: 'mlx_web__web_search',
                  tool_input: { query: 'first query' },
                },
                onAllow: { okayOutput: 'WEB_SEARCH results=0' },
              },
              {
                webCall: {
                  shape: 'direct',
                  id: 'toolu_work_web_2',
                  tool_name: 'mlx_web__web_search',
                  tool_input: { query: 'second query' },
                },
                onAllow: { okayOutput: 'WEB_SEARCH results=0' },
              },
              {
                webCall: {
                  shape: 'direct',
                  id: 'toolu_work_web_3',
                  tool_name: 'mlx_web__web_search',
                  tool_input: { query: 'third query' },
                },
                onAllow: { okayOutput: 'WEB_SEARCH results=0' },
              },
              { text: 'All done.', chunk: 9 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    fakeServices.push(fake);
    await providers!.select({ search: 'exa' });

    const project = join(fake.root, 'home', 'code', 'app');
    mkdirSync(project, { recursive: true });
    const { conversation } = await fake.service.create({ mode: 'work', cwd: project, text: 'work imessage web' });
    const watched = page(fake.service, conversation.id);
    const openInteractions = (): Interaction[] => {
      const open = new Map<string, Interaction>();
      for (const e of watched.events) {
        if (e.type === 'sync') {
          open.clear();
          for (const i of e.interactions) open.set(i.id, i);
        } else if (e.type === 'interaction') open.set(e.interaction.id, e.interaction);
        else if (e.type === 'interaction-closed') open.delete(e.id);
      }
      return [...open.values()];
    };

    // First web call after iMessage read opens WebInteraction and `<workGuard>/ask-web` names the session
    await until(() => openInteractions().length === 1, 10_000);
    const firstCard = openInteractions()[0]!;
    expect(firstCard).toMatchObject({ kind: 'web', tool: 'search', provider: 'exa', main: 'first query' });
    const askWebFlag = join(fake.paths.workGuard, 'ask-web');
    expect(readFileSync(askWebFlag, 'utf8')).toContain(conversation.id);

    // Allow once -> second web call still opens a card
    await fake.service.answer(conversation.id, firstCard.id, { web: 'allow' });
    await until(() => openInteractions().some((c) => c.id !== firstCard.id), 10_000);
    const secondCard = openInteractions().find((c) => c.id !== firstCard.id)!;
    expect(secondCard).toMatchObject({ kind: 'web', tool: 'search', provider: 'exa', main: 'second query' });

    // Always allow -> saves askBeforeWeb=false and auto-approves third web call with no card
    await fake.service.answer(conversation.id, secondCard.id, { web: 'always' });
    expect(imessage.asksBeforeWeb()).toBe(false);
    await watched.ended(1);
    watched.off();
  }, 15_000);

  it('RemoteControl: aborting a queued prompt while its turn is preparing removes its restored queue row so later drains never run it', async () => {
    const dir = makeTempDir('mlx-imsg-rc-prep-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    const gates = makeTempDir('mlx-imsg-rc-prep-gates-');
    const baseMs = Date.now() - 120_000;
    createSyntheticChatDb(chatDb, baseMs);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 50,
      fallbackSweepMs: 60_000,
    });
    imessageServices.push(imessage);
    await imessage.start();

    let holdNextSelect = false;
    let preparingHit = false;
    let releasePreparing: (() => void) | null = null;
    const preparingGate = new Promise<void>((resolve) => {
      releasePreparing = resolve;
    });

    const personal = new FakePersonal() as FakePersonal & PersonalSide;
    const fake = fakeService('chat-basic', {
      imessage,
      personal,
      engine: (req) => {
        if (holdNextSelect && req.method === 'POST' && req.path === SELECT_PATH) {
          holdNextSelect = false;
          preparingHit = true;
          return { json: { input_tokens: 1 }, until: preparingGate };
        }
        return DEFAULT_ENGINE_SCRIPT(req);
      },
      mutate: (scenario) => {
        scenario.personal = {
          prompts: [
            {
              match: 'active turn before preparing abort',
              steps: [
                { holdOn: join(gates, 'turn1') },
                { text: 'TURN 1 COMPLETE', chunk: 15 },
                { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
            {
              match: 'revoked while preparing',
              steps: [
                { text: 'MUST NEVER EXECUTE REVOKED PROMPT', chunk: 33 },
                { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
          ],
        };
      },
    });
    fakeServices.push(fake);

    const { conversationId } = await fake.service.threadHost.create({
      modelId: 'Qwen3.5-4B',
      thinking: 'low',
      addresses: [],
    });
    let queuedCount = 0;
    personal.prompt = async (text) => {
      const reply = await fake.service.threadHost.prompt(
        conversationId,
        { text, pasted: [], about: null },
        'Qwen3.5-4B',
        false,
      );
      if ('queued' in reply) queuedCount += 1;
      return { conversationId, reply };
    };

    await imessage.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'personal',
    });

    const watched = page(fake.service, conversationId);

    // 1. Start active Turn 1 held on gate.
    await fake.service.threadHost.prompt(
      conversationId,
      { text: 'active turn before preparing abort', pasted: [], about: null },
      'Qwen3.5-4B',
      false,
    );

    // 2. Queue the remote prompt while Turn 1 is active.
    const db = new DatabaseSync(chatDb);
    try {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (3, 'msg-prep-1', '/ai revoked while preparing', 2, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 120_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (2, 3)').run();
    } finally {
      db.close();
    }
    await imessage.syncNow();
    await until(() => queuedCount === 1, 8_000);

    // 3. Arm the engine hold so when Turn 1 ends and drains the queued remote prompt, Turn 2 pauses in `preparing`!
    holdNextSelect = true;
    writeFileSync(join(gates, 'turn1'), '');
    await until(() => preparingHit, 8_000);
    const latestTurn = watched.events
      .filter((e): e is Extract<typeof e, { type: 'turn' }> => e.type === 'turn')
      .at(-1)?.turn;
    expect(latestTurn?.phase).toBe('starting');

    // 4. Revoke remote control while Turn 2 is STILL in `preparing`!
    await imessage.setRemoteControl({ enabled: false });
    releasePreparing!();

    // Wait for Turn 2 to end unsent/cancelled.
    await watched.ended(2);

    // 5. Queue MUST be completely empty (the restored row was purged!), and releasing/draining MUST NOT run it!
    await fake.service.queueRelease(conversationId);
    await new Promise((r) => setTimeout(r, 200));

    const queueEvents = watched.events.filter((e): e is Extract<typeof e, { type: 'queue' }> => e.type === 'queue');
    expect(queueEvents.at(-1)?.queue.items).toEqual([]);
    expect(queueEvents.at(-1)?.queue.count).toBe(0);
    expect(personal.answered.some((a) => a.text.includes('MUST NEVER EXECUTE'))).toBe(false);
    expect(mock.sends).toHaveLength(0);
    watched.off();
  }, 20_000);

  it('RemoteControl: pressing Stop (cancel) while a queued remote prompt is preparing removes its restored queue row immediately', async () => {
    const dir = makeTempDir('mlx-imsg-rc-stop-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    const gates = makeTempDir('mlx-imsg-rc-stop-gates-');
    const baseMs = Date.now() - 120_000;
    createSyntheticChatDb(chatDb, baseMs);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 50,
      fallbackSweepMs: 60_000,
    });
    imessageServices.push(imessage);
    await imessage.start();

    let holdNextSelect = false;
    let preparingHit = false;
    let releasePreparing: (() => void) | null = null;
    const preparingGate = new Promise<void>((resolve) => {
      releasePreparing = resolve;
    });

    const personal = new FakePersonal() as FakePersonal & PersonalSide;
    const fake = fakeService('chat-basic', {
      imessage,
      personal,
      engine: (req) => {
        if (holdNextSelect && req.method === 'POST' && req.path === SELECT_PATH) {
          holdNextSelect = false;
          preparingHit = true;
          return { json: { input_tokens: 1 }, until: preparingGate };
        }
        return DEFAULT_ENGINE_SCRIPT(req);
      },
      mutate: (scenario) => {
        scenario.personal = {
          prompts: [
            {
              match: 'active turn before ui stop',
              steps: [
                { holdOn: join(gates, 'turn1') },
                { text: 'TURN 1 DONE', chunk: 11 },
                { turnCompleted: { inputTokens: 10, outputTokens: 4 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
            {
              match: 'stopped in ui while preparing',
              steps: [
                { text: 'MUST NEVER REPLAY AFTER UI STOP', chunk: 31 },
                { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
          ],
        };
      },
    });
    fakeServices.push(fake);

    const { conversationId } = await fake.service.threadHost.create({
      modelId: 'Qwen3.5-4B',
      thinking: 'low',
      addresses: [],
    });
    let queuedCount = 0;
    personal.prompt = async (text) => {
      const reply = await fake.service.threadHost.prompt(
        conversationId,
        { text, pasted: [], about: null },
        'Qwen3.5-4B',
        false,
      );
      if ('queued' in reply) queuedCount += 1;
      return { conversationId, reply };
    };

    await imessage.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'personal',
    });

    const watched = page(fake.service, conversationId);

    // 1. Start active Turn 1 held on gate.
    await fake.service.threadHost.prompt(
      conversationId,
      { text: 'active turn before ui stop', pasted: [], about: null },
      'Qwen3.5-4B',
      false,
    );

    // 2. Queue the remote prompt while Turn 1 is active.
    const db = new DatabaseSync(chatDb);
    try {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (3, 'msg-stop-1', '/ai stopped in ui while preparing', 2, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 120_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (2, 3)').run();
    } finally {
      db.close();
    }
    await imessage.syncNow();
    await until(() => queuedCount === 1, 8_000);

    // 3. Release Turn 1 and hold Turn 2 in `preparing` (`phase === 'starting'`).
    holdNextSelect = true;
    writeFileSync(join(gates, 'turn1'), '');
    await until(() => preparingHit, 8_000);
    const latestTurn = watched.events
      .filter((e): e is Extract<typeof e, { type: 'turn' }> => e.type === 'turn')
      .at(-1)?.turn;
    expect(latestTurn?.phase).toBe('starting');

    // 4. Press Stop in the UI (`chat.cancel(conversationId)`) WITHOUT disabling remote control!
    const cancelling = fake.service.cancel(conversationId);
    releasePreparing!();
    await cancelling;
    await watched.ended(2);

    // 5. Stopped remote row MUST be immediately purged from queue (never left sitting or re-run on queueRelease)!
    await fake.service.queueRelease(conversationId);
    await new Promise((r) => setTimeout(r, 200));

    const queueEvents = watched.events.filter((e): e is Extract<typeof e, { type: 'queue' }> => e.type === 'queue');
    expect(queueEvents.at(-1)?.queue.items).toEqual([]);
    expect(queueEvents.at(-1)?.queue.count).toBe(0);
    expect(personal.answered.some((a) => a.text.includes('MUST NEVER REPLAY'))).toBe(false);
    expect(mock.sends).toHaveLength(0);
    watched.off();
  }, 20_000);

  it('RemoteControl: waits for a cancelled turn to settle past the debounce window so follow-up runs cleanly instead of sticking in a held queue', async () => {
    const dir = makeTempDir('mlx-imsg-rc-cancel-settle-');
    const paths = chatPaths(join(dir, 'chat'));
    const homeDir = join(dir, 'home');
    const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
    const baseMs = Date.now() - 120_000;
    createSyntheticChatDb(chatDb, baseMs);
    const mock = createMockExec();

    const imessage = new IMessageService({
      paths: {
        settings: paths.imessage,
        mirrorDb: paths.imessageMirror,
        brokerDir: paths.imessageBroker,
        drafts: paths.imessageDrafts,
        chatDb,
        homeDir,
      },
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 50,
      fallbackSweepMs: 60_000,
    });
    imessageServices.push(imessage);
    await imessage.start();

    const fake = fakeService('chat-basic', {
      imessage,
      mutate: (scenario) => {
        scenario.prompts = [
          {
            match: 'slow initial prompt',
            steps: [
              // Emits first chunk immediately, then sleeps 2200ms (> 1500ms debounce window) before noticing cancel!
              { text: 'Working on slow prompt...', chunk: 10, delayMs: 2_200 },
              { turnCompleted: { inputTokens: 10, outputTokens: 5 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
          {
            match: 'urgent follow up',
            steps: [
              { text: 'FOLLOW UP ANSWER DELIVERED', chunk: 26 },
              { turnCompleted: { inputTokens: 10, outputTokens: 6 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    fakeServices.push(fake);

    await imessage.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    // 1. Trigger Turn 1 (`slow initial prompt`)
    const db1 = new DatabaseSync(chatDb);
    try {
      db1
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (3, 'msg-slow-1', '/ai slow initial prompt', 2, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 120_000));
      db1.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (2, 3)').run();
    } finally {
      db1.close();
    }
    await imessage.syncNow();

    // Wait until Turn 1's `session/prompt` has actually been sent to the agent (so it is actively in its 2200ms step).
    await until(() => fake.sent().some((m) => m.method === 'session/prompt'), 10_000);

    // 2. Interrupt Turn 1 with a follow-up trigger: debounce is 1500ms while Turn 1 cancellation settles at ~2200ms!
    const db2 = new DatabaseSync(chatDb);
    try {
      db2
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (4, 'msg-follow-2', '/ai urgent follow up', 2, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 125_000));
      db2.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (2, 4)').run();
    } finally {
      db2.close();
    }
    await imessage.syncNow();

    // 3. Follow-up MUST run cleanly once Turn 1 finishes cancelling and deliver ONLY the follow-up answer!
    await until(() => mock.sends.length >= 1, 12_000);
    expect(mock.sends).toEqual([
      { script: 'chat-guid', args: ['iMessage;-;me@icloud.com', 'FOLLOW UP ANSWER DELIVERED'] },
    ]);
  }, 20_000);
});
