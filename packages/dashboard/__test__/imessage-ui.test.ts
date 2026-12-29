/**
 * iMessage in the page: the result-text copy stays byte-equal to the server's, all wire types match the host,
 * Settings/composer/permission/remote-control view models stay pure, both tool-call shapes with snake_case and
 * camelCase aliases parse cleanly, and the draft confirmation card enforces the 5 s Undo countdown and delivery safety.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { describe, expect, expectTypeOf, it } from 'vite-plus/test';

import * as ServerTypes from '../src/chat/imessage-account/types.js';
import { DashboardApiError } from '../ui/src/lib/api.js';
import {
  formatChatsText,
  formatDraftText,
  formatErrorText,
  formatHistoryHead,
  formatHistoryMessage,
  formatSearchHitsText,
  IMESSAGE_ERROR_CODES,
} from '../ui/src/lib/imessage-result-text.js';
import { IMESSAGE } from '../ui/src/lib/imessage-strings.js';
import {
  IMESSAGE_DRAFT_START,
  IMESSAGE_SERVER,
  IMESSAGE_TOOL_NAMES,
  IMESSAGE_UNDO_MS,
  imessageCallOf,
  imessageDoneFields,
  imessageDraftBlock,
  imessageDraftFailureOf,
  imessageDraftOf,
  imessageDraftStep,
  imessageFailureNeedsRecords,
  imessageRecipientLabel,
  imessageSecondsLeft,
  imessageSendBody,
  parseIMessageCall,
  type IMessageDraftEvent,
  type IMessageDraftFields,
  type IMessageDraftPhase,
} from '../ui/src/lib/imessage-tools.js';
import * as PageTypes from '../ui/src/lib/imessage-types.js';
import {
  IMESSAGE_SETTINGS_PATH,
  imessageComposerRow,
  imessageOnForMode,
  imessagePermissionSteps,
  imessageReadOnly,
  imessageRemoteControlSummary,
  imessageRowModel,
  imessageSyncSummary,
} from '../ui/src/lib/imessage-view.js';
import type { TranscriptEntry } from '../ui/src/lib/types.js';

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

function tool(name: string, input: unknown, output?: string, status = 'completed'): ToolEntry {
  return {
    kind: 'tool',
    ts: 1,
    id: 'call-imsg-1',
    name,
    title: name,
    status,
    ...(input === undefined ? {} : { input: typeof input === 'string' ? input : JSON.stringify(input) }),
    ...(output === undefined ? {} : { output }),
  } as ToolEntry;
}

function makePermissions(change: Partial<PageTypes.IMessagePermissions> = {}): PageTypes.IMessagePermissions {
  return {
    fullDiskAccess: 'granted',
    automation: 'granted',
    contacts: 'granted',
    messagesAppRunning: true,
    contactsViaAddressBook: false,
    checkedAt: 1_700_000_000_000,
    ...change,
  };
}

function makeSync(change: Partial<PageTypes.IMessageSyncStats> = {}): PageTypes.IMessageSyncStats {
  return {
    chatCount: 12,
    messageCount: 340,
    contactCount: 45,
    lastRowId: 900,
    lastSyncAt: 1_700_000_000_000,
    watching: true,
    lastError: null,
    ...change,
  };
}

function makeRemoteControl(
  change: Partial<PageTypes.IMessageRemoteControlConfig> = {},
): PageTypes.IMessageRemoteControlConfig {
  return {
    enabled: false,
    mode: 'self-only',
    selfChatGuid: 'iMessage;-;+15550001111',
    allowedHandles: [],
    triggerPrefix: '/ai',
    debounceMs: 2_000,
    targetAgent: 'chat',
    ...change,
  };
}

function makeState(
  change: Partial<PageTypes.IMessageState> = {},
  permissionsChange: Partial<PageTypes.IMessagePermissions> = {},
  syncChange: Partial<PageTypes.IMessageSyncStats> = {},
  rcChange: Partial<PageTypes.IMessageRemoteControlConfig> = {},
): PageTypes.IMessageState {
  return {
    status: 'ready',
    unavailableReason: null,
    permissions: makePermissions(permissionsChange),
    useInChat: true,
    useInWork: false,
    useInPersonal: false,
    askBeforeWeb: true,
    sync: makeSync(syncChange),
    remoteControl: makeRemoteControl(rcChange),
    detectedSelfChats: [{ guid: 'iMessage;-;+15550001111', displayName: 'Me', handle: '+15550001111' }],
    sendsEnded: 0,
    ...change,
  };
}

const SAMPLE_DRAFT_PREVIEW = {
  target: 'Alice',
  chatGuid: 'iMessage;-;+15551234567',
  handle: '+15551234567',
  recipient: 'Alice Smith',
  attachment: '/tmp/receipt.pdf',
};

describe('result-text byte equality and wire type parity', () => {
  it('keeps ui/src/lib/imessage-result-text.ts byte-equal to src/chat/imessage/result-text.ts', () => {
    const server = readFileSync(fileURLToPath(new URL('../src/chat/imessage/result-text.ts', import.meta.url)));
    const page = readFileSync(fileURLToPath(new URL('../ui/src/lib/imessage-result-text.ts', import.meta.url)));
    expect(page.equals(server)).toBe(true);
  });

  it('pins all ui/src/lib/imessage-types.ts types and constants equal to src/chat/imessage-account/types.ts', () => {
    expect(PageTypes.IMESSAGE_ALLOWED_HANDLES_MAX).toBe(ServerTypes.IMESSAGE_ALLOWED_HANDLES_MAX);
    expect(PageTypes.IMESSAGE_DEBOUNCE_MIN_MS).toBe(ServerTypes.IMESSAGE_DEBOUNCE_MIN_MS);
    expect(PageTypes.IMESSAGE_DEBOUNCE_MAX_MS).toBe(ServerTypes.IMESSAGE_DEBOUNCE_MAX_MS);
    expect(PageTypes.IMESSAGE_DEBOUNCE_DEFAULT_MS).toBe(ServerTypes.IMESSAGE_DEBOUNCE_DEFAULT_MS);
    expect(PageTypes.IMESSAGE_TRIGGER_DEFAULT).toBe(ServerTypes.IMESSAGE_TRIGGER_DEFAULT);
    expect(PageTypes.IMESSAGE_SEND_FAILURES).toEqual(ServerTypes.IMESSAGE_SEND_FAILURES);

    expectTypeOf<PageTypes.IMessageStatus>().toEqualTypeOf<ServerTypes.IMessageStatus>();
    expectTypeOf<PageTypes.IMessageUnavailableReason>().toEqualTypeOf<ServerTypes.IMessageUnavailableReason>();
    expectTypeOf<PageTypes.IMessagePermissionStatus>().toEqualTypeOf<ServerTypes.IMessagePermissionStatus>();
    expectTypeOf<PageTypes.IMessagePermissionPane>().toEqualTypeOf<ServerTypes.IMessagePermissionPane>();
    expectTypeOf<PageTypes.IMessagePermissions>().toEqualTypeOf<ServerTypes.IMessagePermissions>();
    expectTypeOf<PageTypes.IMessageRemoteControlMode>().toEqualTypeOf<ServerTypes.IMessageRemoteControlMode>();
    expectTypeOf<PageTypes.IMessageRemoteControlTarget>().toEqualTypeOf<ServerTypes.IMessageRemoteControlTarget>();
    expectTypeOf<PageTypes.IMessageRemoteControlConfig>().toEqualTypeOf<ServerTypes.IMessageRemoteControlConfig>();
    expectTypeOf<PageTypes.IMessageSyncStats>().toEqualTypeOf<ServerTypes.IMessageSyncStats>();
    expectTypeOf<PageTypes.IMessageDetectedSelfChat>().toEqualTypeOf<ServerTypes.IMessageDetectedSelfChat>();
    expectTypeOf<PageTypes.IMessageState>().toEqualTypeOf<ServerTypes.IMessageState>();
    expectTypeOf<PageTypes.IMessageSwitchesInput>().toEqualTypeOf<ServerTypes.IMessageSwitchesInput>();
    expectTypeOf<PageTypes.IMessageRemoteControlInput>().toEqualTypeOf<ServerTypes.IMessageRemoteControlInput>();
    expectTypeOf<PageTypes.IMessagePermissionOpenInput>().toEqualTypeOf<ServerTypes.IMessagePermissionOpenInput>();
    expectTypeOf<PageTypes.IMessagePermissionPromptInput>().toEqualTypeOf<ServerTypes.IMessagePermissionPromptInput>();
    expectTypeOf<PageTypes.IMessageSendInput>().toEqualTypeOf<ServerTypes.IMessageSendInput>();
    expectTypeOf<PageTypes.IMessageDraftRecord>().toEqualTypeOf<ServerTypes.IMessageDraftRecord>();
    expectTypeOf<PageTypes.IMessageDraftsResponse>().toEqualTypeOf<ServerTypes.IMessageDraftsResponse>();
    expectTypeOf<PageTypes.IMessageDraftReply>().toEqualTypeOf<ServerTypes.IMessageDraftReply>();
    expectTypeOf<PageTypes.IMessageDraftReopenReply>().toEqualTypeOf<ServerTypes.IMessageDraftReopenReply>();
    expectTypeOf<PageTypes.IMessageSendFailure>().toEqualTypeOf<ServerTypes.IMessageSendFailure>();
    expectTypeOf<PageTypes.IMessageChatParticipant>().toEqualTypeOf<ServerTypes.IMessageChatParticipant>();
    expectTypeOf<PageTypes.IMessageChatSummary>().toEqualTypeOf<ServerTypes.IMessageChatSummary>();
    expectTypeOf<PageTypes.IMessageAttachmentInfo>().toEqualTypeOf<ServerTypes.IMessageAttachmentInfo>();
    expectTypeOf<PageTypes.IMessageMirroredMessage>().toEqualTypeOf<ServerTypes.IMessageMirroredMessage>();
  });

  it('provides copy for every tool error code and send failure code', () => {
    for (const code of IMESSAGE_ERROR_CODES) {
      expect(IMESSAGE.errors[code].trim().length).toBeGreaterThan(0);
    }
    for (const reason of [...PageTypes.IMESSAGE_SEND_FAILURES, 'failed'] as const) {
      expect(IMESSAGE.sendReasons[reason].trim().length).toBeGreaterThan(0);
    }
    for (const status of ['granted', 'denied', 'not-determined', 'unavailable'] as const) {
      expect(IMESSAGE.permissionStatus[status].trim().length).toBeGreaterThan(0);
    }
  });
});

describe('imessage-view: Settings row, composer row, permissions, and remote control', () => {
  it('points to Settings › Integrations', () => {
    expect(IMESSAGE_SETTINGS_PATH).toBe('/settings?section=integrations');
  });

  it('models loading, load error, unavailable OS, and missing chat.db states', () => {
    expect(imessageRowModel(null, false, false)).toEqual({
      key: 'loading',
      line: { text: IMESSAGE.checking, tone: 'live' },
      needsAttention: false,
      canToggle: false,
      details: 'none',
    });
    expect(imessageRowModel(null, true, false)).toEqual({
      key: 'load-failed',
      line: { text: IMESSAGE.loadError, tone: 'error' },
      badge: IMESSAGE.badgeError,
      needsAttention: true,
      canToggle: false,
      details: 'none',
    });
    expect(imessageRowModel(null, true, true)).toEqual({
      key: 'loading',
      line: { text: IMESSAGE.checking, tone: 'live' },
      needsAttention: false,
      canToggle: false,
      details: 'none',
    });

    const nonMac = imessageRowModel(makeState({ status: 'unavailable', unavailableReason: 'not-macos' }), false, false);
    expect(nonMac).toEqual({
      key: 'unavailable',
      line: { text: IMESSAGE.statusUnavailableOs, tone: 'quiet' },
      needsAttention: false,
      canToggle: false,
      details: 'none',
    });

    const noDb = imessageRowModel(
      makeState({ status: 'unavailable', unavailableReason: 'no-messages-db' }),
      false,
      false,
    );
    expect(noDb).toEqual({
      key: 'no-messages-db',
      line: { text: IMESSAGE.statusNoMessagesDb, tone: 'quiet' },
      needsAttention: false,
      canToggle: false,
      details: 'none',
    });
    expect(
      imessageRowModel(makeState({ status: 'unavailable', unavailableReason: 'no-messages-db' }), false, true).line,
    ).toEqual({ text: IMESSAGE.checking, tone: 'live' });
  });

  it('models needs-permissions, error, and ready rows accurately', () => {
    const needsFda = imessageRowModel(
      makeState({ status: 'needs-permissions' }, { fullDiskAccess: 'denied', automation: 'not-determined' }),
      false,
      false,
    );
    expect(needsFda).toEqual({
      key: 'needs-permissions',
      line: { text: IMESSAGE.statusNeedsFullDisk, tone: 'warning' },
      badge: IMESSAGE.badgeNeedsAccess,
      needsAttention: true,
      canToggle: true,
      details: 'setup',
    });

    const syncErr = imessageRowModel(
      makeState({ status: 'error' }, { fullDiskAccess: 'granted' }, { lastError: 'database locked' }),
      false,
      false,
    );
    expect(syncErr).toEqual({
      key: 'error',
      line: { text: 'Sync failed: database locked', tone: 'error' },
      badge: IMESSAGE.badgeError,
      needsAttention: true,
      canToggle: true,
      details: 'ready',
    });

    const readyConnected = imessageRowModel(makeState(), false, false);
    expect(readyConnected).toEqual({
      key: 'ready',
      line: { text: '12 chats · 340 messages', tone: 'quiet' },
      badge: IMESSAGE.badgeConnected,
      needsAttention: false,
      canToggle: true,
      details: 'ready',
    });

    const readyIdle = imessageRowModel(
      makeState({ useInChat: false, useInWork: false }, {}, { chatCount: 0, messageCount: 0 }),
      false,
      false,
    );
    expect(readyIdle).toEqual({
      key: 'ready',
      line: { text: IMESSAGE.statusOff, tone: 'quiet' },
      badge: IMESSAGE.badgeOff,
      needsAttention: false,
      canToggle: true,
      details: 'ready',
    });

    const readyReadOnly = imessageRowModel(
      makeState({}, { automation: 'not-determined' }, { chatCount: 1, messageCount: 1 }),
      false,
      false,
    );
    expect(readyReadOnly).toEqual({
      key: 'ready',
      line: { text: '1 chat · 1 message · Read only', tone: 'quiet' },
      badge: IMESSAGE.badgeReadOnly,
      needsAttention: false,
      canToggle: true,
      details: 'ready',
    });

    // Off since the start: nothing checked Automation yet, so the row does not say "Read only".
    const unchecked = makeState({ useInChat: false }, { automation: 'not-determined', checkedAt: 0 });
    expect(imessageReadOnly(unchecked)).toBe(false);
    expect(imessageRowModel(unchecked, false, false).badge).toBe(IMESSAGE.badgeOff);
    expect(imessageDraftBlock(unchecked)).toBeNull();

    expect(imessageRowModel(makeState(), false, true).line).toEqual({ text: IMESSAGE.checking, tone: 'live' });
  });

  it('computes mode enablement and composer Tools row visibility', () => {
    const s = makeState({ useInChat: true, useInWork: false });
    expect(imessageOnForMode(s, 'chat')).toBe(true);
    expect(imessageOnForMode(s, 'work')).toBe(false);
    expect(imessageOnForMode(makeState({ status: 'needs-permissions', useInChat: true }), 'chat')).toBe(false);
    expect(imessageOnForMode(makeState({ status: 'error', useInChat: true }), 'chat')).toBe(false);

    expect(
      imessageComposerRow(makeState({ status: 'unavailable', unavailableReason: 'not-macos' }), 'chat'),
    ).toBeNull();

    expect(imessageComposerRow(s, 'chat')).toEqual({
      label: IMESSAGE.row,
      statusText: IMESSAGE.endOn,
      on: true,
      needsAttention: false,
      ready: true,
    });
    expect(imessageComposerRow(s, 'work')).toEqual({
      label: IMESSAGE.row,
      statusText: IMESSAGE.endOff,
      on: false,
      needsAttention: false,
      ready: true,
    });
    expect(imessageComposerRow(makeState({ status: 'needs-permissions' }), 'chat')).toEqual({
      label: IMESSAGE.row,
      statusText: IMESSAGE.endNeedsPermissions,
      on: false,
      needsAttention: true,
      ready: false,
    });
    expect(imessageComposerRow(makeState({ status: 'error' }), 'work')).toEqual({
      label: IMESSAGE.row,
      statusText: IMESSAGE.endError,
      on: false,
      needsAttention: true,
      ready: false,
    });
  });

  it('orders the 3 macOS TCC permission steps and selects prompt vs open-settings', () => {
    const fresh = imessagePermissionSteps(
      makePermissions({
        fullDiskAccess: 'denied',
        automation: 'not-determined',
        contacts: 'not-determined',
        messagesAppRunning: false,
        contactsViaAddressBook: true,
      }),
    );
    expect(fresh.map((step) => step.id)).toEqual(['full-disk-access', 'automation', 'contacts']);
    expect(fresh.map((step) => step.required)).toEqual([true, true, false]);
    expect(fresh[0]).toMatchObject({
      id: 'full-disk-access',
      status: 'denied',
      primaryAction: 'open-settings',
      actionLabel: IMESSAGE.openFullDisk,
      note: IMESSAGE.stepFullDiskRestartNote,
    });
    expect(fresh[1]).toMatchObject({
      id: 'automation',
      status: 'not-determined',
      primaryAction: 'prompt',
      actionLabel: IMESSAGE.allowAutomation,
      note: IMESSAGE.stepAutomationNotRunningNote,
    });
    expect(fresh[2]).toMatchObject({
      id: 'contacts',
      status: 'not-determined',
      primaryAction: 'prompt',
      actionLabel: IMESSAGE.allowContacts,
      note: IMESSAGE.stepContactsFallbackNote,
    });

    const denied = imessagePermissionSteps(
      makePermissions({
        fullDiskAccess: 'granted',
        automation: 'denied',
        contacts: 'denied',
        messagesAppRunning: true,
        contactsViaAddressBook: false,
      }),
    );
    expect(denied[0]?.note).toBeNull();
    expect(denied[1]).toMatchObject({
      primaryAction: 'open-settings',
      actionLabel: IMESSAGE.openAutomation,
      note: null,
    });
    expect(denied[2]).toMatchObject({
      primaryAction: 'open-settings',
      actionLabel: IMESSAGE.openContacts,
      note: null,
    });
  });

  it('summarizes sync stats and remote control configurations', () => {
    expect(imessageSyncSummary(makeSync({ chatCount: 1, messageCount: 1, contactCount: 1 }))).toBe(
      '1 chat · 1 message · 1 contact',
    );
    expect(imessageSyncSummary(makeSync({ chatCount: 4, messageCount: 99, contactCount: 12 }))).toBe(
      '4 chats · 99 messages · 12 contacts',
    );

    expect(imessageRemoteControlSummary(makeRemoteControl({ enabled: false }))).toBe('Off');
    expect(
      imessageRemoteControlSummary(makeRemoteControl({ enabled: true, mode: 'self-only', selfChatGuid: null })),
    ).toBe(IMESSAGE.remoteSummarySelfNoChat);
    expect(
      imessageRemoteControlSummary(
        makeRemoteControl({
          enabled: true,
          mode: 'self-only',
          selfChatGuid: 'iMessage;-;+15550001111',
          triggerPrefix: '/ai',
          targetAgent: 'chat',
        }),
      ),
    ).toBe('Self-chat · /ai → Chat');
    expect(
      imessageRemoteControlSummary(
        makeRemoteControl({
          enabled: true,
          mode: 'self-only',
          selfChatGuid: 'iMessage;-;+15550001111',
          triggerPrefix: '!bot',
          targetAgent: 'personal',
        }),
      ),
    ).toBe('Self-chat · !bot → Personal');
    expect(
      imessageRemoteControlSummary(
        makeRemoteControl({ enabled: true, mode: 'allowlist', selfChatGuid: null, allowedHandles: [] }),
      ),
    ).toBe(IMESSAGE.remoteSummaryAllowlistEmpty);
    expect(
      imessageRemoteControlSummary(
        makeRemoteControl({
          enabled: true,
          mode: 'allowlist',
          selfChatGuid: 'iMessage;-;+15550001111',
          allowedHandles: [],
        }),
      ),
    ).toBe('Allowlist (self-chat) · /ai → Chat');
    expect(
      imessageRemoteControlSummary(
        makeRemoteControl({ enabled: true, mode: 'allowlist', allowedHandles: ['+15551112222'] }),
      ),
    ).toBe('Allowlist (1) · /ai → Chat');
    expect(
      imessageRemoteControlSummary(
        makeRemoteControl({
          enabled: true,
          mode: 'allowlist',
          allowedHandles: ['+15551112222', 'alice@icloud.com'],
          targetAgent: 'personal',
        }),
      ),
    ).toBe('Allowlist (2) · /ai → Personal');
  });
});

describe('imessage-tools: call parsing, caching, and draft extraction', () => {
  it('exposes the canonical server and tool names', () => {
    expect(IMESSAGE_SERVER).toBe('mlx_imessage');
    expect(IMESSAGE_TOOL_NAMES).toEqual({
      listChats: 'mlx_imessage__list_chats',
      getMessages: 'mlx_imessage__get_messages',
      searchMessages: 'mlx_imessage__search_messages',
      sendMessage: 'mlx_imessage__send_message',
    });
  });

  it('parses direct calls (flat objects, JSON strings, MCPTool wrapper) and use_tool calls with aliases', () => {
    expect(parseIMessageCall(IMESSAGE_TOOL_NAMES.listChats, undefined)).toEqual({
      kind: 'list_chats',
      query: null,
      limit: null,
    });
    expect(parseIMessageCall(IMESSAGE_TOOL_NAMES.listChats, { filter: 'Alice', max: '15' })).toEqual({
      kind: 'list_chats',
      query: 'Alice',
      limit: 15,
    });
    expect(
      parseIMessageCall(
        IMESSAGE_TOOL_NAMES.getMessages,
        JSON.stringify({
          variant: 'MCPTool',
          tool_name: IMESSAGE_TOOL_NAMES.getMessages,
          tool_input: { chatId: 'iMessage;-;+15551234567', after: '2026-06-01', limit: 25 },
        }),
      ),
    ).toEqual({
      kind: 'get_messages',
      chatId: 'iMessage;-;+15551234567',
      since: '2026-06-01',
      limit: 25,
    });
    expect(
      parseIMessageCall(
        'use_tool',
        JSON.stringify({
          variant: 'UseTool',
          tool_name: IMESSAGE_TOOL_NAMES.searchMessages,
          tool_input: JSON.stringify({
            q: 'dinner',
            handle: '+15551234567',
            dateRange: { from: '2026-06-01', to: '2026-06-30' },
            limit: 10,
          }),
        }),
      ),
    ).toEqual({
      kind: 'search_messages',
      query: 'dinner',
      contact: '+15551234567',
      since: '2026-06-01',
      until: '2026-06-30',
      limit: 10,
    });
    expect(
      parseIMessageCall('use_tool', {
        variant: 'UseTool',
        tool_name: IMESSAGE_TOOL_NAMES.sendMessage,
        tool_input: {
          chat_id_or_handle: 'iMessage;-;+15551234567',
          text: 'On my way!',
          attachment_path: '/tmp/receipt.pdf',
        },
      }),
    ).toEqual({
      kind: 'send_message',
      draft: {
        target: 'iMessage;-;+15551234567',
        text: 'On my way!',
        attachmentPath: '/tmp/receipt.pdf',
      },
    });
    expect(
      parseIMessageCall(IMESSAGE_TOOL_NAMES.sendMessage, {
        to: '+15551234567',
        body: '',
        attachmentPath: '/tmp/photo.jpg',
      }),
    ).toEqual({
      kind: 'send_message',
      draft: {
        target: '+15551234567',
        text: '',
        attachmentPath: '/tmp/photo.jpg',
      },
    });
  });

  it('rejects non-iMessage tools, bad wrappers, malformed JSON, and invalid arguments', () => {
    expect(parseIMessageCall('mlx_gmail__gmail_search', { query: 'x' })).toBeNull();
    expect(parseIMessageCall(IMESSAGE_TOOL_NAMES.getMessages, '{bad json')).toBeNull();
    expect(
      parseIMessageCall(IMESSAGE_TOOL_NAMES.getMessages, {
        variant: 'MCPTool',
        tool_name: IMESSAGE_TOOL_NAMES.listChats,
        tool_input: { chat_id: 'x' },
      }),
    ).toBeNull();
    expect(
      parseIMessageCall('use_tool', {
        variant: 'Other',
        tool_name: IMESSAGE_TOOL_NAMES.listChats,
        tool_input: {},
      }),
    ).toBeNull();
    expect(parseIMessageCall(IMESSAGE_TOOL_NAMES.getMessages, { chat_id: '   ' })).toBeNull();
    expect(parseIMessageCall(IMESSAGE_TOOL_NAMES.searchMessages, { query: '' })).toBeNull();
    expect(parseIMessageCall(IMESSAGE_TOOL_NAMES.searchMessages, { query: 'ok', date_range: 'bad' })).toBeNull();
    expect(parseIMessageCall(IMESSAGE_TOOL_NAMES.sendMessage, { to: '+1555', text: '   ' })).toBeNull();
    expect(parseIMessageCall(IMESSAGE_TOOL_NAMES.sendMessage, { to: '+1555', text: 123 })).toBeNull();
  });

  it('pairs parsed results only when they fit the call and caches per entry', () => {
    const chatsOut = formatChatsText([
      {
        guid: 'iMessage;-;+15551234567',
        name: 'Alice',
        handle: '+15551234567',
        service: 'iMessage',
        isGroup: false,
        date: '2026-06-15 18:00',
        messages: 5,
        preview: 'Hi',
      },
    ]);
    const listEntry = tool(IMESSAGE_TOOL_NAMES.listChats, {}, chatsOut);
    const first = imessageCallOf(listEntry);
    const second = imessageCallOf(listEntry);
    expect(first).toBe(second);
    expect(first?.result).toMatchObject({ kind: 'chats', chats: [{ name: 'Alice' }] });

    const historyOut = [
      formatHistoryHead('iMessage;-;+15551234567', 'Alice', 1, 1, false),
      '',
      formatHistoryMessage(
        {
          id: 'm1',
          from: 'Alice',
          me: false,
          date: '2026-06-15 18:00',
          edited: false,
          retracted: false,
          attachments: [],
          text: 'Hello',
        },
        1,
        1,
      ),
    ].join('\n');
    expect(
      imessageCallOf(tool(IMESSAGE_TOOL_NAMES.getMessages, { chat_id: 'iMessage;-;+15551234567' }, historyOut))?.result,
    ).toMatchObject({ kind: 'messages', total: 1 });

    // Mismatched result kind is ignored; error results fit any call.
    expect(imessageCallOf(tool(IMESSAGE_TOOL_NAMES.getMessages, { chat_id: 'c1' }, chatsOut))?.result).toBeNull();
    expect(
      imessageCallOf(tool(IMESSAGE_TOOL_NAMES.searchMessages, { query: 'hi' }, formatErrorText('needs-permissions')))
        ?.result,
    ).toMatchObject({ kind: 'error', code: 'needs-permissions' });
    expect(
      imessageCallOf(
        tool(
          IMESSAGE_TOOL_NAMES.searchMessages,
          { query: 'hi' },
          formatSearchHitsText('hi', [
            {
              id: 'm1',
              chatGuid: 'c1',
              chatName: 'Alice',
              from: 'Alice',
              me: false,
              date: '2026-06-15 18:00',
              snippet: 'hi there',
            },
          ]),
        ),
      )?.result,
    ).toMatchObject({ kind: 'search', hits: [{ id: 'm1' }] });
    expect(imessageCallOf(tool('bash', { command: 'ls' }))).toBeNull();
  });

  it('extracts a draft card only for non-error, non-failed send_message calls with a parsed draft result', () => {
    const draftOut = formatDraftText(SAMPLE_DRAFT_PREVIEW);
    const directEntry = tool(
      IMESSAGE_TOOL_NAMES.sendMessage,
      { chat_id_or_handle: 'Alice', text: 'See you at 7!', attachment_path: '/tmp/receipt.pdf' },
      draftOut,
    );
    expect(imessageDraftOf(directEntry)).toEqual({
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      recipient: 'Alice Smith',
      text: 'See you at 7!',
      attachmentPath: '/tmp/receipt.pdf',
    });

    const wrappedEntry = tool(
      'use_tool',
      {
        variant: 'UseTool',
        tool_name: IMESSAGE_TOOL_NAMES.sendMessage,
        tool_input: { to: 'Alice', message: 'Wrapped reply' },
      },
      formatDraftText({ ...SAMPLE_DRAFT_PREVIEW, attachment: null }),
    );
    expect(imessageDraftOf(wrappedEntry)).toEqual({
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      recipient: 'Alice Smith',
      text: 'Wrapped reply',
      attachmentPath: null,
    });

    // Pending (no output), failed entry, error output, unparseable output, and non-send tools all return null.
    expect(imessageDraftOf(tool(IMESSAGE_TOOL_NAMES.sendMessage, { to: 'Alice', text: 'Hi' }))).toBeNull();
    expect(
      imessageDraftOf(tool(IMESSAGE_TOOL_NAMES.sendMessage, { to: 'Alice', text: 'Hi' }, draftOut, 'failed')),
    ).toBeNull();
    expect(
      imessageDraftOf(
        tool(IMESSAGE_TOOL_NAMES.sendMessage, { to: 'Alice', text: 'Hi' }, formatErrorText('no-automation')),
      ),
    ).toBeNull();
    expect(
      imessageDraftOf(tool(IMESSAGE_TOOL_NAMES.sendMessage, { to: 'Alice', text: 'Hi' }, 'unrecognized')),
    ).toBeNull();
    expect(imessageDraftOf(tool(IMESSAGE_TOOL_NAMES.listChats, {}, draftOut))).toBeNull();
  });

  it('picks the best recipient label and merges done record fields cleanly', () => {
    const model: IMessageDraftFields = {
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      recipient: 'Alice Smith',
      text: 'Model draft text',
      attachmentPath: '/tmp/receipt.pdf',
    };
    expect(imessageRecipientLabel(model)).toBe('Alice Smith');
    expect(imessageRecipientLabel({ recipient: null, handle: '+15551234567', target: 'raw' })).toBe('+15551234567');
    expect(imessageRecipientLabel({ recipient: '  ', handle: null, target: 'raw' })).toBe('raw');

    const sent: PageTypes.IMessageDraftRecord = {
      state: 'sent',
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      displayName: 'Alice S.',
      text: 'Edited text',
      attachmentPath: null,
      at: 42,
    };
    expect(imessageDoneFields(model, sent)).toEqual({
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      recipient: 'Alice S.',
      text: 'Edited text',
      attachmentPath: null,
    });

    // Budget-stripped text falls back to model text.
    expect(imessageDoneFields(model, { ...sent, displayName: null, text: '', attachmentPath: null })).toEqual({
      ...model,
      attachmentPath: null,
    });
    expect(imessageDoneFields(model, { state: 'discarded', at: 42 })).toBe(model);
  });
});

describe('imessage-tools: draft confirmation state machine and send blocks', () => {
  const run = (events: readonly IMessageDraftEvent[]): IMessageDraftPhase =>
    events.reduce(imessageDraftStep, IMESSAGE_DRAFT_START);

  it('reaches sending only after the full 5 s Undo countdown', () => {
    expect(IMESSAGE_UNDO_MS).toBe(5_000);
    const counting = run([{ type: 'send', now: 1_000 }]);
    expect(counting).toEqual({ kind: 'counting', startedAt: 1_000 });
    expect(imessageDraftStep(counting, { type: 'tick', now: 1_000 + IMESSAGE_UNDO_MS - 1 })).toBe(counting);
    expect(imessageDraftStep(counting, { type: 'tick', now: 1_000 + IMESSAGE_UNDO_MS })).toEqual({ kind: 'sending' });
  });

  it('cancels on Undo before the deadline and ignores duplicate send clicks while counting', () => {
    expect(run([{ type: 'send', now: 0 }, { type: 'undo' }, { type: 'tick', now: IMESSAGE_UNDO_MS * 2 }])).toEqual(
      IMESSAGE_DRAFT_START,
    );
    expect(
      run([
        { type: 'send', now: 100 },
        { type: 'send', now: 3_500 },
      ]),
    ).toEqual({ kind: 'counting', startedAt: 100 });
  });

  it('handles send failure, discard, server records, cleared sending, and unknown-delivery reopen', () => {
    const failed = run([
      { type: 'send', now: 0 },
      { type: 'tick', now: IMESSAGE_UNDO_MS },
      { type: 'failed', failure: 'send-failed' },
    ]);
    expect(failed).toEqual({ kind: 'editing', failure: 'send-failed' });
    expect(imessageDraftStep(failed, { type: 'send', now: 9_000 })).toEqual({ kind: 'counting', startedAt: 9_000 });

    expect(run([{ type: 'discard' }])).toEqual({ kind: 'discarding' });
    expect(run([{ type: 'send', now: 0 }, { type: 'discard' }])).toEqual({ kind: 'counting', startedAt: 0 });
    expect(run([{ type: 'discard' }, { type: 'failed', failure: 'failed' }])).toEqual({
      kind: 'editing',
      failure: 'failed',
    });

    const sendingRec: PageTypes.IMessageDraftRecord = { state: 'sending', at: 10 };
    expect(imessageDraftStep({ kind: 'done', record: sendingRec }, { type: 'cleared' })).toEqual(IMESSAGE_DRAFT_START);

    const unknownRec: PageTypes.IMessageDraftRecord = {
      state: 'unknown',
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      displayName: 'Alice',
      text: 'Hello',
      attachmentPath: null,
      at: 20,
    };
    const doneUnknown = run([
      { type: 'send', now: 0 },
      { type: 'record', record: unknownRec },
    ]);
    expect(doneUnknown).toEqual({ kind: 'done', record: unknownRec });
    expect(imessageDraftStep(doneUnknown, { type: 'send', now: 1 })).toBe(doneUnknown);
    expect(imessageDraftStep(doneUnknown, { type: 'discard' })).toBe(doneUnknown);

    const reopening = imessageDraftStep(doneUnknown, { type: 'reopen' });
    expect(reopening).toEqual({ kind: 'reopening', record: unknownRec });
    expect(imessageDraftStep(reopening, { type: 'record', record: unknownRec })).toBe(reopening);
    expect(imessageDraftStep(reopening, { type: 'failed', failure: 'failed' })).toEqual(doneUnknown);
    expect(imessageDraftStep(reopening, { type: 'reopened' })).toEqual(IMESSAGE_DRAFT_START);

    const sentRec: PageTypes.IMessageDraftRecord = { ...unknownRec, state: 'sent' };
    expect(imessageDraftStep({ kind: 'done', record: sentRec }, { type: 'reopen' })).toEqual({
      kind: 'done',
      record: sentRec,
    });
    expect(imessageDraftStep({ kind: 'done', record: sentRec }, { type: 'cleared' })).toEqual({
      kind: 'done',
      record: sentRec,
    });
  });

  it('counts down whole seconds from 5 to 0', () => {
    const counting: IMessageDraftPhase = { kind: 'counting', startedAt: 0 };
    expect(imessageSecondsLeft(counting, 0)).toBe(5);
    expect(imessageSecondsLeft(counting, 1)).toBe(5);
    expect(imessageSecondsLeft(counting, 1_000)).toBe(4);
    expect(imessageSecondsLeft(counting, 4_999)).toBe(1);
    expect(imessageSecondsLeft(counting, 5_000)).toBe(0);
    expect(imessageSecondsLeft(IMESSAGE_DRAFT_START, 0)).toBe(0);
  });

  it('maps API failure reasons and identifies failures that require refreshing draft records', () => {
    for (const reason of PageTypes.IMESSAGE_SEND_FAILURES) {
      expect(imessageDraftFailureOf(new DashboardApiError(409, 'E_CONFLICT', 'msg', reason))).toBe(reason);
    }
    expect(imessageDraftFailureOf(new DashboardApiError(409, 'E_CONFLICT', 'msg', 'unknown-code'))).toBe('failed');
    expect(imessageDraftFailureOf(new Error('network down'))).toBe('failed');

    expect(imessageFailureNeedsRecords('already-sent')).toBe(true);
    expect(imessageFailureNeedsRecords('already-discarded')).toBe(true);
    expect(imessageFailureNeedsRecords('in-flight')).toBe(true);
    expect(imessageFailureNeedsRecords('needs-check')).toBe(true);
    expect(imessageFailureNeedsRecords('failed')).toBe(true);

    expect(imessageFailureNeedsRecords('no-automation')).toBe(false);
    expect(imessageFailureNeedsRecords('bad-target')).toBe(false);
    expect(imessageFailureNeedsRecords('rate-limited')).toBe(false);
    expect(imessageFailureNeedsRecords('send-failed')).toBe(false);
    expect(imessageFailureNeedsRecords('drafts-full')).toBe(false);
  });

  it('builds the send request body cleanly from draft fields', () => {
    expect(
      imessageSendBody({
        target: '  Alice  ',
        chatGuid: ' iMessage;-;+15551234567 ',
        handle: ' +15551234567 ',
        recipient: ' Alice Smith ',
        text: '  Keep my leading spaces  ',
        attachmentPath: ' /tmp/receipt.pdf ',
      }),
    ).toEqual({
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      displayName: 'Alice Smith',
      text: '  Keep my leading spaces  ',
      attachmentPath: '/tmp/receipt.pdf',
    });

    expect(
      imessageSendBody({
        target: '+15551234567',
        chatGuid: null,
        handle: '   ',
        recipient: null,
        text: 'Plain text',
        attachmentPath: null,
      }),
    ).toEqual({
      target: '+15551234567',
      text: 'Plain text',
    });
  });

  it('blocks sending on unavailable devices or missing Automation permission with the right action', () => {
    expect(imessageDraftBlock(null)).toBeNull();
    expect(imessageDraftBlock(makeState())).toBeNull();

    expect(
      imessageDraftBlock(
        makeState({ status: 'unavailable', unavailableReason: 'not-macos' }, { automation: 'unavailable' }),
      ),
    ).toEqual({
      kind: 'unavailable',
      reason: 'not-macos',
      message: IMESSAGE.draftUnavailableOs,
      action: null,
    });

    expect(
      imessageDraftBlock(
        makeState({ status: 'unavailable', unavailableReason: 'no-messages-db' }, { automation: 'not-determined' }),
      ),
    ).toEqual({
      kind: 'unavailable',
      reason: 'no-messages-db',
      message: IMESSAGE.draftUnavailableNoDb,
      action: null,
    });

    expect(imessageDraftBlock(makeState({}, { automation: 'not-determined' }))).toEqual({
      kind: 'no-automation',
      permissionStatus: 'not-determined',
      message: IMESSAGE.draftNoAutomation,
      action: { kind: 'prompt-automation', label: IMESSAGE.allowAutomation },
    });

    expect(imessageDraftBlock(makeState({}, { automation: 'denied' }))).toEqual({
      kind: 'no-automation',
      permissionStatus: 'denied',
      message: IMESSAGE.draftNoAutomation,
      action: {
        kind: 'open-automation',
        label: IMESSAGE.openAutomation,
        settingsPath: IMESSAGE_SETTINGS_PATH,
      },
    });
  });
});
