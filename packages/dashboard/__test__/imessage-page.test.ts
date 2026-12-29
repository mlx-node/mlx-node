/**
 * @vitest-environment happy-dom
 */

/**
 * iMessage UI components mounted in happy-dom:
 * - Settings › Integrations `<IMessageRow />` (unavailable, needs-permissions, ready, switches, sync, remote control,
 *   and remote-session host-Mac-only guard)
 * - `<IMessageDraftCard />` (resolved contact/handle/guid, editable text, attachment removal, 5 s Undo countdown,
 *   Send, Discard, unknown/Not confirmed -> Mark as not sent, and Automation permission block)
 * - `<IMessageActivityRow />` (`list_chats`, `get_messages`, `search_messages`, read-only `send_message`, errors)
 * - `globalCommands` `imessage:settings` command
 */

import { act, createElement, type ReactElement } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { ChatHostState } from '../src/chat/types.js';
import type { RemoteState } from '../src/remote/types.js';
import type { ApiCall } from '../src/runtime.js';
import { ChatThread } from '../ui/src/components/chat-thread.js';
import {
  IMessageActivityRow,
  IMessageDraftCard,
  IMessageDraftsContext,
  useIMessageThreadDrafts,
} from '../ui/src/components/imessage-thread.js';
import type { WebInteraction } from '../ui/src/lib/chat-types.js';
import { GMAIL } from '../ui/src/lib/gmail-strings.js';
import {
  formatChatsText,
  formatDraftText,
  formatErrorText,
  formatHistoryHead,
  formatHistoryMessage,
  formatSearchHitsText,
} from '../ui/src/lib/imessage-result-text.js';
import { IMESSAGE } from '../ui/src/lib/imessage-strings.js';
import {
  IMESSAGE_TOOL_NAMES,
  imessageCallOf,
  imessageDraftOf,
  type IMessageDraftFields,
} from '../ui/src/lib/imessage-tools.js';
import type { IMessageDraftRecord, IMessageState } from '../ui/src/lib/imessage-types.js';
import { IMESSAGE_SETTINGS_PATH } from '../ui/src/lib/imessage-view.js';
import type { TranscriptEntry } from '../ui/src/lib/types.js';
import { ComposerMenu } from '../ui/src/pages/chat/composer-tools.js';
import { WebAskCard } from '../ui/src/pages/chat/web-ask.js';
import { IMessageRow } from '../ui/src/pages/settings/imessage-row.js';
import { globalCommands } from '../ui/src/shell/commands.js';
import {
  byRole,
  press,
  READY_CHAT_HOST,
  renderPage,
  stubApi,
  waitFor,
  type RenderedPage,
  type StubbedApi,
} from './render.js';

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

let page: RenderedPage | undefined;
let restore: StubbedApi | undefined;

afterEach(() => {
  vi.restoreAllMocks();
  page?.unmount();
  page = undefined;
  restore?.();
  restore = undefined;
  document.body.innerHTML = '';
});

function makeIMessage(
  change: Partial<IMessageState> = {},
  permissionsChange: Partial<IMessageState['permissions']> = {},
  syncChange: Partial<IMessageState['sync']> = {},
  rcChange: Partial<IMessageState['remoteControl']> = {},
): IMessageState {
  return {
    status: 'ready',
    unavailableReason: null,
    permissions: {
      fullDiskAccess: 'granted',
      automation: 'granted',
      contacts: 'granted',
      messagesAppRunning: true,
      contactsViaAddressBook: false,
      checkedAt: 1_700_000_000_000,
      ...permissionsChange,
    },
    useInChat: true,
    useInWork: false,
    useInPersonal: false,
    askBeforeWeb: true,
    sync: {
      chatCount: 12,
      messageCount: 340,
      contactCount: 45,
      lastRowId: 900,
      lastSyncAt: 1_700_000_000_000,
      watching: true,
      lastError: null,
      ...syncChange,
    },
    remoteControl: {
      enabled: false,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;+15550001111',
      allowedHandles: [],
      triggerPrefix: '/ai',
      debounceMs: 2_000,
      targetAgent: 'chat',
      ...rcChange,
    },
    detectedSelfChats: [{ guid: 'iMessage;-;+15550001111', displayName: 'Me', handle: '+15550001111' }],
    sendsEnded: 0,
    ...change,
  };
}

function makeTool(name: string, input: unknown, output?: string, status = 'completed'): ToolEntry {
  return {
    kind: 'tool',
    ts: 1_700_000_000_000,
    endTs: 1_700_000_000_250,
    id: 'call-imsg-1',
    name,
    title: name,
    status,
    input: JSON.stringify(input),
    ...(output === undefined ? {} : { output }),
  } as ToolEntry;
}

function setInputValue(element: HTMLInputElement | HTMLTextAreaElement, value: string): void {
  const proto = element instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const desc = Object.getOwnPropertyDescriptor(proto, 'value');
  if (desc?.set === undefined) throw new Error('missing native value setter');
  act(() => {
    desc.set!.call(element, value);
    element.dispatchEvent(new Event('input', { bubbles: true }));
    element.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

async function mountRow(
  state: IMessageState,
  calls: ApiCall[] = [],
  routes: Record<string, unknown> = {},
  waitText: string = 'iMessage',
): Promise<RenderedPage> {
  restore = stubApi(
    { '/imessage': state, ...routes },
    { chat: { host: { ...READY_CHAT_HOST, imessage: state } }, onCall: (call) => calls.push(call) },
  );
  page = await renderPage(
    createElement(MemoryRouter, null, createElement('ul', null, createElement(IMessageRow))),
    (text) => text.includes(waitText) && !text.includes(IMESSAGE.checking),
  );
  return page;
}

function DraftHost(props: { conversationId: string; entry: ToolEntry; draft: IMessageDraftFields }): ReactElement {
  const drafts = useIMessageThreadDrafts(props.conversationId, true);
  return createElement(
    IMessageDraftsContext.Provider,
    { value: drafts },
    createElement(IMessageDraftCard, { entry: props.entry, draft: props.draft }),
  );
}

async function mountDraft(options: {
  imessage?: IMessageState;
  drafts?: Record<string, IMessageDraftRecord>;
  attachmentPath?: string | null;
  calls?: ApiCall[];
  routes?: Record<string, unknown>;
  until?: (text: string) => boolean;
}): Promise<RenderedPage> {
  const state = options.imessage ?? makeIMessage();
  const calls = options.calls ?? [];
  const attachment = options.attachmentPath === undefined ? '/tmp/receipt.pdf' : options.attachmentPath;
  const draftOut = formatDraftText({
    target: 'Alice',
    chatGuid: 'iMessage;-;+15551234567',
    handle: '+15551234567',
    recipient: 'Alice Smith',
    attachment,
  });
  const entry = makeTool(
    IMESSAGE_TOOL_NAMES.sendMessage,
    {
      chat_id_or_handle: 'Alice',
      text: 'See you at 7!',
      ...(attachment === null ? {} : { attachment_path: attachment }),
    },
    draftOut,
  );
  const draft = imessageDraftOf(entry);
  if (draft === null) throw new Error('expected draft fields');

  restore = stubApi(
    {
      '/imessage/conversations/conv-1/drafts': { drafts: options.drafts ?? {} },
      ...options.routes,
    },
    { chat: { host: { ...READY_CHAT_HOST, imessage: state } }, onCall: (call) => calls.push(call) },
  );

  page = await renderPage(
    createElement(MemoryRouter, null, createElement(DraftHost, { conversationId: 'conv-1', entry, draft })),
    options.until ?? ((text) => text.includes(IMESSAGE.draftTitle) && text.includes('Alice Smith')),
  );
  return page;
}

describe('Settings › Integrations: <IMessageRow />', () => {
  it('renders unavailable state cleanly with no setup toggle', async () => {
    const unavailable = makeIMessage(
      { status: 'unavailable', unavailableReason: 'not-macos' },
      { fullDiskAccess: 'unavailable', automation: 'unavailable', contacts: 'unavailable' },
    );
    const shown = await mountRow(unavailable, [], {}, IMESSAGE.statusUnavailableOs);
    expect(shown.text()).toContain(IMESSAGE.name);
    expect(shown.text()).toContain(IMESSAGE.statusUnavailableOs);
    expect(shown.container.querySelector('button[aria-expanded]')).toBeNull();
  });

  it('shows 3-step onboarding for needs-permissions and calls open & prompt routes', async () => {
    const calls: ApiCall[] = [];
    const needsPerms = makeIMessage(
      { status: 'needs-permissions' },
      {
        fullDiskAccess: 'denied',
        automation: 'not-determined',
        contacts: 'not-determined',
        messagesAppRunning: false,
        contactsViaAddressBook: true,
      },
    );
    const afterAutomation = makeIMessage(
      { status: 'needs-permissions' },
      {
        fullDiskAccess: 'denied',
        automation: 'granted',
        contacts: 'not-determined',
        messagesAppRunning: true,
        contactsViaAddressBook: true,
      },
    );
    const shown = await mountRow(
      needsPerms,
      calls,
      {
        'POST /imessage/permissions/open': needsPerms,
        'POST /imessage/permissions/prompt': afterAutomation,
      },
      IMESSAGE.openFullDisk,
    );

    expect(shown.text()).toContain(IMESSAGE.stepFullDiskTitle);
    expect(shown.text()).toContain(IMESSAGE.stepAutomationTitle);
    expect(shown.text()).toContain(IMESSAGE.stepContactsTitle);
    expect(shown.text()).toContain(IMESSAGE.stepContactsFallbackNote);

    const openFda = byRole(shown.container, 'button', IMESSAGE.openFullDisk);
    expect(openFda).not.toBeNull();
    await press(openFda!);
    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path === '/api/imessage/permissions/open'));
    expect(calls.find((c) => c.path === '/api/imessage/permissions/open')?.body).toEqual({
      pane: 'full-disk-access',
    });

    const allowAuto = byRole(shown.container, 'button', IMESSAGE.allowAutomation);
    expect(allowAuto).not.toBeNull();
    await press(allowAuto!);
    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path === '/api/imessage/permissions/prompt'));
    expect(calls.find((c) => c.path === '/api/imessage/permissions/prompt')?.body).toEqual({
      permission: 'automation',
    });
    await waitFor(() => shown.text().includes(IMESSAGE.permissionStatus.granted));
  });

  it('toggles Use in Chat, runs Sync now, and enables Remote control via iMessage when ready', async () => {
    const calls: ApiCall[] = [];
    const ready = makeIMessage({ useInChat: true, useInWork: false });
    const chatOff = makeIMessage({ useInChat: false, useInWork: false });
    const synced = makeIMessage({ useInChat: false }, {}, { chatCount: 15, messageCount: 410, contactCount: 50 });
    const rcEnabled = makeIMessage(
      { useInChat: false },
      {},
      { chatCount: 15, messageCount: 410, contactCount: 50 },
      { enabled: true },
    );

    const shown = await mountRow(
      ready,
      calls,
      {
        'PUT /imessage/switches': chatOff,
        'POST /imessage/sync': synced,
        'PUT /imessage/remote-control': rcEnabled,
      },
      '12 chats · 340 messages',
    );

    // Expand details via ConnectorToggle.
    const toggle = shown.container.querySelector<HTMLButtonElement>('button[aria-expanded]');
    expect(toggle).not.toBeNull();
    await press(toggle!);
    await waitFor(() => shown.text().includes(IMESSAGE.useInChat));
    expect(shown.text()).toContain('12 chats · 340 messages · 45 contacts');

    // Toggle Use in Chat -> PUT /imessage/switches.
    const chatSwitch = byRole(shown.container, 'switch', IMESSAGE.useInChat);
    expect(chatSwitch).not.toBeNull();
    await press(chatSwitch!);
    await waitFor(() => calls.some((c) => c.method === 'PUT' && c.path === '/api/imessage/switches'));
    expect(calls.find((c) => c.path === '/api/imessage/switches')?.body).toEqual({ useInChat: false });

    // Click Sync now -> POST /imessage/sync (no body).
    const syncBtn = byRole(shown.container, 'button', IMESSAGE.syncNow);
    expect(syncBtn).not.toBeNull();
    await press(syncBtn!);
    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path === '/api/imessage/sync'));
    expect(calls.find((c) => c.path === '/api/imessage/sync')?.body).toBeUndefined();
    await waitFor(() => shown.text().includes('15 chats · 410 messages · 50 contacts'));

    // Enable Remote control -> PUT /imessage/remote-control { enabled: true }.
    const rcSwitch = byRole(shown.container, 'switch', IMESSAGE.remoteEnable);
    expect(rcSwitch).not.toBeNull();
    await press(rcSwitch!);
    await waitFor(() => calls.some((c) => c.method === 'PUT' && c.path === '/api/imessage/remote-control'));
    expect(calls.find((c) => c.path === '/api/imessage/remote-control')?.body).toEqual({ enabled: true });
    await waitFor(() => shown.text().includes(IMESSAGE.remoteModeSelfOnly));
    expect(shown.text()).toContain(IMESSAGE.remoteGuardrailNote);
  });

  it('has no Allow button for a permission that is already allowed', async () => {
    const shown = await mountRow(makeIMessage(), [], {}, '12 chats · 340 messages');
    await press(shown.container.querySelector<HTMLButtonElement>('button[aria-expanded]')!);
    await waitFor(() => shown.text().includes(IMESSAGE.openAutomation));
    expect(byRole(shown.container, 'button', IMESSAGE.allowAutomation)).toBeNull();
    expect(byRole(shown.container, 'button', IMESSAGE.allowContacts)).toBeNull();
    expect(byRole(shown.container, 'button', IMESSAGE.openContacts)).not.toBeNull();
  });

  it('disables host-Mac-only controls during a remote session', async () => {
    const missing = { automation: 'not-determined', contacts: 'not-determined' } as const;
    const ready = makeIMessage({}, missing, {}, { enabled: true });
    const shown = await mountRow(ready, [], {}, '12 chats · 340 messages');

    // Push remote-session state before opening details.
    const remoteState = {
      isRemoteSession: true,
      active: { mode: 'remote-control', hostId: 'h_1', hostName: 'Mac Studio', hostAddress: null },
      savedHosts: [],
    } as unknown as RemoteState;
    act(() => {
      restore!.emitLive({ type: 'remote', state: remoteState } as never);
    });

    const toggle = shown.container.querySelector<HTMLButtonElement>('button[aria-expanded]');
    expect(toggle).not.toBeNull();
    await press(toggle!);
    await waitFor(() => shown.text().includes(IMESSAGE.openFullDisk));

    const openFda = byRole(shown.container, 'button', IMESSAGE.openFullDisk) as HTMLButtonElement | null;
    const allowAuto = byRole(shown.container, 'button', IMESSAGE.allowAutomation) as HTMLButtonElement | null;
    const allowContacts = byRole(shown.container, 'button', IMESSAGE.allowContacts) as HTMLButtonElement | null;
    const rcSwitch = byRole(shown.container, 'switch', IMESSAGE.remoteEnable) as HTMLButtonElement | null;
    const selfOnlyBtn = byRole(shown.container, 'button', IMESSAGE.remoteModeSelfOnly) as HTMLButtonElement | null;

    expect(openFda?.disabled).toBe(true);
    expect(allowAuto?.disabled).toBe(true);
    expect(allowContacts?.disabled).toBe(true);
    expect(rcSwitch?.disabled).toBe(true);
    expect(selfOnlyBtn?.disabled).toBe(true);
    expect(shown.text()).toContain('host Mac');
  });

  it('switches remote control to Allowlist and adds/removes handles via PUT /imessage/remote-control', async () => {
    const calls: ApiCall[] = [];
    const rcAllowlistEmpty = makeIMessage({}, {}, {}, { enabled: true, mode: 'allowlist', allowedHandles: [] });
    const rcAllowlistOne = makeIMessage(
      {},
      {},
      {},
      { enabled: true, mode: 'allowlist', allowedHandles: ['+15559990000'] },
    );

    const shown = await mountRow(
      rcAllowlistEmpty,
      calls,
      { 'PUT /imessage/remote-control': rcAllowlistOne },
      '12 chats · 340 messages',
    );
    await press(shown.container.querySelector<HTMLButtonElement>('button[aria-expanded]')!);
    await waitFor(() => shown.text().includes(IMESSAGE.remoteAllowlistEmpty));

    const handleInput = shown.container.querySelector<HTMLInputElement>(
      `input[placeholder="${IMESSAGE.remoteAllowlistPlaceholder}"]`,
    );
    expect(handleInput).not.toBeNull();
    setInputValue(handleInput!, '+15559990000');
    await press(byRole(shown.container, 'button', IMESSAGE.remoteAllowlistAdd)!);
    await waitFor(() => calls.some((c) => c.method === 'PUT' && c.path === '/api/imessage/remote-control'));
    expect(calls.find((c) => c.path === '/api/imessage/remote-control')?.body).toEqual({
      allowedHandles: ['+15559990000'],
    });
    await waitFor(() => shown.text().includes('+15559990000'));
  });
});

describe('Thread: <IMessageDraftCard />', () => {
  it('shows resolved contact name, handle, guid, editable text, and Undo cancels the 5 s countdown before RPC', async () => {
    const calls: ApiCall[] = [];
    const shown = await mountDraft({ calls });

    expect(shown.text()).toContain('Alice Smith');
    expect(shown.text()).toContain('+15551234567');
    expect(shown.text()).toContain('iMessage;-;+15551234567');
    expect(shown.text()).toContain('receipt.pdf');

    const textarea = shown.container.querySelector('textarea');
    expect(textarea?.value).toBe('See you at 7!');
    setInputValue(textarea!, 'Running 5 mins late!');

    const sendBtn = byRole(shown.container, 'button', IMESSAGE.send);
    expect(sendBtn).not.toBeNull();
    await press(sendBtn!);

    await waitFor(() => shown.text().includes('Sending in'));
    const undoBtn = byRole(shown.container, 'button', IMESSAGE.undo);
    expect(undoBtn).not.toBeNull();
    await press(undoBtn!);

    await waitFor(() => byRole(shown.container, 'button', IMESSAGE.send) !== null);
    expect(calls.some((c) => c.path.includes('/send'))).toBe(false);
    expect(shown.container.querySelector('textarea')?.value).toBe('Running 5 mins late!');
  });

  it('completes POST .../send after the 5 s countdown and shows Sent', async () => {
    const calls: ApiCall[] = [];
    const sentRecord: IMessageDraftRecord = {
      state: 'sent',
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      displayName: 'Alice Smith',
      text: 'Edited reply',
      attachmentPath: null,
      at: 1_700_000_010_000,
    };
    const shown = await mountDraft({
      calls,
      routes: {
        'POST /imessage/conversations/conv-1/drafts/call-imsg-1/send': {
          draft: sentRecord,
          imessage: makeIMessage({ sendsEnded: 1 }),
        },
      },
    });

    // Edit text and remove the attachment chip before sending.
    const textarea = shown.container.querySelector('textarea')!;
    setInputValue(textarea, 'Edited reply');
    const removeAttach = byRole(shown.container, 'button', IMESSAGE.removeAttachment);
    expect(removeAttach).not.toBeNull();
    await press(removeAttach!);
    expect(shown.text()).not.toContain('receipt.pdf');

    // Keep real timers flowing for waitFor/MessagePort while jumping Date.now() past the 5 s Undo window.
    const realNow = Date.now.bind(Date);
    let offset = 0;
    vi.spyOn(Date, 'now').mockImplementation(() => realNow() + offset);

    await press(byRole(shown.container, 'button', IMESSAGE.send)!);
    await waitFor(() => byRole(shown.container, 'button', IMESSAGE.undo) !== null);

    offset = 5_200;
    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path.endsWith('/send')), 2_000);

    const sendCall = calls.find((c) => c.method === 'POST' && c.path.endsWith('/send'));
    expect(sendCall?.body).toEqual({
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      displayName: 'Alice Smith',
      text: 'Edited reply',
    });

    await waitFor(() => shown.text().includes(IMESSAGE.badgeSent));
    expect(shown.text()).toContain('Sent to Alice Smith');
    expect(shown.text()).toContain('Edited reply');
  });

  it('calls POST .../discard and shows Discarded', async () => {
    const calls: ApiCall[] = [];
    const shown = await mountDraft({
      calls,
      routes: {
        'POST /imessage/conversations/conv-1/drafts/call-imsg-1/discard': {
          draft: { state: 'discarded', at: 1_700_000_020_000 },
          imessage: makeIMessage(),
        },
      },
    });

    await press(byRole(shown.container, 'button', IMESSAGE.discard)!);
    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path.endsWith('/discard')));
    expect(calls.find((c) => c.path.endsWith('/discard'))?.body).toBeUndefined();
    await waitFor(() => shown.text().includes(IMESSAGE.badgeDiscarded));
    expect(shown.text()).toContain(IMESSAGE.discardedLine);
  });

  it('shows Not confirmed for unknown delivery and calls POST .../not-sent on Mark as not sent', async () => {
    const calls: ApiCall[] = [];
    const unknownRecord: IMessageDraftRecord = {
      state: 'unknown',
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      displayName: 'Alice Smith',
      text: 'Did this send?',
      attachmentPath: null,
      at: 1_700_000_030_000,
    };
    const shown = await mountDraft({
      calls,
      drafts: { 'call-imsg-1': unknownRecord },
      routes: {
        'POST /imessage/conversations/conv-1/drafts/call-imsg-1/not-sent': { imessage: makeIMessage() },
      },
      until: (text) => text.includes(IMESSAGE.badgeUnknown),
    });

    expect(shown.text()).toContain(IMESSAGE.unknownLine);
    const markBtn = byRole(shown.container, 'button', IMESSAGE.markNotSent);
    expect(markBtn).not.toBeNull();
    await press(markBtn!);

    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path.endsWith('/not-sent')));
    expect(calls.find((c) => c.path.endsWith('/not-sent'))?.body).toBeUndefined();
    await waitFor(() => byRole(shown.container, 'button', IMESSAGE.send) !== null);
    expect(shown.container.querySelector('textarea')?.value).toBe('Did this send?');
  });

  it('shows Allow Automation prompt when automation is not-determined, and Open Automation link when denied', async () => {
    const calls: ApiCall[] = [];
    const notDet = makeIMessage({}, { automation: 'not-determined' });
    const shown = await mountDraft({
      imessage: notDet,
      calls,
      routes: { 'POST /imessage/permissions/prompt': makeIMessage() },
      until: (text) => text.includes(IMESSAGE.draftNoAutomation),
    });
    expect(shown.text()).toContain(IMESSAGE.draftNoAutomation);
    const allowBtn = byRole(shown.container, 'button', IMESSAGE.allowAutomation);
    expect(allowBtn).not.toBeNull();
    await press(allowBtn!);
    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path === '/api/imessage/permissions/prompt'));
    expect(calls.find((c) => c.path === '/api/imessage/permissions/prompt')?.body).toEqual({
      permission: 'automation',
    });

    page?.unmount();
    page = undefined;
    restore?.();
    restore = undefined;

    const denied = makeIMessage({}, { automation: 'denied' });
    const shownDenied = await mountDraft({
      imessage: denied,
      until: (text) => text.includes(IMESSAGE.openAutomation),
    });
    const link = byRole(shownDenied.container, 'link', IMESSAGE.openAutomation);
    expect(link).not.toBeNull();
    expect(link?.getAttribute('href')).toBe(IMESSAGE_SETTINGS_PATH);
  });
});

describe('Thread: <IMessageActivityRow />', () => {
  it('renders list_chats, get_messages, search_messages, and error rows cleanly', async () => {
    restore = stubApi({});

    const listEntry = makeTool(
      IMESSAGE_TOOL_NAMES.listChats,
      { query: 'Alice' },
      formatChatsText(
        [
          {
            guid: 'iMessage;-;+15551234567',
            name: 'Alice Smith',
            handle: '+15551234567',
            service: 'iMessage',
            isGroup: false,
            date: '2026-06-15 18:00',
            messages: 5,
            preview: 'Dinner at 7?',
          },
        ],
        'Alice',
      ),
    );
    const getEntry = makeTool(
      IMESSAGE_TOOL_NAMES.getMessages,
      { chat_id: 'iMessage;-;+15551234567' },
      [
        formatHistoryHead('iMessage;-;+15551234567', 'Alice Smith', 1, 1, false),
        '',
        formatHistoryMessage(
          {
            id: 'm1',
            from: 'Alice Smith',
            me: false,
            date: '2026-06-15 18:00',
            edited: false,
            retracted: false,
            attachments: [],
            text: 'Dinner at 7?',
          },
          1,
          1,
        ),
      ].join('\n'),
    );
    const searchEntry = makeTool(
      IMESSAGE_TOOL_NAMES.searchMessages,
      { query: 'dinner' },
      formatSearchHitsText('dinner', [
        {
          id: 'm1',
          chatGuid: 'iMessage;-;+15551234567',
          chatName: 'Alice Smith',
          from: 'Alice Smith',
          me: false,
          date: '2026-06-15 18:00',
          snippet: 'Dinner at 7?',
        },
      ]),
    );
    const errorEntry = makeTool(IMESSAGE_TOOL_NAMES.listChats, {}, formatErrorText('needs-permissions'));

    const parsed = [listEntry, getEntry, searchEntry, errorEntry].map((entry) => {
      const info = imessageCallOf(entry);
      if (info === null) throw new Error(`expected iMessage call for ${entry.name}`);
      return { entry, ...info };
    });

    page = await renderPage(
      createElement(
        MemoryRouter,
        null,
        createElement(
          'div',
          null,
          ...parsed.map((item, idx) =>
            createElement(IMessageActivityRow, {
              key: idx,
              entry: item.entry,
              call: item.call,
              result: item.result,
              live: false,
            }),
          ),
        ),
      ),
      (text) => text.includes(IMESSAGE.listedChats) && text.includes(IMESSAGE.searchedMessages),
    );

    const text = page.text();
    expect(text).toContain(IMESSAGE.listedChats);
    expect(text).toContain('1 chat');
    expect(text).toContain(IMESSAGE.readChat);
    expect(text).toContain('Alice Smith');
    expect(text).toContain('1 message');
    expect(text).toContain(IMESSAGE.searchedMessages);
    expect(text).toContain('dinner');
    expect(text).toContain('1 match');
    expect(text).toContain(IMESSAGE.listChatsFailed);
    expect(text).toContain(IMESSAGE.errors['needs-permissions']);
  });
});

describe('Command palette: imessage:settings', () => {
  it('registers imessage:settings navigating to /settings?section=integrations', () => {
    const visited: string[] = [];
    const commands = globalCommands({
      navigate: (to) => visited.push(to),
      device: 'this Mac',
      refresh: () => {},
      theme: 'system',
      setTheme: () => {},
      resetColors: () => {},
      resetFonts: () => {},
      openWhatsNew: () => {},
    });
    const cmd = commands.find((item) => item.id === 'imessage:settings');
    expect(cmd).toBeDefined();
    void cmd!.run();
    expect(visited).toEqual([IMESSAGE_SETTINGS_PATH]);
  });
});

describe('Composer `+` menu: iMessage panel', () => {
  it('shows iMessage in the composer menu when ready and hides it when unavailable', async () => {
    const ready = makeIMessage({ useInChat: true, useInWork: false });
    restore = stubApi({ '/providers': { keychain: 'ok', vanished: null, providers: [] } });
    page = await renderPage(
      createElement(
        MemoryRouter,
        null,
        createElement(ComposerMenu, {
          providers: READY_CHAT_HOST.providers,
          imessage: ready,
          mode: 'chat',
          attach: { open: () => {}, full: false },
          onCommands: () => {},
        }),
      ),
      () => document.querySelector('button[aria-label="Tools"]') !== null,
    );
    await press(document.querySelector<HTMLButtonElement>('button[aria-label="Tools"]')!);
    await waitFor(() => (document.body.textContent ?? '').includes(IMESSAGE.row));
    expect(document.body.textContent).toContain(IMESSAGE.row);
    expect(document.body.textContent).toContain(IMESSAGE.endOn);

    page.unmount();
    page = undefined;
    document.body.innerHTML = '';

    const unavailable = makeIMessage({ status: 'unavailable', unavailableReason: 'not-macos' });
    page = await renderPage(
      createElement(
        MemoryRouter,
        null,
        createElement(ComposerMenu, {
          providers: READY_CHAT_HOST.providers,
          imessage: unavailable,
          mode: 'chat',
          attach: { open: () => {}, full: false },
          onCommands: () => {},
        }),
      ),
      () => document.querySelector('button[aria-label="Tools"]') !== null,
    );
    await press(document.querySelector<HTMLButtonElement>('button[aria-label="Tools"]')!);
    await waitFor(() => (document.body.textContent ?? '').includes('Web search'));
    expect(document.body.textContent).not.toContain(IMESSAGE.row);
  });
});

describe('Mixed-version paired host compatibility', () => {
  it('renders <ChatThread> and <IMessageDraftCard> without throwing when host state omits imessage', async () => {
    const { imessage: _omitted, ...legacyHost } = READY_CHAT_HOST;
    const legacyState = legacyHost as unknown as ChatHostState;
    const draftOut = formatDraftText({
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      recipient: 'Alice Smith',
      attachment: null,
    });
    const draftEntry = makeTool(
      IMESSAGE_TOOL_NAMES.sendMessage,
      { chat_id_or_handle: 'Alice', text: 'Legacy host test' },
      draftOut,
    );
    const entries: TranscriptEntry[] = [
      { kind: 'user', ts: 1_700_000_000_000, text: 'hello legacy host', promptIndex: 0 },
      draftEntry,
      { kind: 'assistant', ts: 1_700_000_000_500, text: 'hi from older host' },
    ];

    restore = stubApi(
      { '/imessage/conversations/conv-legacy/drafts': { drafts: {} } },
      { chat: { host: legacyState } },
    );

    page = await renderPage(
      createElement(
        MemoryRouter,
        null,
        createElement(ChatThread, {
          mode: 'chat',
          conversationId: 'conv-legacy',
          entries,
          turns: [],
          turn: null,
          lastEnd: null,
        }),
      ),
      (text) => text.includes('hello legacy host') && text.includes('hi from older host'),
    );

    expect(page.text()).toContain('hello legacy host');
    expect(page.text()).toContain('hi from older host');
    expect(page.text()).toContain(IMESSAGE.draftTitle);
    expect(page.text()).toContain('Alice Smith');
  });
});

describe('WebAskCard source disclosure', () => {
  const makeWebInteraction = (readSources?: readonly ('gmail' | 'imessage')[]): WebInteraction => ({
    id: 'web-ask-1',
    kind: 'web',
    toolCallId: 'tool-web-1',
    openedAt: 1_700_000_000_000,
    tool: 'search',
    provider: 'exa',
    host: null,
    main: 'espresso hours',
    other: [],
    ...(readSources === undefined ? {} : { readSources }),
  });

  const openAlwaysStep = async (shown: RenderedPage, menuLabel: string): Promise<void> => {
    const moreBtn = byRole(shown.container, 'button', GMAIL.webAsk.more);
    expect(moreBtn).not.toBeNull();
    await press(moreBtn!);
    await waitFor(() => byRole(document.body, 'menuitem', menuLabel) !== null);
    await press(byRole(document.body, 'menuitem', menuLabel)!);
    await waitFor(() => shown.container.querySelector('[data-web-always]') !== null);
  };

  it('keeps existing Gmail copy verbatim when readSources is absent or gmail-only', async () => {
    restore = stubApi({});
    const composerRef = { current: null };
    for (const sources of [undefined, ['gmail'] as const]) {
      page = await renderPage(
        createElement(WebAskCard, {
          interaction: makeWebInteraction(sources),
          position: { index: 0, count: 1 },
          composerRef,
          onAnswer: async () => {},
        }),
        (text) => text.includes(GMAIL.webAsk.reasonSearch),
      );
      expect(page.text()).toContain(GMAIL.webAsk.reasonSearch);
      await openAlwaysStep(page, GMAIL.webAsk.alwaysMenu);
      expect(page.text()).toContain(GMAIL.webAsk.alwaysText);
      page.unmount();
      page = undefined;
      document.body.innerHTML = '';
    }
  });

  it('discloses iMessage consent copy and Ask before web search when readSources is imessage-only', async () => {
    restore = stubApi({});
    const composerRef = { current: null };
    page = await renderPage(
      createElement(WebAskCard, {
        interaction: makeWebInteraction(['imessage']),
        position: { index: 0, count: 1 },
        composerRef,
        onAnswer: async () => {},
      }),
      (text) => text.includes(IMESSAGE.webAsk.imessageOnly.reasonSearch),
    );
    expect(page.text()).toContain('iMessages');
    expect(page.text()).not.toContain(GMAIL.webAsk.reasonSearch);
    await openAlwaysStep(page, IMESSAGE.webAsk.imessageOnly.alwaysMenu);
    expect(page.text()).toContain(IMESSAGE.webAsk.imessageOnly.alwaysText);
    expect(page.text()).toContain('Ask before web search');
    expect(page.text()).toContain('Settings › Integrations › iMessage');
  });

  it('explicitly names both Gmail and iMessage in lead text and Always allow warning when both were read', async () => {
    restore = stubApi({});
    const composerRef = { current: null };
    page = await renderPage(
      createElement(WebAskCard, {
        interaction: makeWebInteraction(['gmail', 'imessage']),
        position: { index: 0, count: 1 },
        composerRef,
        onAnswer: async () => {},
      }),
      (text) => text.includes(IMESSAGE.webAsk.both.reasonSearch),
    );
    expect(page.text()).toContain('Gmail');
    expect(page.text()).toContain('iMessages');
    await openAlwaysStep(page, IMESSAGE.webAsk.both.alwaysMenu);
    expect(page.text()).toContain(IMESSAGE.webAsk.both.alwaysText);
    expect(page.text()).toContain('Gmail');
    expect(page.text()).toContain('iMessage');
  });
});
