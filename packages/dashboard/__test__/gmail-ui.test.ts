/**
 * Gmail in the page: the result-text copy stays byte-equal to the server's, both call shapes read, the draft card's
 * Send waits 5 s with Undo before it may reach the route, a browser sign-in ends only on its own outcome, and every
 * string that names the secret store names the platform's.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vite-plus/test';

import { DashboardApiError } from '../ui/src/lib/api.js';
import { CHAT } from '../ui/src/lib/chat-strings.js';
import { EXPORT } from '../ui/src/lib/export-strings.js';
import { formatDraftText, formatErrorText, formatSearchText } from '../ui/src/lib/gmail-result-text.js';
import { GMAIL } from '../ui/src/lib/gmail-strings.js';
import {
  doneFields,
  DRAFT_START,
  failureNeedsRecords,
  type DraftPhase,
  draftBlock,
  draftFailureOf,
  draftOf,
  draftStep,
  gmailCallOf,
  gmailMessageUrl,
  gmailSentUrl,
  parseGmailCall,
  secondsLeft,
  sendBody,
  senderName,
  UNDO_MS,
} from '../ui/src/lib/gmail-tools.js';
import type { GmailAccount, GmailState } from '../ui/src/lib/gmail-types.js';
import {
  type ConnectFlow,
  gmailPageView,
  gmailRow,
  settleFlow,
  startedFlow,
  storeText,
} from '../ui/src/lib/gmail-view.js';
import { IMAGES } from '../ui/src/lib/images/strings.js';
import { hostOs } from '../ui/src/lib/platform.js';
import { PROVIDERS } from '../ui/src/lib/providers-strings.js';
import type { TranscriptEntry } from '../ui/src/lib/types.js';

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

function tool(name: string, input: unknown, output?: string, status = 'completed'): ToolEntry {
  return {
    kind: 'tool',
    ts: 1,
    id: 'call-1',
    name,
    title: name,
    status,
    input: JSON.stringify(input),
    ...(output === undefined ? {} : { output }),
  } as ToolEntry;
}

const DANA = 'dana.lee@gmail.com';

function account(change: Partial<GmailAccount> = {}): GmailAccount {
  return {
    email: DANA,
    status: 'connected',
    canRead: true,
    canSend: true,
    checkedAt: 1,
    useInChat: true,
    useInWork: true,
    useInPersonal: false,
    addedAt: 1,
    ...change,
  };
}

function state(change: Partial<GmailState> = {}, one: Partial<GmailAccount> = {}): GmailState {
  return {
    status: 'connected',
    accounts: [account(one)],
    askBeforeWeb: true,
    signIn: null,
    lastSignIn: null,
    cleanupPending: false,
    sendsEnded: 0,
    ...change,
  };
}

const DRAFT = { to: 'sam@example.com', subject: 'Re: Design review', body: 'Thursday works.', threadId: 'abc123' };

describe('the result text the page reads', () => {
  it('is byte-equal to the server module', () => {
    const server = readFileSync(fileURLToPath(new URL('../src/chat/gmail/result-text.ts', import.meta.url)));
    const page = readFileSync(fileURLToPath(new URL('../ui/src/lib/gmail-result-text.ts', import.meta.url)));
    expect(page.equals(server)).toBe(true);
  });
});

describe('parseGmailCall: both call shapes', () => {
  it('reads a direct call, with and without the MCPTool wrapper', () => {
    expect(parseGmailCall('mlx_gmail__gmail_search', JSON.stringify({ query: 'is:unread' }))).toEqual({
      kind: 'search',
      query: 'is:unread',
    });
    expect(
      parseGmailCall(
        'mlx_gmail__gmail_read',
        JSON.stringify({ variant: 'MCPTool', tool_name: 'mlx_gmail__gmail_read', tool_input: { threadId: 't1' } }),
      ),
    ).toEqual({ kind: 'read', threadId: 't1' });
  });

  it('reads a use_tool call, with the tool input as an object or a JSON text', () => {
    const input = { variant: 'UseTool', tool_name: 'mlx_gmail__gmail_draft', tool_input: DRAFT };
    expect(parseGmailCall('use_tool', JSON.stringify(input))).toEqual({
      kind: 'draft',
      draft: { ...DRAFT, cc: '' },
    });
    const text = { ...input, tool_input: JSON.stringify({ ...DRAFT, cc: 'pat@example.com', threadId: undefined }) };
    expect(parseGmailCall('use_tool', JSON.stringify(text))).toEqual({
      kind: 'draft',
      draft: { ...DRAFT, cc: 'pat@example.com', threadId: null },
    });
  });

  it('refuses other tools, mismatched names and inputs that do not fit', () => {
    expect(parseGmailCall('mlx_web__web_search', JSON.stringify({ query: 'q' }))).toBeNull();
    expect(
      parseGmailCall(
        'mlx_gmail__gmail_search',
        JSON.stringify({ variant: 'MCPTool', tool_name: 'mlx_gmail__gmail_read', tool_input: { query: 'q' } }),
      ),
    ).toBeNull();
    expect(parseGmailCall('mlx_gmail__gmail_search', JSON.stringify({ query: '  ' }))).toBeNull();
    expect(parseGmailCall('mlx_gmail__gmail_draft', JSON.stringify({ to: 'a@b.c', subject: 's' }))).toBeNull();
    expect(parseGmailCall('mlx_gmail__gmail_draft', JSON.stringify({ ...DRAFT, threadId: 7 }))).toBeNull();
    expect(
      parseGmailCall('use_tool', JSON.stringify({ variant: 'Other', tool_name: 'mlx_gmail__gmail_read' })),
    ).toBeNull();
  });

  it('keeps a result only when it answers the call', () => {
    const search = formatSearchText('is:unread', [
      {
        account: null,
        id: 'm1',
        threadId: 't1',
        unread: true,
        from: 'Sam <sam@example.com>',
        to: 'me',
        date: '2026-12-01 09:00',
        subject: 'Hi',
        snippet: 'x',
      },
    ]);
    const searched = gmailCallOf(tool('mlx_gmail__gmail_search', { query: 'is:unread' }, search));
    expect(searched?.result).toMatchObject({ kind: 'search', results: [{ id: 'm1', unread: true }] });
    expect(gmailCallOf(tool('mlx_gmail__gmail_read', { threadId: 't1' }, search))?.result).toBeNull();
    expect(gmailCallOf(tool('mlx_gmail__gmail_read', { threadId: 't1' }, formatErrorText('offline')))?.result).toEqual({
      kind: 'error',
      code: 'offline',
      sentence: expect.any(String),
      accounts: [],
    });
  });

  it('draws a draft card only for a draft call that did not fail', () => {
    expect(draftOf(tool('mlx_gmail__gmail_draft', DRAFT, formatDraftText()))).toEqual({
      fields: { ...DRAFT, cc: '' },
      from: null,
    });
    expect(draftOf(tool('mlx_gmail__gmail_draft', DRAFT, formatDraftText(DANA)))?.from).toBe(DANA);
    expect(draftOf(tool('mlx_gmail__gmail_draft', DRAFT))).not.toBeNull();
    expect(draftOf(tool('mlx_gmail__gmail_draft', DRAFT, formatErrorText('needs-token')))).toBeNull();
    expect(draftOf(tool('mlx_gmail__gmail_draft', DRAFT, undefined, 'failed'))).toBeNull();
    expect(draftOf(tool('mlx_gmail__gmail_search', { query: 'q' }))).toBeNull();
  });

  it('names a sender by its display name', () => {
    expect(senderName('Sam Ortiz <sam@example.com>')).toBe('Sam Ortiz');
    expect(senderName('"Ortiz, Sam" <sam@example.com>')).toBe('Ortiz, Sam');
    expect(senderName('sam@example.com')).toBe('sam@example.com');
    expect(senderName('<sam@example.com>')).toBe('<sam@example.com>');
  });
});

describe('the draft card: Send, 5 s Undo, then the route', () => {
  const run = (events: Parameters<typeof draftStep>[1][]): DraftPhase => events.reduce(draftStep, DRAFT_START);

  it('a sent card shows what was sent, not the model draft', () => {
    const model = { to: 'sam@example.com', cc: '', subject: 'Draft', body: 'Model text', threadId: 't1' };
    const sent = { state: 'sent' as const, account: DANA, messageId: 'm1', threadId: 't1', at: 1 };
    expect(
      doneFields(model, { ...sent, to: 'kim@example.com', cc: 'lee@example.com', subject: 'Mine', body: 'My text' }),
    ).toEqual({ to: 'kim@example.com', cc: 'lee@example.com', subject: 'Mine', body: 'My text', threadId: 't1' });
    expect(doneFields(model, { ...sent, to: 'kim@example.com' })).toEqual({ ...model, to: 'kim@example.com' });
    expect(doneFields(model, { state: 'discarded', at: 1 })).toBe(model);
  });

  it('reaches sending only after the full countdown', () => {
    const counting = run([{ type: 'send', now: 1000 }]);
    expect(counting).toEqual({ kind: 'counting', startedAt: 1000 });
    expect(draftStep(counting, { type: 'tick', now: 1000 + UNDO_MS - 1 })).toBe(counting);
    expect(draftStep(counting, { type: 'tick', now: 1000 + UNDO_MS })).toEqual({ kind: 'sending' });
  });

  it('Undo before the end keeps the draft, and a late tick does nothing', () => {
    const undone = run([{ type: 'send', now: 0 }, { type: 'undo' }, { type: 'tick', now: UNDO_MS * 2 }]);
    expect(undone).toEqual(DRAFT_START);
  });

  it('a second Send while counting does not restart the clock', () => {
    expect(
      run([
        { type: 'send', now: 0 },
        { type: 'send', now: 3000 },
      ]),
    ).toEqual({ kind: 'counting', startedAt: 0 });
  });

  it('a failed send keeps the draft with its reason, and Try again counts down again', () => {
    const failed = run([
      { type: 'send', now: 0 },
      { type: 'tick', now: UNDO_MS },
      { type: 'failed', failure: 'unreachable' },
    ]);
    expect(failed).toEqual({ kind: 'editing', failure: 'unreachable' });
    expect(draftStep(failed, { type: 'send', now: 9000 })).toEqual({ kind: 'counting', startedAt: 9000 });
  });

  it('a record from the server wins over any local phase', () => {
    const record = {
      state: 'sent',
      account: DANA,
      messageId: 'm',
      threadId: 't',
      to: 'sam@example.com',
      at: 5,
    } as const;
    expect(
      run([
        { type: 'send', now: 0 },
        { type: 'record', record },
      ]),
    ).toEqual({ kind: 'done', record });
    expect(draftStep({ kind: 'done', record }, { type: 'send', now: 1 })).toEqual({ kind: 'done', record });
  });

  it('Discard runs only from editing, and its failure keeps the draft', () => {
    expect(run([{ type: 'discard' }])).toEqual({ kind: 'discarding' });
    expect(run([{ type: 'send', now: 0 }, { type: 'discard' }])).toEqual({ kind: 'counting', startedAt: 0 });
    expect(run([{ type: 'discard' }, { type: 'failed', failure: 'failed' }])).toEqual({
      kind: 'editing',
      failure: 'failed',
    });
  });

  it('a Send that may have reached Gmail is never sent again from the card; only Mark as not sent opens it', () => {
    const unknown = {
      state: 'unknown',
      account: DANA,
      to: 'sam@example.com',
      cc: '',
      subject: 'S',
      body: 'B',
      at: 5,
    } as const;
    // The lost answer: the card reads the records, and the unknown record is its state.
    const lost = run([
      { type: 'send', now: 0 },
      { type: 'tick', now: UNDO_MS },
      { type: 'failed', failure: 'delivery-unknown' },
    ]);
    expect(lost).toEqual({ kind: 'editing', failure: 'delivery-unknown' });
    expect(failureNeedsRecords('delivery-unknown')).toBe(true);
    const done = draftStep(lost, { type: 'record', record: unknown });
    expect(done).toEqual({ kind: 'done', record: unknown });
    expect(draftStep(done, { type: 'send', now: 1 })).toBe(done);
    expect(draftStep(done, { type: 'discard' })).toBe(done);
    const reopening = draftStep(done, { type: 'reopen' });
    expect(reopening).toEqual({ kind: 'reopening', record: unknown });
    // The same record read again while the route runs keeps the phase.
    expect(draftStep(reopening, { type: 'record', record: unknown })).toBe(reopening);
    expect(draftStep(reopening, { type: 'failed', failure: 'failed' })).toEqual(done);
    expect(draftStep(reopening, { type: 'reopened' })).toEqual(DRAFT_START);
    // Mark as not sent is only for an unknown record.
    const sent = { state: 'sent', account: DANA, messageId: 'm', threadId: 't', to: 'sam@example.com', at: 5 } as const;
    expect(draftStep({ kind: 'done', record: sent }, { type: 'reopen' })).toEqual({ kind: 'done', record: sent });
    expect(doneFields({ ...DRAFT, cc: '', subject: 'model' }, unknown)).toMatchObject({ subject: 'S', body: 'B' });
  });

  it('reads the new conflict reasons of a draft', () => {
    expect(draftFailureOf(new DashboardApiError(409, 'E_CONFLICT', 'x', 'delivery-unknown'))).toBe('delivery-unknown');
    expect(draftFailureOf(new DashboardApiError(409, 'E_CONFLICT', 'x', 'discarding'))).toBe('discarding');
    expect(failureNeedsRecords('discarding')).toBe(true);
  });

  it('counts whole seconds down from 5', () => {
    const counting: DraftPhase = { kind: 'counting', startedAt: 0 };
    expect(secondsLeft(counting, 0)).toBe(5);
    expect(secondsLeft(counting, 1)).toBe(5);
    expect(secondsLeft(counting, 1000)).toBe(4);
    expect(secondsLeft(counting, 4999)).toBe(1);
    expect(secondsLeft(counting, 5000)).toBe(0);
    expect(secondsLeft(DRAFT_START, 0)).toBe(0);
  });

  it('reads the refusal reason of a send, and anything else as failed', () => {
    expect(draftFailureOf(new DashboardApiError(409, 'E_CONFLICT', 'x', 'read-only'))).toBe('read-only');
    expect(draftFailureOf(new DashboardApiError(409, 'E_CONFLICT', 'x', 'made-up'))).toBe('failed');
    expect(draftFailureOf(new Error('port closed'))).toBe('failed');
  });

  it('sends the fields as the person left them, from the account of the draft', () => {
    expect(sendBody(DANA, { ...DRAFT, cc: '  ', to: ' sam@example.com ' })).toEqual({
      account: DANA,
      to: 'sam@example.com',
      subject: DRAFT.subject,
      body: DRAFT.body,
      threadId: 'abc123',
    });
    expect(sendBody(DANA, { ...DRAFT, cc: 'pat@example.com', threadId: null })).toEqual({
      account: DANA,
      to: 'sam@example.com',
      cc: 'pat@example.com',
      subject: DRAFT.subject,
      body: DRAFT.body,
    });
  });

  it('blocks Send by the live state of the draft account: read only asks for sending, access ended for Connect', () => {
    expect(draftBlock(null, DANA)).toBeNull();
    expect(draftBlock(state(), DANA)).toBeNull();
    expect(draftBlock(state({}, { canSend: false }), DANA)).toEqual({ kind: 'read-only', account: DANA });
    expect(draftBlock(state({ status: 'access-ended' }, { status: 'access-ended' }), DANA)).toEqual({
      kind: 'ended',
      account: DANA,
    });
    expect(draftBlock(state({ status: 'connecting', accounts: [] }), null)).toEqual({
      kind: 'not-connected',
      account: null,
    });
    expect(draftBlock(state({ status: 'keychain-error' }, { status: 'keychain-error' }), DANA)).toEqual({
      kind: 'keychain',
    });
  });

  it('opens Gmail in the draft account by authuser, never by an address in the path', () => {
    expect(gmailMessageUrl('1a27974e307678dd', 'pat+work@example.com')).toBe(
      'https://mail.google.com/mail/?authuser=pat%2Bwork%40example.com#all/1a27974e307678dd',
    );
    expect(gmailSentUrl('pat@example.com')).toBe('https://mail.google.com/mail/?authuser=pat%40example.com#sent');
    expect(gmailMessageUrl('abc', null)).toBe('https://mail.google.com/mail/u/0/#all/abc');
    expect(gmailSentUrl(null)).toBe('https://mail.google.com/mail/u/0/#sent');
  });
});

describe('the page and the Tools row', () => {
  it('splits connected into readable and no read access', () => {
    expect(gmailPageView(state())).toBe('connected');
    expect(gmailPageView(state({}, { canSend: false }))).toBe('connected');
    expect(gmailPageView(state({}, { canRead: false }))).toBe('no-read');
    expect(gmailPageView(state({ status: 'access-ended' }, { status: 'access-ended' }))).toBe('access-ended');
  });

  it('shows the switch of the composer mode, and hides the row with no Google sign-in', () => {
    expect(gmailRow(state({}, { useInChat: true, useInWork: false }), 'chat')).toMatchObject({ end: 'On', on: true });
    expect(gmailRow(state({}, { useInChat: true, useInWork: false }), 'work')).toMatchObject({ end: 'Off', on: false });
    expect(gmailRow(state({ status: 'not-connected', accounts: [] }), 'chat')).toMatchObject({
      end: GMAIL.endNotConnected,
      switchable: false,
    });
    expect(gmailRow(state({}, { canRead: false }), 'chat')).toMatchObject({ endTone: 'warning', switchable: false });
    expect(gmailRow(state({ status: 'unavailable' }), 'chat')).toBeNull();
  });
});

describe('a browser sign-in ends only on its own outcome', () => {
  const waiting: ConnectFlow = {
    phase: 'waiting',
    purpose: 'connect',
    account: null,
    authUrl: 'https://a',
    startedAt: 100,
  };

  it('closes on connected and names the account', () => {
    const next = settleFlow(
      waiting,
      state({ lastSignIn: { purpose: 'connect', outcome: 'connected', account: DANA, at: 150 } }),
    );
    expect(next).toEqual({ flow: { phase: 'closed' }, done: { kind: 'connected', email: DANA } });
  });

  it('keeps waiting while the sign-in is open, or the last end is older or of the other purpose', () => {
    const open = state({
      signIn: { purpose: 'connect', account: null, authUrl: 'https://a', startedAt: 100, expiresAt: 400 },
    });
    expect(settleFlow(waiting, open).flow).toBe(waiting);
    const older = state({ lastSignIn: { purpose: 'connect', outcome: 'timed-out', account: null, at: 99 } });
    expect(settleFlow(waiting, older).flow).toBe(waiting);
    const other = state({ lastSignIn: { purpose: 'allow-send', outcome: 'refused', account: DANA, at: 200 } });
    expect(settleFlow(waiting, other).flow).toBe(waiting);
  });

  it('shows timed out, refused and blocked in place, and closes on cancelled', () => {
    for (const outcome of ['timed-out', 'refused', 'blocked', 'failed'] as const) {
      const next = settleFlow(waiting, state({ lastSignIn: { purpose: 'connect', outcome, account: null, at: 100 } }));
      expect(next).toEqual({ flow: { phase: 'ended', purpose: 'connect', account: null, outcome }, done: null });
    }
    const cancelled = settleFlow(
      waiting,
      state({ lastSignIn: { purpose: 'connect', outcome: 'cancelled', account: null, at: 100 } }),
    );
    expect(cancelled).toEqual({ flow: { phase: 'closed' }, done: { kind: 'cancelled' } });
  });

  it('follows a newer sign-in of the same purpose', () => {
    const newer = state({
      signIn: { purpose: 'connect', account: null, authUrl: 'https://b', startedAt: 300, expiresAt: 600 },
    });
    expect(settleFlow(waiting, newer).flow).toEqual({ ...waiting, authUrl: 'https://b', startedAt: 300 });
  });

  it('takes its start from the reply, or else only a newer end than the last known one', () => {
    const reply = state({
      signIn: { purpose: 'allow-send', account: DANA, authUrl: 'https://c', startedAt: 500, expiresAt: 800 },
      lastSignIn: { purpose: 'allow-send', outcome: 'refused', account: DANA, at: 400 },
    });
    expect(startedFlow('allow-send', DANA, 'https://c', reply)).toMatchObject({ startedAt: 500 });
    expect(startedFlow('connect', null, 'https://c', reply)).toMatchObject({ startedAt: 401 });
  });
});

describe('the secret store has the platform name', () => {
  it('detects the platform', () => {
    expect(hostOs({ userAgentData: { platform: 'macOS' } })).toBe('mac');
    expect(hostOs({ userAgentData: { platform: 'Windows' } })).toBe('windows');
    expect(hostOs({ platform: 'Win32' })).toBe('windows');
    expect(hostOs({ platform: 'Linux x86_64' })).toBe('linux');
    expect(hostOs({ userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' })).toBe('windows');
  });

  it('names it in every string that names it', () => {
    expect(storeText(GMAIL.description, {}, 'mac')).toContain('the macOS Keychain.');
    expect(storeText(GMAIL.description, {}, 'windows')).toContain('the Windows Credential Manager.');
    expect(storeText(GMAIL.description, {}, 'linux')).toContain('the system keyring.');
    expect(storeText(GMAIL.keychainTitle, {}, 'linux')).toBe('The system keyring cannot be reached');
    expect(storeText(GMAIL.endKeychain, {}, 'windows')).toBe('Credential Manager error');
    expect(storeText(GMAIL.deviceText, {}, 'mac')).toBe(
      'It goes between this Mac and Google. The local model reads it on this Mac.',
    );
    expect(storeText(GMAIL.deviceText, {}, 'windows')).toContain('between this PC and Google');
    expect(storeText(GMAIL.deviceText, {}, 'linux')).toContain('reads it on this computer.');
    expect(storeText(GMAIL.workText, {}, 'linux')).toContain('the sign-in stays in the system keyring.');
    expect(storeText(GMAIL.routeDevice, {}, 'mac')).toBe('This Mac');
    expect(storeText(GMAIL.routeDevice, {}, 'windows')).toBe('This PC');
    expect(storeText(GMAIL.routeDevice, {}, 'linux')).toBe('This computer');
    const values = (value: unknown): string[] =>
      typeof value === 'string'
        ? [value]
        : typeof value === 'object' && value !== null
          ? Object.values(value).flatMap(values)
          : [];
    for (const text of values(GMAIL)) expect(text.toLowerCase()).not.toContain('keychain');
    // The other pages: no sentence names the Mac's own words to a Windows or Linux user.
    for (const text of [CHAT, PROVIDERS, EXPORT, IMAGES].flatMap(values)) {
      for (const word of ['this Mac', 'This Mac', 'Keychain', 'Finder']) expect(text).not.toContain(word);
    }
    expect(storeText(PROVIDERS.leavesTitle, {}, 'mac')).toBe('What leaves this Mac');
    expect(storeText(PROVIDERS.leavesTitle, {}, 'windows')).toBe('What leaves this PC');
    expect(storeText(PROVIDERS.keychainTitle, {}, 'mac')).toBe('The Keychain cannot be reached');
    expect(storeText(EXPORT.reveal, {}, 'mac')).toBe('Show in Finder');
    expect(storeText(EXPORT.reveal, {}, 'windows')).toBe('Show in File Explorer');
  });
});
