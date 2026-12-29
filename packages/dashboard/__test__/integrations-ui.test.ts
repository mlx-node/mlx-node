/**
 * Pure rules of Settings, Integrations: the Gmail, GitHub and 1Password rows, and which sign-ins the shell's dialog
 * shows.
 */

import { describe, expect, expectTypeOf, it } from 'vite-plus/test';

import * as ServerOp from '../src/onepassword/types.js';
import { fill } from '../ui/src/lib/chat-strings.js';
import type { GhAuthState } from '../ui/src/lib/github-types.js';
import { GMAIL } from '../ui/src/lib/gmail-strings.js';
import type { GmailAccount, GmailState } from '../ui/src/lib/gmail-types.js';
import { type ConnectFlow, dialogShows, outcomeText, storeText } from '../ui/src/lib/gmail-view.js';
import { INTEGRATIONS } from '../ui/src/lib/integrations-strings.js';
import {
  githubHead,
  githubRowModel,
  gmailChecks,
  gmailRowModel,
  onePasswordAppName,
  onePasswordCurrent,
  onePasswordRemoteModel,
  onePasswordRowModel,
  PROGRESS_STARTING,
  PROGRESS_WAITING,
  signInChecks,
} from '../ui/src/lib/integrations-view.js';
import * as PageOp from '../ui/src/lib/onepassword-types.js';
import { SETTINGS } from '../ui/src/lib/settings-strings.js';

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

function gmail(change: Partial<GmailState> = {}, one: Partial<GmailAccount> = {}): GmailState {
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

const CLOSED: ConnectFlow = { phase: 'closed' };
const OPEN = {
  purpose: 'connect',
  account: null,
  authUrl: 'https://accounts.google.com/o',
  startedAt: 5,
  expiresAt: 300_005,
} as const;

describe('the shell dialog shows only sign-ins the Gmail row did not start', () => {
  const waiting: ConnectFlow = {
    phase: 'waiting',
    purpose: 'connect',
    account: null,
    authUrl: OPEN.authUrl,
    startedAt: 5,
  };
  const ended: ConnectFlow = { phase: 'ended', purpose: 'connect', account: null, outcome: 'timed-out' };

  it('opens for the Tools menu, the palette and the draft card', () => {
    expect(dialogShows(waiting, 'dialog')).toBe(true);
    expect(dialogShows(ended, 'dialog')).toBe(true);
    expect(dialogShows({ phase: 'starting', purpose: 'allow-send', account: DANA }, 'dialog')).toBe(true);
  });

  it('stays closed for a sign-in started in Settings, Integrations, and with no sign-in', () => {
    expect(dialogShows(waiting, 'inline')).toBe(false);
    expect(dialogShows(ended, 'inline')).toBe(false);
    expect(dialogShows(CLOSED, 'dialog')).toBe(false);
  });
});

describe('the Gmail row', () => {
  const NONE: Partial<GmailState> = { status: 'not-connected', accounts: [] };

  it('has no action in a build with no Google sign-in, whatever the flow', () => {
    const row = gmailRowModel(
      gmail({ status: 'unavailable', accounts: [] }),
      { phase: 'starting', purpose: 'connect', account: null },
      'inline',
    );
    expect(row.line).toEqual({ text: INTEGRATIONS.gmail.unavailable, tone: 'quiet' });
    expect(row.action).toEqual({ kind: 'none' });
    expect(row.details).toBe('none');
  });

  it('offers Connect when not connected', () => {
    const row = gmailRowModel(gmail(NONE), CLOSED, 'dialog');
    expect(row.line).toEqual({ text: INTEGRATIONS.gmail.notConnected, tone: 'quiet' });
    expect(row.action).toEqual({ kind: 'connect' });
    expect(row.progress).toBeNull();
  });

  it('shows its own sign-in inline: starting, then waiting with the link, with Cancel and the hairline', () => {
    const state = gmail(NONE);
    const starting = gmailRowModel(state, { phase: 'starting', purpose: 'connect', account: null }, 'inline');
    expect(starting.line).toEqual({ text: GMAIL.dialogStarting, tone: 'live' });
    expect(starting.progress).toBe(PROGRESS_STARTING);
    expect(starting.signIn).toEqual({ purpose: 'connect', account: null, authUrl: null, local: true });
    const waiting = gmailRowModel(
      gmail({ status: 'connecting', accounts: [], signIn: OPEN }),
      { phase: 'waiting', purpose: 'connect', account: null, authUrl: OPEN.authUrl, startedAt: 5 },
      'inline',
    );
    expect(waiting.line).toEqual({ text: GMAIL.connectingTitle, tone: 'live' });
    expect(waiting.action).toEqual({ kind: 'cancel' });
    expect(waiting.progress).toBe(PROGRESS_WAITING);
    expect(waiting.details).toBe('connecting');
    expect(waiting.signIn).toEqual({ purpose: 'connect', account: null, authUrl: OPEN.authUrl, local: true });
  });

  it('shows every shown outcome of its own sign-in as an error line with Retry of the same purpose', () => {
    const state = gmail(NONE);
    for (const outcome of ['timed-out', 'refused', 'blocked', 'keychain', 'failed'] as const) {
      const row = gmailRowModel(state, { phase: 'ended', purpose: 'connect', account: null, outcome }, 'inline');
      expect(row.line).toEqual({ text: outcomeText(outcome, null), tone: 'error' });
      expect(row.action).toEqual({ kind: 'retry', purpose: 'connect' });
    }
    // With accounts, the outcome shows in the block of its account, and the row keeps its toggle.
    const wrong = gmailRowModel(
      gmail(),
      { phase: 'ended', purpose: 'allow-send', account: DANA, outcome: 'wrong-account' },
      'inline',
    );
    expect(wrong.slot).toEqual({
      account: DANA,
      signIn: null,
      outcome: { text: outcomeText('wrong-account', DANA), purpose: 'allow-send' },
    });
    expect(wrong.action).toEqual({ kind: 'toggle', ok: true });
    const refused = gmailRowModel(
      state,
      { phase: 'refused', purpose: 'connect', account: null, message: GMAIL.startFailed },
      'inline',
    );
    expect(refused.line).toEqual({ text: GMAIL.startFailed, tone: 'error' });
  });

  it('leaves a sign-in the dialog shows to the live state: connecting while open, no outcome line', () => {
    const waiting: ConnectFlow = {
      phase: 'waiting',
      purpose: 'connect',
      account: null,
      authUrl: OPEN.authUrl,
      startedAt: 5,
    };
    const open = gmailRowModel(gmail({ status: 'connecting', accounts: [], signIn: OPEN }), waiting, 'dialog');
    expect(open.action).toEqual({ kind: 'cancel' });
    expect(open.signIn).toEqual({ purpose: 'connect', account: null, authUrl: OPEN.authUrl, local: true });
    const ended = gmailRowModel(
      gmail(NONE),
      { phase: 'ended', purpose: 'connect', account: null, outcome: 'refused' },
      'dialog',
    );
    expect(ended.action).toEqual({ kind: 'connect' });
  });

  it('shows a sign-in open in another window as connecting, without this window reopening it', () => {
    const row = gmailRowModel(gmail({ status: 'connecting', accounts: [], signIn: OPEN }), CLOSED, 'dialog');
    expect(row.details).toBe('connecting');
    expect(row.signIn).toEqual({ purpose: 'connect', account: null, authUrl: OPEN.authUrl, local: false });
  });

  it('names the account when connected, read only after it, behind the Connected toggle', () => {
    const full = gmailRowModel(gmail(), CLOSED, 'dialog');
    expect(full.line).toEqual({ text: DANA, tone: 'quiet' });
    expect(full.action).toEqual({ kind: 'toggle', ok: true });
    expect(full.details).toBe('accounts');
    const readOnly = gmailRowModel(gmail({}, { canSend: false }), CLOSED, 'dialog');
    expect(readOnly.line.text).toBe(`${DANA} · ${GMAIL.menuReadOnly}`);
    expect(readOnly.details).toBe('accounts');
    const two = gmailRowModel(
      gmail({ accounts: [account(), account({ email: 'sam@example.com' })] }),
      CLOSED,
      'dialog',
    );
    expect(two.line.text).toBe(`${DANA} and 1 more`);
  });

  it('says which account needs a sign-in again, or cannot be read, in the warning tone', () => {
    const ended = gmailRowModel(gmail({ status: 'access-ended' }, { status: 'access-ended' }), CLOSED, 'dialog');
    expect(ended.line).toEqual({ text: fill(GMAIL.needsSignIn, { email: DANA }), tone: 'warning' });
    expect(ended.action).toEqual({ kind: 'toggle', ok: false });
    const noRead = gmailRowModel(gmail({}, { canRead: false }), CLOSED, 'dialog');
    expect(noRead.line).toEqual({ text: fill(GMAIL.noReadAccount, { email: DANA }), tone: 'warning' });
  });

  it('keeps the account and its details when the secret store does not answer, with no Connect', () => {
    const row = gmailRowModel(gmail({ status: 'keychain-error' }, { status: 'keychain-error' }), CLOSED, 'dialog');
    expect(row.line).toEqual({ text: storeText(GMAIL.keychainTitle), tone: 'warning' });
    expect(row.action).toEqual({ kind: 'toggle', ok: false });
    expect(row.details).toBe('accounts');
  });

  it('lists what the account may do, and what a sign-in asks for', () => {
    expect(gmailChecks(account())).toEqual([INTEGRATIONS.gmail.checkRead, INTEGRATIONS.gmail.checkSend]);
    expect(gmailChecks(account({ canSend: false }))).toEqual([INTEGRATIONS.gmail.checkRead]);
    expect(signInChecks('connect')).toEqual([INTEGRATIONS.gmail.canRead, INTEGRATIONS.gmail.canSend]);
    expect(signInChecks('allow-send')).toEqual([INTEGRATIONS.gmail.canRead, INTEGRATIONS.gmail.canSend]);
  });

  it('says Disconnect is not finished, and offers to finish it in place of Connect', () => {
    const row = gmailRowModel(gmail({ ...NONE, cleanupPending: true }), CLOSED, 'dialog');
    expect(row.action).toEqual({ kind: 'finish-disconnect' });
    expect(row.notice).toBe(INTEGRATIONS.gmail.cleanupPending);
    expect(gmailRowModel(gmail(NONE), CLOSED, 'dialog').notice).toBeUndefined();
  });
});

function gh(change: Partial<GhAuthState>): GhAuthState {
  return {
    kind: 'signed-in',
    reason: null,
    login: 'octo',
    path: '/opt/homebrew/bin/gh',
    version: '2.105.0',
    checkedAt: 1,
    ...change,
  };
}

describe('the GitHub row', () => {
  const GH = SETTINGS.github;

  it('shimmers while the first check runs, and says the app did not answer when it failed', () => {
    expect(githubRowModel(undefined, false, false)).toEqual({
      key: 'loading',
      line: { text: INTEGRATIONS.checking, tone: 'live' },
      action: 'none',
      details: 'none',
    });
    const failed = githubRowModel(undefined, true, false);
    expect(failed.line).toEqual({ text: GH.sentences.unreachable, tone: 'error' });
    expect(failed.action).toBe('recheck');
  });

  it('names the account and host when signed in, behind the toggle; a Recheck only changes the line', () => {
    const row = githubRowModel(gh({}), false, false);
    expect(row.line).toEqual({ text: 'octo · github.com', tone: 'quiet' });
    expect(row.action).toBe('toggle');
    expect(row.details).toBe('account');
    const checking = githubRowModel(gh({}), false, true);
    expect(checking.line).toEqual({ text: INTEGRATIONS.checking, tone: 'live' });
    expect(checking.action).toBe('toggle');
  });

  it('shows the sentence with Recheck and open details when gh cannot be used; failed checks are errors', () => {
    const out = githubRowModel(gh({ kind: 'signed-out', reason: 'no-account', login: null }), false, false);
    expect(out.line).toEqual({ text: GH.sentences.noAccount, tone: 'quiet' });
    expect(out.action).toBe('recheck');
    expect(out.details).toBe('fix');
    const missing = githubRowModel(gh({ kind: 'not-installed', login: null, path: null }), false, false);
    expect(missing.line.text).toBe(GH.sentences.notInstalled);
    const failed = githubRowModel(gh({ kind: 'error', reason: 'failed' }), false, false);
    expect(failed.line).toEqual({ text: GH.sentences.failed, tone: 'error' });
  });

  it('keeps the command or link of each state', () => {
    expect(githubHead(gh({})).extra).toBeNull();
    expect(githubHead(gh({ kind: 'signed-out', reason: 'no-account' })).extra).toEqual({ command: GH.loginCommand });
    expect(githubHead(gh({ kind: 'signed-out', reason: 'bad-token', login: 'octo' })).sentence).toContain('octo');
    expect(githubHead(gh({ kind: 'outdated' })).extra).toBe('get-cli');
    expect(githubHead(gh({ kind: 'error', reason: 'timeout' })).extra).toBeNull();
    expect(githubHead(gh({ kind: 'error', reason: 'unreadable' })).extra).toEqual({ command: GH.statusCommand });
  });
});

describe('the 1Password row', () => {
  const OP = INTEGRATIONS.onePassword;
  const READY: PageOp.OnePasswordApp = { state: 'ready', version: '8.12.48' };
  const PERSONAL: PageOp.OnePasswordAccount = { id: 'Personal', label: 'Personal', url: null, status: 'asks' };

  function op(change: Partial<PageOp.OnePasswordState> = {}): PageOp.OnePasswordState {
    return { available: true, app: READY, accounts: [], attempt: null, checkedAt: 1, ...change };
  }

  function attempt(phase: PageOp.OnePasswordAttemptPhase, change: Partial<PageOp.OnePasswordAttempt> = {}) {
    return { seq: 3, account: 'Personal', label: 'Personal', url: null, phase, message: null, ...change };
  }

  it('keeps the page copy of the wire shapes equal to the host', () => {
    expectTypeOf<PageOp.OnePasswordState>().toEqualTypeOf<ServerOp.OnePasswordState>();
    expectTypeOf<PageOp.OnePasswordCliAccounts>().toEqualTypeOf<ServerOp.OnePasswordCliAccounts>();
    expectTypeOf<PageOp.OnePasswordSwitch>().toEqualTypeOf<ServerOp.OnePasswordSwitch>();
    expectTypeOf<PageOp.OnePasswordConnectInput>().toEqualTypeOf<ServerOp.OnePasswordConnectInput>();
    expect(PageOp.ONEPASSWORD_ACCOUNTS_MAX).toBe(ServerOp.ONEPASSWORD_ACCOUNTS_MAX);
    expect(PageOp.ONEPASSWORD_FIELD_MAX).toBe(ServerOp.ONEPASSWORD_FIELD_MAX);
  });

  it('keeps the page copy of the Password book shapes equal to the host', () => {
    expectTypeOf<PageOp.OnePasswordHelperCode>().toEqualTypeOf<ServerOp.OnePasswordHelperCode>();
    expectTypeOf<PageOp.PasswordBookState>().toEqualTypeOf<ServerOp.PasswordBookState>();
    expectTypeOf<PageOp.BookLoginView>().toEqualTypeOf<ServerOp.BookLoginView>();
    expectTypeOf<PageOp.BookLogin>().toEqualTypeOf<ServerOp.BookLogin>();
    expectTypeOf<PageOp.BookKey>().toEqualTypeOf<ServerOp.BookKey>();
    expectTypeOf<PageOp.BookKeyUse>().toEqualTypeOf<ServerOp.BookKeyUse>();
    expectTypeOf<PageOp.BookKeyFields>().toEqualTypeOf<ServerOp.BookKeyFields>();
    expectTypeOf<PageOp.BookKeyAddInput>().toEqualTypeOf<ServerOp.BookKeyAddInput>();
    expectTypeOf<PageOp.OnePasswordHelperField>().toEqualTypeOf<ServerOp.OnePasswordHelperField>();
    expectTypeOf<PageOp.BookCandidates>().toEqualTypeOf<ServerOp.BookCandidates>();
    expectTypeOf<PageOp.BookAddInput>().toEqualTypeOf<ServerOp.BookAddInput>();
    expectTypeOf<PageOp.BookSettingsInput>().toEqualTypeOf<ServerOp.BookSettingsInput>();
    expectTypeOf<PageOp.BookUsernamesInput>().toEqualTypeOf<ServerOp.BookUsernamesInput>();
    expectTypeOf<PageOp.BookUsernames>().toEqualTypeOf<ServerOp.BookUsernames>();
    expect(PageOp.BOOK_LOGINS_MAX).toBe(ServerOp.BOOK_LOGINS_MAX);
    expect(PageOp.BOOK_PICKS_MAX).toBe(ServerOp.BOOK_PICKS_MAX);
    expect(PageOp.BOOK_USERNAMES_MAX).toBe(ServerOp.BOOK_USERNAMES_MAX);
    expect(PageOp.BOOK_KEYS_MAX).toBe(ServerOp.BOOK_KEYS_MAX);
    expect(PageOp.BOOK_WAIT_MS).toBe(ServerOp.BOOK_WAIT_MS);
    expect(PageOp.BOOK_CALL_MS).toBe(ServerOp.BOOK_CALL_MS);
  });

  it('reads and offers nothing while the window controls another Mac', () => {
    expect(onePasswordRemoteModel()).toEqual({
      key: 'remote',
      line: { text: 'Not available while you control another device.', tone: 'quiet' },
      action: 'none',
      progress: null,
      details: 'none',
      attempt: null,
    });
  });

  it('drops a state read on another connection, so a switch shows nothing of the old host', () => {
    const state = op({ accounts: [PERSONAL] });
    expect(onePasswordCurrent({ generation: 4, state }, 4)).toBe(state);
    expect(onePasswordCurrent({ generation: 4, state }, 5)).toBeUndefined();
    expect(onePasswordCurrent(undefined, 5)).toBeUndefined();
  });

  it('checks first, and offers Try again when the state could not be read', () => {
    expect(onePasswordRowModel(undefined, false, null, false, 'mac')).toMatchObject({
      key: 'loading',
      line: { text: INTEGRATIONS.checking, tone: 'live' },
      action: 'none',
    });
    expect(onePasswordRowModel(undefined, true, null, false, 'mac')).toMatchObject({
      line: { text: OP.loadError, tone: 'error' },
      action: 'reload',
    });
  });

  it('names the app for each system, with its version when known', () => {
    expect(onePasswordAppName('8.12.48', 'mac')).toBe('1Password for Mac 8.12.48');
    expect(onePasswordAppName(null, 'windows')).toBe('1Password for Windows');
    expect(onePasswordAppName(null, 'linux')).toBe('1Password for Linux');
  });

  it('offers Set up with no app, Check again with an old one, and says when the build has no helper', () => {
    const none = onePasswordRowModel(op({ app: { state: 'not-found', version: null } }), false, null, false, 'mac');
    expect(none).toMatchObject({
      action: 'setup',
      details: 'setup',
      line: { text: 'Sign in to websites in Peek with your 1Password logins.' },
    });
    // ConnectStates "Not found" and AddAccount "Connect pressed", word for word; the unlock is the system's own.
    expect(fill(OP.waitingText, { unlock: OP.unlock.mac })).toBe(
      '1Password shows "Allow Portato to get account access". Choose Allow. 1Password may ask for Touch ID.',
    );
    expect(fill(OP.waitingText, { unlock: OP.unlock.windows })).toContain('may ask for Windows Hello.');
    const old = onePasswordRowModel(op({ app: { state: 'too-old', version: '8.9.14' } }), false, null, false, 'mac');
    expect(old).toMatchObject({
      action: 'check',
      details: 'too-old',
      line: { text: '1Password for Mac 8.9.14 is too old', tone: 'warning' },
    });
    expect(
      onePasswordRowModel(op({ app: { state: 'too-old', version: null } }), false, null, true, 'mac').line,
    ).toEqual({
      text: OP.checking,
      tone: 'live',
    });
    expect(onePasswordRowModel(op({ available: false }), false, null, false, 'mac')).toMatchObject({
      action: 'none',
      details: 'none',
      line: { text: OP.unavailable },
    });
  });

  it('shows the name field with no account, and waits with Cancel and the hairline', () => {
    expect(onePasswordRowModel(op(), false, null, false, 'mac')).toMatchObject({
      action: 'none',
      details: 'form',
      line: { text: '1Password for Mac 8.12.48 · no account yet', tone: 'quiet' },
    });
    const waiting = onePasswordRowModel(op({ attempt: attempt('waiting') }), false, null, false, 'mac');
    expect(waiting).toMatchObject({
      key: 'waiting',
      action: 'cancel',
      progress: PROGRESS_WAITING,
      details: 'form',
      line: { text: OP.waiting, tone: 'live' },
    });
    expect(
      onePasswordRowModel(op({ accounts: [PERSONAL], attempt: attempt('waiting') }), false, null, false, 'mac').details,
    ).toBe('accounts');
  });

  it('shows how a Connect ended only in the window that saw it wait', () => {
    const cases: Array<[PageOp.OnePasswordAttemptPhase, string, string, string]> = [
      ['wrong-name', 'No account named Personal', 'error', 'none'],
      ['denied', OP.denied, 'warning', 'retry'],
      ['link-off', OP.linkOff, 'warning', 'retry'],
      ['no-answer', OP.noAnswer, 'error', 'retry'],
      ['cancelled', OP.cancelled, 'quiet', 'none'],
    ];
    for (const [phase, text, tone, action] of cases) {
      const state = op({ attempt: attempt(phase) });
      expect(onePasswordRowModel(state, false, 3, false, 'mac')).toMatchObject({ line: { text, tone }, action });
      expect(onePasswordRowModel(state, false, 2, false, 'mac')).toMatchObject({ key: 'no-account', action: 'none' });
    }
    const failed = onePasswordRowModel(op({ attempt: attempt('no-answer') }), false, 3, false, 'mac');
    expect(failed.details).toBe('outcome');
    expect(failed.attempt?.phase).toBe('no-answer');
  });

  it('names the accounts behind Connected, and says which one was just allowed', () => {
    const two = op({
      accounts: [PERSONAL, { ...PERSONAL, id: 'A1', label: 'team.1password.com', url: 'team.1password.com' }],
    });
    expect(onePasswordRowModel(two, false, null, false, 'mac')).toMatchObject({
      action: 'toggle',
      details: 'accounts',
      line: { text: '1Password for Mac 8.12.48 · 2 accounts', tone: 'quiet' },
    });
    const one = op({ accounts: [{ ...PERSONAL, status: 'allowed' }], attempt: attempt('allowed') });
    expect(onePasswordRowModel(one, false, 3, false, 'mac').line.text).toBe('Personal is allowed');
    expect(onePasswordRowModel(one, false, null, false, 'mac').line.text).toBe('1Password for Mac 8.12.48 · 1 account');
    const expired = op({ accounts: [PERSONAL], attempt: attempt('expired') });
    expect(onePasswordRowModel(expired, false, 3, false, 'mac').line.text).toBe('Personal asks on next use');
  });
});
