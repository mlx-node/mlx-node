/** Pure rules of Settings, Integrations: the Gmail and GitHub rows, and which sign-ins the shell's dialog shows. */

import { describe, expect, it } from 'vite-plus/test';

import type { GhAuthState } from '../ui/src/lib/github-types.js';
import { GMAIL } from '../ui/src/lib/gmail-strings.js';
import type { GmailState } from '../ui/src/lib/gmail-types.js';
import { type ConnectFlow, dialogShows, outcomeText, storeText } from '../ui/src/lib/gmail-view.js';
import { INTEGRATIONS } from '../ui/src/lib/integrations-strings.js';
import {
  githubHead,
  githubRowModel,
  gmailChecks,
  gmailRowModel,
  PROGRESS_STARTING,
  PROGRESS_WAITING,
  signInChecks,
} from '../ui/src/lib/integrations-view.js';
import { SETTINGS } from '../ui/src/lib/settings-strings.js';

const BASE = {
  status: 'connected',
  email: 'dana.lee@gmail.com',
  canRead: true,
  canSend: true,
  checkedAt: 1,
  useInChat: true,
  useInWork: true,
  askBeforeWeb: true,
  signIn: null,
  lastSignIn: null,
  cleanupPending: false,
  sendsEnded: 0,
};

function gmail(change: Partial<GmailState> = {}): GmailState {
  return { ...BASE, ...change } as GmailState;
}

const CLOSED: ConnectFlow = { phase: 'closed' };
const OPEN = {
  purpose: 'connect',
  authUrl: 'https://accounts.google.com/o',
  startedAt: 5,
  expiresAt: 300_005,
} as const;

describe('the shell dialog shows only sign-ins the Gmail row did not start', () => {
  const waiting: ConnectFlow = { phase: 'waiting', purpose: 'connect', authUrl: OPEN.authUrl, startedAt: 5 };
  const ended: ConnectFlow = { phase: 'ended', purpose: 'connect', outcome: 'timed-out' };

  it('opens for the Tools menu, the palette and the draft card', () => {
    expect(dialogShows(waiting, 'dialog')).toBe(true);
    expect(dialogShows(ended, 'dialog')).toBe(true);
    expect(dialogShows({ phase: 'starting', purpose: 'allow-send' }, 'dialog')).toBe(true);
  });

  it('stays closed for a sign-in started in Settings, Integrations, and with no sign-in', () => {
    expect(dialogShows(waiting, 'inline')).toBe(false);
    expect(dialogShows(ended, 'inline')).toBe(false);
    expect(dialogShows(CLOSED, 'dialog')).toBe(false);
  });
});

describe('the Gmail row', () => {
  it('has no action in a build with no Google sign-in, whatever the flow', () => {
    const row = gmailRowModel(
      gmail({ status: 'unavailable', email: null }),
      { phase: 'starting', purpose: 'connect' },
      'inline',
    );
    expect(row.line).toEqual({ text: INTEGRATIONS.gmail.unavailable, tone: 'quiet' });
    expect(row.action).toEqual({ kind: 'none' });
    expect(row.details).toBe('none');
  });

  it('offers Connect when not connected', () => {
    const row = gmailRowModel(
      gmail({ status: 'not-connected', email: null, canRead: false, canSend: false }),
      CLOSED,
      'dialog',
    );
    expect(row.line).toEqual({ text: INTEGRATIONS.gmail.notConnected, tone: 'quiet' });
    expect(row.action).toEqual({ kind: 'connect' });
    expect(row.progress).toBeNull();
  });

  it('shows its own sign-in inline: starting, then waiting with the link, with Cancel and the hairline', () => {
    const state = gmail({ status: 'not-connected', email: null });
    const starting = gmailRowModel(state, { phase: 'starting', purpose: 'connect' }, 'inline');
    expect(starting.line).toEqual({ text: GMAIL.dialogStarting, tone: 'live' });
    expect(starting.progress).toBe(PROGRESS_STARTING);
    expect(starting.signIn).toEqual({ purpose: 'connect', authUrl: null, local: true });
    const waiting = gmailRowModel(
      gmail({ status: 'connecting', email: null, signIn: OPEN }),
      { phase: 'waiting', purpose: 'connect', authUrl: OPEN.authUrl, startedAt: 5 },
      'inline',
    );
    expect(waiting.line).toEqual({ text: GMAIL.connectingTitle, tone: 'live' });
    expect(waiting.action).toEqual({ kind: 'cancel' });
    expect(waiting.progress).toBe(PROGRESS_WAITING);
    expect(waiting.details).toBe('connecting');
    expect(waiting.signIn).toEqual({ purpose: 'connect', authUrl: OPEN.authUrl, local: true });
  });

  it('shows every shown outcome of its own sign-in as an error line with Retry of the same purpose', () => {
    const state = gmail({ status: 'not-connected', email: null });
    for (const outcome of ['timed-out', 'refused', 'blocked', 'keychain', 'failed'] as const) {
      const row = gmailRowModel(state, { phase: 'ended', purpose: 'connect', outcome }, 'inline');
      expect(row.line).toEqual({ text: outcomeText(outcome, null), tone: 'error' });
      expect(row.action).toEqual({ kind: 'retry', purpose: 'connect' });
    }
    const wrong = gmailRowModel(gmail(), { phase: 'ended', purpose: 'allow-send', outcome: 'wrong-account' }, 'inline');
    expect(wrong.line.text).toBe(outcomeText('wrong-account', 'dana.lee@gmail.com'));
    expect(wrong.action).toEqual({ kind: 'retry', purpose: 'allow-send' });
    const refused = gmailRowModel(
      state,
      { phase: 'refused', purpose: 'connect', message: GMAIL.startFailed },
      'inline',
    );
    expect(refused.line).toEqual({ text: GMAIL.startFailed, tone: 'error' });
  });

  it('leaves a sign-in the dialog shows to the live state: connecting while open, no outcome line', () => {
    const waiting: ConnectFlow = { phase: 'waiting', purpose: 'connect', authUrl: OPEN.authUrl, startedAt: 5 };
    const open = gmailRowModel(gmail({ status: 'connecting', email: null, signIn: OPEN }), waiting, 'dialog');
    expect(open.action).toEqual({ kind: 'cancel' });
    expect(open.signIn).toEqual({ purpose: 'connect', authUrl: OPEN.authUrl, local: true });
    const ended = gmailRowModel(
      gmail({ status: 'not-connected', email: null }),
      { phase: 'ended', purpose: 'connect', outcome: 'refused' },
      'dialog',
    );
    expect(ended.action).toEqual({ kind: 'connect' });
  });

  it('shows a sign-in open in another window as connecting, without this window reopening it', () => {
    const row = gmailRowModel(gmail({ status: 'connecting', email: null, signIn: OPEN }), CLOSED, 'dialog');
    expect(row.details).toBe('connecting');
    expect(row.signIn).toEqual({ purpose: 'connect', authUrl: OPEN.authUrl, local: false });
  });

  it('names the account when connected, read only after it, behind the Connected toggle', () => {
    const full = gmailRowModel(gmail(), CLOSED, 'dialog');
    expect(full.line).toEqual({ text: 'dana.lee@gmail.com', tone: 'quiet' });
    expect(full.action).toEqual({ kind: 'toggle', ok: true });
    expect(full.details).toBe('account');
    const readOnly = gmailRowModel(gmail({ canSend: false }), CLOSED, 'dialog');
    expect(readOnly.line.text).toBe(`dana.lee@gmail.com · ${GMAIL.menuReadOnly}`);
    expect(readOnly.details).toBe('account');
  });

  it('asks to connect again when access ended or reading was not allowed, disconnecting first for the latter', () => {
    const ended = gmailRowModel(gmail({ status: 'access-ended' }), CLOSED, 'dialog');
    expect(ended.line).toEqual({ text: GMAIL.endedTitle, tone: 'error' });
    expect(ended.action).toEqual({ kind: 'connect-again', reconnect: false });
    const noRead = gmailRowModel(gmail({ canRead: false }), CLOSED, 'dialog');
    expect(noRead.line).toEqual({ text: GMAIL.noReadTitle, tone: 'error' });
    expect(noRead.action).toEqual({ kind: 'connect-again', reconnect: true });
  });

  it('keeps the account and its details when the secret store does not answer, with no Connect', () => {
    const row = gmailRowModel(gmail({ status: 'keychain-error' }), CLOSED, 'dialog');
    expect(row.line).toEqual({ text: storeText(GMAIL.keychainTitle), tone: 'error' });
    expect(row.action).toEqual({ kind: 'toggle', ok: false });
    expect(row.details).toBe('account');
  });

  it('lists what the account may do, and what a sign-in asks for', () => {
    expect(gmailChecks(gmail())).toEqual([INTEGRATIONS.gmail.canRead, INTEGRATIONS.gmail.canSend]);
    expect(gmailChecks(gmail({ canSend: false }))).toEqual([INTEGRATIONS.gmail.canRead]);
    expect(signInChecks('connect')).toEqual([INTEGRATIONS.gmail.canRead, INTEGRATIONS.gmail.canSend]);
    expect(signInChecks('allow-send')).toEqual([INTEGRATIONS.gmail.canRead, INTEGRATIONS.gmail.canSend]);
  });

  it('says Disconnect is not finished, and offers to finish it in place of Connect', () => {
    const off = { status: 'not-connected', email: null, canRead: false, canSend: false } as const;
    const row = gmailRowModel(gmail({ ...off, cleanupPending: true }), CLOSED, 'dialog');
    expect(row.action).toEqual({ kind: 'finish-disconnect' });
    expect(row.notice).toBe(INTEGRATIONS.gmail.cleanupPending);
    expect(gmailRowModel(gmail(off), CLOSED, 'dialog').notice).toBeUndefined();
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
