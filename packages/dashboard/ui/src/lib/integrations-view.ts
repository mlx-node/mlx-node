/** Pure rules of the rows of Settings, Integrations: what each row says, which action it offers, what its details hold. */

import { fill } from './chat-strings';
import type { GhAuthState } from './github-types';
import { GMAIL } from './gmail-strings';
import type { GmailSignInPurpose, GmailState } from './gmail-types';
import { type ConnectFlow, type FlowOrigin, gmailPageView, outcomeText, storeText } from './gmail-view';
import { INTEGRATIONS } from './integrations-strings';
import { SETTINGS } from './settings-strings';

export type RowTone = 'quiet' | 'live' | 'error';

export interface RowLine {
  text: string;
  tone: RowTone;
}

/** The hairline while the request that opens the browser runs, then while Google's page is open. */
export const PROGRESS_STARTING = 0.16;
export const PROGRESS_WAITING = 0.4;

// ── Gmail ─────────────────────────────────────────────────────────────────────────────────────────────────────────

export type GmailRowAction =
  | { kind: 'none' }
  | { kind: 'connect' }
  | { kind: 'cancel' }
  | { kind: 'retry'; purpose: GmailSignInPurpose }
  /** `reconnect`: connected without read access, so it is disconnected first. */
  | { kind: 'connect-again'; reconnect: boolean }
  /** `ok`: the account works (a check before "Connected"); else the toggle reads "Details". */
  | { kind: 'toggle'; ok: boolean }
  /** Gmail is off, but Disconnect could not end Google's access or delete the sign-in yet: Disconnect again. */
  | { kind: 'finish-disconnect' };

export interface GmailSignInView {
  purpose: GmailSignInPurpose;
  /** What Copy link copies; null while the request that opens it runs. */
  authUrl: string | null;
  /** This window's flow is waiting on it, so Open again can reopen the same page. */
  local: boolean;
}

export interface GmailRowModel {
  /** Names the state, so the action crossfades only when it changes. */
  key: string;
  line: RowLine;
  action: GmailRowAction;
  progress: number | null;
  /** `connecting` is open on its own; `account` opens with the toggle. */
  details: 'none' | 'connecting' | 'account';
  signIn: GmailSignInView | null;
  /** A note under the row (role alert): Disconnect is not finished. */
  notice?: string;
}

function connecting(signIn: GmailSignInView, starting: boolean): GmailRowModel {
  return {
    key: 'connecting',
    line: { text: starting ? GMAIL.dialogStarting : GMAIL.connectingTitle, tone: 'live' },
    action: { kind: 'cancel' },
    progress: starting ? PROGRESS_STARTING : PROGRESS_WAITING,
    details: 'connecting',
    signIn,
  };
}

/**
 * The Gmail row. A flow started from the row (`inline`) shows in it, outcomes included; a flow the dialog shows leaves
 * the row to the live state, which still shows an open sign-in as connecting.
 */
export function gmailRowModel(state: GmailState, flow: ConnectFlow, origin: FlowOrigin): GmailRowModel {
  const none = { progress: null, signIn: null } as const;
  const unavailable: GmailRowModel = {
    key: 'unavailable',
    line: { text: INTEGRATIONS.gmail.unavailable, tone: 'quiet' },
    action: { kind: 'none' },
    details: 'none',
    ...none,
  };
  if (state.status === 'unavailable') return unavailable;
  if (origin === 'inline') {
    switch (flow.phase) {
      case 'starting':
        return connecting({ purpose: flow.purpose, authUrl: null, local: true }, true);
      case 'waiting':
        return connecting({ purpose: flow.purpose, authUrl: flow.authUrl, local: true }, false);
      case 'ended':
      case 'refused':
        return {
          key: 'outcome',
          line: {
            text: flow.phase === 'ended' ? outcomeText(flow.outcome, state.email) : flow.message,
            tone: 'error',
          },
          action: { kind: 'retry', purpose: flow.purpose },
          details: 'none',
          ...none,
        };
      case 'closed':
        break;
    }
  }
  if (state.signIn !== null)
    return connecting(
      { purpose: state.signIn.purpose, authUrl: state.signIn.authUrl, local: flow.phase === 'waiting' },
      false,
    );
  const view = gmailPageView(state);
  const email = state.email ?? '';
  switch (view) {
    case 'unavailable':
      return unavailable;
    case 'not-connected':
      // Connect would take the store item that still holds the last grant, so the row finishes Disconnect first.
      if (state.cleanupPending)
        return {
          key: 'cleanup-pending',
          line: { text: INTEGRATIONS.gmail.notConnected, tone: 'quiet' },
          action: { kind: 'finish-disconnect' },
          details: 'none',
          notice: INTEGRATIONS.gmail.cleanupPending,
          ...none,
        };
      return {
        key: 'not-connected',
        line: { text: INTEGRATIONS.gmail.notConnected, tone: 'quiet' },
        action: { kind: 'connect' },
        details: 'none',
        ...none,
      };
    case 'connecting':
      return connecting({ purpose: 'connect', authUrl: null, local: false }, false);
    case 'access-ended':
      return {
        key: 'access-ended',
        line: { text: GMAIL.endedTitle, tone: 'error' },
        action: { kind: 'connect-again', reconnect: false },
        details: 'none',
        ...none,
      };
    case 'no-read':
      return {
        key: 'no-read',
        line: { text: GMAIL.noReadTitle, tone: 'error' },
        action: { kind: 'connect-again', reconnect: true },
        details: 'none',
        ...none,
      };
    case 'keychain-error':
      // Connect would fail the same way, so the row keeps the account and its Disconnect; the app retries on its own.
      return {
        key: 'keychain-error',
        line: { text: storeText(GMAIL.keychainTitle), tone: 'error' },
        action: { kind: 'toggle', ok: false },
        details: 'account',
        ...none,
      };
    case 'read-only':
      return {
        key: 'connected',
        line: { text: `${email} · ${GMAIL.menuReadOnly}`, tone: 'quiet' },
        action: { kind: 'toggle', ok: true },
        details: 'account',
        ...none,
      };
    case 'connected':
      return {
        key: 'connected',
        line: { text: email, tone: 'quiet' },
        action: { kind: 'toggle', ok: true },
        details: 'account',
        ...none,
      };
  }
}

/** What the connected account may do, as checks. */
export function gmailChecks(state: GmailState): string[] {
  const checks: string[] = [];
  if (state.canRead) checks.push(INTEGRATIONS.gmail.canRead);
  if (state.canSend) checks.push(INTEGRATIONS.gmail.canSend);
  return checks;
}

/** What a sign-in asks Google for, as checks: Allow sending asks for both again, as Connect does. */
export function signInChecks(_purpose: GmailSignInPurpose): string[] {
  return [INTEGRATIONS.gmail.canRead, INTEGRATIONS.gmail.canSend];
}

// ── GitHub ────────────────────────────────────────────────────────────────────────────────────────────────────────

const GH = SETTINGS.github;

/** What sits under the sentence: a command to run in a terminal, or the link to get `gh`. */
export type GithubExtra = { command: string } | 'get-cli' | null;

export interface GithubHead {
  sentence: string;
  extra: GithubExtra;
}

export function githubHead(state: GhAuthState): GithubHead {
  switch (state.kind) {
    case 'signed-in':
      return { sentence: GH.sentences.signedIn, extra: null };
    case 'signed-out':
      if (state.reason === 'bad-token') {
        return {
          sentence:
            state.login === null ? GH.sentences.badTokenNoLogin : fill(GH.sentences.badToken, { login: state.login }),
          extra: { command: GH.loginCommand },
        };
      }
      return { sentence: GH.sentences.noAccount, extra: { command: GH.loginCommand } };
    case 'not-installed':
      return { sentence: GH.sentences.notInstalled, extra: 'get-cli' };
    case 'outdated':
      return { sentence: GH.sentences.outdated, extra: 'get-cli' };
    case 'error':
      if (state.reason === 'timeout') return { sentence: GH.sentences.timeout, extra: null };
      if (state.reason === 'unreadable')
        return { sentence: GH.sentences.unreadable, extra: { command: GH.statusCommand } };
      return { sentence: GH.sentences.failed, extra: { command: GH.statusCommand } };
  }
}

/** The word of the state for the toggle's accessible name. */
export function githubStateWord(state: GhAuthState): string {
  switch (state.kind) {
    case 'signed-in':
      return GH.badges.signedIn;
    case 'signed-out':
      return GH.badges.signedOut;
    case 'not-installed':
      return GH.badges.notInstalled;
    case 'outdated':
      return GH.badges.outdated;
    case 'error':
      return GH.badges.failed;
  }
}

export interface GithubRowModel {
  key: string;
  line: RowLine;
  /** `toggle` opens the details; `recheck` sits in the row with the details open on their own. */
  action: 'none' | 'recheck' | 'toggle';
  /** `account` opens with the toggle; `fix` is open on its own and shows what to run. */
  details: 'none' | 'account' | 'fix';
}

/**
 * The GitHub row from the newest state the page has. `loadFailed`: the first read did not answer and nothing came
 * since. `checking`: a Recheck is in flight, so the line shimmers while the action and details stay.
 */
export function githubRowModel(state: GhAuthState | undefined, loadFailed: boolean, checking: boolean): GithubRowModel {
  if (state === undefined) {
    if (loadFailed && !checking)
      return {
        key: 'unreachable',
        line: { text: GH.sentences.unreachable, tone: 'error' },
        action: 'recheck',
        details: 'none',
      };
    return {
      key: 'loading',
      line: { text: INTEGRATIONS.checking, tone: 'live' },
      action: checking ? 'recheck' : 'none',
      details: 'none',
    };
  }
  const checkingLine: RowLine = { text: INTEGRATIONS.checking, tone: 'live' };
  if (state.kind === 'signed-in')
    return {
      key: 'signed-in',
      line: checking
        ? checkingLine
        : {
            text: state.login === null ? 'github.com' : fill(INTEGRATIONS.github.signedIn, { login: state.login }),
            tone: 'quiet',
          },
      action: 'toggle',
      details: 'account',
    };
  return {
    key: state.kind,
    line: checking
      ? checkingLine
      : { text: githubHead(state).sentence, tone: state.kind === 'error' ? 'error' : 'quiet' },
    action: 'recheck',
    details: 'fix',
  };
}
