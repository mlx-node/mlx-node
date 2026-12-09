/** Pure rules of the rows of Settings, Integrations: what each row says, which action it offers, what its details hold. */

import { fill } from './chat-strings';
import type { GhAuthState } from './github-types';
import { GMAIL } from './gmail-strings';
import type { GmailAccount, GmailSignInPurpose, GmailState } from './gmail-types';
import { accountsText, attentionText, type ConnectFlow, type FlowOrigin, outcomeText } from './gmail-view';
import { INTEGRATIONS } from './integrations-strings';
import type { OnePasswordAttempt, OnePasswordState } from './onepassword-types';
import type { HostOs } from './platform';
import { SETTINGS } from './settings-strings';

export type RowTone = 'quiet' | 'live' | 'warning' | 'error';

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
  /** `ok`: an account works (a check before "Connected"); else the toggle reads "Details". */
  | { kind: 'toggle'; ok: boolean }
  /** No account, but a Disconnect could not end Google's access or delete the sign-in yet: finish it. */
  | { kind: 'finish-disconnect' };

export interface GmailSignInView {
  purpose: GmailSignInPurpose;
  /** The account Allow sending or a sign-in again is for; null for an Add. */
  account: string | null;
  /** What Copy link copies; null while the request that opens it runs. */
  authUrl: string | null;
  /** This window's flow is waiting on it, so Open again can reopen the same page. */
  local: boolean;
}

/** A sign-in shown in the details: in an account's block (`account`), or in the Add place (`account` null). */
export interface GmailSlot {
  account: string | null;
  /** Open, or starting; null once it ended. */
  signIn: GmailSignInView | null;
  /** How this window's sign-in ended, with Retry of `purpose`; null while it runs. */
  outcome: { text: string; purpose: GmailSignInPurpose } | null;
}

export interface GmailRowModel {
  /** Names the state, so the action crossfades only when it changes. */
  key: string;
  line: RowLine;
  action: GmailRowAction;
  progress: number | null;
  /** `connecting` (the first account) is open on its own; `accounts` opens with the toggle, or on its own with a slot. */
  details: 'none' | 'connecting' | 'accounts';
  /** The first account's sign-in, shown as the whole row. */
  signIn: GmailSignInView | null;
  /** With accounts: the sign-in or its outcome, shown in the details. */
  slot: GmailSlot | null;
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
    slot: null,
  };
}

/** The sign-in or outcome the details show: this window's inline flow first, else a sign-in open anywhere. */
function slotOf(state: GmailState, flow: ConnectFlow, origin: FlowOrigin): GmailSlot | null {
  if (origin === 'inline') {
    switch (flow.phase) {
      case 'starting':
        return {
          account: flow.account,
          signIn: { purpose: flow.purpose, account: flow.account, authUrl: null, local: true },
          outcome: null,
        };
      case 'waiting':
        return {
          account: flow.account,
          signIn: { purpose: flow.purpose, account: flow.account, authUrl: flow.authUrl, local: true },
          outcome: null,
        };
      case 'ended':
      case 'refused':
        return {
          account: flow.account,
          signIn: null,
          outcome: {
            text: flow.phase === 'ended' ? outcomeText(flow.outcome, flow.account) : flow.message,
            purpose: flow.purpose,
          },
        };
      case 'closed':
        break;
    }
  }
  const open = state.signIn;
  if (open === null) return null;
  return {
    account: open.account,
    signIn: { purpose: open.purpose, account: open.account, authUrl: open.authUrl, local: flow.phase === 'waiting' },
    outcome: null,
  };
}

/** The row's line with accounts: what needs the person first, else the account (or the first and how many more). */
function accountsLine(state: GmailState): RowLine {
  const attention = attentionText(state);
  if (attention !== null) return { text: attention, tone: 'warning' };
  const emails = state.accounts.map((account) => account.email);
  const only = state.accounts.length === 1 ? state.accounts[0]! : null;
  const text = accountsText(emails);
  return { text: only !== null && !only.canSend ? `${text} · ${GMAIL.menuReadOnly}` : text, tone: 'quiet' };
}

/**
 * The Gmail row. With no account it is the first connect: a flow started from the row (`inline`) shows in it,
 * outcomes included, and a flow the dialog shows leaves the row to the live state. With accounts the row keeps its
 * account line and toggle; a sign-in shows in the details, in the block of its account or in the Add place.
 */
export function gmailRowModel(state: GmailState, flow: ConnectFlow, origin: FlowOrigin): GmailRowModel {
  const none = { progress: null, signIn: null, slot: null } as const;
  const notice = state.cleanupPending ? { notice: INTEGRATIONS.gmail.cleanupPending } : {};
  if (state.status === 'unavailable')
    return {
      key: 'unavailable',
      line: { text: INTEGRATIONS.gmail.unavailable, tone: 'quiet' },
      action: { kind: 'none' },
      details: 'none',
      ...none,
    };
  if (state.accounts.length > 0) {
    const slot = slotOf(state, flow, origin);
    const signIn = slot === null ? null : slot.signIn;
    const progress = signIn === null ? null : signIn.authUrl === null ? PROGRESS_STARTING : PROGRESS_WAITING;
    return {
      key: 'accounts',
      line: accountsLine(state),
      action: { kind: 'toggle', ok: state.status === 'connected' },
      progress,
      details: 'accounts',
      signIn: null,
      slot,
      ...notice,
    };
  }
  if (origin === 'inline') {
    switch (flow.phase) {
      case 'starting':
        return connecting({ purpose: flow.purpose, account: flow.account, authUrl: null, local: true }, true);
      case 'waiting':
        return connecting({ purpose: flow.purpose, account: flow.account, authUrl: flow.authUrl, local: true }, false);
      case 'ended':
      case 'refused':
        return {
          key: 'outcome',
          line: {
            text: flow.phase === 'ended' ? outcomeText(flow.outcome, flow.account) : flow.message,
            tone: 'error',
          },
          action: { kind: 'retry', purpose: flow.purpose },
          details: 'none',
          ...none,
          ...notice,
        };
      case 'closed':
        break;
    }
  }
  if (state.signIn !== null)
    return connecting(
      {
        purpose: state.signIn.purpose,
        account: state.signIn.account,
        authUrl: state.signIn.authUrl,
        local: flow.phase === 'waiting',
      },
      false,
    );
  if (state.status === 'connecting')
    return connecting({ purpose: 'connect', account: null, authUrl: null, local: false }, false);
  // Connect would wait for the Disconnect still pending, so the row finishes it first.
  if (state.cleanupPending)
    return {
      key: 'cleanup-pending',
      line: { text: INTEGRATIONS.gmail.notConnected, tone: 'quiet' },
      action: { kind: 'finish-disconnect' },
      details: 'none',
      ...none,
      ...notice,
    };
  return {
    key: 'not-connected',
    line: { text: INTEGRATIONS.gmail.notConnected, tone: 'quiet' },
    action: { kind: 'connect' },
    details: 'none',
    ...none,
    ...notice,
  };
}

/** What an account may do, as short checks. */
export function gmailChecks(account: GmailAccount): string[] {
  const checks: string[] = [];
  if (account.canRead) checks.push(INTEGRATIONS.gmail.checkRead);
  if (account.canSend) checks.push(INTEGRATIONS.gmail.checkSend);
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

// ── 1Password ─────────────────────────────────────────────────────────────────────────────────────────────────────

const OP = INTEGRATIONS.onePassword;

/**
 * reload: the first read failed. setup: Set up, which opens the steps. check: Check again. cancel: ends the wait in
 * Portato. retry: Connect again with the same account. toggle: Connected, which opens the accounts.
 */
export type OnePasswordAction = 'none' | 'reload' | 'setup' | 'check' | 'cancel' | 'retry' | 'toggle';

/**
 * none: nothing under the row. setup: the steps, behind Set up. too-old and outcome: what to do, open on their own.
 * form: the account name field, open on its own. accounts: the account list, behind Connected (open on its own while a
 * Connect waits or just ended here).
 */
export type OnePasswordDetails = 'none' | 'setup' | 'too-old' | 'form' | 'outcome' | 'accounts';

export interface OnePasswordRowModel {
  key: string;
  line: RowLine;
  action: OnePasswordAction;
  progress: number | null;
  details: OnePasswordDetails;
  /** The Connect that waits now, or the one this window saw waiting and how it ended; null for none. */
  attempt: OnePasswordAttempt | null;
}

/** "1Password for Mac 8.12.48", or the name alone when the version is not known. */
export function onePasswordAppName(version: string | null, os: HostOs): string {
  const app = OP.app[os];
  return version === null ? app : fill(OP.appVersion, { app, version });
}

function row(
  key: string,
  line: RowLine,
  action: OnePasswordAction,
  details: OnePasswordDetails,
  attempt: OnePasswordAttempt | null = null,
): OnePasswordRowModel {
  return { key, line, action, progress: null, details, attempt };
}

/** While the window controls another Mac: a plain line, no action, and nothing is read or sent. */
export function onePasswordRemoteModel(): OnePasswordRowModel {
  return row('remote', { text: OP.remoteOnly, tone: 'quiet' }, 'none', 'none');
}

/** A state the row got on one connection, kept with that connection's generation. */
export interface OnePasswordKept {
  generation: number;
  state: OnePasswordState;
}

/** The kept state while the window is still on the connection that read it; after a switch, nothing. */
export function onePasswordCurrent(
  kept: OnePasswordKept | undefined,
  generation: number,
): OnePasswordState | undefined {
  return kept !== undefined && kept.generation === generation ? kept.state : undefined;
}

/**
 * The 1Password row. `loadFailed`: the first read did not answer. `watched`: the Connect this window saw waiting, so
 * only its ending shows here (another window's or an old one stays out). `checking`: Check again is in flight.
 */
export function onePasswordRowModel(
  state: OnePasswordState | undefined,
  loadFailed: boolean,
  watched: number | null,
  checking: boolean,
  os: HostOs,
): OnePasswordRowModel {
  if (state === undefined) {
    return loadFailed
      ? row('load-failed', { text: OP.loadError, tone: 'error' }, 'reload', 'none')
      : row('loading', { text: INTEGRATIONS.checking, tone: 'live' }, 'none', 'none');
  }
  if (!state.available) return row('unavailable', { text: OP.unavailable, tone: 'quiet' }, 'none', 'none');
  const app = onePasswordAppName(state.app.version, os);
  const checkingLine: RowLine = { text: OP.checking, tone: 'live' };
  if (state.app.state === 'not-found')
    return row('not-found', checking ? checkingLine : { text: OP.notFound, tone: 'quiet' }, 'setup', 'setup');
  if (state.app.state === 'too-old')
    return row(
      'too-old',
      checking ? checkingLine : { text: fill(OP.tooOld, { app }), tone: 'warning' },
      'check',
      'too-old',
    );

  const attempt = state.attempt;
  const hasAccounts = state.accounts.length > 0;
  if (attempt !== null && attempt.phase === 'waiting')
    return {
      key: 'waiting',
      line: { text: OP.waiting, tone: 'live' },
      action: 'cancel',
      progress: PROGRESS_WAITING,
      details: hasAccounts ? 'accounts' : 'form',
      attempt,
    };

  const ended = attempt !== null && attempt.seq === watched ? attempt : null;
  if (ended !== null) {
    const label = ended.label;
    switch (ended.phase) {
      case 'wrong-name':
        return row(
          'wrong-name',
          { text: fill(OP.wrongName, { label }), tone: 'error' },
          'none',
          hasAccounts ? 'accounts' : 'form',
          ended,
        );
      case 'denied':
        return row('denied', { text: OP.denied, tone: 'warning' }, 'retry', 'outcome', ended);
      case 'link-off':
        return row('link-off', { text: OP.linkOff, tone: 'warning' }, 'retry', 'outcome', ended);
      case 'no-answer':
        return row('no-answer', { text: OP.noAnswer, tone: 'error' }, 'retry', 'outcome', ended);
      case 'cancelled':
        return row(
          'cancelled',
          { text: OP.cancelled, tone: 'quiet' },
          hasAccounts ? 'toggle' : 'none',
          hasAccounts ? 'accounts' : 'form',
          ended,
        );
      case 'allowed':
      case 'expired':
        if (hasAccounts)
          return row(
            'accounts',
            { text: fill(ended.phase === 'allowed' ? OP.allowedLine : OP.expiredLine, { label }), tone: 'quiet' },
            'toggle',
            'accounts',
            ended,
          );
        break;
    }
  }
  if (!hasAccounts) return row('no-account', { text: fill(OP.noAccount, { app }), tone: 'quiet' }, 'none', 'form');
  const count = state.accounts.length;
  const summary = count === 1 ? fill(OP.oneAccount, { app }) : fill(OP.manyAccounts, { app, count });
  return row('accounts', { text: summary, tone: 'quiet' }, 'toggle', 'accounts');
}

/** What one account says beside its name. */
export function onePasswordStatusText(status: 'allowed' | 'asks' | 'waiting'): string {
  return status === 'allowed' ? OP.allowed : status === 'asks' ? OP.asks : OP.waiting;
}
