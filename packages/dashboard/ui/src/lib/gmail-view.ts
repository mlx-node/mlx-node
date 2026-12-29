/** Pure view rules of Gmail in Portato: the settings row's state, the Tools row, and how a browser sign-in ends. */

import { fill } from './chat-strings';
import type { ChatMode } from './chat-types';
import { GMAIL, SECRET_STORES } from './gmail-strings';
import type { GmailAccount, GmailSignInOutcome, GmailSignInPurpose, GmailState } from './gmail-types';
import { type HostOs, hostOs } from './platform';

/** Where Gmail's settings live: Settings, Integrations. */
export const GMAIL_SETTINGS_PATH = '/settings?section=integrations';

/** A string with the platform's secret store, device and file manager named in it, and `values` filled. */
export function storeText(
  template: string,
  values: Readonly<Record<string, string | number>> = {},
  os: HostOs = hostOs(),
): string {
  return fill(template, { ...SECRET_STORES[os], ...values });
}

/** Shown until Google verifies Portato's client; then set it to false. */
export const SHOW_UNVERIFIED_NOTE = true;

export type GmailPageView =
  | 'unavailable'
  | 'not-connected'
  | 'connecting'
  | 'access-ended'
  | 'keychain-error'
  /** Connected, but no connected account allowed reading on Google's page: no tools join a session. */
  | 'no-read'
  | 'connected';

/** The accounts that are connected now. */
export function connectedAccounts(state: GmailState): GmailAccount[] {
  return state.accounts.filter((account) => account.status === 'connected');
}

/** Connected and allowed to read: the accounts a session can get. */
export function readableAccounts(state: GmailState): GmailAccount[] {
  return state.accounts.filter((account) => account.status === 'connected' && account.canRead);
}

export function gmailPageView(state: GmailState): GmailPageView {
  if (state.status !== 'connected') return state.status;
  return readableAccounts(state).length === 0 ? 'no-read' : 'connected';
}

/** One address, or "first and N more". */
export function accountsText(emails: readonly string[]): string {
  if (emails.length <= 1) return emails[0] ?? '';
  return fill(GMAIL.moreAccounts, { email: emails[0]!, n: emails.length - 1 });
}

/** The first account whose access ended: Connect again signs this one in. */
export function endedAccount(state: GmailState): string | null {
  return state.accounts.find((account) => account.status === 'access-ended')?.email ?? null;
}

/** The first connected account that may not read: Connect again signs this one in. */
export function noReadAccount(state: GmailState): string | null {
  return state.accounts.find((account) => account.status === 'connected' && !account.canRead)?.email ?? null;
}

/** The account a Connect of the Tools menu or the palette is for: the one to sign in again, or null for an Add. */
export function connectTarget(state: GmailState): string | null {
  const view = gmailPageView(state);
  if (view === 'access-ended') return endedAccount(state);
  if (view === 'no-read') return noReadAccount(state);
  return null;
}

/** The account's switch for the mode. */
export function usesGmail(account: GmailAccount, mode: ChatMode): boolean {
  if (mode === 'chat') return account.useInChat;
  return mode === 'work' ? account.useInWork : account.useInPersonal;
}

/** "Chat, Work and Personal": where the account is on. Empty when nowhere. */
export function onWords(account: GmailAccount): string {
  const modes = (['chat', 'work', 'personal'] as const).filter((mode) => usesGmail(account, mode));
  const names = modes.map((mode) => GMAIL.modeNames[mode]);
  if (names.length < 2) return names.join('');
  return fill(GMAIL.andMode, { modes: names.slice(0, -1).join(', '), last: names.at(-1)! });
}

/** On for the mode: some account that may read has the mode's switch on. */
export function onForMode(state: GmailState, mode: ChatMode): boolean {
  return readableAccounts(state).some((account) => usesGmail(account, mode));
}

export interface GmailRowView {
  end: string;
  endTone?: 'warning' | 'danger';
  /** The row's accessible name: the end words in a sentence. */
  name: string;
  /** Connected with read access: the submenu offers On and Off. */
  switchable: boolean;
  /** The switch of this mode is on for at least one account. */
  on: boolean;
}

/** The Gmail row of the composer's Tools menu, for the mode of the composer; null hides it (no Google sign-in). */
export function gmailRow(state: GmailState, mode: ChatMode): GmailRowView | null {
  const view = gmailPageView(state);
  switch (view) {
    case 'unavailable':
      return null;
    case 'not-connected':
      return { end: GMAIL.endNotConnected, name: GMAIL.nameNotConnected, switchable: false, on: false };
    case 'connecting':
      return { end: GMAIL.endConnecting, name: GMAIL.nameConnecting, switchable: false, on: false };
    case 'access-ended':
      return { end: GMAIL.endEnded, endTone: 'warning', name: GMAIL.nameEnded, switchable: false, on: false };
    case 'keychain-error':
      return {
        end: storeText(GMAIL.endKeychain),
        endTone: 'danger',
        name: storeText(GMAIL.nameKeychain),
        switchable: false,
        on: false,
      };
    case 'no-read':
      return { end: GMAIL.endNoRead, endTone: 'warning', name: GMAIL.nameNoRead, switchable: false, on: false };
    case 'connected': {
      const on = onForMode(state, mode);
      const email = accountsText(readableAccounts(state).map((account) => account.email));
      return {
        end: on ? GMAIL.endOn : GMAIL.endOff,
        name: fill(on ? GMAIL.nameOn : GMAIL.nameOff, { email }),
        switchable: true,
        on,
      };
    }
  }
}

/** What an account cannot do now, in a word or two; null when it works. */
export function accountIssue(account: GmailAccount): string | null {
  if (account.status === 'access-ended') return GMAIL.endEnded;
  if (account.status === 'keychain-error') return storeText(GMAIL.endKeychain);
  if (!account.canRead) return GMAIL.endNoRead;
  return null;
}

/**
 * The account that needs the person, as one sentence: an ended or unreadable account by its address, a store that
 * does not answer as today. Null when every account works.
 */
export function attentionText(state: GmailState): string | null {
  if (state.accounts.some((account) => account.status === 'keychain-error')) return storeText(GMAIL.keychainTitle);
  const ended = endedAccount(state);
  if (ended !== null) return fill(GMAIL.needsSignIn, { email: ended });
  const noRead = noReadAccount(state);
  if (noRead !== null) return fill(GMAIL.noReadAccount, { email: noRead });
  return null;
}

// ── the connect dialog ─────────────────────────────────────────────────────────────────────────────────────────

/** Outcomes the dialog shows in place; `connected`, `send-allowed` and `cancelled` close it. */
export type ShownOutcome = Exclude<GmailSignInOutcome, 'connected' | 'send-allowed' | 'cancelled'>;

export type ConnectFlow =
  | { phase: 'closed' }
  /**
   * The connect or allow-send request is in flight. `account`: the account Allow sending or a sign-in again is for;
   * null for an Add.
   */
  | { phase: 'starting'; purpose: GmailSignInPurpose; account: string | null }
  /** The browser has the Google page; `startedAt` names this sign-in in the live state. */
  | { phase: 'waiting'; purpose: GmailSignInPurpose; account: string | null; authUrl: string; startedAt: number }
  | { phase: 'ended'; purpose: GmailSignInPurpose; account: string | null; outcome: ShownOutcome }
  /** The request was refused before any sign-in opened: `message` is fixed text. */
  | { phase: 'refused'; purpose: GmailSignInPurpose; account: string | null; message: string };

/** Where a sign-in was started: `inline` from Settings, Integrations, whose Gmail row shows it; `dialog` anywhere else. */
export type FlowOrigin = 'dialog' | 'inline';

/** The shell's "Finish in your browser" dialog shows a flow only when it was not started from the Gmail row. */
export function dialogShows(flow: ConnectFlow, origin: FlowOrigin): boolean {
  return flow.phase !== 'closed' && origin === 'dialog';
}

export type FlowDone = { kind: 'connected' | 'send-allowed'; email: string | null } | { kind: 'cancelled' } | null;

/**
 * The flow after the live Gmail state changed. A waiting flow ends when the state shows no open sign-in and a last
 * sign-in of its purpose that ended at or after it started. A newer sign-in of the same purpose and account (Open
 * again in another window) takes its place. Only one sign-in is open at a time, so the end needs no account match:
 * an Add's end names the account it connected.
 */
export function settleFlow(flow: ConnectFlow, gmail: GmailState): { flow: ConnectFlow; done: FlowDone } {
  if (flow.phase !== 'waiting') return { flow, done: null };
  const open = gmail.signIn;
  if (open !== null) {
    if (open.purpose === flow.purpose && open.account === flow.account && open.startedAt !== flow.startedAt) {
      return { flow: { ...flow, authUrl: open.authUrl, startedAt: open.startedAt }, done: null };
    }
    return { flow, done: null };
  }
  const last = gmail.lastSignIn;
  if (last === null || last.purpose !== flow.purpose || last.at < flow.startedAt) return { flow, done: null };
  const outcome = last.outcome;
  if (outcome === 'connected' || outcome === 'send-allowed')
    return { flow: { phase: 'closed' }, done: { kind: outcome, email: last.account } };
  if (outcome === 'cancelled') return { flow: { phase: 'closed' }, done: { kind: 'cancelled' } };
  return { flow: { phase: 'ended', purpose: flow.purpose, account: flow.account, outcome }, done: null };
}

/** The flow once the start request answered with its sign-in. */
export function startedFlow(
  purpose: GmailSignInPurpose,
  account: string | null,
  authUrl: string,
  gmail: GmailState,
): ConnectFlow {
  const signIn = gmail.signIn;
  const open = signIn !== null && signIn.purpose === purpose && signIn.account === account ? signIn : null;
  // With no open sign-in in the reply, only an end newer than the last one known can be this one's.
  const startedAt = open !== null ? open.startedAt : gmail.lastSignIn === null ? 0 : gmail.lastSignIn.at + 1;
  return { phase: 'waiting', purpose, account, authUrl, startedAt };
}

export function outcomeText(outcome: ShownOutcome, email: string | null): string {
  return storeText(GMAIL.outcomes[outcome], { email: email ?? '' });
}
