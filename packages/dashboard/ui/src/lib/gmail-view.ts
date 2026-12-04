/** Pure view rules of Gmail in Portato: the settings row's state, the Tools row, and how a browser sign-in ends. */

import { fill } from './chat-strings';
import type { ChatMode } from './chat-types';
import { GMAIL, SECRET_STORES } from './gmail-strings';
import type { GmailSignInOutcome, GmailSignInPurpose, GmailState } from './gmail-types';
import { type HostOs, hostOs } from './platform';

/** Where Gmail's settings live: Settings, Integrations. */
export const GMAIL_SETTINGS_PATH = '/settings?section=integrations';

/** A Gmail string with the platform's secret store named in it, and `values` filled. */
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
  /** Connected, but reading was unchecked on Google's page: no tools join a session. */
  | 'no-read'
  | 'read-only'
  | 'connected';

export function gmailPageView(state: GmailState): GmailPageView {
  if (state.status !== 'connected') return state.status;
  if (!state.canRead) return 'no-read';
  return state.canSend ? 'connected' : 'read-only';
}

export interface GmailRowView {
  end: string;
  endTone?: 'warning' | 'danger';
  /** The row's accessible name: the end words in a sentence. */
  name: string;
  /** Connected with read access: the submenu offers On and Off. */
  switchable: boolean;
  /** The switch of this mode is on. */
  on: boolean;
}

/** The Gmail row of the composer's Tools menu, for the mode of the composer; null hides it (no Google sign-in). */
export function gmailRow(state: GmailState, mode: ChatMode): GmailRowView | null {
  const view = gmailPageView(state);
  const email = state.email ?? '';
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
    case 'read-only':
    case 'connected': {
      const on = mode === 'chat' ? state.useInChat : state.useInWork;
      return {
        end: on ? GMAIL.endOn : GMAIL.endOff,
        name: fill(on ? GMAIL.nameOn : GMAIL.nameOff, { email }),
        switchable: true,
        on,
      };
    }
  }
}

// ── the connect dialog ─────────────────────────────────────────────────────────────────────────────────────────

/** Outcomes the dialog shows in place; `connected`, `send-allowed` and `cancelled` close it. */
export type ShownOutcome = Exclude<GmailSignInOutcome, 'connected' | 'send-allowed' | 'cancelled'>;

export type ConnectFlow =
  | { phase: 'closed' }
  /** The connect or allow-send request is in flight. */
  | { phase: 'starting'; purpose: GmailSignInPurpose }
  /** The browser has the Google page; `startedAt` names this sign-in in the live state. */
  | { phase: 'waiting'; purpose: GmailSignInPurpose; authUrl: string; startedAt: number }
  | { phase: 'ended'; purpose: GmailSignInPurpose; outcome: ShownOutcome }
  /** The request was refused before any sign-in opened: `message` is fixed text. */
  | { phase: 'refused'; purpose: GmailSignInPurpose; message: string };

/** Where a sign-in was started: `inline` from Settings, Integrations, whose Gmail row shows it; `dialog` anywhere else. */
export type FlowOrigin = 'dialog' | 'inline';

/** The shell's "Finish in your browser" dialog shows a flow only when it was not started from the Gmail row. */
export function dialogShows(flow: ConnectFlow, origin: FlowOrigin): boolean {
  return flow.phase !== 'closed' && origin === 'dialog';
}

export type FlowDone = { kind: 'connected' | 'send-allowed'; email: string | null } | { kind: 'cancelled' } | null;

/**
 * The flow after the live Gmail state changed. A waiting flow ends when the state shows no open sign-in and a last
 * sign-in of its purpose that ended at or after it started. A newer sign-in of the same purpose (Open again in
 * another window) takes its place.
 */
export function settleFlow(flow: ConnectFlow, gmail: GmailState): { flow: ConnectFlow; done: FlowDone } {
  if (flow.phase !== 'waiting') return { flow, done: null };
  const open = gmail.signIn;
  if (open !== null) {
    if (open.purpose === flow.purpose && open.startedAt !== flow.startedAt) {
      return { flow: { ...flow, authUrl: open.authUrl, startedAt: open.startedAt }, done: null };
    }
    return { flow, done: null };
  }
  const last = gmail.lastSignIn;
  if (last === null || last.purpose !== flow.purpose || last.at < flow.startedAt) return { flow, done: null };
  const outcome = last.outcome;
  if (outcome === 'connected' || outcome === 'send-allowed')
    return { flow: { phase: 'closed' }, done: { kind: outcome, email: gmail.email } };
  if (outcome === 'cancelled') return { flow: { phase: 'closed' }, done: { kind: 'cancelled' } };
  return { flow: { phase: 'ended', purpose: flow.purpose, outcome }, done: null };
}

/** The flow once the start request answered with its sign-in. */
export function startedFlow(purpose: GmailSignInPurpose, authUrl: string, gmail: GmailState): ConnectFlow {
  const open = gmail.signIn !== null && gmail.signIn.purpose === purpose ? gmail.signIn : null;
  // With no open sign-in in the reply, only an end newer than the last one known can be this one's.
  const startedAt = open !== null ? open.startedAt : gmail.lastSignIn === null ? 0 : gmail.lastSignIn.at + 1;
  return { phase: 'waiting', purpose, authUrl, startedAt };
}

export function outcomeText(outcome: ShownOutcome, email: string | null): string {
  return storeText(GMAIL.outcomes[outcome], { email: email ?? '' });
}
