/**
 * The window's one Gmail sign-in flow: the Tools menu, the palette and the draft card start it and the shell's dialog
 * shows it; the Gmail row of Settings, Integrations starts it `inline` and shows it itself. It lives outside every
 * page, so starting it never touches the composer or its text.
 */

import { useSyncExternalStore } from 'react';

import { DashboardApiError, mutate } from './api';
import { fill } from './chat-strings';
import { GMAIL } from './gmail-strings';
import { GMAIL_ACCOUNTS_MAX, type GmailSignInPurpose, type GmailSignInReply, type GmailState } from './gmail-types';
import { type ConnectFlow, type FlowOrigin, onWords, settleFlow, startedFlow, storeText } from './gmail-view';
import { toast } from './toast';

export interface ConnectSnapshot {
  flow: ConnectFlow;
  /** Who shows the flow: the shell's dialog, or the Gmail row that started it. */
  origin: FlowOrigin;
  /** Open again is in flight. */
  reopening: boolean;
  /** A line under the buttons: the browser could not be opened. */
  note: string | null;
}

let snapshot: ConnectSnapshot = { flow: { phase: 'closed' }, origin: 'dialog', reopening: false, note: null };
const listeners = new Set<() => void>();

function set(change: Partial<ConnectSnapshot>): void {
  snapshot = { ...snapshot, ...change };
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot(): ConnectSnapshot {
  return snapshot;
}

/** Read again after each await: a Cancel may have closed the flow meanwhile. */
function starting(): boolean {
  return snapshot.flow.phase === 'starting';
}

export function useGmailConnect(): ConnectSnapshot {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

/** With no desktop app to open it (`opened: false`), the page opens the Google page itself. */
function openHere(url: string): boolean {
  try {
    return window.open(url, '_blank', 'noopener,noreferrer') !== null;
  } catch {
    return false;
  }
}

function reasonOf(error: unknown): string | undefined {
  return error instanceof DashboardApiError ? error.reason : undefined;
}

/**
 * Opens a sign-in: `connect` with no `account` adds an account; with one it signs that account in again (access
 * ended, or reading was not allowed). `allow-send` asks `gmail.send` for `account`. `inline`: the Gmail row shows it,
 * not the dialog.
 */
export async function startGmailSignIn(
  purpose: GmailSignInPurpose,
  account: string | null = null,
  origin: FlowOrigin = 'dialog',
): Promise<void> {
  if (starting()) return;
  set({ flow: { phase: 'starting', purpose, account }, origin, note: null });
  try {
    const reply =
      purpose === 'allow-send'
        ? await mutate<GmailSignInReply>('POST', '/gmail/allow-send', { account: account ?? '' })
        : account === null
          ? await mutate<GmailSignInReply>('POST', '/gmail/connect')
          : await mutate<GmailSignInReply>('POST', '/gmail/connect', { account });
    if (!starting()) {
      // Cancelled while the request ran: the sign-in it opened ends too.
      await mutate('POST', '/gmail/connect/cancel').catch(() => {});
      return;
    }
    const opened = reply.opened || openHere(reply.authUrl);
    set({ flow: startedFlow(purpose, account, reply.authUrl, reply.gmail), note: opened ? null : GMAIL.openFailed });
    observeGmail(reply.gmail);
  } catch (error) {
    if (!starting()) return;
    const reason = reasonOf(error);
    if (reason === 'connected' || reason === 'send-allowed') {
      set({ flow: { phase: 'closed' } });
      toast.info(GMAIL.toastAlready);
      return;
    }
    const message =
      reason === 'gmail-unavailable'
        ? GMAIL.startUnavailable
        : reason === 'keychain-unavailable'
          ? storeText(GMAIL.startKeychain)
          : reason === 'cleanup-pending'
            ? GMAIL.startCleanup
            : reason === 'accounts-full'
              ? fill(GMAIL.accountsFull, { max: GMAIL_ACCOUNTS_MAX })
              : GMAIL.startFailed;
    set({ flow: { phase: 'refused', purpose, account, message } });
  }
}

/** Open again: the browser shows the same Google page. */
export async function reopenGmailSignIn(): Promise<void> {
  if (snapshot.flow.phase !== 'waiting' || snapshot.reopening) return;
  set({ reopening: true, note: null });
  try {
    const reply = await mutate<GmailSignInReply>('POST', '/gmail/connect/open');
    const opened = reply.opened || openHere(reply.authUrl);
    set({ reopening: false, note: opened ? null : GMAIL.openFailed });
    observeGmail(reply.gmail);
  } catch {
    set({ reopening: false, note: GMAIL.openFailed });
  }
}

/** Cancel, Escape or a click outside: the dialog closes, and an open sign-in ends with nothing changed. */
export function cancelGmailSignIn(): void {
  const was = snapshot.flow.phase;
  set({ flow: { phase: 'closed' }, reopening: false, note: null });
  if (was === 'waiting') void mutate('POST', '/gmail/connect/cancel').catch(() => {});
}

/** The Gmail row went away: an outcome it showed is not kept for the next visit. A flow still waiting goes on. */
export function releaseInlineOutcome(): void {
  if (snapshot.origin !== 'inline') return;
  if (snapshot.flow.phase === 'ended' || snapshot.flow.phase === 'refused') set({ flow: { phase: 'closed' } });
}

/** The live Gmail state changed: a waiting flow may have ended. */
export function observeGmail(gmail: GmailState): void {
  const { flow, done } = settleFlow(snapshot.flow, gmail);
  if (flow !== snapshot.flow) set({ flow, reopening: false, note: null });
  if (done === null || done.kind === 'cancelled') return;
  const email = done.email ?? '';
  if (done.kind === 'connected') {
    // A new sign-in to an account keeps the switches the user had.
    const account = gmail.accounts.find((one) => one.email === email);
    const modes = account === undefined ? '' : onWords(account);
    const description = modes === '' ? undefined : fill(GMAIL.toastConnectedText, { modes });
    toast.success(fill(GMAIL.toastConnected, { email }), { description });
  } else toast.success(fill(GMAIL.toastSendAllowed, { email }));
}
