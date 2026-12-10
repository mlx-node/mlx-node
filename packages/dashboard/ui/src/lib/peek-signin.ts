/**
 * Peek sign-in in the page: MAIN's latest snapshot of each Peek page, and which tab shows which page. The desktop
 * preload posts each snapshot as a window message from MAIN; a message from any frame, or one `readPeekSnapshot`
 * refuses, is dropped. A snapshot can arrive before its tab knows its page, so snapshots are kept by page, not by tab.
 * Only the desktop app sends any.
 */

import { useCallback, useSyncExternalStore } from 'react';

import { type PeekSnapshot, readPeekSnapshot, WEB_SIGNIN_MESSAGE } from './peek-types';

/** Most snapshots kept; past it, those of pages no tab shows go first. */
const SNAPSHOTS_MAX = 32;

/** By guest `webContents` id. */
const snapshots = new Map<number, PeekSnapshot>();
/** Each tab's guest `webContents` id, by tab id. */
const tabGuests = new Map<number, number>();
const listeners = new Set<() => void>();
const snapshotListeners = new Set<(snapshot: PeekSnapshot) => void>();

function changed(): void {
  for (const listener of listeners) listener();
}

function prune(): void {
  const shown = new Set(tabGuests.values());
  for (const guest of snapshots.keys()) {
    if (snapshots.size <= SNAPSHOTS_MAX) return;
    if (!shown.has(guest)) snapshots.delete(guest);
  }
}

function onMessage(event: MessageEvent): void {
  if (event.source !== window) return;
  const data: unknown = event.data;
  if (typeof data !== 'object' || data === null) return;
  const message = data as { type?: unknown; snapshot?: unknown };
  if (message.type !== WEB_SIGNIN_MESSAGE) return;
  const snapshot = readPeekSnapshot(message.snapshot);
  if (snapshot === null) return;
  snapshots.delete(snapshot.guest);
  snapshots.set(snapshot.guest, snapshot);
  prune();
  for (const listener of snapshotListeners) listener(snapshot);
  changed();
}

// From the first import: MAIN sends a page's snapshot when it changes, not again on request.
if (typeof window !== 'undefined') window.addEventListener('message', onMessage);

/** Every snapshot the page accepts, as it arrives. */
export function onSigninSnapshot(listener: (snapshot: PeekSnapshot) => void): () => void {
  snapshotListeners.add(listener);
  return () => {
    snapshotListeners.delete(listener);
  };
}

/** The guest `webContents` id a tab's page runs in (`<webview>.getWebContentsId()`), or null once it has none. */
export function setTabGuest(tabId: number, guest: number | null): void {
  const was = tabGuests.get(tabId) ?? null;
  if (was === guest) return;
  if (guest === null) tabGuests.delete(tabId);
  else tabGuests.set(tabId, guest);
  if (was !== null && ![...tabGuests.values()].includes(was)) snapshots.delete(was);
  changed();
}

/** The latest snapshot of the page a tab shows, or null. */
export function signinFor(tabId: number): PeekSnapshot | null {
  const guest = tabGuests.get(tabId);
  return guest === undefined ? null : (snapshots.get(guest) ?? null);
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useSignin(tabId: number): PeekSnapshot | null {
  const read = useCallback(() => signinFor(tabId), [tabId]);
  return useSyncExternalStore(subscribe, read, () => null);
}
