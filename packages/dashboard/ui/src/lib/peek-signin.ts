/**
 * Peek sign-in in the page: MAIN's latest snapshot of each Peek page, its focused login field, and which tab shows
 * which page. The desktop preload posts each as a window message from MAIN; a message from any frame, or one
 * `readPeekSnapshot` or `readPeekField` refuses, is dropped. Either can arrive before its tab knows its page, so both
 * are kept by page, not by tab. Only the desktop app sends any.
 */

import { useCallback, useSyncExternalStore } from 'react';

import {
  type PeekFieldAt,
  type PeekSnapshot,
  readPeekField,
  readPeekSnapshot,
  WEB_SIGNIN_FIELD_MESSAGE,
  WEB_SIGNIN_MESSAGE,
} from './peek-types';

/** Most snapshots kept; past it, those of pages no tab shows go first. */
const SNAPSHOTS_MAX = 32;

/** By guest `webContents` id. */
const snapshots = new Map<number, PeekSnapshot>();
/** Each tab's guest `webContents` id, by tab id. */
const tabGuests = new Map<number, number>();
const listeners = new Set<() => void>();
const snapshotListeners = new Set<(snapshot: PeekSnapshot) => void>();
/** Each page's focused login field, by guest `webContents` id; a page with none has no entry. */
const fields = new Map<number, PeekFieldAt>();
/** Apart from the snapshots' listeners: a field moves as often as the page scrolls. */
const fieldListeners = new Set<() => void>();

function fieldChanged(): void {
  for (const listener of fieldListeners) listener();
}

function changed(): void {
  for (const listener of listeners) listener();
}

function prune(kept: Map<number, unknown>): void {
  const shown = new Set(tabGuests.values());
  for (const guest of kept.keys()) {
    if (kept.size <= SNAPSHOTS_MAX) return;
    if (!shown.has(guest)) kept.delete(guest);
  }
}

function onMessage(event: MessageEvent): void {
  if (event.source !== window) return;
  const data: unknown = event.data;
  if (typeof data !== 'object' || data === null) return;
  const message = data as { type?: unknown; snapshot?: unknown; field?: unknown };
  if (message.type === WEB_SIGNIN_FIELD_MESSAGE) {
    const field = readPeekField(message.field);
    if (field === null) return;
    fields.delete(field.guest);
    if (field.frame !== null) fields.set(field.guest, field);
    prune(fields);
    fieldChanged();
    return;
  }
  if (message.type !== WEB_SIGNIN_MESSAGE) return;
  const snapshot = readPeekSnapshot(message.snapshot);
  if (snapshot === null) return;
  snapshots.delete(snapshot.guest);
  snapshots.set(snapshot.guest, snapshot);
  prune(snapshots);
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
  if (was !== null && ![...tabGuests.values()].includes(was)) {
    snapshots.delete(was);
    fields.delete(was);
  }
  changed();
  fieldChanged();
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

function subscribeField(listener: () => void): () => void {
  fieldListeners.add(listener);
  return () => {
    fieldListeners.delete(listener);
  };
}

/** The focused login field of the page a tab shows, or null. */
export function useSigninField(tabId: number): PeekFieldAt | null {
  const read = useCallback(() => {
    const guest = tabGuests.get(tabId);
    return guest === undefined ? null : (fields.get(guest) ?? null);
  }, [tabId]);
  return useSyncExternalStore(subscribeField, read, () => null);
}
