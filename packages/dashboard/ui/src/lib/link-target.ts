/**
 * Where a plain click on a link opens in the desktop app: Peek (the pane beside the main column) or the default
 * browser. A setting of this window, kept in localStorage like the theme.
 */

import { useSyncExternalStore } from 'react';

export type LinkTarget = 'peek' | 'browser';

export const LINK_TARGET_STORAGE_KEY = 'mlx-node:links:v1';

const DEFAULT_TARGET: LinkTarget = 'peek';

const listeners = new Set<() => void>();

export function isLinkTarget(value: unknown): value is LinkTarget {
  return value === 'peek' || value === 'browser';
}

export function readLinkTarget(): LinkTarget {
  try {
    const stored = globalThis.localStorage?.getItem(LINK_TARGET_STORAGE_KEY);
    return isLinkTarget(stored) ? stored : DEFAULT_TARGET;
  } catch {
    return DEFAULT_TARGET;
  }
}

function notify(): void {
  for (const listener of listeners) listener();
}

export function setLinkTarget(target: LinkTarget): void {
  try {
    globalThis.localStorage?.setItem(LINK_TARGET_STORAGE_KEY, target);
  } catch {
    // A choice that cannot be stored is lost on reload.
  }
  notify();
}

function onStorage(event: StorageEvent): void {
  if (event.key === null || event.key === LINK_TARGET_STORAGE_KEY) notify();
}

function subscribe(listener: () => void): () => void {
  if (listeners.size === 0) window.addEventListener('storage', onStorage);
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) window.removeEventListener('storage', onStorage);
  };
}

export function useLinkTarget(): LinkTarget {
  return useSyncExternalStore(subscribe, readLinkTarget, () => DEFAULT_TARGET);
}
