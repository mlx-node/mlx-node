/**
 * Whether Portato shows its menu bar (macOS) or system tray icon in the desktop app. The page posts a request id, the
 * preload asks MAIN, and the answer comes back as a window message. Asked again whenever the window gets the focus,
 * except while a toggle is in flight so a focus event cannot overwrite it. Null until MAIN answers, and always outside
 * the desktop app.
 */

import { useSyncExternalStore } from 'react';

import { webViewAvailable } from './web-view';

export const STATUS_ICON_GET_MESSAGE = 'mlx:status-icon-get';
export const STATUS_ICON_SET_MESSAGE = 'mlx:status-icon-set';
export const STATUS_ICON_MESSAGE = 'mlx:status-icon';

let snapshot: boolean | null = null;
/** The request whose answer counts; an older answer is dropped. */
let pending: string | null = null;
/** In-flight SET request id; prevents a concurrent focus GET from clobbering it. */
let pendingSet: string | null = null;
const listeners = new Set<() => void>();

function notify(): void {
  for (const listener of listeners) listener();
}

function ask(): void {
  if (!webViewAvailable() || pendingSet !== null) return;
  const id = crypto.randomUUID();
  pending = id;
  window.postMessage({ type: STATUS_ICON_GET_MESSAGE, requestId: id }, '*');
}

function onMessage(event: MessageEvent): void {
  if (event.source !== window) return;
  const data: unknown = event.data;
  if (typeof data !== 'object' || data === null) return;
  const message = data as { type?: unknown; requestId?: unknown; show?: unknown };
  if (
    message.type !== STATUS_ICON_MESSAGE ||
    pending === null ||
    message.requestId !== pending ||
    typeof message.show !== 'boolean'
  ) {
    return;
  }
  if (pendingSet === pending) pendingSet = null;
  pending = null;
  if (snapshot === message.show) return;
  snapshot = message.show;
  notify();
}

function start(): void {
  window.addEventListener('message', onMessage);
  window.addEventListener('focus', ask);
  // `<webview>` is defined at DOMContentLoaded, which a first render can come before.
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', ask, { once: true });
  else ask();
}

function stop(): void {
  window.removeEventListener('message', onMessage);
  window.removeEventListener('focus', ask);
  document.removeEventListener('DOMContentLoaded', ask);
  pending = null;
  pendingSet = null;
}

function subscribe(listener: () => void): () => void {
  const first = listeners.size === 0;
  listeners.add(listener);
  if (first) start();
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) stop();
  };
}

function getSnapshot(): boolean | null {
  return snapshot;
}

export function useStatusIcon(): boolean | null {
  return useSyncExternalStore(subscribe, getSnapshot, () => null);
}

export function setStatusIcon(next: boolean): void {
  if (!webViewAvailable()) return;
  if (snapshot !== next) {
    snapshot = next;
    notify();
  }
  const id = crypto.randomUUID();
  if (listeners.size > 0) {
    pending = id;
    pendingSet = id;
  }
  window.postMessage({ type: STATUS_ICON_SET_MESSAGE, requestId: id, show: next }, '*');
}

/** Clears cached state and listeners; tests only. */
export function resetStatusIconForTest(): void {
  stop();
  listeners.clear();
  snapshot = null;
}
