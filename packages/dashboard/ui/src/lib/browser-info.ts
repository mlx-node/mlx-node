/**
 * The user's default browser, as the desktop app names it: a short name ("Firefox") and its icon. The page posts a
 * request id, the preload asks MAIN, and the answer comes back as a window message. Asked again whenever the window
 * gets the focus, because the default browser can change while the app runs. "Browser" and no icon until then, and
 * always outside the desktop app.
 */

import { useSyncExternalStore } from 'react';

import { BROWSER_MESSAGE, BROWSER_REQUEST_MESSAGE } from './web-commands';
import { WEB } from './web-strings';
import { webViewAvailable } from './web-view';

export interface BrowserInfo {
  name: string;
  /** A PNG data URL, or null: draw the generic browser icon. */
  icon: string | null;
}

const FALLBACK: BrowserInfo = { name: WEB.browserFallback, icon: null };

let snapshot: BrowserInfo = FALLBACK;
/** The request whose answer counts; an older answer is dropped. */
let pending: string | null = null;
const listeners = new Set<() => void>();

function ask(): void {
  if (!webViewAvailable()) return;
  pending = crypto.randomUUID();
  window.postMessage({ type: BROWSER_REQUEST_MESSAGE, requestId: pending }, '*');
}

function onMessage(event: MessageEvent): void {
  if (event.source !== window) return;
  const data: unknown = event.data;
  if (typeof data !== 'object' || data === null) return;
  const message = data as { type?: unknown; requestId?: unknown; name?: unknown; icon?: unknown };
  if (message.type !== BROWSER_MESSAGE || pending === null || message.requestId !== pending) return;
  pending = null;
  const name = typeof message.name === 'string' && message.name !== '' ? message.name : FALLBACK.name;
  const icon =
    typeof message.icon === 'string' && message.icon.startsWith('data:image/png;base64,') ? message.icon : null;
  if (name === snapshot.name && icon === snapshot.icon) return;
  snapshot = { name, icon };
  for (const listener of listeners) listener();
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
}

function subscribe(listener: () => void): () => void {
  if (listeners.size === 0) start();
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) stop();
  };
}

function getSnapshot(): BrowserInfo {
  return snapshot;
}

export function useBrowserInfo(): BrowserInfo {
  return useSyncExternalStore(subscribe, getSnapshot, () => FALLBACK);
}
