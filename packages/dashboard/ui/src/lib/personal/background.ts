/**
 * What lets Portato work while no window is open: its start at login, and whether closing the window quits it. The
 * page posts a request id, the preload asks MAIN, and the answer comes back as a window message. Asked again when the
 * window gets the focus, because a person can change the login item in the system's own settings. Null until MAIN
 * answers, and always outside the desktop app.
 */

import { useSyncExternalStore } from 'react';

import { webViewAvailable } from '../web-view';

export const BACKGROUND_GET_MESSAGE = 'mlx:background-get';
export const OPEN_AT_LOGIN_SET_MESSAGE = 'mlx:open-at-login-set';
export const BACKGROUND_MESSAGE = 'mlx:background';

export interface Background {
  /** Null when this build cannot start at login. `needsApproval`: the person has to allow it in the system's settings. */
  openAtLogin: { on: boolean; needsApproval: boolean } | null;
  /** Closing the window quits Portato, so nothing runs after it. */
  closingQuits: boolean;
}

let snapshot: Background | null = null;
/** The request whose answer counts; an older answer is dropped. */
let pending: string | null = null;
/** While a switch is on its way, a focus does not ask again. */
let isSetting = false;
const listeners = new Set<() => void>();

function show(next: Background): void {
  snapshot = next;
  for (const listener of listeners) listener();
}

function send(message: { type: string; on?: boolean }): void {
  pending = crypto.randomUUID();
  window.postMessage({ ...message, requestId: pending }, '*');
}

/** Asks MAIN again, for a page that changed what the answer depends on. */
export function askBackground(): void {
  if (webViewAvailable() && !isSetting) send({ type: BACKGROUND_GET_MESSAGE });
}

function readBackground(value: unknown): Background | null {
  if (typeof value !== 'object' || value === null) return null;
  const { openAtLogin, closingQuits } = value as Record<string, unknown>;
  if (typeof closingQuits !== 'boolean') return null;
  if (openAtLogin === null) return { openAtLogin, closingQuits };
  if (typeof openAtLogin !== 'object') return null;
  const { on, needsApproval } = openAtLogin as Record<string, unknown>;
  if (typeof on !== 'boolean' || typeof needsApproval !== 'boolean') return null;
  return { openAtLogin: { on, needsApproval }, closingQuits };
}

function onMessage(event: MessageEvent): void {
  if (event.source !== window) return;
  const data: unknown = event.data;
  if (typeof data !== 'object' || data === null) return;
  const message = data as { type?: unknown; requestId?: unknown; background?: unknown };
  if (message.type !== BACKGROUND_MESSAGE || pending === null || message.requestId !== pending) return;
  const background = readBackground(message.background);
  if (background === null) return;
  pending = null;
  isSetting = false;
  show(background);
}

function start(): void {
  window.addEventListener('message', onMessage);
  window.addEventListener('focus', askBackground);
  // `<webview>` is defined at DOMContentLoaded, which a first render can come before.
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', askBackground, { once: true });
  else askBackground();
}

function stop(): void {
  window.removeEventListener('message', onMessage);
  window.removeEventListener('focus', askBackground);
  document.removeEventListener('DOMContentLoaded', askBackground);
  pending = null;
  isSetting = false;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  if (listeners.size === 1) start();
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) stop();
  };
}

export function useBackground(): Background | null {
  return useSyncExternalStore(
    subscribe,
    () => snapshot,
    () => null,
  );
}

/** Shows the switch at once; what MAIN answers is what holds. */
export function setOpenAtLogin(on: boolean): void {
  if (snapshot === null || snapshot.openAtLogin === null) return;
  isSetting = listeners.size > 0;
  send({ type: OPEN_AT_LOGIN_SET_MESSAGE, on });
  show({ ...snapshot, openAtLogin: { ...snapshot.openAtLogin, on } });
}

export function resetBackgroundForTest(): void {
  stop();
  listeners.clear();
  snapshot = null;
}
