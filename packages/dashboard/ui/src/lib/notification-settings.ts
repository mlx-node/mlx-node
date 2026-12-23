/**
 * What this computer tells the person about, in the desktop app. The page posts a request id, the preload asks MAIN,
 * which keeps the settings, and the answer comes back as a window message. Null until MAIN answers, and always outside
 * the desktop app. MAIN also says whether the system refuses the notifications, after each question and at each change.
 */

import { useSyncExternalStore } from 'react';

import { webViewAvailable } from './web-view';

export const NOTIFICATIONS_GET_MESSAGE = 'mlx:notifications-get';
export const NOTIFICATIONS_SET_MESSAGE = 'mlx:notifications-set';
export const NOTIFICATIONS_MESSAGE = 'mlx:notifications';
export const NOTICES_BLOCKED_MESSAGE = 'mlx:notices-blocked';
export const NOTICES_ALLOW_MESSAGE = 'mlx:notices-allow';

export type NoticeSound = 'needs' | 'all' | 'off';
/** Messages of Personal: with their own words, with fixed words that say nothing about them, or none. */
export type TellWords = 'words' | 'fixed' | 'off';

/** `needs`: when Portato needs the person. `finished`: when work is finished. */
export interface NotificationSettings {
  needs: boolean;
  finished: boolean;
  tells: TellWords;
  sound: NoticeSound;
}

let snapshot: NotificationSettings | null = null;
let isBlocked = false;
/** The request whose answer counts; an older answer is dropped. */
let pending: string | null = null;
const listeners = new Set<() => void>();

export function isNoticeSound(value: unknown): value is NoticeSound {
  return value === 'needs' || value === 'all' || value === 'off';
}

export function isTellWords(value: unknown): value is TellWords {
  return value === 'words' || value === 'fixed' || value === 'off';
}

function readSettings(value: unknown): NotificationSettings | null {
  if (typeof value !== 'object' || value === null) return null;
  const { needs, finished, tells, sound } = value as Record<string, unknown>;
  if (typeof needs !== 'boolean' || typeof finished !== 'boolean') return null;
  if (!isTellWords(tells) || !isNoticeSound(sound)) return null;
  return { needs, finished, tells, sound };
}

function changed(): void {
  for (const listener of listeners) listener();
}

function keep(next: NotificationSettings): void {
  snapshot = next;
  changed();
}

function onMessage(event: MessageEvent): void {
  if (event.source !== window) return;
  const data: unknown = event.data;
  if (typeof data !== 'object' || data === null) return;
  const message = data as { type?: unknown; requestId?: unknown; settings?: unknown; blocked?: unknown };
  if (message.type === NOTICES_BLOCKED_MESSAGE) {
    if (typeof message.blocked !== 'boolean') return;
    isBlocked = message.blocked;
    changed();
    return;
  }
  if (message.type !== NOTIFICATIONS_MESSAGE || pending === null || message.requestId !== pending) return;
  const settings = readSettings(message.settings);
  if (settings === null) return;
  pending = null;
  keep(settings);
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  if (listeners.size === 1) {
    window.addEventListener('message', onMessage);
    if (webViewAvailable()) {
      pending = crypto.randomUUID();
      window.postMessage({ type: NOTIFICATIONS_GET_MESSAGE, requestId: pending }, '*');
    }
  }
  return () => {
    listeners.delete(listener);
    if (listeners.size > 0) return;
    window.removeEventListener('message', onMessage);
    pending = null;
  };
}

export function useNotificationSettings(): NotificationSettings | null {
  return useSyncExternalStore(
    subscribe,
    () => snapshot,
    () => null,
  );
}

/** The system does not let Portato show notifications, whatever the settings say. */
export function useNoticesBlocked(): boolean {
  return useSyncExternalStore(
    subscribe,
    () => isBlocked,
    () => false,
  );
}

/** Opens the system's own settings, where the person allows them. */
export function openNoticeSettings(): void {
  window.postMessage({ type: NOTICES_ALLOW_MESSAGE }, '*');
}

/** Changes the given settings at once and tells MAIN, whose answer is what holds. */
export function setNotificationSettings(change: Partial<NotificationSettings>): void {
  if (snapshot === null) return;
  const next = { ...snapshot, ...change };
  pending = crypto.randomUUID();
  window.postMessage({ type: NOTIFICATIONS_SET_MESSAGE, requestId: pending, settings: next }, '*');
  keep(next);
}
