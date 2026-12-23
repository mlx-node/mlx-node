/** One clock for all relative times of the window: it moves at each full minute, and when the window comes back. */

import { useSyncExternalStore } from 'react';

const MINUTE_MS = 60_000;

let now = Date.now();
let timer: ReturnType<typeof setTimeout> | null = null;
const listeners = new Set<() => void>();

function tick(): void {
  now = Date.now();
  schedule();
  for (const listener of listeners) listener();
}

function schedule(): void {
  if (timer !== null) clearTimeout(timer);
  timer = setTimeout(tick, MINUTE_MS - (Date.now() % MINUTE_MS) + 5);
}

function onVisible(): void {
  if (document.visibilityState === 'visible') tick();
}

/** Calls at each full minute, and when the window is seen again. */
export function subscribeMinute(listener: () => void): () => void {
  listeners.add(listener);
  if (listeners.size === 1) {
    now = Date.now();
    schedule();
    document.addEventListener('visibilitychange', onVisible);
  }
  return () => {
    listeners.delete(listener);
    if (listeners.size > 0) return;
    if (timer !== null) clearTimeout(timer);
    timer = null;
    document.removeEventListener('visibilitychange', onVisible);
  };
}

function getNow(): number {
  // A first render after a long pause without readers must not show an old time.
  if (listeners.size === 0 && Date.now() - now >= MINUTE_MS) now = Date.now();
  return now;
}

/** Now, to the minute: the reader renders again when a minute ends. */
export function useMinute(): number {
  return useSyncExternalStore(subscribeMinute, getNow, getNow);
}
