/** The window's one Chat host store; `pages/chat/use-chat-host` reads its state. */

import { useSyncExternalStore } from 'react';

import { createChatHostStore } from './chat-store';

export const chatHost = createChatHostStore();
const subscribeClock = (listener: () => void): (() => void) => chatHost.clock.subscribe(listener);

/**
 * `select` of the later of `at` and the host's last push, a value compared with `Object.is`: the caller re-renders when
 * it changes and on no other push. Relative times and due labels read the time through it.
 */
export function useHostTime<T>(at: number, select: (now: number) => T): T {
  const read = (): T => select(Math.max(at, chatHost.clock.getSnapshot()));
  return useSyncExternalStore(subscribeClock, read, read);
}
