/**
 * The one Chat host stream of the window, shared by the Chat page, the sidebar badge and the palette. It is pushed
 * (`state`, `conversations-changed`) and re-attached after a reconnect by `createChatHostStore`; nothing polls.
 */

import { useSyncExternalStore } from 'react';

import { chatHost as store } from '../../lib/chat-host';
import type { ChatHostSnapshot } from '../../lib/chat-store';

const subscribe = (listener: () => void): (() => void) => store.subscribe(listener);
const getSnapshot = (): ChatHostSnapshot => store.getSnapshot();

export function useChatHost(): ChatHostSnapshot {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

/** The latest snapshot, for code outside render (the palette's conversation rows). */
export function chatHostSnapshot(): ChatHostSnapshot {
  return store.getSnapshot();
}

/**
 * Conversations with a turn, a workflow run, a helper, a command or a monitor, and those that wait for the user, over
 * both modes. Null before the first `state`.
 */
export function chatActivity(snapshot: ChatHostSnapshot): { running: number; waiting: number } | null {
  const state = snapshot.state;
  if (state === null) return null;
  let running = 0;
  let waiting = 0;
  for (const item of state.active) {
    if (item.waiting) waiting += 1;
    else if (item.busy || item.background || item.tasks > 0) running += 1;
  }
  return { running, waiting };
}

/**
 * Where the Chat nav item leads from another page: the conversation whose running turn was prompted last, else the
 * Chat start. On the Chat page itself it stays the Chat start.
 */
export function chatEntryPath(snapshot: ChatHostSnapshot, pathname: string): string {
  if (pathname === '/chat') return '/chat';
  let latest: { id: string; at: number } | null = null;
  for (const item of snapshot.state?.active ?? []) {
    if (item.promptedAt === null) continue;
    if (latest === null || item.promptedAt > latest.at) latest = { id: item.conversationId, at: item.promptedAt };
  }
  return latest === null ? '/chat' : `/chat?c=${encodeURIComponent(latest.id)}`;
}
