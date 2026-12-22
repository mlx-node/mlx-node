/**
 * One conversation's stream for the page. The store (`createConversationStore`) opens the stream while it is read,
 * closes it while the window is hidden and re-opens it after a reconnect or a `seq` gap. This hook adds two things:
 * the page is told at most once per animation frame, and the arrival time of the last event (the thinking clock).
 */

import { useCallback, useRef, useSyncExternalStore } from 'react';

import {
  createConversationStore,
  type ConversationSnapshot,
  type ConversationState,
  type ConversationStore,
} from '../../lib/chat-store';
import type { ConversationEvent } from '../../lib/chat-types';

const stores = new Map<string, ConversationStore>();
/** The same, for a reader that draws no views: its stream never asks for them. */
const plainStores = new Map<string, ConversationStore>();
const arrivals = new Map<string, number>();
const EMPTY: ConversationSnapshot = { state: null, gone: null };
/** The state an `ops` event moves (its `ui` ops too). */
const TRANSCRIPT: ReadonlySet<string> = new Set(['seq', 'entries', 'turns', 'contextUsed', 'ui']);

/** Whether `next` differs from `prev` in the transcript alone. */
function transcriptOnly(prev: ConversationSnapshot, next: ConversationSnapshot): boolean {
  const before = prev.state;
  const after = next.state;
  if (before === null || after === null || prev.gone !== next.gone) return prev === next;
  return (Object.keys(after) as (keyof ConversationState)[]).every(
    (key) => TRANSCRIPT.has(key) || Object.is(before[key], after[key]),
  );
}

function storeFor(id: string, views = true): ConversationStore {
  const known = views ? stores : plainStores;
  let store = known.get(id);
  if (store === undefined) {
    store = createConversationStore(id, { views });
    known.set(id, store);
  }
  return store;
}

/**
 * Keeps a conversation's stream open while the page shows another: `listener` gets its state at each change, and
 * once now. Call to stop.
 */
export function watchConversation(id: string, listener: (snapshot: ConversationSnapshot) => void): () => void {
  const store = storeFor(id);
  const stop = store.subscribe(() => listener(store.getSnapshot()));
  listener(store.getSnapshot());
  return stop;
}

/**
 * Each event of a conversation's stream as its store applies it (a `sync` too), while someone else keeps the stream
 * open. Call to stop.
 */
export function listenConversation(id: string, listener: (event: ConversationEvent) => void): () => void {
  return storeFor(id).listen(listener);
}

/** Forget a conversation's store (it was deleted): a later open starts from a fresh `sync`. */
export function forgetConversation(id: string): void {
  stores.delete(id);
  plainStores.delete(id);
  arrivals.delete(id);
}

function nextFrame(run: () => void): () => void {
  if (typeof requestAnimationFrame !== 'function') {
    const timer = setTimeout(run, 0);
    return () => clearTimeout(timer);
  }
  const frame = requestAnimationFrame(run);
  return () => cancelAnimationFrame(frame);
}

export interface ConversationView extends ConversationSnapshot {
  /** Arrival time of the last stream event, or undefined before the first. */
  asOfMs: number | undefined;
}

/**
 * The open conversation (null on the New screen). While `paused` the page is not told of a change to the transcript
 * alone; any other event still re-renders it, since a leaving page acts on some (a hook-blocked prompt goes back to
 * the drafts). A render always reads the latest state. `views` false: a page that draws none, so none are asked for.
 */
export function useConversation(
  id: string | null,
  { paused = false, views = true }: { paused?: boolean; views?: boolean } = {},
): ConversationView {
  const pending = useRef<(() => void) | null>(null);
  // `paused` is a dependency: the re-subscribe when it clears makes React re-check the state the page missed.
  const subscribe = useCallback(
    (listener: () => void): (() => void) => {
      if (id === null) return () => {};
      const store = storeFor(id, views);
      let last = store.getSnapshot();
      const stop = store.subscribe(() => {
        arrivals.set(id, Date.now());
        if (paused) {
          const now = store.getSnapshot();
          const skip = transcriptOnly(last, now);
          last = now;
          if (skip) return;
        }
        if (pending.current !== null) return;
        pending.current = nextFrame(() => {
          pending.current = null;
          listener();
        });
      });
      return () => {
        pending.current?.();
        pending.current = null;
        // React drops the old subscription before it adds the new one: stopping now would close the stream between.
        queueMicrotask(stop);
      };
    },
    [id, paused, views],
  );
  const getSnapshot = useCallback(() => (id === null ? EMPTY : storeFor(id, views).getSnapshot()), [id, views]);
  const snapshot = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  return { ...snapshot, asOfMs: id === null ? undefined : arrivals.get(id) };
}
