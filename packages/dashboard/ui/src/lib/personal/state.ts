/**
 * What Personal does now: read once, then pushed on the Chat host's stream. A push always wins over an answer that was
 * asked for before it came.
 */

import { useSyncExternalStore } from 'react';

import { chatHost } from '../chat-host';
import type { ChatStore } from '../chat-store';
import { getConnectionGeneration, getTransportUp, subscribeConnection } from '../connection';
import { getPersonalState, personalProblem } from './api';
import type { PersonalState } from './types';

export interface PersonalSnapshot {
  /** Null until the first answer. It stays while a new connection reads it again. */
  state: PersonalState | null;
  /** This computer's Portato has no Personal yet. */
  isMissing: boolean;
  /** Why there is no state. Null once there is one. */
  error: Error | null;
}

export interface PersonalStateDeps {
  /** The pushed states of this connection. */
  pushed: ChatStore<PersonalState | null>;
  /** Holds the stream open while somebody reads the state. */
  hold: (listener: () => void) => () => void;
  load: () => Promise<{ state: PersonalState }>;
}

export interface PersonalStateStore extends ChatStore<PersonalSnapshot> {
  /** Reads the state again; resolves when the answer shows. */
  reload: () => Promise<void>;
  /** Runs a write that answers the state, and shows the answer unless a push came meanwhile. */
  write: (call: () => Promise<{ state: PersonalState }>) => Promise<PersonalState>;
}

const EMPTY: PersonalSnapshot = { state: null, isMissing: false, error: null };
const nothing = (): void => {};

export function createPersonalState({ pushed, hold, load }: PersonalStateDeps): PersonalStateStore {
  let snapshot = EMPTY;
  const listeners = new Set<() => void>();
  let generation = getConnectionGeneration();
  /** Moves with each push and each answer shown: an answer counts only while it stands where it was asked. */
  let marker = 0;
  /** A push can hold more than the answer of a write that was on its way. */
  let pushes = 0;
  let end: (() => void) | null = null;

  const show = (next: PersonalSnapshot): void => {
    snapshot = next;
    for (const listener of listeners) listener();
  };

  const take = (state: PersonalState): void => {
    marker += 1;
    show({ state, isMissing: false, error: null });
  };

  const onPush = (): void => {
    const state = pushed.getSnapshot();
    if (state === null || state === snapshot.state) return;
    pushes += 1;
    take(state);
  };

  const read = async (): Promise<void> => {
    if (!getTransportUp()) return;
    const asked = marker;
    const from = generation;
    await load().then(
      ({ state }) => {
        if (marker === asked && from === generation) take(state);
      },
      (error: unknown) => {
        if (marker !== asked || from !== generation) return;
        const failure = error instanceof Error ? error : new Error(String(error));
        if (personalProblem(error) === 'gone') show({ ...EMPTY, isMissing: true });
        else show({ state: snapshot.state, isMissing: false, error: snapshot.state === null ? failure : null });
      },
    );
  };

  const onConnection = (): void => {
    if (generation === getConnectionGeneration()) return;
    generation = getConnectionGeneration();
    marker += 1;
    // The client of the new port is made after this call.
    queueMicrotask(() => void read());
  };

  const start = (): void => {
    const ends = [pushed.subscribe(onPush), hold(nothing), subscribeConnection(onConnection)];
    end = () => {
      for (const stop of ends) stop();
    };
    generation = getConnectionGeneration();
    marker += 1;
    if (pushed.getSnapshot() === null) void read();
    else onPush();
  };

  return {
    subscribe(listener) {
      listeners.add(listener);
      if (listeners.size === 1) start();
      return () => {
        listeners.delete(listener);
        if (listeners.size > 0) return;
        end?.();
        end = null;
      };
    },
    getSnapshot: () => snapshot,
    reload: read,
    async write(call) {
      const asked = pushes;
      const from = generation;
      const { state } = await call();
      if (pushes === asked && from === generation) take(state);
      return state;
    },
  };
}

export const personalState = createPersonalState({
  pushed: chatHost.personal,
  hold: (listener) => chatHost.subscribe(listener),
  load: getPersonalState,
});

const subscribe = (listener: () => void): (() => void) => personalState.subscribe(listener);

export function usePersonal(): PersonalSnapshot {
  return useSyncExternalStore(
    subscribe,
    () => personalState.getSnapshot(),
    () => EMPTY,
  );
}

/** A value picked from the state, compared with `Object.is`: the caller renders again only when it changes. */
export function usePersonalValue<T>(select: (state: PersonalState | null) => T): T {
  const read = (): T => select(personalState.getSnapshot().state);
  return useSyncExternalStore(subscribe, read, read);
}
