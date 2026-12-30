/**
 * The one shared watch on the runtime's live channel, behind `useSyncExternalStore`.
 *
 * Open only while a component reads it AND the document is visible, so a hidden
 * window costs the service nothing (it stats the live files only while a watch
 * exists). A reconnect is a different runtime: the snapshot of the old one is
 * dropped and the watch is reopened on the new connection.
 */

import { useSyncExternalStore } from 'react';

import { endSharedGets, subscribeLive, type Subscription } from './api';
import { getConnectionGeneration, getTransportUp, subscribeConnection } from './connection';
import { clearCache } from './json-cache';
import { recordLiveSnapshot, resetLiveHistory } from './live-history';
import type { AppUpdateState, LiveEvent, RemoteState, RuntimeLive } from './types';

let snapshot: RuntimeLive | undefined;
let appUpdate: AppUpdateState | undefined;
let remote: RemoteState | null = null;
let dataVersion = 0;
let lastEngineSourceKey: string | null = null;
let remoteListener: ((state: RemoteState | null) => void) | null = null;
const listeners = new Set<() => void>();
let subscription: Subscription | null = null;
let boundGeneration = getConnectionGeneration();
let detach: (() => void) | null = null;
// The service sends `data` only to open watches: one missed while hidden must still refetch on show.
let missedData = false;

function notify(): void {
  for (const listener of listeners) listener();
}

function visible(): boolean {
  return typeof document === 'undefined' || document.visibilityState === 'visible';
}

function engineSourceKey(state: RemoteState): string {
  return state.active.mode === 'remote-engine' ? `remote-engine:${state.active.hostId ?? ''}` : state.active.mode;
}

function onEvent(event: LiveEvent): void {
  if (event.type === 'runtime') {
    recordLiveSnapshot(event.snapshot);
    snapshot = event.snapshot;
  } else if (event.type === 'app-update') {
    appUpdate = event.state;
  } else if (event.type === 'remote') {
    const nextKey = engineSourceKey(event.state);
    if (lastEngineSourceKey !== null && nextKey !== lastEngineSourceKey) {
      endSharedGets();
      clearCache();
      resetLiveHistory();
      snapshot = undefined;
      dataVersion += 1;
    }
    lastEngineSourceKey = nextKey;
    remote = event.state;
    remoteListener?.(event.state);
  } else {
    dataVersion += 1;
  }
  notify();
}

function sync(): void {
  const generation = getConnectionGeneration();
  const wanted = listeners.size > 0 && visible();
  if (subscription !== null && (generation !== boundGeneration || !wanted)) {
    subscription.close();
    subscription = null;
  }
  // Hidden with readers means no watch is open, whether one closed or none ever opened.
  if (listeners.size > 0 && !visible()) missedData = true;
  const stale = generation !== boundGeneration || !getTransportUp();
  boundGeneration = generation;
  if (stale) lastEngineSourceKey = null;
  if (stale && (snapshot !== undefined || appUpdate !== undefined || remote !== null)) {
    snapshot = undefined;
    appUpdate = undefined;
    remote = null;
    remoteListener?.(null);
    notify();
  }
  if (subscription === null && wanted) {
    try {
      subscription = subscribeLive(onEvent);
      if (missedData) {
        missedData = false;
        dataVersion += 1;
        notify();
      }
    } catch {
      // Not connected yet: the connection bump that hands over a port runs sync again.
      subscription = null;
    }
  }
}

/** The store's subscribe, for hooks that read `getDataVersion` / `getRuntimeLive` themselves. */
export function subscribeLiveStore(listener: () => void): () => void {
  listeners.add(listener);
  if (detach === null) {
    // The generation is bumped before the new client exists; subscribe once `connectDashboardApi` returned.
    const stopConnection = subscribeConnection(() => queueMicrotask(sync));
    const onVisibility = (): void => sync();
    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisibility);
    detach = () => {
      stopConnection();
      if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisibility);
      detach = null;
    };
  }
  sync();
  return () => {
    listeners.delete(listener);
    sync();
    if (listeners.size === 0) detach?.();
  };
}

/** The latest pushed snapshot of the current connection, or undefined before the first push. */
export function getRuntimeLive(): RuntimeLive | undefined {
  return boundGeneration === getConnectionGeneration() && getTransportUp() ? snapshot : undefined;
}

/** Bumped once per `data` event (an ingest wrote records). */
export function getDataVersion(): number {
  return dataVersion;
}

/** The desktop app's update state the current connection last pushed; undefined outside the app and before it. */
export function getAppUpdate(): AppUpdateState | undefined {
  return appUpdate;
}

/** The remote access state the current connection last pushed, or null before the first push. */
export function getRemoteLive(): RemoteState | null {
  return boundGeneration === getConnectionGeneration() && getTransportUp() ? remote : null;
}

/** Register a single sink for live remote state pushes (used by `remote.ts` to keep sync readers current). */
export function setRemoteLiveListener(listener: ((state: RemoteState | null) => void) | null): void {
  remoteListener = listener;
}

export function useAppUpdate(): AppUpdateState | undefined {
  return useSyncExternalStore(subscribeLiveStore, getAppUpdate, getAppUpdate);
}

export function useRemoteLive(): RemoteState | null {
  return useSyncExternalStore(subscribeLiveStore, getRemoteLive, getRemoteLive);
}

export function useRuntimeLive(): RuntimeLive | undefined {
  return useSyncExternalStore(subscribeLiveStore, getRuntimeLive, getRuntimeLive);
}

export function useDataVersion(): number {
  return useSyncExternalStore(subscribeLiveStore, getDataVersion, getDataVersion);
}
