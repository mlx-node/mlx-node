// Served in place of the app's `lib/use-api.ts` in the Control Panel frame: the same exports, `useJson` answered at
// once from src/data/control-panel.json. No request is made. One answer is live, as it is in the app after a `data`
// event: the newest turns (`/metrics/turns` with no filter) start with the answers the replay has ended
// (live.mock.ts). The totals and charts of the recorded days stay as they were made.
import type { MetricsTurns } from '@dashboard/lib/types';
import { useSyncExternalStore } from 'react';

import { answer } from './answers';
import { endedRows, getDataVersion, subscribeLiveStore } from './live.mock';

export interface AsyncState<T> {
  data: T | undefined;
  error: Error | undefined;
  loading: boolean;
  refreshing: boolean;
  reload: () => void;
  patch(change: (data: T) => T): void;
}
export interface LiveOptions {
  minIntervalMs?: number;
}
export const LIVE_REFETCH_MIN_MS = 5000;
export const LIVE_REFETCH_FAST_MS = 1000;
export function __setLiveRefetchMinMsForTests(_ms: number | undefined): void {}
export interface JsonOptions {
  live?: boolean | LiveOptions;
}
export function reloadMountedQueries(): void {}

const noop = (): void => {};
const states = new Map<string, AsyncState<unknown>>();

function settled(path: string, data: unknown): AsyncState<unknown> {
  if (data === undefined) console.error(`control-panel mock: no answer for ${path}`);
  return {
    data,
    error: data === undefined ? new Error(`no answer for ${path}`) : undefined,
    loading: false,
    refreshing: false,
    reload: noop,
    patch: noop,
  };
}

/** The limit of a newest-turns path, or null for every other path. */
function newestLimit(path: string): number | null {
  const mark = path.indexOf('?');
  if ((mark === -1 ? path : path.slice(0, mark)) !== '/metrics/turns') return null;
  const query = new URLSearchParams(mark === -1 ? '' : path.slice(mark + 1));
  if (query.has('outcome')) return null;
  const limit = Number(query.get('limit'));
  return Number.isInteger(limit) && limit > 0 ? limit : null;
}

const newest = new Map<string, { version: number; state: AsyncState<unknown> }>();
function newestTurns(path: string, limit: number, version: number): AsyncState<unknown> {
  const held = newest.get(path);
  if (held !== undefined && held.version === version) return held.state;
  const recorded = answer(path) as MetricsTurns;
  const rows = [...endedRows(limit), ...recorded.rows].slice(0, limit);
  const state = settled(path, { ...recorded, rows, total: recorded.total + version });
  newest.set(path, { version, state });
  return state;
}

export function useJson<T>(path: string, _options: JsonOptions = {}): AsyncState<T> {
  const version = useSyncExternalStore(subscribeLiveStore, getDataVersion, getDataVersion);
  const limit = newestLimit(path);
  if (limit !== null && version > 0) return newestTurns(path, limit, version) as AsyncState<T>;
  let state = states.get(path);
  if (state === undefined) {
    state = settled(path, answer(path));
    states.set(path, state);
  }
  return state as AsyncState<T>;
}
