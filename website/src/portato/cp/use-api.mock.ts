// Served in place of the app's `lib/use-api.ts` in the Control Panel pictures: the same exports, `useJson` answered at
// once from src/data/control-panel.json. No request is made.
import { answer } from './answers';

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

export function useJson<T>(path: string, _options: JsonOptions = {}): AsyncState<T> {
  let state = states.get(path);
  if (state === undefined) {
    const data = answer(path);
    if (data === undefined) console.error(`control-panel mock: no answer for ${path}`);
    state = {
      data,
      error: data === undefined ? new Error(`no answer for ${path}`) : undefined,
      loading: false,
      refreshing: false,
      reload: noop,
      patch: noop,
    };
    states.set(path, state);
  }
  return state as AsyncState<T>;
}
