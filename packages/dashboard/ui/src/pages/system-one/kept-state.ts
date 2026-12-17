import { type Dispatch, type SetStateAction, useSyncExternalStore } from 'react';

/**
 * State that outlives its page (System One, Images). Leaving a page unmounts it, but a run goes on in the engine: the
 * input, the run and its result stay here, and async work started by the page before it left still lands here.
 */
export interface Kept<T> {
  readonly get: () => T;
  readonly set: Dispatch<SetStateAction<T>>;
  readonly subscribe: (listener: () => void) => () => void;
}

const resets = new Set<() => void>();

export function kept<T>(initial: T): Kept<T> {
  let value = initial;
  const listeners = new Set<() => void>();
  const notify = (): void => {
    for (const listener of listeners) listener();
  };
  resets.add(() => {
    value = initial;
    notify();
  });
  return {
    get: () => value,
    set: (next) => {
      const resolved = typeof next === 'function' ? (next as (prev: T) => T)(value) : next;
      if (Object.is(resolved, value)) return;
      value = resolved;
      notify();
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

/** `useState` over a {@link Kept} value. */
export function useKept<T>(cell: Kept<T>): [T, Dispatch<SetStateAction<T>>] {
  return [useSyncExternalStore(cell.subscribe, cell.get, cell.get), cell.set];
}

/** A ref that outlives the page, for flags and handles that async work reads after the page left. */
export function keptRef<T>(initial: T): { current: T } {
  const ref = { current: initial };
  resets.add(() => {
    ref.current = initial;
  });
  return ref;
}

/** Back to a first visit. For tests, which render the page many times in one process. */
export function forgetKeptState(): void {
  for (const reset of resets) reset();
}
