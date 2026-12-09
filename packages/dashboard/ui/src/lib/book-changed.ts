/**
 * The Password book, or whether Peek may fill, changed from this window: a Peek save, update, make or remove, a page
 * that asked for a passkey, an Add or a Remove on the Password book page, an account or a switch in Settings. The
 * Control Panel pushes no such event, and the Peek pane sits beside the main column, so no window focus marks it
 * either: the book page, the Integrations row and each Peek tab's key read again on each one.
 */

const listeners = new Set<() => void>();
let generation = 0;

/** Tells every reader once. */
export function bookChanged(): void {
  generation += 1;
  for (const listener of listeners) listener();
}

/** Calls `listener` on each change until the returned function stops it. */
export function subscribeBookChanged(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** How many changes so far, for `useSyncExternalStore`. */
export function bookGeneration(): number {
  return generation;
}

/** Settles as `call` does; the readers are told once it settles, failed too: a call that failed may still have acted. */
export function changesBook<T>(call: Promise<T>): Promise<T> {
  return call.finally(bookChanged);
}
