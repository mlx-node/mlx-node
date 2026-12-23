/** One block on the computer's idle sleep for every reason at once. Electron-free: `powerSaveBlocker` comes in. */

/** `sharing`: other devices use this computer. `personal`: a run of Personal works. */
export type AwakeReason = 'sharing' | 'personal';

/** Electron's `powerSaveBlocker`, for `prevent-app-suspension`. */
export interface SleepBlocker {
  start(): number;
  stop(id: number): void;
}

export interface KeepAwake {
  set(reason: AwakeReason, on: boolean): void;
  dispose(): void;
}

export function createKeepAwake(blocker: SleepBlocker): KeepAwake {
  const reasons = new Set<AwakeReason>();
  let id: number | null = null;

  function apply(): void {
    if (reasons.size > 0) {
      id ??= blocker.start();
      return;
    }
    if (id === null) return;
    blocker.stop(id);
    id = null;
  }

  return {
    set(reason, on) {
      if (on) reasons.add(reason);
      else reasons.delete(reason);
      apply();
    },
    dispose() {
      reasons.clear();
      apply();
    },
  };
}
