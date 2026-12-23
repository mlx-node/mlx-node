/**
 * What only MAIN knows of the computer, for Personal: sleep, the lock, the idle time and the battery. Told on each
 * change and on a slow beat, since no system tells of the idle time, and Windows and Linux tell of no unplugged cable.
 * Electron-free: `powerMonitor` comes in.
 */

import type { Presence } from '@mlx-node/dashboard';

export const PRESENCE_BEAT_MS = 30_000;

export interface PowerWatchDeps {
  /** Seconds since the last input. */
  idleSeconds(): number;
  onBattery(): boolean;
  /** Nobody hears a beat while this is false. */
  listens(): boolean;
  send(presence: Presence): void;
  /** `setTimeout`, returning its cancel. */
  delay(fn: () => void, ms: number): () => void;
}

export interface PowerWatch {
  /** What holds now, for a Control Panel that starts. */
  now(): Presence;
  slept(): void;
  woke(): void;
  locked(): void;
  unlocked(): void;
  batteryChanged(): void;
  dispose(): void;
}

export function createPowerWatch(deps: PowerWatchDeps): PowerWatch {
  let asleep = false;
  let locked = false;
  let cancelBeat: (() => void) | null = null;
  let disposed = false;

  function attempt<T>(read: () => T, fallback: T): T {
    try {
      return read();
    } catch {
      return fallback;
    }
  }

  function now(): Presence {
    const idle = attempt(() => deps.idleSeconds(), 0);
    return {
      asleep,
      onBattery: attempt(() => deps.onBattery(), false),
      locked,
      // No number is a computer in use.
      idleSeconds: Number.isFinite(idle) && idle > 0 ? idle : 0,
    };
  }

  function tell(): void {
    if (!disposed && deps.listens()) deps.send(now());
  }

  function beat(): void {
    cancelBeat = deps.delay(() => {
      if (disposed) return;
      tell();
      beat();
    }, PRESENCE_BEAT_MS);
  }
  beat();

  return {
    now,
    slept() {
      asleep = true;
      tell();
    },
    woke() {
      asleep = false;
      tell();
    },
    locked() {
      locked = true;
      tell();
    },
    unlocked() {
      // Somebody typed a password: the computer is awake, whatever event got lost.
      asleep = false;
      locked = false;
      tell();
    },
    batteryChanged: tell,
    dispose() {
      disposed = true;
      cancelBeat?.();
      cancelBeat = null;
    },
  };
}
