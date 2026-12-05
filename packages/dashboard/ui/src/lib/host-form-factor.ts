/**
 * Laptop or desktop, for the picture of this computer. The engine reads it from the hardware and writes it in its
 * heartbeat; the page keeps the last answer on the device, so it is right at once on a later launch, also with no
 * engine running. Unknown until an engine has answered once.
 */

import { useEffect, useSyncExternalStore } from 'react';

import { getRuntimeLive, subscribeLiveStore } from './live';
import type { HostOs } from './platform';
import type { RuntimeLive } from './types';

export type HostFormFactor = 'laptop' | 'desktop';
export type DeviceIconKind = 'laptop' | 'monitor';

export const FORM_FACTOR_STORAGE_KEY = 'mlx-node:host-form-factor:v1';

/** undefined until the first read of the device storage in this window. */
let remembered: HostFormFactor | null | undefined;

function parse(value: unknown): HostFormFactor | null {
  return value === 'laptop' || value === 'desktop' ? value : null;
}

/** The answer of any engine in the snapshot: they all run on this machine. */
export function liveFormFactor(live: RuntimeLive | undefined): HostFormFactor | null {
  for (const process of live?.processes ?? []) {
    const value = parse(process.formFactor);
    if (value !== null) return value;
  }
  return null;
}

/** The last answer this window or an earlier launch kept; null when none was ever kept. */
export function rememberedFormFactor(): HostFormFactor | null {
  if (remembered === undefined) {
    try {
      remembered = parse(globalThis.localStorage?.getItem(FORM_FACTOR_STORAGE_KEY));
    } catch {
      remembered = null;
    }
  }
  return remembered;
}

/** Keep an engine's answer; the device storage is written only when it differs (the data folder can move Macs). */
export function rememberFormFactor(value: HostFormFactor): void {
  if (rememberedFormFactor() === value) return;
  remembered = value;
  try {
    globalThis.localStorage?.setItem(FORM_FACTOR_STORAGE_KEY, value);
  } catch {
    // Still kept for this window.
  }
}

/** Only a Mac known to be a laptop draws a laptop; unknown draws the neutral monitor. */
export function deviceIconKind(os: HostOs, formFactor: HostFormFactor | null): DeviceIconKind {
  return os === 'mac' && formFactor === 'laptop' ? 'laptop' : 'monitor';
}

/** Reads the shared live watch; never fetches and never starts an engine. */
export function useHostFormFactor(): HostFormFactor | null {
  const live = useSyncExternalStore(
    subscribeLiveStore,
    () => liveFormFactor(getRuntimeLive()),
    () => null,
  );
  useEffect(() => {
    if (live !== null) rememberFormFactor(live);
  }, [live]);
  return live ?? rememberedFormFactor();
}

/** Tests only: forget the value read from the device storage. */
export function resetRememberedFormFactor(): void {
  remembered = undefined;
}
