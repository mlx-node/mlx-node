import { useEffect, useRef, useState, useSyncExternalStore } from 'react';

import { getJson } from './api';
import { getConnectionGeneration, subscribeConnection } from './connection';
import type { OnePasswordSwitch } from './onepassword-types';
import { hostOs } from './platform';

/** How often a guide reads the switch while the page shows and the switch is not on yet. */
export const SWITCH_READ_MS = 2_000;

export const SWITCH_UNKNOWN: OnePasswordSwitch = { app: 'unknown', sdk: 'unknown' };

/**
 * reading: no answer yet. closed: 1Password is not open. waiting: it runs with the switch off. ready: the switch is on.
 * manual: Portato cannot tell (not a Mac, or the read failed); the person says when it is done.
 */
export type SwitchGuidePhase = 'reading' | 'closed' | 'waiting' | 'ready' | 'manual';

export function switchGuidePhase(read: OnePasswordSwitch | undefined): SwitchGuidePhase {
  if (read === undefined) return 'reading';
  if (read.sdk === 'on') return 'ready';
  if (read.app === 'closed') return 'closed';
  if (read.app === 'running' && read.sdk === 'off') return 'waiting';
  return 'manual';
}

/** The last answer, so a guide that opens again starts from it instead of an empty footer. */
let last: { generation: number; read: OnePasswordSwitch } | null = null;

/**
 * MAIN's read of the 1Password SDK switch. While `enabled` it reads on mount, on window focus and when the page shows
 * again; with `poll` also every {@link SWITCH_READ_MS} while the page shows, until the switch is on or Portato cannot
 * tell. Only macOS can read it: elsewhere it is unknown at once, with no call.
 */
export function useOnePasswordSwitch(enabled: boolean, poll: boolean): OnePasswordSwitch | undefined {
  const generation = useSyncExternalStore(subscribeConnection, getConnectionGeneration, getConnectionGeneration);
  const mac = hostOs() === 'mac';
  const [kept, setKept] = useState<{ generation: number; read: OnePasswordSwitch } | null>(() =>
    last !== null && last.generation === generation ? last : null,
  );
  const read = !mac ? SWITCH_UNKNOWN : kept !== null && kept.generation === generation ? kept.read : undefined;
  const phase = switchGuidePhase(read);
  const live = poll && (phase === 'reading' || phase === 'closed' || phase === 'waiting');

  const ask = useRef<() => void>(() => {});
  useEffect(() => {
    if (!enabled || !mac) return;
    let alive = true;
    let asking = false;
    const once = (): void => {
      if (asking || document.visibilityState !== 'visible') return;
      asking = true;
      const started = getConnectionGeneration();
      const settle = (next: OnePasswordSwitch): void => {
        asking = false;
        if (!alive || started !== getConnectionGeneration()) return;
        last = { generation: started, read: next };
        setKept(last);
      };
      getJson<OnePasswordSwitch>('/onepassword/switch').then(settle, () => settle(SWITCH_UNKNOWN));
    };
    ask.current = once;
    once();
    window.addEventListener('focus', once);
    document.addEventListener('visibilitychange', once);
    return () => {
      alive = false;
      ask.current = () => {};
      window.removeEventListener('focus', once);
      document.removeEventListener('visibilitychange', once);
    };
  }, [enabled, mac, generation]);

  useEffect(() => {
    if (!enabled || !mac || !live) return;
    const timer = window.setInterval(() => ask.current(), SWITCH_READ_MS);
    return () => window.clearInterval(timer);
  }, [enabled, mac, live]);

  return enabled ? read : undefined;
}
