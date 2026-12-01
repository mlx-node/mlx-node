// Served in place of the app's `lib/live.ts` in the Control Panel pictures: one runtime snapshot at the frozen clock,
// no event stream. `seedLiveHistory` feeds the two minutes before it to the app's own `recordLiveSnapshot`, so the
// Engine card draws its activity strip from samples.
import { recordLiveSnapshot, resetLiveHistory } from '@dashboard/lib/live-history';
import type { RuntimeLive } from '@dashboard/lib/types';

import { cp } from './answers';

const live = cp.live as unknown as RuntimeLive;

let seeded = false;
/** The two minutes before the snapshot, for the Engine card's activity strip. */
export function seedLiveHistory(): void {
  if (seeded) return;
  seeded = true;
  resetLiveHistory();
  for (const sample of cp.liveHistory) {
    const process = live.processes[0]!;
    recordLiveSnapshot({
      ...live,
      now: sample.t,
      processes: [
        {
          ...process,
          ts: sample.t,
          work: { ms: sample.work },
          rates: { ...process.rates, outputTps: sample.outputTps },
          models: process.models.map((model, index) => ({ ...model, inFlight: index === 0 ? sample.inFlight : 0 })),
          turns: sample.t === live.now ? process.turns : [],
        },
      ],
    });
  }
}

const unsubscribe = (): void => {};
export function subscribeLiveStore(): () => void {
  return unsubscribe;
}
export function getRuntimeLive(): RuntimeLive | undefined {
  return live;
}
export function getDataVersion(): number {
  return 0;
}
export function useRuntimeLive(): RuntimeLive | undefined {
  return live;
}
export function useDataVersion(): number {
  return 0;
}
