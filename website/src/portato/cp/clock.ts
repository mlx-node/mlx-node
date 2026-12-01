/** A UTC wall-clock ms of the data as an epoch ms in the visitor's zone: the same clock reading everywhere. */
export function toLocal(wall: number): number {
  return wall + new Date(wall).getTimezoneOffset() * 60_000;
}

/**
 * The frozen clock as a UTC wall clock: control-panel.json's `meta.now` (check-portato-mock holds the two equal). It is
 * not read from that file: lib/format.ts reads this module (src/build/portato-clock.ts), and the picture island of /
 * and /portato would then ship the whole Control Panel data.
 */
export const WALL_NOW = Date.UTC(2026, 10, 30, 21, 30);

/** The clock of the Control Panel pictures at rest. */
export const NOW = toLocal(WALL_NOW);

let ahead = 0;
/**
 * Moves the clock `ms` past `NOW`: the live feed of /panel-frame (live.mock.ts) is that far into its replay. Nothing
 * else calls it, so the pictures of / and /portato stay at `NOW`.
 */
export function setClockAhead(ms: number): void {
  ahead = ms;
}

/** `Date` for the app modules that read the clock (src/build/portato-clock.ts): "now" is the pictures' clock. */
export class FrozenDate extends Date {
  constructor(...args: unknown[]) {
    if (args.length === 0) super(NOW + ahead);
    else super(...(args as [number]));
  }

  static override now(): number {
    return NOW + ahead;
  }
}
