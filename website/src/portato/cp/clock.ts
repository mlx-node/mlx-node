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

/** The frozen clock of the Control Panel pictures. */
export const NOW = toLocal(WALL_NOW);

/** `Date` for the app modules that read the clock (src/build/portato-clock.ts): "now" is the frozen clock. */
export class FrozenDate extends Date {
  constructor(...args: unknown[]) {
    if (args.length === 0) super(NOW);
    else super(...(args as [number]));
  }

  static override now(): number {
    return NOW;
  }
}
