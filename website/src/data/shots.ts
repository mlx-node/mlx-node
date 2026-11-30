/**
 * The live Portato captures on the site: the four Control Panel pages of the /portato gallery (C'3), with their sizes.
 * The final capture of 2026-11-30, exported to sRGB WebP with no metadata. Every other Portato picture on the site is
 * drawn with the app's own components (src/portato), not captured.
 */
export type Theme = 'light' | 'dark';

/** Who, where and when, for the gallery's line (F2 check 7). From the capture manifest. */
export const capture = {
  model: 'Qwen3.8-27B',
  thinking: 'High',
  machine: 'M5 Max',
  date: '2026-11-30',
  /**
   * Every tok/s figure visible in the four pictures (from the capture manifest): Metrics Speed 867 and 84.5 (per turn
   * 733 and 74.6), Speculation 84.5, Models 85.2, Engine 75.1 and 71.7 (light) and 78.9 and 77.4 (dark). A speed in a
   * picture is from one session, so scripts/check-numbers.mjs fails when one of these is printed with "tok/s" in any
   * text (J5).
   */
  speedsInPictures: ['867', '733', '84.5', '74.6', '85.2', '75.1', '71.7', '78.9', '77.4'],
} as const;

export interface Shot {
  /** Pixel size of the capture: the 1280 x 800 window at 2x. */
  width: number;
  height: number;
}

export const shots = {
  'metrics-speed': { width: 2560, height: 1600 },
  'metrics-speculation': { width: 2560, height: 1600 },
  models: { width: 2560, height: 1600 },
  engine: { width: 2560, height: 1600 },
} satisfies Record<string, Shot>;

export type ShotName = keyof typeof shots;

export const shotFile = (name: ShotName, theme: Theme) => `/shots/${name}-${theme}.webp`;
