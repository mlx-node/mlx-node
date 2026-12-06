/**
 * The width of the Peek pane, the third column of the shell. `content` is the room the main column and the pane share:
 * the window less the sidebar. The width the user chose is kept in localStorage; the shown width fits it to the room.
 */

export const PANE_WIDTH_STORAGE_KEY = 'mlx-node:web-pane:v1';

/** The pane is never narrower than this; past this the main column gives way to it. */
export const PANE_MIN_PX = 320;
/** The main column keeps this much while the pane can still give way. */
export const MAIN_MIN_PX = 380;
/** Share of the room a pane takes until the user drags its divider. */
export const PANE_DEFAULT_SHARE = 0.46;
/** A divider let go this far past the minimum hides the pane. */
export const PANE_HIDE_PAST_PX = 96;

export interface PaneLimits {
  min: number;
  max: number;
}

/** The widths the pane may rest at. When both columns cannot have their minimum, the pane keeps its own. */
export function paneLimits(content: number): PaneLimits {
  return { min: PANE_MIN_PX, max: Math.max(PANE_MIN_PX, Math.floor(content - MAIN_MIN_PX)) };
}

export function clampPaneWidth(width: number, limits: PaneLimits): number {
  return Math.min(limits.max, Math.max(limits.min, Math.round(width)));
}

export function defaultPaneWidth(content: number): number {
  return clampPaneWidth(content * PANE_DEFAULT_SHARE, paneLimits(content));
}

/** The width the pane shows at: the one the user chose, else the default, fitted to the room. */
export function fitPaneWidth(chosen: number | null, content: number): number {
  return chosen === null ? defaultPaneWidth(content) : clampPaneWidth(chosen, paneLimits(content));
}

export function isPaneWidth(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= PANE_MIN_PX && value <= 100_000;
}

export function readPaneWidth(): number | null {
  try {
    const stored = globalThis.localStorage?.getItem(PANE_WIDTH_STORAGE_KEY);
    if (stored === null || stored === undefined) return null;
    const width = Number(stored);
    return isPaneWidth(width) ? width : null;
  } catch {
    return null;
  }
}

/** `null` forgets the choice, so the pane goes back to the default share. */
export function storePaneWidth(width: number | null): void {
  try {
    if (width === null) globalThis.localStorage?.removeItem(PANE_WIDTH_STORAGE_KEY);
    else globalThis.localStorage?.setItem(PANE_WIDTH_STORAGE_KEY, String(Math.round(width)));
  } catch {
    // The width still applies to this window.
  }
}
