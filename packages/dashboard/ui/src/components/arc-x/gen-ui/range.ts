/**
 * The range of a `Slider` or a `NumberField` as the engine reads it (`range` in `crates/mlx-genui/src/catalog.rs`), and
 * the value a person's own change keeps by the engine's rule (docs/intelligent-ui.md 5.4). A value the host holds shows
 * as it is.
 */

import type { UiNode } from '@mlx-node/genui/types';

import { numberProp } from './scope';

export interface UiRange {
  min: number | undefined;
  max: number | undefined;
  step: number;
}

/** A slider runs 0 to 100 unless it says otherwise; a max under the min is the min; a step of 0 or less is 1. */
export function rangeOf(node: UiNode, slider: boolean): UiRange {
  let min = numberProp(node, 'min');
  let max = numberProp(node, 'max');
  if (slider) {
    min ??= 0;
    max ??= 100;
  }
  if (min !== undefined && max !== undefined && max < min) max = min;
  const step = numberProp(node, 'step');
  return { min, max, step: step !== undefined && step > 0 ? step : 1 };
}

/** Rust's `f64::round`: halves go away from zero. */
function roundHalfAway(value: number): number {
  return Math.sign(value) * Math.round(Math.abs(value));
}

/** Where the steps count from (`grid_start` in the engine): a min under one step that does not reach the max in whole
 *  steps is only a limit, so 1,000 to 1,000,000 by 5,000 goes 5,000, 10,000. */
export function gridStart({ min, max, step }: UiRange): number {
  if (min === undefined || max === undefined) return min ?? 0;
  const steps = (max - min) / step;
  const reaches = Math.abs(steps - Math.round(steps)) < 1e-9;
  return min > 0 && min < step && !reaches ? 0 : min;
}

/**
 * At or past a limit, the limit, on the step grid or not; else snapped to the grid, float noise rounded off below 1e6,
 * then clamped, so a min with more than 9 decimals is kept.
 */
export function fixRange(x: number, range: UiRange): number {
  const { min, max, step } = range;
  if (max !== undefined && x >= max) return max;
  if (min !== undefined && x <= min) return min;
  const base = gridStart(range);
  let y = base + roundHalfAway((x - base) / step) * step;
  if (Math.abs(y) < 1e6) y = roundHalfAway(y * 1e9) / 1e9;
  if (min !== undefined) y = Math.max(y, min);
  if (max !== undefined) y = Math.min(y, max);
  return y === 0 ? 0 : y;
}
