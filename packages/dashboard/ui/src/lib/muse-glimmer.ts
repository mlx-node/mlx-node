/** What Onboarding says about Muse Glimmer 1.5, and from how much memory it offers the model. */

import type { HostResponse } from './types';

/** The catalog label of the model that gets the wide card. */
export const MUSE_GLIMMER = 'Muse-Glimmer-1.5-30B';

const GIB = 2 ** 30;
const ONBOARDING_MEMORY_GB = 32;

/**
 * Onboarding offers the model from 32 GB; the Models page keeps the catalog's own floor. The reading is rounded: a PC
 * with 32 GB reports a little less, because its firmware keeps a part.
 */
export function museFitsOnboarding(host: HostResponse | undefined): boolean {
  return host !== undefined && Math.round(host.totalMemBytes / GIB) >= ONBOARDING_MEMORY_GB;
}

export const MUSE_BLURB = "Meta's open model for coding and long jobs with tools. It reads text, not pictures.";

export interface MuseFigure {
  value: string;
  label: string;
}

/** Memory and speed as measured: #611 on an M5 Max, #618 on a DGX Spark. */
export function museFigures(platform: string | undefined): readonly MuseFigure[] {
  return [
    { value: 'About 19 GB', label: 'Memory in use' },
    platform === undefined || platform === 'darwin'
      ? { value: '148 tokens/s', label: 'Top speed, M5 Max' }
      : { value: '106 tokens/s', label: 'Top speed, DGX Spark' },
  ];
}

export interface MuseScore {
  /** The catalog label. */
  model: string;
  name: string;
  /** Percent. */
  score: number;
}

/** DeepSWE v1.1, from the model card of `meta-models/Muse-Glimmer-1.5-30B`. */
export const MUSE_SCORES: readonly MuseScore[] = [
  { model: MUSE_GLIMMER, name: 'Muse Glimmer 1.5', score: 74.1 },
  { model: 'Qwen4-35B-A3B', name: 'Qwen4 35B', score: 63 },
  { model: 'Qwen3.8-27B', name: 'Qwen3.8 27B', score: 49.1 },
  { model: 'Inkling-2-Mini', name: 'Inkling 2 Mini', score: 48.2 },
];

export const MUSE_SCORES_NOTE = 'DeepSWE v1.1, measured by Meta on the full-size models.';
