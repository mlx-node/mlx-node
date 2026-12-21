/**
 * How long a picture takes on this device, from its last finished runs.
 *
 * The engine times the parts of a run, so the two numbers need no fit: the fixed part is reading the words and making
 * the final picture, and the rest goes by steps and size. Each number is the median of the last runs, so one run beside
 * a busy chat does not move it. A source picture of an edit costs a step about as much as one megapixel of the result:
 * the model looks at each source at about 1 megapixel.
 */

import { readFile } from 'node:fs/promises';

import type { ImageSpeed, ImagesState, ImageTask, ImageTiming } from './types.js';

const KEEP_RUNS = 8;

interface Sample {
  fixedMs: number;
  /** One step over one megapixel, source pictures counted. */
  unitMs: number;
}

export interface RunShape {
  task: ImageTask;
  speed: ImageSpeed;
  steps: number;
  width: number;
  height: number;
  sources: number;
}

type Samples = Record<ImageTask, Record<ImageSpeed, Sample[]>>;
type RewriteSamples = Record<ImageTask, number[]>;

const TASKS = ['create', 'edit'] as const;
const SPEEDS = ['fast', 'fine'] as const;

const emptySamples = (): Samples => ({ create: { fast: [], fine: [] }, edit: { fast: [], fine: [] } });
const emptyRewriteSamples = (): RewriteSamples => ({ create: [], edit: [] });

const units = (run: RunShape): number => run.steps * ((run.width * run.height) / 1_000_000 + run.sources);

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[middle]! : (sorted[middle - 1]! + sorted[middle]!) / 2;
}

const isTime = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0;

function readSamples(value: unknown): Sample[] {
  if (!Array.isArray(value)) return [];
  const samples: Sample[] = [];
  for (const item of value as unknown[]) {
    if (item === null || typeof item !== 'object') continue;
    const { fixedMs, unitMs } = item as Partial<Record<keyof Sample, unknown>>;
    if (isTime(fixedMs) && isTime(unitMs)) samples.push({ fixedMs, unitMs });
  }
  return samples.slice(-KEEP_RUNS);
}

function readTimes(value: unknown): number[] {
  if (!Array.isArray(value)) return [];
  const times: number[] = [];
  for (const item of value as unknown[]) {
    if (isTime(item)) times.push(item);
  }
  return times.slice(-KEEP_RUNS);
}

export class ImageTimings {
  private samples = emptySamples();
  private rewrite = emptyRewriteSamples();

  async load(path: string): Promise<void> {
    let stored: Partial<
      Record<ImageTask, Partial<Record<ImageSpeed, unknown>>> & {
        rewrite?: Partial<Record<ImageTask, unknown>>;
      }
    >;
    try {
      stored = (JSON.parse(await readFile(path, 'utf8')) ?? {}) as typeof stored;
    } catch {
      return;
    }
    for (const task of TASKS) {
      for (const speed of SPEEDS) this.samples[task][speed] = readSamples(stored[task]?.[speed]);
      this.rewrite[task] = readTimes(stored.rewrite?.[task]);
    }
  }

  toJson(): string {
    return JSON.stringify({ ...this.samples, rewrite: this.rewrite });
  }

  add(run: RunShape, measured: { encodeMs: number; denoiseMs: number; decodeMs: number }): void {
    const amount = units(run);
    if (amount <= 0) return;
    const sample = { fixedMs: measured.encodeMs + measured.decodeMs, unitMs: measured.denoiseMs / amount };
    this.samples[run.task][run.speed] = [...this.samples[run.task][run.speed], sample].slice(-KEEP_RUNS);
  }

  addRewrite(task: ImageTask, rewriteMs: number): void {
    if (!isTime(rewriteMs)) return;
    this.rewrite[task] = [...this.rewrite[task], rewriteMs].slice(-KEEP_RUNS);
  }

  estimateRewrite(task: ImageTask): number | null {
    const samples = this.rewrite[task];
    if (samples.length === 0) return null;
    return Math.round(median(samples));
  }

  /** The time `run` takes, its source pictures counted; null with no earlier run of its task and speed. */
  estimate(run: RunShape): number | null {
    const numbers = this.numbers(run.task, run.speed);
    return numbers === null ? null : Math.round(numbers.fixedMs + units(run) * numbers.unitMs);
  }

  /** For the page, which knows no source count before a run: the numbers of an edit are those with one source. */
  all(): ImagesState['timings'] {
    const of = (task: ImageTask, speed: ImageSpeed): ImageTiming | null => {
      const numbers = this.numbers(task, speed);
      if (numbers === null) return null;
      const rewriteMs = this.estimateRewrite(task);
      return {
        fixedMs: numbers.fixedMs,
        msPerMegapixelStep: numbers.unitMs * (task === 'edit' ? 2 : 1),
        ...(rewriteMs === null ? {} : { rewriteMs }),
      };
    };
    return {
      create: { fast: of('create', 'fast'), fine: of('create', 'fine') },
      edit: { fast: of('edit', 'fast'), fine: of('edit', 'fine') },
    };
  }

  private numbers(task: ImageTask, speed: ImageSpeed): Sample | null {
    const samples = this.samples[task][speed];
    if (samples.length === 0) return null;
    return {
      fixedMs: median(samples.map((sample) => sample.fixedMs)),
      unitMs: median(samples.map((sample) => sample.unitMs)),
    };
  }
}
