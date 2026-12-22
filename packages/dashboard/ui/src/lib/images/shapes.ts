import type { ImageSpeed, ImageTask, ImageTiming } from './types';

export interface ImageSize {
  width: number;
  height: number;
}

export interface ImageShape {
  id: string;
  /** The sides of the drawn ratio. */
  ratio: readonly [number, number];
  standard: ImageSize;
  large: ImageSize;
}

const shape = (
  ratio: readonly [number, number],
  standard: readonly [number, number],
  large: readonly [number, number],
): ImageShape => ({
  id: `${ratio[0]}:${ratio[1]}`,
  ratio,
  standard: { width: standard[0], height: standard[1] },
  large: { width: large[0], height: large[1] },
});

/** Every side is a multiple of 32, which the engine asks for. */
export const IMAGE_SHAPES: readonly ImageShape[] = [
  shape([1, 1], [1024, 1024], [2048, 2048]),
  shape([16, 9], [1344, 768], [2752, 1536]),
  shape([9, 16], [768, 1344], [1536, 2752]),
  shape([4, 3], [1152, 864], [2400, 1792]),
  shape([3, 4], [864, 1152], [1792, 2400]),
  shape([3, 2], [1248, 832], [2528, 1696]),
  shape([2, 3], [832, 1248], [1696, 2528]),
];

export const DEFAULT_SHAPE = IMAGE_SHAPES[0]!;

export function shapeById(id: string): ImageShape {
  return IMAGE_SHAPES.find((item) => item.id === id) ?? DEFAULT_SHAPE;
}

export function shapeSize(item: ImageShape, large: boolean): ImageSize {
  return large ? item.large : item.standard;
}

/** The box of `ratio` whose long side is `side` px. */
export function ratioBox(ratio: readonly [number, number], side: number): ImageSize {
  const scale = side / Math.max(ratio[0], ratio[1]);
  return { width: Math.round(ratio[0] * scale), height: Math.round(ratio[1] * scale) };
}

/** Steps of a run, as the engine's `IMAGE_STEPS`. */
export const IMAGE_STEPS: Record<ImageTask, Record<ImageSpeed, number>> = {
  create: { fast: 20, fine: 40 },
  edit: { fast: 20, fine: 40 },
};

/** An edit with no size draws about this many pixels. */
const SAME_SHAPE_PIXELS = 1024 * 1024;

/**
 * How long a run takes by the runs before it; null with none to go by. `sources` pictures are changed: each costs a
 * step about as much as a megapixel of the result, and the host gives the numbers of an edit for one source.
 */
export function estimateMs(
  timing: ImageTiming | null | undefined,
  run: { task: ImageTask; speed: ImageSpeed; size: ImageSize | null; sources: number; rewrite?: boolean },
): number | null {
  if (timing === null || timing === undefined) return null;
  const pixels = run.size === null ? SAME_SHAPE_PIXELS : run.size.width * run.size.height;
  const megapixels = pixels / 1_000_000;
  const amount = run.task === 'edit' ? (megapixels + Math.max(1, run.sources)) / 2 : megapixels;
  const rewriteMs = run.rewrite === true ? (timing.rewriteMs ?? 0) : 0;
  return timing.fixedMs + IMAGE_STEPS[run.task][run.speed] * amount * timing.msPerMegapixelStep + rewriteMs;
}
