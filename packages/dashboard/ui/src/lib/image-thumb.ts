/**
 * The small picture of a sent image: one crop and shrink to a few-KB WebP. Only an open card decodes the full picture.
 */

import type { ImageHeader } from '../../../src/chat/image-header.js';

/** A made thumbnail: its blob URL and the picture's size in pixels. */
export interface ImageThumb {
  url: string;
  width: number;
  height: number;
}

/** Device pixels of a tile's height: 48 px at 2x. */
const THUMB_HEIGHT = 96;
/** Thumbnails made at once; each holds one decoded crop. */
const THUMB_JOBS = 2;

/** A tile is 96 by 48 px, not 48 square, for a picture wider than 2:1. */
export function isWideImage(width: number, height: number): boolean {
  return width > 2 * height;
}

/** What a tile shows: a square from the top, centred across; past 2:1, the centred 2:1 middle. */
export function thumbCrop(width: number, height: number): { sx: number; sy: number; sw: number; sh: number } {
  if (isWideImage(width, height)) {
    const sw = 2 * height;
    return { sx: Math.floor((width - sw) / 2), sy: 0, sw, sh: height };
  }
  const side = Math.min(width, height);
  return { sx: Math.floor((width - side) / 2), sy: 0, sw: side, sh: side };
}

let running = 0;
const waiting: Array<() => void> = [];

function acquire(): Promise<void> {
  if (running < THUMB_JOBS) {
    running += 1;
    return Promise.resolve();
  }
  return new Promise((resolve) => waiting.push(resolve));
}

/** Hands the slot to the next job, so no more than {@link THUMB_JOBS} run. */
function release(): void {
  const next = waiting.shift();
  if (next === undefined) running -= 1;
  else next();
}

async function encodeThumb(blob: Blob, header: ImageHeader | null): Promise<ImageThumb | null> {
  let full: ImageBitmap | null = null;
  try {
    let source: ImageBitmapSource = blob;
    let width = header?.width ?? 0;
    let height = header?.height ?? 0;
    if (header === null) {
      full = await createImageBitmap(blob);
      source = full;
      width = full.width;
      height = full.height;
    }
    const crop = thumbCrop(width, height);
    const outHeight = Math.min(THUMB_HEIGHT, crop.sh);
    const outWidth = Math.max(1, Math.round((outHeight * crop.sw) / crop.sh));
    const bitmap = await createImageBitmap(source, crop.sx, crop.sy, crop.sw, crop.sh, {
      resizeWidth: outWidth,
      resizeHeight: outHeight,
      resizeQuality: 'medium',
    });
    try {
      const canvas = new OffscreenCanvas(outWidth, outHeight);
      const ctx = canvas.getContext('2d');
      if (ctx === null) return null;
      ctx.drawImage(bitmap, 0, 0);
      const thumb = await canvas.convertToBlob({ type: 'image/webp' });
      return { url: URL.createObjectURL(thumb), width, height };
    } finally {
      bitmap.close();
    }
  } catch {
    return null;
  } finally {
    full?.close();
  }
}

/**
 * The tile's picture of `blob`, drawn at 2x, with the picture's size; null when the page cannot decode it.
 * `wanted` is asked when the job's turn comes: false skips the decode and gives null.
 */
export async function makeThumb(
  blob: Blob,
  header: ImageHeader | null,
  wanted: () => boolean = () => true,
): Promise<ImageThumb | null> {
  await acquire();
  try {
    return wanted() ? await encodeThumb(blob, header) : null;
  } finally {
    release();
  }
}
