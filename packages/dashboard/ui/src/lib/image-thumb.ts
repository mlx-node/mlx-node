/**
 * The small picture of a sent image: its size and transparency read from the file header, then one crop and shrink to
 * a few-KB WebP. Only an open card decodes the full picture.
 */

/** What a picture's first bytes say. */
export interface ImageHeader {
  width: number;
  height: number;
  /** A PNG of colour type 4 or 6, or with a `tRNS` chunk. Never a JPEG. */
  alpha: boolean;
}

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

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] as const;

function u16(bytes: Uint8Array, at: number): number {
  return (bytes[at]! << 8) | bytes[at + 1]!;
}

function u32(bytes: Uint8Array, at: number): number {
  return bytes[at]! * 0x1000000 + ((bytes[at + 1]! << 16) | (bytes[at + 2]! << 8) | bytes[at + 3]!);
}

function ascii(bytes: Uint8Array, at: number, length: number): string {
  let text = '';
  for (let i = at; i < at + length && i < bytes.length; i++) text += String.fromCharCode(bytes[i]!);
  return text;
}

function pngHeader(bytes: Uint8Array): ImageHeader | null {
  if (bytes.length < 33) return null;
  for (let i = 0; i < PNG_SIGNATURE.length; i++) if (bytes[i] !== PNG_SIGNATURE[i]) return null;
  if (u32(bytes, 8) !== 13 || ascii(bytes, 12, 4) !== 'IHDR') return null;
  const width = u32(bytes, 16);
  const height = u32(bytes, 20);
  const colorType = bytes[25]!;
  let alpha = colorType === 4 || colorType === 6;
  for (let at = 33; at + 8 <= bytes.length;) {
    const type = ascii(bytes, at + 4, 4);
    if (type === 'IDAT' || type === 'IEND') break;
    if (type === 'tRNS') alpha = true;
    // An orientation tag turns the decoded picture: only the decoder knows its size then.
    if (type === 'eXIf') return null;
    at += 12 + u32(bytes, at);
  }
  return width > 0 && height > 0 ? { width, height, alpha } : null;
}

/** Whether an APP1 payload (`start` to `end`) is Exif with an orientation other than "as stored". */
function exifTurned(bytes: Uint8Array, start: number, end: number): boolean {
  if (end - start < 14 || ascii(bytes, start, 4) !== 'Exif' || bytes[start + 4] !== 0 || bytes[start + 5] !== 0) {
    return false;
  }
  const tiff = start + 6;
  const order = ascii(bytes, tiff, 2);
  if (order !== 'II' && order !== 'MM') return false;
  const little = order === 'II';
  const read16 = (at: number): number => (little ? bytes[at]! | (bytes[at + 1]! << 8) : u16(bytes, at));
  const read32 = (at: number): number =>
    little
      ? bytes[at + 3]! * 0x1000000 + (bytes[at]! | (bytes[at + 1]! << 8) | (bytes[at + 2]! << 16))
      : u32(bytes, at);
  const ifd = tiff + read32(tiff + 4);
  if (ifd + 2 > end) return false;
  const count = read16(ifd);
  for (let i = 0; i < count; i++) {
    const entry = ifd + 2 + i * 12;
    if (entry + 12 > end) return false;
    if (read16(entry) === 0x0112) {
      const value = read16(entry + 8);
      return value > 1 && value <= 8;
    }
  }
  return false;
}

/** SOF0 to SOF15, less DHT (C4), JPG (C8) and DAC (CC). */
function isFrameHeader(marker: number): boolean {
  return marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
}

function jpegHeader(bytes: Uint8Array): ImageHeader | null {
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  let at = 2;
  while (at + 4 <= bytes.length) {
    if (bytes[at] !== 0xff) return null;
    const marker = bytes[at + 1]!;
    if (marker === 0xff) {
      at += 1;
      continue;
    }
    if (marker === 0x01 || marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7)) {
      at += 2;
      continue;
    }
    if (marker === 0xd9 || marker === 0xda) return null;
    const length = u16(bytes, at + 2);
    if (length < 2) return null;
    if (isFrameHeader(marker)) {
      if (at + 9 > bytes.length) return null;
      const height = u16(bytes, at + 5);
      const width = u16(bytes, at + 7);
      return width > 0 && height > 0 ? { width, height, alpha: false } : null;
    }
    if (marker === 0xe1 && exifTurned(bytes, at + 4, Math.min(bytes.length, at + 2 + length))) return null;
    at += 2 + length;
  }
  return null;
}

/**
 * Width, height and "can hold transparency" from a PNG's IHDR (and `tRNS`) or a JPEG's frame header; null for any
 * other type, a damaged header, or a picture an orientation tag turns: those take one full decode for the size.
 */
export function readImageHeader(bytes: Uint8Array): ImageHeader | null {
  return pngHeader(bytes) ?? jpegHeader(bytes);
}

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
