/** What a picture file is, from its first bytes. The name and the stated type of a given file are never trusted. */

import type { ImageRecord } from './types.js';

export interface PictureInfo {
  mimeType: ImageRecord['mimeType'];
  width: number;
  height: number;
}

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

export const PICTURE_EXTENSIONS: Record<ImageRecord['mimeType'], string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/webp': 'webp',
};

/** The type and size of a PNG, JPEG or WebP; null for anything else. */
export function readPictureInfo(bytes: Buffer): PictureInfo | null {
  const info = readPng(bytes) ?? readJpeg(bytes) ?? readWebp(bytes);
  return info !== null && info.width > 0 && info.height > 0 ? info : null;
}

const tag = (bytes: Buffer, at: number): string => bytes.toString('latin1', at, at + 4);

function readPng(bytes: Buffer): PictureInfo | null {
  if (bytes.length < 24 || !PNG_SIGNATURE.every((byte, index) => bytes[index] === byte)) return null;
  if (tag(bytes, 12) !== 'IHDR') return null;
  return { mimeType: 'image/png', width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20) };
}

function readJpeg(bytes: Buffer): PictureInfo | null {
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  let at = 2;
  let sideways = false;
  while (at + 4 <= bytes.length) {
    if (bytes[at] !== 0xff) return null;
    const marker = bytes[at + 1]!;
    if (marker === 0xff) {
      at += 1;
      continue;
    }
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
      at += 2;
      continue;
    }
    // The scan, or the end of the picture, with no frame header before it.
    if (marker === 0xda || marker === 0xd9) return null;
    const isFrame = marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
    if (isFrame) {
      if (at + 9 > bytes.length) return null;
      const [height, width] = [bytes.readUInt16BE(at + 5), bytes.readUInt16BE(at + 7)];
      return { mimeType: 'image/jpeg', ...(sideways ? { width: height, height: width } : { width, height }) };
    }
    const length = bytes.readUInt16BE(at + 2);
    if (length < 2) return null;
    if (marker === 0xe1) sideways ||= isSideways(bytes.subarray(at + 4, at + 2 + length));
    at += 2 + length;
  }
  return null;
}

/** Whether an EXIF segment says the picture is stored on its side (orientations 5 to 8), as phones do. */
function isSideways(segment: Buffer): boolean {
  if (segment.length < 14 || segment.toString('latin1', 0, 6) !== 'Exif\0\0') return false;
  const tiff = segment.subarray(6);
  const order = tiff.toString('latin1', 0, 2);
  if (order !== 'II' && order !== 'MM') return false;
  const u16 = (at: number): number => (order === 'II' ? tiff.readUInt16LE(at) : tiff.readUInt16BE(at));
  const directory = order === 'II' ? tiff.readUInt32LE(4) : tiff.readUInt32BE(4);
  if (directory + 2 > tiff.length) return false;
  for (let entry = 0; entry < u16(directory); entry += 1) {
    const at = directory + 2 + entry * 12;
    if (at + 12 > tiff.length) return false;
    if (u16(at) === 0x0112) return u16(at + 8) >= 5 && u16(at + 8) <= 8;
  }
  return false;
}

function readWebp(bytes: Buffer): PictureInfo | null {
  if (bytes.length < 30 || tag(bytes, 0) !== 'RIFF' || tag(bytes, 8) !== 'WEBP') return null;
  const mimeType = 'image/webp';
  switch (tag(bytes, 12)) {
    case 'VP8 ':
      if (bytes[23] !== 0x9d || bytes[24] !== 0x01 || bytes[25] !== 0x2a) return null;
      return { mimeType, width: bytes.readUInt16LE(26) & 0x3fff, height: bytes.readUInt16LE(28) & 0x3fff };
    case 'VP8L': {
      if (bytes[20] !== 0x2f) return null;
      const bits = bytes.readUInt32LE(21);
      return { mimeType, width: (bits & 0x3fff) + 1, height: ((bits >>> 14) & 0x3fff) + 1 };
    }
    case 'VP8X':
      return { mimeType, width: bytes.readUIntLE(24, 3) + 1, height: bytes.readUIntLE(27, 3) + 1 };
    default:
      return null;
  }
}

/** The size the engine gives an edit with no size: the shape of its last source, around `targetSide^2` pixels, sides of 32. */
export function editSize(
  last: { width: number; height: number },
  targetSide = 1024,
): { width: number; height: number } {
  const ratio = last.width / last.height;
  const width = Math.sqrt(targetSide * targetSide * ratio);
  const side = (length: number): number => Math.min(4096, Math.max(32, Math.round(length / 32) * 32));
  return { width: side(width), height: side(width / ratio) };
}
