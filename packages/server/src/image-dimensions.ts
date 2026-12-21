/** Minimal header-only dimension reader for PNG, JPEG, and WebP buffers. Never throws. */
export interface ImageDimensions {
  width: number;
  height: number;
}

const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] as const;

function matchesBytes(buf: Uint8Array, offset: number, expected: readonly number[]): boolean {
  if (offset < 0 || offset + expected.length > buf.length) return false;
  for (let i = 0; i < expected.length; i += 1) {
    if (buf[offset + i] !== expected[i]) return false;
  }
  return true;
}

function matchesAscii(buf: Uint8Array, offset: number, tag: string): boolean {
  if (offset < 0 || offset + tag.length > buf.length) return false;
  for (let i = 0; i < tag.length; i += 1) {
    if (buf[offset + i] !== tag.charCodeAt(i)) return false;
  }
  return true;
}

function readU16BE(buf: Uint8Array, offset: number): number {
  return ((buf[offset]! << 8) | buf[offset + 1]!) >>> 0;
}

function readU16LE(buf: Uint8Array, offset: number): number {
  return (buf[offset]! | (buf[offset + 1]! << 8)) >>> 0;
}

function readU32BE(buf: Uint8Array, offset: number): number {
  return ((buf[offset]! << 24) | (buf[offset + 1]! << 16) | (buf[offset + 2]! << 8) | buf[offset + 3]!) >>> 0;
}

function readU32LE(buf: Uint8Array, offset: number): number {
  return (buf[offset]! | (buf[offset + 1]! << 8) | (buf[offset + 2]! << 16) | (buf[offset + 3]! << 24)) >>> 0;
}

function readPngDimensions(buf: Uint8Array): ImageDimensions | undefined {
  if (buf.length < 24 || !matchesBytes(buf, 0, PNG_MAGIC) || !matchesAscii(buf, 12, 'IHDR')) return undefined;
  const width = readU32BE(buf, 16);
  const height = readU32BE(buf, 20);
  return width > 0 && height > 0 ? { width, height } : undefined;
}

function readWebpDimensions(buf: Uint8Array): ImageDimensions | undefined {
  if (buf.length < 25 || !matchesAscii(buf, 0, 'RIFF') || !matchesAscii(buf, 8, 'WEBP')) return undefined;
  if (matchesAscii(buf, 12, 'VP8X')) {
    if (buf.length < 30) return undefined;
    const width = 1 + (buf[24]! | (buf[25]! << 8) | (buf[26]! << 16));
    const height = 1 + (buf[27]! | (buf[28]! << 8) | (buf[29]! << 16));
    return width > 0 && height > 0 ? { width, height } : undefined;
  }
  if (matchesAscii(buf, 12, 'VP8 ')) {
    if (buf.length < 30) return undefined;
    if (buf[23] !== 0x9d || buf[24] !== 0x01 || buf[25] !== 0x2a) return undefined;
    const width = readU16LE(buf, 26) & 0x3fff;
    const height = readU16LE(buf, 28) & 0x3fff;
    return width > 0 && height > 0 ? { width, height } : undefined;
  }
  if (matchesAscii(buf, 12, 'VP8L')) {
    if (buf.length < 25 || buf[20] !== 0x2f) return undefined;
    const bits = readU32LE(buf, 21);
    const width = (bits & 0x3fff) + 1;
    const height = ((bits >>> 14) & 0x3fff) + 1;
    return width > 0 && height > 0 ? { width, height } : undefined;
  }
  return undefined;
}

function isJpegSofMarker(marker: number): boolean {
  return (
    marker >= 0xc0 &&
    marker <= 0xcf &&
    marker !== 0xc4 && // DHT
    marker !== 0xc8 && // JPG
    marker !== 0xcc // DAC
  );
}

function readExifOrientation(buf: Uint8Array, payloadStart: number, payloadEnd: number): number | undefined {
  // EXIF APP1 payload starts with "Exif\0\0" followed by a TIFF header ("II" or "MM", magic 42, IFD0 offset).
  if (payloadEnd - payloadStart < 14) return undefined;
  if (
    buf[payloadStart] !== 0x45 ||
    buf[payloadStart + 1] !== 0x78 ||
    buf[payloadStart + 2] !== 0x69 ||
    buf[payloadStart + 3] !== 0x66 ||
    buf[payloadStart + 4] !== 0x00 ||
    buf[payloadStart + 5] !== 0x00
  ) {
    return undefined;
  }
  const tiff = payloadStart + 6;
  const littleEndian = buf[tiff] === 0x49 && buf[tiff + 1] === 0x49;
  const bigEndian = buf[tiff] === 0x4d && buf[tiff + 1] === 0x4d;
  if (!littleEndian && !bigEndian) return undefined;
  const u16 = (at: number): number => (littleEndian ? readU16LE(buf, at) : readU16BE(buf, at));
  const u32 = (at: number): number => (littleEndian ? readU32LE(buf, at) : readU32BE(buf, at));
  if (u16(tiff + 2) !== 42) return undefined;
  const ifdOffset = u32(tiff + 4);
  const ifdStart = tiff + ifdOffset;
  if (ifdStart < tiff || ifdStart + 2 > payloadEnd) return undefined;
  const count = u16(ifdStart);
  let cursor = ifdStart + 2;
  for (let i = 0; i < count; i += 1) {
    if (cursor + 12 > payloadEnd) break;
    const tag = u16(cursor);
    if (tag === 0x0112) {
      return u16(cursor + 8);
    }
    cursor += 12;
  }
  return undefined;
}

function readJpegDimensions(buf: Uint8Array): ImageDimensions | undefined {
  const len = buf.length;
  if (len < 4 || buf[0] !== 0xff || buf[1] !== 0xd8) return undefined;
  let offset = 2;
  let orientation: number | undefined;
  let rawWidth = 0;
  let rawHeight = 0;
  while (offset < len) {
    while (offset < len && buf[offset] !== 0xff) offset += 1;
    while (offset < len && buf[offset] === 0xff) offset += 1;
    if (offset >= len) break;
    const marker = buf[offset]!;
    offset += 1;
    if (marker === 0xd9 || marker === 0xda) break; // EOI / SOS
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue; // Standalone markers
    if (offset + 2 > len) break;
    const segLen = readU16BE(buf, offset);
    if (segLen < 2 || offset + segLen > len) break;
    if (marker === 0xe1 && orientation === undefined) {
      orientation = readExifOrientation(buf, offset + 2, offset + segLen);
    } else if (isJpegSofMarker(marker)) {
      if (segLen < 7) return undefined;
      rawHeight = readU16BE(buf, offset + 3);
      rawWidth = readU16BE(buf, offset + 5);
      break;
    }
    offset += segLen;
  }
  if (rawWidth <= 0 || rawHeight <= 0) return undefined;
  // EXIF orientations 5..8 rotate 90°/270°, swapping display width and height.
  if (orientation !== undefined && orientation >= 5 && orientation <= 8) {
    return { width: rawHeight, height: rawWidth };
  }
  return { width: rawWidth, height: rawHeight };
}

function readGifDimensions(buf: Uint8Array): ImageDimensions | undefined {
  if (buf.length < 10) return undefined;
  if (!matchesAscii(buf, 0, 'GIF87a') && !matchesAscii(buf, 0, 'GIF89a')) return undefined;
  const width = readU16LE(buf, 6);
  const height = readU16LE(buf, 8);
  return width > 0 && height > 0 ? { width, height } : undefined;
}

/** Read `{ width, height }` from a PNG, GIF, JPEG, or WebP header; returns `undefined` for unknown/corrupt buffers. */
export function readImageDimensions(bytes: Uint8Array): ImageDimensions | undefined {
  if (bytes.length < 4) return undefined;
  return readPngDimensions(bytes) ?? readGifDimensions(bytes) ?? readWebpDimensions(bytes) ?? readJpegDimensions(bytes);
}
