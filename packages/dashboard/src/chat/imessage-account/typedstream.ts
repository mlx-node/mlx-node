/**
 * Hand-written binary decoders for macOS Messages `message.attributedBody` BLOBs.
 *
 * On macOS 13+, `message.text` is frequently NULL while the body is stored in `message.attributedBody` as an
 * `NSAttributedString` serialized via Apple's legacy NeXTSTEP `typedstream` format (`NSArchiver`), or occasionally
 * an `NSKeyedArchiver` binary plist (`bplist00`).
 *
 * Pure TypeScript, zero Node imports, zero regular expressions.
 */

const utf8Decoder = new TextDecoder('utf-8', { fatal: false });
const utf16BeDecoder = new TextDecoder('utf-16be', { fatal: false });

const STREAMTYPED_MAGIC = [0x73, 0x74, 0x72, 0x65, 0x61, 0x6d, 0x74, 0x79, 0x70, 0x65, 0x64]; // "streamtyped"
const TYPEDSTREAM_MAGIC = [0x74, 0x79, 0x70, 0x65, 0x64, 0x73, 0x74, 0x72, 0x65, 0x61, 0x6d]; // "typedstream"
const NSSTRING_ASCII = [0x4e, 0x53, 0x53, 0x74, 0x72, 0x69, 0x6e, 0x67]; // "NSString"
const NSMUTABLESTRING_ASCII = [
  0x4e, 0x53, 0x4d, 0x75, 0x74, 0x61, 0x62, 0x6c, 0x65, 0x53, 0x74, 0x72, 0x69, 0x6e, 0x67,
]; // "NSMutableString"
const BPLIST_MAGIC = [0x62, 0x70, 0x6c, 0x69, 0x73, 0x74, 0x30, 0x30]; // "bplist00"

/** Object Replacement Character (`U+FFFC`) inserted by Messages for inline attachments. */
const OBJECT_REPLACEMENT_CHAR = 0xfffc;

/** Maximum object-reference visits allowed while traversing a single `bplist00` blob. */
export const MAX_BPLIST_VISITS = 4_096;
/** Maximum decoded string byte length allowed for a single `typedstream` or `bplist00` payload. */
export const MAX_DECODED_BYTES = 1_000_000;
/** Maximum aggregate string bytes decoded across all objects in a single `bplist00` payload. */
export const MAX_BPLIST_TOTAL_BYTES = 2 * 1024 * 1024;

function matchesBytes(buf: Uint8Array, offset: number, pattern: readonly number[]): boolean {
  if (offset < 0 || offset + pattern.length > buf.length) return false;
  for (let i = 0; i < pattern.length; i++) {
    if (buf[offset + i] !== pattern[i]) return false;
  }
  return true;
}

function findBytes(buf: Uint8Array, pattern: readonly number[], from = 0): number {
  const limit = buf.length - pattern.length;
  for (let i = Math.max(0, from); i <= limit; i++) {
    if (matchesBytes(buf, i, pattern)) return i;
  }
  return -1;
}

/**
 * Removes inline attachment placeholders (`U+FFFC`) and stray NULs while keeping normal whitespace,
 * punctuation, CJK, and emoji untouched.
 */
export function stripAttachmentPlaceholders(text: string): string {
  let out = '';
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code === OBJECT_REPLACEMENT_CHAR || code === 0) continue;
    out += text[i]!;
  }
  return out;
}

/**
 * Reads a typedstream compact integer length at `offset`.
 *
 * Typedstream integer encoding:
 * - `0x00..0x7f`: 1-byte literal value (0..127)
 * - `0x81`: 2-byte unsigned integer (little-endian for `streamtyped`, big-endian for `typedstream`)
 * - `0x82`: 4-byte unsigned integer (little-endian for `streamtyped`, big-endian for `typedstream`)
 * - `0x83`: 1-byte signed integer (rare)
 */
function readTypedStreamLength(
  buf: Uint8Array,
  offset: number,
  littleEndian: boolean,
): { length: number; nextOffset: number } | null {
  if (offset >= buf.length) return null;
  const tag = buf[offset]!;
  if (tag < 0x80) {
    return { length: tag, nextOffset: offset + 1 };
  }
  if (tag === 0x81) {
    if (offset + 3 > buf.length) return null;
    const length = littleEndian
      ? buf[offset + 1]! | (buf[offset + 2]! << 8)
      : (buf[offset + 1]! << 8) | buf[offset + 2]!;
    return { length, nextOffset: offset + 3 };
  }
  if (tag === 0x82) {
    if (offset + 5 > buf.length) return null;
    const b0 = buf[offset + 1]!;
    const b1 = buf[offset + 2]!;
    const b2 = buf[offset + 3]!;
    const b3 = buf[offset + 4]!;
    const length = littleEndian
      ? (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) >>> 0
      : ((b0 << 24) | (b1 << 16) | (b2 << 8) | b3) >>> 0;
    return { length, nextOffset: offset + 5 };
  }
  if (tag === 0x83) {
    if (offset + 2 > buf.length) return null;
    const raw = buf[offset + 1]!;
    const signed = raw >= 0x80 ? raw - 256 : raw;
    if (signed < 0) return null;
    return { length: signed, nextOffset: offset + 2 };
  }
  return null;
}

/**
 * Decodes an Apple `typedstream` (`NSArchiver`) `NSAttributedString` blob and returns the primary message string.
 */
export function decodeTypedStream(buf: Uint8Array): string | null {
  if (buf.length < 16) return null;

  // Header: [version=0x04] [sigLen=0x0b] ["streamtyped" | "typedstream"] ...
  let littleEndian = true;
  let searchFrom = 0;
  if (buf[0] === 0x04 && buf[1] === 0x0b) {
    if (matchesBytes(buf, 2, STREAMTYPED_MAGIC)) {
      littleEndian = true;
      searchFrom = 13;
    } else if (matchesBytes(buf, 2, TYPEDSTREAM_MAGIC)) {
      littleEndian = false;
      searchFrom = 13;
    } else {
      return null;
    }
  } else {
    const streamPos = findBytes(buf, STREAMTYPED_MAGIC, 0);
    const typedPos = streamPos === -1 ? findBytes(buf, TYPEDSTREAM_MAGIC, 0) : -1;
    if (streamPos !== -1) {
      littleEndian = true;
      searchFrom = streamPos + STREAMTYPED_MAGIC.length;
    } else if (typedPos !== -1) {
      littleEndian = false;
      searchFrom = typedPos + TYPEDSTREAM_MAGIC.length;
    } else {
      return null;
    }
  }

  // Locate the primary NSString / NSMutableString class marker inside the NSAttributedString.
  const nsStrPos = findBytes(buf, NSSTRING_ASCII, searchFrom);
  const nsMutPos = findBytes(buf, NSMUTABLESTRING_ASCII, searchFrom);
  let classPos = -1;
  if (nsStrPos !== -1 && nsMutPos !== -1) {
    classPos = Math.min(nsStrPos, nsMutPos);
  } else {
    classPos = nsStrPos !== -1 ? nsStrPos : nsMutPos;
  }
  if (classPos === -1) return null;

  const afterClass = classPos + (classPos === nsMutPos ? NSMUTABLESTRING_ASCII.length : NSSTRING_ASCII.length);

  // After the NSString class hierarchy header (usually `... NSObject 0x86 0x84 0x01 '+'`),
  // Apple writes `0x01 0x2b` (type-tag `'+'` = UTF-8 string bytes) followed by compact varint length and payload.
  // Scan forward within a tight window (at most 64 bytes past the class name) for the `0x2b` ('+') token.
  const scanLimit = Math.min(buf.length - 1, afterClass + 64);
  for (let i = afterClass; i < scanLimit; i++) {
    if (buf[i] !== 0x2b) continue;
    // Prefer the canonical `[0x01, 0x2b]` or `[0x84, 0x01, 0x2b]` preamble; skip '+' inside an unrelated identifier.
    const prev = i > 0 ? buf[i - 1]! : 0;
    const isAsciiLetter = (prev >= 0x41 && prev <= 0x5a) || (prev >= 0x61 && prev <= 0x7a);
    if (isAsciiLetter) continue;

    const parsed = readTypedStreamLength(buf, i + 1, littleEndian);
    if (parsed === null) continue;
    const { length, nextOffset } = parsed;
    if (nextOffset + length > buf.length) continue;
    if (length > MAX_DECODED_BYTES) return null;

    const slice = buf.subarray(nextOffset, nextOffset + length);
    const decoded = utf8Decoder.decode(slice);
    return stripAttachmentPlaceholders(decoded);
  }

  return null;
}

/** Reads an unsigned big-endian integer of `width` bytes (1..8) from `buf`. */
function readUintBE(buf: Uint8Array, offset: number, width: number): number | null {
  if (width <= 0 || width > 8 || offset < 0 || offset + width > buf.length) return null;
  let value = 0;
  for (let i = 0; i < width; i++) {
    value = value * 256 + buf[offset + i]!;
  }
  return Number.isSafeInteger(value) ? value : null;
}

interface BplistContext {
  buf: Uint8Array;
  objectRefSize: number;
  offsetTableStart: number;
  offsets: number[];
  visits: number;
  decodedBytes: number;
  aborted: boolean;
  visiting: Set<number>;
  memo: Map<number, unknown>;
}

function readBplistLength(
  buf: Uint8Array,
  offset: number,
  lowNibble: number,
  endLimit: number,
): { length: number; dataOffset: number } | null {
  if (lowNibble < 0x0f) {
    return offset + 1 <= endLimit ? { length: lowNibble, dataOffset: offset + 1 } : null;
  }
  if (offset + 2 > endLimit) return null;
  const intMarker = buf[offset + 1]!;
  if ((intMarker & 0xf0) !== 0x10) return null;
  const width = 1 << (intMarker & 0x0f);
  if (offset + 2 + width > endLimit) return null;
  const length = readUintBE(buf, offset + 2, width);
  if (length === null) return null;
  return { length, dataOffset: offset + 2 + width };
}

function decodeBplistObject(ctx: BplistContext, index: number, depth: number): unknown {
  if (ctx.aborted || depth > 32 || index < 0 || index >= ctx.offsets.length) return null;
  ctx.visits += 1;
  if (ctx.visits > MAX_BPLIST_VISITS) {
    ctx.aborted = true;
    return null;
  }
  if (ctx.memo.has(index)) return ctx.memo.get(index);
  if (ctx.visiting.has(index)) return null;

  const limit = ctx.offsetTableStart;
  const offset = ctx.offsets[index]!;
  if (offset < 8 || offset >= limit) return null;
  const marker = ctx.buf[offset]!;
  const hi = marker & 0xf0;
  const lo = marker & 0x0f;

  ctx.visiting.add(index);
  let result: unknown = null;
  try {
    // ASCII string (0x50)
    if (hi === 0x50) {
      const info = readBplistLength(ctx.buf, offset, lo, limit);
      if (info === null || info.length > MAX_DECODED_BYTES || info.dataOffset + info.length > limit) {
        return null;
      }
      ctx.decodedBytes += info.length;
      if (ctx.decodedBytes > MAX_BPLIST_TOTAL_BYTES) {
        ctx.aborted = true;
        return null;
      }
      result = utf8Decoder.decode(ctx.buf.subarray(info.dataOffset, info.dataOffset + info.length));
    } else if (hi === 0x60) {
      // UTF-16BE string (0x60)
      const info = readBplistLength(ctx.buf, offset, lo, limit);
      if (info === null) return null;
      const byteLen = info.length * 2;
      if (!Number.isSafeInteger(byteLen) || byteLen > MAX_DECODED_BYTES || info.dataOffset + byteLen > limit) {
        return null;
      }
      ctx.decodedBytes += byteLen;
      if (ctx.decodedBytes > MAX_BPLIST_TOTAL_BYTES) {
        ctx.aborted = true;
        return null;
      }
      result = utf16BeDecoder.decode(ctx.buf.subarray(info.dataOffset, info.dataOffset + byteLen));
    } else if (hi === 0x80) {
      // UID (0x80) — used by NSKeyedArchiver `{ CF$UID: n }`
      const width = lo + 1;
      if (offset + 1 + width > limit) return null;
      const uid = readUintBE(ctx.buf, offset + 1, width);
      result = uid === null ? null : { $uid: uid };
    } else if (hi === 0xa0) {
      // Array (0xA0)
      const info = readBplistLength(ctx.buf, offset, lo, limit);
      if (info === null || info.length > MAX_BPLIST_VISITS) return null;
      if (info.dataOffset + info.length * ctx.objectRefSize > limit) return null;
      const out: unknown[] = [];
      for (let i = 0; i < info.length; i++) {
        if (ctx.aborted) return null;
        const ref = readUintBE(ctx.buf, info.dataOffset + i * ctx.objectRefSize, ctx.objectRefSize);
        if (ref === null) return null;
        out.push(decodeBplistObject(ctx, ref, depth + 1));
      }
      result = out;
    } else if (hi === 0xd0) {
      // Dict (0xD0)
      const info = readBplistLength(ctx.buf, offset, lo, limit);
      if (info === null || info.length > MAX_BPLIST_VISITS) return null;
      const valsStart = info.dataOffset + info.length * ctx.objectRefSize;
      if (valsStart + info.length * ctx.objectRefSize > limit) return null;
      const out: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
      for (let i = 0; i < info.length; i++) {
        if (ctx.aborted) return null;
        const keyRef = readUintBE(ctx.buf, info.dataOffset + i * ctx.objectRefSize, ctx.objectRefSize);
        const valRef = readUintBE(ctx.buf, valsStart + i * ctx.objectRefSize, ctx.objectRefSize);
        if (keyRef === null || valRef === null) return null;
        const key = decodeBplistObject(ctx, keyRef, depth + 1);
        if (typeof key === 'string') {
          out[key] = decodeBplistObject(ctx, valRef, depth + 1);
        }
      }
      result = out;
    }
  } finally {
    ctx.visiting.delete(index);
  }
  if (!ctx.aborted) {
    ctx.memo.set(index, result);
  }
  return result;
}

/**
 * Decodes an `NSKeyedArchiver` binary plist (`bplist00`) `NSAttributedString` and extracts `NS.string` / `NSString`.
 */
export function decodeBplistAttributedBody(buf: Uint8Array): string | null {
  if (buf.length < 40 || !matchesBytes(buf, 0, BPLIST_MAGIC)) return null;
  const trailerOffset = buf.length - 32;
  const offsetIntSize = buf[trailerOffset + 6]!;
  const objectRefSize = buf[trailerOffset + 7]!;
  const numObjects = readUintBE(buf, trailerOffset + 8, 8);
  const topObject = readUintBE(buf, trailerOffset + 16, 8);
  const offsetTableStart = readUintBE(buf, trailerOffset + 24, 8);

  if (
    offsetIntSize <= 0 ||
    offsetIntSize > 8 ||
    objectRefSize <= 0 ||
    objectRefSize > 8 ||
    numObjects === null ||
    numObjects <= 0 ||
    numObjects > 100_000 ||
    topObject === null ||
    topObject >= numObjects ||
    offsetTableStart === null ||
    offsetTableStart < 8 ||
    offsetTableStart > trailerOffset
  ) {
    return null;
  }
  if (offsetTableStart + numObjects * offsetIntSize > trailerOffset) return null;

  const offsets: number[] = [];
  for (let i = 0; i < numObjects; i++) {
    const off = readUintBE(buf, offsetTableStart + i * offsetIntSize, offsetIntSize);
    if (off === null || off < 8 || off >= offsetTableStart) return null;
    offsets.push(off);
  }
  const ctx: BplistContext = {
    buf,
    objectRefSize,
    offsetTableStart,
    offsets,
    visits: 0,
    decodedBytes: 0,
    aborted: false,
    visiting: new Set(),
    memo: new Map(),
  };
  const root = decodeBplistObject(ctx, topObject, 0);
  if (ctx.aborted || typeof root !== 'object' || root === null) return null;
  const rootRec = root as Record<string, unknown>;
  const objects = rootRec.$objects;
  if (!Array.isArray(objects)) return null;

  const resolveUid = (val: unknown): unknown => {
    if (typeof val === 'object' && val !== null && '$uid' in val) {
      const uid = (val as { $uid: number }).$uid;
      return uid >= 0 && uid < objects.length ? objects[uid] : null;
    }
    return val;
  };

  for (const obj of objects) {
    if (typeof obj !== 'object' || obj === null) continue;
    const rec = obj as Record<string, unknown>;
    const rawStr = rec['NS.string'] ?? rec.NSString;
    if (rawStr === undefined) continue;
    const resolved = resolveUid(rawStr);
    if (typeof resolved === 'string') {
      return stripAttachmentPlaceholders(resolved);
    }
    if (typeof resolved === 'object' && resolved !== null) {
      const inner = resolveUid((resolved as Record<string, unknown>)['NS.string']);
      if (typeof inner === 'string') {
        return stripAttachmentPlaceholders(inner);
      }
    }
  }

  return null;
}

/**
 * Decodes `message.attributedBody` from macOS `chat.db` into plain UTF-8 text.
 * Supports both Apple `typedstream` (`NSArchiver`) and `bplist00` (`NSKeyedArchiver`) blobs.
 */
export function decodeAttributedBody(blob: Uint8Array | null | undefined): string | null {
  if (blob === null || blob === undefined || blob.length === 0) return null;
  if (matchesBytes(blob, 0, BPLIST_MAGIC)) {
    return decodeBplistAttributedBody(blob);
  }
  return decodeTypedStream(blob);
}
