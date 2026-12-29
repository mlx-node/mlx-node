import { describe, expect, it } from 'vite-plus/test';

import {
  APPLE_EPOCH_MS,
  appleDateToUnixMs,
  buildFtsQuery,
  canonicalHandlesEqual,
  formatLocalDateTime,
  handleLookupKeys,
  handlesMatch,
  isChatGuid,
  isNonMessageEvent,
  isSelfChatCandidate,
  isTapbackType,
  normalizeEchoText,
  normalizeHandle,
  normalizePhone,
  parseChatGuid,
  parseDateFilter,
  stripAccountLoginPrefix,
  unixMsToAppleNs,
} from '../src/chat/imessage-account/normalize.js';
import {
  decodeAttributedBody,
  decodeBplistAttributedBody,
  decodeTypedStream,
  MAX_BPLIST_TOTAL_BYTES,
  MAX_DECODED_BYTES,
  stripAttachmentPlaceholders,
} from '../src/chat/imessage-account/typedstream.js';
import {
  formatAttachmentsText,
  formatChatsText,
  formatDraftText,
  formatErrorText,
  formatHistoryHead,
  formatHistoryMessage,
  formatSearchHitsText,
  IMESSAGE_ERROR_CODES,
  oneLine,
  parseIMessageResultText,
} from '../src/chat/imessage/result-text.js';

const encoder = new TextEncoder();

function buildTypedStreamBlob(
  text: string,
  options: { bigEndian?: boolean; mutable?: boolean; forceFourByteLen?: boolean } = {},
): Uint8Array {
  const payload = encoder.encode(text);
  const sig = options.bigEndian ? 'typedstream' : 'streamtyped';
  const className = options.mutable ? 'NSMutableString' : 'NSString';

  const lenBytes: number[] = [];
  if (!options.forceFourByteLen && payload.length < 0x80) {
    lenBytes.push(payload.length);
  } else if (!options.forceFourByteLen && payload.length <= 0x7fff) {
    lenBytes.push(0x81);
    if (options.bigEndian) {
      lenBytes.push((payload.length >> 8) & 0xff, payload.length & 0xff);
    } else {
      lenBytes.push(payload.length & 0xff, (payload.length >> 8) & 0xff);
    }
  } else {
    lenBytes.push(0x82);
    const n = payload.length >>> 0;
    if (options.bigEndian) {
      lenBytes.push((n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff);
    } else {
      lenBytes.push(n & 0xff, (n >>> 8) & 0xff, (n >>> 16) & 0xff, (n >>> 24) & 0xff);
    }
  }

  const parts: Uint8Array[] = [
    new Uint8Array([0x04, 0x0b]),
    encoder.encode(sig),
    new Uint8Array([0x81, 0xe8, 0x03, 0x84, 0x01, 0x40, 0x84, 0x84, 0x84, 0x12]),
    encoder.encode('NSAttributedString'),
    new Uint8Array([0x00, 0x84, 0x84, 0x08]),
    encoder.encode('NSObject'),
    new Uint8Array([0x00, 0x85, 0x92, 0x84, 0x84, 0x84, className.length]),
    encoder.encode(className),
    new Uint8Array([0x01, 0x94, 0x84, 0x01, 0x2b]),
    new Uint8Array(lenBytes),
    payload,
    new Uint8Array([0x86, 0x84, 0x02, 0x69, 0x49, 0x01, 0x86]),
  ];

  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length;
  }
  return out;
}

function encodeBplistIntHeader(markerHi: number, length: number): Uint8Array {
  if (length < 15) return new Uint8Array([markerHi | length]);
  if (length <= 0xff) return new Uint8Array([markerHi | 0x0f, 0x10, length]);
  if (length <= 0xffff) return new Uint8Array([markerHi | 0x0f, 0x11, (length >> 8) & 0xff, length & 0xff]);
  return new Uint8Array([
    markerHi | 0x0f,
    0x12,
    (length >>> 24) & 0xff,
    (length >>> 16) & 0xff,
    (length >>> 8) & 0xff,
    length & 0xff,
  ]);
}

function encodeBplistAscii(text: string): Uint8Array {
  const bytes = encoder.encode(text);
  const head = encodeBplistIntHeader(0x50, bytes.length);
  const out = new Uint8Array(head.length + bytes.length);
  out.set(head, 0);
  out.set(bytes, head.length);
  return out;
}

function encodeBplistUtf16Be(text: string): Uint8Array {
  const head = encodeBplistIntHeader(0x60, text.length);
  const out = new Uint8Array(head.length + text.length * 2);
  out.set(head, 0);
  for (let i = 0; i < text.length; i++) {
    const unit = text.charCodeAt(i);
    out[head.length + i * 2] = (unit >> 8) & 0xff;
    out[head.length + i * 2 + 1] = unit & 0xff;
  }
  return out;
}

function buildBplistAttributedBody(text: string, mode: 'ascii' | 'utf16be' = 'ascii'): Uint8Array {
  // Objects:
  // 0: root dict { "$objects" (1) -> array (2) }
  // 1: "$objects"
  // 2: array [ ref(3), ref(4), ref(6) ]
  // 3: "$null"
  // 4: dict { "NS.string" (5) -> uid(7) }
  // 5: "NS.string"
  // 6: text (ascii or utf16be)
  // 7: UID(2) -> points to $objects[2] (object 6)
  const objects: Uint8Array[] = [
    new Uint8Array([0xd1, 0x01, 0x02]),
    encodeBplistAscii('$objects'),
    new Uint8Array([0xa3, 0x03, 0x04, 0x06]),
    encodeBplistAscii('$null'),
    new Uint8Array([0xd1, 0x05, 0x07]),
    encodeBplistAscii('NS.string'),
    mode === 'utf16be' ? encodeBplistUtf16Be(text) : encodeBplistAscii(text),
    new Uint8Array([0x80, 0x02]),
  ];

  const magic = encoder.encode('bplist00');
  const offsets: number[] = [];
  let cursor = magic.length;
  for (const obj of objects) {
    offsets.push(cursor);
    cursor += obj.length;
  }
  const offsetTableStart = cursor;
  const offsetIntSize = offsetTableStart > 0xff ? 2 : 1;
  const offsetTable = new Uint8Array(objects.length * offsetIntSize);
  for (let i = 0; i < offsets.length; i++) {
    const off = offsets[i]!;
    if (offsetIntSize === 1) {
      offsetTable[i] = off;
    } else {
      offsetTable[i * 2] = (off >> 8) & 0xff;
      offsetTable[i * 2 + 1] = off & 0xff;
    }
  }

  const trailer = new Uint8Array(32);
  trailer[6] = offsetIntSize;
  trailer[7] = 1; // objectRefSize
  // numObjects (uint64 BE at +8)
  trailer[15] = objects.length;
  // topObject = 0 (uint64 BE at +16)
  // offsetTableStart (uint64 BE at +24)
  trailer[28] = (offsetTableStart >>> 24) & 0xff;
  trailer[29] = (offsetTableStart >>> 16) & 0xff;
  trailer[30] = (offsetTableStart >>> 8) & 0xff;
  trailer[31] = offsetTableStart & 0xff;

  const totalLen = offsetTableStart + offsetTable.length + trailer.length;
  const out = new Uint8Array(totalLen);
  out.set(magic, 0);
  for (let i = 0; i < objects.length; i++) {
    out.set(objects[i]!, offsets[i]!);
  }
  out.set(offsetTable, offsetTableStart);
  out.set(trailer, offsetTableStart + offsetTable.length);
  return out;
}

describe('typedstream & attributedBody decoder', () => {
  it('decodes short typedstream strings (< 128 bytes)', () => {
    const blob = buildTypedStreamBlob('Hello from macOS Messages!');
    expect(decodeTypedStream(blob)).toBe('Hello from macOS Messages!');
    expect(decodeAttributedBody(blob)).toBe('Hello from macOS Messages!');
  });

  it('decodes medium typedstream strings (128..32767 bytes, 0x81) in both LE and BE', () => {
    const medium = 'A'.repeat(250) + ' middle ' + 'Z'.repeat(200);
    expect(decodeTypedStream(buildTypedStreamBlob(medium))).toBe(medium);
    expect(decodeTypedStream(buildTypedStreamBlob(medium, { bigEndian: true }))).toBe(medium);
    expect(decodeTypedStream(buildTypedStreamBlob(medium, { mutable: true }))).toBe(medium);
  });

  it('decodes large typedstream strings (> 32767 bytes, 0x82 4-byte length)', () => {
    const large = '0123456789abcdef'.repeat(2500); // 40,000 bytes
    expect(large.length).toBe(40_000);
    expect(decodeAttributedBody(buildTypedStreamBlob(large))).toBe(large);
    expect(decodeAttributedBody(buildTypedStreamBlob(large, { bigEndian: true }))).toBe(large);
  });

  it('decodes multi-byte UTF-8 emoji and CJK accurately', () => {
    const text = '你好世界 🚀✨ こんにちは 👨‍👩‍👧‍👦 café';
    expect(decodeAttributedBody(buildTypedStreamBlob(text))).toBe(text);
    const longCjk = '测试消息🎉'.repeat(40); // > 128 UTF-8 bytes
    expect(decodeAttributedBody(buildTypedStreamBlob(longCjk))).toBe(longCjk);
  });

  it('strips U+FFFC inline attachment placeholders and NUL bytes', () => {
    expect(stripAttachmentPlaceholders('\uFFFCPhoto caption\u0000!')).toBe('Photo caption!');
    const blob = buildTypedStreamBlob('\uFFFC Check out this photo \uFFFC');
    expect(decodeAttributedBody(blob)).toBe(' Check out this photo ');
  });

  it('decodes bplist00 NSKeyedArchiver blobs (ASCII and UTF-16BE)', () => {
    const asciiMsg = 'Archived via NSKeyedArchiver with length over fifteen chars';
    const asciiBlob = buildBplistAttributedBody(asciiMsg, 'ascii');
    expect(decodeBplistAttributedBody(asciiBlob)).toBe(asciiMsg);
    expect(decodeAttributedBody(asciiBlob)).toBe(asciiMsg);

    const unicodeMsg = '\uFFFC東京タワー 🗼 at night';
    const utf16Blob = buildBplistAttributedBody(unicodeMsg, 'utf16be');
    expect(decodeBplistAttributedBody(utf16Blob)).toBe('東京タワー 🗼 at night');
    expect(decodeAttributedBody(utf16Blob)).toBe('東京タワー 🗼 at night');
  });

  it('returns null safely for empty, malformed, and truncated blobs', () => {
    expect(decodeAttributedBody(null)).toBeNull();
    expect(decodeAttributedBody(undefined)).toBeNull();
    expect(decodeAttributedBody(new Uint8Array(0))).toBeNull();
    expect(decodeTypedStream(new Uint8Array([1, 2, 3, 4]))).toBeNull();
    expect(decodeTypedStream(encoder.encode('not a typedstream payload at all'))).toBeNull();

    // Truncated length payload
    const valid = buildTypedStreamBlob('Hello world message');
    const truncated = valid.subarray(0, valid.length - 18);
    expect(decodeTypedStream(truncated)).toBeNull();

    // Malformed bplist00
    expect(decodeBplistAttributedBody(encoder.encode('bplist00short'))).toBeNull();
    const corruptPlist = buildBplistAttributedBody('hello');
    corruptPlist[corruptPlist.length - 26] = 99; // invalid offsetIntSize
    expect(decodeBplistAttributedBody(corruptPlist)).toBeNull();
  });

  it('bounds cyclic and DAG-bomb bplist00 graphs and oversized strings without stalling or throwing', () => {
    const packBplist = (objects: Uint8Array[], topObject = 0): Uint8Array => {
      const magic = encoder.encode('bplist00');
      const offsets: number[] = [];
      let cursor = magic.length;
      for (const obj of objects) {
        offsets.push(cursor);
        cursor += obj.length;
      }
      const offsetTableStart = cursor;
      const offsetIntSize = offsetTableStart > 0xff ? 2 : 1;
      const offsetTable = new Uint8Array(objects.length * offsetIntSize);
      for (let i = 0; i < offsets.length; i++) {
        const off = offsets[i]!;
        if (offsetIntSize === 1) {
          offsetTable[i] = off;
        } else {
          offsetTable[i * 2] = (off >> 8) & 0xff;
          offsetTable[i * 2 + 1] = off & 0xff;
        }
      }
      const trailer = new Uint8Array(32);
      trailer[6] = offsetIntSize;
      trailer[7] = 1; // objectRefSize
      trailer[15] = objects.length;
      trailer[23] = topObject;
      trailer[28] = (offsetTableStart >>> 24) & 0xff;
      trailer[29] = (offsetTableStart >>> 16) & 0xff;
      trailer[30] = (offsetTableStart >>> 8) & 0xff;
      trailer[31] = offsetTableStart & 0xff;
      const out = new Uint8Array(offsetTableStart + offsetTable.length + trailer.length);
      out.set(magic, 0);
      for (let i = 0; i < objects.length; i++) out.set(objects[i]!, offsets[i]!);
      out.set(offsetTable, offsetTableStart);
      out.set(trailer, offsetTableStart + offsetTable.length);
      return out;
    };

    // 1. Self-referential cycle: object 0 is a dict whose key/value reference object 0 itself.
    const cyclic = packBplist([new Uint8Array([0xd1, 0x01, 0x00]), encodeBplistAscii('$objects')]);
    expect(decodeBplistAttributedBody(cyclic)).toBeNull();

    // 2. Exponential DAG bomb: 24 levels where each array has 12 refs to the next level (12^24 paths without caps!).
    const dagObjects: Uint8Array[] = [];
    const levels = 24;
    for (let level = 0; level < levels; level++) {
      const nextIdx = level + 1;
      const refs = new Uint8Array(13);
      refs[0] = 0xa0 | 12;
      refs.fill(nextIdx, 1);
      dagObjects.push(refs);
    }
    dagObjects.push(encodeBplistAscii('leaf'));
    const dagBomb = packBplist(dagObjects, 0);

    const startMs = Date.now();
    expect(decodeBplistAttributedBody(dagBomb)).toBeNull();
    expect(Date.now() - startMs).toBeLessThan(200);

    // 3. Oversized string beyond MAX_DECODED_BYTES is rejected cleanly.
    const huge = buildTypedStreamBlob('x'.repeat(MAX_DECODED_BYTES + 16), { forceFourByteLen: true });
    expect(decodeTypedStream(huge)).toBeNull();
  });

  it('enforces aggregate MAX_BPLIST_TOTAL_BYTES across aliased string objects and rejects offsets >= offsetTableStart', () => {
    // 1. Aliasing attack: 16 distinct object-table entries all point to the SAME 256 KB ASCII string offset,
    //    so aggregate decoded bytes reach 4 MB (> MAX_BPLIST_TOTAL_BYTES = 2 MB) well within MAX_BPLIST_VISITS!
    const largeStr = encodeBplistAscii('A'.repeat(256 * 1024));
    const aliasCount = Math.ceil(MAX_BPLIST_TOTAL_BYTES / (256 * 1024)) + 4; // 12 aliases -> 3 MB
    const rootDict = new Uint8Array([0xd1, 0x01, 0x02]); // { "$objects"(1): array(2) }
    const objectsKey = encodeBplistAscii('$objects');
    const arrHead = encodeBplistIntHeader(0xa0, aliasCount);
    const arrObj = new Uint8Array(arrHead.length + aliasCount);
    arrObj.set(arrHead, 0);
    for (let i = 0; i < aliasCount; i++) {
      arrObj[arrHead.length + i] = 3 + i; // object indices 3 .. 3+aliasCount-1
    }

    const magic = encoder.encode('bplist00');
    const offRoot = magic.length;
    const offKey = offRoot + rootDict.length;
    const offArr = offKey + objectsKey.length;
    const offStr = offArr + arrObj.length;
    const offsetTableStart = offStr + largeStr.length;

    const numObjects = 3 + aliasCount;
    const offsetIntSize = 4;
    const offsetTable = new Uint8Array(numObjects * offsetIntSize);
    const writeU32 = (arr: Uint8Array, pos: number, val: number): void => {
      arr[pos] = (val >>> 24) & 0xff;
      arr[pos + 1] = (val >>> 16) & 0xff;
      arr[pos + 2] = (val >>> 8) & 0xff;
      arr[pos + 3] = val & 0xff;
    };
    writeU32(offsetTable, 0, offRoot);
    writeU32(offsetTable, 4, offKey);
    writeU32(offsetTable, 8, offArr);
    for (let i = 0; i < aliasCount; i++) {
      writeU32(offsetTable, (3 + i) * 4, offStr); // every alias points to the same 256 KB string
    }

    const trailer = new Uint8Array(32);
    trailer[6] = offsetIntSize;
    trailer[7] = 1; // objectRefSize
    writeU32(trailer, 12, numObjects);
    writeU32(trailer, 20, 0); // topObject
    writeU32(trailer, 28, offsetTableStart);

    const aliasBomb = new Uint8Array(offsetTableStart + offsetTable.length + trailer.length);
    aliasBomb.set(magic, 0);
    aliasBomb.set(rootDict, offRoot);
    aliasBomb.set(objectsKey, offKey);
    aliasBomb.set(arrObj, offArr);
    aliasBomb.set(largeStr, offStr);
    aliasBomb.set(offsetTable, offsetTableStart);
    aliasBomb.set(trailer, offsetTableStart + offsetTable.length);

    const started = Date.now();
    expect(decodeBplistAttributedBody(aliasBomb)).toBeNull();
    expect(Date.now() - started).toBeLessThan(200);

    // 2. Object offset pointing at or past offsetTableStart is rejected immediately.
    const valid = buildBplistAttributedBody('legit message');
    const validTrailer = valid.length - 32;
    const validOffsetIntSize = valid[validTrailer + 6]!;
    const validOffsetTableStart =
      ((valid[validTrailer + 28]! << 24) |
        (valid[validTrailer + 29]! << 16) |
        (valid[validTrailer + 30]! << 8) |
        valid[validTrailer + 31]!) >>>
      0;
    const badOffset = new Uint8Array(valid);
    // Point object 6 (the string) directly at offsetTableStart (out of object-data bounds).
    if (validOffsetIntSize === 1) {
      badOffset[validOffsetTableStart + 6] = validOffsetTableStart;
    } else {
      badOffset[validOffsetTableStart + 12] = (validOffsetTableStart >> 8) & 0xff;
      badOffset[validOffsetTableStart + 13] = validOffsetTableStart & 0xff;
    }
    expect(decodeBplistAttributedBody(badOffset)).toBeNull();
  });
});

describe('normalize helpers', () => {
  it('converts Apple Core Data nanoseconds and legacy seconds to Unix ms and back', () => {
    const targetMs = Date.UTC(2026, 5, 15, 12, 30, 0);
    const appleNs = unixMsToAppleNs(targetMs);
    expect(appleNs > BigInt(Number.MAX_SAFE_INTEGER)).toBe(true);
    expect(appleDateToUnixMs(appleNs)).toBe(targetMs);

    // Legacy seconds timestamp (1000 seconds after 2001-01-01)
    expect(appleDateToUnixMs(1000)).toBe(APPLE_EPOCH_MS + 1_000_000);
    expect(appleDateToUnixMs(1000n)).toBe(APPLE_EPOCH_MS + 1_000_000);

    // Zero / null / undefined
    expect(appleDateToUnixMs(0)).toBe(0);
    expect(appleDateToUnixMs(0n)).toBe(0);
    expect(appleDateToUnixMs(null)).toBe(0);
    expect(appleDateToUnixMs(undefined)).toBe(0);
  });

  it('normalizes phone numbers, emails, handles, and lookup keys', () => {
    expect(normalizePhone('+1 (555) 123-4567')).toEqual({
      e164: '+15551234567',
      last10: '5551234567',
      digits: '15551234567',
    });
    expect(normalizePhone('001-555-123-4567').e164).toBe('+15551234567');
    expect(normalizePhone('(555) 123-4567').e164).toBe('+15551234567');
    expect(normalizePhone('+44 20 7946 0958')).toEqual({
      e164: '+442079460958',
      last10: '2079460958',
      digits: '442079460958',
    });
    expect(normalizePhone('alice@example.com').e164).toBeNull();
    expect(normalizePhone('BANKALERT').e164).toBeNull();

    expect(normalizeHandle('  Alice@Example.COM  ')).toBe('alice@example.com');
    expect(normalizeHandle('(555) 123-4567')).toBe('+15551234567');

    expect(handlesMatch('(555) 123-4567', '+1 555-123-4567')).toBe(true);
    expect(handlesMatch('Alice@iCloud.com', 'alice@icloud.com')).toBe(true);
    expect(handlesMatch('+15551234567', '+15559990000')).toBe(false);
    // Display contact matching still allows last10 lookup keys across formatting differences
    expect(handlesMatch('+445551234567', '555-123-4567')).toBe(true);
    expect(handleLookupKeys('+1 (555) 123-4567')).toContain('last10:5551234567');

    // Security-grade canonicalHandlesEqual NEVER collapses different country codes via last10!
    expect(canonicalHandlesEqual('+1 (555) 123-4567', '+15551234567')).toBe(true);
    expect(canonicalHandlesEqual('(555) 123-4567', '+15551234567')).toBe(true);
    expect(canonicalHandlesEqual('Alice@iCloud.com', 'alice@icloud.com')).toBe(true);
    expect(canonicalHandlesEqual('+445551234567', '+15551234567')).toBe(false);
    expect(canonicalHandlesEqual('+44 555 123 4567', '(555) 123-4567')).toBe(false);
    expect(canonicalHandlesEqual('', '')).toBe(false);
    expect(canonicalHandlesEqual('   ', '+15551234567')).toBe(false);
  });

  it('parses chat GUIDs across iMessage, SMS, RCS, and unified any; formats', () => {
    expect(parseChatGuid('iMessage;-;+15551234567')).toEqual({
      service: 'iMessage',
      isGroup: false,
      identifier: '+15551234567',
    });
    expect(parseChatGuid('iMessage;+;chat1234567890')).toEqual({
      service: 'iMessage',
      isGroup: true,
      identifier: 'chat1234567890',
    });
    expect(parseChatGuid('SMS;-;+15551234567')).toEqual({
      service: 'SMS',
      isGroup: false,
      identifier: '+15551234567',
    });
    expect(parseChatGuid('any;+;chat999')).toEqual({
      service: 'any',
      isGroup: true,
      identifier: 'chat999',
    });
    expect(isChatGuid('iMessage;-;alice@icloud.com')).toBe(true);
    expect(isChatGuid('+15551234567')).toBe(false);
    expect(isChatGuid('iMessage;?;foo')).toBe(false);
  });

  it('detects Tapback reactions, system events, account login prefixes, and self-chats', () => {
    expect(isTapbackType(2000)).toBe(true);
    expect(isTapbackType(2006)).toBe(true);
    expect(isTapbackType(3005)).toBe(true);
    expect(isTapbackType(0)).toBe(false);
    expect(isTapbackType(null)).toBe(false);

    expect(isNonMessageEvent({ itemType: 0, associatedMessageType: 0 })).toBe(false);
    expect(isNonMessageEvent({ itemType: 2, associatedMessageType: 0 })).toBe(true);
    expect(isNonMessageEvent({ itemType: 0, associatedMessageType: 2001 })).toBe(true);

    expect(stripAccountLoginPrefix('E:me@icloud.com')).toBe('me@icloud.com');
    expect(stripAccountLoginPrefix('P:+15550001111')).toBe('+15550001111');
    expect(stripAccountLoginPrefix('E:')).toBeNull();
    expect(stripAccountLoginPrefix('P:')).toBeNull();
    expect(stripAccountLoginPrefix('plain@icloud.com')).toBe('plain@icloud.com');
    expect(stripAccountLoginPrefix('')).toBeNull();

    expect(
      isSelfChatCandidate({
        isGroup: false,
        identifier: 'me@icloud.com',
        accountLogin: 'E:Me@iCloud.com',
        participants: ['me@icloud.com'],
      }),
    ).toBe(true);
    // Cross-alias Self-chat (chat row uses Apple ID email in account_login while identifier is owner's phone alias)
    expect(
      isSelfChatCandidate({
        isGroup: false,
        identifier: '+15550001111',
        accountLogin: 'E:me@icloud.com',
        participants: ['+15550001111'],
        ownerHandles: ['me@icloud.com', '+15550001111'],
      }),
    ).toBe(true);
    expect(
      isSelfChatCandidate({
        isGroup: true,
        identifier: 'chat123',
        accountLogin: 'E:me@icloud.com',
        participants: ['me@icloud.com'],
      }),
    ).toBe(false);
    // Cross-country phone with identical last 10 digits must NEVER be classified as owner Self-chat!
    expect(
      isSelfChatCandidate({
        isGroup: false,
        identifier: '+445551234567',
        accountLogin: 'P:+15551234567',
        participants: ['+445551234567'],
      }),
    ).toBe(false);
  });

  it('parses date filters, formats local timestamps, builds safe FTS5 queries, and normalizes echo text', () => {
    const now = Date.UTC(2026, 6, 1, 12, 0, 0);
    expect(parseDateFilter('30m', now)).toBe(now - 30 * 60_000);
    expect(parseDateFilter('24h', now)).toBe(now - 24 * 3_600_000);
    expect(parseDateFilter('7d', now)).toBe(now - 7 * 86_400_000);
    expect(parseDateFilter('2w', now)).toBe(now - 14 * 86_400_000);
    expect(parseDateFilter(1_700_000_000, now)).toBe(1_700_000_000_000);
    expect(parseDateFilter(1_700_000_000_000, now)).toBe(1_700_000_000_000);
    expect(parseDateFilter('2026-06-15T10:00:00Z', now)).toBe(Date.UTC(2026, 5, 15, 10, 0, 0));
    expect(parseDateFilter('2026-06-15', now)).toBe(new Date(2026, 5, 15, 0, 0, 0, 0).getTime());
    expect(parseDateFilter('not-a-date', now)).toBeNull();

    expect(formatLocalDateTime(0)).toBe('');
    expect(formatLocalDateTime(new Date(2026, 5, 15, 9, 5).getTime())).toBe('2026-06-15 09:05');

    expect(buildFtsQuery('hello world')).toBe('"hello" "world"');
    expect(buildFtsQuery('"exact phrase" OR NOT foo-bar*')).toBe('"exact phrase" "OR" "NOT" "foo-bar*"');
    expect(buildFtsQuery('   ')).toBeNull();

    expect(normalizeEchoText('  hello   world\n\tfoo  ')).toBe('hello world foo');
  });
});

describe('result-text format & parse round-trips', () => {
  it('round-trips chat lists (empty and populated with query)', () => {
    const emptyText = formatChatsText([], 'nobody');
    expect(parseIMessageResultText(emptyText)).toEqual({ kind: 'chats', query: 'nobody', chats: [] });

    const you = { name: 'Sam Doe', handles: ['+15550001111', 'sam@example.com'] };
    const withYou = formatChatsText([], 'nobody', you);
    expect(withYou).toBe('IMESSAGE_CHATS count=0\nyou: Sam Doe, +15550001111, sam@example.com\nquery: nobody');
    expect(parseIMessageResultText(withYou)).toEqual({ kind: 'chats', query: 'nobody', chats: [] });

    const text = formatChatsText(
      [
        {
          guid: 'iMessage;-;+15551234567',
          name: 'Alice Smith',
          handle: '+15551234567',
          service: 'iMessage',
          isGroup: false,
          date: '2026-06-15 09:05',
          messages: 42,
          preview: 'See you\nlater!',
        },
        {
          guid: 'iMessage;+;chat98765',
          name: 'Weekend Crew',
          handle: 'chat98765',
          service: 'iMessage',
          isGroup: true,
          date: '2026-06-14 20:10',
          messages: 128,
          preview: 'Booked the cabin',
        },
      ],
      'weekend',
    );
    expect(parseIMessageResultText(text)).toEqual({
      kind: 'chats',
      query: 'weekend',
      chats: [
        {
          n: 1,
          guid: 'iMessage;-;+15551234567',
          name: 'Alice Smith',
          handle: '+15551234567',
          service: 'iMessage',
          isGroup: false,
          date: '2026-06-15 09:05',
          messages: 42,
          preview: 'See you later!',
        },
        {
          n: 2,
          guid: 'iMessage;+;chat98765',
          name: 'Weekend Crew',
          handle: 'chat98765',
          service: 'iMessage',
          isGroup: true,
          date: '2026-06-14 20:10',
          messages: 128,
          preview: 'Booked the cabin',
        },
      ],
    });
  });

  it('round-trips message history including attachments, flags, and lines starting with ---', () => {
    const head = formatHistoryHead('iMessage;-;+15551234567', 'Alice', 2, 2, false);
    const m1 = formatHistoryMessage(
      {
        id: 'msg-1',
        from: 'Alice',
        me: false,
        date: '2026-06-15 09:00',
        edited: true,
        retracted: false,
        attachments: [{ name: 'photo.jpg', kind: 'image', size: 2048, path: '/tmp/photo.jpg' }],
        text: 'Line 1\n--- separator inside body\nLine 3',
      },
      1,
      2,
    );
    const m2 = formatHistoryMessage(
      {
        id: 'msg-2',
        from: 'Me',
        me: true,
        date: '2026-06-15 09:01',
        edited: false,
        retracted: true,
        attachments: [],
        text: '',
      },
      2,
      2,
    );
    const parsed = parseIMessageResultText(`${head}\n\n${m1}\n\n${m2}`);
    expect(parsed).toEqual({
      kind: 'messages',
      chatGuid: 'iMessage;-;+15551234567',
      chatName: 'Alice',
      total: 2,
      cut: false,
      messages: [
        {
          id: 'msg-1',
          from: 'Alice',
          me: false,
          date: '2026-06-15 09:00',
          edited: true,
          retracted: false,
          attachments: [{ name: 'photo.jpg', kind: 'image', size: 2048, path: '' }],
          text: 'Line 1\n--- separator inside body\nLine 3',
        },
        {
          id: 'msg-2',
          from: 'Me',
          me: true,
          date: '2026-06-15 09:01',
          edited: false,
          retracted: true,
          attachments: [],
          text: '',
        },
      ],
    });

    expect(formatAttachmentsText([])).toBe('none');
    expect(oneLine('a\nb\tc')).toBe('a b c');
  });

  it('round-trips search hits, drafts, and every error code', () => {
    const searchText = formatSearchHitsText('dinner', [
      {
        id: '101',
        chatGuid: 'iMessage;-;+15551234567',
        chatName: 'Alice',
        from: 'Alice',
        me: false,
        date: '2026-06-15 18:00',
        snippet: 'Want Thai for dinner?',
      },
    ]);
    expect(parseIMessageResultText(searchText)).toEqual({
      kind: 'search',
      query: 'dinner',
      hits: [
        {
          n: 1,
          id: '101',
          chatGuid: 'iMessage;-;+15551234567',
          chatName: 'Alice',
          from: 'Alice',
          me: false,
          date: '2026-06-15 18:00',
          snippet: 'Want Thai for dinner?',
        },
      ],
    });

    const draftText = formatDraftText({
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      recipient: 'Alice Smith',
      attachment: '/tmp/receipt.pdf',
    });
    expect(parseIMessageResultText(draftText)).toEqual({
      kind: 'draft',
      draft: {
        target: 'Alice',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice Smith',
        attachment: '/tmp/receipt.pdf',
        attachmentSha256: null,
        participantsSha256: null,
      },
    });

    const sha = 'a1b2c3d4'.repeat(8);
    const psha = 'f0e1d2c3'.repeat(8);
    const draftWithSha = formatDraftText({
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      recipient: 'Alice Smith',
      attachment: '/tmp/receipt.pdf',
      attachmentSha256: sha,
    });
    expect(draftWithSha).toContain(`attachment_sha256: ${sha}`);
    expect(parseIMessageResultText(draftWithSha)).toEqual({
      kind: 'draft',
      draft: {
        target: 'Alice',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice Smith',
        attachment: '/tmp/receipt.pdf',
        attachmentSha256: sha,
        participantsSha256: null,
      },
    });

    // Round-trip group draft with participants_sha256 and reject malformed/duplicate/chatGuid-less lines.
    const groupDraftWithParticipants = formatDraftText({
      target: 'Launch Crew',
      chatGuid: 'iMessage;+;chat999',
      handle: null,
      recipient: 'Launch Crew (group: Alice, Bob)',
      attachment: null,
      participantsSha256: psha,
    });
    expect(groupDraftWithParticipants).toContain(`participants_sha256: ${psha}`);
    expect(parseIMessageResultText(groupDraftWithParticipants)).toEqual({
      kind: 'draft',
      draft: {
        target: 'Launch Crew',
        chatGuid: 'iMessage;+;chat999',
        handle: null,
        recipient: 'Launch Crew (group: Alice, Bob)',
        attachment: null,
        attachmentSha256: null,
        participantsSha256: psha,
      },
    });
    expect(parseIMessageResultText(groupDraftWithParticipants.replace(psha, psha.toUpperCase()))).toBeNull();
    expect(parseIMessageResultText(groupDraftWithParticipants.replace(psha, 'deadbeef'))).toBeNull();
    expect(
      parseIMessageResultText(
        [
          'IMESSAGE_DRAFT shown',
          'target: Launch Crew',
          'chat_guid: iMessage;+;chat999',
          `participants_sha256: ${psha}`,
          `participants_sha256: ${psha}`,
          'The message draft is shown to the user for confirmation. Only the user can send it.',
        ].join('\n'),
      ),
    ).toBeNull();
    expect(
      parseIMessageResultText(
        [
          'IMESSAGE_DRAFT shown',
          'target: Launch Crew',
          `participants_sha256: ${psha}`,
          'The message draft is shown to the user for confirmation. Only the user can send it.',
        ].join('\n'),
      ),
    ).toBeNull();

    // Reject malformed, uppercase, duplicate, or attachment-less attachment_sha256 lines.
    expect(parseIMessageResultText(draftWithSha.replace(sha, sha.toUpperCase()))).toBeNull();
    expect(parseIMessageResultText(draftWithSha.replace(sha, 'abcd'))).toBeNull();
    expect(
      parseIMessageResultText(
        [
          'IMESSAGE_DRAFT shown',
          'target: Alice',
          `attachment_sha256: ${sha}`,
          'The message draft is shown to the user for confirmation. Only the user can send it.',
        ].join('\n'),
      ),
    ).toBeNull();

    for (const code of IMESSAGE_ERROR_CODES) {
      const parsed = parseIMessageResultText(formatErrorText(code));
      expect(parsed?.kind).toBe('error');
      if (parsed?.kind === 'error') {
        expect(parsed.code).toBe(code);
        expect(parsed.sentence.length).toBeGreaterThan(0);
      }
    }

    expect(parseIMessageResultText('random unrecognized text')).toBeNull();
  });
});
