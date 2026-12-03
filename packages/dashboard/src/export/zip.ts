/**
 * A small ZIP writer: deflated entries, UTF-8 names, one central directory. No ZIP64: the caller keeps the whole
 * archive under {@link ZIP_MAX_BYTES}, well below the 4 GiB the 32-bit fields allow.
 */

import { crc32, deflateRawSync } from 'node:zlib';

export const ZIP_MAX_BYTES = 50 * 1024 * 1024;

export interface ZipEntry {
  name: string;
  data: Buffer;
}

/** The archive is over {@link ZIP_MAX_BYTES}. */
export class ZipTooLargeError extends Error {
  readonly bytes: number;

  constructor(bytes: number) {
    super('The export is over 50 MB.');
    this.bytes = bytes;
  }
}

const UTF8_FLAG = 0x0800;
const DEFLATE = 8;
const STORE = 0;
const VERSION = 20;
/** "Made by" Unix, so the mode in the external attributes counts. */
const MADE_BY_UNIX = 3 << 8;
const MAX_ENTRIES = 0xffff;

/** DOS date and time of `ms`, local time, as the two 16-bit fields. */
function dosTime(ms: number): { time: number; date: number } {
  const d = new Date(ms);
  const year = Math.max(1980, d.getFullYear());
  return {
    time: (d.getHours() << 11) | (d.getMinutes() << 5) | Math.floor(d.getSeconds() / 2),
    date: ((year - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate(),
  };
}

/** The archive of `entries`, in order. Throws {@link ZipTooLargeError} once it grows past `max`. */
export function writeZip(entries: readonly ZipEntry[], now: number, max: number = ZIP_MAX_BYTES): Buffer {
  if (entries.length > MAX_ENTRIES) throw new ZipTooLargeError(max + 1);
  const { time, date } = dosTime(now);
  const parts: Buffer[] = [];
  const central: Buffer[] = [];
  let offset = 0;
  for (const entry of entries) {
    const name = Buffer.from(entry.name, 'utf8');
    const crc = crc32(entry.data);
    const deflated = deflateRawSync(entry.data);
    const stored = deflated.length >= entry.data.length;
    const body = stored ? entry.data : deflated;
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(VERSION, 4);
    local.writeUInt16LE(UTF8_FLAG, 6);
    local.writeUInt16LE(stored ? STORE : DEFLATE, 8);
    local.writeUInt16LE(time, 10);
    local.writeUInt16LE(date, 12);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(body.length, 18);
    local.writeUInt32LE(entry.data.length, 22);
    local.writeUInt16LE(name.length, 26);
    local.writeUInt16LE(0, 28);
    const head = Buffer.alloc(46);
    head.writeUInt32LE(0x02014b50, 0);
    head.writeUInt16LE(MADE_BY_UNIX | VERSION, 4);
    head.writeUInt16LE(VERSION, 6);
    head.writeUInt16LE(UTF8_FLAG, 8);
    head.writeUInt16LE(stored ? STORE : DEFLATE, 10);
    head.writeUInt16LE(time, 12);
    head.writeUInt16LE(date, 14);
    head.writeUInt32LE(crc, 16);
    head.writeUInt32LE(body.length, 20);
    head.writeUInt32LE(entry.data.length, 24);
    head.writeUInt16LE(name.length, 28);
    head.writeUInt32LE(0, 30);
    head.writeUInt32LE(0, 34);
    // Unix mode 0644 in the high half: unzip then writes a plain readable file.
    head.writeUInt32LE((0o100644 << 16) >>> 0, 38);
    head.writeUInt32LE(offset, 42);
    parts.push(local, name, body);
    central.push(head, name);
    offset += local.length + name.length + body.length;
    if (offset > max) throw new ZipTooLargeError(offset);
  }
  const dir = Buffer.concat(central);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(entries.length, 8);
  end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(dir.length, 12);
  end.writeUInt32LE(offset, 16);
  const total = offset + dir.length + end.length;
  if (total > max) throw new ZipTooLargeError(total);
  return Buffer.concat([...parts, dir, end]);
}
