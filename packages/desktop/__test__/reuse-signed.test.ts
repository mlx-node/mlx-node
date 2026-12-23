import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { reuseSignedBinaries, unsignedContentDigest } from '../scripts/reuse-signed.js';

const PE_OFFSET = 0x80;
const OPTIONAL = PE_OFFSET + 24;
const CHECKSUM = OPTIONAL + 64;

type Magic = 0x10b | 0x20b;

const securityEntry = (magic: Magic): number => OPTIONAL + (magic === 0x10b ? 96 : 112) + 4 * 8;

/** A PE file with only the header fields that signing touches, then `body`. */
function pe(body: string, magic: Magic = 0x20b): Buffer {
  const header = Buffer.alloc(0x200);
  header.write('MZ', 0, 'latin1');
  header.writeUInt32LE(PE_OFFSET, 0x3c);
  header.write('PE\0\0', PE_OFFSET, 'latin1');
  header.writeUInt16LE(magic, OPTIONAL);
  header.writeUInt32LE(16, securityEntry(magic) - 4 * 8 - 4);
  return Buffer.concat([header, Buffer.from(body)]);
}

/** What Authenticode signing does to `file`: pad, checksum, certificate table. */
function sign(file: Buffer, magic: Magic = 0x20b): Buffer {
  const certificate = Buffer.alloc(24, 0xce);
  const padded = Buffer.concat([file, Buffer.alloc((8 - (file.length % 8)) % 8)]);
  padded.writeUInt32LE(0x1234abcd, CHECKSUM);
  padded.writeUInt32LE(padded.length, securityEntry(magic));
  padded.writeUInt32LE(certificate.length, securityEntry(magic) + 4);
  return Buffer.concat([padded, certificate]);
}

describe('unsignedContentDigest', () => {
  it.each([0x10b, 0x20b] as const)('gives a file (magic %i) and its signed copy the same digest', (magic) => {
    const original = pe('program', magic);
    const before = unsignedContentDigest(original);
    const after = unsignedContentDigest(sign(original, magic));
    expect(before).toEqual({ digest: expect.stringMatching(/^[0-9a-f]{64}$/), signed: false });
    expect(after).toEqual({ digest: before!.digest, signed: true });
  });

  it('gives another program another digest, also when only a header field differs', () => {
    const original = pe('program');
    const otherHeader = Buffer.from(original);
    otherHeader.writeUInt16LE(0x8664, PE_OFFSET + 4);
    const digest = unsignedContentDigest(original)!.digest;
    expect(unsignedContentDigest(pe('progrbm'))!.digest).not.toBe(digest);
    expect(unsignedContentDigest(otherHeader)!.digest).not.toBe(digest);
  });

  it('refuses a certificate table that is not the tail of the file', () => {
    const signed = sign(pe('program'));
    const entry = securityEntry(0x20b);
    expect(unsignedContentDigest(Buffer.concat([signed, Buffer.from('extra')]))).toBeNull();

    const pastEnd = Buffer.from(signed);
    pastEnd.writeUInt32LE(signed.length, entry + 4);
    expect(unsignedContentDigest(pastEnd)).toBeNull();

    const overHeader = Buffer.from(signed);
    overHeader.writeUInt32LE(8, entry);
    overHeader.writeUInt32LE(signed.length - 8, entry + 4);
    expect(unsignedContentDigest(overHeader)).toBeNull();
  });

  it('returns null for bytes that are not a PE file', () => {
    const farHeader = pe('program');
    farHeader.writeUInt32LE(0xffff_fff0, 0x3c);
    const cut = pe('x').subarray(0, 0x100);
    for (const bytes of [Buffer.alloc(0), Buffer.from('MZ'), Buffer.alloc(4096), cut, farHeader]) {
      expect(unsignedContentDigest(bytes)).toBeNull();
    }
  });
});

describe('reuseSignedBinaries', () => {
  let root: string;
  let app: string;
  let kept: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'reuse-signed-'));
    app = join(root, 'app');
    kept = join(root, 'kept');
    mkdirSync(app);
    mkdirSync(kept);
  });
  afterEach(() => rmSync(root, { recursive: true, force: true }));

  const put = (path: string, bytes: Buffer): void => {
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, bytes);
  };

  it('replaces only unsigned files with the same content, whatever the copy is called', () => {
    const addon = join('resources', 'app', 'node_modules', 'skia.node');
    const vendorSigned = Buffer.from(sign(pe('cuda')));
    vendorSigned[vendorSigned.length - 1] = 0x01;
    put(join(app, 'ffmpeg.dll'), pe('ffmpeg'));
    put(join(app, addon), pe('skia'));
    put(join(app, 'openblas.dll'), pe('openblas 2'));
    put(join(app, 'cublas.dll'), vendorSigned);
    put(join(app, 'notes.txt'), pe('ffmpeg'));
    put(join(kept, '0001-ffmpeg.dll'), sign(pe('ffmpeg')));
    put(join(kept, '0002-anything.node'), sign(pe('skia')));
    put(join(kept, '0003-openblas.dll'), sign(pe('openblas 1')));
    put(join(kept, '0004-cublas.dll'), sign(pe('cuda')));

    expect(reuseSignedBinaries(app, kept)).toEqual(['ffmpeg.dll', addon]);
    expect(readFileSync(join(app, 'ffmpeg.dll'))).toEqual(sign(pe('ffmpeg')));
    expect(readFileSync(join(app, addon))).toEqual(sign(pe('skia')));
    expect(readFileSync(join(app, 'openblas.dll'))).toEqual(pe('openblas 2'));
    expect(readFileSync(join(app, 'cublas.dll'))).toEqual(vendorSigned);
    expect(readFileSync(join(app, 'notes.txt'))).toEqual(pe('ffmpeg'));
  });

  it('never takes an unsigned copy, and does nothing without copies', () => {
    put(join(app, 'ffmpeg.dll'), pe('ffmpeg'));
    expect(reuseSignedBinaries(app, kept)).toEqual([]);
    put(join(kept, '0001-ffmpeg.dll'), pe('ffmpeg'));
    expect(reuseSignedBinaries(app, kept)).toEqual([]);
    expect(readFileSync(join(app, 'ffmpeg.dll'))).toEqual(pe('ffmpeg'));
  });
});
