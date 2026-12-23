import { randomUUID } from 'node:crypto';
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { editSize, readPictureInfo } from '../src/images/picture-file.js';
import { SseReader } from '../src/images/sse.js';
import { fileWords, HIDDEN_DIR, ImageStore, type NewImage } from '../src/images/store.js';
import { ImageTimings, type RunShape } from '../src/images/timings.js';
import { jpeg, png } from './helpers/image-fixtures.js';

let root: string;
let dir: string;
let trashed: string[];
let clock: number;

const DAY = '2026-12-16';

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'dash-images-store-'));
  dir = join(root, 'images');
  trashed = [];
  clock = new Date(2026, 11, 16, 9, 5, 7).getTime();
});

afterEach(() => rmSync(root, { recursive: true, force: true }));

function open(moveToTrash?: (path: string) => Promise<void>): ImageStore {
  return new ImageStore({
    dir,
    now: () => clock,
    moveToTrash:
      moveToTrash ??
      (async (path) => {
        trashed.push(path);
        await rm(path);
      }),
  });
}

const draft = (fields: Partial<NewImage> = {}): NewImage => ({
  parentId: null,
  kind: 'create',
  prompt: 'A red fox',
  leaveOut: '',
  width: 1024,
  height: 1024,
  seed: 7,
  steps: 20,
  speed: 'fast',
  model: 'Qwen-Image-2.1',
  sourceIds: [],
  elapsedMs: 1000,
  mimeType: 'image/png',
  title: 'A red fox',
  ...fields,
});

describe('ImageStore', () => {
  it('keeps the picture in a folder of its day, and its record and thumbnail in the hidden folder', async () => {
    const store = open();
    await store.load();
    const bytes = png(1024, 1024, 'picture');
    const image = await store.add(
      draft({ title: 'A red fox, in the SNOW! at night with stars' }),
      bytes,
      Buffer.from('thumb'),
    );

    const name = `090507-a-red-fox-in-the-snow-${image.id.slice(0, 8)}.png`;
    expect(readdirSync(dir).sort()).toEqual([HIDDEN_DIR, DAY]);
    expect(readdirSync(join(dir, DAY))).toEqual([name]);
    expect(readdirSync(join(dir, HIDDEN_DIR)).sort()).toEqual([`${image.id}.json`, `${image.id}.thumb.jpg`].sort());
    expect(statSync(join(dir, DAY, name)).mode & 0o777).toBe(0o600);
    expect(statSync(join(dir, HIDDEN_DIR, `${image.id}.json`)).mode & 0o777).toBe(0o600);
    expect(statSync(dir).mode & 0o777).toBe(0o700);
    expect(image).toMatchObject({ familyId: image.id, bytes: bytes.length, createdAt: clock });
    expect(image).not.toHaveProperty('file');
    expect(image).not.toHaveProperty('pending');

    expect(await store.read(image.id, 'full')).toEqual({ mimeType: 'image/png', bytes });
    expect(await store.read(image.id, 'thumb')).toEqual({ mimeType: 'image/jpeg', bytes: Buffer.from('thumb') });
  });

  it('reads its records again at the next start, newest first', async () => {
    const first = open();
    await first.load();
    const old = await first.add(draft(), png(64, 64));
    clock += 1000;
    const young = await first.add(
      draft({ kind: 'edit', familyId: old.id, parentId: old.id, sourceIds: [old.id] }),
      png(64, 64),
    );

    const second = open();
    await second.load();
    expect(second.list()).toEqual([young, old]);
  });

  it('persists rewrittenPrompt and tolerates legacy records without it while rejecting invalid values', async () => {
    const first = open();
    await first.load();
    const withRewrite = await first.add(
      draft({ rewrittenPrompt: 'A vivid red fox sitting under northern lights' }),
      png(64, 64),
    );
    clock += 1000;
    const withNull = await first.add(draft({ rewrittenPrompt: null }), png(64, 64));
    clock += 1000;
    const legacy = await first.add(draft(), png(64, 64));

    const badId = randomUUID();
    const raw = JSON.parse(readFileSync(join(dir, HIDDEN_DIR, `${legacy.id}.json`), 'utf8')) as Record<string, unknown>;
    writeFileSync(join(dir, HIDDEN_DIR, `${badId}.json`), JSON.stringify({ ...raw, id: badId, rewrittenPrompt: 123 }));

    const second = open();
    await second.load();
    expect(second.list()).toEqual([legacy, withNull, withRewrite]);
    expect(second.get(withRewrite.id)?.rewrittenPrompt).toBe('A vivid red fox sitting under northern lights');
    expect(second.get(withNull.id)?.rewrittenPrompt).toBeNull();
    expect(second.get(legacy.id)?.rewrittenPrompt).toBeUndefined();
    expect(second.get(badId)).toBeUndefined();
  });

  it('skips a broken record and one whose picture is outside the day folders', async () => {
    const store = open();
    await store.load();
    const good = await store.add(draft(), png(64, 64));
    const record = JSON.parse(readFileSync(join(dir, HIDDEN_DIR, `${good.id}.json`), 'utf8')) as Record<
      string,
      unknown
    >;
    const put = (fields: object | string): void => {
      const id = randomUUID();
      const text = typeof fields === 'string' ? fields : JSON.stringify({ ...record, id, ...fields });
      writeFileSync(join(dir, HIDDEN_DIR, `${id}.json`), text);
    };
    put('{"id":');
    put('null');
    put({ width: -1 });
    put({ kind: 'other' });
    put({ id: good.id });
    put({ sourceIds: ['../x'] });
    put({ file: '../../secret.png' });
    put({ file: `${DAY}/../../secret.png` });
    put({ file: `${DAY}/.hidden.png` });

    const again = open();
    await again.load();
    expect(again.list().map((image) => image.id)).toEqual([good.id]);
  });

  it('drops a picture that Finder deleted from the list, and shows it again when it is back', async () => {
    const store = open();
    await store.load();
    const image = await store.add(draft(), png(64, 64));
    const path = store.path(store.get(image.id)!);
    expect(await store.refresh()).toBe(false);

    renameSync(path, join(root, 'away.png'));
    expect(await store.refresh()).toBe(true);
    expect(store.list()).toEqual([]);
    expect(store.get(image.id)).toBeUndefined();
    expect(await store.read(image.id, 'full')).toBeNull();

    renameSync(join(root, 'away.png'), path);
    expect(await store.refresh()).toBe(true);
    expect(store.list()).toEqual([image]);
  });

  it('moves a picture to the Trash with its record and thumbnail, and the empty day folder goes', async () => {
    const store = open();
    await store.load();
    const image = await store.add(draft(), png(64, 64), Buffer.from('thumb'));
    const path = store.path(store.get(image.id)!);
    await store.trash(image.id);
    expect(trashed).toEqual([path]);
    expect(store.list()).toEqual([]);
    expect(readdirSync(join(dir, HIDDEN_DIR))).toEqual([]);
    expect(existsSync(join(dir, DAY))).toBe(false);
  });

  it('keeps a picture the Trash did not take', async () => {
    const store = open(async () => {
      throw new Error('no Trash on this disk');
    });
    await store.load();
    const image = await store.add(draft(), png(64, 64));
    await expect(store.trash(image.id)).rejects.toThrow('no Trash on this disk');
    expect(store.list()).toEqual([image]);

    const quiet = open(async () => {});
    await quiet.load();
    await expect(quiet.trash(image.id)).rejects.toThrow('The Trash did not take the picture.');
    expect(quiet.list()).toEqual([image]);
  });

  it('leaves no file behind when a write fails', async () => {
    const store = open();
    await store.load();
    await store.makeFolders(DAY);
    // The picture gets its name first, then the thumbnail cannot get its own.
    const blocked = join(dir, HIDDEN_DIR, 'blocked');
    mkdirSync(join(blocked, 'full'), { recursive: true });
    const picture = join(dir, DAY, 'a.png');
    await expect(
      store.writeWhole([
        [picture, 'picture'],
        [blocked, 'thumb'],
      ]),
    ).rejects.toThrow();
    expect(existsSync(picture)).toBe(false);
    expect(readdirSync(join(dir, HIDDEN_DIR)).filter((name) => name.endsWith('.tmp'))).toEqual([]);
  });

  it('at the start removes the given pictures no picture uses, and old temporary files', async () => {
    const before = open();
    await before.load();
    const given = { kind: 'import', pending: true } as const;
    const unused = await before.add(draft(given), png(64, 64));
    const used = await before.add(draft(given), png(64, 64));
    const edit = await before.add(draft({ kind: 'edit', sourceIds: [used.id] }), png(64, 64));
    const old = join(dir, HIDDEN_DIR, 'old.tmp');
    const young = join(dir, HIDDEN_DIR, 'young.tmp');
    for (const path of [old, young]) writeFileSync(path, '');
    utimesSync(old, (clock - 2 * 60 * 60 * 1000) / 1000, (clock - 2 * 60 * 60 * 1000) / 1000);
    utimesSync(young, clock / 1000, clock / 1000);

    const after = open();
    await after.load();
    expect(
      after
        .list()
        .map((image) => image.id)
        .sort(),
    ).toEqual([used.id, edit.id].sort());
    expect(after.get(used.id)?.pending).toBe(false);
    expect(after.get(unused.id)).toBeUndefined();
    expect(existsSync(old)).toBe(false);
    expect(existsSync(young)).toBe(true);
  });

  it('names a file from the first words of any script', () => {
    expect(fileWords('  A cat -- on a/mat, "two" 3.5 \u{1F408} more')).toBe('a-cat-on-a-mat-two');
    expect(fileWords('雪の中の狐、夜')).toBe('雪の中の狐-夜');
    expect(fileWords('Éléphant')).toBe('éléphant');
    expect(fileWords('../../etc')).toBe('etc');
    expect(fileWords('\u{1F408} …')).toBe('picture');
    expect(fileWords('x'.repeat(500))).toHaveLength(40);
  });
});

describe('readPictureInfo', () => {
  it('reads the type and size from the first bytes and nothing else', () => {
    expect(readPictureInfo(png(300, 200))).toEqual({ mimeType: 'image/png', width: 300, height: 200 });
    expect(readPictureInfo(jpeg(4032, 3024))).toEqual({ mimeType: 'image/jpeg', width: 4032, height: 3024 });
    expect(readPictureInfo(Buffer.from('<svg xmlns="http://www.w3.org/2000/svg"/>'))).toBeNull();
    expect(readPictureInfo(Buffer.from('GIF89a'))).toBeNull();
    expect(readPictureInfo(Buffer.alloc(0))).toBeNull();
    expect(readPictureInfo(png(0, 10))).toBeNull();
    expect(readPictureInfo(png(300, 200).subarray(0, 20))).toBeNull();
    expect(readPictureInfo(jpeg(10, 10).subarray(0, 12))).toBeNull();
  });

  it('gives the size of a photo stored on its side as a person sees it', () => {
    const tagged = (order: 'II' | 'MM', orientation: number): Buffer => {
      const tiff = Buffer.alloc(26);
      tiff.write(order, 0, 'latin1');
      const u16 = (value: number, at: number) =>
        order === 'II' ? tiff.writeUInt16LE(value, at) : tiff.writeUInt16BE(value, at);
      const u32 = (value: number, at: number) =>
        order === 'II' ? tiff.writeUInt32LE(value, at) : tiff.writeUInt32BE(value, at);
      u16(42, 2);
      u32(8, 4);
      u16(1, 8);
      u16(0x0112, 10);
      u16(3, 12);
      u32(1, 14);
      u16(orientation, 18);
      const segment = Buffer.concat([Buffer.from('Exif\0\0', 'latin1'), tiff]);
      const head = Buffer.from([0xff, 0xe1, 0, segment.length + 2]);
      const photo = jpeg(4032, 3024);
      return Buffer.concat([photo.subarray(0, 2), head, segment, photo.subarray(2)]);
    };
    const upright = { mimeType: 'image/jpeg', width: 4032, height: 3024 };
    const turned = { mimeType: 'image/jpeg', width: 3024, height: 4032 };
    expect(readPictureInfo(tagged('MM', 6))).toEqual(turned);
    expect(readPictureInfo(tagged('II', 8))).toEqual(turned);
    expect(readPictureInfo(tagged('II', 1))).toEqual(upright);
    expect(readPictureInfo(tagged('MM', 3))).toEqual(upright);
  });

  it('reads the three kinds of WebP', () => {
    const webp = (kind: string, body: number[]): Buffer => {
      const bytes = Buffer.alloc(Math.max(30, 20 + body.length));
      bytes.write('RIFF', 0, 'latin1');
      bytes.write('WEBP', 8, 'latin1');
      bytes.write(kind, 12, 'latin1');
      Buffer.from(body).copy(bytes, 20);
      return bytes;
    };
    const size = { mimeType: 'image/webp', width: 300, height: 200 };
    // Lossy: a frame tag, the start code, then two 14-bit sides.
    expect(readPictureInfo(webp('VP8 ', [0, 0, 0, 0x9d, 0x01, 0x2a, 0x2c, 0x01, 0xc8, 0x00]))).toEqual(size);
    // Lossless: 14 bits of width - 1, then 14 bits of height - 1.
    const packed = (300 - 1) | ((200 - 1) << 14);
    expect(
      readPictureInfo(
        webp('VP8L', [0x2f, packed & 0xff, (packed >> 8) & 0xff, (packed >> 16) & 0xff, (packed >> 24) & 0xff]),
      ),
    ).toEqual(size);
    // Extended: two 24-bit sides - 1.
    expect(readPictureInfo(webp('VP8X', [0, 0, 0, 0, 0x2b, 0x01, 0, 0xc7, 0, 0]))).toEqual(size);
  });

  it('gives an edit the shape of the source at about one megapixel', () => {
    expect(editSize({ width: 4000, height: 4000 })).toEqual({ width: 1024, height: 1024 });
    expect(editSize({ width: 4032, height: 3024 })).toEqual({ width: 1184, height: 896 });
  });
});

describe('SseReader', () => {
  const text = 'event: a\ndata: {"n":1}\n\n: note\n\ndata: {"t":"é"}\r\n\r\ndata: one\ndata: two\n\n';

  it('gives the same events wherever the socket cuts the bytes', () => {
    const bytes = Buffer.from(text);
    const expected = ['{"n":1}', '{"t":"é"}', 'one\ntwo'];
    expect(new SseReader(1000).push(bytes)).toEqual(expected);
    for (let size = 1; size < bytes.length; size += 1) {
      const reader = new SseReader(1000);
      const events: string[] = [];
      for (let at = 0; at < bytes.length; at += size) events.push(...reader.push(bytes.subarray(at, at + size)));
      expect(events).toEqual(expected);
    }
  });

  it('keeps an event without its end back, and refuses a line over the limit', () => {
    const reader = new SseReader(16);
    expect(reader.push(Buffer.from('data: x\n'))).toEqual([]);
    expect(reader.push(Buffer.from('\n'))).toEqual(['x']);
    expect(reader.push(Buffer.from('data: 0123'))).toEqual([]);
    expect(() => reader.push(Buffer.from('456789abc'))).toThrow('too long');
  });
});

describe('ImageTimings', () => {
  const run = (fields: Partial<RunShape> = {}): RunShape => ({
    task: 'create',
    speed: 'fast',
    steps: 4,
    width: 1000,
    height: 1000,
    sources: 0,
    ...fields,
  });

  it('tells nothing before the first run, and then goes by steps and size', () => {
    const timings = new ImageTimings();
    expect(timings.estimate(run())).toBeNull();
    expect(timings.all()).toEqual({ create: { fast: null, fine: null }, edit: { fast: null, fine: null } });

    timings.add(run(), { encodeMs: 300, denoiseMs: 8000, decodeMs: 700 });
    expect(timings.all().create.fast).toEqual({ fixedMs: 1000, msPerMegapixelStep: 2000 });
    expect(timings.estimate(run())).toBe(9000);
    expect(timings.estimate(run({ width: 2000, steps: 2 }))).toBe(9000);
    expect(timings.estimate(run({ speed: 'fine' }))).toBeNull();
  });

  it('counts each source of an edit as one megapixel, and the page gets the numbers of one source', () => {
    const timings = new ImageTimings();
    timings.add(run({ task: 'edit', sources: 1 }), { encodeMs: 0, denoiseMs: 8000, decodeMs: 0 });
    expect(timings.estimate(run({ task: 'edit', sources: 1 }))).toBe(8000);
    expect(timings.estimate(run({ task: 'edit', sources: 3 }))).toBe(16_000);
    expect(timings.all().edit.fast).toEqual({ fixedMs: 0, msPerMegapixelStep: 2000 });
  });

  it('is not moved by one slow run, forgets old runs, and reads its file back', async () => {
    const timings = new ImageTimings();
    const add = (denoiseMs: number): void => timings.add(run(), { encodeMs: 0, denoiseMs, decodeMs: 0 });
    for (let i = 0; i < 5; i += 1) add(4000);
    add(400_000);
    expect(timings.estimate(run())).toBe(4000);

    const path = join(root, 'timings.json');
    writeFileSync(path, timings.toJson());
    const again = new ImageTimings();
    await again.load(path);
    expect(again.all()).toEqual(timings.all());

    for (let i = 0; i < 8; i += 1) add(8000);
    expect(timings.estimate(run())).toBe(8000);

    writeFileSync(path, '{"create":{"fast":[{"fixedMs":"x"},null,{"fixedMs":1,"unitMs":2}]},"edit":3}');
    const partly = new ImageTimings();
    await partly.load(path);
    expect(partly.all().create.fast).toEqual({ fixedMs: 1, msPerMegapixelStep: 2 });
  });
});
