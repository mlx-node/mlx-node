import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { diskName, UPLOAD_MAX_AGE_MS, UPLOAD_ROOM_BYTES, UploadStore } from '../src/chat/upload-store.js';

let base: string;
let stage: string;
let folder: string;
let store: UploadStore;

beforeEach(() => {
  base = realpathSync(mkdtempSync(join(tmpdir(), 'uploads-')));
  stage = join(base, 'stage');
  folder = join(base, 'Portato', 'Uploads');
  store = new UploadStore(stage, folder);
});

afterEach(() => rmSync(base, { recursive: true, force: true }));

const take = (id: string, offset: number, text: string, name = 'clip.mp4', bytes = 6) =>
  store.take(id, { name, bytes, offset, data: Buffer.from(text) });
const clip = (name = 'clip.mp4') => ({ path: join(folder, name), name, bytes: 6 });

describe('UploadStore', () => {
  it('puts the chunks together and gives the file its name in the uploads folder', async () => {
    expect(await take('a', 0, 'abc')).toEqual({ received: 3, file: null });
    expect(existsSync(folder)).toBe(false);
    expect(await take('a', 3, 'def')).toEqual({ received: 6, file: clip() });
    expect(readFileSync(clip().path, 'utf8')).toBe('abcdef');
    expect([statSync(clip().path).mode & 0o777, readdirSync(stage)]).toEqual([0o600, []]);
  });

  // Mutation: write a chunk that does not start where the file ends → the file has bytes twice or a hole.
  it('takes only the chunk that comes next, and says what it has for any other', async () => {
    await take('a', 0, 'abc');
    expect(await take('a', 0, 'abc')).toEqual({ received: 3, file: null });
    expect(await take('a', 5, 'f')).toEqual({ received: 3, file: null });
    const [first, again] = await Promise.all([take('a', 3, 'def'), take('a', 3, 'def')]);
    expect([first, again]).toEqual([
      { received: 6, file: clip() },
      { received: 6, file: clip() },
    ]);
    expect(readFileSync(clip().path, 'utf8')).toBe('abcdef');
    expect(readdirSync(folder)).toEqual(['clip.mp4']);
  });

  it('starts again after a restart of the host', async () => {
    await take('a', 0, 'abc');
    store = new UploadStore(stage, folder);
    expect(await take('a', 3, 'def')).toEqual({ received: 0, file: null });
    await take('a', 0, 'abc');
    await take('a', 3, 'def');
    expect(readFileSync(clip().path, 'utf8')).toBe('abcdef');
  });

  // Mutation: append with no cut first → the part of a failed write stays in the file.
  it('cuts what a failed write left', async () => {
    await take('a', 0, 'abc');
    writeFileSync(join(stage, 'a'), 'abcXX');
    await take('a', 3, 'def');
    expect(readFileSync(clip().path, 'utf8')).toBe('abcdef');
  });

  it('never writes over a file, and takes no chunk of another file', async () => {
    mkdirSync(folder, { recursive: true });
    writeFileSync(clip().path, 'mine');
    expect(await take('a', 0, 'abcdef')).toEqual({ received: 6, file: clip('clip-2.mp4') });
    expect(readFileSync(clip().path, 'utf8')).toBe('mine');
    await take('b', 0, 'abc');
    expect(await take('b', 3, 'def', 'other.mp4')).toBe('refused');
    expect(await take('b', 3, 'def', 'clip.mp4', 7)).toBe('refused');
  });

  it('refuses a file the disk has no room for, and leaves nothing', async () => {
    expect(await take('a', 0, 'abc', 'clip.mp4', Number.MAX_SAFE_INTEGER)).toBe('full');
    expect(readdirSync(stage)).toEqual([]);
  });

  // Mutations: check the space only at the start → the uploads fill the disk; keep the half file → its space is lost.
  it('stops when the disk gets full on the way, and gives the space back', async () => {
    let free = UPLOAD_ROOM_BYTES + 6;
    store = new UploadStore(stage, folder, Date.now, async () => free);
    await take('a', 0, 'abc');
    await take('b', 0, 'abc');
    free = UPLOAD_ROOM_BYTES + 2;
    expect(await take('a', 3, 'def')).toBe('full');
    expect(readdirSync(stage)).toEqual(['b']);
    expect(await take('a', 3, 'def')).toEqual({ received: 0, file: null });
    free = UPLOAD_ROOM_BYTES + 5;
    expect(await take('b', 3, 'def')).toEqual({ received: 6, file: clip() });
  });

  // Mutation: delete a file that a message names.
  it('a removed chip takes the half or the unused file away, and nothing else', async () => {
    await take('half', 0, 'abc');
    await store.drop('half');
    expect(readdirSync(stage)).toEqual([]);
    expect(await take('half', 3, 'def')).toEqual({ received: 0, file: null });

    await take('unused', 0, 'abcdef');
    await store.drop('unused');
    expect(existsSync(clip().path)).toBe(false);

    await take('sent', 0, 'abcdef');
    store.keep([clip().path]);
    await store.drop('sent');
    expect(existsSync(clip().path)).toBe(true);
  });

  // Linux gives the inode of a deleted file to the next one, so a write in place stands for a new file there.
  // Mutation: compare only the device and the inode → both files are lost.
  it.each([
    ['size', (path: string) => writeFileSync(path, 'mine')],
    [
      'time',
      (path: string) => {
        writeFileSync(path, 'mine!!');
        utimesSync(path, 1, 1);
      },
    ],
  ])('keeps the file that the person put in the place of the upload (%s)', async (_, replace) => {
    await take('a', 0, 'abcdef');
    replace(clip().path);
    await store.drop('a');
    expect(readFileSync(clip().path, 'utf8')).toContain('mine');
  });

  it('the start of the host removes half files older than a day', async () => {
    mkdirSync(stage);
    for (const name of ['old', 'new']) writeFileSync(join(stage, name), 'abc');
    const old = (Date.now() - UPLOAD_MAX_AGE_MS - 60_000) / 1000;
    utimesSync(join(stage, 'old'), old, old);
    await store.sweep();
    expect(readdirSync(stage)).toEqual(['new']);
    await new UploadStore(join(base, 'none'), folder).sweep();
  });

  // Mutation: no sweep when an upload starts → a host that runs for weeks keeps the half file of a phone that is gone.
  it('a new upload removes the half file that got no byte for a day', async () => {
    await take('gone', 0, 'abc');
    const old = (Date.now() - UPLOAD_MAX_AGE_MS - 60_000) / 1000;
    utimesSync(join(stage, 'gone'), old, old);
    await take('a', 0, 'abc');
    expect(readdirSync(stage)).toEqual(['a']);
    expect(await take('gone', 3, 'def')).toEqual({ received: 0, file: null });
  });
});

describe('diskName', () => {
  it.each([
    ['IMG_1234.MOV', 'IMG_1234', '.MOV'],
    ['../a/b:c?.mp4', 'b_c_', '.mp4'],
    ['notes. ', 'notes', ''],
    ['.env', '.env', ''],
    ['...', 'file', ''],
  ])('%s', (name, stem, extension) => {
    expect(diskName(name)).toEqual({ stem, extension });
  });

  // Mutation: count characters, not bytes → a file system refuses a long name in Chinese.
  it('keeps the extension and at most 200 bytes', () => {
    const { stem, extension } = diskName(`${'视'.repeat(110)}.mp4`);
    expect([extension, Buffer.byteLength(stem + extension)]).toEqual(['.mp4', 199]);
  });
});
