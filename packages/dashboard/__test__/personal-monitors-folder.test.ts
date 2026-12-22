import { chmodSync, mkdirSync, mkdtempSync, renameSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import type { LocalMonitorChecker } from '../src/personal/monitor/checker.js';
import { MAX_ENTRIES } from '../src/personal/monitor/folder.js';
import type { MonitorLook } from '../src/personal/ports.js';
import type { MonitorTarget } from '../src/personal/types.js';
import { as, checkerOf, type Clock, signal } from './helpers/monitor-checker.js';

let root: string;
let folder: string;
let target: MonitorTarget;
let clock: Clock;
let checker: LocalMonitorChecker;

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'mlx-folder-'));
  folder = join(root, 'home', 'Downloads');
  mkdirSync(folder, { recursive: true });
  mkdirSync(join(root, 'data'));
  target = { type: 'folder', path: folder };
  clock = { now: Date.now() };
  checker = checkerOf(clock, {
    request: () => Promise.reject(new Error('a folder sends nothing')),
    folderRules: { home: join(root, 'home'), refused: [join(root, 'data')] },
  });
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

const write = (path: string, text = 'text'): void => writeFileSync(join(folder, path), text);
/** The files of now are a minute old. */
const settle = (): void => void (clock.now = Date.now() + 60_000);
/** They are being written right now. */
const busy = (): void => void (clock.now = Date.now());
const look = (seen: string | null): Promise<MonitorLook> => checker.look(target, seen, signal());

async function firstSeen(): Promise<string> {
  settle();
  return as('first', await look(null)).seen;
}

describe('a look at a folder', () => {
  it('tells new, changed and gone files in words for the user', async () => {
    for (const name of ['a.pdf', 'b.txt', 'c.doc']) write(name);
    const seen = await firstSeen();
    expect((await look(seen)).type).toBe('same');
    write('new.pdf', 'x'.repeat(2_500));
    write('b.txt', 'longer text');
    rmSync(join(folder, 'c.doc'));
    settle();
    const { news } = as('news', await look(seen));
    expect(news.summary).toBe('New in “Downloads”: “new.pdf”. Changed: “b.txt”. Gone: “c.doc”.');
    expect(news.data).toBe(
      [
        'Folder: “Downloads”',
        '',
        'Changed:',
        '- New: “new.pdf”, 3 KB',
        '- Changed: “b.txt”, 11 bytes',
        '- Gone: “c.doc”, 4 bytes',
        '',
        'Before:',
        '- 3 files at the last look.',
        '- “b.txt”, 4 bytes',
      ].join('\n'),
    );
    expect(news.sources).toEqual([{ title: 'Downloads', url: null }]);
  });

  it('waits ten seconds after the last write, then tells it once', async () => {
    write('a.txt');
    let seen = await firstSeen();
    write('big.zip');
    write('a.txt', 'changed');
    busy();
    const early = as('same', await look(seen));
    expect(early.unsettled).toBe(true);
    settle();
    const late = as('news', await look(early.seen));
    expect(late.news.summary).toBe('New in “Downloads”: “big.zip”. Changed: “a.txt”.');
    seen = late.seen;
    expect(as('same', await look(seen)).unsettled).toBeUndefined();
  });

  it('waits as long after a file was deleted, and says that it waits', async () => {
    write('a.txt');
    write('b.txt');
    const seen = await firstSeen();
    rmSync(join(folder, 'b.txt'));
    busy();
    const early = as('same', await look(seen));
    expect(early.unsettled).toBe(true);
    settle();
    expect(as('news', await look(early.seen)).news.summary).toBe('Gone from “Downloads”: “b.txt”.');
  });

  it('is quiet while a program saves a document by taking the old one away', async () => {
    write('letter.docx');
    const seen = await firstSeen();
    renameSync(join(folder, 'letter.docx'), join(folder, 'letter.docx.tmp'));
    write('~$letter.docx');
    busy();
    const during = as('same', await look(seen));
    renameSync(join(folder, 'letter.docx.tmp'), join(folder, 'letter.docx'));
    rmSync(join(folder, '~$letter.docx'));
    settle();
    expect((await look(during.seen)).type).toBe('same');
  });

  it('sees a copied file whose own date is old, and does not wait for a date in the future', async () => {
    const seen = await firstSeen();
    write('copy.jpg');
    utimesSync(join(folder, 'copy.jpg'), new Date('2020-01-01'), new Date('2020-01-01'));
    busy();
    expect((await look(seen)).type).toBe('same');
    settle();
    expect(as('news', await look(seen)).news.summary).toContain('copy.jpg');
    write('future.txt');
    utimesSync(join(folder, 'future.txt'), new Date('2040-01-01'), new Date('2040-01-01'));
    settle();
    expect(as('news', await look(seen)).news.summary).toContain('future.txt');
  });

  it('looks one level down, tells a new folder as one thing and follows no link', async () => {
    mkdirSync(join(folder, 'old'));
    const seen = await firstSeen();
    mkdirSync(join(root, 'outside'));
    writeFileSync(join(root, 'outside', 'secret.txt'), 'x');
    symlinkSync(join(root, 'outside'), join(folder, 'link'));
    mkdirSync(join(folder, 'trip', 'deep'), { recursive: true });
    write('trip/a.jpg');
    write('trip/deep/b.jpg');
    write('old/c.jpg');
    settle();
    const { news, seen: next } = as('news', await look(seen));
    expect(news.summary).toBe('New in “Downloads”: “link”, “old/c.jpg” and “trip/”.');
    expect(next).toContain('trip/deep/');
    expect(next).not.toContain('b.jpg');
    expect(next).not.toContain('secret');
  });

  it('tells the files of a folder that was moved in together with the folder', async () => {
    const seen = await firstSeen();
    mkdirSync(join(root, 'photos'));
    writeFileSync(join(root, 'photos', 'a.jpg'), 'x');
    await new Promise((resolve) => setTimeout(resolve, 30));
    renameSync(join(root, 'photos'), join(folder, 'photos'));
    busy();
    const early = as('same', await look(seen));
    expect(early.seen).not.toContain('a.jpg');
    settle();
    expect(as('news', await look(early.seen)).news.summary).toBe('New in “Downloads”: “photos/”.');
  });

  it('does not list what programs keep for themselves', async () => {
    const seen = await firstSeen();
    for (const name of ['.DS_Store', '.hidden', 'x.crdownload', 'Thumbs.db', 'y.part', '~$z.xlsx']) write(name);
    settle();
    expect((await look(seen)).type).toBe('same');
  });

  it('takes a folder that cannot be read now for no loss of its files', async () => {
    if (process.getuid?.() === 0 || process.platform === 'win32') return;
    mkdirSync(join(folder, 'sub'));
    write('sub/a.txt');
    const seen = await firstSeen();
    chmodSync(join(folder, 'sub'), 0);
    const closed = as('same', await look(seen));
    chmodSync(join(folder, 'sub'), 0o755);
    expect((await look(closed.seen)).type).toBe('same');
  });

  it('fails when the folder itself is gone, and says nothing about its files', async () => {
    write('a.txt');
    const seen = await firstSeen();
    renameSync(folder, `${folder}-2`);
    expect(await look(seen)).toEqual({
      type: 'failed',
      code: 'folder-missing',
      reason: 'That folder does not exist.',
      retryAt: null,
    });
  });

  it('keeps the newest files of a large folder, so a new one is seen and an old one is no news', async () => {
    const day = (n: number): Date => new Date(Date.parse('2025-01-01') + n * 1_000);
    for (let i = 0; i < MAX_ENTRIES + 200; i++) write(`file-${String(i).padStart(5, '0')}.txt`);
    const seen = await firstSeen();
    expect((JSON.parse(seen) as { files: unknown[] }).files).toHaveLength(MAX_ENTRIES);
    expect((await look(seen)).type).toBe('same');
    await new Promise((resolve) => setTimeout(resolve, 20));
    write('zz-new.txt');
    utimesSync(join(folder, 'zz-new.txt'), day(1), day(1));
    settle();
    const { news, seen: next } = as('news', await look(seen));
    expect(news.summary).toBe('New in “Downloads”: “zz-new.txt”.');
    rmSync(join(folder, 'zz-new.txt'));
    settle();
    // The file that comes in sight again is not new.
    expect(as('news', await look(next)).news.summary).toBe('Gone from “Downloads”: “zz-new.txt”.');
  });

  it('watches no folder that Work refuses, and takes a path from the home folder', async () => {
    const problem = (path: string): Promise<string | null> => checker.problem({ type: 'folder', path }, 'agent');
    expect(await problem('~/Downloads')).toBeNull();
    expect(await problem(folder)).toBeNull();
    expect(await problem('Downloads')).toBe('Choose the folder by its full path.');
    expect(await problem(join(root, 'home'))).toContain('home folder');
    expect(await problem(join(root, 'data'))).toContain('data of Portato');
    expect(await problem('/')).toContain('top of the disk');
    expect(await problem(join(folder, 'none'))).toBe('That folder does not exist.');
    write('file.txt');
    expect(await problem(join(folder, 'file.txt'))).toBe('That is not a folder.');
    expect(await checker.look({ type: 'folder', path: join(root, 'data') }, null, signal())).toMatchObject({
      type: 'failed',
      code: 'folder-app-data',
    });
  });

  it('starts again on a damaged memory', async () => {
    write('a.txt');
    const seen = await firstSeen();
    for (const bad of [seen.replace('"files":[[', '"files":[7,['), seen.replace(/"files":.*/, '"files":{}}')]) {
      expect((await look(bad)).type).toBe('first');
    }
  });
});
