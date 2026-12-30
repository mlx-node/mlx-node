/**
 * Work without a folder: the scratch folders under `~/Portato` (made new per conversation, recorded, removed only when
 * empty) and the route fields that ask for one (`noFolder`, never beside `cwd`).
 */

import { existsSync, mkdirSync, mkdtempSync, realpathSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { ApiError } from '../src/api/errors.js';
import { createConversationInput, draftPermissionModeInput, workHooksQuery } from '../src/chat/route-input.js';
import {
  makeScratch,
  readScratchRecordsSync,
  removeIfEmpty,
  ScratchFolders,
  scratchRoot,
  stampName,
} from '../src/chat/work-scratch.js';

const AT = new Date(2026, 10, 26, 20, 57, 31).getTime();
const STAMP = '2026-11-26-2057';

let base = '';
afterEach(() => {
  if (base !== '') rmSync(base, { recursive: true, force: true });
  base = '';
});

function home(): string {
  base = mkdtempSync(join(tmpdir(), 'mlx-scratch-'));
  const dir = join(base, 'home');
  mkdirSync(dir);
  return dir;
}

function refusal(run: () => unknown): { code: string; reason?: string } {
  try {
    run();
  } catch (error) {
    if (error instanceof ApiError) return { code: error.code, ...(error.reason ? { reason: error.reason } : {}) };
    throw error;
  }
  throw new Error('expected a refusal');
}

describe('the scratch folders', () => {
  // Mutation: UTC fields in place of local ones → another hour on any machine off UTC.
  it('names a folder by the local minute', () => {
    expect(stampName(AT)).toBe(STAMP);
    expect(stampName(new Date(2027, 0, 2, 3, 4).getTime())).toBe('2027-01-02-0304');
    expect(scratchRoot('/Users/me')).toBe(join('/Users/me', 'Portato'));
  });

  // Mutations: the child made with `recursive` (a taken name is reused); the root or the child not 0700.
  it('makes the root and a new 0700 folder; a second one in the minute gets -2; both stay', async () => {
    const root = scratchRoot(home());
    const first = await makeScratch(root, AT);
    const second = await makeScratch(root, AT);
    const real = realpathSync(root);
    expect([first, second]).toEqual([join(real, STAMP), join(real, `${STAMP}-2`)]);
    for (const path of [root, first!, second!]) expect([path, statSync(path).mode & 0o777]).toEqual([path, 0o700]);
  });

  // Mutation: no end to the names → a tenth folder in one minute.
  it('gives up after -9 and leaves an existing root as it is', async () => {
    const root = scratchRoot(home());
    mkdirSync(root, { mode: 0o755 });
    for (const name of [STAMP, ...[2, 3, 4, 5, 6, 7, 8, 9].map((n) => `${STAMP}-${n}`)]) mkdirSync(join(root, name));
    expect(await makeScratch(root, AT)).toBeNull();
    expect(existsSync(join(root, `${STAMP}-10`))).toBe(false);
    expect(statSync(root).mode & 0o777).toBe(0o755);
  });

  // Mutation: a failed root `mkdir` thrown as it is → a raw fs error reaches the route.
  it('a file where the root goes: no folder', async () => {
    const root = scratchRoot(home());
    writeFileSync(root, 'x');
    expect(await makeScratch(root, AT)).toBeNull();
  });

  // Mutation: the length rule left out → a folder the agent cannot keep conversations for.
  it('a path whose encoded form is over 255 bytes is not made', async () => {
    const deep = join(home(), 'd'.repeat(120), 'e'.repeat(120));
    mkdirSync(deep, { recursive: true });
    const root = scratchRoot(deep);
    expect(await makeScratch(root, AT)).toBeNull();
    expect(existsSync(join(root, STAMP))).toBe(false);
  });

  // Mutations: the record kept in memory only (a new reader does not own it); the inode left out of the match (a new
  // folder at the path is owned); the drop not written (the next reader owns it again).
  it('a record names a folder the app made: it survives a new read, a new folder at its path is not owned', async () => {
    const h = home();
    const file = join(base, 'chat', 'scratch-folders.json');
    const made = (await makeScratch(scratchRoot(h), AT))!;
    const kept = (await makeScratch(scratchRoot(h), AT))!;
    const folders = new ScratchFolders(file);
    await folders.add(made);
    await folders.add(kept);
    expect(statSync(file).mode & 0o777).toBe(0o600);
    expect([folders.owns(made), new ScratchFolders(file).owns(made)]).toEqual([true, true]);
    const records = readScratchRecordsSync(file);
    const id = statSync(made, { bigint: true });
    expect(records.get(made)).toEqual({ path: made, dev: String(id.dev), ino: String(id.ino) });
    const picked = join(realpathSync(scratchRoot(h)), 'my-project');
    mkdirSync(picked);
    expect([folders.has(picked), folders.owns(picked)]).toEqual([false, false]);
    renameSync(kept, `${kept}-moved`);
    mkdirSync(kept);
    expect([folders.has(kept), folders.owns(kept)]).toEqual([true, false]);
    await folders.drop(made);
    expect([...readScratchRecordsSync(file).keys()]).toEqual([kept]);
    expect(new ScratchFolders(file).owns(made)).toBe(false);
  });

  // Mutation: the device compared → after a restart of the Mac the app does not know the folders it made.
  it('a folder is the same one after a restart gave its volume another device number', async () => {
    const h = home();
    const file = join(base, 'scratch-folders.json');
    const made = (await makeScratch(scratchRoot(h), AT))!;
    const id = statSync(made, { bigint: true });
    writeFileSync(
      file,
      JSON.stringify({ version: 1, folders: [{ path: made, dev: String(id.dev + 2n), ino: String(id.ino) }] }),
    );
    const folders = new ScratchFolders(file);
    expect([folders.has(made), folders.owns(made)]).toEqual([true, true]);
    rmSync(made, { recursive: true });
    expect([folders.has(made), folders.owns(made)]).toEqual([true, false]);
  });

  // Mutation: a failed write left in memory → a folder the app removed reads as its own.
  it('a record that cannot be written is not kept; a broken file has no records', async () => {
    const h = home();
    const held = join(base, 'held');
    writeFileSync(held, 'x');
    const made = (await makeScratch(scratchRoot(h), AT))!;
    const folders = new ScratchFolders(join(held, 'scratch-folders.json'));
    await expect(folders.add(made)).rejects.toThrow();
    expect(folders.owns(made)).toBe(false);
    const broken = join(base, 'broken.json');
    writeFileSync(broken, '{"version":1,"folders":[{"path":5}]');
    expect(readScratchRecordsSync(broken).size).toBe(0);
    writeFileSync(broken, JSON.stringify({ version: 1, folders: [{ path: made, dev: '1' }, null] }));
    expect(readScratchRecordsSync(broken).size).toBe(0);
    expect(existsSync(made)).toBe(true);
  });

  // Mutation: a recursive remove → the user's file goes with the folder.
  it('removes an empty folder only', async () => {
    const root = scratchRoot(home());
    const empty = (await makeScratch(root, AT))!;
    const kept = (await makeScratch(root, AT))!;
    writeFileSync(join(kept, 'notes.md'), 'mine');
    expect(await removeIfEmpty(empty)).toBe(true);
    expect(await removeIfEmpty(kept)).toBe(false);
    expect(existsSync(empty)).toBe(false);
    expect(existsSync(join(kept, 'notes.md'))).toBe(true);
    expect(await removeIfEmpty(join(root, 'missing'))).toBe(false);
  });
});

describe('the route fields of Work without a folder', () => {
  // Mutations: `noFolder` beside `cwd` accepted; `false` read as absent; `noFolder` in Chat accepted.
  it('a create takes `noFolder: true` in Work only, and never with `cwd`', () => {
    expect(createConversationInput({ mode: 'work', text: 'hi', noFolder: true })).toEqual({
      mode: 'work',
      text: 'hi',
      noFolder: true,
    });
    for (const body of [
      { mode: 'work', text: 'hi', noFolder: true, cwd: '/Users/me/code' },
      { mode: 'work', text: 'hi', noFolder: false },
      { mode: 'work', text: 'hi', noFolder: 'true' },
      { mode: 'chat', text: 'hi', noFolder: true },
    ]) {
      expect([body, refusal(() => createConversationInput(body)).code]).toEqual([body, 'E_BAD_REQUEST']);
    }
    expect(createConversationInput({ mode: 'work', text: 'hi' })).toEqual({ mode: 'work', text: 'hi' });
  });

  // Mutations: an up with no place accepted; an up with both; a down that names no folder refused.
  it('a draft move up names a folder or no folder, never both; a move down names neither', () => {
    expect(draftPermissionModeInput({ mode: 'auto', up: true, noFolder: true, temp: '/tmp' })).toEqual({
      mode: 'auto',
      up: true,
      cwd: null,
      temp: '/tmp',
    });
    expect(draftPermissionModeInput({ mode: 'bypass', up: true, cwd: '/Users/me/code' })).toMatchObject({
      cwd: '/Users/me/code',
    });
    expect(draftPermissionModeInput({ mode: 'ask', up: false })).toEqual({
      mode: 'ask',
      up: false,
      cwd: null,
      temp: null,
    });
    for (const body of [
      { mode: 'bypass', up: true },
      { mode: 'bypass', up: true, cwd: '/Users/me/code', noFolder: true },
      { mode: 'bypass', up: true, noFolder: false },
      { mode: 'ask', up: false, noFolder: true },
    ]) {
      expect([body, refusal(() => draftPermissionModeInput(body)).code]).toEqual([body, 'E_BAD_REQUEST']);
    }
  });

  // Mutation: `noFolder` read as any value → `?noFolder=0` asks for no folder.
  it('the hooks query names a folder or `noFolder=1`', () => {
    expect(workHooksQuery(new URLSearchParams('noFolder=1'))).toBeNull();
    expect(workHooksQuery(new URLSearchParams('cwd=%2FUsers%2Fme%2Fcode'))).toBe('/Users/me/code');
    expect(refusal(() => workHooksQuery(new URLSearchParams('noFolder=0'))).code).toBe('E_BAD_REQUEST');
    expect(refusal(() => workHooksQuery(new URLSearchParams('noFolder=1&cwd=%2Fx'))).code).toBe('E_BAD_REQUEST');
    expect(refusal(() => workHooksQuery(new URLSearchParams(''))).reason).toBe('cwd-invalid');
  });
});
