/**
 * The view state file of a conversation (`chat/ui/store.ts`): what reads, what is never written over, the size rule,
 * and the rewind, fork and delete steps. A temp folder.
 */

import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import {
  mergeUiRecord,
  noUiRecords,
  parseUiStateFile,
  uiKeyEntry,
  uiKeyRef,
  uiRecordsBefore,
  UiStateStore,
  uiStateFileText,
  UiStateUnreadableError,
} from '../src/chat/ui/store.js';
import type { UiStoredFence } from '../src/chat/ui/types.js';

const HASH = '0123456789abcdef';
const ID = 'c-0001';

function key(entry: number, ordinal = 0): string {
  return `${entry}:${ordinal}:${HASH}`;
}

function rec(entry: number, at: number, extra: Partial<UiStoredFence> = {}): UiStoredFence {
  return { key: key(entry), at, values: { n: entry }, ...extra };
}

function records(...list: UiStoredFence[]) {
  const out = noUiRecords();
  for (const r of list) out[r.key] = r;
  return out;
}

let dir: string;
let logs: string[];
let store: UiStateStore;

beforeEach(() => {
  dir = join(mkdtempSync(join(tmpdir(), 'genui-store-')), 'ui-state');
  logs = [];
  store = new UiStateStore(dir, (line) => logs.push(line));
});

afterEach(() => {
  rmSync(join(dir, '..'), { recursive: true, force: true });
});

const file = (id = ID) => join(dir, `${id}.json`);

describe('fence keys', () => {
  it('reads the entry and ordinal of a key and nothing else', () => {
    expect(uiKeyEntry(key(12, 3))).toBe(12);
    expect(uiKeyRef(key(12, 3))).toEqual({ entry: 12, ordinal: 3, key: key(12, 3) });
    expect(uiKeyEntry(`0:0:${HASH}`)).toBe(0);
    for (const bad of [`01:0:${HASH}`, `1:0:${HASH.toUpperCase()}`, `1:0:${HASH}0`, `1:${HASH}`, `x:0:${HASH}`, '']) {
      expect(uiKeyEntry(bad)).toBeNull();
      expect(uiKeyRef(bad)).toBeNull();
    }
  });
});

describe('the file text', () => {
  it('reads a whole file, and refuses one bad record', () => {
    const good = { v: 1, fences: { [key(1)]: rec(1, 5) } };
    expect(parseUiStateFile(JSON.stringify(good))[key(1)]).toEqual(rec(1, 5));
    const deep = { ...rec(1, 5), sent: [Array.from({ length: 25 }, () => 'k'.repeat(129)).join('/')] };
    expect(parseUiStateFile(JSON.stringify({ v: 1, fences: { [key(1)]: deep } }))[key(1)]).toEqual(deep);
    for (const text of [
      'not json',
      JSON.stringify({ v: 2, fences: {} }),
      JSON.stringify({ v: 1, fences: { [key(1)]: { key: key(2), at: 1 } } }),
      JSON.stringify({ v: 1, fences: { [key(1)]: { ...rec(1, 1), sent: [''] } } }),
      JSON.stringify({ v: 1, fences: { [key(1)]: { ...rec(1, 1), pass: { text: '', status: 'odd' } } } }),
    ]) {
      expect(() => parseUiStateFile(text)).toThrow(UiStateUnreadableError);
    }
  });

  // Mutation: drop the newest instead of the oldest → red.
  it('past the count or the bytes, the records with the oldest `at` go', () => {
    const all = records(rec(1, 30), rec(2, 10), rec(3, 20));
    expect(Object.keys(parseUiStateFile(uiStateFileText(all, undefined, 2)))).toEqual([key(3), key(1)]);
    const one = Buffer.byteLength(uiStateFileText(records(rec(1, 30))));
    expect(Object.keys(parseUiStateFile(uiStateFileText(all, one + 8)))).toEqual([key(1)]);
  });

  it('a merge keeps the held fields a record leaves out, and the newer time', () => {
    const into = records(rec(1, 10, { sent: ['0/1'] }));
    mergeUiRecord(into, { key: key(1), at: 5, values: { n: 9 } });
    expect(into[key(1)]).toEqual({ key: key(1), at: 10, values: { n: 9 }, sent: ['0/1'] });
    const pass = { text: 'p', status: 'settled' as const, rounds: 1, model: 'm', at: 20 };
    mergeUiRecord(into, { key: key(1), at: 20, pass });
    expect(into[key(1)]).toEqual({ key: key(1), at: 20, values: { n: 9 }, sent: ['0/1'], pass });
    expect(Object.keys(uiRecordsBefore(records(rec(1, 1), rec(4, 1)), 4))).toEqual([key(1)]);
  });
});

describe('UiStateStore', () => {
  it('a missing file is no records; a write makes it 0600 in a 0700 folder; no records removes it', async () => {
    expect(await store.read(ID)).toEqual({ records: noUiRecords(), writable: true });
    await store.write(ID, records(rec(1, 1)));
    expect(statSync(file()).mode & 0o777).toBe(0o600);
    expect(statSync(dir).mode & 0o777).toBe(0o700);
    expect((await store.read(ID)).records[key(1)]).toEqual(rec(1, 1));
    await store.write(ID, noUiRecords());
    expect(existsSync(file())).toBe(false);
  });

  // Mutation: write over a file that did not read → red (the person's state is gone).
  it('an unreadable file is logged once and never written over', async () => {
    mkdirSync(dir, { recursive: true });
    writeFileSync(file(), '{"v":1,"fences":{"bad":1}}');
    expect(await store.read(ID)).toEqual({ records: noUiRecords(), writable: false });
    expect(await store.read(ID)).toEqual({ records: noUiRecords(), writable: false });
    expect(logs).toHaveLength(1);
    await store.write(ID, records(rec(1, 1)));
    await store.cut(ID, 0);
    expect(readFileSync(file(), 'utf8')).toBe('{"v":1,"fences":{"bad":1}}');
  });

  it('a rewind drops the records of the entries it removes', async () => {
    await store.write(ID, records(rec(1, 1), rec(3, 1), rec(5, 1)));
    await store.cut(ID, 3);
    expect(Object.keys((await store.read(ID)).records)).toEqual([key(1)]);
  });

  it('a fork keeps the records before its end', async () => {
    await store.write(ID, records(rec(1, 1), rec(3, 1)));
    expect(Object.keys(await store.kept(ID, 2))).toEqual([key(1)]);
    expect(await store.kept(ID, 1)).toEqual(noUiRecords());
  });

  // Mutation: a write queued before the delete makes the file again → red.
  it('a delete removes the file, and a later write makes no new one', async () => {
    await store.write(ID, records(rec(1, 1)));
    const late = store.write(ID, records(rec(2, 2)));
    await store.remove(ID);
    await late;
    await store.write(ID, records(rec(3, 3)));
    expect(existsSync(file())).toBe(false);
  });

  it('refuses an id that is not a safe name', async () => {
    await expect(store.read('../x')).rejects.toThrow();
  });
});
