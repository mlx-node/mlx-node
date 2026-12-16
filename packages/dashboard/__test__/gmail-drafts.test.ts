/**
 * The draft records file of a conversation: a sent record keeps To, Cc, Subject and body as they were sent, reads
 * back whole, and past the byte budget the oldest sent records give their text up but keep their state and ids. No
 * record is ever dropped: past the most records a conversation keeps, a new one is refused. A conversation and its
 * forks share one file, which goes with the last of them.
 */

import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  DRAFTS_MAX,
  DraftsFullError,
  draftsFileText,
  DraftsUnreadableError,
  FILE_TEXT_BUDGET,
  GmailDraftStore,
  parseDraftsFile,
} from '../src/chat/gmail-account/drafts.js';
import type { GmailDraftRecord } from '../src/chat/gmail-account/types.js';

function sent(n: number, body: string): GmailDraftRecord {
  return {
    state: 'sent',
    account: 'dana@example.com',
    messageId: `m${n}`,
    threadId: `t${n}`,
    to: 'sam@example.com',
    cc: '',
    subject: 's',
    body,
    at: n,
  };
}

describe('the draft records file', () => {
  it('round-trips a sent record with its text and a discarded one', () => {
    const drafts = { call_1: sent(1, 'Hi\nthere'), call_2: { state: 'discarded' as const, at: 2 } };
    expect(parseDraftsFile(draftsFileText(drafts))).toEqual(drafts);
  });

  it('reads a record without text, and drops text that does not read', () => {
    const old = { state: 'sent', account: 'dana@example.com', messageId: 'm1', threadId: 't1', to: 'a@b.co', at: 1 };
    expect(parseDraftsFile(JSON.stringify({ v: 1, drafts: { c: old } }))).toEqual({ c: old });
    const partial = { ...old, cc: '', subject: 's' };
    expect(parseDraftsFile(JSON.stringify({ v: 1, drafts: { c: partial } }))).toEqual({ c: old });
  });

  it('refuses the whole file when a sent or unknown record names no account it can read', () => {
    const noAccount = { state: 'sent', messageId: 'm1', threadId: 't1', to: 'a@b.co', at: 1 };
    const upper = { state: 'unknown', account: 'Dana@example.com', to: 'a@b.co', at: 1 };
    for (const record of [noAccount, upper]) {
      expect(() => parseDraftsFile(JSON.stringify({ v: 1, drafts: { c: record } }))).toThrow(DraftsUnreadableError);
    }
  });

  it('past the budget, strips the oldest sent records first and keeps every state', () => {
    const big = 'x'.repeat(4000);
    const drafts = { a: sent(1, big), b: sent(2, big), c: sent(3, big) };
    const text = draftsFileText(drafts, 9000);
    expect(Buffer.byteLength(text)).toBeLessThanOrEqual(9000);
    const back = parseDraftsFile(text);
    expect(Object.keys(back)).toEqual(['a', 'b', 'c']);
    expect(back.a).toEqual({
      state: 'sent',
      account: 'dana@example.com',
      messageId: 'm1',
      threadId: 't1',
      to: 'sam@example.com',
      at: 1,
    });
    expect(back.c).toEqual(drafts.c);
    expect(drafts.a).toEqual(sent(1, big));
  });

  it('keeps every record at the most a conversation holds, with To at its longest, inside the budget', () => {
    // A lone surrogate is written as `\ud800`: six bytes for one character.
    const to = '\ud800'.repeat(2000);
    const drafts: Record<string, GmailDraftRecord> = {};
    for (let i = 0; i < DRAFTS_MAX; i++)
      drafts[`call_${'x'.repeat(118)}${String(i).padStart(4, '0')}`] = {
        state: 'unknown',
        account: 'dana@example.com',
        to,
        at: i,
      };
    const text = draftsFileText(drafts);
    expect(Buffer.byteLength(text)).toBeLessThanOrEqual(FILE_TEXT_BUDGET);
    expect(Object.keys(parseDraftsFile(text))).toHaveLength(DRAFTS_MAX);
  });
});

describe('the draft store at its most records', () => {
  it('never drops the oldest record: a new call is refused, a call it holds is still written', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-gmail-drafts-'));
    const drafts: Record<string, GmailDraftRecord> = { call_0: sent(0, 'first') };
    for (let i = 1; i < DRAFTS_MAX; i++) drafts[`call_${i}`] = { state: 'discarded', at: i };
    writeFileSync(join(dir, 'conv.json'), draftsFileText(drafts));
    const store = new GmailDraftStore(dir);

    await expect(store.put('conv', 'call_new', { state: 'discarded', at: 1 })).rejects.toBeInstanceOf(DraftsFullError);
    const after = (await store.read('conv')).drafts;
    expect(Object.keys(after)).toHaveLength(DRAFTS_MAX);
    expect(after.call_0).toEqual(sent(0, 'first'));
    expect(after.call_new).toBeUndefined();

    await store.put('conv', 'call_1', { state: 'unknown', account: 'dana@example.com', to: 'a@b.co', at: 2 });
    expect((await store.read('conv')).drafts.call_1?.state).toBe('unknown');

    await store.delete('conv', 'call_2');
    await store.put('conv', 'call_new', { state: 'discarded', at: 3 });
    const back = parseDraftsFile(readFileSync(join(dir, 'conv.json'), 'utf8'));
    expect(back.call_new?.state).toBe('discarded');
    expect(back.call_0?.state).toBe('sent');
  });
});

/** A records file that is there but does not read: bad JSON, past the read limit, a folder. */
const UNREADABLE: Array<[string, (path: string) => void]> = [
  ['bad JSON', (path) => writeFileSync(path, '{"v":1,"drafts":{"call_0":{"state":"sent"')],
  ['too big', (path) => writeFileSync(path, Buffer.alloc(16 * 1024 * 1024 + 1, 0x20))],
  ['a folder', (path) => mkdirSync(path)],
];

describe('a records file that does not read', () => {
  it('is unreadable, never no records: bad JSON, another shape, or one entry that does not read', () => {
    const good = sent(1, 'b');
    for (const text of [
      '',
      'not json',
      '[]',
      JSON.stringify({ v: 2, drafts: {} }),
      JSON.stringify({ v: 1, drafts: [] }),
      JSON.stringify({ v: 1, drafts: { call_1: good, call_2: { state: 'sent', at: 2 } } }),
      JSON.stringify({ v: 1, drafts: { call_1: good, 'bad id': { state: 'discarded', at: 2 } } }),
    ])
      expect(() => parseDraftsFile(text), text).toThrow(DraftsUnreadableError);
  });

  it('reads a missing file as no records', async () => {
    const store = new GmailDraftStore(join(mkdtempSync(join(tmpdir(), 'mlx-gmail-drafts-')), 'none'));
    expect((await store.read('conv')).drafts).toEqual({});
  });

  it.each(UNREADABLE)('%s: read, put and delete reject and the file stays as it is', async (_, make) => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-gmail-drafts-'));
    const path = join(dir, 'conv.json');
    make(path);
    const before = statSync(path).isFile() ? readFileSync(path) : null;
    const store = new GmailDraftStore(dir);
    await expect(store.read('conv')).rejects.toBeInstanceOf(DraftsUnreadableError);
    await expect(store.put('conv', 'call_9', { state: 'discarded', at: 9 })).rejects.toBeInstanceOf(
      DraftsUnreadableError,
    );
    await expect(store.delete('conv', 'call_0')).rejects.toBeInstanceOf(DraftsUnreadableError);
    if (before === null) expect(statSync(path).isDirectory()).toBe(true);
    else expect(readFileSync(path).equals(before)).toBe(true);
  });

  it('is still removed with its conversation', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-gmail-drafts-'));
    writeFileSync(join(dir, 'conv.json'), 'not json');
    await new GmailDraftStore(dir).remove('conv');
    expect(existsSync(join(dir, 'conv.json'))).toBe(false);
  });
});

/** A store over conversations a test makes, forks and deletes: `parents` is what the agent's sessions would say. */
function forked(parents: Record<string, string | null>): {
  store: GmailDraftStore;
  dir: string;
  parents: Map<string, string | null>;
  forking: Set<string>;
  remove: (id: string) => Promise<void>;
  calls: (id: string) => Promise<Record<string, string>>;
  files: () => string[];
  restart: () => GmailDraftStore;
} {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-gmail-drafts-'));
  const lines = new Map(Object.entries(parents));
  const forking = new Set<string>();
  const make = (): GmailDraftStore => new GmailDraftStore(dir, () => ({ parents: lines, forking }));
  const h = {
    store: make(),
    dir,
    parents: lines,
    forking,
    remove: async (id: string): Promise<void> => {
      await h.store.leave(id);
      lines.delete(id);
      await h.store.remove(id);
    },
    calls: async (id: string): Promise<Record<string, string>> =>
      Object.fromEntries(Object.entries((await h.store.read(id)).drafts).map(([call, record]) => [call, record.state])),
    files: (): string[] => readdirSync(dir).sort(),
    restart: (): GmailDraftStore => (h.store = make()),
  };
  return h;
}

describe('the records of a fork line', () => {
  it('a conversation, its fork and the fork of that fork hold the same records, written from any of them', async () => {
    const h = forked({ a: null, b: 'a', c: 'b', other: null });
    await h.store.put('a', 'call_1', sent(1, 'one'));
    await h.store.put('c', 'call_2', sent(2, 'two'));
    await h.store.put('b', 'call_3', { state: 'discarded', at: 3 });
    const all = { call_1: 'sent', call_2: 'sent', call_3: 'discarded' };
    for (const id of ['a', 'b', 'c']) expect(await h.calls(id), id).toEqual(all);
    expect(await h.calls('other')).toEqual({});
    expect(h.files()).toEqual(['a.json']);
    await h.store.delete('c', 'call_1');
    expect(await h.calls('a')).toEqual({ call_2: 'sent', call_3: 'discarded' });
  });

  it('a deleted original leaves its records to the forks, and the last of them takes every file', async () => {
    const h = forked({ a: null, b: 'a', c: 'a' });
    await h.store.put('a', 'call_1', sent(1, 'one'));
    await h.remove('a');
    h.restart();
    expect(await h.calls('b')).toEqual({ call_1: 'sent' });
    await h.store.put('b', 'call_2', sent(2, 'two'));
    expect(await h.calls('c')).toEqual({ call_1: 'sent', call_2: 'sent' });
    await h.remove('b');
    expect(await h.calls('c')).toEqual({ call_1: 'sent', call_2: 'sent' });
    await h.remove('c');
    expect(h.files()).toEqual([]);
    await expect(h.store.put('c', 'call_3', sent(3, 'late'))).rejects.toThrow('conversation deleted');
    expect(h.files()).toEqual([]);
  });

  it('a deleted fork between the original and a later fork keeps the two in one line', async () => {
    const h = forked({ a: null, b: 'a', c: 'b', d: 'c' });
    await h.store.put('b', 'call_1', sent(1, 'one'));
    await h.remove('b');
    await h.remove('c');
    h.restart();
    expect(await h.calls('d')).toEqual({ call_1: 'sent' });
    await h.store.put('d', 'call_2', sent(2, 'two'));
    expect(await h.calls('a')).toEqual({ call_1: 'sent', call_2: 'sent' });
    expect(h.files()).toEqual(['a.json', 'b.fork.json', 'c.fork.json']);
    await h.remove('d');
    expect(h.files()).toEqual(['a.json']);
    await h.remove('a');
    expect(h.files()).toEqual([]);
  });

  it('a deleted conversation with a fork still being written keeps its records for the copy', async () => {
    const h = forked({ a: null, b: 'a' });
    await h.store.put('a', 'call_1', sent(1, 'one'));
    h.forking.add('b');
    await h.remove('b');
    await h.remove('a');
    h.forking.clear();
    h.parents.set('late', 'b');
    expect(await h.calls('late')).toEqual({ call_1: 'sent' });
    // The copy never came: nothing leads to the files any more.
    h.parents.delete('late');
    await h.store.remove('b');
    expect(h.files()).toEqual([]);
  });

  it('a Send that ends after its conversation was deleted is still recorded for the rest of the line', async () => {
    const h = forked({ a: null, b: 'a' });
    await h.store.put('b', 'call_1', { state: 'unknown', account: 'dana@example.com', to: 'a@b.co', at: 1 });
    await h.remove('b');
    await h.store.put('b', 'call_1', sent(1, 'one'));
    expect(await h.calls('a')).toEqual({ call_1: 'sent' });
    expect(h.files()).toEqual(['a.json']);
  });

  it("counts the records an earlier version wrote to a fork's own file, and leaves the files as they are", async () => {
    const h = forked({ a: null, b: 'a', c: 'a' });
    const twice = { ...sent(9, 'edited'), to: 'kim@example.com' };
    const write = (id: string, records: Record<string, GmailDraftRecord>): void =>
      writeFileSync(join(h.dir, `${id}.json`), draftsFileText(records));
    const unknown: GmailDraftRecord = { state: 'unknown', account: 'dana@example.com', to: 'a@b.co', at: 4 };
    write('a', { call_1: { state: 'discarded', at: 1 }, call_2: sent(2, 'two'), call_4: unknown });
    write('b', { call_1: sent(1, 'one'), call_2: twice, call_4: unknown });
    const before = h.files().map((name) => readFileSync(join(h.dir, name), 'utf8'));
    for (const id of ['a', 'b', 'c'])
      expect(await h.calls(id), id).toEqual({ call_1: 'sent', call_2: 'sent', call_4: 'unknown' });
    // Sent from both before they shared a file: each shows what went out from it.
    expect((await h.store.read('a')).drafts.call_2).toEqual(sent(2, 'two'));
    expect((await h.store.read('b')).drafts.call_2).toEqual(twice);
    expect(h.files().map((name) => readFileSync(join(h.dir, name), 'utf8'))).toEqual(before);

    await h.store.delete('c', 'call_4');
    expect(await h.calls('b')).toEqual({ call_1: 'sent', call_2: 'sent' });
    await h.remove('b');
    expect(h.files()).toEqual(['a.json']);
    expect(await h.calls('c')).toEqual({ call_1: 'sent', call_2: 'sent' });
  });

  // Mutation: fold only when the whole line reads → the delete takes the one sent record of the draft.
  it("a deleted fork hands its own file's records over also while another fork's file does not read", async () => {
    const h = forked({ a: null, b: 'a', c: 'a' });
    writeFileSync(join(h.dir, 'b.json'), draftsFileText({ call_1: sent(1, 'one') }));
    writeFileSync(join(h.dir, 'c.json'), 'not json');
    await h.remove('b');
    await expect(h.store.read('a')).rejects.toBeInstanceOf(DraftsUnreadableError);
    await h.remove('c');
    expect(await h.calls('a')).toEqual({ call_1: 'sent' });
  });

  it('finds the record of a call in any file, past a file that does not read and does not name it', async () => {
    const h = forked({ a: null });
    expect(await h.store.find('call_1')).toBeNull();
    writeFileSync(join(h.dir, 'x.json'), 'not json');
    writeFileSync(join(h.dir, 'y.json'), draftsFileText({ call_1: { state: 'discarded', at: 1 } }));
    writeFileSync(join(h.dir, 'z.json'), draftsFileText({ call_1: sent(1, 'one') }));
    expect(await h.store.find('call_1')).toEqual(sent(1, 'one'));
    expect(await h.store.find('call_2')).toBeNull();
    writeFileSync(join(h.dir, 'x.json'), '{"v":1,"drafts":{"call_2":');
    await expect(h.store.find('call_2')).rejects.toBeInstanceOf(DraftsUnreadableError);
  });

  it.each(UNREADABLE)('%s: no conversation of the line reads or writes, another one does', async (_, make) => {
    const h = forked({ a: null, b: 'a', c: 'b', other: null });
    make(join(h.dir, 'a.json'));
    for (const id of ['a', 'b', 'c']) {
      await expect(h.store.read(id), id).rejects.toBeInstanceOf(DraftsUnreadableError);
      await expect(h.store.put(id, 'call_1', sent(1, 'one')), id).rejects.toBeInstanceOf(DraftsUnreadableError);
    }
    expect(await h.calls('other')).toEqual({});
    // Deleting the original does not open the drafts of its forks: what was sent is still not known.
    await h.remove('a');
    await expect(h.store.read('c')).rejects.toBeInstanceOf(DraftsUnreadableError);
  });

  it('a kept fork link or a list of sessions that does not read is unreadable, never no records', async () => {
    const h = forked({ a: null, b: 'a', c: 'b' });
    await h.store.put('a', 'call_1', sent(1, 'one'));
    await h.remove('b');
    for (const text of ['', '{"v":1}', '{"v":1,"forkOf":"../a"}', '{"v":2,"forkOf":"a"}']) {
      writeFileSync(join(h.dir, 'b.fork.json'), text);
      h.restart();
      await expect(h.store.read('c'), text).rejects.toBeInstanceOf(DraftsUnreadableError);
      expect(await h.calls('a')).toEqual({ call_1: 'sent' });
    }
    const blind = new GmailDraftStore(h.dir, () => {
      throw new Error('EACCES');
    });
    await expect(blind.read('a')).rejects.toBeInstanceOf(DraftsUnreadableError);
    await expect(blind.remove('a')).rejects.toBeInstanceOf(DraftsUnreadableError);
    expect(h.files()).toEqual(['a.json', 'b.fork.json']);
  });

  it('refuses to let a fork go when its place in the line cannot be kept', async () => {
    const h = forked({ a: null, b: 'a', c: 'b' });
    await h.store.put('a', 'call_1', sent(1, 'one'));
    mkdirSync(join(h.dir, 'b.fork.json'));
    await expect(h.store.leave('b')).rejects.toThrow();
    expect(await h.calls('c')).toEqual({ call_1: 'sent' });
  });

  it('counts the records of the whole line against the most a file holds', async () => {
    const h = forked({ a: null, b: 'a' });
    const drafts: Record<string, GmailDraftRecord> = {};
    for (let i = 0; i < DRAFTS_MAX; i++) drafts[`call_${i}`] = { state: 'discarded', at: i };
    writeFileSync(join(h.dir, 'a.json'), draftsFileText(drafts));
    await expect(h.store.put('b', 'call_new', sent(1, 'one'))).rejects.toBeInstanceOf(DraftsFullError);
    expect(Object.keys(await h.calls('b'))).toHaveLength(DRAFTS_MAX);
  });
});
