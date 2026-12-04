/**
 * The draft records file of a conversation: a sent record keeps To, Cc, Subject and body as they were sent, reads
 * back whole, and past the byte budget the oldest sent records give their text up but keep their state and ids. No
 * record is ever dropped: past the most records a conversation keeps, a new one is refused.
 */

import { existsSync, mkdirSync, mkdtempSync, readFileSync, statSync, writeFileSync } from 'node:fs';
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
    const after = await store.read('conv');
    expect(Object.keys(after)).toHaveLength(DRAFTS_MAX);
    expect(after.call_0).toEqual(sent(0, 'first'));
    expect(after.call_new).toBeUndefined();

    await store.put('conv', 'call_1', { state: 'unknown', account: 'dana@example.com', to: 'a@b.co', at: 2 });
    expect((await store.read('conv')).call_1?.state).toBe('unknown');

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
    expect(await store.read('conv')).toEqual({});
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
