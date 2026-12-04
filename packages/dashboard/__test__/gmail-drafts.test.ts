/**
 * The draft records file of a conversation: a sent record keeps To, Cc, Subject and body as they were sent, reads
 * back whole, and past the byte budget the oldest sent records give their text up but keep their state and ids.
 */

import { describe, expect, it } from 'vite-plus/test';

import { draftsFileText, parseDraftsFile } from '../src/chat/gmail-account/drafts.js';
import type { GmailDraftRecord } from '../src/chat/gmail-account/types.js';

function sent(n: number, body: string): GmailDraftRecord {
  return {
    state: 'sent',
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

  it('reads an old record without text, and drops text that does not read', () => {
    const old = { state: 'sent', messageId: 'm1', threadId: 't1', to: 'a@b.co', at: 1 };
    expect(parseDraftsFile(JSON.stringify({ v: 1, drafts: { c: old } }))).toEqual({ c: old });
    const partial = { ...old, cc: '', subject: 's' };
    expect(parseDraftsFile(JSON.stringify({ v: 1, drafts: { c: partial } }))).toEqual({ c: old });
  });

  it('past the budget, strips the oldest sent records first and keeps every state', () => {
    const big = 'x'.repeat(4000);
    const drafts = { a: sent(1, big), b: sent(2, big), c: sent(3, big) };
    const text = draftsFileText(drafts, 9000);
    expect(Buffer.byteLength(text)).toBeLessThanOrEqual(9000);
    const back = parseDraftsFile(text);
    expect(Object.keys(back)).toEqual(['a', 'b', 'c']);
    expect(back.a).toEqual({ state: 'sent', messageId: 'm1', threadId: 't1', to: 'sam@example.com', at: 1 });
    expect(back.c).toEqual(drafts.c);
    expect(drafts.a).toEqual(sent(1, big));
  });
});
