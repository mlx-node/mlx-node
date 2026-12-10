/**
 * The agent-tab envelopes between the Control Panel and MAIN, and the preload's hop between MAIN and the page: each
 * reader takes exactly its shape and nothing more, and the words and limits equal the wire contract.
 */

import { mkdtempSync, readFileSync } from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { callSignature } from '../../dashboard/src/chat/browser-host/broker.js';
import { BrowserService } from '../../dashboard/src/chat/browser-host/service.js';
import { readRef, readText, TEXT_MAX_CHARS, type BrowserCall } from '../../dashboard/src/chat/browser/args.js';
import { askBroker } from '../../dashboard/src/chat/browser/broker-client.js';
import * as wire from '../../dashboard/src/chat/browser/main-wire.js';
import type {
  AgentTabEvent,
  AgentTabOp,
  AgentTabReply,
  AgentTabRequest,
} from '../../dashboard/src/chat/browser/main-wire.js';
import { parseBrowserResultText } from '../../dashboard/src/chat/browser/result-text.js';
import { BROWSER } from '../../dashboard/ui/src/lib/browser-strings.js';
import { fill } from '../../dashboard/ui/src/lib/chat-strings.js';
import { captionForm, readAgentTabMessage as readPeekMessage } from '../../dashboard/ui/src/lib/web-view.js';
import {
  BROWSER_ABORT_MESSAGE,
  BROWSER_CALL_MESSAGE,
  BROWSER_EVENT_MESSAGE,
  BROWSER_REPLY_MESSAGE,
  createPanelBrowser,
  isBrowserCallId,
  PANEL_WAIT_EXTRA_MS,
  readAgentTabRequest,
  readBrowserAbortMessage,
  readBrowserCallMessage,
  readBrowserEventMessage,
  readBrowserReplyMessage,
} from '../src/control-panel/browser-messages.js';
import * as limits from '../src/main/agent-tabs/limits.js';

afterEach(() => {
  vi.useRealTimers();
});

const ORIGIN = 'https://github.com';
/** The item the model was shown for a ref. */
const SEEN = { role: 'button', name: 'Resolve' };
const OPS: AgentTabOp[] = [
  { kind: 'open', url: 'https://example.com/a' },
  { kind: 'snapshot' },
  { kind: 'read' },
  { kind: 'screenshot' },
  { kind: 'scroll', direction: 'up' },
  { kind: 'back' },
  { kind: 'click', ref: 12, origin: ORIGIN, tab: 1, seen: SEEN },
  { kind: 'click', ref: 12, origin: ORIGIN, tab: 1, seen: null },
  { kind: 'type', ref: 3, text: 'usb c cable', press: 'Enter', origin: ORIGIN, tab: 4, seen: SEEN },
  { kind: 'type', ref: 3, text: '', press: null, origin: ORIGIN, tab: Number.MAX_SAFE_INTEGER, seen: null },
  { kind: 'press', key: 'Shift+Tab', origin: ORIGIN, tab: 2 },
  { kind: 'release' },
  { kind: 'close' },
];

const request = (op: AgentTabOp, extra: Partial<AgentTabRequest> = {}): AgentTabRequest => ({
  conv: '0b7c',
  mode: 'chat',
  owner: 't-9',
  gen: 0,
  op,
  ...extra,
});

const call = (req: unknown, id: unknown = 'b-17'): Record<string, unknown> => ({
  type: BROWSER_CALL_MESSAGE,
  id,
  request: req,
});

describe('words and limits shared with the Control Panel', () => {
  it('equal the wire contract', () => {
    expect(BROWSER_CALL_MESSAGE).toBe(wire.BROWSER_CALL_TYPE);
    expect(BROWSER_REPLY_MESSAGE).toBe(wire.BROWSER_REPLY_TYPE);
    expect(BROWSER_EVENT_MESSAGE).toBe(wire.BROWSER_EVENT_TYPE);
    expect(BROWSER_ABORT_MESSAGE).toBe(wire.BROWSER_ABORT_TYPE);
    expect(PANEL_WAIT_EXTRA_MS).toBe(wire.PANEL_WAIT_EXTRA_MS);
    expect([...limits.BROWSER_KEYS]).toEqual([...wire.BROWSER_KEYS]);
    expect(limits.AGENT_TAB_ID_MAX_CHARS).toBe(wire.AGENT_TAB_ID_MAX_CHARS);
    expect(limits.OP_BUDGET_MS).toEqual(wire.OP_BUDGET_MS);
  });

  it('gives each op its class budget', () => {
    const budgets = OPS.map((op) => [op.kind, limits.opBudgetMs(op)]);
    expect(Object.fromEntries(budgets)).toEqual({
      open: wire.OP_BUDGET_MS.open,
      snapshot: wire.OP_BUDGET_MS.look,
      read: wire.OP_BUDGET_MS.look,
      screenshot: wire.OP_BUDGET_MS.look,
      scroll: wire.OP_BUDGET_MS.act,
      back: wire.OP_BUDGET_MS.act,
      click: wire.OP_BUDGET_MS.act,
      type: wire.OP_BUDGET_MS.act,
      press: wire.OP_BUDGET_MS.act,
      release: wire.OP_BUDGET_MS.release,
      close: wire.OP_BUDGET_MS.release,
    });
  });
});

describe('call ids', () => {
  it('takes 1-128 characters of letters, digits and . _ : -', () => {
    for (const id of ['b-17', 'a', 'x'.repeat(128), 'A.b_c:d-9']) expect(isBrowserCallId(id), id).toBe(true);
    for (const id of ['', 'x'.repeat(129), 'b 1', 'b/1', 'b\n1', 'bé', 'b​1', 17, null, undefined]) {
      expect(isBrowserCallId(id), String(id)).toBe(false);
    }
  });
});

describe('the call MAIN reads', () => {
  it('takes every op shape and gives back an equal request', () => {
    for (const op of OPS) {
      const req = request(op);
      expect(readBrowserCallMessage(call(req)), op.kind).toEqual({ id: 'b-17', request: req });
    }
    expect(readAgentTabRequest(request({ kind: 'snapshot' }, { mode: 'work', owner: 'run:r1' }))).toEqual(
      request({ kind: 'snapshot' }, { mode: 'work', owner: 'run:r1' }),
    );
  });

  it('hands on a fresh copy of what it read, not the posted object', () => {
    const req = request({ kind: 'click', ref: 12, origin: ORIGIN, tab: 1, seen: SEEN });
    const read = readBrowserCallMessage(call(req));
    if (read === null || read === 'invalid') throw new Error('not read');
    expect(read.request).not.toBe(req);
    expect(read.request.op).not.toBe(req.op);
  });

  it('answers null for another type and for a value that is not a message', () => {
    for (const value of [
      null,
      undefined,
      'mlx-browser-call',
      7,
      [],
      { type: 'mlx-remote-call', id: 'b', request: {} },
    ]) {
      expect(readBrowserCallMessage(value)).toBeNull();
    }
  });

  it('refuses an envelope with a key more or less, or a bad id', () => {
    const req = request({ kind: 'snapshot' });
    expect(readBrowserCallMessage({ ...call(req), extra: 1 })).toBe('invalid');
    expect(readBrowserCallMessage({ type: BROWSER_CALL_MESSAGE, id: 'b-1' })).toBe('invalid');
    expect(readBrowserCallMessage(call(req, 'x'.repeat(129)))).toBe('invalid');
    expect(readBrowserCallMessage(call(req, 'b 1'))).toBe('invalid');
    expect(readBrowserCallMessage(call(req, 17))).toBe('invalid');
  });

  it('refuses a request of another shape', () => {
    const op: AgentTabOp = { kind: 'snapshot' };
    const bad: unknown[] = [
      { ...request(op), extra: true },
      { conv: '0b7c', mode: 'chat', op },
      request(op, { conv: '' }),
      request(op, { conv: 'c'.repeat(129) }),
      request(op, { owner: '' }),
      request(op, { owner: 'o'.repeat(129) }),
      { ...request(op), mode: 'agent' },
      { ...request(op), conv: 7 },
      [request(op)],
    ];
    for (const value of bad) expect(readBrowserCallMessage(call(value)), JSON.stringify(value)).toBe('invalid');
    expect(readAgentTabRequest(request(op, { conv: 'c'.repeat(128), owner: 'o'.repeat(128) }))).not.toBeNull();
  });

  it('stop generation: takes a non-negative safe integer gen and refuses a call without one', () => {
    for (const op of OPS) {
      const { gen: _, ...bare } = request(op);
      expect(readBrowserCallMessage(call(bare)), op.kind).toBe('invalid');
    }
    for (const gen of [-1, 1.5, '1', null, Number.MAX_SAFE_INTEGER + 1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(readAgentTabRequest({ ...request({ kind: 'snapshot' }), gen }), String(gen)).toBeNull();
    }
    for (const gen of [0, 1, Number.MAX_SAFE_INTEGER]) {
      expect(readAgentTabRequest(request({ kind: 'snapshot' }, { gen }))?.gen).toBe(gen);
    }
  });

  it('refuses an op of another shape or out of range', () => {
    const bad: unknown[] = [
      { kind: 'eval', code: '1' },
      { kind: 'snapshot', offset: 0 },
      { kind: 'release', owner: 't' },
      { kind: 'open' },
      { kind: 'open', url: '' },
      { kind: 'open', url: `https://a.example/${'x'.repeat(2048)}` },
      { kind: 'open', url: 7 },
      { kind: 'scroll' },
      { kind: 'scroll', direction: 'left' },
      { kind: 'click', ref: 12, tab: 1, seen: SEEN },
      { kind: 'click', ref: 0, origin: ORIGIN, tab: 1, seen: SEEN },
      { kind: 'click', ref: 1.5, origin: ORIGIN, tab: 1, seen: SEEN },
      { kind: 'click', ref: 1_000_000_000, origin: ORIGIN, tab: 1, seen: SEEN },
      { kind: 'click', ref: '12', origin: ORIGIN, tab: 1, seen: SEEN },
      { kind: 'click', ref: 12, origin: '', tab: 1, seen: SEEN },
      { kind: 'click', ref: 12, origin: ORIGIN, tab: 1, x: 1, seen: SEEN },
      { kind: 'type', ref: 3, text: 'a', origin: ORIGIN, tab: 1, seen: SEEN },
      { kind: 'type', ref: 3, text: 'a'.repeat(2001), press: null, origin: ORIGIN, tab: 1, seen: SEEN },
      { kind: 'type', ref: 3, text: 'a', press: 'enter', origin: ORIGIN, tab: 1, seen: SEEN },
      { kind: 'type', ref: 3, text: 5, press: null, origin: ORIGIN, tab: 1, seen: SEEN },
      { kind: 'press', key: 'enter', origin: ORIGIN },
      { kind: 'press', key: 'F5', origin: ORIGIN },
      { kind: 'press', key: 'Enter' },
      'snapshot',
      null,
    ];
    for (const op of bad)
      expect(readBrowserCallMessage(call(request(op as AgentTabOp))), JSON.stringify(op)).toBe('invalid');
    expect(
      readAgentTabRequest(
        request({
          kind: 'type',
          ref: 999_999_999,
          text: 'a'.repeat(2000),
          press: 'Tab',
          origin: ORIGIN,
          tab: 1,
          seen: SEEN,
        }),
      ),
    ).not.toBeNull();
    for (const key of wire.BROWSER_KEYS)
      expect(readAgentTabRequest(request({ kind: 'press', key, origin: ORIGIN, tab: 1 }))).not.toBeNull();
  });

  it('R9 C-1: takes a click or type only with the number of the tab its ref came from, a whole number from 1', () => {
    for (const tab of [undefined, null, 0, -1, 1.5, '1', Number.MAX_SAFE_INTEGER + 1]) {
      const click = { kind: 'click', ref: 12, origin: ORIGIN, seen: SEEN, ...(tab === undefined ? {} : { tab }) };
      const type = {
        kind: 'type',
        ref: 3,
        text: 'a',
        press: null,
        origin: ORIGIN,
        seen: SEEN,
        ...(tab === undefined ? {} : { tab }),
      };
      expect(readAgentTabRequest(request(click as AgentTabOp)), `click ${String(tab)}`).toBeNull();
      expect(readAgentTabRequest(request(type as AgentTabOp)), `type ${String(tab)}`).toBeNull();
    }
    expect(readAgentTabRequest(request({ kind: 'click', ref: 12, origin: ORIGIN, tab: 7, seen: SEEN }))?.op).toEqual({
      kind: 'click',
      ref: 12,
      origin: ORIGIN,
      tab: 7,
      seen: SEEN,
    });
  });

  it('S-1: takes a click or type only with the item the model was shown for its ref, or null for none', () => {
    const click = (seen: unknown): unknown => ({ kind: 'click', ref: 12, origin: ORIGIN, tab: 1, seen });
    const type = (seen: unknown): unknown => ({
      kind: 'type',
      ref: 3,
      text: 'a',
      press: null,
      origin: ORIGIN,
      tab: 1,
      seen,
    });
    const role = 'r'.repeat(limits.ITEM_ROLE_MAX_CHARS);
    const name = 'n'.repeat(limits.ITEM_NAME_MAX_CHARS);
    for (const seen of [null, SEEN, { role: 'clickable', name: '' }, { role, name }]) {
      for (const op of [click(seen), type(seen)]) {
        expect(readAgentTabRequest(request(op as AgentTabOp))?.op, JSON.stringify(op)).toEqual(op);
      }
    }
    const { seen: _, ...bare } = click(SEEN) as { seen: unknown };
    const { seen: __, ...bareType } = type(SEEN) as { seen: unknown };
    expect(readAgentTabRequest(request(bare as AgentTabOp))).toBeNull();
    expect(readAgentTabRequest(request(bareType as AgentTabOp))).toBeNull();
    for (const seen of [
      undefined,
      {},
      { role: 'button' },
      { name: 'Resolve' },
      { role: '', name: 'Resolve' },
      { role: `${role}r`, name: 'Resolve' },
      { role: 'button', name: `${name}n` },
      { role: 'button', name: 'Resolve', ref: 12 },
      { role: 7, name: 'Resolve' },
      { role: 'button', name: null },
      ['button', 'Resolve'],
      'button Resolve',
    ]) {
      for (const op of [click(seen), type(seen)]) {
        expect(readAgentTabRequest(request(op as AgentTabOp)), JSON.stringify(op)).toBeNull();
      }
    }
  });

  it('R18 H-1 dispatch: takes a press only with the number of the tab its grant named, a whole number from 1', () => {
    for (const tab of [undefined, null, 0, -1, 1.5, '1', Number.MAX_SAFE_INTEGER + 1]) {
      const press = { kind: 'press', key: 'Enter', origin: ORIGIN, ...(tab === undefined ? {} : { tab }) };
      expect(readAgentTabRequest(request(press as AgentTabOp)), `press ${String(tab)}`).toBeNull();
    }
    expect(
      readAgentTabRequest(request({ kind: 'press', key: 'Enter', origin: ORIGIN, tab: 7 } as AgentTabOp))?.op,
    ).toEqual({
      kind: 'press',
      key: 'Enter',
      origin: ORIGIN,
      tab: 7,
    });
  });

  const clicked = (ref: number) =>
    readAgentTabRequest(request({ kind: 'click', ref, origin: ORIGIN, tab: 1, seen: SEEN }));

  it('R29 R-1: ref past the readers: takes every ref the page agent issues, e1 to e999999999, and none after it', () => {
    expect(clicked(0)).toBeNull();
    expect(clicked(1)).not.toBeNull();
    expect(clicked(1_000_000)).not.toBeNull();
    expect(limits.REF_MAX).toBe(999_999_999);
    expect(clicked(limits.REF_MAX)).not.toBeNull();
    expect(clicked(limits.REF_MAX + 1)).toBeNull();
  });

  it('R29 R-1: ref past the readers: takes every ref browser_click reads, as args.ts reads them', () => {
    for (const ref of [0, 1, 999_999, 1_000_000, 999_999_999, 1_000_000_000]) {
      const main = clicked(ref) !== null;
      expect(readRef(ref) !== null, `ref ${ref}`).toBe(main);
      expect(readRef(`e${ref}`) !== null, `ref e${ref}`).toBe(main);
    }
  });

  it('takes every text browser_type reads: code points, as args.ts counts them', () => {
    const typed = (text: string) =>
      readAgentTabRequest(request({ kind: 'type', ref: 3, text, press: null, origin: ORIGIN, tab: 1, seen: SEEN }));
    const longest = '\u{1F600}'.repeat(TEXT_MAX_CHARS);
    expect(readText(longest)).toBe(longest);
    expect(typed(longest)).not.toBeNull();
    const over = '\u{1F600}'.repeat(TEXT_MAX_CHARS + 1);
    expect(readText(over)).toBeNull();
    expect(typed(over)).toBeNull();
  });
});

describe('the abort, reply and event envelopes', () => {
  it('reads an abort with exactly its keys', () => {
    expect(readBrowserAbortMessage({ type: BROWSER_ABORT_MESSAGE, id: 'b-3' })).toEqual({ id: 'b-3' });
    expect(readBrowserAbortMessage({ type: BROWSER_ABORT_MESSAGE, id: 'b-3', why: 'x' })).toBe('invalid');
    expect(readBrowserAbortMessage({ type: BROWSER_ABORT_MESSAGE, id: '' })).toBe('invalid');
    expect(readBrowserAbortMessage({ type: BROWSER_REPLY_MESSAGE, id: 'b-3' })).toBeNull();
  });

  it('passes a reply through unread beside a boolean admitted and the tab it ran on, with exactly its keys', () => {
    const reply = { anything: ['the service reads it'] };
    const m = (extra: Record<string, unknown>): Record<string, unknown> => ({
      type: BROWSER_REPLY_MESSAGE,
      id: 'b-1',
      ...extra,
    });
    expect(readBrowserReplyMessage(m({ reply, admitted: true, tab: 3 }))).toEqual({
      id: 'b-1',
      reply,
      admitted: true,
      tab: 3,
    });
    expect(readBrowserReplyMessage(m({ reply: null, admitted: false, tab: null }))).toEqual({
      id: 'b-1',
      reply: null,
      admitted: false,
      tab: null,
    });
    expect(readBrowserReplyMessage(m({ admitted: true, tab: null }))).toBe('invalid');
    expect(readBrowserReplyMessage(m({ reply, tab: null }))).toBe('invalid');
    for (const admitted of [null, 0, 1, 'true', undefined]) {
      expect(readBrowserReplyMessage(m({ reply, admitted, tab: null })), String(admitted)).toBe('invalid');
    }
    // R9 C-1: the tab is a whole number from 1, or null, and never left out.
    expect(readBrowserReplyMessage(m({ reply, admitted: true }))).toBe('invalid');
    for (const tab of [0, -1, 1.5, '2', Number.MAX_SAFE_INTEGER + 1, undefined]) {
      expect(readBrowserReplyMessage(m({ reply, admitted: true, tab })), String(tab)).toBe('invalid');
    }
    expect(readBrowserReplyMessage(m({ reply, admitted: true, tab: null, more: 1 }))).toBe('invalid');
    expect(readBrowserReplyMessage({ type: BROWSER_REPLY_MESSAGE, id: 'b 1', reply, admitted: true, tab: null })).toBe(
      'invalid',
    );
    expect(
      readBrowserReplyMessage({ type: BROWSER_CALL_MESSAGE, id: 'b-1', reply, admitted: true, tab: null }),
    ).toBeNull();
  });

  it('reads a state, stop or closed event with exactly its keys', () => {
    const events: AgentTabEvent[] = [
      { conv: 'c1', kind: 'state', state: 'driving', gen: 0 },
      { conv: 'c1', kind: 'state', state: 'user', gen: 3 },
      { conv: 'c1', kind: 'state', state: 'stopped', gen: 1 },
      { conv: 'c1', kind: 'state', state: 'idle', gen: Number.MAX_SAFE_INTEGER },
      { conv: 'c1', kind: 'stop', gen: 1, owners: ['t1'] },
      { conv: 'c'.repeat(128), kind: 'closed', gen: 2, owners: [] },
    ];
    for (const event of events) {
      expect(readBrowserEventMessage({ type: BROWSER_EVENT_MESSAGE, event })).toEqual({ event });
    }
    const bad: unknown[] = [
      { conv: 'c1', kind: 'state', state: 'asking', gen: 0 },
      { conv: 'c1', kind: 'state', gen: 0 },
      { conv: 'c1', kind: 'closed', state: 'idle', gen: 0, owners: [] },
      { conv: 'c1', kind: 'stop', state: 'stopped', gen: 0, owners: [] },
      { conv: '', kind: 'closed', gen: 0, owners: [] },
      { conv: 'c'.repeat(129), kind: 'closed', gen: 0, owners: [] },
      { conv: 'c1', kind: 'open', gen: 0 },
      { conv: 'c1', kind: 'state', state: 'idle' },
      { conv: 'c1', kind: 'stop' },
      { conv: 'c1', kind: 'closed' },
      { conv: 'c1', kind: 'stop', gen: -1, owners: [] },
      { conv: 'c1', kind: 'closed', gen: 0.5, owners: [] },
      { conv: 'c1', kind: 'state', state: 'idle', gen: '0' },
      { conv: 'c1', kind: 'state', state: 'idle', gen: Number.MAX_SAFE_INTEGER + 1 },
      null,
    ];
    for (const event of bad) {
      expect(readBrowserEventMessage({ type: BROWSER_EVENT_MESSAGE, event }), JSON.stringify(event)).toBe('invalid');
    }
    expect(readBrowserEventMessage({ type: BROWSER_EVENT_MESSAGE, event: events[0], x: 1 })).toBe('invalid');
    expect(readBrowserEventMessage({ type: 'mlx-pong', event: events[0] })).toBeNull();
  });

  it('R12 C-1: reads a stop or close event only with the owners it stopped, each an owner id, at most the cap, and an end op', () => {
    const many = Array.from({ length: wire.EVENT_OWNERS_MAX }, (_, i) => `t${String(i)}`);
    expect(limits.EVENT_OWNERS_MAX).toBe(wire.EVENT_OWNERS_MAX);
    const good: AgentTabEvent[] = [
      { conv: 'c1', kind: 'stop', gen: 1, owners: [] },
      { conv: 'c1', kind: 'stop', gen: 2, owners: ['run:r1', 'o'.repeat(128)] },
      { conv: 'c1', kind: 'stop', gen: 3, owners: many },
      { conv: 'c1', kind: 'closed', gen: 4, owners: ['run:r1'] },
      { conv: 'c1', kind: 'closed', gen: 5, owners: many },
    ];
    for (const event of good) {
      expect(readBrowserEventMessage({ type: BROWSER_EVENT_MESSAGE, event })).toEqual({ event });
    }
    const bad: unknown[] = [
      { conv: 'c1', kind: 'stop', gen: 1 },
      { conv: 'c1', kind: 'stop', gen: 1, owners: 'run:r1' },
      { conv: 'c1', kind: 'stop', gen: 1, owners: [''] },
      { conv: 'c1', kind: 'stop', gen: 1, owners: ['o'.repeat(129)] },
      { conv: 'c1', kind: 'stop', gen: 1, owners: [7] },
      { conv: 'c1', kind: 'stop', gen: 1, owners: [null] },
      { conv: 'c1', kind: 'stop', gen: 1, owners: [...many, 'one-more'] },
      { conv: 'c1', kind: 'stop', gen: 1, owners: { 0: 't1', length: 1 } },
      { conv: 'c1', kind: 'state', state: 'stopped', gen: 1, owners: [] },
      { conv: 'c1', kind: 'closed', gen: 1 },
      { conv: 'c1', kind: 'closed', gen: 1, owners: [''] },
      { conv: 'c1', kind: 'closed', gen: 1, owners: [...many, 'one-more'] },
    ];
    for (const event of bad) {
      expect(readBrowserEventMessage({ type: BROWSER_EVENT_MESSAGE, event }), JSON.stringify(event)).toBe('invalid');
    }
    expect(readAgentTabRequest(request({ kind: 'end' }))).toEqual(request({ kind: 'end' }));
    expect(readAgentTabRequest({ ...request({ kind: 'end' }), op: { kind: 'end', owner: 't' } })).toBeNull();
  });
});

describe("the Control Panel's calls", () => {
  const snapshot = request({ kind: 'snapshot' });
  const ok = { ok: true, page: null, walk: null, read: null, image: null };

  function panel() {
    const posted: unknown[] = [];
    let refuse = false;
    const browser = createPanelBrowser((message) => {
      if (refuse) throw new Error('channel closed');
      posted.push(message);
    });
    return {
      browser,
      posted,
      refuse: () => {
        refuse = true;
      },
    };
  }

  it('posts a call MAIN reads back as the same request, and ends it with the reply of its id', async () => {
    const p = panel();
    const pending = p.browser.control.call('b-1', snapshot);
    expect(p.posted).toEqual([{ type: BROWSER_CALL_MESSAGE, id: 'b-1', request: snapshot }]);
    expect(readBrowserCallMessage(p.posted[0])).toEqual({ id: 'b-1', request: snapshot });
    p.browser.reply('b-2', { ok: false }, true, null);
    p.browser.reply('b-1', ok, false, 2);
    p.browser.reply('b-1', { ok: false }, true, null);
    expect(await pending).toEqual({ reply: ok, admitted: false, tab: 2 });
  });

  it('waits the op budget plus five seconds, then tells MAIN to abort and resolves to no answer', async () => {
    vi.useFakeTimers();
    const p = panel();
    let open: unknown;
    void p.browser.control.call('b-1', request({ kind: 'open', url: 'https://example.com/' })).then((reply) => {
      open = reply;
    });
    let look: unknown;
    void p.browser.control.call('b-2', snapshot).then((reply) => {
      look = reply;
    });
    await vi.advanceTimersByTimeAsync(wire.OP_BUDGET_MS.look + wire.PANEL_WAIT_EXTRA_MS - 1);
    expect(look).toBeUndefined();
    await vi.advanceTimersByTimeAsync(1);
    // MAIN may have taken the owner of a call it got and never answered, or refused it: no answer either way.
    expect(look).toBeNull();
    expect(p.posted.at(-1)).toEqual({ type: BROWSER_ABORT_MESSAGE, id: 'b-2' });
    p.browser.reply('b-2', ok, false, null);
    expect(look).toBeNull();
    await vi.advanceTimersByTimeAsync(wire.OP_BUDGET_MS.open - wire.OP_BUDGET_MS.look - 1);
    expect(open).toBeUndefined();
    await vi.advanceTimersByTimeAsync(1);
    expect(open).toBeNull();
  });

  it('tells MAIN to abort only an open call, and keeps waiting for its answer', async () => {
    const p = panel();
    p.browser.control.abort('b-1');
    expect(p.posted).toEqual([]);
    const pending = p.browser.control.call('b-1', snapshot);
    p.browser.control.abort('b-1');
    expect(p.posted.at(-1)).toEqual({ type: BROWSER_ABORT_MESSAGE, id: 'b-1' });
    const stopped = { ok: false, code: 'stopped', reason: null, page: null, walk: null };
    p.browser.reply('b-1', stopped, true, null);
    expect(await pending).toEqual({ reply: stopped, admitted: true, tab: null });
  });

  it('resolves to no answer at once for a closed channel, a bad id or an id already open', async () => {
    const p = panel();
    const first = p.browser.control.call('b-1', snapshot);
    expect(await p.browser.control.call('b-1', snapshot)).toBeNull();
    expect(await p.browser.control.call('b 2', snapshot)).toBeNull();
    expect(p.posted).toHaveLength(1);
    p.refuse();
    expect(await p.browser.control.call('b-3', snapshot)).toBeNull();
    p.browser.reply('b-1', ok, true, 1);
    expect(await first).toEqual({ reply: ok, admitted: true, tab: 1 });
  });

  it('resolves every open call and every later one to no answer once it closes', async () => {
    const p = panel();
    const a = p.browser.control.call('b-1', snapshot);
    const b = p.browser.control.call('b-2', request({ kind: 'release' }));
    p.browser.close();
    expect(await a).toBeNull();
    expect(await b).toBeNull();
    expect(await p.browser.control.call('b-3', snapshot)).toBeNull();
    expect(p.posted).toHaveLength(2);
  });

  it('hands each event to every listener until it unsubscribes, past one that throws', () => {
    const p = panel();
    const heard: string[] = [];
    p.browser.control.onEvent(() => {
      throw new Error('one listener fails');
    });
    const stop = p.browser.control.onEvent((event) => heard.push(event.kind));
    p.browser.event({ conv: 'c1', kind: 'state', state: 'user', gen: 0 });
    stop();
    p.browser.event({ conv: 'c1', kind: 'closed', gen: 1, owners: [] });
    expect(heard).toEqual(['state']);
  });
});

describe("the Control Panel's calls under the host's service", () => {
  const page: AgentTabReply = {
    ok: true,
    page: {
      url: 'https://example.com/',
      title: 'Example',
      loading: false,
      newDocument: false,
      urlChanged: false,
      titleChanged: false,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    },
    walk: { doc: '0123456789abcdef', vw: 1000, vh: 800, modal: null, cut: false, sections: [], items: [] },
    read: null,
    image: null,
  };
  const SNAP: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };

  /** Socket I/O runs on real turns of the loop; only timeouts are fake. */
  async function until(done: () => boolean): Promise<void> {
    for (let i = 0; i < 10_000 && !done(); i += 1) await new Promise<void>((resolve) => setImmediate(resolve));
    if (!done()) throw new Error('never happened');
  }

  it("R16 H-1: a call the panel's own timer ended is no answer from MAIN: a Stop after it leaves the run browsing", async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    /** MAIN's generation for c1; it answers a call below it never (the answer is lost), any other with a page. */
    let mainGen = 0;
    const reached: AgentTabRequest[] = [];
    const browser = createPanelBrowser((message) => {
      const call = readBrowserCallMessage(message);
      if (call === null || call === 'invalid') return;
      reached.push(call.request);
      if (call.request.gen < mainGen) return;
      queueMicrotask(() => browser.reply(call.id, page, true, 1));
    });
    const service = new BrowserService({
      dir: join(mkdtempSync(join(tmpdir(), 'mlxbm-')), 'browser'),
      control: browser.control,
    });
    const told: string[] = [];
    service.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => undefined,
      holdCap: () => undefined,
      stopped: (_key, owner) => told.push(owner),
    });
    const stop = (gen: number, owners: string[]): void => {
      mainGen = gen;
      browser.event({ conv: 'c1', kind: 'state', state: 'stopped', gen });
      browser.event({ conv: 'c1', kind: 'stop', gen, owners });
    };
    try {
      await service.fresh();
      const key = service.issueKey('work')!;
      let ids = 0;
      const allow = (owner: string): string => {
        ids += 1;
        const toolCallId = `toolu_${ids}`;
        service.grant(key, {
          toolCallId,
          tool: SNAP.tool,
          sig: callSignature(SNAP),
          origin: null,
          tab: null,
          seen: null,
          owner,
        });
        return toolCallId;
      };
      const ask = async (toolCallId: string): Promise<string | null> => {
        const parsed = parseBrowserResultText(
          (await askBroker({ endpoint: service.endpoint, key }, SNAP, toolCallId)).text,
        );
        return parsed === null ? null : parsed.kind === 'error' ? parsed.code : parsed.kind;
      };

      expect(await ask(allow('t1'))).toBe('page');
      const early = allow('run:r1');
      stop(1, ['t1']);
      expect(told).toEqual(['t1']);
      // The run's call allowed before that Stop reaches MAIN, which refuses it; the refusal never reaches the panel.
      const late = ask(early);
      await until(() => reached.length === 2);
      await vi.advanceTimersByTimeAsync(wire.OP_BUDGET_MS.look + PANEL_WAIT_EXTRA_MS);
      expect(await late).toBe('browser-error');
      stop(2, []);
      // t1 drove the tab, so each Stop stops it again; the run MAIN never admitted is not stopped.
      expect(told).toEqual(['t1', 't1']);
      expect(await ask(allow('run:r1'))).toBe('page');
      expect(reached.map((r) => [r.owner, r.gen])).toEqual([
        ['t1', 0],
        ['run:r1', 0],
        ['run:r1', 2],
      ]);
    } finally {
      vi.useRealTimers();
      await service.close();
    }
  });
});

/**
 * The preload as a sandboxed renderer runs it: its types stripped, its one `electron` import replaced by a fake
 * `ipcRenderer`, and a fake `window` and `document`.
 */
function runPreload(ipcRenderer: unknown, win: unknown, doc: unknown): void {
  const source = readFileSync(fileURLToPath(new URL('../src/preload/index.cts', import.meta.url)), 'utf8');
  const code = stripTypeScriptTypes(source);
  const from = code.indexOf('import {');
  const tail = "from 'electron';";
  const to = code.indexOf(tail, from);
  if (from === -1 || to === -1) throw new Error('the preload no longer imports electron in one statement');
  const body = code.slice(0, from) + code.slice(to + tail.length);
  // oxlint-disable-next-line no-implied-eval -- runs our own preload source, as Electron does.
  new Function('ipcRenderer', 'window', 'document', body)(ipcRenderer, win, doc);
}

describe("the preload's agent tab hop", () => {
  const TICKET = 'a'.repeat(32);
  let posted: unknown[];
  let sent: unknown[][];
  let handlers: Map<string, (event: unknown, ...args: unknown[]) => void>;
  let pageMessage: (data: unknown) => void;

  beforeEach(() => {
    posted = [];
    sent = [];
    handlers = new Map();
    const listeners: Array<(event: { source: unknown; data: unknown }) => void> = [];
    const win = {
      addEventListener: (_type: string, listener: (event: { source: unknown; data: unknown }) => void) =>
        listeners.push(listener),
      postMessage: (data: unknown) => posted.push(data),
    };
    const ipcRenderer = {
      on: (channel: string, handler: (event: unknown, ...args: unknown[]) => void) => handlers.set(channel, handler),
      send: (...args: unknown[]) => sent.push(args),
    };
    runPreload(ipcRenderer, win, { readyState: 'complete', addEventListener: () => undefined });
    sent.length = 0;
    pageMessage = (data) => {
      for (const listener of listeners) listener({ source: win, data });
    };
  });

  const fromMain = (message: unknown): void => handlers.get('mlx:agent-tab')!({}, message);

  it('posts each of MAIN messages to the page as a copy with exactly its keys', () => {
    const messages = [
      { type: 'open', ticket: TICKET, conv: 'c1', mode: 'work' },
      { type: 'front', ticket: TICKET, conv: 'c1' },
      {
        type: 'state',
        ticket: TICKET,
        state: 'driving',
        action: { verb: 'click', target: 'Sign in' },
        busy: true,
        outcome: null,
      },
      { type: 'state', ticket: TICKET, state: 'idle', action: null, busy: false, outcome: null },
      ...(['done', 'refused', 'unconfirmed', 'failed'] as const).map((outcome) => ({
        type: 'state',
        ticket: TICKET,
        state: 'driving',
        action: { verb: 'click', target: 'Pay' },
        busy: false,
        outcome,
      })),
      { type: 'close', ticket: TICKET },
      {
        type: 'notice',
        ticket: TICKET,
        notice: 'blocked',
        url: `https://a.example/${'x'.repeat(2028)}`,
        exact: `https://a.example/${'x'.repeat(2028)}`,
      },
      { type: 'notice', ticket: TICKET, notice: 'blocked', url: `https://a.example/${'x'.repeat(2029)}…`, exact: null },
      { type: 'notice', ticket: TICKET, notice: 'crashed', url: null, exact: null },
      { type: 'focus', ticket: TICKET, id: 'f-3' },
      { type: 'key-done', ticket: TICKET, id: 'f-3' },
    ];
    for (const message of messages) fromMain(message);
    expect(posted).toEqual(messages.map((event) => ({ type: 'mlx:agent-tab', event })));
  });

  it('drops a message of another shape or out of range', () => {
    const bad: unknown[] = [
      { type: 'open', ticket: TICKET.toUpperCase(), conv: 'c1', mode: 'chat' },
      { type: 'open', ticket: TICKET.slice(1), conv: 'c1', mode: 'chat' },
      { type: 'open', ticket: TICKET, conv: 'c'.repeat(129), mode: 'chat' },
      { type: 'open', ticket: TICKET, conv: '', mode: 'chat' },
      { type: 'open', ticket: TICKET, conv: 'c1', mode: 'agent' },
      { type: 'front', ticket: TICKET, conv: 'c1', mode: 'chat' },
      { type: 'state', ticket: TICKET, state: 'asking', action: null, busy: false, outcome: null },
      { type: 'state', ticket: TICKET, state: 'idle', action: null, outcome: null },
      { type: 'state', ticket: TICKET, state: 'idle', action: null, busy: false },
      { type: 'state', ticket: TICKET, state: 'idle', action: null, busy: false, outcome: 'ok' },
      {
        type: 'state',
        ticket: TICKET,
        state: 'idle',
        action: { verb: 'eval', target: null },
        busy: false,
        outcome: null,
      },
      {
        type: 'state',
        ticket: TICKET,
        state: 'idle',
        action: { verb: 'click', target: '' },
        busy: false,
        outcome: null,
      },
      {
        type: 'state',
        ticket: TICKET,
        state: 'idle',
        action: { verb: 'click', target: 'x'.repeat(201) },
        busy: false,
        outcome: null,
      },
      { type: 'state', ticket: TICKET, state: 'idle', action: { verb: 'click' }, busy: false, outcome: null },
      { type: 'notice', ticket: TICKET, notice: 'blocked', url: 'file:///etc/hosts', exact: null },
      { type: 'notice', ticket: TICKET, notice: 'blocked', url: `https://a.example/${'x'.repeat(2031)}`, exact: null },
      { type: 'notice', ticket: TICKET, notice: 'opened', url: null, exact: null },
      { type: 'notice', ticket: TICKET, notice: 'blocked', url: 'https://a.example/' },
      { type: 'notice', ticket: TICKET, notice: 'blocked', url: 'https://a.example/…', exact: 'https://a.example/b' },
      { type: 'notice', ticket: TICKET, notice: 'blocked', url: null, exact: 'https://a.example/' },
      { type: 'focus', ticket: TICKET, id: '' },
      { type: 'focus', ticket: TICKET, id: 'f'.repeat(65) },
      { type: 'key-done', ticket: TICKET },
      { type: 'close', ticket: TICKET, conv: 'c1' },
      { type: 'eval', ticket: TICKET },
      'close',
      null,
    ];
    for (const message of bad) fromMain(message);
    expect(posted).toEqual([]);
  });

  it("sends the page's action and focus answers to MAIN, only with a ticket and fixed words", () => {
    pageMessage({ type: 'mlx:agent-tab-action', ticket: TICKET, action: 'take-over' });
    pageMessage({ type: 'mlx:agent-tab-action', ticket: TICKET, action: 'close' });
    pageMessage({ type: 'mlx:agent-tab-focus', ticket: TICKET, id: 'f-3', ok: true });
    pageMessage({ type: 'mlx:agent-tab-focus', ticket: TICKET, id: 'f-4', ok: false });
    pageMessage({ type: 'mlx:agent-tab-action', ticket: TICKET, action: 'open-outside' });
    pageMessage({ type: 'mlx:agent-tab-action', ticket: 'BOGUS', action: 'stop' });
    pageMessage({ type: 'mlx:agent-tab-focus', ticket: TICKET, id: 'f-5', ok: 'yes' });
    pageMessage({ type: 'mlx:agent-tab-focus', ticket: TICKET, id: '', ok: true });
    expect(sent).toEqual([
      ['mlx:agent-tab-action', TICKET, 'take-over'],
      ['mlx:agent-tab-action', TICKET, 'close'],
      ['mlx:agent-tab-focus', TICKET, 'f-3', true],
      ['mlx:agent-tab-focus', TICKET, 'f-4', false],
    ]);
  });
});

describe("R12 P-4: the agent bar says a step was done only when MAIN's state message says so", () => {
  const TICKET = 'a'.repeat(32);
  const pay = { verb: 'click', target: 'Pay' } as const;

  it("R12 P-4: Peek reads MAIN's outcome, and a refused, failed or unconfirmed click never reads as clicked", () => {
    const state = (busy: boolean, outcome: unknown) => ({
      type: 'state',
      ticket: TICKET,
      state: 'driving',
      action: pay,
      busy,
      outcome,
    });
    for (const outcome of [null, 'done', 'refused', 'unconfirmed', 'failed'])
      expect(readPeekMessage(state(false, outcome))).toEqual(state(false, outcome));
    expect(readPeekMessage(state(false, 'ok'))).toBeNull();
    const { outcome: _, ...old } = state(false, 'done');
    expect(readPeekMessage(old)).toBeNull();
    const click = (busy: boolean, outcome: Parameters<typeof captionForm>[1]): string =>
      fill(BROWSER.caption.click[captionForm(busy, outcome)], { name: 'Pay' });
    expect(click(true, null)).toBe('Clicking "Pay"');
    expect(click(false, 'done')).toBe('Clicked "Pay"');
    expect(click(false, 'refused')).toBe('Did not click "Pay"');
    expect(click(false, 'failed')).toBe('Did not click "Pay"');
    expect(click(false, null)).toBe('Did not click "Pay"');
    expect(click(false, 'unconfirmed')).toBe('May have clicked "Pay"');
    expect(fill(BROWSER.caption.type[captionForm(false, 'unconfirmed')], { name: 'Email' })).toBe(
      'May have typed in "Email"',
    );
  });
});
