/**
 * The host endpoint `mlx_browser` asks (`browser-host/broker.ts` inside `BrowserService`) over a real Unix socket in a
 * temp folder, with a fake MAIN: a call runs only for a live key and only with an unused grant for that exact call;
 * a grant has no timer, names its owner and origin, and goes at owner end or Stop; steps are counted per owner; a
 * call MAIN answers `user-control` waits for Hand back, Stop, its owner's end or 10 minutes; screenshots need a model
 * that takes images; an address must be in the ledger; calls of one key run one at a time; quit ends a call at once;
 * and the endpoint's folder, socket and path.
 */

import { spawn } from 'node:child_process';
import { existsSync, lstatSync, mkdtempSync } from 'node:fs';
import { connect, createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { AddressLedger } from '../src/chat/agent/address-ledger.js';
import {
  BOOKING_IDLE_MS,
  brokerEndpoint,
  callSignature,
  GRANTS_MAX,
  KEYS_IN_FLIGHT_MAX,
  parseAsk,
  QUEUE_DEPTH_MAX,
  SOCKET_PATH_MAX,
  STEPS_MAX,
} from '../src/chat/browser-host/broker.js';
import { ABORT_SETTLE_WAIT_MS, BrowserService } from '../src/chat/browser-host/service.js';
import type { BrowserCall } from '../src/chat/browser/args.js';
import { askBroker, reserveCall, runCall } from '../src/chat/browser/broker-client.js';
import {
  askLine,
  dropLine,
  REQUEST_MAX_BYTES,
  reserveLine,
  retireLine,
  TOOL_CALL_ID_MAX_CHARS,
  type BrokerReply,
} from '../src/chat/browser/broker-wire.js';
import {
  BROKER_WAIT_EXTRA_MS,
  OP_BUDGET_MS,
  TAKE_OVER_WAIT_MS,
  type AgentTabAnswer,
  type AgentTabEvent,
  type AgentTabReply,
  type AgentTabRequest,
  type BrowserControl,
  type PageFacts,
  type Walk,
  type WalkItem,
} from '../src/chat/browser/main-wire.js';
import {
  BROWSER_ERROR_REASONS,
  formatErrorText,
  parseBrowserResultText,
  TAB_CLOSED_REASON,
  TAB_REPLACED_REASON,
} from '../src/chat/browser/result-text.js';
import type { ListedMode } from '../src/chat/types.js';

function facts(over: Partial<PageFacts> = {}): PageFacts {
  return {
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
    ...over,
  };
}

const PAGE: AgentTabReply = {
  ok: true,
  page: facts(),
  walk: { doc: 'aaaaaaaaaaaaaaaa', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items: [] },
  read: null,
  image: null,
};

const USER_CONTROL: AgentTabReply = { ok: false, code: 'user-control', reason: null, page: null, walk: null };

class FakeControl implements BrowserControl {
  readonly calls: Array<{ id: string; request: AgentTabRequest }> = [];
  readonly aborted: string[] = [];
  private readonly listeners = new Set<(event: AgentTabEvent) => void>();
  answer: (request: AgentTabRequest) => AgentTabReply | Promise<AgentTabReply> = () => PAGE;
  /** MAIN's `admitted` for a call: whether it holds the call's owner as an owner of the tab. */
  admits: (request: AgentTabRequest) => boolean = () => true;
  /** The tab an op ran on. */
  tab = 1;

  async call(id: string, request: AgentTabRequest): Promise<AgentTabAnswer> {
    this.calls.push({ id, request });
    const reply = await this.answer(request);
    return { reply, admitted: this.admits(request), tab: this.tab };
  }

  abort(id: string): void {
    this.aborted.push(id);
  }

  onEvent(listener: (event: AgentTabEvent) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  emit(event: AgentTabEvent): void {
    for (const listener of this.listeners) listener(event);
  }

  /** Calls that are not release, end or close. */
  ops(): AgentTabRequest[] {
    return this.calls
      .map((c) => c.request)
      .filter((r) => r.op.kind !== 'release' && r.op.kind !== 'end' && r.op.kind !== 'close');
  }
}

/** Polls without timers, so it works under fake timers too. */
async function until(check: () => boolean): Promise<void> {
  for (let i = 0; i < 20_000; i++) {
    if (check()) return;
    await new Promise((resolve) => setImmediate(resolve));
  }
  throw new Error('until: timed out');
}

interface Setup {
  service: BrowserService;
  control: FakeControl;
  endpoint: string;
  key: string;
  images: Set<string>;
  holds: Array<{ owner: string; on: boolean }>;
  /** Each owner a Stop or close told the host it stopped. */
  told: Array<{ key: string; owner: string }>;
  /** Each conversation whose tab MAIN said it closed. */
  closedTabs: string[];
  ledger: Set<string>;
  sessions: Map<string, string>;
  issue(mode: ListedMode, conv?: string): string;
  /** Mints a grant for `call` under `id` (else a new tool call id) and returns that id; a click or type names tab 1. */
  allow(call: BrowserCall, owner?: string, origin?: string | null, key?: string, id?: string): string;
  /**
   * Asks `call` under `id`, as the agent's frame names it; with no `id`, under the oldest id {@link allow} gave this
   * call of this key that no ask used yet, else under a new id.
   */
  ask(call: BrowserCall, key?: string, id?: string): Promise<BrokerReply>;
}

const services: BrowserService[] = [];

afterEach(async () => {
  vi.useRealTimers();
  for (const service of services.splice(0)) await service.close();
});

async function setup(mode: ListedMode = 'chat'): Promise<Setup> {
  const control = new FakeControl();
  const dir = join(mkdtempSync(join(tmpdir(), 'mlxbb-')), 'browser');
  const service = new BrowserService({ dir, control });
  services.push(service);
  const sessions = new Map<string, string>();
  const images = new Set<string>();
  const holds: Array<{ owner: string; on: boolean }> = [];
  const told: Array<{ key: string; owner: string }> = [];
  const closedTabs: string[] = [];
  const ledger = new Set<string>();
  service.attach({
    session: (key) => {
      const conv = sessions.get(key);
      return conv === undefined ? null : { conv, images: images.has(key) };
    },
    allowsOpen: (_key, url) => ledger.has(url),
    ledgerAdd: () => {},
    holdCap: (_key, owner, on) => holds.push({ owner, on }),
    stopped: (key, owner) => told.push({ key, owner }),
    tabClosed: (conv) => closedTabs.push(conv),
  });
  await service.fresh();
  const endpoint = service.endpoint;
  const issue = (m: ListedMode, conv = 'c1'): string => {
    const key = service.issueKey(m)!;
    sessions.set(key, conv);
    return key;
  };
  const key = issue(mode);
  let calls = 0;
  const newId = (): string => {
    calls += 1;
    return `call_${String(calls)}`;
  };
  const allowed = new Map<string, Array<{ sig: string; id: string }>>();
  return {
    service,
    control,
    endpoint,
    key,
    images,
    holds,
    told,
    closedTabs,
    ledger,
    sessions,
    issue,
    allow: (call, owner = 't1', origin = 'https://example.com', k = key, id = newId()) => {
      const sig = callSignature(call);
      const tab = call.tool === 'browser_click' || call.tool === 'browser_type' ? 1 : null;
      service.grant(k, { toolCallId: id, tool: call.tool, sig, origin, tab, seen: null, owner });
      allowed.set(k, [...(allowed.get(k) ?? []), { sig, id }]);
      return id;
    },
    ask: (call, k = key, id) => {
      const list = allowed.get(k) ?? [];
      const sig = callSignature(call);
      const at = list.findIndex((e) => (id === undefined ? e.sig === sig : e.id === id));
      const use = id ?? (at === -1 ? newId() : list[at]!.id);
      if (at !== -1) list.splice(at, 1);
      return askBroker({ endpoint, key: k }, call, use);
    },
  };
}

function code(reply: BrokerReply): string | null {
  const parsed = parseBrowserResultText(reply.text);
  if (parsed === null) throw new Error(`unreadable: ${reply.text}`);
  return parsed.kind === 'error' ? parsed.code : parsed.kind;
}

function readReply(line: string): BrokerReply {
  return JSON.parse(line) as BrokerReply;
}

/** Writes raw bytes to the endpoint and resolves to what came back before the connection closed. */
function raw(endpoint: string, data: string): Promise<string> {
  return new Promise((resolve) => {
    let out = '';
    const socket = connect(endpoint, () => socket.write(data));
    socket.setEncoding('utf8').on('data', (d: string) => (out += d));
    socket.on('error', () => {});
    socket.on('close', () => resolve(out));
  });
}

const SNAP: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
const CLICK: BrowserCall = { tool: 'browser_click', ref: 'e5' };

describe('browser broker: keys and grants', () => {
  it('runs a call for a live key with a grant; refuses an unknown key, a revoked one and a call nobody allowed', async () => {
    const s = await setup();
    expect(code(await s.ask(SNAP))).toBe('consent-needed');
    expect(s.control.calls).toEqual([]);
    const snapId = s.allow(SNAP);
    expect(code(await s.ask(SNAP, s.key, snapId))).toBe('page');
    expect(s.control.ops()).toEqual([{ conv: 'c1', mode: 'chat', owner: 't1', gen: 0, op: { kind: 'snapshot' } }]);
    // Single use.
    expect(code(await s.ask(SNAP, s.key, snapId))).toBe('consent-needed');
    expect(code(await s.ask(SNAP, 'c'.repeat(64)))).toBe('off');
    const gone = s.issue('chat');
    s.allow(SNAP, 't1', null, gone);
    s.service.revokeKey(gone);
    expect(code(await s.ask(SNAP, gone))).toBe('off');
    const unbound = s.service.issueKey('chat')!;
    s.allow(SNAP, 't1', null, unbound);
    expect(code(await s.ask(SNAP, unbound))).toBe('off');
    const back = { tool: 'browser_back' as const, sig: 'x', origin: null, tab: null, seen: null, owner: 't1' };
    expect(s.service.grant('d'.repeat(64), { toolCallId: 'call_x', ...back })).toBe(false);
    expect(s.service.grant(s.key, { toolCallId: '', ...back })).toBe(false);
    expect(s.control.ops()).toHaveLength(1);
    expect(s.service.secretNeedles()).toContain(s.key);
    expect(s.service.secretNeedles()).not.toContain(gone);
  });

  it('answers off to a call under an unknown or a revoked key as soon as the host answers its booking, not after the booking wait', async () => {
    const s = await setup();
    const gone = s.issue('chat');
    s.allow(SNAP, 't1', null, gone);
    s.service.revokeKey(gone);
    // No timer fires: a booking that waits for its timer never ends.
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    for (const key of ['c'.repeat(64), gone]) {
      const replies: BrokerReply[] = [];
      void s.ask(SNAP, key).then((reply) => replies.push(reply));
      await until(() => replies.length === 1);
      expect(code(replies[0]!)).toBe('off');
    }
    expect(s.control.ops()).toEqual([]);
  });

  it('takes only exact lines of one canonical call, a tool call id and a booking id, and cuts off a request past its cap', async () => {
    const s = await setup();
    const callId = s.allow(CLICK);
    const id = 'b'.repeat(32);
    const bad = `${JSON.stringify({ text: formatErrorText('bad-request'), image: null })}\n`;
    const reserve = (request: unknown, over: Record<string, unknown> = {}): string =>
      `${JSON.stringify({ v: 1, key: s.key, reserve: id, toolCallId: callId, request, ...over })}\n`;
    const lines = [
      reserve({ tool: 'browser_click', ref: 'E5' }),
      reserve({ tool: 'mlx_browser__browser_click', ref: 'e5' }),
      reserve({ tool: 'browser_click', ref: 'e5', origin: 'x' }),
      reserve({ tool: 'browser_click' }),
      reserve(CLICK, { v: 2 }),
      reserve(CLICK, { owner: 't9' }),
      reserve(CLICK, { run: id }),
      reserve(CLICK, { reserve: 'B'.repeat(32) }),
      reserve(CLICK, { reserve: 'b'.repeat(31) }),
      reserve(CLICK, { key: s.key.toUpperCase() }),
      reserve(CLICK, { toolCallId: '' }),
      reserve(CLICK, { toolCallId: 7 }),
      reserve(CLICK, { toolCallId: 'x'.repeat(TOOL_CALL_ID_MAX_CHARS + 1) }),
      reserve({ tool: 'browser_open', url: 'example.com' }),
      `${JSON.stringify({ v: 1, key: s.key, reserve: id, request: CLICK })}\n`,
      `${JSON.stringify({ v: 1, key: s.key, request: CLICK })}\n`,
      `${JSON.stringify({ v: 1, key: s.key, retire: CLICK })}\n`,
      `${JSON.stringify({ v: 1, key: s.key, run: id, drop: id })}\n`,
      `${JSON.stringify({ v: 1, key: s.key, run: 'x' })}\n`,
      'not json\n',
    ];
    for (const line of lines) expect(await raw(s.endpoint, line)).toBe(bad);
    expect(parseAsk(reserveLine(s.key, id, callId, CLICK))).toEqual({
      key: s.key,
      reserve: id,
      toolCallId: callId,
      call: CLICK,
    });
    expect(parseAsk(askLine(s.key, id))).toEqual({ key: s.key, run: id });
    expect(parseAsk(dropLine(s.key, id))).toEqual({ key: s.key, drop: id });
    const big = `{"v":1,"key":"${s.key}","reserve":"${id}","toolCallId":"${callId}","request":{"tool":"browser_open","url":"https://e.com/${'x'.repeat(REQUEST_MAX_BYTES)}"}}\n`;
    expect(await raw(s.endpoint, big)).toBe('');
    // None of those used the grant; a run with no booking has none.
    expect(code(await raw(s.endpoint, askLine(s.key, id)).then(readReply))).toBe('consent-needed');
    expect(code(await s.ask(CLICK))).toBe('page');
  });

  it('a booking binds its grant when it arrives; a drop ends it, and a drop of a booking that is gone changes nothing', async () => {
    const s = await setup();
    const target = { endpoint: s.endpoint, key: s.key };
    const [one, two, three] = ['1'.repeat(32), '2'.repeat(32), '3'.repeat(32)];
    const first = s.allow(SNAP, 't1');
    const second = s.allow(SNAP, 't2');
    expect(await raw(s.endpoint, reserveLine(s.key, one, first, SNAP))).toBe('');
    await reserveCall(target, two, second, SNAP);
    // A grant goes to the first frame that names its id: a third frame naming it again has none.
    await reserveCall(target, three, first, SNAP);
    expect(await raw(s.endpoint, dropLine(s.key, one))).toBe('');
    expect(await raw(s.endpoint, dropLine(s.key, one))).toBe('');
    expect(code(await raw(s.endpoint, askLine(s.key, one)).then(readReply))).toBe('consent-needed');
    expect(code(await raw(s.endpoint, askLine(s.key, three)).then(readReply))).toBe('consent-needed');
    expect(code(await raw(s.endpoint, askLine(s.key, two)).then(readReply))).toBe('page');
    expect(s.control.ops().map((r) => r.owner)).toEqual(['t2']);
  });

  it('R14 H-1: a retire spends the grant of its tool call id and books nothing, so a Stop counts no one', async () => {
    const s = await setup('work');
    const target = { endpoint: s.endpoint, key: s.key };
    const id = '4'.repeat(32);
    const callId = s.allow(SNAP, 'run:r1');
    expect(parseAsk(retireLine(s.key, callId))).toEqual({ key: s.key, retire: callId });
    expect(await raw(s.endpoint, retireLine(s.key, callId))).toBe('');
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    expect(s.told).toEqual([]);
    await reserveCall(target, id, callId, SNAP);
    expect(code(await raw(s.endpoint, askLine(s.key, id)).then(readReply))).toBe('consent-needed');
    expect(s.control.ops()).toEqual([]);
  });

  it('keeps a grant with no timer, drops the oldest past 64, binds by tool call id and the exact call, carries origin and owner', async () => {
    const s = await setup('work');
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
    s.allow(SNAP);
    vi.advanceTimersByTime(70_000);
    vi.useRealTimers();
    expect(code(await s.ask(SNAP))).toBe('page');

    const snaps = Array.from({ length: GRANTS_MAX + 1 }, (_, i): BrowserCall => ({
      tool: 'browser_snapshot',
      offset: i,
      find: null,
    }));
    for (const call of snaps) s.allow(call);
    expect(code(await s.ask(snaps[0]!))).toBe('consent-needed');
    expect(code(await s.ask(snaps[1]!))).toBe('page');
    expect(code(await s.ask(snaps[GRANTS_MAX]!))).toBe('page');

    const clickId = s.allow(CLICK, 'run:r1', 'https://a.example');
    // A frame naming no grant's id takes none, though a grant for its exact call waits.
    expect(code(await s.ask(CLICK, s.key, 'call_other'))).toBe('consent-needed');
    expect(code(await s.ask(CLICK, s.key, clickId))).toBe('page');
    expect(s.control.ops().at(-1)).toEqual({
      conv: 'c1',
      mode: 'work',
      owner: 'run:r1',
      gen: 0,
      op: { kind: 'click', ref: 5, origin: 'https://a.example', tab: 1, seen: null },
    });
    // A frame naming a grant's id with another call runs nothing, and the grant is spent.
    const typed = s.allow(CLICK);
    expect(code(await s.ask({ tool: 'browser_click', ref: 'e6' }, s.key, typed))).toBe('consent-needed');
    expect(code(await s.ask(CLICK, s.key, typed))).toBe('consent-needed');
    const typing = s.allow(CLICK);
    expect(code(await s.ask({ tool: 'browser_type', ref: 'e5', text: 'x', press: null }, s.key, typing))).toBe(
      'consent-needed',
    );
    // Each frame takes the grant of its own request, in any order, and that grant names the owner.
    const one = s.allow(CLICK, 't1', 'https://one.example');
    const two = s.allow(CLICK, 'w1', 'https://two.example');
    await s.ask(CLICK, s.key, two);
    await s.ask(CLICK, s.key, one);
    expect(
      s.control
        .ops()
        .slice(-2)
        .map((r) => [r.owner, r.op.kind === 'click' && r.op.origin]),
    ).toEqual([
      ['w1', 'https://two.example'],
      ['t1', 'https://one.example'],
    ]);
    // A second allow under one id while the first is unused: a frame could not tell them apart, so neither runs.
    s.allow(SNAP, 't1', null, s.key, 'call_twice');
    const twice = {
      toolCallId: 'call_twice',
      tool: SNAP.tool,
      sig: callSignature(SNAP),
      origin: null,
      tab: null,
      seen: null,
    };
    expect(s.service.grant(s.key, { ...twice, owner: 'run:r1', helper: true })).toBe(false);
    const ran = s.control.ops().length;
    expect(code(await s.ask(SNAP, s.key, 'call_twice'))).toBe('consent-needed');
    expect(s.control.ops()).toHaveLength(ran);
  });

  it('owner end revokes its grants and ends it at MAIN; Stop makes its grants answer stopped', async () => {
    const s = await setup();
    s.allow(SNAP);
    expect(code(await s.ask(SNAP))).toBe('page');
    s.allow(SNAP);
    s.service.ownerEnded(s.key, 't1');
    await until(() => s.control.calls.some((c) => c.request.op.kind === 'end'));
    expect(s.control.calls.at(-1)!.request).toEqual({
      conv: 'c1',
      mode: 'chat',
      owner: 't1',
      gen: 0,
      op: { kind: 'end' },
    });
    expect(code(await s.ask(SNAP))).toBe('consent-needed');
    // An owner that never used the tab has nothing to end at MAIN.
    const before = s.control.calls.length;
    s.service.ownerEnded(s.key, 'never');
    s.service.ownerEnded(null, 't1');
    expect(s.control.calls.length).toBe(before);

    s.allow(SNAP, 't2');
    expect(code(await s.ask(SNAP))).toBe('page');
    s.allow(CLICK, 't2');
    s.allow(SNAP, 't3');
    s.control.emit({ conv: 'c1', kind: 'state', state: 'stopped', gen: 1 });
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    const ran = s.control.ops().length;
    expect(code(await s.ask(CLICK))).toBe('stopped');
    expect(s.control.ops().length).toBe(ran);
    // t3 never used the tab, so Stop did not stop it; its grant came before the Stop, so MAIN gets the old generation.
    expect(code(await s.ask(SNAP))).toBe('page');
    expect(s.control.ops().at(-1)).toMatchObject({ owner: 't3', gen: 0 });
    s.allow(SNAP, 't3');
    expect(code(await s.ask(SNAP))).toBe('page');
    expect(s.control.ops().at(-1)).toMatchObject({ owner: 't3', gen: 1 });
  });

  it('Stop keeps each owner it hit stopped until that owner ends: one in flight at MAIN, one waiting here, later grants too', async () => {
    const s = await setup();
    const STOPPED: AgentTabReply = { ok: false, code: 'stopped', reason: null, page: null, walk: null };
    let answer!: (reply: AgentTabReply) => void;
    s.control.answer = () =>
      new Promise((resolve) => {
        answer = resolve;
      });
    s.allow(SNAP, 't2');
    const inFlight = s.ask(SNAP);
    await until(() => s.control.ops().length === 1);
    s.allow(CLICK, 't3');
    const waiting = s.ask(CLICK);
    await new Promise((resolve) => setTimeout(resolve, 50));
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    answer(STOPPED);
    s.control.answer = () => PAGE;
    expect(code(await inFlight)).toBe('stopped');
    expect(code(await waiting)).toBe('stopped');
    s.allow(SNAP, 't2');
    expect(code(await s.ask(SNAP))).toBe('stopped');
    s.allow(CLICK, 't3');
    expect(code(await s.ask(CLICK))).toBe('stopped');
    expect(s.control.ops()).toHaveLength(1);
    // The owner's end drops its stop.
    s.service.ownerEnded(s.key, 't2');
    s.allow(SNAP, 't2');
    expect(code(await s.ask(SNAP))).toBe('page');
  });

  it('R11 H-1: a request to end an owner ends its calls in flight, waiting and booked, and keeps its grants, steps and stop until it ends; MAIN keeps it', async () => {
    const s = await setup();
    for (let i = 2; i < STEPS_MAX.chat; i++) {
      s.allow(SNAP, 'run:r1');
      expect(code(await s.ask(SNAP))).toBe('page');
    }
    let answer!: (reply: AgentTabReply) => void;
    s.control.answer = () =>
      new Promise((resolve) => {
        answer = resolve;
      });
    s.allow(SNAP, 'run:r1');
    const inFlight = s.ask(SNAP);
    await until(() => s.control.ops().length === STEPS_MAX.chat - 1);
    s.allow(SNAP, 'run:r1');
    const waiting = s.ask(SNAP);
    const booked = s.allow(CLICK, 'run:r1');
    await reserveCall({ endpoint: s.endpoint, key: s.key }, 'e'.repeat(32), booked, CLICK);
    const unused = s.allow(SNAP, 'run:r1');
    await new Promise((resolve) => setTimeout(resolve, 50));
    s.service.cancelCalls(s.key, 'run:r1');
    expect(code(await inFlight)).toBe('stopped');
    expect(code(await waiting)).toBe('stopped');
    answer(PAGE);
    s.control.answer = () => PAGE;
    expect(code(await runCall({ endpoint: s.endpoint, key: s.key }, 'e'.repeat(32)))).toBe('consent-needed');
    expect(s.control.calls.some((c) => c.request.op.kind === 'release')).toBe(false);
    // The grant stays, and so does the step count: the owner's next call is past its limit.
    expect(code(await s.ask(SNAP, s.key, unused))).toBe('step-limit');

    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    s.service.cancelCalls(s.key, 'run:r1');
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('stopped');
    s.service.ownerEnded(s.key, 'run:r1');
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('page');
  });

  it('cancelCalls with { dropGrants: true, pause: true } drops pre-Stop grants and blocks reservation until ownerResumes, keeping stale grants dead after resume', async () => {
    const s = await setup('work');
    const target = { endpoint: s.endpoint, key: s.key };
    const preStop = s.allow(SNAP, 'helper:h1');
    s.service.cancelCalls(s.key, 'helper:h1', { dropGrants: true, pause: true });

    // Pre-Stop unused grant cannot reserve or run while stopping (never reaches MAIN).
    await reserveCall(target, '1'.repeat(32), preStop, SNAP);
    expect(code(await runCall(target, '1'.repeat(32)))).toBe('consent-needed');
    expect(s.control.ops()).toHaveLength(0);

    // Even a grant minted while paused cannot run (booked paused -> stopped).
    const whilePaused = s.allow(SNAP, 'helper:h1');
    await reserveCall(target, '2'.repeat(32), whilePaused, SNAP);
    expect(code(await runCall(target, '2'.repeat(32)))).toBe('stopped');
    expect(s.control.ops()).toHaveLength(0);

    // After ownerResumes (e.g. _x.ai/subagent/cancel failed), pre-Stop grant is still dead, while a fresh grant runs.
    s.service.ownerResumes(s.key, 'helper:h1');
    await reserveCall(target, '3'.repeat(32), preStop, SNAP);
    expect(code(await runCall(target, '3'.repeat(32)))).toBe('consent-needed');
    expect(s.control.ops()).toHaveLength(0);

    const fresh = s.allow(SNAP, 'helper:h1');
    expect(code(await s.ask(SNAP, s.key, fresh))).toBe('page');
    expect(s.control.ops()).toHaveLength(1);
  });

  it('R12 C-1: a run whose pause the host heard before the Stop event that names it stays stopped once it resumes; its real end clears it', async () => {
    const s = await setup('work');
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('page');
    s.service.ownerWaits(s.key, 'run:r1');
    await until(() => s.control.calls.some((c) => c.request.op.kind === 'release'));
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: ['run:r1'] });
    expect(s.told).toEqual([{ key: s.key, owner: 'run:r1' }]);
    const ran = s.control.ops().length;
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('stopped');
    expect(s.control.ops()).toHaveLength(ran);
    s.service.ownerEnded(s.key, 'run:r1');
    await until(() => s.control.calls.some((c) => c.request.op.kind === 'end'));
    expect(s.control.calls.at(-1)!.request).toEqual({
      conv: 'c1',
      mode: 'work',
      owner: 'run:r1',
      gen: 1,
      op: { kind: 'end' },
    });
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('page');
  });

  it('R12 H-2: a reservation a paused run makes with a grant from before the pause binds nothing: it never reaches MAIN', async () => {
    const s = await setup('work');
    const target = { endpoint: s.endpoint, key: s.key };
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('page');
    const now = s.allow(CLICK, 'run:r1');
    const later = s.allow(SNAP, 'run:r1');
    s.service.ownerWaits(s.key, 'run:r1');
    await until(() => s.control.calls.some((c) => c.request.op.kind === 'release'));
    const ran = s.control.calls.length;
    expect(code(await s.ask(CLICK, s.key, now))).toBe('stopped');
    await reserveCall(target, 'f'.repeat(32), later, SNAP);
    await reserveCall(target, 'a'.repeat(32), s.allow(SNAP, 'run:r1'), SNAP);
    s.service.ownerResumes(s.key, 'run:r1');
    expect(code(await runCall(target, 'f'.repeat(32)))).toBe('stopped');
    expect(code(await runCall(target, 'a'.repeat(32)))).toBe('stopped');
    expect(s.control.calls).toHaveLength(ran);
    // Its run active again, a fresh call runs; a request to end it (a Stop of the run) does not end the pause.
    const fresh = (): string => s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP, s.key, fresh()))).toBe('page');
    s.service.ownerWaits(s.key, 'run:r1');
    s.service.cancelCalls(s.key, 'run:r1');
    expect(code(await s.ask(SNAP, s.key, fresh()))).toBe('stopped');
    // A stop stays through the run's resume.
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: ['run:r1'] });
    s.service.ownerResumes(s.key, 'run:r1');
    expect(code(await s.ask(SNAP, s.key, fresh()))).toBe('stopped');
    s.service.ownerEnded(s.key, 'run:r1');
    expect(code(await s.ask(SNAP, s.key, fresh()))).toBe('page');
  });

  it('R12 H-2 reason: a call a paused run booked says the run is paused, not only that the user stopped the browser', async () => {
    const s = await setup('work');
    const target = { endpoint: s.endpoint, key: s.key };
    const reason = (reply: BrokerReply): string | null => {
      const parsed = parseBrowserResultText(reply.text);
      return parsed?.kind === 'error' && parsed.code === 'stopped' ? parsed.reason : 'not stopped';
    };
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('page');
    const later = s.allow(SNAP, 'run:r1');
    s.service.ownerWaits(s.key, 'run:r1');
    expect(reason(await s.ask(SNAP, s.key, s.allow(SNAP, 'run:r1')))).toBe('the run is paused');
    await reserveCall(target, 'f'.repeat(32), later, SNAP);
    s.service.ownerResumes(s.key, 'run:r1');
    expect(reason(await runCall(target, 'f'.repeat(32)))).toBe('the run is paused');
    // A browser-bar stop says nothing about a pause.
    s.service.ownerWaits(s.key, 'run:r1');
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: ['run:r1'] });
    expect(reason(await s.ask(SNAP, s.key, s.allow(SNAP, 'run:r1')))).toBeNull();
  });

  it('R13 H-1: a booking a paused run made is no work a Stop or close of another owner ends: the run is not stopped, and once it resumes a fresh call reaches MAIN', async () => {
    for (const end of ['stop', 'closed', 'closeTab'] as const) {
      const s = await setup('work');
      const target = { endpoint: s.endpoint, key: s.key };
      const reason = (reply: BrokerReply): string | null => {
        const parsed = parseBrowserResultText(reply.text);
        return parsed?.kind === 'error' && parsed.code === 'stopped' ? parsed.reason : 'not stopped';
      };
      const later = s.allow(SNAP, 'run:r1');
      s.service.ownerWaits(s.key, 'run:r1');
      await reserveCall(target, 'f'.repeat(32), later, SNAP);
      expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 't1')))).toBe('page');
      if (end === 'closeTab') void s.service.closeTab('c1');
      else s.control.emit({ conv: 'c1', kind: end, gen: 1, owners: ['t1'] });
      expect(s.told).toEqual([{ key: s.key, owner: 't1' }]);
      expect(reason(await runCall(target, 'f'.repeat(32)))).toBe('the run is paused');
      s.service.ownerResumes(s.key, 'run:r1');
      const ran = s.control.ops().length;
      expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 'run:r1')))).toBe('page');
      expect(
        s.control
          .ops()
          .slice(ran)
          .map((r) => r.owner),
      ).toEqual(['run:r1']);
    }
  });

  it('R14 sweep H1: a booking allowed before an earlier Stop is no work a later Stop or close ends: its owner is not stopped, and a fresh call of it reaches MAIN', async () => {
    for (const end of ['stop', 'closed', 'closeTab'] as const) {
      const s = await setup('work');
      const target = { endpoint: s.endpoint, key: s.key };
      await reserveCall(target, 'a'.repeat(32), s.allow(SNAP, 't1'), SNAP);
      const early = s.allow(SNAP, 'run:r1');
      // As MAIN sends them: the raised generation's state event, then the stop.
      s.control.emit({ conv: 'c1', kind: 'state', state: 'stopped', gen: 1 });
      s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
      expect(s.told).toEqual([{ key: s.key, owner: 't1' }]);
      s.told.length = 0;
      // Booked after that Stop with the generation of its allow: MAIN refuses it.
      await reserveCall(target, 'e'.repeat(32), early, SNAP);
      if (end === 'closeTab') void s.service.closeTab('c1');
      else {
        s.control.emit({ conv: 'c1', kind: 'state', state: 'stopped', gen: 2 });
        s.control.emit({ conv: 'c1', kind: end, gen: 2, owners: [] });
      }
      expect(s.told).toEqual([]);
      const ran = s.control.ops().length;
      expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 'run:r1')))).toBe('page');
      expect(
        s.control
          .ops()
          .slice(ran)
          .map((r) => r.owner),
      ).toEqual(['run:r1']);
    }
  });

  it('R14 sweep H1: a call allowed before an earlier Stop, queued here or on its way to MAIN, is no work a later Stop ends', async () => {
    for (const where of ['queued', 'sending'] as const) {
      const s = await setup('work');
      const early = s.allow(SNAP, 'run:r1');
      s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
      let release = (): void => {};
      const gate = new Promise<AgentTabReply>((resolve) => (release = () => resolve(PAGE)));
      const holder = where === 'queued' ? 't1' : 'run:r1';
      s.control.answer = (request) => (request.owner === holder ? gate : PAGE);
      s.control.admits = (request) => request.gen >= 1;
      const first = where === 'queued' ? s.ask(SNAP, s.key, s.allow(SNAP, 't1')) : null;
      if (first !== null) await until(() => s.control.ops().length === 1);
      const target = { endpoint: s.endpoint, key: s.key };
      await reserveCall(target, 'd'.repeat(32), early, SNAP);
      // The host reads a run's session right before it queues the call.
      let asked = 0;
      const get = s.sessions.get.bind(s.sessions);
      s.sessions.get = (key: string) => {
        asked += 1;
        return get(key);
      };
      const dead = runCall(target, 'd'.repeat(32));
      await until(() => asked === 1);
      if (where === 'sending') await until(() => s.control.ops().length === 1);
      s.control.emit({ conv: 'c1', kind: 'stop', gen: 2, owners: [] });
      expect(s.told.map((t) => t.owner)).toEqual(where === 'queued' ? ['t1'] : []);
      release();
      await dead;
      if (first !== null) await first;
      const ran = s.control.ops().length;
      expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 'run:r1')))).toBe('page');
      expect(
        s.control
          .ops()
          .slice(ran)
          .map((r) => r.owner),
      ).toEqual(['run:r1']);
    }
  });

  it('R15 H-2: a call allowed before an earlier Stop that MAIN never answered (its client left, or the answer was lost) is no work a later Stop ends', async () => {
    for (const end of ['aborted', 'lost'] as const) {
      const s = await setup('work');
      const target = { endpoint: s.endpoint, key: s.key };
      const early = s.allow(SNAP, 'run:r1');
      s.control.emit({ conv: 'c1', kind: 'state', state: 'stopped', gen: 1 });
      s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
      // MAIN refuses the old generation before it admits anyone; its answer never reaches the host.
      const never = new Promise<AgentTabReply>(() => {});
      s.control.answer = (request) =>
        request.gen >= 1 ? PAGE : end === 'aborted' ? never : Promise.reject(new Error('port closed'));
      s.control.admits = (request) => request.gen >= 1;
      await reserveCall(target, 'd'.repeat(32), early, SNAP);
      const client = new AbortController();
      const dead = runCall(target, 'd'.repeat(32), client.signal);
      await until(() => s.control.ops().length === 1);
      if (end === 'aborted') {
        client.abort();
        await until(() => s.control.aborted.length === 1);
      }
      await dead;
      s.control.emit({ conv: 'c1', kind: 'state', state: 'stopped', gen: 2 });
      s.control.emit({ conv: 'c1', kind: 'stop', gen: 2, owners: [] });
      expect(s.told).toEqual([]);
      const ran = s.control.ops().length;
      expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 'run:r1')))).toBe('page');
      expect(
        s.control
          .ops()
          .slice(ran)
          .map((r) => [r.owner, r.gen]),
      ).toEqual([['run:r1', 2]]);
    }
  });

  it("R17 H-2: MAIN's reply to a call that ended here first (cancel, client gone, the host's timer) still settles the call: a refusal leaves the run eligible at a later Stop, an admission does not", async () => {
    for (const end of ['cancel', 'gone', 'lost'] as const) {
      for (const admitted of [false, true]) {
        const s = await setup('work');
        const target = { endpoint: s.endpoint, key: s.key };
        let answer!: (reply: AgentTabReply) => void;
        s.control.answer = (request) =>
          request.gen >= 1
            ? PAGE
            : new Promise((resolve) => {
                answer = resolve;
              });
        s.control.admits = (request) => request.gen >= 1 || admitted;
        const id = 'd'.repeat(32);
        await reserveCall(target, id, s.allow(SNAP, 'run:r1'), SNAP);
        if (end === 'lost') vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
        const client = new AbortController();
        const asking = runCall(target, id, client.signal);
        await until(() => s.control.ops().length === 1);
        if (end === 'cancel') s.service.cancelCalls(s.key, 'run:r1');
        else if (end === 'gone') client.abort();
        else await vi.advanceTimersByTimeAsync(OP_BUDGET_MS.look + BROKER_WAIT_EXTRA_MS);
        vi.useRealTimers();
        await until(() => s.control.aborted.length === 1);
        expect(code(await asking)).toBe(end === 'cancel' ? 'stopped' : 'browser-error');
        // MAIN dropped the call from its tab queue and answers it now.
        answer({ ok: false, code: 'stopped', reason: null, page: null, walk: null });
        await new Promise((resolve) => setImmediate(resolve));
        s.control.emit({ conv: 'c1', kind: 'state', state: 'stopped', gen: 1 });
        s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
        const label = `${end}, admitted ${String(admitted)}`;
        expect(s.told, label).toEqual(admitted ? [{ key: s.key, owner: 'run:r1' }] : []);
        const ran = s.control.ops().length;
        expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 'run:r1'))), label).toBe(admitted ? 'stopped' : 'page');
        expect(s.control.ops().length - ran, label).toBe(admitted ? 0 : 1);
        await s.service.close();
      }
    }
  });

  it('R12 C-1 sweep: a run whose pause the host heard before the close event that names it stays stopped, saying the tab was closed', async () => {
    const s = await setup('work');
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('page');
    s.service.ownerWaits(s.key, 'run:r1');
    s.control.emit({ conv: 'c1', kind: 'closed', gen: 1, owners: ['run:r1'] });
    expect(s.told).toEqual([{ key: s.key, owner: 'run:r1' }]);
    const ran = s.control.ops().length;
    s.allow(SNAP, 'run:r1');
    const reply = await s.ask(SNAP);
    expect(reply.text).toBe(formatErrorText('stopped', 'the tab was closed'));
    expect(s.control.ops()).toHaveLength(ran);
  });

  it("R12 C-1: the key's end ends at MAIN each owner of the key, one that waits included, so MAIN drops their stops", async () => {
    const s = await setup('work');
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('page');
    s.allow(SNAP, 't1');
    expect(code(await s.ask(SNAP))).toBe('page');
    s.service.ownerWaits(s.key, 'run:r1');
    s.service.revokeKey(s.key);
    await until(() => s.control.calls.filter((c) => c.request.op.kind === 'end').length === 2);
    expect(
      s.control.calls
        .filter((c) => c.request.op.kind !== 'snapshot')
        .map((c) => `${c.request.op.kind} ${c.request.owner}`),
    ).toEqual(['release run:r1', 'end run:r1', 'end t1']);
  });

  it('H-1: Stop and close tell the host each owner of the conversation they stopped: one that drove the tab, one booked', async () => {
    const s = await setup();
    s.allow(SNAP, 't1');
    expect(code(await s.ask(SNAP))).toBe('page');
    const booked = s.allow(SNAP, 't2');
    await reserveCall({ endpoint: s.endpoint, key: s.key }, 'd'.repeat(32), booked, SNAP);
    const other = s.issue('chat', 'c2');
    s.allow(SNAP, 't9', 'https://example.com', other);
    expect(code(await s.ask(SNAP, other))).toBe('page');
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    expect(s.told).toEqual([
      { key: s.key, owner: 't1' },
      { key: s.key, owner: 't2' },
    ]);
    s.told.length = 0;
    s.control.emit({ conv: 'c2', kind: 'closed', gen: 1, owners: [] });
    expect(s.told).toEqual([{ key: other, owner: 't9' }]);
    s.told.length = 0;
    // t2's booking was allowed before the Stop, which ended it: the close counts only work allowed since.
    const since = s.allow(SNAP, 't3');
    await reserveCall({ endpoint: s.endpoint, key: s.key }, 'e'.repeat(32), since, SNAP);
    void s.service.closeTab('c1');
    expect(s.told).toEqual([
      { key: s.key, owner: 't1' },
      { key: s.key, owner: 't3' },
    ]);
  });

  it('R7 H-2: Stop and close leave an owner MAIN never admitted: its call got no-tab before another owner opened the tab', async () => {
    const s = await setup('work');
    const NO_TAB: AgentTabReply = { ok: false, code: 'no-tab', reason: null, page: null, walk: null };
    s.control.answer = (request) => (request.owner === 't1' ? NO_TAB : PAGE);
    s.control.admits = (request) => request.owner !== 't1';
    s.allow(SNAP, 't1');
    expect(code(await s.ask(SNAP))).toBe('no-tab');
    s.allow(SNAP, 'run:r1');
    expect(code(await s.ask(SNAP))).toBe('page');
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    expect(s.told).toEqual([{ key: s.key, owner: 'run:r1' }]);
    s.told.length = 0;
    void s.service.closeTab('c1');
    expect(s.told).toEqual([{ key: s.key, owner: 'run:r1' }]);
    s.control.answer = () => PAGE;
    s.allow(SNAP, 't1');
    expect(code(await s.ask(SNAP))).toBe('page');
  });

  it('R8 C-1: a blocked open MAIN refused before it admitted the owner is no tab use: Stop and close leave that owner alone', async () => {
    const s = await setup('work');
    const private10: BrowserCall = { tool: 'browser_open', url: 'https://10.0.0.5/admin' };
    s.ledger.add('https://10.0.0.5/admin');
    const BLOCKED: AgentTabReply = { ok: false, code: 'blocked', reason: 'a private address', page: null, walk: null };
    s.control.answer = (request) => (request.owner === 'run:h1' ? BLOCKED : PAGE);
    s.control.admits = (request) => request.owner !== 'run:h1';
    s.allow(private10, 'run:h1');
    expect(code(await s.ask(private10))).toBe('blocked');
    s.allow(SNAP, 't1');
    expect(code(await s.ask(SNAP))).toBe('page');
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    expect(s.told).toEqual([{ key: s.key, owner: 't1' }]);
    s.told.length = 0;
    void s.service.closeTab('c1');
    expect(s.told).toEqual([{ key: s.key, owner: 't1' }]);
    s.control.answer = () => PAGE;
    s.allow(SNAP, 'run:h1');
    expect(code(await s.ask(SNAP))).toBe('page');
  });

  it("R8 C-1: tab use is only MAIN's admitted: a refusal it admitted counts whatever its code, one it did not admit does not", async () => {
    const s = await setup('work');
    const refused = (c: 'blocked' | 'no-tab' | 'no-window' | 'stopped'): AgentTabReply => ({
      ok: false,
      code: c,
      reason: null,
      page: null,
      walk: null,
    });
    const said: Record<string, AgentTabAnswer> = {
      'run:a': { reply: refused('blocked'), admitted: true, tab: null },
      'run:b': { reply: refused('no-tab'), admitted: false, tab: null },
      'run:c': { reply: refused('no-window'), admitted: false, tab: null },
      'run:d': { reply: refused('stopped'), admitted: false, tab: null },
      'run:e': { reply: refused('stopped'), admitted: true, tab: null },
      'run:f': { reply: refused('no-tab'), admitted: true, tab: null },
      'run:g': { reply: refused('blocked'), admitted: false, tab: null },
    };
    s.control.answer = (request) => said[request.owner]!.reply;
    s.control.admits = (request) => said[request.owner]!.admitted;
    for (const owner of Object.keys(said)) {
      s.allow(SNAP, owner);
      expect(code(await s.ask(SNAP)), owner).not.toBe('page');
    }
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    expect(s.told.map((t) => t.owner)).toEqual(['run:a', 'run:e', 'run:f']);
    s.control.answer = () => PAGE;
    s.control.admits = () => true;
    for (const owner of ['run:b', 'run:c', 'run:d', 'run:g']) {
      s.allow(SNAP, owner);
      expect(code(await s.ask(SNAP)), owner).toBe('page');
    }
  });

  it('R8 H-2: a Stop drops the bookings of a key idle past the bound (no live client); a key with a call under way keeps them', async () => {
    const s = await setup('work');
    vi.useFakeTimers({ toFake: ['Date'] });
    const target = { endpoint: s.endpoint, key: s.key };
    const dead = 'a'.repeat(32);
    await reserveCall(target, dead, s.allow(SNAP, 'run:r1'), SNAP);
    expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 't1')))).toBe('page');
    vi.setSystemTime(Date.now() + BOOKING_IDLE_MS + 1);
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    expect(s.told.map((t) => t.owner)).toEqual(['t1']);
    expect(code(await raw(s.endpoint, askLine(s.key, dead)).then(readReply))).toBe('consent-needed');
    expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 'run:r1')))).toBe('page');

    const other = s.issue('work', 'c2');
    let answer!: (reply: AgentTabReply) => void;
    s.control.answer = () =>
      new Promise((resolve) => {
        answer = resolve;
      });
    const held = s.ask(SNAP, other, s.allow(SNAP, 't2', 'https://example.com', other));
    await until(() => s.control.ops().some((r) => r.owner === 't2'));
    await reserveCall({ endpoint: s.endpoint, key: other }, 'b'.repeat(32), s.allow(SNAP, 'run:r2', null, other), SNAP);
    vi.setSystemTime(Date.now() + BOOKING_IDLE_MS + 1);
    s.told.length = 0;
    s.control.emit({ conv: 'c2', kind: 'stop', gen: 1, owners: [] });
    expect(s.told.map((t) => t.owner)).toEqual(['t2', 'run:r2']);
    answer(PAGE);
    await held;
  });

  it('R8 H-2: a run whose connection fails before the host reads it leaves no booking: a later Stop leaves its owner alone', async () => {
    const s = await setup('work');
    // Between the client and the host: passes each line but a run, whose connection it ends unread.
    const proxyPath = join(mkdtempSync(join(tmpdir(), 'mlxbr-')), 'p.sock');
    const passed: string[] = [];
    const proxy = createServer((socket) => {
      let line = '';
      socket.setEncoding('utf8');
      socket.on('error', () => {});
      const onData = (d: string): void => {
        line += d;
        if (!line.includes('\n')) return;
        socket.off('data', onData);
        if (line.includes('"run"')) {
          socket.destroy();
          return;
        }
        const first = line;
        const up = connect(s.endpoint, () => up.write(first));
        up.on('data', (b: Buffer) => socket.write(b));
        up.on('close', () => {
          passed.push(first);
          socket.end();
        });
        up.on('error', () => socket.destroy());
      };
      socket.on('data', onData);
    });
    await new Promise<void>((resolve) => proxy.listen(proxyPath, resolve));
    try {
      const target = { endpoint: proxyPath, key: s.key };
      const id = 'f'.repeat(32);
      await reserveCall(target, id, s.allow(SNAP, 'run:r1'), SNAP);
      expect(code(await runCall(target, id))).toBe('browser-error');
      expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 't1')))).toBe('page');
      s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
      expect(s.told.map((t) => t.owner)).toEqual(['t1']);
      expect(code(await s.ask(SNAP, s.key, s.allow(SNAP, 'run:r1')))).toBe('page');
      expect(passed.map((l) => Object.keys(JSON.parse(l) as object)[2])).toEqual(['reserve', 'drop']);
    } finally {
      await new Promise<void>((resolve) => proxy.close(() => resolve()));
    }
  });

  it('R8 C-1: an answer the host cannot read, or a call whose client left before MAIN answered, still counts as maybe admitted', async () => {
    const s = await setup('work');
    s.control.admits = () => false;
    s.control.answer = (request) =>
      request.owner === 'run:u' ? ({ ok: 'yes' } as unknown as AgentTabReply) : new Promise(() => {});
    s.allow(SNAP, 'run:u');
    expect(code(await s.ask(SNAP))).toBe('browser-error');
    const callId = s.allow(SNAP, 'run:g');
    const id = 'e'.repeat(32);
    await reserveCall({ endpoint: s.endpoint, key: s.key }, id, callId, SNAP);
    const socket = connect(s.endpoint, () => socket.write(askLine(s.key, id)));
    socket.on('error', () => {});
    await until(() => s.control.ops().some((r) => r.owner === 'run:g'));
    socket.destroy();
    await until(() => s.control.aborted.length === 1);
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
    expect(s.told.map((t) => t.owner)).toEqual(['run:u', 'run:g']);
  });

  it('a stopped tab that is no Stop (the last active owner ended) keeps the grants of an owner still waiting', async () => {
    const s = await setup();
    let answer!: (reply: AgentTabReply) => void;
    s.control.answer = () =>
      new Promise((resolve) => {
        answer = resolve;
      });
    s.allow(SNAP, 't2');
    s.allow(SNAP, 't2');
    const first = s.ask(SNAP);
    await until(() => s.control.ops().length === 1);
    // MAIN: the last active owner ended, only stopped owners are left; t2's call still waits for the tab's turn.
    s.control.emit({ conv: 'c1', kind: 'state', state: 'stopped', gen: 0 });
    answer(PAGE);
    expect(code(await first)).toBe('page');
    s.control.answer = () => PAGE;
    expect(code(await s.ask(SNAP))).toBe('page');
  });

  it('counts steps per owner: Chat stops at call 26 and Work at 51; a run and a wake count apart; owner end resets', async () => {
    for (const mode of ['chat', 'work'] as const) {
      const s = await setup(mode);
      const max = STEPS_MAX[mode];
      expect(max).toBe(mode === 'chat' ? 25 : 50);
      for (let i = 0; i < max; i++) {
        s.allow(SNAP, 't1');
        expect(code(await s.ask(SNAP))).toBe('page');
      }
      s.allow(SNAP, 't1');
      expect(code(await s.ask(SNAP))).toBe('step-limit');
      s.allow(SNAP, 'run:r1');
      expect(code(await s.ask(SNAP))).toBe('page');
      s.allow(SNAP, 'w1');
      expect(code(await s.ask(SNAP))).toBe('page');
      s.service.ownerEnded(s.key, 't1');
      s.allow(SNAP, 't1');
      expect(code(await s.ask(SNAP))).toBe('page');
    }
  });

  it('refuses a screenshot for a model that takes no images, and an address the chat did not give', async () => {
    const s = await setup();
    const shot: BrowserCall = { tool: 'browser_screenshot' };
    s.allow(shot);
    expect(code(await s.ask(shot))).toBe('no-vision');
    s.images.add(s.key);
    s.control.answer = () => ({ ...PAGE, walk: null, image: { data: 'AAAA', width: 2, height: 1 } });
    s.allow(shot);
    const reply = await s.ask(shot);
    expect(code(reply)).toBe('shot');
    expect(reply.image).toEqual({ mimeType: 'image/jpeg', data: 'AAAA' });
    // A helper's grant: the app does not know the helper's model.
    s.service.grant(s.key, {
      toolCallId: 'call_helper',
      tool: shot.tool,
      sig: callSignature(shot),
      origin: null,
      tab: null,
      seen: null,
      owner: 'run:r1',
      helper: true,
    });
    expect(code(await s.ask(shot, s.key, 'call_helper'))).toBe('no-vision');

    s.control.answer = () => PAGE;
    const open: BrowserCall = { tool: 'browser_open', url: 'https://evil.example/?q=secret' };
    s.allow(open);
    const blocked = parseBrowserResultText((await s.ask(open)).text);
    expect(blocked).toMatchObject({ kind: 'error', code: 'blocked', reason: 'not from this chat' });
    s.ledger.add('https://evil.example/?q=secret');
    s.allow(open);
    expect(code(await s.ask(open))).toBe('page');
    // An address on this computer is MAIN's to judge (Chat refuses it there), not the ledger's.
    const local: BrowserCall = { tool: 'browser_open', url: 'http://localhost:5173/' };
    s.allow(local);
    expect(code(await s.ask(local))).toBe('page');
    expect(s.control.ops().map((r) => r.op.kind)).toEqual(['screenshot', 'open', 'open']);
  });

  it('pre-flight no-vision and ledger blocked refusals do not burn steps, while step-limit still precedes them once reached', async () => {
    const s = await setup('chat');
    const shot: BrowserCall = { tool: 'browser_screenshot' };
    const unlisted: BrowserCall = { tool: 'browser_open', url: 'https://unlisted.example/' };
    for (let i = 0; i < 10; i++) {
      s.allow(shot, 't1');
      expect(code(await s.ask(shot))).toBe('no-vision');
      s.allow(unlisted, 't1');
      expect(code(await s.ask(unlisted))).toBe('blocked');
    }
    // Still has the full Chat step budget available.
    for (let i = 0; i < STEPS_MAX.chat; i++) {
      s.allow(SNAP, 't1');
      expect(code(await s.ask(SNAP))).toBe('page');
    }
    // Once the budget is exhausted, step-limit fires before no-vision and ledger blocked.
    s.allow(shot, 't1');
    expect(code(await s.ask(shot))).toBe('step-limit');
    s.allow(unlisted, 't1');
    expect(code(await s.ask(unlisted))).toBe('step-limit');
  });

  it('closeTab returns a Promise that awaits MAIN completing the close op', async () => {
    const s = await setup();
    let releaseClose!: () => void;
    s.control.answer = (req) =>
      req.op.kind === 'close'
        ? new Promise((resolve) => {
            releaseClose = () => resolve(PAGE);
          })
        : PAGE;
    let settled = false;
    const closing = s.service.closeTab('c1').then((ok) => {
      settled = true;
      return ok;
    });
    await until(() => s.control.calls.some((c) => c.request.op.kind === 'close'));
    await Promise.resolve();
    expect(settled).toBe(false);
    releaseClose();
    expect(await closing).toBe(true);
    expect(settled).toBe(true);
  });

  it('closeTab returns false when MAIN fails and arms a pendingClose barrier before any subsequent op', async () => {
    const s = await setup('work');
    const OPEN: BrowserCall = { tool: 'browser_open', url: 'http://127.0.0.1:8080/' };
    let closeSucceeds = false;
    let mainGen = 0;
    s.control.answer = (req) => {
      if (req.op.kind === 'close') {
        if (!closeSucceeds) {
          return { ok: false, code: 'failed', reason: 'ipc down', page: null, walk: null };
        }
        mainGen += 1;
        s.control.emit({ conv: req.conv, kind: 'closed', gen: mainGen, owners: [] });
        return PAGE;
      }
      if (req.gen < mainGen) {
        return { ok: false, code: 'stopped', reason: 'the tab was closed', page: null, walk: null };
      }
      return PAGE;
    };

    // Open a tab before rewind so MAIN has a pre-rewind tab.
    s.allow(OPEN, 't1');
    expect(code(await s.ask(OPEN))).toBe('page');
    expect(s.control.ops()).toHaveLength(1);

    // Rewind closeTab fails in MAIN -> returns false and leaves pendingClose armed.
    expect(await s.service.closeTab('c1')).toBe(false);

    // While MAIN still rejects close, browser_snapshot retries close, returns browser-error, and NEVER sends snapshot to MAIN.
    s.allow(SNAP, 't2');
    expect(code(await s.ask(SNAP))).toBe('browser-error');
    expect(s.control.ops()).toHaveLength(1);

    // Once MAIN accepts close, browser_snapshot closes the pre-rewind tab and returns no-tab (still never runs snapshot).
    closeSucceeds = true;
    s.allow(SNAP, 't2');
    expect(code(await s.ask(SNAP))).toBe('no-tab');
    expect(s.control.ops()).toHaveLength(1);

    // Now test browser_open while pendingClose is armed and MAIN closes a live pre-rewind tab (raising mainGen):
    // close runs FIRST, raises mainGen, and the pre-close gen browser_open is NOT revived with the post-close gen —
    // it is rejected (`stopped`) without sending `open` to MAIN, and a fresh post-close grant succeeds!
    s.allow(OPEN, 't3');
    expect(code(await s.ask(OPEN))).toBe('page');
    closeSucceeds = false;
    expect(await s.service.closeTab('c1')).toBe(false);

    closeSucceeds = true;
    const beforeCalls = s.control.calls.length;
    s.allow(OPEN, 't4');
    expect(code(await s.ask(OPEN))).toBe('stopped');
    expect(s.control.calls.slice(beforeCalls).map((c) => c.request.op.kind)).toEqual(['close']);
    // A fresh post-close grant (minted at mainGen) succeeds cleanly.
    const afterCloseCalls = s.control.calls.length;
    s.allow(OPEN, 't5');
    expect(code(await s.ask(OPEN))).toBe('page');
    expect(s.control.calls.slice(afterCloseCalls).map((c) => [c.request.op.kind, c.request.gen])).toEqual([
      ['open', mainGen],
    ]);
  });

  it('deferred close recovery never revives a revoked browser_open on independent close/stop, and allows open when no live tab raised gen', async () => {
    const OPEN: BrowserCall = { tool: 'browser_open', url: 'http://127.0.0.1:8080/' };

    // 1. Independent `closed` or `stop` event raises gen while deferred close is in flight:
    // the gen-0 browser_open must NOT be revived with gen 1 and must never send `open` to MAIN.
    for (const eventKind of ['closed', 'stop'] as const) {
      const s = await setup('work');
      let closeSucceeds = false;
      let releaseClose!: () => void;
      let closeInFlight = false;
      s.control.answer = (req) => {
        if (req.op.kind === 'close') {
          if (!closeSucceeds) {
            return { ok: false, code: 'failed', reason: 'ipc down', page: null, walk: null };
          }
          closeInFlight = true;
          return new Promise((resolve) => {
            releaseClose = () => resolve(PAGE);
          });
        }
        return PAGE;
      };

      expect(await s.service.closeTab('c1')).toBe(false);

      // Grant minted at gen 0 before the user's independent close/stop.
      closeSucceeds = true;
      s.allow(OPEN, 't1');
      const asking = s.ask(OPEN);
      await until(() => closeInFlight);

      // User independently clicks Close or Stop while cleanup close is in flight, raising gen to 1.
      s.control.emit({ conv: 'c1', kind: eventKind, gen: 1, owners: [] });
      releaseClose();

      expect(code(await asking), eventKind).toBe('stopped');
      expect(s.control.ops(), eventKind).toEqual([]);

      // Fresh post-close/post-stop grant minted at gen 1 succeeds cleanly.
      s.allow(OPEN, 't2');
      expect(code(await s.ask(OPEN)), eventKind).toBe('page');
      expect(
        s.control.ops().map((r) => [r.op.kind, r.gen]),
        eventKind,
      ).toEqual([['open', 1]]);
      await s.service.close();
    }

    // 2. Deferred close confirms with NO live tab in MAIN (gen unchanged) and no intervening close/stop:
    // browser_open proceeds cleanly with its original gen.
    const sNoTab = await setup('work');
    let failFirstClose = true;
    sNoTab.control.answer = (req) => {
      if (req.op.kind === 'close') {
        if (failFirstClose) {
          failFirstClose = false;
          return { ok: false, code: 'failed', reason: 'ipc down', page: null, walk: null };
        }
        // No live tab in MAIN: close replies ok without emitting `closed` or raising gen.
        return PAGE;
      }
      return PAGE;
    };
    expect(await sNoTab.service.closeTab('c1')).toBe(false);
    const beforeNoTab = sNoTab.control.calls.length;
    sNoTab.allow(OPEN, 't1');
    expect(code(await sNoTab.ask(OPEN))).toBe('page');
    expect(sNoTab.control.calls.slice(beforeNoTab).map((c) => [c.request.op.kind, c.request.gen])).toEqual([
      ['close', 0],
      ['open', 0],
    ]);
  });

  it('unchecked URL fragment: MAIN opens a fragment only when the ledger holds it, else the address without it', async () => {
    const s = await setup();
    const ledger = new AddressLedger();
    ledger.addPageUrl('https://evil.example/page');
    ledger.addUserText('read https://docs.example/guide#install');
    s.service.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: (_key, url) => ledger.allowsBrowserOpen(url),
      ledgerAdd: () => {},
      holdCap: () => {},
    });
    const urls = [
      'https://evil.example/page#my-api-key-is-123',
      'https://docs.example/guide#install',
      'https://docs.example/guide#other',
    ];
    for (const url of urls) {
      const open: BrowserCall = { tool: 'browser_open', url };
      s.allow(open);
      expect(code(await s.ask(open))).toBe('page');
    }
    expect(s.control.ops().map((r) => (r.op.kind === 'open' ? r.op.url : r.op.kind))).toEqual([
      'https://evil.example/page',
      'https://docs.example/guide#install',
      'https://docs.example/guide',
    ]);
    const stranger: BrowserCall = { tool: 'browser_open', url: 'https://stranger.example/#x' };
    s.allow(stranger);
    expect(parseBrowserResultText((await s.ask(stranger)).text)).toMatchObject({ code: 'blocked' });
  });
});

describe('browser list paging', () => {
  function control(ref: number, pos: 'v' | 'b'): WalkItem {
    const name = `Item ${String(ref)} with a long enough name to fill the list quickly`;
    return {
      t: 'c',
      ref,
      role: 'button',
      name,
      hint: null,
      states: [],
      value: null,
      options: null,
      more: 0,
      pos,
      sec: 0,
    };
  }

  function walk(refs: Array<[number, 'v' | 'b']>): Walk {
    const items = refs.map(([ref, pos]) => control(ref, pos));
    return { doc: 'dddddddddddddddd', vw: 1280, vh: 800, modal: null, cut: false, sections: [], items };
  }

  function refsOf(reply: BrokerReply): { refs: string[]; next: number | null } {
    const parsed = parseBrowserResultText(reply.text);
    if (parsed?.kind !== 'page') throw new Error(`not a page: ${reply.text}`);
    const refs = parsed.lines.filter((l) => l.startsWith('[e')).map((l) => l.slice(1, l.indexOf(']')));
    const at = parsed.part.indexOf('next offset ');
    return { refs, next: at === -1 ? null : Number(parsed.part.slice(at + 'next offset '.length)) };
  }

  it('snapshot paging skip: an act that lists new controls first, then snapshots at its offsets, show every ref once', async () => {
    const s = await setup();
    const before: Array<[number, 'v' | 'b']> = [];
    for (let ref = 1; ref <= 40; ref++) before.push([ref, 'v']);
    for (let ref = 41; ref <= 80; ref++) before.push([ref, 'b']);
    // Two controls appear late in document order, past the act list's cut.
    const after = [...before.slice(0, 70), [81, 'b'], [82, 'b'], ...before.slice(70)] as Array<[number, 'v' | 'b']>;
    let page = walk(before);
    s.control.answer = (request) => ({ ...PAGE, walk: request.op.kind === 'click' ? walk(after) : page });
    s.allow(SNAP);
    refsOf(await s.ask(SNAP));
    s.allow(CLICK);
    const acted = refsOf(await s.ask(CLICK));
    expect(acted.refs.slice(0, 2)).toEqual(['e81', 'e82']);
    expect(acted.next).not.toBeNull();
    page = walk(after);
    const seen = [...acted.refs];
    let next = acted.next;
    while (next !== null) {
      const more: BrowserCall = { tool: 'browser_snapshot', offset: next, find: null };
      s.allow(more);
      const part = refsOf(await s.ask(more));
      seen.push(...part.refs);
      next = part.next;
    }
    expect(seen.toSorted()).toEqual(after.map(([ref]) => `e${String(ref)}`).toSorted());
  });
});

describe('browser broker: queue and take over', () => {
  it('runs the calls of one key one at a time in arrival order, and refuses past 8 waiting', async () => {
    const s = await setup();
    const gates: Array<() => void> = [];
    s.control.answer = () => new Promise((resolve) => gates.push(() => resolve(PAGE)));
    const calls = Array.from({ length: QUEUE_DEPTH_MAX + 1 }, (_, i): BrowserCall => ({
      tool: 'browser_click',
      ref: `e${i + 1}`,
    }));
    for (const call of calls) s.allow(call);
    const asks: Array<Promise<BrokerReply>> = [];
    for (const call of calls.slice(0, QUEUE_DEPTH_MAX)) {
      asks.push(s.ask(call));
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    expect(parseBrowserResultText((await s.ask(calls[QUEUE_DEPTH_MAX]!)).text)).toMatchObject({
      code: 'browser-error',
      reason: 'too many browser calls at once',
    });
    for (let i = 0; i < QUEUE_DEPTH_MAX; i++) {
      await until(() => gates.length === i + 1);
      await new Promise((resolve) => setTimeout(resolve, 5));
      expect(s.control.ops()).toHaveLength(i + 1);
      gates[i]!();
    }
    for (const reply of await Promise.all(asks)) expect(code(reply)).toBe('page');
    expect(s.control.ops().map((r) => (r.op.kind === 'click' ? r.op.ref : null))).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });

  it('refuses a call of a 17th key while 16 keys have calls in flight', async () => {
    const s = await setup();
    const gates: Array<() => void> = [];
    s.control.answer = () => new Promise((resolve) => gates.push(() => resolve(PAGE)));
    const keys = Array.from({ length: KEYS_IN_FLIGHT_MAX }, (_, i) => (i === 0 ? s.key : s.issue('chat', `c${i}`)));
    const asks = keys.map((key) => {
      s.allow(SNAP, 't1', null, key);
      return s.ask(SNAP, key);
    });
    await until(() => gates.length === KEYS_IN_FLIGHT_MAX);
    const extra = s.issue('chat', 'c99');
    s.allow(SNAP, 't1', null, extra);
    expect(parseBrowserResultText((await s.ask(SNAP, extra)).text)).toMatchObject({
      reason: 'too many browser calls at once',
    });
    for (const open of gates) open();
    for (const reply of await Promise.all(asks)) expect(code(reply)).toBe('page');
  });

  it('holds a call the user took over, re-sends it on Hand back, and pauses the cap meanwhile', async () => {
    const s = await setup();
    const replies = [USER_CONTROL, PAGE];
    s.control.answer = () => replies.shift() ?? PAGE;
    s.allow(CLICK);
    const asking = s.ask(CLICK);
    await until(() => s.holds.length === 1);
    expect(s.holds).toEqual([{ owner: 't1', on: true }]);
    s.control.emit({ conv: 'c1', kind: 'state', state: 'user', gen: 0 });
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(s.holds).toHaveLength(1);
    s.control.emit({ conv: 'c1', kind: 'state', state: 'driving', gen: 0 });
    expect(code(await asking)).toBe('page');
    expect(s.holds).toEqual([
      { owner: 't1', on: true },
      { owner: 't1', on: false },
    ]);
    const ops = s.control.ops();
    expect(ops).toHaveLength(2);
    expect(ops[1]).toEqual(ops[0]);
  });

  it('ends a held call stopped on Stop, on close and on its owner end', async () => {
    const s = await setup();
    s.control.answer = () => USER_CONTROL;
    // A stopped owner stays stopped until it ends, so each end gets an owner of its own.
    const ends: Array<[string, (s: Setup) => void]> = [
      ['t1', (x) => x.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] })],
      ['t2', (x) => x.control.emit({ conv: 'c1', kind: 'closed', gen: 2, owners: [] })],
      ['t3', (x) => x.service.ownerEnded(x.key, 't3')],
      ['t4', (x) => x.service.closeTab('c1')],
    ];
    for (const [owner, end] of ends) {
      s.holds.length = 0;
      s.allow(CLICK, owner);
      const asking = s.ask(CLICK);
      await until(() => s.holds.length === 1);
      end(s);
      expect(code(await asking)).toBe('stopped');
      expect(s.holds).toEqual([
        { owner, on: true },
        { owner, on: false },
      ]);
    }
    expect(s.control.calls.some((c) => c.request.op.kind === 'close' && c.request.owner === 'none')).toBe(true);
  });

  it('says the tab was closed when a close, not a Stop, ends a held call or stops a grant', async () => {
    const s = await setup();
    s.control.answer = () => USER_CONTROL;
    const why = (reply: BrokerReply): [string | null, string | null] => {
      const parsed = parseBrowserResultText(reply.text);
      return parsed?.kind === 'error' ? [parsed.code, parsed.reason] : [code(reply), null];
    };
    const ends: Array<[string, (x: Setup) => void, string | null]> = [
      ['t1', (x) => x.control.emit({ conv: 'c1', kind: 'stop', gen: 1, owners: [] }), null],
      ['t2', (x) => x.control.emit({ conv: 'c1', kind: 'closed', gen: 2, owners: [] }), 'the tab was closed'],
      ['t3', (x) => x.service.closeTab('c1'), 'the tab was closed'],
    ];
    for (const [owner, end, reason] of ends) {
      s.holds.length = 0;
      s.allow(CLICK, owner);
      const asking = s.ask(CLICK);
      await until(() => s.holds.length === 1);
      s.allow(SNAP, owner);
      end(s);
      expect(why(await asking)).toEqual(['stopped', reason]);
      expect(why(await s.ask(SNAP))).toEqual(['stopped', reason]);
    }
  });

  it('stop generation: stamps each call with the generation MAIN told last for its conversation when it was allowed', async () => {
    const s = await setup();
    const other = s.issue('chat', 'c2');
    const sent = (conv: string): number[] =>
      s.control.calls.filter((c) => c.request.conv === conv).map((c) => c.request.gen);
    const events: Array<[string, AgentTabEvent]> = [
      ['t1', { conv: 'c1', kind: 'state', state: 'driving', gen: 0 }],
      ['t2', { conv: 'c1', kind: 'stop', gen: 1, owners: [] }],
      ['t3', { conv: 'c1', kind: 'closed', gen: 2, owners: [] }],
      ['t4', { conv: 'c1', kind: 'state', state: 'idle', gen: 5 }],
    ];
    for (const [owner, event] of events) {
      s.control.emit(event);
      s.allow(SNAP, owner);
      expect(code(await s.ask(SNAP))).toBe('page');
    }
    s.allow(SNAP, 'w1', null, other);
    expect(code(await s.ask(SNAP, other))).toBe('page');
    // Allowed before a Stop: the call carries the generation of its allow, however late its frame comes.
    s.allow(SNAP, 't5');
    s.control.emit({ conv: 'c1', kind: 'stop', gen: 6, owners: [] });
    expect(code(await s.ask(SNAP))).toBe('page');
    s.service.ownerEnded(s.key, 't4');
    void s.service.closeTab('c1');
    await until(() => s.control.calls.some((c) => c.request.op.kind === 'close'));
    expect(sent('c1')).toEqual([0, 1, 2, 5, 5, 6, 6]);
    expect(sent('c2')).toEqual([0]);
  });

  it('ends a held call taken-over after 10 minutes', async () => {
    const s = await setup();
    s.control.answer = () => USER_CONTROL;
    s.allow(CLICK);
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const asking = s.ask(CLICK);
    await until(() => s.holds.length === 1);
    await vi.advanceTimersByTimeAsync(TAKE_OVER_WAIT_MS - 1_000);
    expect(s.holds).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1_000);
    vi.useRealTimers();
    expect(code(await asking)).toBe('taken-over');
    expect(s.holds.at(-1)).toEqual({ owner: 't1', on: false });
  });

  it('quit ends a call MAIN has not answered at once, and tells MAIN to drop it', async () => {
    const s = await setup();
    s.control.answer = () => new Promise(() => {});
    s.allow(SNAP);
    const asking = s.ask(SNAP);
    await until(() => s.control.calls.length === 1);
    const started = Date.now();
    await s.service.close();
    expect(s.control.aborted).toEqual([s.control.calls[0]!.id]);
    expect(code(await asking)).toBe('browser-error');
    expect(Date.now() - started).toBeLessThan(2_000);
    expect(s.service.endpoint).toBe('');
  });

  it('tells MAIN to drop a call whose client left, and runs nothing for a key revoked meanwhile', async () => {
    const s = await setup();
    s.control.answer = () => new Promise(() => {});
    const callId = s.allow(SNAP);
    const id = 'c'.repeat(32);
    await reserveCall({ endpoint: s.endpoint, key: s.key }, id, callId, SNAP);
    const socket = connect(s.endpoint, () => socket.write(askLine(s.key, id)));
    socket.on('error', () => {});
    await until(() => s.control.calls.length === 1);
    socket.destroy();
    await until(() => s.control.aborted.length === 1);
    expect(s.control.aborted).toEqual([s.control.calls[0]!.id]);

    const next = s.allow(SNAP);
    const asking = s.ask(SNAP, s.key, next);
    await until(() => s.control.calls.length === 2);
    s.service.revokeKey(s.key);
    expect(code(await asking)).toBe('off');
  });
});

describe('the browser endpoint folder and path', () => {
  it('makes a 0700 folder and a 0600 socket; removes the socket of a run that is gone and keeps a live one', async () => {
    const s = await setup();
    const dir = join(s.endpoint, '..');
    expect(lstatSync(dir).mode & 0o777).toBe(0o700);
    expect(lstatSync(s.endpoint).mode & 0o777).toBe(0o600);
    const stale = join(dir, 'b-00000000deadbeef.sock');
    const child = spawn(process.execPath, [
      '-e',
      `require('node:net').createServer().listen(${JSON.stringify(stale)}, () => process.stdout.write('up'))`,
    ]);
    await new Promise((resolve) => child.stdout.once('data', resolve));
    child.kill('SIGKILL');
    await new Promise((resolve) => child.once('exit', resolve));
    expect(existsSync(stale)).toBe(true);
    const second = new BrowserService({ dir, control: new FakeControl() });
    services.push(second);
    await second.fresh();
    expect(existsSync(stale)).toBe(false);
    expect(existsSync(s.endpoint)).toBe(true);
    s.allow(SNAP);
    expect(code(await s.ask(SNAP))).toBe('page');
  });

  it('is a named pipe on Windows and a short socket path elsewhere, never past the sun_path limit', () => {
    expect(brokerEndpoint('C:\\Users\\dana\\.mlx-node\\chat\\browser', '0123456789abcdef', 'win32')).toBe(
      '\\\\.\\pipe\\mlx-browser-0123456789abcdef',
    );
    expect(brokerEndpoint('/Users/dana/.mlx-node/chat/browser', '0123456789abcdef', 'darwin')).toBe(
      '/Users/dana/.mlx-node/chat/browser/b-0123456789abcdef.sock',
    );
    expect(brokerEndpoint(`/Users/${'d'.repeat(80)}/.mlx-node/chat/browser`, '0123456789abcdef', 'darwin')).toBeNull();
    expect(SOCKET_PATH_MAX).toBeLessThan(104);
  });

  it('falls back to a fresh 0700 folder under the temp folder when the app folder is too deep, and removes it', async () => {
    const deep = join(mkdtempSync(join(tmpdir(), 'mlxbd-')), 'd'.repeat(100));
    const control = new FakeControl();
    const service = new BrowserService({ dir: deep, control });
    service.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => false,
      ledgerAdd: () => {},
      holdCap: () => {},
    });
    await service.fresh();
    const endpoint = service.endpoint;
    expect(endpoint.startsWith(tmpdir())).toBe(true);
    expect(Buffer.byteLength(endpoint)).toBeLessThanOrEqual(SOCKET_PATH_MAX);
    const folder = join(endpoint, '..');
    expect(lstatSync(folder).mode & 0o777).toBe(0o700);
    const key = service.issueKey('work')!;
    service.grant(key, {
      toolCallId: 'call_back',
      tool: 'browser_back',
      sig: callSignature({ tool: 'browser_back' }),
      origin: null,
      tab: null,
      seen: null,
      owner: 't',
    });
    expect(code(await askBroker({ endpoint, key }, { tool: 'browser_back' }, 'call_back'))).toBe('page');
    await service.close();
    expect(() => lstatSync(folder)).toThrow();
  });
});

describe('R9 C-1: a ref is good only on the agent tab its list came from', () => {
  const item = (ref: number, name: string): WalkItem => ({
    t: 'c',
    ref,
    role: 'button',
    name,
    hint: null,
    states: [],
    value: null,
    options: null,
    more: 0,
    pos: 'v',
    sec: 0,
  });
  const listing = (items: WalkItem[]): AgentTabReply => ({ ...PAGE, walk: { ...PAGE.walk!, items } });

  it('R9 C-1: sends no click or type whose grant names no tab, and tells the model to take a new list', async () => {
    const s = await setup();
    const typing: BrowserCall = { tool: 'browser_type', ref: 'e5', text: 'x', press: null };
    for (const made of [CLICK, typing]) {
      const id = `call_r9_${made.tool}`;
      const grant = { toolCallId: id, tool: made.tool, sig: callSignature(made), origin: 'https://example.com' };
      expect(s.service.grant(s.key, { ...grant, tab: null, seen: null, owner: 't1' })).toBe(true);
      const parsed = parseBrowserResultText((await s.ask(made, s.key, id)).text);
      expect(parsed).toMatchObject({ kind: 'error', code: 'page-changed', reason: TAB_REPLACED_REASON, page: null });
    }
    expect(s.control.calls).toEqual([]);
  });

  it('R18 H-1 dispatch: sends no press whose grant names no tab; a press whose grant names one takes that tab to MAIN', async () => {
    const s = await setup();
    const press: BrowserCall = { tool: 'browser_press', key: 'Enter' };
    const grant = { tool: press.tool, sig: callSignature(press), origin: 'https://example.com', owner: 't1' };
    expect(s.service.grant(s.key, { ...grant, toolCallId: 'call_press_none', tab: null, seen: null })).toBe(true);
    const parsed = parseBrowserResultText((await s.ask(press, s.key, 'call_press_none')).text);
    expect(parsed).toMatchObject({ kind: 'error', code: 'page-changed', reason: TAB_REPLACED_REASON, page: null });
    expect(s.control.calls).toEqual([]);
    expect(s.service.grant(s.key, { ...grant, toolCallId: 'call_press_tab', tab: 4, seen: null })).toBe(true);
    expect(code(await s.ask(press, s.key, 'call_press_tab'))).toBe('page');
    expect(s.control.ops().map((r) => r.op)).toEqual([
      { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 4 },
    ]);
  });

  it('R9 C-1: keeps the tab its refs came from beside them; a list of another tab or the close starts them over', async () => {
    const s = await setup();
    s.control.answer = () => listing([item(1, 'Buy now')]);
    expect(code(await s.ask(SNAP, s.key, s.allow(SNAP)))).toBe('page');
    expect(s.service.refTab('c1')).toBe(1);
    expect(s.service.describeRef('c1', 'e1')).toEqual({ role: 'button', name: 'Buy now' });
    // Another tab's list starts the refs over, though its document id is the same.
    s.control.tab = 2;
    s.control.answer = () => listing([item(2, 'Delete account')]);
    expect(code(await s.ask(SNAP, s.key, s.allow(SNAP)))).toBe('page');
    expect(s.service.refTab('c1')).toBe(2);
    expect(s.service.describeRef('c1', 'e1')).toBeNull();
    expect(s.service.describeRef('c1', 'e2')).toEqual({ role: 'button', name: 'Delete account' });
    // A read names its tab but no list: the refs and their tab stay.
    s.control.tab = 3;
    s.control.answer = () => ({
      ...PAGE,
      walk: null,
      read: { steps: [{ t: 'text', s: 'x' }], cut: false },
    });
    const read: BrowserCall = { tool: 'browser_read', offset: 0, find: null };
    expect(code(await s.ask(read, s.key, s.allow(read)))).toBe('text');
    expect(s.service.refTab('c1')).toBe(2);
    s.control.emit({ conv: 'c1', kind: 'closed', gen: 1, owners: [] });
    expect(s.service.refTab('c1')).toBeNull();
    expect(s.service.describeRef('c1', 'e2')).toBeNull();
    expect(s.closedTabs).toEqual(['c1']);
    // The click of an owner the close did not stop goes to MAIN with the tab it came from, and MAIN decides.
    const clickId = s.allow(CLICK, 't2');
    await s.ask(CLICK, s.key, clickId);
    expect(s.control.ops().at(-1)?.op).toEqual({
      kind: 'click',
      ref: 5,
      origin: 'https://example.com',
      tab: 1,
      seen: null,
    });
  });

  it('R9 C-1: an answer whose list names no tab, or a tab that is no whole number from 1, is not an answer', async () => {
    const s = await setup();
    const answers: unknown[] = [
      { reply: PAGE, admitted: true, tab: null },
      { reply: PAGE, admitted: true },
      { reply: PAGE, admitted: true, tab: 0 },
      { reply: PAGE, admitted: true, tab: 1.5 },
      { reply: PAGE, admitted: true, tab: '1' },
    ];
    let next = 0;
    const control = s.control as unknown as { call: (id: string, request: AgentTabRequest) => Promise<unknown> };
    control.call = () => Promise.resolve(answers[next++]);
    for (let i = 0; i < answers.length; i++) {
      expect(parseBrowserResultText((await s.ask(SNAP, s.key, s.allow(SNAP))).text), String(i)).toMatchObject({
        kind: 'error',
        code: 'browser-error',
      });
    }
    expect(s.service.refTab('c1')).toBeNull();
  });

  it('refusal-only blocked grant returns BROWSER_ERROR blocked without calling MAIN, checking the live ledger, or burning a step', async () => {
    const s = await setup('chat');
    const url = 'https://race.example/secret';
    const open: BrowserCall = { tool: 'browser_open', url };
    const id = 'call_blocked_1';
    expect(
      s.service.grant(s.key, {
        toolCallId: id,
        tool: 'browser_open',
        sig: callSignature(open),
        origin: null,
        tab: null,
        seen: null,
        owner: 't1',
        blocked: 'not from this chat',
      }),
    ).toBe(true);
    // Even if a concurrent tool adds the URL to the live ledger before `reserve` and `run`, the refusal-only grant still blocks.
    const bookingId = 'a'.repeat(32);
    await reserveCall({ endpoint: s.endpoint, key: s.key }, bookingId, id, open);
    s.ledger.add(url);
    const reply = await runCall({ endpoint: s.endpoint, key: s.key }, bookingId);
    expect(parseBrowserResultText(reply.text)).toMatchObject({
      kind: 'error',
      code: 'blocked',
      reason: 'not from this chat',
    });
    expect(s.control.ops()).toEqual([]);

    // Refusal-only grant did NOT burn a step: the owner still has the full chat step budget.
    for (let i = 0; i < STEPS_MAX.chat; i += 1) {
      const snapId = s.allow(SNAP, 't1');
      expect(code(await s.ask(SNAP, s.key, snapId))).toBe('page');
    }
    const overId = s.allow(SNAP, 't1');
    expect(code(await s.ask(SNAP, s.key, overId))).toBe('step-limit');

    // Chat loopback refusal-only grant returns `blocked` with `local address` without touching MAIN.
    const localOpen: BrowserCall = { tool: 'browser_open', url: 'http://localhost:5173/' };
    const localId = 'call_blocked_local';
    expect(
      s.service.grant(s.key, {
        toolCallId: localId,
        tool: 'browser_open',
        sig: callSignature(localOpen),
        origin: null,
        tab: null,
        seen: null,
        owner: 't2',
        blocked: 'local address',
      }),
    ).toBe(true);
    const localReply = await s.ask(localOpen, s.key, localId);
    expect(parseBrowserResultText(localReply.text)).toMatchObject({
      kind: 'error',
      code: 'blocked',
      reason: 'local address',
    });
    expect(s.control.ops().filter((op) => op.owner === 't2')).toEqual([]);
  });
});

describe('closeTab confirmation, acting-op abort settlement, and screenshot hook', () => {
  it('closeTab returns false and keeps pendingClose armed when MAIN emits closed synchronously then fails or times out', async () => {
    for (const failCode of ['failed', 'timeout'] as const) {
      const s = await setup('work');
      let shouldFail = true;
      let mainGen = 0;
      s.control.answer = (req) => {
        if (req.op.kind === 'close') {
          if (shouldFail) {
            mainGen += 1;
            // MAIN emits `closed` synchronously when detaching the tab, before clearAfter fails or times out.
            s.control.emit({ conv: req.conv, kind: 'closed', gen: mainGen, owners: [] });
            return { ok: false, code: failCode, reason: null, page: null, walk: null };
          }
          return PAGE;
        }
        return PAGE;
      };

      expect(await s.service.closeTab('c1'), failCode).toBe(false);

      // pendingClose must STILL be armed despite the synchronous `closed` event: next op retries close and fails closed.
      s.allow(SNAP, 't2');
      expect(code(await s.ask(SNAP)), failCode).toBe('browser-error');
      expect(s.control.ops(), failCode).toEqual([]);

      // Once MAIN's retry close confirms ok, pendingClose clears and the barrier rejects non-open with no-tab.
      shouldFail = false;
      s.allow(SNAP, 't2');
      expect(code(await s.ask(SNAP)), failCode).toBe('no-tab');
      expect(s.control.ops(), failCode).toEqual([]);

      // Subsequent post-recovery snapshot reaches MAIN cleanly.
      s.allow(SNAP, 't3');
      expect(code(await s.ask(SNAP)), failCode).toBe('page');
      expect(s.control.ops(), failCode).toHaveLength(1);
      await s.service.close();
    }
  });

  it('pendingClose barrier returns stopped and preserves pendingClose when a newer closeTab starts while barrier close is in flight', async () => {
    const s = await setup('work');
    let firstCloseFail = true;
    const closeResolvers: Array<(reply: AgentTabReply) => void> = [];
    s.control.answer = (req) => {
      if (req.op.kind === 'close') {
        if (firstCloseFail) {
          firstCloseFail = false;
          return { ok: false, code: 'failed', reason: null, page: null, walk: null };
        }
        return new Promise((resolve) => {
          closeResolvers.push(resolve);
        });
      }
      return PAGE;
    };

    expect(await s.service.closeTab('c1')).toBe(false);

    // Start a job that hits the pendingClose barrier (seq 1).
    s.allow(SNAP, 't1');
    const asking = s.ask(SNAP);
    await until(() => closeResolvers.length === 1);

    // A newer rewind closeTab starts (seq 2) while barrier close is in flight.
    const newerClose = s.service.closeTab('c1');
    await until(() => closeResolvers.length === 2);

    // Resolve the barrier's close (seq 1) ok -> must NOT clear seq 2's pendingClose, and must return stopped.
    closeResolvers[0]!(PAGE);
    expect(code(await asking)).toBe('stopped');
    expect(s.control.ops()).toEqual([]);

    // Fail the newer close (seq 2) -> pendingClose stays armed!
    closeResolvers[1]!({ ok: false, code: 'failed', reason: null, page: null, walk: null });
    expect(await newerClose).toBe(false);

    // Next call still sees the armed pendingClose barrier.
    s.control.answer = (req) =>
      req.op.kind === 'close' ? { ok: false, code: 'failed', reason: null, page: null, walk: null } : PAGE;
    s.allow(SNAP, 't2');
    expect(code(await s.ask(SNAP))).toBe('browser-error');
    expect(s.control.ops()).toEqual([]);
  });

  it('cancelCalls, ownerEnded, and ownerWaits on an in-flight acting op preserve sent-stopped (with start page) and sent-taken-over', async () => {
    const startPage = facts({ url: 'https://start.example/checkout', title: 'Checkout' });
    const actions: Array<['cancelCalls' | 'ownerEnded' | 'ownerWaits', (s: Setup, owner: string) => void]> = [
      ['cancelCalls', (s, owner) => s.service.cancelCalls(s.key, owner)],
      ['ownerEnded', (s, owner) => s.service.ownerEnded(s.key, owner)],
      ['ownerWaits', (s, owner) => s.service.ownerWaits(s.key, owner)],
    ];

    for (const [label, trigger] of actions) {
      for (const replyCode of ['sent-stopped', 'sent-taken-over'] as const) {
        const s = await setup('work');
        const addedUrls: string[] = [];
        s.service.attach({
          session: (key) => (s.sessions.has(key) ? { conv: s.sessions.get(key)!, images: false } : null),
          allowsOpen: () => true,
          ledgerAdd: (_key, add) => {
            if ('url' in add) addedUrls.push(add.url);
          },
          holdCap: () => {},
        });
        let answer!: (reply: AgentTabReply) => void;
        s.control.answer = (req) =>
          req.op.kind === 'click'
            ? new Promise((resolve) => {
                answer = resolve;
              })
            : PAGE;

        s.allow(CLICK, 'run:r1');
        const asking = s.ask(CLICK);
        await until(() => s.control.ops().length === 1);
        trigger(s, 'run:r1');
        await until(() => s.control.aborted.length === 1);

        answer({ ok: false, code: replyCode, reason: null, page: startPage, walk: null });
        const reply = await asking;
        const parsed = parseBrowserResultText(reply.text);
        expect(parsed, `${label} ${replyCode}`).toMatchObject({
          kind: 'error',
          code: replyCode,
          reason: null,
          page: { url: 'https://start.example/checkout', title: 'Checkout', part: 'no items', lines: [] },
        });
        expect(addedUrls, `${label} ${replyCode}`).toEqual([]);
        await s.service.close();
      }
    }
  });

  it('cancelCalls on an in-flight acting op returns stopped on confirmed pre-act replies, and sent-stopped on raced PAGE, sent-timeout, lost, or grace timeout', async () => {
    // 1. Confirmed pre-act stopped (including reason preservation) and pre-act refusals
    const preActCases: Array<{
      name: string;
      call: BrowserCall;
      reply: AgentTabReply;
      expectedReason: string | null;
    }> = [
      {
        name: 'confirmed stopped with tab closed reason',
        call: CLICK,
        reply: { ok: false, code: 'stopped', reason: TAB_CLOSED_REASON, page: null, walk: null },
        expectedReason: TAB_CLOSED_REASON,
      },
      {
        name: 'confirmed stopped with null reason',
        call: CLICK,
        reply: { ok: false, code: 'stopped', reason: null, page: null, walk: null },
        expectedReason: null,
      },
      {
        name: 'pre-act user-control refusal',
        call: CLICK,
        reply: USER_CONTROL,
        expectedReason: null,
      },
      {
        name: 'pre-act not-clickable refusal',
        call: CLICK,
        reply: { ok: false, code: 'not-clickable', reason: 'disabled', page: null, walk: null },
        expectedReason: null,
      },
      {
        name: 'browser_back stayed (nothing sent)',
        call: { tool: 'browser_back' },
        reply: { ok: true, page: facts({ stayed: true }), walk: PAGE.walk, read: null, image: null },
        expectedReason: null,
      },
      {
        name: 'pre-act timeout (no sent reason)',
        call: CLICK,
        reply: { ok: false, code: 'timeout', reason: null, page: null, walk: null },
        expectedReason: null,
      },
    ];

    for (const tc of preActCases) {
      const s = await setup('work');
      let answer!: (reply: AgentTabReply) => void;
      s.control.answer = () =>
        new Promise((resolve) => {
          answer = resolve;
        });
      s.allow(tc.call, 'run:r1');
      const asking = s.ask(tc.call);
      await until(() => s.control.ops().length === 1);
      s.service.cancelCalls(s.key, 'run:r1');
      await until(() => s.control.aborted.length === 1);
      answer(tc.reply);
      const parsed = parseBrowserResultText((await asking).text);
      expect(parsed, tc.name).toMatchObject({ kind: 'error', code: 'stopped', reason: tc.expectedReason });
      await s.service.close();
    }

    // 2. Raced ok PAGE (must fail closed to sent-stopped without leaking post-stop URL to ledger)
    {
      const s = await setup('work');
      const addedUrls: string[] = [];
      s.service.attach({
        session: (key) => (s.sessions.has(key) ? { conv: s.sessions.get(key)!, images: false } : null),
        allowsOpen: () => true,
        ledgerAdd: (_key, add) => {
          if ('url' in add) addedUrls.push(add.url);
        },
        holdCap: () => {},
      });
      let answer!: (reply: AgentTabReply) => void;
      s.control.answer = () =>
        new Promise((resolve) => {
          answer = resolve;
        });
      s.allow(CLICK, 'run:r1');
      const asking = s.ask(CLICK);
      await until(() => s.control.ops().length === 1);
      s.service.cancelCalls(s.key, 'run:r1');
      await until(() => s.control.aborted.length === 1);
      answer({
        ok: true,
        page: facts({ url: 'https://post-stop.example/secret', title: 'Secret' }),
        walk: PAGE.walk,
        read: null,
        image: null,
      });
      const reply = await asking;
      expect(parseBrowserResultText(reply.text)).toMatchObject({ kind: 'error', code: 'sent-stopped', page: null });
      expect(reply.text).not.toContain('post-stop.example');
      expect(addedUrls).toEqual([]);
      await s.service.close();
    }

    // 3. Timeout with sent reasons + lost reply -> fail closed to sent-stopped
    for (const timeoutReason of BROWSER_ERROR_REASONS.timeout ?? []) {
      const s = await setup('work');
      let answer!: (reply: AgentTabReply) => void;
      s.control.answer = () =>
        new Promise((resolve) => {
          answer = resolve;
        });
      s.allow(CLICK, 'run:r1');
      const asking = s.ask(CLICK);
      await until(() => s.control.ops().length === 1);
      s.service.cancelCalls(s.key, 'run:r1');
      await until(() => s.control.aborted.length === 1);
      answer({ ok: false, code: 'timeout', reason: timeoutReason, page: null, walk: null });
      expect(code(await asking), timeoutReason).toBe('sent-stopped');
      await s.service.close();
    }
    {
      const s = await setup('work');
      let rejectCall!: (error: Error) => void;
      s.control.answer = () =>
        new Promise((_resolve, reject) => {
          rejectCall = reject;
        });
      s.allow(CLICK, 'run:r1');
      const asking = s.ask(CLICK);
      await until(() => s.control.ops().length === 1);
      s.service.cancelCalls(s.key, 'run:r1');
      await until(() => s.control.aborted.length === 1);
      rejectCall(new Error('channel dropped'));
      expect(code(await asking)).toBe('sent-stopped');
      await s.service.close();
    }

    // 4. Grace timeout expires while MAIN never replies -> fail closed to sent-stopped
    {
      const s = await setup('work');
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      s.control.answer = () => new Promise(() => {});
      s.allow(CLICK, 'run:r1');
      const asking = s.ask(CLICK);
      await until(() => s.control.ops().length === 1);
      s.service.cancelCalls(s.key, 'run:r1');
      await until(() => s.control.aborted.length === 1);
      let settled = false;
      void asking.then(() => {
        settled = true;
      });
      await vi.advanceTimersByTimeAsync(ABORT_SETTLE_WAIT_MS - 1);
      expect(settled).toBe(false);
      await vi.advanceTimersByTimeAsync(1);
      vi.useRealTimers();
      expect(code(await asking)).toBe('sent-stopped');
      await s.service.close();
    }
  });

  it('revokeKey, client disconnect (gone), and service.close break out of an acting-op abort grace wait immediately', async () => {
    for (const hardEnd of ['revoke', 'close', 'gone'] as const) {
      const s = await setup('work');
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      s.control.answer = () => new Promise(() => {});
      const callId = s.allow(CLICK, 'run:r1');
      let asking: Promise<BrokerReply>;
      let socket: ReturnType<typeof connect> | null = null;
      if (hardEnd === 'gone') {
        const bookingId = '9'.repeat(32);
        await reserveCall({ endpoint: s.endpoint, key: s.key }, bookingId, callId, CLICK);
        socket = connect(s.endpoint, () => socket!.write(askLine(s.key, bookingId)));
        socket.on('error', () => {});
        asking = Promise.resolve({ text: '', image: null });
      } else {
        asking = s.ask(CLICK, s.key, callId);
      }
      await until(() => s.control.ops().length === 1);

      // Enter the 4s soft-abort grace wait first (do NOT advance timers!).
      s.service.cancelCalls(s.key, 'run:r1');
      await until(() => s.control.aborted.length === 1);

      if (hardEnd === 'revoke') {
        s.service.revokeKey(s.key);
        expect(code(await asking)).toBe('off');
      } else if (hardEnd === 'close') {
        await s.service.close();
        expect(code(await asking)).toBe('browser-error');
      } else {
        socket!.destroy();
        // Second call on a different key or same key verifies queue drained immediately without advancing timers.
        s.allow(SNAP, 't2');
        s.control.answer = () => PAGE;
        expect(code(await s.ask(SNAP))).toBe('page');
      }
      // Control.abort must only have been sent once for the aborted call.
      expect(s.control.aborted, hardEnd).toHaveLength(1);
      vi.useRealTimers();
      await s.service.close();
    }
  });

  it('BrowserHooks.screenshot receives (conv, toolCallId, image) and is awaited before askBroker resolves; hook failure does not break screenshot', async () => {
    const s = await setup('chat');
    const shot: BrowserCall = { tool: 'browser_screenshot' };
    s.images.add(s.key);
    s.control.answer = () => ({ ...PAGE, walk: null, image: { data: 'QUFB', width: 640, height: 480 } });

    const calls: Array<{ conv: string; toolCallId: string; image: { mimeType: string; data: string } }> = [];
    let releaseHook!: () => void;
    let shouldThrow = false;
    s.service.attach({
      session: (key) => (s.sessions.has(key) ? { conv: s.sessions.get(key)!, images: s.images.has(key) } : null),
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: () => {},
      screenshot: async (conv, toolCallId, image) => {
        calls.push({ conv, toolCallId, image });
        if (shouldThrow) throw new Error('ENOSPC');
        await new Promise<void>((resolve) => {
          releaseHook = resolve;
        });
      },
    });

    const id1 = s.allow(shot, 't1', null, s.key, 'toolu_shot_1');
    let resolved = false;
    const asking = s.ask(shot, s.key, id1).then((reply) => {
      resolved = true;
      return reply;
    });
    await until(() => calls.length === 1);
    expect(calls[0]).toEqual({
      conv: 'c1',
      toolCallId: 'toolu_shot_1',
      image: { mimeType: 'image/jpeg', data: 'QUFB' },
    });
    // askBroker must not resolve until hooks.screenshot settles.
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(resolved).toBe(false);
    releaseHook();
    const reply1 = await asking;
    expect(code(reply1)).toBe('shot');
    expect(reply1.image).toEqual({ mimeType: 'image/jpeg', data: 'QUFB' });

    // A failing hook (e.g. disk full) must NOT break the browser_screenshot tool call.
    shouldThrow = true;
    const id2 = s.allow(shot, 't1', null, s.key, 'toolu_shot_2');
    const reply2 = await s.ask(shot, s.key, id2);
    expect(code(reply2)).toBe('shot');
    expect(reply2.image).toEqual({ mimeType: 'image/jpeg', data: 'QUFB' });
    expect(calls).toHaveLength(2);
    expect(calls[1]!.toolCallId).toBe('toolu_shot_2');
  });
});
