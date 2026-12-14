/**
 * Agent tab calls through MAIN's Control Panel broker: a call runs only for the live child and its reply goes only
 * to that child; a child's exit aborts its ops and leaves every tab idle but kept; tab events reach the live child.
 * The last block runs the whole hop: the Control Panel's calls, the broker and MAIN's real tab manager, and for Stop
 * also the host's own service and its socket, and the `mlx_browser` stdio server the agent starts.
 */

import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { callSignature } from '../../dashboard/src/chat/browser-host/broker.js';
import type { LedgerAdd } from '../../dashboard/src/chat/browser-host/format.js';
import { BrowserService } from '../../dashboard/src/chat/browser-host/service.js';
import type { BrowserCall } from '../../dashboard/src/chat/browser/args.js';
import { askBroker } from '../../dashboard/src/chat/browser/broker-client.js';
import {
  OP_BUDGET_MS,
  type AgentTabEvent,
  type AgentTabOp,
  type AgentTabReply,
  type AgentTabRequest,
  type RefSeen,
} from '../../dashboard/src/chat/browser/main-wire.js';
import {
  BROWSER_ERROR_SENTENCES,
  formatErrorText,
  parseBrowserResultText,
} from '../../dashboard/src/chat/browser/result-text.js';
import {
  BROWSER_ABORT_MESSAGE,
  BROWSER_CALL_MESSAGE,
  createPanelBrowser,
  PANEL_WAIT_EXTRA_MS,
  type PanelBrowser,
} from '../src/control-panel/browser-messages.js';
import { type Cdp, createDriver, type Driver, type GuestPage, type OpControl } from '../src/main/agent-tabs/driver.js';
import { type AgentTabMessage, type BoundTab, createAgentTabs } from '../src/main/agent-tabs/tabs.js';
import {
  createControlPanelBroker,
  type BrokerAgentTabs,
  type BrokerDeps,
  type BrokerEvent,
  type BrokerPort,
  type ControlPanelBroker,
  type ControlPanelChild,
} from '../src/main/broker.js';

afterEach(() => {
  vi.useRealTimers();
});

interface Spawn {
  replies: Array<{ id: string; reply: AgentTabReply; admitted: boolean; tab: number | null }>;
  events: AgentTabEvent[];
  refuseEvents: boolean;
  exit(code: number | null): void;
  say(message: unknown): void;
}

function harness(agentTabs?: BrokerAgentTabs) {
  const spawns: Spawn[] = [];
  const reports: BrokerEvent[] = [];
  const timers: Array<{ fn: () => void; cancelled: boolean }> = [];
  const deps: BrokerDeps<string> = {
    spawn(handlers): ControlPanelChild {
      const spawn: Spawn = {
        replies: [],
        events: [],
        refuseEvents: false,
        exit: (code) => handlers.onExit(code),
        say: (message) => handlers.onMessage(message),
      };
      spawns.push(spawn);
      return {
        sendPort(): void {},
        kill(): void {},
        forceKill(): void {},
        ping(): void {},
        sendAppUpdate(): void {},
        sendBrowserReply(id, answer): void {
          spawn.replies.push({ id, ...answer });
        },
        sendBrowserEvent(event): void {
          if (spawn.refuseEvents) throw new Error('channel closed');
          spawn.events.push(event);
        },
        pid: () => 4_242,
      };
    },
    createChannel: () => ({ port1: { close() {} } as BrokerPort, port2: { close() {} } as BrokerPort }),
    sendToRenderer(): void {},
    isRendererAlive: () => true,
    report: (event) => reports.push(event),
    engine(): void {},
    appUpdate(): void {},
    ...(agentTabs === undefined ? {} : { agentTabs }),
    record: () => null,
    now: () => 1_000,
    delay(fn): () => void {
      const timer = { fn, cancelled: false };
      timers.push(timer);
      return () => {
        timer.cancelled = true;
      };
    },
  };
  return {
    deps,
    spawns,
    reports,
    /** Runs the restart timer, and nothing else that is due. */
    restart(): void {
      for (const timer of timers.splice(0)) if (!timer.cancelled) timer.fn();
    },
  };
}

/** Agent tabs that record every call and answer when the test says so. */
function fakeTabs() {
  const calls: Array<{
    id: string;
    request: AgentTabRequest;
    answer(reply: AgentTabReply, admitted?: boolean, tab?: number | null): void;
  }> = [];
  const aborts: string[] = [];
  let gone = 0;
  const tabs: BrokerAgentTabs = {
    call: (id, request) =>
      new Promise((resolve) =>
        calls.push({
          id,
          request,
          answer: (reply, admitted = true, tab = null) => resolve({ reply, admitted, tab }),
        }),
      ),
    abort: (id) => aborts.push(id),
    childGone: () => {
      gone += 1;
    },
    snapshot: () => [],
  };
  return { tabs, calls, aborts, gone: () => gone };
}

const flush = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

const snapshot = (owner = 't-1', conv = 'c1'): AgentTabRequest => ({
  conv,
  mode: 'chat',
  owner,
  gen: 0,
  op: { kind: 'snapshot' },
});
const callOf = (id: string, request: unknown): unknown => ({ type: BROWSER_CALL_MESSAGE, id, request });
const fail = (code: 'no-window' | 'failed' | 'stopped'): AgentTabReply => ({
  ok: false,
  code,
  reason: null,
  page: null,
  walk: null,
});

describe('agent tab calls through the broker', () => {
  it('runs a call of the live child and replies to that child with the same id', async () => {
    const t = fakeTabs();
    const h = harness(t.tabs);
    createControlPanelBroker(h.deps).attach('win');
    h.spawns[0]!.say(callOf('b-1', snapshot()));
    await flush();
    expect(t.calls.map((c) => c.request)).toEqual([snapshot()]);
    t.calls[0]!.answer(fail('stopped'), false);
    await flush();
    expect(h.spawns[0]!.replies).toEqual([{ id: 'b-1', reply: fail('stopped'), admitted: false, tab: null }]);
  });

  it('answers no-window with no agent tabs, and nothing when the tabs throw', async () => {
    const h = harness();
    createControlPanelBroker(h.deps).attach('win');
    h.spawns[0]!.say(callOf('b-1', snapshot()));
    await flush();
    expect(h.spawns[0]!.replies).toEqual([{ id: 'b-1', reply: fail('no-window'), admitted: false, tab: null }]);

    const throwing = harness({
      call: () => Promise.reject(new Error('boom')),
      abort: () => undefined,
      childGone: () => undefined,
      snapshot: () => [],
    });
    createControlPanelBroker(throwing.deps).attach('win');
    throwing.spawns[0]!.say(callOf('b-2', snapshot()));
    await flush();
    expect(throwing.spawns[0]!.replies).toEqual([]);
  });

  it('refuses a call or abort of another shape, and reports it', async () => {
    const t = fakeTabs();
    const h = harness(t.tabs);
    createControlPanelBroker(h.deps).attach('win');
    h.spawns[0]!.say(callOf('b-1', { ...snapshot(), extra: 1 }));
    h.spawns[0]!.say(callOf('b 1', snapshot()));
    h.spawns[0]!.say({ type: BROWSER_ABORT_MESSAGE, id: 'b-1', now: true });
    await flush();
    expect(t.calls).toEqual([]);
    expect(t.aborts).toEqual([]);
    expect(h.spawns[0]!.replies).toEqual([]);
    expect(h.reports.filter((e) => e.type === 'browser-message-ignored')).toHaveLength(3);
  });

  it('hands an abort to the tabs under the id of its call', async () => {
    const t = fakeTabs();
    const h = harness(t.tabs);
    createControlPanelBroker(h.deps).attach('win');
    h.spawns[0]!.say(callOf('b-1', snapshot()));
    h.spawns[0]!.say({ type: BROWSER_ABORT_MESSAGE, id: 'b-1' });
    await flush();
    expect(t.aborts).toEqual([t.calls[0]!.id]);
  });

  it('ends the ops of an exited child, drops its late replies, and keeps the next child apart', async () => {
    const t = fakeTabs();
    const h = harness(t.tabs);
    createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } }).attach('win');
    h.spawns[0]!.say(callOf('b-1', snapshot()));
    await flush();
    h.spawns[0]!.exit(1);
    expect(t.gone()).toBe(1);
    h.restart();
    expect(h.spawns).toHaveLength(2);
    h.spawns[1]!.say(callOf('b-1', snapshot('t-2')));
    await flush();
    expect(t.calls).toHaveLength(2);
    expect(t.calls[1]!.id).not.toBe(t.calls[0]!.id);
    t.calls[0]!.answer(fail('stopped'));
    t.calls[1]!.answer(fail('stopped'));
    await flush();
    expect(h.spawns[0]!.replies).toEqual([]);
    expect(h.spawns[1]!.replies).toEqual([{ id: 'b-1', reply: fail('stopped'), admitted: true, tab: null }]);
    // A stray message of the dead child changes nothing.
    h.spawns[0]!.say(callOf('b-9', snapshot()));
    await flush();
    expect(t.calls).toHaveLength(2);
  });

  it('restarts the child even when the tabs fail to wind down or to give their generations', () => {
    const h = harness({
      call: () => Promise.resolve({ reply: fail('failed'), admitted: true, tab: null }),
      abort: () => undefined,
      childGone: () => {
        throw new Error('boom');
      },
      snapshot: () => {
        throw new Error('boom');
      },
    });
    createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } }).attach('win');
    expect(() => h.spawns[0]!.exit(1)).not.toThrow();
    h.restart();
    expect(h.spawns).toHaveLength(2);
  });

  it("stop generation: tells each new child every conversation's generation before anything else", () => {
    const t = fakeTabs();
    let gens: AgentTabEvent[] = [{ conv: 'c1', kind: 'state', state: 'stopped', gen: 1 }];
    t.tabs.snapshot = () => gens;
    const h = harness(t.tabs);
    const broker = createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } });
    broker.attach('win');
    expect(h.spawns[0]!.events).toEqual(gens);
    gens = [
      { conv: 'c1', kind: 'state', state: 'idle', gen: 1 },
      { conv: 'c2', kind: 'state', state: 'user', gen: 4 },
    ];
    h.spawns[0]!.exit(1);
    h.restart();
    expect(h.spawns[1]!.events).toEqual(gens);
  });

  it('sends tab events to the live child only, and never throws', () => {
    const h = harness(fakeTabs().tabs);
    const broker = createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } });
    const idle: AgentTabEvent = { conv: 'c1', kind: 'state', state: 'idle', gen: 0 };
    broker.sendBrowserEvent(idle);
    broker.attach('win');
    broker.sendBrowserEvent({ conv: 'c1', kind: 'closed', gen: 1, owners: [] });
    expect(h.spawns[0]!.events).toEqual([{ conv: 'c1', kind: 'closed', gen: 1, owners: [] }]);
    h.spawns[0]!.refuseEvents = true;
    expect(() => broker.sendBrowserEvent(idle)).not.toThrow();
    h.spawns[0]!.exit(1);
    broker.sendBrowserEvent(idle);
    h.restart();
    expect(h.spawns[1]!.events).toEqual([]);
  });
});

describe('the whole hop: Control Panel, broker and agent tabs', () => {
  const ok = (): AgentTabReply => ({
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
  });

  function driver(run: (op: AgentTabOp, control: OpControl) => Promise<AgentTabReply>): Driver {
    return {
      start: async () => undefined,
      run,
      message: () => undefined,
      navigationStarted: () => undefined,
      committed: () => undefined,
      loadStopped: () => undefined,
      event: () => undefined,
      dropEvents: () => undefined,
      overdue: () => ({ ok: false, code: 'timeout', reason: null, page: null, walk: null }),
      hurry: () => undefined,
      blocked: () => undefined,
      crashed: () => undefined,
      hideHighlight: () => undefined,
      agentDrives: () => undefined,
    };
  }

  /**
   * MAIN's tab manager with a window that plays the SPA, a broker over it, and a Control Panel per child. A request
   * `throwsOn` takes makes the tabs throw in place of answering.
   */
  function world(
    run: (op: AgentTabOp, control: OpControl) => Promise<AgentTabReply>,
    throwsOn: (request: AgentTabRequest) => boolean = () => false,
  ) {
    const sent: AgentTabMessage[] = [];
    /** The guests the window bound, newest last. */
    const bound: BoundTab[] = [];
    let broker: ControlPanelBroker<string> | null = null;
    let tickets = 0;
    const tabs = createAgentTabs({
      window: () => 'ok',
      send: (message) => {
        sent.push(message);
        if (message.type !== 'open') return;
        queueMicrotask(() => {
          const partition = tabs.takeTicket(message.ticket, { doc: 'd'.repeat(32), floor: 0 });
          if (partition === null) return;
          const tab = tabs.attach(
            1,
            (p) => p === partition,
            () => driver(run),
          );
          if (tab !== null) bound.push(tab);
        });
      },
      emit: (event) => broker?.sendBrowserEvent(event),
      ticket: () => (tickets++).toString(16).padStart(32, '0'),
      clear: async () => undefined,
    });
    /** Every request that reached MAIN's tab manager. */
    const reached: AgentTabRequest[] = [];
    const h = harness({
      call: (id, request) => {
        reached.push(request);
        if (throwsOn(request)) throw new Error('boom');
        return tabs.call(id, request);
      },
      abort: (id) => tabs.abort(id),
      childGone: () => tabs.childGone(),
      snapshot: () => tabs.snapshot(),
    });
    broker = createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } });
    broker.attach('win');
    /**
     * The Control Panel of the newest child: its posts reach the broker, the broker's replies reach it. After `hold()`
     * its posts stay in `transit` until `deliver()` hands them over, one message event each.
     */
    const panel = () => {
      const spawn = h.spawns.at(-1)!;
      const transit: unknown[] = [];
      let holding = false;
      const browser = createPanelBrowser((message) => {
        if (holding) transit.push(message);
        else spawn.say(message);
      });
      const heard: AgentTabEvent[] = [];
      browser.control.onEvent((event) => heard.push(event));
      let replied = 0;
      let told = 0;
      const pump = setInterval(() => {
        for (const { id, reply, admitted, tab } of spawn.replies.slice(replied))
          browser.reply(id, reply, admitted, tab);
        replied = spawn.replies.length;
        for (const event of spawn.events.slice(told)) browser.event(event);
        told = spawn.events.length;
      }, 1);
      const hold = (): void => {
        holding = true;
      };
      const deliver = async (): Promise<void> => {
        holding = false;
        for (const message of transit.splice(0)) {
          spawn.say(message);
          await flush();
        }
      };
      return { browser, heard, transit, hold, deliver, stop: () => clearInterval(pump) };
    };
    return { h, sent, bound, panel, tabs, reached };
  }

  /** The ref's item a grant names, as the host's agent host reads it from the service when it allows the call. */
  function seenOf(service: BrowserService, call: BrowserCall): RefSeen | null {
    if (call.tool !== 'browser_click' && call.tool !== 'browser_type') return null;
    const ref = service.describeRef('c1', call.ref);
    return ref === null ? null : { role: ref.role, name: ref.name };
  }

  /** The host's service over a Control Panel `control`, with one Chat key of conversation c1; `ask` grants, then calls. */
  async function hostOver(control: PanelBrowser['control']) {
    const service = new BrowserService({ dir: join(mkdtempSync(join(tmpdir(), 'mlxbw-')), 'browser'), control });
    const ledger: LedgerAdd[] = [];
    /** Each owner a Stop or close told the host it stopped. */
    const told: string[] = [];
    service.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: (_key, add) => ledger.push(add),
      holdCap: () => undefined,
      stopped: (_key, owner) => told.push(owner),
    });
    await service.fresh();
    const key = service.issueKey('chat')!;
    let calls = 0;
    const say = async (owner: string, call: BrowserCall): Promise<string> => {
      calls += 1;
      const toolCallId = `toolu_${calls}`;
      service.grant(key, {
        toolCallId,
        tool: call.tool,
        sig: callSignature(call),
        origin: 'https://example.com',
        tab: service.refTab('c1'),
        seen: seenOf(service, call),
        owner,
      });
      return (await askBroker({ endpoint: service.endpoint, key }, call, toolCallId)).text;
    };
    const answer = async (owner: string, call: BrowserCall) => parseBrowserResultText(await say(owner, call));
    const ask = async (owner: string, call: BrowserCall): Promise<string | null> => {
      const parsed = await answer(owner, call);
      return parsed === null ? null : parsed.kind === 'error' ? parsed.code : parsed.kind;
    };
    return { service, key, ask, answer, say, ledger, told };
  }

  it('opens a tab and reads it, with state events back at the Control Panel', async () => {
    const w = world(async () => ok());
    const p = w.panel();
    const open: AgentTabRequest = {
      conv: 'c1',
      mode: 'chat',
      owner: 't-1',
      gen: 0,
      op: { kind: 'open', url: 'https://example.com/' },
    };
    expect(await p.browser.control.call('b-1', open)).toEqual({ reply: ok(), admitted: true, tab: 1 });
    expect(await p.browser.control.call('b-2', snapshot())).toEqual({ reply: ok(), admitted: true, tab: 1 });
    await vi.waitFor(() => expect(p.heard).toEqual([{ conv: 'c1', kind: 'state', state: 'driving', gen: 0 }]));
    expect(w.sent.filter((m) => m.type === 'open')).toHaveLength(1);
    p.stop();
  });

  it('R29 R-1: ref past the readers: a click on e1000000, which a snapshot issued, reaches the driver and is answered', async () => {
    const ran: AgentTabOp[] = [];
    const w = world(async (op, control) => {
      ran.push(op);
      // A snapshot of a long conversation, whose allocator started near e999999.
      if (op.kind === 'snapshot') control.next = 1_000_001;
      return ok();
    });
    const p = w.panel();
    const open: AgentTabRequest = {
      conv: 'c1',
      mode: 'chat',
      owner: 't-1',
      gen: 0,
      op: { kind: 'open', url: 'https://example.com/' },
    };
    expect(await p.browser.control.call('b-1', open)).toEqual({ reply: ok(), admitted: true, tab: 1 });
    expect(await p.browser.control.call('b-2', snapshot())).toEqual({ reply: ok(), admitted: true, tab: 1 });
    const click: AgentTabRequest = {
      ...snapshot(),
      op: {
        kind: 'click',
        ref: 1_000_000,
        origin: 'https://example.com',
        tab: 1,
        seen: { role: 'button', name: 'Go' },
      },
    };
    const clicked = p.browser.control.call('b-3', click);
    await vi.waitFor(() => expect(ran.map((op) => op.kind)).toEqual(['open', 'snapshot', 'click']));
    expect(ran[2]).toEqual(click.op);
    expect(await clicked).toEqual({ reply: ok(), admitted: true, tab: 1 });
    p.stop();
  });

  it('leaves the tab idle and kept when the child dies mid-op, and the next child reuses it', async () => {
    let hold: (() => void) | null = null;
    const w = world(async (op, control) => {
      if (op.kind === 'read') {
        await new Promise<void>((resolve) => {
          hold = resolve;
        });
      }
      const gate = control.gate();
      return gate === null ? ok() : fail('stopped');
    });
    const first = w.panel();
    const open: AgentTabRequest = {
      conv: 'c1',
      mode: 'chat',
      owner: 't-1',
      gen: 0,
      op: { kind: 'open', url: 'https://example.com/' },
    };
    expect(await first.browser.control.call('b-1', open)).toEqual({ reply: ok(), admitted: true, tab: 1 });
    const reading = first.browser.control.call('b-2', { ...snapshot(), op: { kind: 'read' } });
    await vi.waitFor(() => expect(hold).not.toBeNull());
    w.h.spawns[0]!.exit(1);
    first.browser.close();
    expect(await reading).toBeNull();
    hold!();
    first.stop();

    w.h.restart();
    const second = w.panel();
    expect(await second.browser.control.call('b-1', snapshot('t-2'))).toEqual({ reply: ok(), admitted: true, tab: 1 });
    expect(w.sent.filter((m) => m.type === 'open')).toHaveLength(1);
    expect(w.sent.filter((m) => m.type === 'state' && m.state === 'idle').length).toBeGreaterThan(0);
    expect(w.h.spawns[0]!.replies.map((r) => r.id)).toEqual(['b-1']);
    second.stop();
  });
  it('Stop stops an owner whose first call waited in MAIN; the host keeps it stopped until it ends; a new owner browses', async () => {
    let hold: (() => void) | null = null;
    const ran: string[] = [];
    const w = world(async (op, control) => {
      ran.push(op.kind);
      if (op.kind === 'read' && hold === null) await new Promise<void>((resolve) => (hold = resolve));
      const gate = control.gate();
      return gate === null ? ok() : fail('stopped');
    });
    const p = w.panel();
    const { service, key, ask } = await hostOver(p.browser.control);
    try {
      const atMain = (owner: string): number =>
        w.reached.filter((r) => r.owner === owner && r.op.kind !== 'release').length;
      const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };

      expect(await ask('t1', { tool: 'browser_open', url: 'https://example.com/' })).toBe('page');
      const reading = ask('t1', { tool: 'browser_read', offset: 0, find: null });
      await vi.waitFor(() => expect(hold).not.toBeNull());
      // t1 ends while its read still runs in MAIN, so t2's first call waits there for the tab.
      service.ownerEnded(key, 't1');
      expect(await reading).toBe('stopped');
      const first = ask('t2', snap);
      await vi.waitFor(() => expect(atMain('t2')).toBe(1));
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      w.tabs.userAction(ticket, 'stop');
      expect(await first).toBe('stopped');
      await vi.waitFor(() => expect(p.heard).toContainEqual({ conv: 'c1', kind: 'stop', gen: 1, owners: ['t2'] }));
      hold!();

      // The host answers t2 itself from now on: its calls no longer reach MAIN.
      expect(await ask('t2', snap)).toBe('stopped');
      expect(await ask('t3', snap)).toBe('page');
      expect(await ask('t2', snap)).toBe('stopped');
      expect(atMain('t2')).toBe(1);
      expect(ran).toEqual(['open', 'read', 'snapshot']);

      service.ownerEnded(key, 't2');
      expect(await ask('t2', snap)).toBe('page');
    } finally {
      p.stop();
      await service.close();
    }
  });

  it('R8 C-1: an open MAIN blocked before it admitted the owner is no tab use: a later Stop leaves that owner browsing', async () => {
    const w = world(async (_op, control) => (control.gate() === null ? ok() : fail('stopped')));
    const p = w.panel();
    const { service, ask, told } = await hostOver(p.browser.control);
    try {
      expect(await ask('run:h1', { tool: 'browser_open', url: 'https://10.0.0.5/admin' })).toBe('blocked');
      expect(await ask('t1', { tool: 'browser_open', url: 'https://example.com/' })).toBe('page');
      // After admission a blocked open is tab use: t1 stays an owner the Stop hits.
      expect(await ask('t1', { tool: 'browser_open', url: 'https://10.0.0.5/admin' })).toBe('blocked');
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      w.tabs.userAction(ticket, 'stop');
      await vi.waitFor(() => expect(p.heard).toContainEqual({ conv: 'c1', kind: 'stop', gen: 1, owners: ['t1'] }));
      expect(told).toEqual(['t1']);
      expect(await ask('t1', { tool: 'browser_snapshot', offset: 0, find: null })).toBe('stopped');
      expect(await ask('run:h1', { tool: 'browser_snapshot', offset: 0, find: null })).toBe('page');
    } finally {
      p.stop();
      await service.close();
    }
  });

  it("R16 M-2: a call MAIN's tabs threw on is no admission: MAIN sends no reply, and a Stop after it leaves the run browsing", async () => {
    const w = world(
      async (_op, control) => (control.gate() === null ? ok() : fail('stopped')),
      (request) => request.owner === 'run:r1' && request.gen === 0,
    );
    const p = w.panel();
    const { service, key, ask, told } = await hostOver(p.browser.control);
    try {
      const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
      expect(await ask('t1', { tool: 'browser_open', url: 'https://example.com/' })).toBe('page');
      service.grant(key, {
        toolCallId: 'toolu_early',
        tool: snap.tool,
        sig: callSignature(snap),
        origin: 'https://example.com',
        tab: service.refTab('c1'),
        seen: null,
        owner: 'run:r1',
      });
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      w.tabs.userAction(ticket, 'stop');
      await vi.waitFor(() => expect(p.heard).toContainEqual({ conv: 'c1', kind: 'stop', gen: 1, owners: ['t1'] }));
      expect(told).toEqual(['t1']);

      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      // The run's call allowed before that Stop reaches MAIN, whose tabs throw on it; only the panel's timer ends it.
      const replies = w.h.spawns[0]!.replies.length;
      const late = askBroker({ endpoint: service.endpoint, key }, snap, 'toolu_early');
      await vi.waitFor(() => expect(w.reached.filter((r) => r.owner === 'run:r1')).toHaveLength(1));
      await vi.advanceTimersByTimeAsync(OP_BUDGET_MS.look + PANEL_WAIT_EXTRA_MS);
      const lateText = (await late).text;
      const mainSent = w.h.spawns[0]!.replies.slice(replies);

      expect(await ask('t2', snap)).toBe('page');
      w.tabs.userAction(ticket, 'stop');
      await vi.waitFor(() =>
        expect(p.heard).toContainEqual({ conv: 'c1', kind: 'stop', gen: 2, owners: ['t1', 't2'] }),
      );
      // MAIN never admitted the run, so the second Stop does not stop it.
      expect(told).toEqual(['t1', 't1', 't2']);
      expect(mainSent).toEqual([]);
      expect(parseBrowserResultText(lateText)).toMatchObject({ kind: 'error', code: 'browser-error' });
      expect(await ask('run:r1', snap)).toBe('page');
      expect(w.reached.filter((r) => r.owner === 'run:r1').map((r) => r.gen)).toEqual([0, 2]);
    } finally {
      vi.useRealTimers();
      p.stop();
      await service.close();
    }
  });

  it("R12 C-1: a run's pause the host handles before MAIN's Stop event keeps the run stopped at the host and at MAIN once it resumes; its end clears both", async () => {
    const w = world(async (_op, control) => (control.gate() === null ? ok() : fail('stopped')));
    const p = w.panel();
    const { service, key, ask, say, told } = await hostOver(p.browser.control);
    try {
      const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
      const acts = (): number =>
        w.reached.filter((r) => r.owner === 'run:r1' && r.op.kind !== 'release' && r.op.kind !== 'end').length;
      expect(await ask('run:r1', { tool: 'browser_open', url: 'https://example.com/' })).toBe('page');
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      w.tabs.userAction(ticket, 'stop');
      // The run pauses before the Stop event reaches the host; the release reaches MAIN after its Stop.
      service.ownerWaits(key, 'run:r1');
      await vi.waitFor(() => expect(p.heard.some((e) => e.kind === 'stop')).toBe(true));
      await vi.waitFor(() => expect(w.reached.some((r) => r.op.kind === 'release')).toBe(true));
      expect(told).toEqual(['run:r1']);
      const before = acts();
      // Resumed, the run has no pause left to answer for it: only the host's own stop does, with no pause reason, and
      // its fresh call never reaches MAIN, which would answer stopped too.
      service.ownerResumes(key, 'run:r1');
      expect(await say('run:r1', snap)).toBe(formatErrorText('stopped'));
      expect(await say('run:r1', snap)).toBe(formatErrorText('stopped'));
      expect(acts()).toBe(before);
      // A call of it that reached MAIN with the new generation is refused there too.
      const atMain = await w.tabs.call('direct-1', {
        conv: 'c1',
        mode: 'chat',
        owner: 'run:r1',
        gen: 1,
        op: { kind: 'snapshot' },
      });
      expect(atMain.reply).toMatchObject({ ok: false, code: 'stopped' });

      service.ownerEnded(key, 'run:r1');
      await vi.waitFor(() => expect(w.reached.some((r) => r.op.kind === 'end')).toBe(true));
      expect(await ask('run:r1', snap)).toBe('page');
    } finally {
      p.stop();
      await service.close();
    }
  });

  it("R12 C-1 sweep: a run's pause the host handles before MAIN's close event keeps the run stopped at the host, saying the tab was closed", async () => {
    const w = world(async (_op, control) => (control.gate() === null ? ok() : fail('stopped')));
    const p = w.panel();
    const { service, key, say, told } = await hostOver(p.browser.control);
    try {
      const acts = (): number =>
        w.reached.filter((r) => r.owner === 'run:r1' && r.op.kind !== 'release' && r.op.kind !== 'end').length;
      const opening: BrowserCall = { tool: 'browser_open', url: 'https://example.com/' };
      expect(parseBrowserResultText(await say('run:r1', opening))?.kind).toBe('page');
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      w.tabs.userAction(ticket, 'close');
      w.bound.at(-1)!.gone();
      service.ownerWaits(key, 'run:r1');
      await vi.waitFor(() => expect(p.heard.some((e) => e.kind === 'closed')).toBe(true));
      await vi.waitFor(() => expect(w.reached.some((r) => r.op.kind === 'release')).toBe(true));
      expect(told).toEqual(['run:r1']);
      const before = acts();
      expect(await say('run:r1', opening)).toBe(formatErrorText('stopped', 'the tab was closed'));
      service.ownerResumes(key, 'run:r1');
      expect(await say('run:r1', opening)).toBe(formatErrorText('stopped', 'the tab was closed'));
      expect(acts()).toBe(before);
      expect(w.sent.filter((m) => m.type === 'open')).toHaveLength(1);
    } finally {
      p.stop();
      await service.close();
    }
  });

  it("Stop cancels a new owner's first call that was still on its way to MAIN", async () => {
    let release: (() => void) | null = null;
    const acted: string[] = [];
    const w = world(async (op, control) => {
      if (op.kind === 'snapshot' && release === null) await new Promise<void>((resolve) => (release = resolve));
      const gate = control.gate();
      if (gate !== null) return fail('stopped');
      acted.push(op.kind);
      return ok();
    });
    const p = w.panel();
    const { service, ask } = await hostOver(p.browser.control);
    try {
      expect(await ask('t1', { tool: 'browser_open', url: 'https://example.com/' })).toBe('page');
      p.hold();
      const first = ask('t2', { tool: 'browser_snapshot', offset: 0, find: null });
      await vi.waitFor(() => expect(p.transit).toHaveLength(1));
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      w.tabs.userAction(ticket, 'stop');
      await vi.waitFor(() => expect(p.heard).toContainEqual({ conv: 'c1', kind: 'stop', gen: 1, owners: ['t1'] }));
      // MAIN gets t2's call after its Stop; the call carries the generation from before, so its op never starts.
      await p.deliver();
      expect(await first).toBe('stopped');
      expect(release).toBeNull();
      expect(acted).toEqual(['open']);
    } finally {
      p.stop();
      await service.close();
    }
  });

  /** A tab whose open loads its address right after the gate, with no await between, as the real driver does. */
  function loadingWorld() {
    const loads: string[] = [];
    const w = world(async (op, control) => {
      if (control.gate() !== null) return fail('stopped');
      if (op.kind === 'open') loads.push(op.url);
      return ok();
    });
    const lastState = (ticket: string) => w.sent.filter((m) => m.type === 'state' && m.ticket === ticket).at(-1);
    return { w, loads, lastState };
  }

  const FIRST: BrowserCall = { tool: 'browser_open', url: 'https://example.com/' };
  const NEXT: BrowserCall = { tool: 'browser_open', url: 'https://example.com/next' };

  it('stop generation: an open the host took before Stop loads nothing once it reaches MAIN, and the tab stays stopped', async () => {
    const { w, loads, lastState } = loadingWorld();
    const p = w.panel();
    const { service, ask } = await hostOver(p.browser.control);
    try {
      expect(await ask('t1', FIRST)).toBe('page');
      p.hold();
      const late = ask('t2', NEXT);
      await vi.waitFor(() => expect(p.transit).toHaveLength(1));
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      w.tabs.userAction(ticket, 'stop');
      await vi.waitFor(() => expect(p.heard.some((e) => e.kind === 'stop')).toBe(true));
      await p.deliver();
      expect(await late).toBe('stopped');
      expect(loads).toEqual([FIRST.url]);
      expect(lastState(ticket)).toMatchObject({ state: 'stopped' });
    } finally {
      p.stop();
      await service.close();
    }
  });

  it('stop generation: a new owner whose call the host took after it heard Stop browses', async () => {
    const { w, loads, lastState } = loadingWorld();
    const p = w.panel();
    const { service, ask } = await hostOver(p.browser.control);
    try {
      expect(await ask('t1', FIRST)).toBe('page');
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      w.tabs.userAction(ticket, 'stop');
      await vi.waitFor(() => expect(p.heard.some((e) => e.kind === 'stop')).toBe(true));
      expect(await ask('t2', NEXT)).toBe('page');
      expect(loads).toEqual([FIRST.url, NEXT.url]);
      expect(w.reached.filter((r) => r.owner === 't2').map((r) => r.gen)).toEqual([1]);
      expect(lastState(ticket)).toMatchObject({ state: 'driving' });
    } finally {
      p.stop();
      await service.close();
    }
  });

  it("stop generation: an open the host took before the tab's close opens no new tab and says the tab was closed", async () => {
    const { w, loads } = loadingWorld();
    const p = w.panel();
    const { service, ask, answer } = await hostOver(p.browser.control);
    try {
      expect(await ask('t1', FIRST)).toBe('page');
      p.hold();
      const late = answer('t2', NEXT);
      await vi.waitFor(() => expect(p.transit).toHaveLength(1));
      // The user closes the tab in the strip: the SPA drops the webview, so its guest goes and its data clears.
      w.tabs.userAction(w.sent.find((m) => m.type === 'open')!.ticket, 'close');
      w.bound.at(-1)!.gone();
      await vi.waitFor(() => expect(p.heard.some((e) => e.kind === 'closed')).toBe(true));
      await p.deliver();
      const parsed = await late;
      expect(parsed?.kind === 'error' ? [parsed.code, parsed.reason] : parsed).toEqual([
        'stopped',
        'the tab was closed',
      ]);
      expect(w.sent.filter((m) => m.type === 'open')).toHaveLength(1);
      expect(loads).toEqual([FIRST.url]);
    } finally {
      p.stop();
      await service.close();
    }
  });

  it("stop generation: a new Control Panel learns each tab's generation, so it browses after a restart", async () => {
    const { w, loads } = loadingWorld();
    const first = w.panel();
    const one = await hostOver(first.browser.control);
    expect(await one.ask('t1', FIRST)).toBe('page');
    w.tabs.userAction(w.sent.find((m) => m.type === 'open')!.ticket, 'stop');
    w.h.spawns[0]!.exit(1);
    first.browser.close();
    first.stop();
    await one.service.close();

    w.h.restart();
    const second = w.panel();
    const two = await hostOver(second.browser.control);
    try {
      // MAIN posts it at the fork, so the child hears it before a session can start.
      await vi.waitFor(() => expect(second.heard).toEqual([{ conv: 'c1', kind: 'state', state: 'idle', gen: 1 }]));
      expect(await two.ask('t2', NEXT)).toBe('page');
      expect(loads).toEqual([FIRST.url, NEXT.url]);
    } finally {
      second.stop();
      await two.service.close();
    }
  });

  const BOOTSTRAP = fileURLToPath(new URL('../../dashboard/src/chat/browser/server-ts-bootstrap.ts', import.meta.url));

  /** The `mlx_browser` the agent starts for one key: `call` writes a `tools/call` frame, `answer` waits for its reply. */
  function mlxBrowser(endpoint: string, key: string) {
    const child = spawn(process.execPath, [BOOTSTRAP], {
      env: {
        PATH: process.env.PATH ?? '/usr/bin:/bin',
        NODE_NO_WARNINGS: '1',
        MLX_BROWSER_ENDPOINT: endpoint,
        MLX_BROWSER_KEY: key,
      },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    child.stdout.setEncoding('utf8').on('data', (d: string) => (stdout += d));
    const exited = new Promise<void>((resolve) => child.on('close', () => resolve()));
    const replyOf = (id: number) =>
      stdout
        .split('\n')
        .filter((line) => line !== '')
        .map((line) => JSON.parse(line) as { id: unknown; result?: { content: Array<{ text: string }> } })
        .find((reply) => reply.id === id);
    let ids = 0;
    return {
      /** `toolCallId` names the grant that allowed this call, as the agent's `_meta` does. */
      call(name: string, args: Record<string, unknown>, toolCallId: string): number {
        ids += 1;
        const params = { name, arguments: args, _meta: { 'x.ai/toolCallId': toolCallId } };
        const frame = { jsonrpc: '2.0', id: ids, method: 'tools/call', params };
        child.stdin.write(`${JSON.stringify(frame)}\n`);
        return ids;
      },
      /** The reply's error code, or its kind when it is no error. */
      async answer(id: number): Promise<string | null> {
        await vi.waitFor(() => expect(replyOf(id)).toBeDefined(), { timeout: 5_000 });
        const parsed = parseBrowserResultText(replyOf(id)!.result!.content[0]!.text);
        return parsed === null ? null : parsed.kind === 'error' ? parsed.code : parsed.kind;
      },
      async end(): Promise<void> {
        child.stdin.end();
        await exited;
      },
      kill: () => child.kill(),
    };
  }

  it('Stop with a call held in Take over, a second owner queued in mlx_browser and a third on its way to MAIN: none runs, the tab shows stopped, a new call browses', async () => {
    const ran: string[] = [];
    const w = world(async (op, control) => {
      ran.push(op.kind);
      return control.gate() === null ? ok() : fail('stopped');
    });
    const p = w.panel();
    const service = new BrowserService({
      dir: join(mkdtempSync(join(tmpdir(), 'mlxbw-')), 'browser'),
      control: p.browser.control,
    });
    const asked = new Map<string, number>();
    const holds: string[] = [];
    service.attach({
      session: (key) => {
        asked.set(key, (asked.get(key) ?? 0) + 1);
        return { conv: 'c1', images: false };
      },
      allowsOpen: () => true,
      ledgerAdd: () => undefined,
      holdCap: (_key, owner, on) => holds.push(`${owner} ${on ? 'held' : 'free'}`),
    });
    await service.fresh();
    // One key runs one call at a time, so the third owner asks with a second key of the same conversation.
    const one = service.issueKey('work')!;
    const two = service.issueKey('work')!;
    let grants = 0;
    const allow = (key: string, owner: string, call: BrowserCall): string => {
      grants += 1;
      const toolCallId = `toolu_${grants}`;
      service.grant(key, {
        toolCallId,
        tool: call.tool,
        sig: callSignature(call),
        origin: 'https://example.com',
        tab: service.refTab('c1'),
        seen: seenOf(service, call),
        owner,
      });
      return toolCallId;
    };
    const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
    const a = mlxBrowser(service.endpoint, one);
    const b = mlxBrowser(service.endpoint, two);
    try {
      const opened = allow(one, 't1', { tool: 'browser_open', url: 'https://example.com/' });
      expect(await a.answer(a.call('browser_open', { url: 'https://example.com/' }, opened))).toBe('page');
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      const lastState = () => w.sent.filter((m) => m.type === 'state' && m.ticket === ticket).at(-1);
      w.tabs.userAction(ticket, 'take-over');
      await vi.waitFor(() => expect(p.heard).toContainEqual({ conv: 'c1', kind: 'state', state: 'user', gen: 0 }));

      const clicked = allow(one, 't1', { tool: 'browser_click', ref: 'e5' });
      const held = a.call('browser_click', { ref: 'e5' }, clicked);
      await vi.waitFor(() => expect(holds).toEqual(['t1 held']), { timeout: 5_000 });
      const looked = allow(one, 'run:r1', snap);
      const booked = asked.get(one)!;
      const queued = a.call('browser_snapshot', {}, looked);
      await vi.waitFor(() => expect(asked.get(one)).toBe(booked + 1), { timeout: 5_000 });
      const third = allow(two, 't3', snap);
      p.hold();
      const transit = b.call('browser_snapshot', {}, third);
      await vi.waitFor(() => expect(p.transit).toHaveLength(1), { timeout: 5_000 });

      w.tabs.userAction(ticket, 'stop');
      await vi.waitFor(() => expect(p.heard).toContainEqual({ conv: 'c1', kind: 'stop', gen: 1, owners: ['t1'] }));
      await p.deliver();
      expect(await a.answer(held)).toBe('stopped');
      expect(await a.answer(queued)).toBe('stopped');
      expect(await b.answer(transit)).toBe('stopped');
      expect(holds).toEqual(['t1 held', 't1 free']);
      expect(ran).toEqual(['open']);
      expect(lastState()).toMatchObject({ state: 'stopped' });
      expect(p.heard.filter((e) => e.kind === 'state').at(-1)).toMatchObject({ state: 'stopped', gen: 1 });

      const fresh = allow(one, 't4', snap);
      expect(await a.answer(a.call('browser_snapshot', {}, fresh))).toBe('page');
      expect(ran).toEqual(['open', 'snapshot']);
      expect(lastState()).toMatchObject({ state: 'driving' });
      expect(w.reached.map((r) => [r.owner, r.op.kind, r.gen])).toEqual([
        ['t1', 'open', 0],
        ['t1', 'click', 0],
        ['t3', 'snapshot', 0],
        ['t4', 'snapshot', 1],
      ]);
      await a.end();
      await b.end();
    } finally {
      a.kill();
      b.kill();
      p.stop();
      await service.close();
    }
  });

  it('T-1: a click whose press went out before Take over tells the model only that and the page it started on, adds nothing to the ledger, and is not sent again at Hand back', async () => {
    // The list the model is shown holds e3, so the click carries the item it saw.
    const pay = { t: 'c', ref: 3, role: 'button', name: 'Pay', hint: null, states: [], value: null, options: null };
    const WALK = {
      doc: '0123456789abcdef',
      vw: 1000,
      vh: 800,
      modal: null,
      cut: false,
      sections: [],
      items: [{ ...pay, more: 0, pos: 'v', sec: 0 }],
    };
    const point = { ok: true, x: 60, y: 20, target: { role: 'button', name: 'Pay' }, next: 9 };
    const pressed: string[] = [];
    let settled: (() => void) | null = null;
    const cdp: Cdp = {
      async send(method, params = {}) {
        if (method === 'Input.dispatchMouseEvent') pressed.push(String(params.type));
        if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
        if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
        if (method === 'Page.getLayoutMetrics') return { cssLayoutViewport: { pageX: 0, pageY: 0 } };
        if (method === 'DOM.getNodeForLocation') return { backendNodeId: 1, frameId: 'main' };
        if (method === 'DOM.resolveNode') return { object: { type: 'object', objectId: 'hit-1' } };
        if (method === 'Runtime.callFunctionOn' && String(params.functionDeclaration).includes('capturedAway')) {
          return { result: { value: false } };
        }
        if (method === 'Runtime.callFunctionOn') return { result: { value: point } };
        if (method !== 'Runtime.evaluate') return {};
        const expression = String(params.expression);
        if (expression.includes('globalThis.__mlx =')) return { result: { value: WALK.doc } };
        if (expression === '__mlx.info()') return { result: { value: { visibility: 'visible', dpr: 1 } } };
        if (expression === '__mlx.releasedAway()') return { result: { value: false } };
        if (expression.startsWith('__mlx.walk(')) {
          return { result: { value: { walk: WALK, next: 9, url: at.url, title: at.title } } };
        }
        if (expression.startsWith('__mlx.point(') || expression.startsWith('__mlx.hits(')) {
          return { result: { value: point } };
        }
        if (expression.startsWith('__mlx.quiet(')) await new Promise<void>((resolve) => (settled = resolve));
        return { result: { value: null } };
      },
      sendNow(method, params) {
        return this.send(method, params);
      },
      ready: async () => undefined,
    };
    const at = { url: 'https://example.com/', title: 'Example' };
    const page: GuestPage = {
      url: () => at.url,
      title: () => at.title,
      loading: () => false,
      load: async () => undefined,
      canGoBack: () => false,
      backUrl: () => null,
      goBack: () => undefined,
    };
    const real = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
    const w = world((op, control) => real.run(op, control));
    const p = w.panel();
    const { service, ask, say, ledger } = await hostOver(p.browser.control);
    try {
      expect(await ask('t1', { tool: 'browser_open', url: 'https://example.com/' })).toBe('page');
      expect(ledger).toEqual([{ url: 'https://example.com/' }]);
      const ticket = w.sent.find((m) => m.type === 'open')!.ticket;
      const clicking = say('t1', { tool: 'browser_click', ref: 'e3' });
      await vi.waitFor(() => expect(settled).not.toBeNull(), { timeout: 5_000 });
      expect(pressed).toEqual(['mouseMoved', 'mousePressed', 'mouseReleased']);
      w.tabs.userAction(ticket, 'take-over');
      at.url = 'https://example.com/account';
      at.title = 'Your account';
      real.navigationStarted();
      real.event({ kind: 'download', file: 'statement.pdf' });
      settled!();
      const text = await clicking;
      expect(parseBrowserResultText(text)).toEqual({
        kind: 'error',
        code: 'sent-taken-over',
        sentence: BROWSER_ERROR_SENTENCES['sent-taken-over'],
        reason: null,
        page: { url: 'https://example.com/', title: 'Example', part: 'no items', lines: [] },
      });
      expect(text).not.toContain('account');
      expect(text).not.toContain('statement');
      expect(ledger).toEqual([{ url: 'https://example.com/' }]);

      w.tabs.userAction(ticket, 'hand-back');
      await vi.waitFor(() => expect(p.heard.at(-1)).toMatchObject({ kind: 'state', state: 'driving' }));
      await flush();
      expect(w.reached.filter((r) => r.op.kind === 'click')).toHaveLength(1);
      expect(pressed).toEqual(['mouseMoved', 'mousePressed', 'mouseReleased']);
    } finally {
      p.stop();
      await service.close();
    }
  });

  it('buffers early mlx-browser-event messages before createDashboardRuntime and drains them before serving ports', () => {
    const panel = readFileSync(fileURLToPath(new URL('../src/control-panel/index.ts', import.meta.url)), 'utf8');
    expect(panel).toContain('const earlyBrowserEvents: AgentTabEvent[] = [];');
    expect(panel).toContain('applyBrowserEvent(browserEvent.event);');
    expect(panel).toContain('earlyBrowserEvents.splice(0);');
    const runtimeAt = panel.indexOf('runtime = createDashboardRuntime(');
    const drainAt = panel.indexOf('for (const event of earlyBrowserEvents.splice(0)) applyBrowserEvent(event);');
    const sessionAt = panel.indexOf('session = createControlPanelSession(');
    expect(runtimeAt).toBeGreaterThan(0);
    expect(drainAt).toBeGreaterThan(runtimeAt);
    expect(sessionAt).toBeGreaterThan(drainAt);
  });

  it('closes local agent tabs before swapping the renderer port on Remote Control switch', () => {
    const main = readFileSync(fileURLToPath(new URL('../src/main/index.ts', import.meta.url)), 'utf8');
    const start = main.indexOf('attachRemoteControlRenderer:');
    const end = main.indexOf('restoreLocalRenderer:', start);
    expect(start).toBeGreaterThan(0);
    expect(end).toBeGreaterThan(start);
    const block = main.slice(start, end);
    const leaveAt = block.indexOf('controlPanel?.setExternalRenderer(true)');
    const swapAt = block.indexOf('broker?.setExternalRenderer(connector)');
    expect(leaveAt).toBeGreaterThan(0);
    expect(swapAt).toBeGreaterThan(leaveAt);
  });

  it('end-to-end: delayed/failed rewind close keeps pendingClose armed despite closed event, then retry close recovers dirty partition', async () => {
    let failClear = true;
    const clearCalls: string[] = [];
    const sent: AgentTabMessage[] = [];
    const bound: BoundTab[] = [];
    let broker: ControlPanelBroker<string> | null = null;
    let tickets = 0;

    const tabs = createAgentTabs({
      window: () => 'ok',
      send: (message) => {
        sent.push(message);
        if (message.type !== 'open') return;
        queueMicrotask(() => {
          const partition = tabs.takeTicket(message.ticket, { doc: 'd'.repeat(32), floor: 0 });
          if (partition === null) return;
          const tab = tabs.attach(
            1,
            (p) => p === partition,
            () => driver(async () => ok()),
          );
          if (tab !== null) bound.push(tab);
        });
      },
      emit: (event) => broker?.sendBrowserEvent(event),
      ticket: () => (tickets++).toString(16).padStart(32, '0'),
      clear: async (partition) => {
        clearCalls.push(partition);
        if (failClear) throw new Error('transient clear failure');
      },
    });

    const h = harness({
      call: (id, request) => tabs.call(id, request),
      abort: (id) => tabs.abort(id),
      childGone: () => tabs.childGone(),
      snapshot: () => tabs.snapshot(),
    });
    broker = createControlPanelBroker(h.deps, { restart: { backoffBaseMs: 10 } });
    broker.attach('win');

    const spawn = h.spawns[0]!;
    const browser = createPanelBrowser((message) => spawn.say(message));
    const heard: AgentTabEvent[] = [];
    browser.control.onEvent((event) => heard.push(event));
    let replied = 0;
    let told = 0;
    const pump = setInterval(() => {
      for (const { id, reply, admitted, tab } of spawn.replies.slice(replied)) browser.reply(id, reply, admitted, tab);
      replied = spawn.replies.length;
      for (const event of spawn.events.slice(told)) browser.event(event);
      told = spawn.events.length;
    }, 1);

    const { service, ask } = await hostOver(browser.control);
    try {
      expect(await ask('t1', { tool: 'browser_open', url: 'https://example.com/' })).toBe('page');
      expect(bound).toHaveLength(1);

      let closeDone = false;
      const closing = service.closeTab('c1').then((result) => {
        closeDone = true;
        return result;
      });
      // MAIN emits `closed` synchronously before guest.gone() resolves, yet closeTab must still wait and NOT confirm.
      await vi.waitFor(() => expect(heard.some((e) => e.kind === 'closed')).toBe(true));
      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(closeDone).toBe(false);
      expect(clearCalls).toEqual([]);

      // Guest destruction runs host.clear(), which fails transiently -> closeTab returns false & leaves pendingClose armed.
      bound[0]!.gone();
      expect(await closing).toBe(false);
      expect(clearCalls).toHaveLength(1);

      // While still failing, snapshot retries close via pendingClose barrier and returns browser-error (never opens or runs snapshot).
      expect(await ask('t2', { tool: 'browser_snapshot', offset: 0, find: null })).toBe('browser-error');
      expect(clearCalls).toHaveLength(2);

      // Once clear succeeds, retry via pendingClose barrier recovers the dirty partition and returns no-tab for snapshot.
      failClear = false;
      expect(await ask('t2', { tool: 'browser_snapshot', offset: 0, find: null })).toBe('no-tab');
      expect(clearCalls).toHaveLength(3);

      // A fresh browser_open now opens a new tab in the recovered partition cleanly.
      expect(await ask('t3', { tool: 'browser_open', url: 'https://example.com/fresh' })).toBe('page');
      expect(bound).toHaveLength(2);
    } finally {
      clearInterval(pump);
      await service.close();
    }
  });

  it('end-to-end: cancelCalls and ownerEnded before vs after input dispatch return stopped vs sent-stopped (with start page)', async () => {
    const pay = { t: 'c', ref: 3, role: 'button', name: 'Pay', hint: null, states: [], value: null, options: null };
    const WALK = {
      doc: '0123456789abcdef',
      vw: 1000,
      vh: 800,
      modal: null,
      cut: false,
      sections: [],
      items: [{ ...pay, more: 0, pos: 'v', sec: 0 }],
    };
    const point = { ok: true, x: 60, y: 20, target: { role: 'button', name: 'Pay' }, next: 9 };

    async function runScenario(
      holdStage: 'pre-act' | 'post-act',
      cancelKind: 'cancelCalls' | 'ownerEnded',
    ): Promise<{ text: string; pressed: string[]; ledger: LedgerAdd[] }> {
      const pressed: string[] = [];
      let stageGate: (() => void) | null = null;
      const at = { url: 'https://example.com/', title: 'Example' };
      const cdp: Cdp = {
        async send(method, params = {}) {
          if (method === 'Input.dispatchMouseEvent') pressed.push(String(params.type));
          if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
          if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
          if (method === 'Page.getLayoutMetrics') {
            if (holdStage === 'pre-act' && stageGate === null) {
              await new Promise<void>((resolve) => {
                stageGate = resolve;
              });
            }
            return { cssLayoutViewport: { pageX: 0, pageY: 0 } };
          }
          if (method === 'DOM.getNodeForLocation') return { backendNodeId: 1, frameId: 'main' };
          if (method === 'DOM.resolveNode') return { object: { type: 'object', objectId: 'hit-1' } };
          if (method === 'Runtime.callFunctionOn' && String(params.functionDeclaration).includes('capturedAway')) {
            return { result: { value: false } };
          }
          if (method === 'Runtime.callFunctionOn') return { result: { value: point } };
          if (method !== 'Runtime.evaluate') return {};
          const expression = String(params.expression);
          if (expression.includes('globalThis.__mlx =')) return { result: { value: WALK.doc } };
          if (expression === '__mlx.info()') return { result: { value: { visibility: 'visible', dpr: 1 } } };
          if (expression === '__mlx.releasedAway()') return { result: { value: false } };
          if (expression.startsWith('__mlx.walk(')) {
            return { result: { value: { walk: WALK, next: 9, url: at.url, title: at.title } } };
          }
          if (expression.startsWith('__mlx.point(') || expression.startsWith('__mlx.hits(')) {
            return { result: { value: point } };
          }
          if (expression.startsWith('__mlx.quiet(') && holdStage === 'post-act') {
            await new Promise<void>((resolve) => {
              stageGate = resolve;
            });
          }
          return { result: { value: null } };
        },
        sendNow(method, params) {
          return this.send(method, params);
        },
        ready: async () => undefined,
      };
      const page: GuestPage = {
        url: () => at.url,
        title: () => at.title,
        loading: () => false,
        load: async () => undefined,
        canGoBack: () => false,
        backUrl: () => null,
        goBack: () => undefined,
      };
      const real = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
      const w = world((op, control) => real.run(op, control));
      const p = w.panel();
      const { service, key, ask, say, ledger } = await hostOver(p.browser.control);
      try {
        expect(await ask('t1', { tool: 'browser_open', url: 'https://example.com/' })).toBe('page');
        const clicking = say('t1', { tool: 'browser_click', ref: 'e3' });
        await vi.waitFor(() => expect(stageGate).not.toBeNull(), { timeout: 5_000 });
        if (holdStage === 'post-act') {
          expect(pressed).toEqual(['mouseMoved', 'mousePressed', 'mouseReleased']);
          at.url = 'https://example.com/paid';
          at.title = 'Paid';
        } else {
          expect(pressed).toEqual([]);
        }
        if (cancelKind === 'cancelCalls') service.cancelCalls(key, 't1');
        else service.ownerEnded(key, 't1');
        // Release the held CDP call so driver checks control.gate() and finishes promptly.
        stageGate!();
        const text = await clicking;
        return { text, pressed, ledger };
      } finally {
        p.stop();
        await service.close();
      }
    }

    // Pre-act cancelCalls: no mouse events sent -> confirmed stopped.
    const pre = await runScenario('pre-act', 'cancelCalls');
    expect(pre.pressed).toEqual([]);
    expect(parseBrowserResultText(pre.text)).toMatchObject({ kind: 'error', code: 'stopped', reason: null });

    // Post-act cancelCalls and ownerEnded: mouse events sent -> sent-stopped with start page, no post-stop URL leaked.
    for (const cancelKind of ['cancelCalls', 'ownerEnded'] as const) {
      const post = await runScenario('post-act', cancelKind);
      expect(post.pressed, cancelKind).toEqual(['mouseMoved', 'mousePressed', 'mouseReleased']);
      expect(parseBrowserResultText(post.text), cancelKind).toEqual({
        kind: 'error',
        code: 'sent-stopped',
        sentence: BROWSER_ERROR_SENTENCES['sent-stopped'],
        reason: null,
        page: { url: 'https://example.com/', title: 'Example', part: 'no items', lines: [] },
      });
      expect(post.text, cancelKind).not.toContain('paid');
      expect(post.ledger, cancelKind).toEqual([{ url: 'https://example.com/' }]);
    }
  });
});
