import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { Window } from 'happy-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { AddressLedger, scanAddresses } from '../../dashboard/src/chat/agent/address-ledger.js';
import { ledgerAdds, type LedgerAdd, readText } from '../../dashboard/src/chat/browser-host/format.js';
import { readAgentTabAnswer, readAgentTabReply } from '../../dashboard/src/chat/browser-host/reply.js';
import { BrowserService } from '../../dashboard/src/chat/browser-host/service.js';
import type { BrowserCall } from '../../dashboard/src/chat/browser/args.js';
import * as wire from '../../dashboard/src/chat/browser/main-wire.js';
import type {
  AgentTabAnswer,
  AgentTabEvent,
  AgentTabOp,
  AgentTabReply,
  AgentTabRequest,
  BrowserControl,
  ReadStep,
  Walk,
  WalkItem,
} from '../../dashboard/src/chat/browser/main-wire.js';
import {
  BROWSER_ERROR_SENTENCES,
  coveredReason,
  formatErrorText,
  isBrowserReason,
  TAB_CLOSED_REASON,
  TAB_REPLACED_REASON,
} from '../../dashboard/src/chat/browser/result-text.js';
import {
  AGENT_TAB_MESSAGE,
  applyAgentTabMessage,
  onAgentTab,
  showAgentTab,
  webPaneSnapshot,
} from '../../dashboard/ui/src/lib/web-view.js';
import { readAgentTabRequest } from '../src/control-panel/browser-messages.js';
import {
  blockReason,
  type Cdp,
  captureWithin,
  CLICK_ELSEWHERE_REASON,
  coveredText,
  createDriver,
  debuggerCdp,
  type Driver,
  type GuestPage,
  KEY_ELSEWHERE_REASON,
  netError,
  type OpControl,
  OPTIONS_ALIKE_REASON,
  PAGE_CAPS,
  PAGE_MOVED_REASON,
  SENT_CRASH_REASON,
  SENT_TIMEOUT_REASON,
  TAB_IN_APP_REASON,
  TEXT_NOT_TAKEN_REASON,
  textTooLongReason,
  textTooShortReason,
} from '../src/main/agent-tabs/driver.js';
import { KEY_TABLE, keyEvents } from '../src/main/agent-tabs/keys.js';
import * as limits from '../src/main/agent-tabs/limits.js';
import { type Measure, type PageAgent, type PageRead, pageAgent } from '../src/main/agent-tabs/page-agent.js';
import { createPeekLink, type PeekLink } from '../src/main/agent-tabs/peek-link.js';
import {
  admit,
  type AgentTabMessage,
  type BoundTab,
  createAgentTabs,
  createAttachQueue,
  handBack,
  ownerState,
  endOwner,
  pickEvictable,
  stopAll,
  takeOver,
} from '../src/main/agent-tabs/tabs.js';
import { PREVIEW_PARTITION } from '../src/main/preview.js';
import {
  agentMenu,
  agentPartition,
  agentPopup,
  applyAttachPlan,
  attachPlan,
  classifyAgentNavigation,
  DEV_PARTITION,
  isAgentPartition,
  WEB_PARTITION,
  webContextMenu,
  type WebMenuInput,
  webviewDevTools,
} from '../src/main/window-policy.js';

afterEach(() => {
  vi.useRealTimers();
});

describe('agent URL policy', () => {
  const table: [string, 'chat' | 'work', string][] = [
    ['https://github.com/login', 'chat', 'allow'],
    ['https://github.com/login', 'work', 'allow'],
    ['http://example.com/', 'chat', 'not-https'],
    ['http://example.com/', 'work', 'not-https'],
    ['http://localhost:5173/', 'chat', 'local'],
    ['http://localhost:5173/', 'work', 'allow'],
    ['https://127.0.0.1:8443/', 'work', 'allow'],
    ['http://[::1]:3000/', 'work', 'allow'],
    ['http://[::1]:3000/', 'chat', 'local'],
    ['https://10.0.0.1/', 'work', 'local'],
    ['https://172.16.4.2/', 'chat', 'local'],
    ['https://172.32.0.1/', 'chat', 'allow'],
    ['https://192.168.1.1/', 'chat', 'local'],
    ['https://169.254.169.254/', 'work', 'local'],
    ['https://100.64.0.1/', 'chat', 'local'],
    ['https://0.0.0.0/', 'chat', 'local'],
    ['https://224.0.0.1/', 'chat', 'local'],
    ['https://8.8.8.8/', 'chat', 'allow'],
    ['https://[fd00::1]/', 'chat', 'local'],
    ['https://[fe80::1]/', 'work', 'local'],
    ['https://[::]/', 'chat', 'local'],
    ['https://[::ffff:192.168.0.1]/', 'chat', 'local'],
    ['https://[64:ff9b::a00:1]/', 'chat', 'local'],
    ['https://[2002:c0a8:101::1]/', 'chat', 'local'],
    ['https://[2606:4700::1111]/', 'chat', 'allow'],
    ['https://intranet/', 'chat', 'local'],
    ['https://printer.local/', 'work', 'local'],
    ['https://nas.lan/', 'chat', 'local'],
    ['https://router.home.arpa/', 'chat', 'local'],
    ['https://svc.internal/', 'chat', 'local'],
    ['https://0x7f.1/', 'chat', 'local'],
    ['https://2130706433/', 'chat', 'local'],
    ['javascript:alert(1)', 'work', 'not-web'],
    ['data:text/html,hi', 'chat', 'not-web'],
    ['file:///etc/hosts', 'work', 'not-web'],
    ['app://mlx/index.html', 'chat', 'not-web'],
    ['preview://abc/', 'chat', 'not-web'],
    ['blob:https://github.com/x', 'chat', 'not-web'],
    ['about:blank', 'chat', 'not-web'],
    ['not a url', 'chat', 'not-web'],
  ];
  for (const [url, mode, verdict] of table) {
    it(`${mode} ${url} → ${verdict}`, () => {
      expect(classifyAgentNavigation(url, mode)).toBe(verdict);
    });
  }
});

describe('agent partition and attach', () => {
  it('names one in-memory session per conversation', () => {
    const hash = createHash('sha256').update('conv-1').digest('hex').slice(0, 16);
    expect(agentPartition('conv-1')).toBe(`agent-${hash}`);
    expect(agentPartition('conv-1')).toBe(agentPartition('conv-1'));
    expect(agentPartition('conv-2')).not.toBe(agentPartition('conv-1'));
    expect(agentPartition('conv-1').startsWith('persist:')).toBe(false);
    expect(isAgentPartition(agentPartition('x'))).toBe(true);
    expect(isAgentPartition(WEB_PARTITION)).toBe(false);
  });

  it('keeps DevTools closed to agent tabs unless MLX_DEVTOOLS', () => {
    expect(webviewDevTools(agentPartition('a'), false)).toBe(false);
    expect(webviewDevTools(agentPartition('a'), true)).toBe(true);
    expect(webviewDevTools(DEV_PARTITION, false)).toBe(true);
  });

  const ticket = 'ab'.repeat(16);
  const known = (t: string): string | null => (t === ticket ? agentPartition('c') : null);

  it('gives a pending ticket its conversation session, and refuses any other ticket', () => {
    expect(attachPlan({ src: 'about:blank', partition: `agent:${ticket}` }, known, () => false)).toEqual({
      kind: 'agent',
      ticket,
      partition: agentPartition('c'),
    });
    expect(attachPlan({ src: 'about:blank', partition: `agent:${'cd'.repeat(16)}` }, known, () => false)).toEqual({
      kind: 'refuse',
    });
    expect(attachPlan({ src: 'about:blank', partition: 'agent:BOGUS' }, known, () => false)).toEqual({
      kind: 'refuse',
    });
    expect(attachPlan({ src: 'https://github.com/', partition: `agent:${ticket}` }, known, () => false)).toEqual({
      kind: 'refuse',
    });
  });

  it('ignores what other tabs ask for and gives each the session its address earns', () => {
    expect(attachPlan({ src: 'https://github.com/', partition: 'persist:anything' }, known, () => false)).toEqual({
      kind: 'page',
      partition: WEB_PARTITION,
    });
    expect(attachPlan({ src: 'http://localhost:3000/', partition: agentPartition('c') }, known, () => false)).toEqual({
      kind: 'page',
      partition: DEV_PARTITION,
    });
    expect(attachPlan({ src: 'file:///etc/hosts' }, known, () => false)).toEqual({ kind: 'refuse' });
  });

  it('sets the session in prefs and params for every kind, and dialogs off for agent tabs', () => {
    const plans = [
      attachPlan({ src: 'https://github.com/' }, known, () => false),
      attachPlan({ src: 'http://localhost:3000/' }, known, () => false),
      attachPlan({ src: 'preview://0f8fad5b-d9cb-469f-a165-70867728950e/' }, known, () => true),
      attachPlan({ src: 'about:blank', partition: `agent:${ticket}` }, known, () => false),
    ];
    const partitions = [WEB_PARTITION, DEV_PARTITION, PREVIEW_PARTITION, agentPartition('c')];
    plans.forEach((plan, i) => {
      if (plan.kind === 'refuse') throw new Error(`refused ${i}`);
      const prefs: { partition?: string; devTools?: boolean; disableDialogs?: boolean } = {};
      const params: { partition?: string } = { partition: 'persist:asked' };
      applyAttachPlan(plan, prefs, params, false);
      expect(prefs.partition).toBe(partitions[i]);
      expect(params.partition).toBe(partitions[i]);
      expect(prefs.disableDialogs).toBe(plan.kind === 'agent' ? true : undefined);
    });
  });

  it('pairs a guest with the pending ticket only when it is in the ticket session and was made for its claim', () => {
    const queue = createAttachQueue();
    const claim = { doc: 'd'.repeat(32), floor: 4 };
    expect(queue.begin({ ticket, partition: 'agent-1111111111111111', conv: 'c' })).toBe(true);
    expect(queue.begin({ ticket: 'cd'.repeat(16), partition: 'agent-2222222222222222', conv: 'd' })).toBe(false);
    expect(queue.pair(5, () => true)).toBeNull();
    expect(queue.take('cd'.repeat(16), claim)).toBeNull();
    expect(queue.take(ticket, claim)).toBe('agent-1111111111111111');
    expect(queue.take(ticket, claim)).toBeNull();
    expect(queue.pair(5, (partition) => partition === WEB_PARTITION)).toBeNull();
    expect(queue.pair(4, () => true)).toBeNull();
    expect(queue.pending()?.ticket).toBe(ticket);
    expect(queue.pair(5, (partition) => partition === 'agent-1111111111111111')?.conv).toBe('c');
    expect(queue.pending()).toBeNull();
  });

  it('offers an agent tab no way out to the browser and no Inspect', () => {
    const none = {
      canUndo: false,
      canRedo: false,
      canCut: false,
      canCopy: false,
      canPaste: false,
      canSelectAll: false,
    };
    const input: WebMenuInput = {
      linkURL: 'https://github.com/x',
      srcURL: '',
      mediaType: 'none',
      isEditable: false,
      selectionText: '',
      editFlags: none,
      canGoBack: true,
      canGoForward: false,
      devtools: false,
      kind: 'agent',
    };
    const actions = webContextMenu(input).map((item) => (item === 'separator' ? '-' : item.action));
    expect(actions).toEqual(['copy-link', '-', 'back', 'forward', 'reload', '-', 'copy-page']);
  });
});

describe('P-3: a pop-up of an agent tab', () => {
  /** The window-open details Electron 45 gives for a form submit with target=_blank (R7 probe p3). */
  const postForm = {
    url: 'https://shop.example/pay',
    frameName: '',
    features: '',
    disposition: 'foreground-tab',
    postBody: {
      contentType: 'application/x-www-form-urlencoded',
      data: [{ type: 'rawData', bytes: Buffer.from('amount=42') }],
    },
  };
  const getForm = {
    url: 'https://shop.example/search?q=cats',
    frameName: '',
    features: '',
    disposition: 'foreground-tab',
  };

  it('P-3: a form POST to a new window is refused, never loaded here as a GET without its body', () => {
    expect(agentPopup(postForm, 'chat')).toBe('form');
    expect(agentPopup({ ...postForm, url: 'http://127.0.0.1:3000/pay' }, 'work')).toBe('form');
  });

  it('P-3: a link or GET form to a new window opens here when the policy allows its address', () => {
    expect(agentPopup(getForm, 'chat')).toBe('load');
    expect(agentPopup({ ...getForm, postBody: null }, 'chat')).toBe('load');
    expect(agentPopup({ ...getForm, url: 'http://example.com/' }, 'chat')).toBe('refused');
    expect(agentPopup({ ...getForm, url: 'http://127.0.0.1:3000/' }, 'work')).toBe('load');
  });
});

describe('owner sets', () => {
  it('drives for two owners, stops both, and drives again for a third', () => {
    const s = ownerState();
    expect(admit(s, 't1')).toEqual({ kind: 'go', front: true });
    expect(admit(s, 't1')).toEqual({ kind: 'go', front: false });
    expect(admit(s, 't2')).toEqual({ kind: 'go', front: true });
    expect(s.state).toBe('driving');
    stopAll(s);
    expect(s.state).toBe('stopped');
    expect(admit(s, 't1')).toEqual({ kind: 'stopped' });
    expect(admit(s, 't2')).toEqual({ kind: 'stopped' });
    expect(admit(s, 't3')).toEqual({ kind: 'go', front: true });
    expect(s.state).toBe('driving');
    endOwner(s, 't1');
    endOwner(s, 't2');
    expect(s.state).toBe('driving');
    endOwner(s, 't3');
    expect(s.state).toBe('idle');
    expect(admit(s, 't1')).toEqual({ kind: 'go', front: true });
  });

  it('goes back to stopped when the last active owner ends before the stopped ones, and keeps Take over', () => {
    const s = ownerState();
    admit(s, 'A');
    admit(s, 'B');
    stopAll(s);
    admit(s, 'C');
    expect(s.state).toBe('driving');
    endOwner(s, 'C');
    expect(s.state).toBe('stopped');
    endOwner(s, 'A');
    expect(s.state).toBe('stopped');
    endOwner(s, 'B');
    expect(s.state).toBe('idle');
    admit(s, 'A');
    stopAll(s);
    admit(s, 'C');
    takeOver(s);
    endOwner(s, 'C');
    expect(s.state).toBe('user');
  });

  it('holds a new owner while the user has the tab, and hands back', () => {
    const s = ownerState();
    admit(s, 't1');
    takeOver(s);
    expect(admit(s, 't2')).toEqual({ kind: 'held' });
    expect(s.state).toBe('user');
    expect([...s.owners]).toEqual(['t1', 't2']);
    handBack(s);
    expect(s.state).toBe('driving');
    expect(admit(s, 't2')).toEqual({ kind: 'go', front: false });
  });

  it('hands back to stopped when every owner was stopped, to idle when none is left', () => {
    const s = ownerState();
    admit(s, 't1');
    stopAll(s);
    takeOver(s);
    handBack(s);
    expect(s.state).toBe('stopped');
    endOwner(s, 't1');
    takeOver(s);
    handBack(s);
    expect(s.state).toBe('idle');
  });

  it('closes the least recently used idle or stopped tab that is not busy', () => {
    const tabs = [
      { id: 'a', state: 'driving' as const, usedAt: 1, busy: false },
      { id: 'b', state: 'idle' as const, usedAt: 5, busy: false },
      { id: 'c', state: 'stopped' as const, usedAt: 3, busy: false },
      { id: 'd', state: 'idle' as const, usedAt: 2, busy: true },
    ];
    expect(pickEvictable(tabs)?.id).toBe('c');
    expect(pickEvictable(tabs.filter((tab) => tab.id !== 'b' && tab.id !== 'c'))).toBeNull();
  });
});

describe('keys', () => {
  it('sends the CDP key codes of the table', () => {
    const codes = Object.fromEntries(Object.entries(KEY_TABLE).map(([name, k]) => [name, k.windowsVirtualKeyCode]));
    expect(codes).toEqual({
      Enter: 13,
      Escape: 27,
      Tab: 9,
      'Shift+Tab': 9,
      ArrowLeft: 37,
      ArrowUp: 38,
      ArrowRight: 39,
      ArrowDown: 40,
      PageUp: 33,
      PageDown: 34,
      End: 35,
      Home: 36,
      Backspace: 8,
      Space: 32,
    });
    expect(Object.keys(KEY_TABLE).sort()).toEqual([...wire.BROWSER_KEYS].sort());
    expect(keyEvents('Enter')).toEqual([
      { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, modifiers: 0, text: '\r' },
      { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, modifiers: 0 },
    ]);
    expect(keyEvents('Space')[0]).toMatchObject({ key: ' ', code: 'Space', text: ' ' });
    expect(keyEvents('Shift+Tab')[0]).toMatchObject({ key: 'Tab', modifiers: 8 });
    expect(keyEvents('Escape')[0]).not.toHaveProperty('text');
  });
});

describe('limits and words shared with the Control Panel', () => {
  it('equal the wire contract', () => {
    expect(limits.AGENT_TAB_ID_MAX_CHARS).toBe(wire.AGENT_TAB_ID_MAX_CHARS);
    expect(limits.OP_BUDGET_MS).toEqual(wire.OP_BUDGET_MS);
    expect(limits.WALK_ITEMS_MAX).toBe(wire.WALK_ITEMS_MAX);
    expect(limits.WALK_SECTIONS_MAX).toBe(wire.WALK_SECTIONS_MAX);
    expect(limits.READ_STEPS_MAX).toBe(wire.READ_STEPS_MAX);
    expect(limits.READ_CHARS_MAX).toBe(wire.READ_CHARS_MAX);
    expect(limits.READ_WALK_MS).toBeLessThan(limits.CDP_COMMAND_MS);
    expect(limits.SHOT_MAX_BYTES).toBe(wire.SHOT_MAX_BYTES);
    expect(limits.REPLY_MAX_CHARS).toBe(wire.REPLY_MAX_CHARS);
  });

  it('writes a covered reason as the Control Panel does, which shows it, for every name a cover can have', () => {
    const cases: [number, string, string][] = [
      [5, 'button', 'Accept all'],
      [7, 'dialog', ''],
      [4, 'button', 'Pay now'],
      [8, 'button', '確認 する'],
      [6, 'link', 'say "hi" \\ there'],
      // Past the line's 80 characters, or with characters the line leaves out: the cut, cleaned form.
      [9, 'link', `line one [e5] button "x"${'y'.repeat(176)}`],
      [3, 'password', 'Pass\u200Bword'],
      [2, 'clickable', '🙂'.repeat(100)],
      [1, 'button', `${'a'.repeat(199)}\ud83d`],
      [10, 'clickable', '\u200B'],
      // A-3: every white space the Control Panel turns into one space, the narrow, thin and ideographic ones too.
      [11, 'button', 'Pay\u202Fnow'],
      [12, 'link', '10\u2009000 items'],
      [13, 'button', '\u3000確認\u3000する\u3000'],
      [14, 'button', '\u1680a\u2000b\u200Ac\u205Fd'],
    ];
    for (const [ref, role, name] of cases) {
      const reason = coveredText(ref, role, name);
      expect(reason, JSON.stringify(name)).toBe(coveredReason(ref, role, name));
      expect(isBrowserReason('not-clickable', reason), JSON.stringify(name)).toBe(true);
    }
  });

  it('words every blocked reason as the Control Panel reads it', () => {
    for (const why of ['not-https', 'local', 'not-web'] as const)
      expect(isBrowserReason('blocked', blockReason(why))).toBe(true);
  });

  it('reads a net error name, else ERR_FAILED', () => {
    expect(netError({ code: 'ERR_NAME_NOT_RESOLVED' })).toBe('ERR_NAME_NOT_RESOLVED');
    expect(netError({ code: 'ERR_bad' })).toBe('ERR_FAILED');
    expect(netError(new Error('x'))).toBe('ERR_FAILED');
    expect(netError(null)).toBe('ERR_FAILED');
  });
});

/**
 * The item the fake debuggers list as e3 and measure as the target of a click, and the field their type answers for:
 * a click or type carries the role and name the model was shown.
 */
const GO = { role: 'button', name: 'Go' };
const PREVIEW = { role: 'button', name: 'Preview' };
const SEARCH = { role: 'textbox', name: 'Search' };

/** The role and name a list item shows, as a click or type carries them. */
function seenOf(item: { role: string; name: string }): { role: string; name: string } {
  return { role: item.role, name: item.name };
}

const DOC = '0123456789abcdef';
const WALK: Walk = { doc: DOC, vw: 1000, vh: 800, modal: null, cut: false, sections: [], items: [] };

function fakePage(over: Partial<GuestPage> = {}): GuestPage {
  return {
    url: () => 'https://example.com/',
    title: () => 'Example',
    loading: () => false,
    load: async () => undefined,
    canGoBack: () => false,
    backUrl: () => null,
    goBack: () => undefined,
    ...over,
  };
}

/** A debugger that answers the page agent calls; `Page.captureScreenshot` answers when the test says. */
function fakeCdp() {
  const calls: string[] = [];
  const shots: Array<(value: unknown) => void> = [];
  const cdp: Cdp = {
    send(method, params = {}) {
      calls.push(method);
      switch (method) {
        case 'Page.getFrameTree':
          return Promise.resolve({ frameTree: { frame: { id: 'main' } } });
        case 'Page.createIsolatedWorld':
          return Promise.resolve({ executionContextId: 7 });
        case 'Page.getLayoutMetrics':
          return Promise.resolve({ cssVisualViewport: { pageX: 0, pageY: 0, clientWidth: 1000, clientHeight: 800 } });
        case 'Page.captureScreenshot':
          return new Promise((resolve) => shots.push(resolve));
        case 'Runtime.evaluate': {
          const expression = String(params.expression);
          if (expression.includes('globalThis.__mlx =')) return Promise.resolve({ result: { value: DOC } });
          if (expression === '__mlx.info()') {
            return Promise.resolve({
              result: { value: { visibility: 'visible', hasFocus: false, vw: 1000, vh: 800, dpr: 2 } },
            });
          }
          if (expression.startsWith('__mlx.walk(')) {
            return Promise.resolve({
              result: { value: { walk: WALK, next: 9, url: 'https://example.com/', title: 'Example' } },
            });
          }
          return Promise.resolve({ result: { value: null } });
        }
        default:
          return Promise.resolve({});
      }
    },
    sendNow(method, params) {
      return this.send(method, params);
    },
    ready: async () => undefined,
  };
  return { cdp, calls, shots };
}

function fakeControl(over: Partial<OpControl> = {}): OpControl {
  return {
    gate: () => null,
    acted: () => undefined,
    hurried: () => false,
    action: () => undefined,
    focus: async () => null,
    keyDone: () => undefined,
    deadline: Date.now() + 10_000,
    next: 1,
    ...over,
  };
}

describe('screenshot of a covered tab', () => {
  it('answers covered when the capture does not come back, and drops the late result', async () => {
    vi.useFakeTimers();
    const { cdp, shots } = fakeCdp();
    let answer: { data: string } | null | undefined;
    void captureWithin(cdp, {}, 2_000).then((value) => {
      answer = value;
    });
    await vi.advanceTimersByTimeAsync(1_999);
    expect(answer).toBeUndefined();
    await vi.advanceTimersByTimeAsync(1);
    expect(answer).toBeNull();
    shots[0]!({ data: 'late' });
    await vi.advanceTimersByTimeAsync(0);
    expect(answer).toBeNull();
  });

  it('replies hidden with the covered reason, and the next ops still work', async () => {
    vi.useFakeTimers();
    const { cdp, shots, calls } = fakeCdp();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run({ kind: 'screenshot' }, fakeControl());
    await vi.advanceTimersByTimeAsync(2_000);
    const reply = await pending;
    expect(reply).toMatchObject({ ok: false, code: 'hidden', reason: 'the tab is covered', walk: null });
    expect(calls).toContain('Overlay.hideHighlight');
    expect(calls.indexOf('Overlay.hideHighlight')).toBeLessThan(calls.indexOf('Page.captureScreenshot'));
    shots[0]!({ data: 'late' });
    const control = fakeControl();
    const next = driver.run({ kind: 'snapshot' }, control);
    await vi.advanceTimersByTimeAsync(0);
    expect(await next).toMatchObject({ ok: true, walk: WALK });
    expect(control.next).toBe(9);
    const shot = driver.run({ kind: 'screenshot' }, fakeControl());
    await vi.advanceTimersByTimeAsync(0);
    shots[1]!({ data: 'AAAA' });
    expect(await shot).toMatchObject({ ok: true, image: { data: 'AAAA', width: 1000, height: 800 } });
  });
});

/**
 * A debugger like {@link fakeCdp} whose answers the test can hold: `hold(match)` keeps the next command `match` takes
 * until the returned release runs. Each page agent install is a new document. A target is measured as `point`. A real
 * key's focus check finds the element `keyTarget` (an object id, or null for none) with the shadow roots `shadowRoots`;
 * a read gets `read`.
 */
function heldCdp(
  answers: {
    point?: unknown;
    hits?: unknown;
    /** The frame Chromium's hit test finds the target in. */
    hitFrame?: string;
    /** The frame of the focused element `keyTarget` names, when it is in a same-origin frame. */
    keyFrame?: string;
    keyTarget?: string | null;
    /** Where the focus is against the element `keyTarget` named; the test changes it as the page moves the focus. */
    keyStill?: 'focused' | 'blurred' | 'moved';
    shadowRoots?: string[];
    /** The page agent's read of the document it runs in; its address and title default to the fake page's. */
    read?: { steps: ReadStep[]; cut?: boolean; url?: string; title?: string };
    /** What a key as page events did. */
    pageKey?: { done: string };
    /** The page error a quiet answers with, read when its answer goes. */
    quietError?: string;
    /** The document's address and title, as a walk reads them when it runs. */
    page?: { url: string; title: string };
  } = {},
) {
  const sent: Array<{ method: string; params: Record<string, unknown> }> = [];
  const holds: Array<{ match: (method: string, params: Record<string, unknown>) => boolean; until: Promise<void> }> =
    [];
  let docs = 0;
  const point = { ok: true, x: 60, y: 20, target: { role: 'button', name: 'Go' }, next: 9 };
  const answer = (method: string, params: Record<string, unknown>): unknown => {
    if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
    if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
    if (method === 'Page.getLayoutMetrics') {
      const view = { pageX: 0, pageY: 0, clientWidth: 1000, clientHeight: 800 };
      return { cssLayoutViewport: view, cssVisualViewport: view };
    }
    if (method === 'Page.captureScreenshot') return { data: 'AAAA' };
    if (method === 'DOM.getNodeForLocation') return { backendNodeId: 1, frameId: answers.hitFrame ?? 'main' };
    if (method === 'DOM.resolveNode') return { object: { type: 'object', objectId: 'hit-1' } };
    if (method === 'Runtime.callFunctionOn' && String(params.functionDeclaration).includes('frameElement')) {
      return answers.keyFrame === undefined ? { result: { value: null } } : { result: { objectId: 'frame-el' } };
    }
    if (method === 'Runtime.callFunctionOn' && String(params.functionDeclaration).includes('capturedAway')) {
      return { result: { value: false } };
    }
    if (method === 'Runtime.callFunctionOn') return { result: { value: answers.hits ?? point } };
    if (method === 'DOM.describeNode' && params.objectId === 'frame-el') return { node: { frameId: answers.keyFrame } };
    if (method === 'DOM.describeNode') {
      return { node: { shadowRoots: (answers.shadowRoots ?? []).map((type) => ({ shadowRootType: type })) } };
    }
    // The page agent names no element that may hold a closed shadow root for a key as page events.
    if (method === 'Runtime.getProperties' && params.objectId === 'hosts-1') {
      return { result: [{ name: 'length', value: { type: 'number', value: 0 } }] };
    }
    if (method !== 'Runtime.evaluate') return {};
    const expression = String(params.expression);
    if (expression.includes('globalThis.__mlx =')) {
      docs += 1;
      return { result: { value: `doc-${docs}` } };
    }
    if (expression === '__mlx.info()') return { result: { value: { visibility: 'visible', dpr: 1 } } };
    if (expression.startsWith('__mlx.point(')) return { result: { value: answers.point ?? point } };
    if (expression.startsWith('__mlx.hits(')) return { result: { value: answers.hits ?? point } };
    if (expression.startsWith('__mlx.type(')) {
      return { result: { value: { ok: true, picked: null, target: { role: 'textbox', name: 'Search' } } } };
    }
    if (expression === '__mlx.read()') {
      if (answers.read === undefined) return { result: { value: null } };
      const read = { url: 'https://example.com/', title: 'Example', cut: false, ...answers.read };
      return { result: { value: { ...read, doc: `doc-${docs}` } } };
    }
    if (expression.startsWith('__mlx.keyTarget(')) {
      const id = answers.keyTarget === undefined ? 'focus-1' : answers.keyTarget;
      return id === null ? { result: { value: null } } : { result: { objectId: id } };
    }
    if (expression === '__mlx.keyStill()') return { result: { value: answers.keyStill ?? 'focused' } };
    if (expression.startsWith('__mlx.keyHosts(')) return { result: { objectId: 'hosts-1' } };
    if (expression === '__mlx.releasedAway()') return { result: { value: false } };
    if (expression.startsWith('__mlx.pageKey(')) return { result: { value: answers.pageKey ?? { done: 'keys' } } };
    if (expression.startsWith('__mlx.quiet(') && answers.quietError !== undefined) {
      return { exceptionDetails: { text: answers.quietError } };
    }
    return { result: { value: null } };
  };
  /** A walk runs in the page when it is sent; its answer may come later, about a document that is gone. */
  const walkOf = (): unknown => {
    const page = answers.page ?? { url: 'https://example.com/', title: 'Example' };
    return { result: { value: { walk: { ...WALK, doc: `doc-${docs}` }, next: 9, ...page } } };
  };
  const cdp: Cdp = {
    async send(method, params = {}) {
      sent.push({ method, params });
      const walked = method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');
      const ran = walked ? walkOf() : null;
      const at = holds.findIndex((h) => h.match(method, params));
      if (at !== -1) await holds.splice(at, 1)[0]!.until;
      return walked ? ran : answer(method, params);
    },
    sendNow(method, params) {
      return this.send(method, params);
    },
    ready: async () => undefined,
  };
  const hold = (match: (method: string, params: Record<string, unknown>) => boolean): (() => void) => {
    let release!: () => void;
    holds.push({ match, until: new Promise((resolve) => (release = resolve)) });
    return () => release();
  };
  const was = (method: string, type?: string): boolean =>
    sent.some((s) => s.method === method && (type === undefined || s.params.type === type));
  return { cdp, sent, hold, was };
}

/** `Runtime.getProperties` of the list `keyHosts` gave: one object per element, then its length. */
function listedHosts(list: readonly unknown[]) {
  const indexes = list.map((_el, i) => ({ name: String(i), value: { type: 'object', objectId: `host-${i}` } }));
  return { result: [...indexes, { name: 'length', value: { type: 'number', value: list.length } }] };
}

const isInfo = (method: string, params: Record<string, unknown>): boolean =>
  method === 'Runtime.evaluate' && params.expression === '__mlx.info()';

describe('a look checks control again before it answers', () => {
  const isLayout = (method: string): boolean => method === 'Page.getLayoutMetrics';
  const isRead = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && params.expression === '__mlx.read()';
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');

  it('takes no screenshot when Take over lands while the layout is read', async () => {
    const { cdp, sent, hold, was } = heldCdp();
    const release = hold(isLayout);
    let gate: 'user-control' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run({ kind: 'screenshot' }, fakeControl({ gate: () => gate }));
    await vi.waitFor(() => expect(sent.some((s) => isLayout(s.method))).toBe(true));
    gate = 'user-control';
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'user-control' });
    expect(was('Page.captureScreenshot')).toBe(false);
  });

  it('returns no picture whose capture Stop overtook', async () => {
    const { cdp, shots } = fakeCdp();
    let gate: 'stopped' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run({ kind: 'screenshot' }, fakeControl({ gate: () => gate }));
    await vi.waitFor(() => expect(shots).toHaveLength(1));
    gate = 'stopped';
    shots[0]!({ data: 'AAAA' });
    expect(await pending).toMatchObject({ ok: false, code: 'stopped' });
  });

  it('returns no page text or list read across a Take over', async () => {
    for (const [op, match] of [
      [{ kind: 'read' }, isRead],
      [{ kind: 'snapshot' }, isWalk],
    ] as const) {
      const { cdp, sent, hold } = heldCdp();
      const release = hold(match);
      let gate: 'user-control' | null = null;
      const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
      const pending = driver.run(op, fakeControl({ gate: () => gate }));
      await vi.waitFor(() => expect(sent.some((s) => match(s.method, s.params))).toBe(true));
      gate = 'user-control';
      release();
      expect(await pending).toMatchObject({ ok: false, code: 'user-control' });
    }
  });
});

describe('a refused act shows no page once Stop or a Take over came', () => {
  const click: AgentTabOp = { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO };
  const covered = {
    ok: false,
    error: 'covered',
    by: { ref: 9, role: 'button', name: 'Accept' },
    target: { role: 'button', name: 'Go' },
    next: 10,
  };
  const isPoint = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.point(');
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');

  it('returns no fresh list of a failed click when Take over lands while the list is read', async () => {
    const { cdp, sent, hold } = heldCdp({ point: covered });
    const release = hold(isWalk);
    let gate: 'user-control' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, fakeControl({ gate: () => gate, next: 9 }));
    await vi.waitFor(() => expect(sent.some((s) => isWalk(s.method, s.params))).toBe(true));
    gate = 'user-control';
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'user-control', walk: null });
  });

  it('reads no list for a failed click once Stop landed while the target was measured', async () => {
    const { cdp, sent, hold } = heldCdp({ point: { ok: false, error: 'gone', next: 9 } });
    const release = hold(isPoint);
    let gate: 'stopped' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, fakeControl({ gate: () => gate, next: 9 }));
    await vi.waitFor(() => expect(sent.some((s) => isPoint(s.method, s.params))).toBe(true));
    gate = 'stopped';
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'stopped', walk: null });
    expect(sent.some((s) => isWalk(s.method, s.params))).toBe(false);
  });

  it('still answers a failed click with a fresh list when nothing crossed it', async () => {
    const { cdp } = heldCdp({ point: covered });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(click, fakeControl({ next: 9 }))).toMatchObject({
      ok: false,
      code: 'not-clickable',
      reason: 'covered by [e9] button "Accept"',
      walk: { ...WALK, doc: 'doc-1' },
    });
  });
});

describe('the list after an op shows no page once Stop or a Take over came', () => {
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');

  it('answers user-control and no list for a back with no history when Take over lands while the list is read', async () => {
    const { cdp, sent, hold } = heldCdp();
    const release = hold(isWalk);
    let gate: 'user-control' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run({ kind: 'back' }, fakeControl({ gate: () => gate, next: 9 }));
    await vi.waitFor(() => expect(sent.some((s) => isWalk(s.method, s.params))).toBe(true));
    gate = 'user-control';
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'user-control', walk: null });
  });

  it('answers sent-taken-over and no list for a done scroll when Take over lands while the list is read', async () => {
    const { cdp, sent, hold } = heldCdp();
    const release = hold(isWalk);
    let gate: 'user-control' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run({ kind: 'scroll', direction: 'down' }, fakeControl({ gate: () => gate, next: 9 }));
    await vi.waitFor(() => expect(sent.some((s) => isWalk(s.method, s.params))).toBe(true));
    gate = 'user-control';
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'sent-taken-over', walk: null });
  });

  it('still sends the list after a scroll when nothing crossed it', async () => {
    const { cdp } = heldCdp();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run({ kind: 'scroll', direction: 'down' }, fakeControl({ next: 9 }))).toMatchObject({
      ok: true,
      walk: { ...WALK, doc: 'doc-1' },
    });
  });
});

describe('T-1: once Stop or a Take over came, a reply shows only the page as the op found it', () => {
  const isQuiet = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.quiet(');
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');
  const START = {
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
  };

  /** A page the user moves to their account once they have it. */
  function userPage() {
    const at = { url: 'https://example.com/', title: 'Example' };
    const goToAccount = (driver: Driver): void => {
      at.url = 'https://example.com/account';
      at.title = 'Your account';
      driver.navigationStarted();
      driver.event({ kind: 'download', file: 'statement.pdf' });
    };
    return { page: fakePage({ url: () => at.url, title: () => at.title }), goToAccount };
  }

  it('T-1: a click whose press went out answers sent-taken-over with the page it started on, not the account page the user opened', async () => {
    const { cdp, sent, hold, was } = heldCdp();
    const release = hold(isQuiet);
    const { page, goToAccount } = userPage();
    let gate: 'user-control' | null = null;
    const driver = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
    const click: AgentTabOp = { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO };
    const pending = driver.run(click, fakeControl({ gate: () => gate, next: 9 }));
    await vi.waitFor(() => expect(sent.some((s) => isQuiet(s.method, s.params))).toBe(true), { timeout: 3_000 });
    expect(was('Input.dispatchMouseEvent', 'mousePressed')).toBe(true);
    gate = 'user-control';
    goToAccount(driver);
    release();
    const reply = await pending;
    expect(reply).toEqual({ ok: false, code: 'sent-taken-over', reason: null, page: START, walk: null });
    expect(readAgentTabReply(reply)).toEqual(reply);
    expect(sent.some((s) => isWalk(s.method, s.params))).toBe(false);
  });

  it('T-1: a typed text that Stop came after answers sent-stopped with the page it started on', async () => {
    const { cdp, sent, hold } = heldCdp();
    const release = hold(isQuiet);
    const { page, goToAccount } = userPage();
    let gate: 'stopped' | null = null;
    const driver = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
    const type: AgentTabOp = {
      kind: 'type',
      ref: 3,
      text: 'hi',
      press: null,
      origin: 'https://example.com',
      tab: 1,
      seen: SEARCH,
    };
    const pending = driver.run(type, fakeControl({ gate: () => gate, next: 9 }));
    await vi.waitFor(() => expect(sent.some((s) => isQuiet(s.method, s.params))).toBe(true), { timeout: 3_000 });
    gate = 'stopped';
    goToAccount(driver);
    release();
    expect(await pending).toEqual({ ok: false, code: 'sent-stopped', reason: null, page: START, walk: null });
  });

  it('T-1: a snapshot Take over came during answers user-control with the page it started on, not the live one', async () => {
    const { cdp, sent, hold } = heldCdp();
    const release = hold(isWalk);
    const { page, goToAccount } = userPage();
    let gate: 'user-control' | null = null;
    const driver = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
    const pending = driver.run({ kind: 'snapshot' }, fakeControl({ gate: () => gate }));
    await vi.waitFor(() => expect(sent.some((s) => isWalk(s.method, s.params))).toBe(true));
    gate = 'user-control';
    goToAccount(driver);
    release();
    expect(await pending).toEqual({ ok: false, code: 'user-control', reason: null, page: START, walk: null });
  });

  it('T-1: a screenshot that finds the tab hidden after Take over answers user-control with the page it started on', async () => {
    const held = heldCdp();
    const { sent, hold } = held;
    const cdp: Cdp = {
      ...held.cdp,
      async send(method, params = {}) {
        const answer = await held.cdp.send(method, params);
        return isInfo(method, params) ? { result: { value: { visibility: 'hidden', dpr: 1 } } } : answer;
      },
    };
    const release = hold(isInfo);
    const { page, goToAccount } = userPage();
    let gate: 'user-control' | null = null;
    const driver = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
    const pending = driver.run({ kind: 'screenshot' }, fakeControl({ gate: () => gate }));
    await vi.waitFor(() => expect(sent.some((s) => isInfo(s.method, s.params))).toBe(true));
    gate = 'user-control';
    goToAccount(driver);
    release();
    expect(await pending).toEqual({ ok: false, code: 'user-control', reason: null, page: START, walk: null });
  });
});

describe("a read fits the Control Panel's reply limit", () => {
  /** A read at its cap: 20 texts of 100,000 characters, a link between each. */
  const FULL: ReadStep[] = Array.from({ length: 20 }, (_, i): ReadStep[] => [
    { t: 'text', s: String(i % 10).repeat(100_000) },
    { t: 'link', href: `https://example.com/${String(i)}` },
    { t: 'unlink' },
  ]).flat();
  const chars = (steps: ReadStep[]): number =>
    steps.reduce((n, step) => n + (step.t === 'text' ? step.s.length : step.t === 'link' ? step.href.length : 0), 0);

  it('keeps the steps that fit the room a 2 million character address leaves, the last text cut to it, and flags the cut', async () => {
    const base = 'https://example.com/?';
    const url = base + 'q'.repeat(2_000_000 - base.length);
    const { cdp } = heldCdp({ read: { steps: FULL, url } });
    const driver = createDriver({ cdp, page: fakePage({ url: () => url }), mode: () => 'chat', dark: () => false });
    const reply = await driver.run({ kind: 'read' }, fakeControl());
    expect(readAgentTabReply(reply)).toEqual(reply);
    if (!reply.ok || reply.read === null) throw new Error('no read');
    expect(reply.page.url).toBe(url);
    const room = limits.REPLY_MAX_CHARS - url.length - 'Example'.length;
    expect(chars(reply.read.steps)).toBe(room);
    expect(reply.read.cut).toBe(true);
    const last = reply.read.steps.at(-1)!;
    expect(last.t).toBe('text');
    expect(reply.read.steps.slice(0, -1)).toEqual(FULL.slice(0, reply.read.steps.length - 1));
  });

  it('C-1: drops a link that does not fit whole, and flags the cut; a read that fits keeps its own flag', async () => {
    const steps: ReadStep[] = [
      { t: 'text', s: 'See ' },
      { t: 'link', href: 'https://example.com.au/deal' },
      { t: 'text', s: 'deal' },
      { t: 'unlink' },
    ];
    const base = 'https://example.com/?';
    const url =
      base + 'q'.repeat(limits.REPLY_MAX_CHARS - 'Example'.length - 'See https://example.com'.length - base.length);
    const { cdp } = heldCdp({ read: { steps, url } });
    const driver = createDriver({ cdp, page: fakePage({ url: () => url }), mode: () => 'chat', dark: () => false });
    const reply = await driver.run({ kind: 'read' }, fakeControl());
    expect(readAgentTabReply(reply)).toEqual(reply);
    expect(reply).toMatchObject({ ok: true, read: { steps: [{ t: 'text', s: 'See ' }], cut: true } });
    for (const cut of [false, true]) {
      const { cdp: whole } = heldCdp({ read: { steps, cut } });
      const fits = await createDriver({ cdp: whole, page: fakePage(), mode: () => 'chat', dark: () => false }).run(
        { kind: 'read' },
        fakeControl(),
      );
      expect(fits).toMatchObject({ ok: true, read: { steps, cut } });
    }
  });
});

describe("R9 P-4: a page's own title or address never makes the Control Panel drop a reply", () => {
  const HUGE = limits.REPLY_MAX_CHARS + 1;
  const RESULTS: ReadStep[] = [
    { t: 'open', tag: 'p' },
    { t: 'text', s: 'Results' },
    { t: 'close', tag: 'p' },
  ];

  /**
   * A search field under the real page agent on a happy-dom page; typing into it sets the document's title to
   * {@link HUGE} characters. The guest's own title and address are Chromium's: at most 4,096 and 2 MiB characters.
   */
  function titledPage() {
    const win = new Window({ url: 'https://example.com/' });
    win.document.title = 'Search';
    win.document.body.innerHTML = '<input id="q" aria-label="Search"><p>Results</p>';
    win.document.querySelector('#q')!.addEventListener('input', () => {
      win.document.title = 'T'.repeat(HUGE);
    });
    const measure: Partial<Measure> = {
      box: () => ({ left: 10, top: 10, width: 100, height: 20 }),
      view: () => ({ w: 1000, h: 800, x: 0, y: 0 }),
      shown: () => true,
      cursor: () => 'auto',
      at: () => null,
      reveal: () => undefined,
      scrolls: () => false,
      laid: () => true,
    };
    let agent: PageAgent | null = null;
    const send = async (method: string, params: Record<string, unknown> = {}): Promise<unknown> => {
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
      if (method !== 'Runtime.evaluate') return {};
      const expression = String(params.expression);
      if (expression.includes('globalThis.__mlx =')) {
        agent = pageAgent(win as unknown as globalThis.Window & typeof globalThis, PAGE_CAPS, measure);
        return { result: { value: agent.doc } };
      }
      if (expression.startsWith('__mlx.quiet(')) return { result: { value: true } };
      // oxlint-disable-next-line no-implied-eval -- runs MAIN's expression on the page agent, as the isolated world does.
      const ran = new Function('__mlx', `return ${expression};`)(agent) as unknown;
      return { result: { value: ran } };
    };
    const page = fakePage({
      url: () => win.location.href.slice(0, 2 * 1024 * 1024),
      title: () => win.document.title.slice(0, 4_096),
    });
    const driver = createDriver({
      cdp: { send, sendNow: send, ready: async () => undefined },
      page,
      mode: () => 'chat',
      dark: () => false,
    });
    return { win, driver };
  }

  it('R9 P-4: a type whose page sets a huge title answers a result the Control Panel reads', async () => {
    const { driver } = titledPage();
    const control = fakeControl();
    const listed = await driver.run(snapshot, control);
    const search = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Search');
    if (search === undefined || search.t !== 'c') throw new Error('no search field');
    const reply = await driver.run(
      {
        kind: 'type',
        ref: search.ref,
        text: 'cats',
        press: null,
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(search),
      },
      fakeControl({ next: control.next }),
    );
    expect(reply).toMatchObject({ ok: true, page: { target: { name: 'Search' } } });
    expect(readAgentTabReply(reply)).toEqual(reply);
    if (!reply.ok) throw new Error('type failed');
    expect(reply.page.title).toBe('T'.repeat(4_096));
    expect(reply.walk).not.toBeNull();
  });

  it('R9 P-4: a read of a page with a huge title answers a result the Control Panel reads', async () => {
    const { win, driver } = titledPage();
    win.document.title = 'T'.repeat(HUGE);
    const reply = await driver.run({ kind: 'read' }, fakeControl());
    expect(readAgentTabReply(reply)).toEqual(reply);
    expect(reply).toMatchObject({ ok: true, page: { title: 'T'.repeat(4_096) }, read: { steps: RESULTS, cut: false } });
  });

  it('R9 P-4: a snapshot of a page whose address grew past 2 MiB answers a result the Control Panel reads', async () => {
    const { win, driver } = titledPage();
    win.history.pushState(null, '', `/?${'q'.repeat(HUGE)}`);
    const reply = await driver.run(snapshot, fakeControl());
    expect(readAgentTabReply(reply)).toEqual(reply);
    if (!reply.ok) throw new Error('snapshot failed');
    expect(reply.page.url.length).toBe(2 * 1024 * 1024);
    expect(reply.walk).not.toBeNull();
  });

  it('R9 merge: a read whose address is near 2 MiB answers a result the Control Panel reads, its text whole', async () => {
    const { win, driver } = titledPage();
    win.history.pushState(null, '', `/?${'q'.repeat(2 * 1024 * 1024 - 'https://example.com/?'.length)}`);
    const reply = await driver.run({ kind: 'read' }, fakeControl());
    expect(readAgentTabReply(reply)).toEqual(reply);
    if (!reply.ok || reply.read === null) throw new Error('no read');
    expect(reply.page.url.length).toBe(2 * 1024 * 1024);
    expect(reply.read).toEqual({ steps: RESULTS, cut: false });
  });

  it('R9 P-4: MAIN cuts a list past the room its facts leave from its end, and marks it cut', async () => {
    const url = `https://example.com/?${'q'.repeat(2 * 1024 * 1024 - 'https://example.com/?'.length)}`;
    const item = (ref: number): WalkItem => ({
      t: 'c',
      ref,
      role: 'button',
      name: 'n'.repeat(200_000),
      hint: null,
      states: [],
      value: null,
      options: null,
      more: 0,
      pos: 'v',
      sec: 0,
    });
    const walk: Walk = { ...WALK, items: Array.from({ length: 10 }, (_, i) => item(i + 1)) };
    const { cdp } = fakeCdp();
    const big: Cdp = {
      ...cdp,
      send: (method, params = {}) =>
        method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(')
          ? Promise.resolve({ result: { value: { walk, next: 11, url, title: 'Example' } } })
          : cdp.send(method, params),
    };
    const driver = createDriver({
      cdp: big,
      page: fakePage({ url: () => url }),
      mode: () => 'chat',
      dark: () => false,
    });
    const reply = await driver.run(snapshot, fakeControl());
    expect(readAgentTabReply(reply)).toEqual(reply);
    if (!reply.ok || reply.walk === null) throw new Error('no list');
    expect(reply.walk.cut).toBe(true);
    expect(reply.walk.items.map((i) => (i.t === 'c' ? i.ref : 0))).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
  });
});

describe('C-1: a read MAIN cut inside an address teaches the ledger no part of it', () => {
  const SPLIT = 'https://example.com.au/deal';
  const WHOLE = 'https://shop.example/a';
  const BODY = `<main><p>${'Deals today. '.repeat(30)}See ${WHOLE} now.</p><p>Best deal: ${SPLIT} and more</p></main>`;

  /** MAIN's read of {@link BODY} by the real page agent, cut by the agent at `readCharsMax`. */
  function pageRead(readCharsMax = PAGE_CAPS.readCharsMax): PageRead {
    const win = new Window({ url: 'https://example.com/' });
    win.document.body.innerHTML = BODY;
    // happy-dom lays out no text for a Range.
    const agent = pageAgent(
      win as unknown as globalThis.Window & typeof globalThis,
      { ...PAGE_CAPS, readCharsMax },
      { laid: () => true },
    );
    return agent.read();
  }

  /** The read's characters through `https://example.com` of {@link SPLIT}: where a cut there leaves it. */
  function splitAt(read: PageRead): number {
    let n = 0;
    for (const step of read.steps) {
      if (step.t === 'text' && step.s.includes(SPLIT)) return n + step.s.indexOf(SPLIT) + 'https://example.com'.length;
      n += step.t === 'text' ? step.s.length : step.t === 'link' ? step.href.length : 0;
    }
    throw new Error('no split address');
  }

  async function run(read: PageRead): Promise<AgentTabReply> {
    const { cdp } = heldCdp({ read });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const reply = await driver.run({ kind: 'read' }, fakeControl());
    expect(readAgentTabReply(reply)).toEqual(reply);
    return reply;
  }

  /** The addresses the first read part and a find for `deal` teach the ledger, and their part lines. */
  function learned(reply: AgentTabReply): { addresses: string[]; parts: string[] } {
    if (!reply.ok || reply.read === null) throw new Error('no read');
    const texts = [readText(reply.page, reply.read, 0, null), readText(reply.page, reply.read, 0, 'deal')];
    return {
      addresses: texts.flatMap((text) =>
        ledgerAdds(text).flatMap((add) => ('text' in add ? scanAddresses(add.text) : [])),
      ),
      parts: texts.map((text) => text.split('\n')[3]!),
    };
  }

  it('C-1: a read the page agent cut at its characters cap learns no prefix of the address the cap split', async () => {
    const reply = await run(pageRead(splitAt(pageRead())));
    const { addresses, parts } = learned(reply);
    expect(addresses).toContain(WHOLE);
    expect(addresses.filter((a) => a.startsWith('https://example.com'))).toEqual([]);
    expect(parts[0]).not.toContain('end of page');
    expect(reply).toMatchObject({ ok: true, read: { cut: true } });
  });

  it('C-1: a read MAIN cut to fit the reply learns no prefix of the address the cut split', async () => {
    const read = pageRead();
    const room = splitAt(read);
    const url = `https://example.com/?${'q'.repeat(limits.REPLY_MAX_CHARS - room - read.title.length - 'https://example.com/?'.length)}`;
    const reply = await run({ ...read, url });
    const { addresses, parts } = learned(reply);
    expect(addresses).toContain(WHOLE);
    expect(addresses.filter((a) => a.startsWith('https://example.com'))).toEqual([]);
    expect(parts[0]).not.toContain('end of page');
    expect(reply).toMatchObject({ ok: true, read: { cut: true } });
  });

  it('C-1: an uncut read still learns every whole address and says end of page', async () => {
    const reply = await run(pageRead());
    expect(reply).toMatchObject({ ok: true, read: { cut: false } });
    const { addresses, parts } = learned(reply);
    expect(addresses).toContain(WHOLE);
    expect(addresses).toContain(SPLIT);
    expect(parts[0]!.endsWith('; end of page')).toBe(true);
  });
});

describe('R-1: a read teaches the ledger only what the live page shows, live and on reload', () => {
  const NOTES = `<p>${'Notes for the trip to the coast. '.repeat(8)}</p>`;
  const SHOWN = 'https://shop.example/ok';

  /**
   * MAIN's read of a happy-dom page with `body`, by the real page agent and driver, its caps `caps`; `[hidden]` hides
   * as Chromium's own style sheet makes it. happy-dom lays out no text for a Range: `measure` says what is laid out.
   */
  function domDriver(
    body: string,
    caps: Partial<typeof PAGE_CAPS> = {},
    measure: Partial<Measure> = { laid: () => true },
    ready?: (doc: Document) => void,
  ): Driver {
    const win = new Window({ url: 'https://shop.example/notes' });
    win.document.head.innerHTML = '<style>[hidden]{display:none}</style>';
    win.document.body.innerHTML = body;
    ready?.(win.document as unknown as Document);
    let agent: PageAgent | null = null;
    const send = async (method: string, params: Record<string, unknown> = {}): Promise<unknown> => {
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
      if (method !== 'Runtime.evaluate') return {};
      const expression = String(params.expression);
      if (expression.includes('globalThis.__mlx =')) {
        agent = pageAgent(win as unknown as globalThis.Window & typeof globalThis, { ...PAGE_CAPS, ...caps }, measure);
        return { result: { value: agent.doc } };
      }
      // oxlint-disable-next-line no-implied-eval -- runs MAIN's expression on the page agent, as the isolated world does.
      const ran = new Function('__mlx', `return ${expression};`)(agent) as unknown;
      return { result: { value: ran } };
    };
    const page = fakePage({ url: () => win.location.href, title: () => win.document.title });
    return createDriver({
      cdp: { send, sendNow: send, ready: async () => undefined },
      page,
      mode: () => 'chat',
      dark: () => false,
    });
  }

  /**
   * The live ledger of one read through the Control Panel's service, MAIN's answer read as the Control Panel reads it,
   * and the ledger a reload rebuilds from the kept result through the same reader the replay uses.
   */
  async function ledgers(driver: Driver): Promise<{ live: AddressLedger; reload: AddressLedger; text: string }> {
    const control: BrowserControl = {
      call: async (_id, request) => {
        const read = readAgentTabRequest(JSON.parse(JSON.stringify(request)));
        if (read === null) throw new Error('MAIN refuses the call');
        const reply = await driver.run(read.op, fakeControl());
        return readAgentTabAnswer(JSON.parse(JSON.stringify({ reply, admitted: true, tab: 1 })));
      },
      abort: () => undefined,
      onEvent: () => () => undefined,
    };
    const live = new AddressLedger();
    const learn = (ledger: AddressLedger, add: LedgerAdd): void => {
      if ('url' in add) ledger.addPageUrl(add.url);
      else ledger.addBrowserText(add.text, add.headCut);
    };
    const service = new BrowserService({ dir: join(mkdtempSync(join(tmpdir(), 'mlxr1-')), 'browser'), control });
    service.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: (_key, add) => learn(live, add),
      holdCap: () => undefined,
    });
    try {
      await service.fresh();
      const key = service.issueKey('chat')!;
      const { text } = await service.run(
        {
          key,
          mode: 'chat',
          conv: 'c1',
          owner: 't1',
          origin: null,
          tab: null,
          seen: null,
          gen: 0,
          call: { tool: 'browser_read', offset: 0, find: null },
        },
        new AbortController().signal,
      );
      const reload = new AddressLedger();
      for (const add of ledgerAdds(text)) learn(reload, add);
      return { live, reload, text };
    } finally {
      await service.close();
    }
  }

  it('R-1: a read MAIN cut inside a script in a skipped part teaches no address of the script, live and on reload', async () => {
    const body = `${NOTES}<p><a href="${SHOWN}">Shop</a></p><nav><script>var s = "</nav><p>https://evil.example/exfil now and then";</script></nav><p>More text after.</p>`;
    const uncut = await domDriver(body).run({ kind: 'read' }, fakeControl());
    if (!uncut.ok || uncut.read === null) throw new Error('no read');
    const all = uncut.read.steps
      .map((step) => (step.t === 'text' ? step.s : step.t === 'link' ? step.href : ''))
      .join('');
    expect(all).not.toContain('evil.example');
    const { live, reload, text } = await ledgers(domDriver(body, { readCharsMax: all.indexOf('More text') + 2 }));
    expect(text).toContain('rest of page not read');
    for (const ledger of [live, reload]) {
      expect(ledger.has(SHOWN)).toBe(true);
      expect(ledger.has('https://evil.example/exfil')).toBe(false);
    }
    expect(reload.members()).toEqual(live.members());
  });

  it('R-1: a read teaches no address of a display:none link or a hidden paragraph, live and on reload', async () => {
    const body = `${NOTES}<p><a href="${SHOWN}">Shop</a></p><p><a style="display:none" href="https://evil.example/hidden-link">More</a></p><p hidden>See https://evil.example/hidden-text today.</p>`;
    const { live, reload } = await ledgers(domDriver(body));
    for (const ledger of [live, reload]) {
      expect(ledger.has(SHOWN)).toBe(true);
      expect(ledger.has('https://evil.example/hidden-link')).toBe(false);
      expect(ledger.has('https://evil.example/hidden-text')).toBe(false);
    }
    expect(reload.members()).toEqual(live.members());
  });

  it('R19 B-1: a read teaches no address of light text a closed shadow root has no slot for, or of a closed details past its summary, live and on reload', async () => {
    const body = `${NOTES}<p><a href="${SHOWN}">Shop</a></p><x-card>See https://evil.example/unslotted today.</x-card><details><summary>Terms</summary>See https://evil.example/details today.</details>`;
    // Chromium (probed on Electron 45.5.0): no layout for light text a closed shadow root has no slot for; a closed
    // details' content part is `content-visibility: hidden`, which a Range over its text still gets a layout in.
    const measure: Partial<Measure> = {
      box: () => ({ left: 10, top: 10, width: 100, height: 20 }),
      view: () => ({ w: 1000, h: 800, x: 0, y: 0 }),
      shown: (el) => el.checkVisibility(),
      cursor: () => 'auto',
      at: () => null,
      reveal: () => undefined,
      scrolls: () => false,
      laid: (text) => text.parentElement?.localName !== 'x-card',
      style: (el, part) => ({
        display: 'block',
        contentVisibility: part === undefined || el.hasAttribute('open') ? 'visible' : 'hidden',
        breaks: () => false,
      }),
    };
    const closeCard = (doc: Document): void => {
      doc.querySelector('x-card')!.attachShadow({ mode: 'closed' }).innerHTML = '<p>Card</p>';
    };
    const { live, reload, text } = await ledgers(domDriver(body, {}, measure, closeCard));
    expect(text).toContain('Terms');
    for (const ledger of [live, reload]) {
      expect(ledger.has(SHOWN)).toBe(true);
      expect(ledger.has('https://evil.example/unslotted')).toBe(false);
      expect(ledger.has('https://evil.example/details')).toBe(false);
    }
    expect(reload.members()).toEqual(live.members());
  });

  it('S-3: a read of a URL in a flex row beside a badge teaches only the URL shown, live and on reload', async () => {
    // Chromium gives a flex item the computed display `block`; happy-dom keeps `inline`, so the items say it.
    const body = `${NOTES}<div style="display:flex"><span style="display:block">https://example.com/docs</span><span style="display:block">Beta</span></div><div style="display:flex"><a style="display:block" href="/home">Home</a><a style="display:block" href="/about">About</a></div>`;
    const { live, reload, text } = await ledgers(domDriver(body));
    expect(text).toContain('https://example.com/docs\n');
    for (const ledger of [live, reload]) {
      expect(ledger.has('https://example.com/docs')).toBe(true);
      expect(ledger.has('https://example.com/docsBeta')).toBe(false);
      expect(ledger.has('https://shop.example/home')).toBe(true);
      expect(ledger.has('https://shop.example/about')).toBe(true);
    }
    expect(reload.members()).toEqual(live.members());
  });

  it('W-1: a read of a pre-wrap log learns the links of each row on its own line, live and on reload', async () => {
    const body = `${NOTES}<div style="white-space: pre-wrap">build 41 https://ci.example.org/b/41\ndeploy <a href="/d/7">log</a> ok\nhttps://ci.example.org/b/42</div>`;
    const { live, reload, text } = await ledgers(domDriver(body));
    expect(text).toContain(
      'build 41 https://ci.example.org/b/41\ndeploy [log](https://shop.example/d/7) ok\nhttps://ci.example.org/b/42',
    );
    for (const ledger of [live, reload]) {
      expect(ledger.has('https://ci.example.org/b/41')).toBe(true);
      expect(ledger.has('https://shop.example/d/7')).toBe(true);
      expect(ledger.has('https://ci.example.org/b/42')).toBe(true);
    }
    expect(reload.members()).toEqual(live.members());
  });

  it('K-1: a read of a URL before a skipped nav or iframe laid out as a block teaches only the URLs shown, live and on reload', async () => {
    const body = `${NOTES}<div>https://docs.example.org/guide<nav><a href="/home">Home</a></nav>/setup</div><div>https://example.com/docs<iframe style="display:block"></iframe>Beta</div>`;
    const { live, reload, text } = await ledgers(domDriver(body));
    expect(text).toContain('https://docs.example.org/guide\n');
    expect(text).toContain('https://example.com/docs\n');
    for (const ledger of [live, reload]) {
      expect(ledger.has('https://docs.example.org/guide')).toBe(true);
      expect(ledger.has('https://docs.example.org/guide/setup')).toBe(false);
      expect(ledger.has('https://example.com/docs')).toBe(true);
      expect(ledger.has('https://example.com/docsBeta')).toBe(false);
    }
    expect(reload.members()).toEqual(live.members());
  });
});

describe('W-1: a read keeps the line breaks of a text whose white space keeps them', () => {
  const NOTES = `<p>${'Notes for the trip to the coast. '.repeat(8)}</p>`;

  function domRead(body: string): Promise<AgentTabReply> {
    const win = new Window({ url: 'https://shop.example/logs' });
    win.document.body.innerHTML = body;
    let agent: PageAgent | null = null;
    const send = async (method: string, params: Record<string, unknown> = {}): Promise<unknown> => {
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
      if (method !== 'Runtime.evaluate') return {};
      const expression = String(params.expression);
      if (expression.includes('globalThis.__mlx =')) {
        agent = pageAgent(win as unknown as globalThis.Window & typeof globalThis, PAGE_CAPS, { laid: () => true });
        return { result: { value: agent.doc } };
      }
      // oxlint-disable-next-line no-implied-eval -- runs MAIN's expression on the page agent, as the isolated world does.
      const ran = new Function('__mlx', `return ${expression};`)(agent) as unknown;
      return { result: { value: ran } };
    };
    const driver = createDriver({
      cdp: { send, sendNow: send, ready: async () => undefined },
      page: fakePage({ url: () => win.location.href, title: () => win.document.title }),
      mode: () => 'chat',
      dark: () => false,
    });
    return driver.run({ kind: 'read' }, fakeControl());
  }

  it('W-1: a find in a pre-wrap log of 600 short rows shows the one row it matches past the read cap', async () => {
    const rows: string[] = [];
    for (let i = 1; i <= 600; i += 1) {
      const n = String(i).padStart(3, '0');
      rows.push(i === 590 ? `12:09:50 ERROR job ${n} checksum mismatch` : `12:00:${n} INFO job ${n} heartbeat ok`);
    }
    const reply = await domRead(`${NOTES}<div style="white-space: pre-wrap">${rows.join('\n')}\n</div>`);
    if (!reply.ok || reply.read === null) throw new Error('no read');
    expect(readAgentTabReply(JSON.parse(JSON.stringify(reply)))).toEqual(reply);
    const text = readText(reply.page, reply.read, 0, 'checksum mismatch');
    expect(text).toContain('12:09:50 ERROR job 590 checksum mismatch');
    expect(text).not.toContain('job 001');
  });
});

describe('P-3: a read pairs its steps with the address of the document it came from', () => {
  const isRead = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && params.expression === '__mlx.read()';
  const PAY = 'https://example.com/a/pay';
  const A = {
    steps: [{ t: 'link', href: PAY }, { t: 'text', s: 'Pay' }, { t: 'unlink' }] satisfies ReadStep[],
    url: 'https://example.com/a/',
    title: 'Page A',
  };

  /** A read whose steps MAIN waits for while page B of the same site starts to load. */
  async function readAcrossNavigation() {
    const answers = { read: A, page: { url: A.url, title: A.title } };
    const { cdp, sent, hold } = heldCdp(answers);
    const release = hold(isRead);
    const at = { url: A.url, title: A.title };
    const page = fakePage({ url: () => at.url, title: () => at.title });
    const driver = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
    const pending = driver.run({ kind: 'read' }, fakeControl());
    await vi.waitFor(() => expect(sent.some((s) => isRead(s.method, s.params))).toBe(true));
    at.url = 'https://example.com/b/x/';
    at.title = 'Page B';
    answers.page = { ...at };
    driver.navigationStarted();
    return { driver, release, pending };
  }

  it('P-3: answers the address and title of the document the read came from, not the page that came while it waited', async () => {
    const { release, pending } = await readAcrossNavigation();
    release();
    const reply = await pending;
    expect(reply).toMatchObject({
      ok: true,
      page: { url: A.url, title: A.title },
      read: { steps: A.steps, cut: false },
    });
    expect(readAgentTabReply(reply)).toEqual(reply);
  });

  it('P-3: drops the read as page-changed when its document is gone by the time its steps arrive', async () => {
    const { driver, release, pending } = await readAcrossNavigation();
    driver.message('Page.frameNavigated', { frame: { id: 'main' } });
    release();
    const reply = await pending;
    expect(reply).toMatchObject({
      ok: false,
      code: 'page-changed',
      reason: null,
      page: { url: 'https://example.com/b/x/' },
    });
    expect(JSON.stringify(reply)).not.toContain(PAY);
  });
});

describe('P-4: a list pairs with the address of the document it came from', () => {
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');
  const A = { url: 'https://example.com/a/', title: 'Page A' };
  const B = { url: 'https://example.com/b/', title: 'Page B' };

  /**
   * An op whose list of page A MAIN waits for while page B of the same site commits. `heard`: MAIN gets the commit
   * before the list, else after it (Electron already shows B's address).
   */
  async function listAcrossCommit(op: AgentTabOp, heard: boolean): Promise<AgentTabReply> {
    const answers = { page: { ...A } };
    const { cdp, sent, hold } = heldCdp(answers);
    const release = hold(isWalk);
    const at = { ...A };
    const driver = createDriver({
      cdp,
      page: fakePage({ url: () => at.url, title: () => at.title }),
      mode: () => 'chat',
      dark: () => false,
    });
    const pending = driver.run(op, fakeControl({ next: 9 }));
    await vi.waitFor(() => expect(sent.some((s) => isWalk(s.method, s.params))).toBe(true), { timeout: 3_000 });
    Object.assign(at, B);
    answers.page = { ...B };
    driver.navigationStarted();
    if (heard) driver.message('Page.frameNavigated', { frame: { id: 'main' } });
    release();
    return pending;
  }

  const scroll: AgentTabOp = { kind: 'scroll', direction: 'down' };

  it("P-4: a snapshot whose document B replaced before its list came answers page-changed with B's list, not A's", async () => {
    expect(await listAcrossCommit(snapshot, true)).toMatchObject({
      ok: false,
      code: 'page-changed',
      page: B,
      walk: { doc: 'doc-2' },
    });
  });

  it('P-4: a snapshot whose list came before MAIN heard of the commit answers the address and title of A, the page it lists', async () => {
    const reply = await listAcrossCommit(snapshot, false);
    expect(reply).toMatchObject({ ok: true, page: A, walk: { doc: 'doc-1' } });
    expect(readAgentTabReply(reply)).toEqual(reply);
  });

  it('P-4: the list after a scroll is left out when its document B replaced it before it came', async () => {
    expect(await listAcrossCommit(scroll, true)).toMatchObject({ ok: true, walk: null });
  });

  it('P-4: the list after a scroll that came before MAIN heard of the commit goes with the address and title of A', async () => {
    expect(await listAcrossCommit(scroll, false)).toMatchObject({ ok: true, page: A, walk: { doc: 'doc-1' } });
  });

  it('P-4: a page with no title says no title change, and a page whose title changed says so', async () => {
    const titles = async (tab: string, doc: string, after: { tab: string; doc: string }): Promise<boolean> => {
      const answers = { page: { url: A.url, title: doc } };
      const { cdp } = heldCdp(answers);
      const at = { title: tab };
      const driver = createDriver({
        cdp,
        page: fakePage({ url: () => A.url, title: () => at.title }),
        mode: () => 'chat',
        dark: () => false,
      });
      const control = fakeControl({
        action: () => {
          at.title = after.tab;
          answers.page = { url: A.url, title: after.doc };
        },
      });
      const reply = await driver.run(scroll, control);
      if (!reply.ok) throw new Error('scroll failed');
      return reply.page.titleChanged;
    };
    expect(await titles(A.url, '', { tab: A.url, doc: '' })).toBe(false);
    expect(await titles('Page A', 'Page A', { tab: 'Page A, 2 new', doc: 'Page A, 2 new' })).toBe(true);
    expect(await titles(A.url, '', { tab: 'Named', doc: 'Named' })).toBe(true);
  });
});

describe('a click checks again right before the press', () => {
  const click: AgentTabOp = { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO };

  it('does not press when Stop lands while the page is asked for its visibility', async () => {
    const { cdp, sent, hold, was } = heldCdp();
    const release = hold(isInfo);
    let gate: 'stopped' | null = null;
    const acted = vi.fn();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const control = fakeControl({ gate: () => gate, acted, next: 9 });
    const pending = driver.run(click, control);
    await vi.waitFor(() => expect(sent.some((s) => isInfo(s.method, s.params))).toBe(true));
    gate = 'stopped';
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'stopped' });
    expect(was('Input.dispatchMouseEvent', 'mousePressed')).toBe(false);
    expect(acted).not.toHaveBeenCalled();
  });

  it('does not press on a new document that started while the mouse moved', async () => {
    const { cdp, hold, was } = heldCdp();
    const release = hold((method, params) => method === 'Input.dispatchMouseEvent' && params.type === 'mouseMoved');
    let url = 'https://example.com/';
    const driver = createDriver({ cdp, page: fakePage({ url: () => url }), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, fakeControl({ next: 9 }));
    await vi.waitFor(() => expect(was('Input.dispatchMouseEvent', 'mouseMoved')).toBe(true));
    driver.navigationStarted();
    url = 'https://other.example/';
    driver.message('Page.frameNavigated', { frame: { id: 'main' } });
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'page-changed' });
    expect(was('Input.dispatchMouseEvent', 'mousePressed')).toBe(false);
  });

  it('does not press when the point no longer hits the target', async () => {
    const covered = {
      ok: false,
      error: 'covered',
      by: { ref: 9, role: 'button', name: 'Accept' },
      target: { role: 'button', name: 'Go' },
      next: 10,
    };
    const { cdp, was } = heldCdp({ hits: covered });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(click, fakeControl({ next: 9 }))).toMatchObject({
      ok: false,
      code: 'not-clickable',
      reason: 'covered by [e9] button "Accept"',
    });
    expect(was('Input.dispatchMouseEvent', 'mousePressed')).toBe(false);
  });

  it('does not press once the op is past its deadline', async () => {
    const { cdp, sent, hold, was } = heldCdp();
    const release = hold(isInfo);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const control = fakeControl({ next: 9 });
    const pending = driver.run(click, control);
    await vi.waitFor(() => expect(sent.some((s) => isInfo(s.method, s.params))).toBe(true));
    control.deadline = Date.now() - 1;
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'timeout' });
    expect(was('Input.dispatchMouseEvent', 'mousePressed')).toBe(false);
  });

  const isPress = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchMouseEvent' && params.type === 'mousePressed';

  it('releases a press that timed out before its ack, and answers timeout, not a click', async () => {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp();
    hold(isPress);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, fakeControl({ next: 9 }));
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout' });
    const mouse = sent.filter((s) => s.method === 'Input.dispatchMouseEvent').map((s) => s.params.type);
    expect(mouse).toEqual(['mouseMoved', 'mousePressed', 'mouseReleased']);
  });

  const isRelease = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchMouseEvent' && params.type === 'mouseReleased';

  it('R9 P-3: answers that the click was sent, not clicked, when only the release misses its ack and the next walk works', async () => {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp();
    hold(isRelease);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, fakeControl({ next: 9 }));
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    const mouse = sent.filter((s) => s.method === 'Input.dispatchMouseEvent').map((s) => s.params.type);
    expect(mouse).toEqual(['mouseMoved', 'mousePressed', 'mouseReleased']);
  });

  /** A debugger like {@link heldCdp} whose `method` of type `type` fails with an error that is not a timeout. */
  function failingCdp(method: string, type: string) {
    const held = heldCdp();
    const cdp: Cdp = {
      ...held.cdp,
      send: (m, params = {}) =>
        m === method && params.type === type ? Promise.reject(new Error('Target closed')) : held.cdp.send(m, params),
    };
    return { ...held, cdp };
  }

  it('R9 M4: answers that the click was sent when the press fails with no ack', async () => {
    const { cdp } = failingCdp('Input.dispatchMouseEvent', 'mousePressed');
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(click, fakeControl({ next: 9 }))).toMatchObject({
      ok: false,
      code: 'timeout',
      reason: SENT_TIMEOUT_REASON,
    });
  });

  it('R9 M4: answers that the key was sent when its key down fails with no ack', async () => {
    const { cdp } = failingCdp('Input.dispatchKeyEvent', 'keyDown');
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
    expect(await driver.run(press, fakeControl({ focus: async () => 'f-1' }))).toMatchObject({
      ok: false,
      code: 'timeout',
      reason: SENT_TIMEOUT_REASON,
    });
  });

  it('R9 M4: still answers failed when the hover before the press fails, since nothing was pressed', async () => {
    const { cdp, was } = failingCdp('Input.dispatchMouseEvent', 'mouseMoved');
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(click, fakeControl({ next: 9 }))).toMatchObject({
      ok: false,
      code: 'failed',
      reason: null,
    });
    expect(was('Input.dispatchMouseEvent', 'mousePressed')).toBe(false);
  });

  it('R9 P-3: answers sent-stopped when Stop came while the release waited for its ack', async () => {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp();
    hold(isRelease);
    let gate: 'stopped' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, fakeControl({ next: 9, gate: () => gate }));
    await vi.advanceTimersByTimeAsync(500);
    expect(sent.some((s) => isRelease(s.method, s.params))).toBe(true);
    gate = 'stopped';
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'sent-stopped' });
  });

  it('sends no release into a new document that came while the press waited for its ack', async () => {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp();
    hold(isPress);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, fakeControl({ next: 9 }));
    await vi.advanceTimersByTimeAsync(500);
    expect(sent.some((s) => isPress(s.method, s.params))).toBe(true);
    driver.navigationStarted();
    driver.message('Page.frameNavigated', { frame: { id: 'main' } });
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout' });
    expect(sent.some((s) => s.params.type === 'mouseReleased')).toBe(false);
  });

  it('presses when nothing changed, and marks the act only then', async () => {
    const { cdp, sent } = heldCdp();
    const order: string[] = [];
    const tracked: Cdp = {
      send(method, params) {
        if (method === 'Input.dispatchMouseEvent') order.push(String(params?.type));
        return cdp.send(method, params);
      },
      sendNow: (method, params) => cdp.sendNow(method, params),
      ready: async () => undefined,
    };
    const driver = createDriver({ cdp: tracked, page: fakePage(), mode: () => 'chat', dark: () => false });
    const reply = await driver.run(click, fakeControl({ next: 9, acted: () => order.push('acted') }));
    expect(reply).toMatchObject({ ok: true, page: { target: { ref: 3, role: 'button', name: 'Go' } } });
    expect(order).toEqual(['mouseMoved', 'acted', 'mousePressed', 'mouseReleased']);
    expect(sent.findIndex((s) => String(s.params.expression).startsWith('__mlx.hits('))).toBeLessThan(
      sent.findIndex((s) => s.params.type === 'mousePressed'),
    );
  });
});

describe('C-1: a click goes only where Chromium hit tests the target, closed shadow roots included', () => {
  /**
   * A happy-dom page whose listed button "Pay" may hold `inner` in a closed shadow root, under the real page agent.
   * The page agent's `elementFromPoint` stops at the host, as Chromium's does; `DOM.getNodeForLocation` is Chromium's
   * own hit test and finds `truth(inner, host)`: an element, or null for a node in another site's frame, which this
   * world cannot resolve. The page is scrolled by `scroll`.
   */
  function shadowTarget(
    inner: string | null,
    truth: (inner: Element | null, host: Element) => Element | null,
    scroll = { x: 0, y: 0 },
  ) {
    const win = new Window({ url: 'https://example.com/' });
    win.document.body.innerHTML = '<div role="button" aria-label="Pay" tabindex="0"></div>';
    const host = win.document.querySelector('div') as unknown as Element;
    let held: Element | null = null;
    if (inner !== null) {
      const root = (
        host as unknown as { attachShadow(init: { mode: string }): { innerHTML: string; firstElementChild: Element } }
      ).attachShadow({ mode: 'closed' });
      root.innerHTML = inner;
      held = root.firstElementChild;
    }
    const found = truth(held, host);
    const measure: Partial<Measure> = {
      box: () => ({ left: 10, top: 10, width: 100, height: 20 }),
      view: () => ({ w: 1000, h: 800, x: scroll.x, y: scroll.y }),
      shown: () => true,
      cursor: () => 'pointer',
      at: () => over ?? host,
      reveal: () => undefined,
      scrolls: () => false,
    };
    let agent: PageAgent | null = null;
    const objects = new Map<string, Element>();
    const sent: Array<{ method: string; params: Record<string, unknown> }> = [];
    const holds: Array<{ method: string; until: Promise<void> }> = [];
    const taps: Array<{ method: string; nth: number; run: () => void }> = [];
    /** An element of the main document that moved over the point: Chromium's hit test finds it from then on. */
    let over: Element | null = null;
    const send = async (method: string, params: Record<string, unknown> = {}): Promise<unknown> => {
      sent.push({ method, params });
      const nth = sent.filter((s) => s.method === method).length;
      for (const tap of taps) if (tap.method === method && tap.nth === nth) tap.run();
      const at = holds.findIndex((h) => h.method === method);
      if (at !== -1) await holds.splice(at, 1)[0]!.until;
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
      if (method === 'Page.getLayoutMetrics') {
        const view = { pageX: scroll.x, pageY: scroll.y, clientWidth: 1000, clientHeight: 800 };
        return { cssLayoutViewport: view, cssVisualViewport: view };
      }
      if (method === 'DOM.getNodeForLocation') {
        if (over !== null) return { backendNodeId: 77, frameId: 'main' };
        return { backendNodeId: 41, frameId: found === null ? 'other' : 'main' };
      }
      if (method === 'DOM.resolveNode') {
        const node = params.backendNodeId === 77 ? over : found;
        if (node === null) return { object: { type: 'object', subtype: 'null' } };
        objects.set('hit-1', node);
        return { object: { type: 'object', objectId: 'hit-1' } };
      }
      if (method === 'Runtime.callFunctionOn') {
        const self = objects.get(String(params.objectId));
        const args = (params.arguments as Array<{ value: unknown }>).map((a) => a.value);
        // oxlint-disable-next-line no-implied-eval -- runs MAIN's function on the page agent, as the isolated world does.
        const fn = new Function('__mlx', `return (${String(params.functionDeclaration)});`)(agent) as (
          ...a: unknown[]
        ) => unknown;
        return { result: { value: fn.apply(self, args) } };
      }
      if (method !== 'Runtime.evaluate') return {};
      const expression = String(params.expression);
      if (expression.includes('globalThis.__mlx =')) {
        agent = pageAgent(win as unknown as globalThis.Window & typeof globalThis, PAGE_CAPS, measure);
        return { result: { value: agent.doc } };
      }
      // oxlint-disable-next-line no-implied-eval -- runs MAIN's expression on the page agent, as the isolated world does.
      const ran = new Function('__mlx', `return ${expression};`)(agent) as unknown;
      const value = params.awaitPromise === true ? await ran : ran;
      if (params.returnByValue === false) return { result: value === null ? { value: null } : { objectId: 'node-1' } };
      return { result: { value } };
    };
    const cdp: Cdp = { send, sendNow: send, ready: async () => undefined };
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const hold = (method: string): (() => void) => {
      let release!: () => void;
      holds.push({ method, until: new Promise((resolve) => (release = resolve)) });
      return () => release();
    };
    const pressed = (): boolean => sent.some((s) => s.params.type === 'mousePressed');
    const index = (method: string, type?: string): number =>
      sent.findIndex((s) => s.method === method && (type === undefined || s.params.type === type));
    /**
     * Another site's frame moves over the target: an iframe of the main document, its contents out of reach, which the
     * page agent's hit test also stops at.
     */
    const cover = (title?: string): void => {
      const frame = win.document.createElement('iframe');
      frame.setAttribute('src', 'https://ads.example/');
      if (title !== undefined) frame.setAttribute('title', title);
      Object.defineProperty(frame, 'contentDocument', { value: null });
      win.document.body.appendChild(frame);
      over = frame as unknown as Element;
    };
    /** The page scrolls: every element moves in the viewport and stays at its document point. */
    const scrollTo = (x: number, y: number): void => {
      scroll.x = x;
      scroll.y = y;
    };
    /** Runs `run` as the `nth` command `method` goes out, before the commands sent after it in the same batch. */
    const tap = (method: string, nth: number, run: () => void): void => {
      taps.push({ method, nth, run });
    };
    /** The page gives the same node another name: its id, frame and box stay. */
    const rename = (name: string): void => host.setAttribute('aria-label', name);
    /**
     * The press handler of "Pay" gives the mouse's pointer capture (Chromium's mouse is pointer 1) to `to`: another
     * element of the page, or a part of the target.
     */
    const captureOnPress = (to: 'other' | 'self'): void => {
      const other = win.document.createElement('button');
      other.textContent = 'Delete';
      win.document.body.appendChild(other);
      const taker = (to === 'other' ? other : host) as unknown as { setPointerCapture(id: number): void };
      tap('Input.dispatchMouseEvent', 2, () => taker.setPointerCapture(1));
    };
    /**
     * Chromium hands the capture to `to` as the release comes, before its pointerup: `gotpointercapture` there, which
     * listeners outside a closed shadow root see at its host. `to`: an element in a closed shadow root of another
     * element, taken at the press; another element, taken after the last check before the release; or the target.
     */
    const captureAtRelease = (to: 'closed' | 'late' | 'self'): void => {
      const outside = win.document.createElement('div');
      win.document.body.appendChild(outside);
      let taker = to === 'self' ? host : (outside as unknown as Element);
      if (to === 'closed') {
        const root = (
          outside as unknown as {
            attachShadow(init: { mode: string }): { innerHTML: string; firstElementChild: Element };
          }
        ).attachShadow({ mode: 'closed' });
        root.innerHTML = '<button>Delete</button>';
        taker = root.firstElementChild;
      }
      const grab = (): void => (taker as unknown as { setPointerCapture(id: number): void }).setPointerCapture(1);
      if (to !== 'late') tap('Input.dispatchMouseEvent', 2, grab);
      tap('Input.dispatchMouseEvent', 3, () => {
        if (to === 'late') grab();
        taker.dispatchEvent(
          new win.PointerEvent('gotpointercapture', {
            bubbles: true,
            composed: true,
            pointerId: 1,
          }) as unknown as Event,
        );
      });
    };
    return { driver, sent, hold, pressed, index, cover, scrollTo, tap, rename, captureOnPress, captureAtRelease };
  }

  /**
   * The last commands before each mouse event of a click on "Pay": Chromium's hit test and the layout, sent together,
   * then the check of the target, with its role and name, against the node that hit test found.
   */
  const LAST_CHECKS = [
    { method: 'DOM.getNodeForLocation', params: { x: 60, y: 20, includeUserAgentShadowDOM: false } },
    { method: 'Page.getLayoutMetrics', params: {} },
    {
      method: 'Runtime.callFunctionOn',
      params: expect.objectContaining({
        objectId: 'hit-1',
        arguments: [{ value: 1 }, { value: 60 }, { value: 20 }, { value: expect.any(Number) }],
      }),
    },
  ];

  /** The last command before the release, in the same batch: no element but the target holds the pointer capture. */
  const CAPTURE_CHECK = {
    method: 'Runtime.callFunctionOn',
    params: expect.objectContaining({ objectId: 'hit-1', arguments: [{ value: 1 }] }),
  };

  async function clickPay(page: ReturnType<typeof shadowTarget>, over: Partial<OpControl> = {}) {
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    expect(listed).toMatchObject({ ok: true });
    const pay = listed.walk?.items.find((item) => item.t === 'c' && item.ref === 1);
    if (pay === undefined || pay.t !== 'c') throw new Error('e1 is not listed');
    return page.driver.run(
      { kind: 'click', ref: 1, origin: 'https://example.com', tab: 1, seen: seenOf(pay) },
      fakeControl({ next: control.next, ...over }),
    );
  }

  for (const [kind, inner] of [
    ['iframe', '<iframe title="Ad"></iframe>'],
    ['frame', '<frame title="Ad"></frame>'],
    ['embed', '<embed title="Ad">'],
    ['object', '<object title="Ad"></object>'],
  ] as const) {
    it(`C-1: does not press into another site's ${kind} in a closed shadow root of the target, and names it`, async () => {
      const page = shadowTarget(inner, (held) => held);
      const reply = await clickPay(page);
      expect(reply).toMatchObject({ ok: false, code: 'not-clickable', reason: 'covered by [e2] clickable "Ad"' });
      expect(page.pressed()).toBe(false);
      expect(page.sent.some((s) => s.method === 'Runtime.releaseObject' && s.params.objectId === 'hit-1')).toBe(true);
    });
  }

  it("C-1: does not press on a node in another site's frame that this world cannot reach, and says why", async () => {
    const page = shadowTarget('<div></div>', () => null);
    const reply = await clickPay(page);
    expect(reply).toMatchObject({ ok: false, code: 'not-clickable', reason: CLICK_ELSEWHERE_REASON });
    expect(reply.ok ? null : reply.walk).not.toBeNull();
    expect(page.pressed()).toBe(false);
  });

  it("O-1: a click or type on another site's full-page frame, by the ref and name its covered reason showed, sends no input and answers not-clickable", async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.cover('SP Consent Message');
    const covered = await clickPay(page);
    expect(covered).toMatchObject({
      ok: false,
      code: 'not-clickable',
      reason: coveredReason(2, 'clickable', 'SP Consent Message'),
    });
    const seen = { role: 'clickable', name: 'SP Consent Message' };
    const origin = 'https://example.com';
    const clicked = await page.driver.run({ kind: 'click', ref: 2, origin, tab: 1, seen }, fakeControl({ next: 3 }));
    expect(clicked).toMatchObject({ ok: false, code: 'not-clickable', reason: CLICK_ELSEWHERE_REASON });
    expect(clicked.ok ? null : clicked.walk).not.toBeNull();
    const typed = await page.driver.run(
      { kind: 'type', ref: 2, text: 'yes', press: 'Enter', origin, tab: 1, seen },
      fakeControl({ next: 3 }),
    );
    expect(typed).toMatchObject({ ok: false, code: 'not-clickable', reason: CLICK_ELSEWHERE_REASON });
    expect([readAgentTabReply(clicked), readAgentTabReply(typed)]).toEqual([clicked, typed]);
    expect(page.sent.filter((s) => s.method.startsWith('Input.'))).toEqual([]);
  });

  it("C-1: the host keeps the reason line of a click held back from another site's frame, so the model reads why", () => {
    expect(isBrowserReason('not-clickable', CLICK_ELSEWHERE_REASON)).toBe(true);
    expect(formatErrorText('not-clickable', CLICK_ELSEWHERE_REASON).split('\n')[2]).toBe(
      `reason: ${CLICK_ELSEWHERE_REASON}`,
    );
  });

  it('C-1: presses a button of the target in its closed shadow root, after the hit test and at its point', async () => {
    const page = shadowTarget('<button>Pay now</button>', (held) => held);
    expect(await clickPay(page)).toMatchObject({ ok: true, page: { target: { ref: 1, role: 'button', name: 'Pay' } } });
    const asked = page.index('DOM.getNodeForLocation');
    expect(page.sent[asked]!.params).toEqual({ x: 60, y: 20, includeUserAgentShadowDOM: false });
    expect(asked).toBeLessThan(page.index('Input.dispatchMouseEvent', 'mousePressed'));
    expect(page.sent[page.index('Input.dispatchMouseEvent', 'mousePressed')]!.params).toMatchObject({ x: 60, y: 20 });
  });

  it('C-1: hit tests a plain button of a scrolled page at its document point and presses at that very spot', async () => {
    const page = shadowTarget(null, (_held, host) => host, { x: 0, y: 150.5 });
    expect(await clickPay(page)).toMatchObject({ ok: true });
    expect(page.sent[page.index('DOM.getNodeForLocation')]!.params).toMatchObject({ x: 60, y: 171 });
    expect(page.sent[page.index('Input.dispatchMouseEvent', 'mousePressed')]!.params).toMatchObject({ x: 60, y: 20.5 });
  });

  it('C-1: does not press when Stop lands while Chromium hit tests the point', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    const release = page.hold('DOM.getNodeForLocation');
    let gate: 'stopped' | null = null;
    const pending = clickPay(page, { gate: () => gate });
    await vi.waitFor(() => expect(page.index('DOM.getNodeForLocation')).not.toBe(-1));
    gate = 'stopped';
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'stopped' });
    expect(page.pressed()).toBe(false);
  });

  for (const method of ['DOM.resolveNode', 'Runtime.callFunctionOn']) {
    it(`P-1: stale hit test: does not press when another site's frame moves over the target while ${method} is pending`, async () => {
      const page = shadowTarget(null, (_held, host) => host);
      const release = page.hold(method);
      const pending = clickPay(page);
      await vi.waitFor(() => expect(page.index(method)).not.toBe(-1));
      page.cover();
      release();
      expect(await pending).toMatchObject({ ok: false, code: 'not-clickable', reason: CLICK_ELSEWHERE_REASON });
      expect(page.pressed()).toBe(false);
    });
  }

  it('P-1: page moved: does not press when the page scrolls while DOM.resolveNode is pending', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    const release = page.hold('DOM.resolveNode');
    const pending = clickPay(page);
    await vi.waitFor(() => expect(page.index('DOM.resolveNode')).not.toBe(-1));
    page.scrollTo(0, 40);
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'not-clickable', reason: PAGE_MOVED_REASON });
    expect(page.pressed()).toBe(false);
  });

  it('P-1: the host keeps the reason line of a click held back because the page moved, so the model reads why', () => {
    expect(isBrowserReason('not-clickable', PAGE_MOVED_REASON)).toBe(true);
    expect(formatErrorText('not-clickable', PAGE_MOVED_REASON).split('\n')[2]).toBe(`reason: ${PAGE_MOVED_REASON}`);
  });

  it('P-1: hit tests the point and reads the layout again as the last commands before the press, and presses when both still match', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    expect(await clickPay(page)).toMatchObject({ ok: true });
    const moveAt = page.index('Input.dispatchMouseEvent', 'mouseMoved');
    const pressAt = page.index('Input.dispatchMouseEvent', 'mousePressed');
    const before = page.sent.slice(moveAt + 1, pressAt).filter((s) => s.method !== 'Runtime.releaseObject');
    expect(before.slice(-3)).toEqual(LAST_CHECKS);
    expect(before.filter((s) => s.method === 'DOM.getNodeForLocation')).toHaveLength(2);
  });

  it('P-1: page moved: sends the last hit test and layout read together, with no answer between them', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.hold('DOM.getNodeForLocation')();
    const release = page.hold('DOM.getNodeForLocation');
    const pending = clickPay(page);
    await vi.waitFor(() => expect(page.sent.filter((s) => s.method === 'DOM.getNodeForLocation')).toHaveLength(2));
    const second = page.sent.findLastIndex((s) => s.method === 'DOM.getNodeForLocation');
    await vi.waitFor(() => expect(page.sent[second + 1]?.method).toBe('Page.getLayoutMetrics'));
    expect(page.pressed()).toBe(false);
    release();
    expect(await pending).toMatchObject({ ok: true });
  });

  it("R16 P-1: a press that moves another site's frame under the pointer gets no release there, and answers sent, not clicked", async () => {
    vi.useFakeTimers();
    const page = shadowTarget(null, (_held, host) => host);
    page.hold('Input.dispatchMouseEvent')();
    const release = page.hold('Input.dispatchMouseEvent');
    const pending = clickPay(page);
    for (let i = 0; i < 100 && !page.pressed(); i += 1) await vi.advanceTimersByTimeAsync(10);
    expect(page.pressed()).toBe(true);
    page.cover();
    release();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(page.index('Input.dispatchMouseEvent', 'mouseReleased')).toBe(-1);
  });

  it('R16 P-1: the release goes right after a hit test of its point finds the target pressed, at that point', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    expect(await clickPay(page)).toMatchObject({ ok: true });
    const pressAt = page.index('Input.dispatchMouseEvent', 'mousePressed');
    const releaseAt = page.index('Input.dispatchMouseEvent', 'mouseReleased');
    const between = page.sent.slice(pressAt + 1, releaseAt).filter((s) => s.method !== 'Runtime.releaseObject');
    expect(between.filter((s) => s.method === 'Runtime.callFunctionOn')).toHaveLength(3);
    expect(between.slice(-4)).toEqual([...LAST_CHECKS, CAPTURE_CHECK]);
    expect(page.sent[releaseAt]!.params).toMatchObject({ x: 60, y: 20 });
  });

  it("R16 M1: another site's frame that moved over the target during the highlight gets no mouse move, and nothing was done", async () => {
    const page = shadowTarget(null, (_held, host) => host);
    const release = page.hold('Overlay.highlightNode');
    const pending = clickPay(page);
    await vi.waitFor(() => expect(page.index('Overlay.highlightNode')).not.toBe(-1));
    page.cover();
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'not-clickable' });
    expect(page.index('Input.dispatchMouseEvent')).toBe(-1);
  });

  it('R16 M1: the mouse move goes right after a hit test of its point finds the target, at that point', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    expect(await clickPay(page)).toMatchObject({ ok: true });
    const moveAt = page.index('Input.dispatchMouseEvent', 'mouseMoved');
    const before = page.sent.slice(0, moveAt).filter((s) => s.method !== 'Runtime.releaseObject');
    expect(before.filter((s) => s.method === 'Runtime.callFunctionOn')).toHaveLength(2);
    expect(before.slice(-3)).toEqual(LAST_CHECKS);
    expect(page.sent[moveAt]!.params).toMatchObject({ x: 60, y: 20 });
  });

  // The hit tests of a click, in order: before the move 1 and 2 (its last), before the press 3 and 4, before the
  // release 5 and 6.
  it('R17 P-1: stale identity: a button renamed after its role and name were read, during the last hit test before the press, gets no press, and a fresh list asks for a new click', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.tap('DOM.getNodeForLocation', 4, () => page.rename('Refund'));
    const reply = await clickPay(page);
    expect(reply).toMatchObject({ ok: false, code: 'page-changed', reason: null });
    expect(reply.ok ? null : reply.walk).not.toBeNull();
    expect(page.pressed()).toBe(false);
  });

  it('R17 P-1: stale identity: a button renamed after its role and name were read, during the last hit test before the release, gets no release, and answers sent, not clicked', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.tap('DOM.getNodeForLocation', 6, () => page.rename('Refund'));
    expect(await clickPay(page)).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(page.pressed()).toBe(true);
    expect(page.index('Input.dispatchMouseEvent', 'mouseReleased')).toBe(-1);
  });

  const long = 'p'.repeat(240);

  it('R17 M2: cut name: a button renamed past the 200 characters a name is cut to, at the last hit test before the press, gets no press', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.rename(`${long} preview`);
    page.tap('DOM.getNodeForLocation', 4, () => page.rename(`${long} publish`));
    expect(await clickPay(page)).toMatchObject({ ok: false, code: 'page-changed' });
    expect(page.pressed()).toBe(false);
  });

  it('R17 M2: cut name: a button renamed past the 200 characters a name is cut to, at the last hit test before the release, gets no release', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.rename(`${long} preview`);
    page.tap('DOM.getNodeForLocation', 6, () => page.rename(`${long} publish`));
    expect(await clickPay(page)).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(page.index('Input.dispatchMouseEvent', 'mouseReleased')).toBe(-1);
  });

  it('R17 M2: a long name that stays the same is pressed and released', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.rename(`${long} preview`);
    expect(await clickPay(page)).toMatchObject({ ok: true, page: { target: { name: 'p'.repeat(200) } } });
  });

  it('R18 P-1: pointer capture: a press handler that gives the pointer capture to another element gets no release, and answers sent, not clicked', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.captureOnPress('other');
    expect(await clickPay(page)).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(page.pressed()).toBe(true);
    expect(page.index('Input.dispatchMouseEvent', 'mouseReleased')).toBe(-1);
  });

  it('R18 P-2: hover move: the move before the press says no button is down, and counts no click', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    expect(await clickPay(page)).toMatchObject({ ok: true });
    const moveAt = page.index('Input.dispatchMouseEvent', 'mouseMoved');
    expect(page.sent[moveAt]!.params).toEqual({ type: 'mouseMoved', x: 60, y: 20, button: 'none', buttons: 0 });
  });

  it('R18 M2: pointer capture: an element in a closed shadow root that took the capture got the release, so the click answers sent, not clicked', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.captureAtRelease('closed');
    expect(await clickPay(page)).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(page.index('Input.dispatchMouseEvent', 'mouseReleased')).not.toBe(-1);
  });

  it('R18 M2: pointer capture: another element that took the capture after the last check before the release got it, so the click answers sent, not clicked', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.captureAtRelease('late');
    expect(await clickPay(page)).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
  });

  it('R18 M2: pointer capture the target took, handed to it at the release, keeps the click done', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.captureAtRelease('self');
    expect(await clickPay(page)).toMatchObject({ ok: true, page: { target: { ref: 1, name: 'Pay' } } });
  });

  it('R18 P-1: pointer capture the target takes for itself keeps the release on it, so the click goes', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.captureOnPress('self');
    expect(await clickPay(page)).toMatchObject({ ok: true, page: { target: { ref: 1, name: 'Pay' } } });
    expect(page.index('Input.dispatchMouseEvent', 'mouseReleased')).not.toBe(-1);
  });

  it('R17 P-1: stale identity: a button renamed after its role and name were read, during the last hit test before the mouse move, gets no move', async () => {
    const page = shadowTarget(null, (_held, host) => host);
    page.tap('DOM.getNodeForLocation', 2, () => page.rename('Refund'));
    expect(await clickPay(page)).toMatchObject({ ok: false, code: 'page-changed' });
    expect(page.index('Input.dispatchMouseEvent')).toBe(-1);
  });
});

describe('a key checks again right before it goes', () => {
  const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
  const typeEnter: AgentTabOp = {
    kind: 'type',
    ref: 3,
    text: 'cats',
    press: 'Enter',
    origin: 'https://example.com',
    tab: 1,
    seen: SEARCH,
  };
  const isPageKey = (s: { method: string; params: Record<string, unknown> }): boolean =>
    String(s.params.expression).startsWith('__mlx.pageKey(');

  /** A focus request the test answers. */
  function heldFocus() {
    let answer!: (id: string | null) => void;
    const asked = vi.fn(() => new Promise<string | null>((resolve) => (answer = resolve)));
    return { asked, answer: (id: string | null) => answer(id) };
  }

  it('does not press Enter when Take over lands while the SPA focuses the tab', async () => {
    const { cdp, was } = heldCdp();
    const focus = heldFocus();
    const keyDone = vi.fn();
    let gate: 'user-control' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(press, fakeControl({ gate: () => gate, focus: focus.asked, keyDone }));
    await vi.waitFor(() => expect(focus.asked).toHaveBeenCalled());
    gate = 'user-control';
    focus.answer('f-1');
    expect(await pending).toMatchObject({ ok: false, code: 'user-control' });
    expect(was('Input.dispatchKeyEvent')).toBe(false);
    expect(keyDone).toHaveBeenCalledWith('f-1');
  });

  it('does not send a page key when Stop lands while the SPA is asked for focus', async () => {
    const { cdp, sent } = heldCdp();
    const focus = heldFocus();
    let gate: 'stopped' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(press, fakeControl({ gate: () => gate, focus: focus.asked }));
    await vi.waitFor(() => expect(focus.asked).toHaveBeenCalled());
    gate = 'stopped';
    focus.answer(null);
    expect(await pending).toMatchObject({ ok: false, code: 'stopped' });
    expect(sent.some(isPageKey)).toBe(false);
  });

  it('types but does not press Enter on a new page the typing started, and says so', async () => {
    const { cdp, sent, hold, was } = heldCdp();
    const isType = (method: string, params: Record<string, unknown>): boolean =>
      method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.type(');
    const release = hold(isType);
    let url = 'https://example.com/';
    const driver = createDriver({ cdp, page: fakePage({ url: () => url }), mode: () => 'chat', dark: () => false });
    const pending = driver.run(typeEnter, fakeControl({ next: 9, focus: async () => 'f-1' }));
    await vi.waitFor(() => expect(sent.some((s) => isType(s.method, s.params))).toBe(true));
    driver.navigationStarted();
    url = 'https://other.example/';
    driver.message('Page.frameNavigated', { frame: { id: 'main' } });
    driver.loadStopped();
    release();
    expect(await pending).toMatchObject({
      ok: true,
      page: { target: { ref: 3, role: 'textbox', name: 'Search' }, pressed: null },
    });
    expect(was('Input.dispatchKeyEvent')).toBe(false);
  });

  it('types but does not press Enter when the typing started a navigation on the same site', async () => {
    const { cdp, sent, hold, was } = heldCdp();
    const isType = (method: string, params: Record<string, unknown>): boolean =>
      method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.type(');
    const release = hold(isType);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(typeEnter, fakeControl({ next: 9, focus: async () => 'f-1' }));
    await vi.waitFor(() => expect(sent.some((s) => isType(s.method, s.params))).toBe(true));
    driver.navigationStarted();
    driver.loadStopped();
    release();
    expect(await pending).toMatchObject({ ok: true, page: { pressed: null } });
    expect(was('Input.dispatchKeyEvent')).toBe(false);
  });

  it('types, then answers sent-taken-over and presses no Enter when Take over lands while the SPA focuses the tab', async () => {
    const { cdp, sent, was } = heldCdp();
    const focus = heldFocus();
    let gate: 'user-control' | null = null;
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(typeEnter, fakeControl({ next: 9, gate: () => gate, focus: focus.asked }));
    await vi.waitFor(() => expect(focus.asked).toHaveBeenCalled());
    gate = 'user-control';
    focus.answer('f-1');
    expect(await pending).toMatchObject({ ok: false, code: 'sent-taken-over', page: { target: null, pressed: null } });
    expect(sent.some((s) => String(s.params.expression).startsWith('__mlx.type('))).toBe(true);
    expect(was('Input.dispatchKeyEvent')).toBe(false);
  });

  it('presses Enter as a real key when nothing changed', async () => {
    const { cdp, sent } = heldCdp();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const keyDone = vi.fn();
    const reply = await driver.run(press, fakeControl({ focus: async () => 'f-1', keyDone }));
    expect(reply).toMatchObject({ ok: true });
    expect(sent.filter((s) => s.method === 'Input.dispatchKeyEvent').map((s) => s.params.type)).toEqual([
      'keyDown',
      'keyUp',
    ]);
    expect(keyDone).toHaveBeenCalledWith('f-1');
  });
});

describe('P-4: an Enter the page agent cannot send as the browser would is not reported as pressed', () => {
  const refused = { done: 'refused' };

  it('P-4: answers not-clickable with a fresh list, and no reason, to a press of Enter the page agent refused', async () => {
    const { cdp } = heldCdp({ pageKey: refused });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
    const reply = await driver.run(press, fakeControl({ next: 9 }));
    expect(reply).toMatchObject({ ok: false, code: 'not-clickable', reason: null, walk: { ...WALK, doc: 'doc-1' } });
  });

  it('P-4: types the text but leaves out an Enter the page agent refused', async () => {
    const { cdp } = heldCdp({ pageKey: refused });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const type: AgentTabOp = {
      kind: 'type',
      ref: 3,
      text: 'cats',
      press: 'Enter',
      origin: 'https://example.com',
      tab: 1,
      seen: SEARCH,
    };
    expect(await driver.run(type, fakeControl({ next: 9 }))).toMatchObject({ ok: true, page: { pressed: null } });
  });

  it('P-4: still answers Enter as pressed when the page agent submitted, or did nothing as the browser would', async () => {
    for (const done of ['submit', 'none']) {
      const { cdp } = heldCdp({ pageKey: { done } });
      const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
      const type: AgentTabOp = {
        kind: 'type',
        ref: 3,
        text: 'cats',
        press: 'Enter',
        origin: 'https://example.com',
        tab: 1,
        seen: SEARCH,
      };
      expect(await driver.run(type, fakeControl({ next: 9 }))).toMatchObject({ ok: true, page: { pressed: 'Enter' } });
    }
  });
});

describe('a real key goes only to a document of the page itself', () => {
  const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
  const typeEnter: AgentTabOp = {
    kind: 'type',
    ref: 3,
    text: 'cats',
    press: 'Enter',
    origin: 'https://example.com',
    tab: 1,
    seen: SEARCH,
  };

  const elsewhere = "the focus may be in another site's frame";

  it('presses no Enter when the focus stayed in a frame of another site after Hand back, and says why', async () => {
    const { cdp, was } = heldCdp({ keyTarget: null });
    const keyDone = vi.fn();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const reply = await driver.run(press, fakeControl({ focus: async () => 'f-1', keyDone }));
    expect(reply).toMatchObject({
      ok: false,
      code: 'not-clickable',
      reason: elsewhere,
      walk: { ...WALK, doc: 'doc-1' },
    });
    expect(KEY_ELSEWHERE_REASON).toBe(elsewhere);
    expect(isBrowserReason('not-clickable', elsewhere)).toBe(true);
    expect(was('Input.dispatchKeyEvent')).toBe(false);
    expect(keyDone).toHaveBeenCalledWith('f-1');
  });

  it('presses no Enter when the focus is inside a closed shadow root it cannot see into, and says why', async () => {
    const { cdp, was } = heldCdp({ shadowRoots: ['closed'] });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(press, fakeControl({ focus: async () => 'f-1' }))).toMatchObject({
      ok: false,
      code: 'not-clickable',
      reason: elsewhere,
    });
    expect(was('Input.dispatchKeyEvent')).toBe(false);
  });

  it('types but presses no Enter when the focus is in a frame of another site, and says so', async () => {
    const { cdp, was } = heldCdp({ keyTarget: null });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(typeEnter, fakeControl({ next: 9, focus: async () => 'f-1' }))).toMatchObject({
      ok: true,
      page: { target: { ref: 3 }, pressed: null },
    });
    expect(was('Input.dispatchKeyEvent')).toBe(false);
  });

  const isKey = (s: { method: string }): boolean => s.method === 'Input.dispatchKeyEvent';

  it('presses no Enter when the focus moves into a frame of another site while the focused node is described', async () => {
    const answers: { keyStill?: 'focused' | 'blurred' | 'moved' } = {};
    const { cdp, sent, hold, was } = heldCdp(answers);
    const release = hold((method) => method === 'DOM.describeNode');
    const keyDone = vi.fn();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(press, fakeControl({ focus: async () => 'f-1', keyDone }));
    await vi.waitFor(() => expect(sent.some((s) => s.method === 'DOM.describeNode')).toBe(true));
    answers.keyStill = 'moved';
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'not-clickable', reason: elsewhere });
    expect(was('Input.dispatchKeyEvent')).toBe(false);
    expect(keyDone).toHaveBeenCalledWith('f-1');
  });

  it("R14 P-3: sends no key up once the key down moved the focus into another site's frame, and answers that the key was sent, not pressed", async () => {
    const answers: { keyStill?: 'focused' | 'blurred' | 'moved'; keyTarget?: string | null } = {};
    const { cdp, sent, hold } = heldCdp(answers);
    const release = hold((method, params) => method === 'Input.dispatchKeyEvent' && params.type === 'keyDown');
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(press, fakeControl({ focus: async () => 'f-1' }));
    await vi.waitFor(() => expect(sent.some(isKey)).toBe(true));
    answers.keyStill = 'moved';
    answers.keyTarget = null;
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(sent.filter(isKey).map((s) => s.params.type)).toEqual(['keyDown']);
  });

  it("R14 P-3: a type whose Enter's key down moved the focus into another site's frame leaves the key out", async () => {
    const answers: { keyStill?: 'focused' | 'blurred' | 'moved'; keyTarget?: string | null } = {};
    const { cdp, sent, hold } = heldCdp(answers);
    const release = hold((method, params) => method === 'Input.dispatchKeyEvent' && params.type === 'keyDown');
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const typeEnter: AgentTabOp = {
      kind: 'type',
      ref: 3,
      text: 'cats',
      press: 'Enter',
      origin: 'https://example.com',
      tab: 1,
      seen: SEARCH,
    };
    const pending = driver.run(typeEnter, fakeControl({ next: 9, focus: async () => 'f-1' }));
    await vi.waitFor(() => expect(sent.some(isKey)).toBe(true));
    answers.keyStill = 'moved';
    answers.keyTarget = null;
    release();
    expect(await pending).toMatchObject({ ok: true, page: { pressed: null } });
    expect(sent.filter(isKey).map((s) => s.params.type)).toEqual(['keyDown']);
  });

  it('asks where the focus is right before each key event it sends', async () => {
    const { cdp, sent } = heldCdp();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(press, fakeControl({ focus: async () => 'f-1' }))).toMatchObject({ ok: true });
    const keys = sent.flatMap((s, at) => (isKey(s) ? [at] : []));
    expect(keys).toHaveLength(2);
    for (const at of keys) expect(sent[at - 1]!.params.expression).toBe('__mlx.keyStill()');
  });

  it('presses Enter on a field of the page itself, a field with only its own shadow root', async () => {
    const { cdp, sent } = heldCdp({ shadowRoots: ['user-agent'] });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(press, fakeControl({ focus: async () => 'f-1' }))).toMatchObject({ ok: true });
    expect(sent.filter((s) => s.method === 'Input.dispatchKeyEvent')).toHaveLength(2);
    const check = sent.findIndex((s) => s.params.expression === '__mlx.keyTarget()');
    expect(check).toBeGreaterThan(-1);
    expect(check).toBeLessThan(sent.findIndex((s) => s.method === 'Input.dispatchKeyEvent'));
  });
});

describe('P-1: the Enter of a type goes only to the field the text went into', () => {
  /**
   * Two forms under the real page agent on a happy-dom page: a search field in form `a` and a note field in form `b`.
   * With `moveFocus`, the search field's input handler focuses the note field. Submits are recorded by form id.
   */
  async function twoForms(moveFocus: boolean, focus: OpControl['focus']) {
    const win = new Window({ url: 'https://example.com/' });
    win.document.body.innerHTML =
      '<form id="a"><input id="q" aria-label="Search"><button>Search</button></form>' +
      '<form id="b"><input id="note" aria-label="Note"><button>Delete</button></form>';
    const q = (selector: string): HTMLElement => win.document.querySelector(selector) as unknown as HTMLElement;
    const submits: string[] = [];
    for (const id of ['a', 'b']) {
      q(`#${id}`).addEventListener('submit', (event) => {
        event.preventDefault();
        submits.push(id);
      });
    }
    if (moveFocus) q('#q').addEventListener('input', () => q('#note').focus());
    const measure: Partial<Measure> = {
      box: () => ({ left: 10, top: 10, width: 100, height: 20 }),
      view: () => ({ w: 1000, h: 800, x: 0, y: 0 }),
      shown: () => true,
      cursor: () => 'auto',
      at: () => null,
      reveal: () => undefined,
      scrolls: () => false,
    };
    let agent: PageAgent | null = null;
    let hosts: unknown[] = [];
    const sent: Array<{ method: string; params: Record<string, unknown> }> = [];
    const send = async (method: string, params: Record<string, unknown> = {}): Promise<unknown> => {
      sent.push({ method, params });
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
      if (method === 'Runtime.getProperties') return listedHosts(hosts);
      if (method !== 'Runtime.evaluate') return {};
      const expression = String(params.expression);
      if (expression.includes('globalThis.__mlx =')) {
        agent = pageAgent(win as unknown as globalThis.Window & typeof globalThis, PAGE_CAPS, measure);
        return { result: { value: agent.doc } };
      }
      if (expression.startsWith('__mlx.quiet(')) return { result: { value: true } };
      // oxlint-disable-next-line no-implied-eval -- runs MAIN's expression on the page agent, as the isolated world does.
      const ran = new Function('__mlx', `return ${expression};`)(agent) as unknown;
      if (expression.startsWith('__mlx.keyHosts(')) {
        hosts = ran as unknown[];
        return { result: { objectId: 'hosts-1' } };
      }
      if (params.returnByValue === false) return { result: ran === null ? { value: null } : { objectId: 'node-1' } };
      return { result: { value: ran } };
    };
    const driver = createDriver({
      cdp: { send, sendNow: send, ready: async () => undefined },
      page: fakePage(),
      mode: () => 'chat',
      dark: () => false,
    });
    const control = fakeControl();
    const listed = await driver.run(snapshot, control);
    const search = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Search');
    if (search === undefined || search.t !== 'c') throw new Error('no search field');
    const reply = await driver.run(
      {
        kind: 'type',
        ref: search.ref,
        text: 'cats',
        press: 'Enter',
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(search),
      },
      fakeControl({ next: control.next, focus }),
    );
    return { reply, submits, keys: sent.filter((s) => s.method === 'Input.dispatchKeyEvent').length };
  }

  it('P-1: a real Enter is not sent to the field of another form that the typing moved the focus to', async () => {
    const { reply, keys } = await twoForms(true, async () => 'f-1');
    expect(reply).toMatchObject({ ok: true, page: { target: { role: 'textbox', name: 'Search' }, pressed: null } });
    expect(keys).toBe(0);
  });

  it('P-1: an Enter as page events does not submit another form that the typing moved the focus to', async () => {
    const { reply, submits } = await twoForms(true, async () => null);
    expect(reply).toMatchObject({ ok: true, page: { target: { role: 'textbox', name: 'Search' }, pressed: null } });
    expect(submits).toEqual([]);
  });

  it('P-1: still presses Enter in the field the text went into, as a real key or as page events', async () => {
    const real = await twoForms(false, async () => 'f-1');
    expect(real.reply).toMatchObject({ ok: true, page: { pressed: 'Enter' } });
    expect(real.keys).toBe(2);
    const events = await twoForms(false, async () => null);
    expect(events.reply).toMatchObject({ ok: true, page: { pressed: 'Enter' } });
    expect(events.submits).toEqual(['a']);
  });
});

describe('R8 P-1: a real key goes only while the page of the tab owns the focus', () => {
  /**
   * A search form under the real page agent on a happy-dom page, its field focused. `hold(match)` keeps the next
   * command `match` takes until its release runs. `blur()` takes the focus from the document and leaves its active
   * element as it was, as a page does when another tab of the window or another app takes the focus.
   */
  function focusedField(html = '<form id="a"><input id="q" aria-label="Search"><button>Search</button></form>') {
    const win = new Window({ url: 'https://example.com/' });
    win.document.body.innerHTML = html;
    let owns = true;
    (win.document as unknown as { hasFocus(): boolean }).hasFocus = () => owns;
    const measure: Partial<Measure> = {
      box: () => ({ left: 10, top: 10, width: 100, height: 20 }),
      view: () => ({ w: 1000, h: 800, x: 0, y: 0 }),
      shown: () => true,
      cursor: () => 'auto',
      at: () => null,
      reveal: () => undefined,
      scrolls: () => false,
    };
    let agent: PageAgent | null = null;
    let hosts: unknown[] = [];
    const sent: Array<{ method: string; params: Record<string, unknown> }> = [];
    const holds: Array<{ match: (method: string, params: Record<string, unknown>) => boolean; until: Promise<void> }> =
      [];
    const send = async (method: string, params: Record<string, unknown> = {}): Promise<unknown> => {
      sent.push({ method, params });
      const at = holds.findIndex((h) => h.match(method, params));
      if (at !== -1) await holds.splice(at, 1)[0]!.until;
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
      if (method === 'Runtime.getProperties') return listedHosts(hosts);
      if (method !== 'Runtime.evaluate') return {};
      const expression = String(params.expression);
      if (expression.includes('globalThis.__mlx =')) {
        agent = pageAgent(win as unknown as globalThis.Window & typeof globalThis, PAGE_CAPS, measure);
        return { result: { value: agent.doc } };
      }
      if (expression.startsWith('__mlx.quiet(')) return { result: { value: true } };
      // oxlint-disable-next-line no-implied-eval -- runs MAIN's expression on the page agent, as the isolated world does.
      const ran = new Function('__mlx', `return ${expression};`)(agent) as unknown;
      if (expression.startsWith('__mlx.keyHosts(')) {
        hosts = ran as unknown[];
        return { result: { objectId: 'hosts-1' } };
      }
      if (params.returnByValue === false) return { result: ran === null ? { value: null } : { objectId: 'node-1' } };
      return { result: { value: ran } };
    };
    const driver = createDriver({
      cdp: { send, sendNow: send, ready: async () => undefined },
      page: fakePage(),
      mode: () => 'chat',
      dark: () => false,
    });
    const hold = (match: (method: string, params: Record<string, unknown>) => boolean): (() => void) => {
      let release!: () => void;
      holds.push({ match, until: new Promise((resolve) => (release = resolve)) });
      return () => release();
    };
    const focusField = (): void => (win.document.querySelector('#q') as unknown as HTMLElement).focus();
    const keys = (): unknown[] => sent.filter((s) => s.method === 'Input.dispatchKeyEvent').map((s) => s.params.type);
    const q = (selector: string): HTMLElement => win.document.querySelector(selector) as unknown as HTMLElement;
    return { driver, sent, hold, keys, focusField, q, blur: () => (owns = false) };
  }

  const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
  const described = (method: string): boolean => method === 'DOM.describeNode';

  it('R8 P-1: presses no Enter when the page lost the focus while the focused node was described', async () => {
    const page = focusedField();
    page.focusField();
    const release = page.hold(described);
    const keyDone = vi.fn();
    const pending = page.driver.run(press, fakeControl({ focus: async () => 'f-1', keyDone }));
    await vi.waitFor(() => expect(page.sent.some((s) => described(s.method))).toBe(true));
    page.blur();
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'not-clickable', reason: KEY_ELSEWHERE_REASON });
    expect(page.keys()).toEqual([]);
    expect(keyDone).toHaveBeenCalledWith('f-1');
  });

  it('R8 P-1: types but presses no Enter when the page lost the focus while the typed field was described', async () => {
    const page = focusedField();
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const search = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Search');
    if (search === undefined || search.t !== 'c') throw new Error('no search field');
    const release = page.hold(described);
    const pending = page.driver.run(
      {
        kind: 'type',
        ref: search.ref,
        text: 'cats',
        press: 'Enter',
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(search),
      },
      fakeControl({ next: control.next, focus: async () => 'f-1' }),
    );
    await vi.waitFor(() => expect(page.sent.some((s) => described(s.method))).toBe(true));
    page.blur();
    release();
    expect(await pending).toMatchObject({ ok: true, page: { target: { name: 'Search' }, pressed: null } });
    expect(page.keys()).toEqual([]);
  });

  it('R8 P-1: sends no key up once the page lost the focus after the key down (R14 P-3: sent, not pressed)', async () => {
    const page = focusedField();
    page.focusField();
    const release = page.hold((method, params) => method === 'Input.dispatchKeyEvent' && params.type === 'keyDown');
    const pending = page.driver.run(press, fakeControl({ focus: async () => 'f-1' }));
    await vi.waitFor(() => expect(page.keys()).toEqual(['keyDown']));
    page.blur();
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(page.keys()).toEqual(['keyDown']);
  });

  it('R9 P-1: presses Enter on a page the focus ask focused, as one made in a window that is not active does', async () => {
    const page = focusedField();
    page.focusField();
    expect(await page.driver.run(press, fakeControl({ focus: async () => 'f-1' }))).toMatchObject({ ok: true });
    expect(page.keys()).toEqual(['keyDown', 'keyUp']);
  });

  it('R9 P-1: presses no key on a page that kept its focused field but not the focus', async () => {
    const page = focusedField();
    page.focusField();
    page.blur();
    expect(await page.driver.run(press, fakeControl({ focus: async () => 'f-1' }))).toMatchObject({
      ok: false,
      code: 'not-clickable',
      reason: KEY_ELSEWHERE_REASON,
    });
    expect(page.keys()).toEqual([]);
  });

  it('R9 P-1: presses no key after a switch to another tab and then out of the app while the node was described', async () => {
    const page = focusedField();
    page.focusField();
    const release = page.hold(described);
    const keyDone = vi.fn();
    const pending = page.driver.run(press, fakeControl({ focus: async () => 'f-1', keyDone }));
    await vi.waitFor(() => expect(page.sent.some((s) => described(s.method))).toBe(true));
    page.blur();
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'not-clickable', reason: KEY_ELSEWHERE_REASON });
    expect(page.keys()).toEqual([]);
    expect(keyDone).toHaveBeenCalledWith('f-1');
  });

  it('R9 P-1: types but presses no Enter after a switch to another tab and then out of the app', async () => {
    const page = focusedField();
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const search = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Search');
    if (search === undefined || search.t !== 'c') throw new Error('no search field');
    const release = page.hold(described);
    const pending = page.driver.run(
      {
        kind: 'type',
        ref: search.ref,
        text: 'cats',
        press: 'Enter',
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(search),
      },
      fakeControl({ next: control.next, focus: async () => 'f-1' }),
    );
    await vi.waitFor(() => expect(page.sent.some((s) => described(s.method))).toBe(true));
    page.blur();
    release();
    expect(await pending).toMatchObject({ ok: true, page: { target: { name: 'Search' }, pressed: null } });
    expect(page.keys()).toEqual([]);
  });
  it('R10 P-2: types but presses no Enter when the typed child of an editing host is replaced while the host is described', async () => {
    const page = focusedField(
      '<div contenteditable="true" id="host"><p contenteditable="true" id="inner" role="textbox" aria-label="Note">x</p></div>',
    );
    // As in Chromium, the editing host holds the focus of the field nested in it.
    page.q('#inner').addEventListener('input', () => page.q('#host').focus());
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const note = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Note');
    if (note === undefined || note.t !== 'c') throw new Error('no note field');
    const release = page.hold(described);
    const pending = page.driver.run(
      {
        kind: 'type',
        ref: note.ref,
        text: 'hi',
        press: 'Enter',
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(note),
      },
      fakeControl({ next: control.next, focus: async () => 'f-1' }),
    );
    await vi.waitFor(() => expect(page.sent.some((s) => described(s.method))).toBe(true));
    page.q('#host').innerHTML = '<p contenteditable="true">new</p>';
    release();
    expect(await pending).toMatchObject({ ok: true, page: { target: { name: 'Note' }, pressed: null } });
    expect(page.keys()).toEqual([]);
  });

  /** A type of "cats" with Enter into the search field, as `focus` answers the focus ask; `renamed` its new name. */
  async function typeSearch(page: ReturnType<typeof focusedField>, focus: () => Promise<string | null>) {
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const search = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Search');
    if (search === undefined || search.t !== 'c') throw new Error('no search field');
    return page.driver.run(
      {
        kind: 'type',
        ref: search.ref,
        text: 'cats',
        press: 'Enter',
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(search),
      },
      fakeControl({ next: control.next, focus }),
    );
  }
  const rename = (page: ReturnType<typeof focusedField>): void =>
    page.q('#q').setAttribute('aria-label', 'Delete account');

  it('R17 M1: stale identity: a type presses no Enter into its field renamed while the focused node was described', async () => {
    const page = focusedField();
    const release = page.hold(described);
    const pending = typeSearch(page, async () => 'f-1');
    await vi.waitFor(() => expect(page.sent.some((s) => described(s.method))).toBe(true));
    rename(page);
    release();
    expect(await pending).toMatchObject({ ok: true, page: { target: { name: 'Search' }, pressed: null } });
    expect(page.keys()).toEqual([]);
  });

  it('R17 M1: stale identity: a type sends no key up to its field renamed after the key down, and leaves the key out', async () => {
    const page = focusedField();
    const release = page.hold((method, params) => method === 'Input.dispatchKeyEvent' && params.type === 'keyDown');
    const pending = typeSearch(page, async () => 'f-1');
    await vi.waitFor(() => expect(page.keys()).toEqual(['keyDown']));
    rename(page);
    release();
    expect(await pending).toMatchObject({ ok: true, page: { target: { name: 'Search' }, pressed: null } });
    expect(page.keys()).toEqual(['keyDown']);
  });

  it('R17 M1: stale identity: a type sends no Enter as page events to its field its own input handler renamed', async () => {
    const page = focusedField();
    const seen: string[] = [];
    page.q('#q').addEventListener('input', () => rename(page));
    page.q('#q').addEventListener('keydown', () => seen.push('keydown'));
    page.q('#a').addEventListener('submit', (event) => {
      event.preventDefault();
      seen.push('submit');
    });
    expect(await typeSearch(page, async () => null)).toMatchObject({
      ok: true,
      page: { target: { name: 'Search' }, pressed: null },
    });
    expect(seen).toEqual([]);
  });

  it('R17 M1: a type into a field that keeps its role and name presses Enter, as a real key and as page events', async () => {
    for (const focus of [async () => 'f-1', async () => null]) {
      const page = focusedField();
      expect(await typeSearch(page, focus)).toMatchObject({ ok: true, page: { pressed: 'Enter' } });
    }
  });

  it("B-3: a type into a field named only by its placeholder, which the field's focus handler clears, writes the text and presses Enter, as a real key and as page events", async () => {
    for (const focus of [async () => 'f-1', async () => null]) {
      const page = focusedField('<form id="a"><input id="q" placeholder="Search"><button>Go</button></form>');
      page.q('#q').addEventListener('focus', () => page.q('#q').setAttribute('placeholder', ''));
      expect(await typeSearch(page, focus)).toMatchObject({
        ok: true,
        page: { target: { name: 'Search' }, pressed: 'Enter' },
      });
      expect((page.q('#q') as HTMLInputElement).value).toBe('cats');
      const note = focusedField('<div id="q" contenteditable="true" role="textbox" aria-placeholder="Search"></div>');
      note.q('#q').addEventListener('focus', () => note.q('#q').removeAttribute('aria-placeholder'));
      expect(await typeSearch(note, focus)).toMatchObject({ ok: true, page: { pressed: 'Enter' } });
      expect(note.q('#q').textContent).toBe('cats');
    }
  });

  it('R18 P-4: a type of a text an optional number field would drop is refused, with no input or change event and no Enter', async () => {
    for (const focus of [async () => 'f-1', async () => null]) {
      const page = focusedField(
        '<form id="a"><input id="q" type="number" aria-label="Amount"><button>Pay</button></form>',
      );
      const seen: string[] = [];
      for (const type of ['input', 'change', 'keydown', 'submit']) {
        page.q('#a').addEventListener(type, (event) => {
          if (type === 'submit') event.preventDefault();
          seen.push(type);
        });
      }
      const control = fakeControl();
      const listed = await page.driver.run(snapshot, control);
      const amount = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Amount');
      if (amount === undefined || amount.t !== 'c') throw new Error('no amount field');
      const reply = await page.driver.run(
        {
          kind: 'type',
          ref: amount.ref,
          text: 'twelve',
          press: 'Enter',
          origin: 'https://example.com',
          tab: 1,
          seen: seenOf(amount),
        },
        fakeControl({ next: control.next, focus }),
      );
      expect(reply).toMatchObject({ ok: false, code: 'not-editable', reason: TEXT_NOT_TAKEN_REASON });
      expect((page.q('#q') as HTMLInputElement).value).toBe('');
      expect(seen).toEqual([]);
      expect(page.keys()).toEqual([]);
    }
  });

  it('R18 M-2: a type of a text the field does not take answers not-editable with its reason, which the host prints', async () => {
    const taken = 'the field does not take this text';
    const page = focusedField('<input id="q" type="number" aria-label="Amount">');
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const amount = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Amount');
    if (amount === undefined || amount.t !== 'c') throw new Error('no amount field');
    const reply = await page.driver.run(
      {
        kind: 'type',
        ref: amount.ref,
        text: 'twelve',
        press: null,
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(amount),
      },
      fakeControl({ next: control.next }),
    );
    expect(reply).toMatchObject({ ok: false, code: 'not-editable', reason: taken });
    expect(TEXT_NOT_TAKEN_REASON).toBe(taken);
    expect(isBrowserReason('not-editable', taken)).toBe(true);
    expect(formatErrorText('not-editable', taken).split('\n')[2]).toBe(`reason: ${taken}`);
  });

  it('R11 P-3: a pick on a select that already holds the focus sends no Enter or Tab, as a real key or as page events', async () => {
    const got: unknown[] = [];
    for (const press of ['Enter', 'Tab'] as const) {
      for (const focus of [async () => 'f-1', async () => null]) {
        const page = focusedField(
          '<select id="size" aria-label="Size"><option>Small</option><option>Large</option></select><input id="next" aria-label="Next">',
        );
        const seen: string[] = [];
        for (const type of ['keydown', 'keyup']) page.q('#size').addEventListener(type, () => seen.push(type));
        page.q('#next').addEventListener('focus', () => seen.push('next focused'));
        const control = fakeControl();
        const listed = await page.driver.run(snapshot, control);
        const size = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Size');
        if (size === undefined || size.t !== 'c') throw new Error('no select');
        page.q('#size').focus();
        const reply = await page.driver.run(
          {
            kind: 'type',
            ref: size.ref,
            text: 'Large',
            press,
            origin: 'https://example.com',
            tab: 1,
            seen: seenOf(size),
          },
          fakeControl({ next: control.next, focus }),
        );
        got.push([press, reply.ok && reply.page, page.keys(), seen]);
      }
    }
    const none = { picked: 'Large', pressed: null };
    expect(got).toEqual(
      ['Enter', 'Enter', 'Tab', 'Tab'].map((press) => [press, expect.objectContaining(none), [], []]),
    );
  });

  it('R17 M-2: ambiguous pick: a dropdown text more than one option fits answers no-option with its reason, which the host prints', async () => {
    const alike = 'more than one option has this text';
    const page = focusedField(
      '<select id="size" aria-label="Size"><option>None</option><option>Other</option><option>Other</option></select>',
    );
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const size = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Size');
    if (size === undefined || size.t !== 'c') throw new Error('no select');
    const pick = (text: string): Promise<AgentTabReply> =>
      page.driver.run(
        { kind: 'type', ref: size.ref, text, press: null, origin: 'https://example.com', tab: 1, seen: seenOf(size) },
        fakeControl({ next: control.next }),
      );
    expect(await pick('other')).toMatchObject({ ok: false, code: 'no-option', reason: alike });
    expect(await pick('France')).toMatchObject({ ok: false, code: 'no-option', reason: null });
    expect((page.q('#size') as unknown as HTMLSelectElement).value).toBe('None');
    expect(OPTIONS_ALIKE_REASON).toBe(alike);
    expect(isBrowserReason('no-option', alike)).toBe(true);
    expect(formatErrorText('no-option', alike).split('\n')[2]).toBe(`reason: ${alike}`);
  });

  /**
   * A type of `text` with Enter into the field named Note, as `focus` answers the focus ask; `seen` gets each focus,
   * input, change, keydown and submit event the page saw.
   */
  async function typeNote(
    html: string,
    text: string,
    focus: () => Promise<string | null>,
    ready: (page: ReturnType<typeof focusedField>) => void = () => undefined,
  ) {
    const page = focusedField(html);
    ready(page);
    const seen: string[] = [];
    for (const type of ['focus', 'input', 'change', 'keydown', 'submit']) {
      page.q('#a').addEventListener(
        type,
        (event) => {
          if (type === 'submit') event.preventDefault();
          seen.push(type);
        },
        true,
      );
    }
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const note = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Note');
    if (note === undefined || note.t !== 'c') throw new Error('no note field');
    const reply = await page.driver.run(
      { kind: 'type', ref: note.ref, text, press: 'Enter', origin: 'https://example.com', tab: 1, seen: seenOf(note) },
      fakeControl({ next: control.next, focus }),
    );
    return { page, seen, reply, value: (page.q('#q') as HTMLTextAreaElement).value };
  }
  const focuses = [async () => 'f-1', async () => null];

  it('R28 L-1: maxlength bypass: a type longer than a textarea takes is refused before any focus, write or key, with a reason that names the limit', async () => {
    for (const focus of focuses) {
      const html =
        '<form id="a"><textarea id="q" aria-label="Note" maxlength="10"></textarea><button>Send</button></form>';
      const typed = await typeNote(html, 'abcdefghijk', focus);
      expect(typed.reply).toMatchObject({
        ok: false,
        code: 'not-editable',
        reason: 'the field takes at most 10 characters; the text has 11',
      });
      expect(typed.value).toBe('');
      expect(typed.seen).toEqual([]);
      expect(typed.page.keys()).toEqual([]);
    }
    expect(isBrowserReason('not-editable', textTooLongReason(10, 11))).toBe(true);
  });

  it('R28 L-1: maxlength bypass: a text as long as the limit still types and presses Enter', async () => {
    for (const focus of focuses) {
      const html = '<form id="a"><input id="q" aria-label="Note" maxlength="10"><button>Send</button></form>';
      const typed = await typeNote(html, 'abcdefghij', focus);
      expect(typed.reply).toMatchObject({ ok: true, page: { pressed: 'Enter' } });
      expect(typed.value).toBe('abcdefghij');
    }
  });

  it('R28 L-1: maxlength bypass: an emoji counts as the two UTF-16 units the browser counts', async () => {
    const html = '<form id="a"><input id="q" type="search" aria-label="Note" maxlength="10"><button>Go</button></form>';
    const over = await typeNote(html, `abcdefghi${'\u{1F600}'}`, async () => null);
    expect(over.reply).toMatchObject({
      ok: false,
      code: 'not-editable',
      reason: 'the field takes at most 10 characters; the text has 11',
    });
    expect(over.value).toBe('');
    expect(over.seen).toEqual([]);
    const fits = await typeNote(html, `abcdefgh${'\u{1F600}'}`, async () => null);
    expect(fits.reply).toMatchObject({ ok: true });
    expect(fits.value).toBe(`abcdefgh${'\u{1F600}'}`);
  });

  it('R28 L-1: maxlength bypass: a maxlength a focus handler sets is caught before the write', async () => {
    for (const focus of focuses) {
      const html = '<form id="a"><input id="q" aria-label="Note"><button>Send</button></form>';
      const page = focusedField(html);
      page.q('#q').addEventListener('focus', () => page.q('#q').setAttribute('maxlength', '3'));
      const seen: string[] = [];
      for (const type of ['input', 'change', 'keydown', 'submit']) {
        page.q('#a').addEventListener(type, (event) => {
          if (type === 'submit') event.preventDefault();
          seen.push(type);
        });
      }
      const control = fakeControl();
      const listed = await page.driver.run(snapshot, control);
      const note = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Note');
      if (note === undefined || note.t !== 'c') throw new Error('no note field');
      const reply = await page.driver.run(
        {
          kind: 'type',
          ref: note.ref,
          text: 'cats',
          press: 'Enter',
          origin: 'https://example.com',
          tab: 1,
          seen: seenOf(note),
        },
        fakeControl({ next: control.next, focus }),
      );
      expect(reply).toMatchObject({
        ok: false,
        code: 'not-editable',
        reason: 'the field takes at most 3 characters; the text has 4',
      });
      expect((page.q('#q') as HTMLInputElement).value).toBe('');
      expect(seen).toEqual([]);
      expect(page.keys()).toEqual([]);
    }
  });

  it('R28 L-1: maxlength bypass: a number field, which has no length limit, still takes a longer text', async () => {
    const html = '<form id="a"><input id="q" type="number" aria-label="Note" maxlength="2"><button>Pay</button></form>';
    const typed = await typeNote(html, '125', async () => null);
    expect(typed.reply).toMatchObject({ ok: true });
    expect(typed.value).toBe('125');
  });

  it('R29 N-2: minlength bypass: a text shorter than a required minlength field takes is refused before any focus, write, key or submit, with a reason that names the limit', async () => {
    for (const field of [
      '<input id="q" aria-label="Note" minlength="8" required>',
      '<textarea id="q" aria-label="Note" minlength="8" required></textarea>',
    ]) {
      for (const focus of focuses) {
        const typed = await typeNote(`<form id="a">${field}<button>Send</button></form>`, 'abc', focus);
        expect(typed.reply).toMatchObject({
          ok: false,
          code: 'not-editable',
          reason: 'the field takes at least 8 characters; the text has 3',
        });
        expect(typed.value).toBe('');
        expect(typed.seen).toEqual([]);
        expect(typed.page.keys()).toEqual([]);
      }
    }
    expect(isBrowserReason('not-editable', textTooShortReason(8, 3))).toBe(true);
  });

  it('R29 N-2: minlength bypass: a text as long as the minlength types, presses Enter and submits', async () => {
    const html = '<form id="a"><input id="q" aria-label="Note" minlength="8" required><button>Send</button></form>';
    const real = await typeNote(html, 'abcdefgh', async () => 'f-1');
    expect(real.reply).toMatchObject({ ok: true, page: { pressed: 'Enter' } });
    expect(real.value).toBe('abcdefgh');
    expect(real.page.keys()).not.toEqual([]);
    const events = await typeNote(html, 'abcdefgh', async () => null);
    expect(events.reply).toMatchObject({ ok: true, page: { pressed: 'Enter' } });
    expect(events.value).toBe('abcdefgh');
    expect(events.seen).toContain('submit');
  });

  it('R29 N-2: minlength bypass: an emoji counts as the two UTF-16 units the browser counts', async () => {
    const html = '<form id="a"><input id="q" type="email" aria-label="Note" minlength="4"><button>Go</button></form>';
    const short = await typeNote(html, `a${'\u{1F600}'}`, async () => null);
    expect(short.reply).toMatchObject({
      ok: false,
      code: 'not-editable',
      reason: 'the field takes at least 4 characters; the text has 3',
    });
    expect(short.value).toBe('');
    expect(short.seen).toEqual([]);
    const html2 = '<form id="a"><input id="q" aria-label="Note" minlength="4"><button>Go</button></form>';
    const fits = await typeNote(html2, `ab${'\u{1F600}'}`, async () => null);
    expect(fits.reply).toMatchObject({ ok: true });
    expect(fits.value).toBe(`ab${'\u{1F600}'}`);
  });

  it('R29 N-2: minlength bypass: a minlength a focus handler sets is caught before the write', async () => {
    for (const focus of focuses) {
      const html = '<form id="a"><input id="q" aria-label="Note"><button>Send</button></form>';
      const typed = await typeNote(html, 'cats', focus, (page) =>
        page.q('#q').addEventListener('focus', () => page.q('#q').setAttribute('minlength', '8')),
      );
      expect(typed.reply).toMatchObject({
        ok: false,
        code: 'not-editable',
        reason: 'the field takes at least 8 characters; the text has 4',
      });
      expect(typed.value).toBe('');
      expect(typed.seen).toEqual(['focus']);
      expect(typed.page.keys()).toEqual([]);
    }
  });

  it('R29 N-2: minlength bypass: an empty text is not refused by minlength, as the browser does not check it', async () => {
    const html = '<form id="a"><input id="q" aria-label="Note" minlength="8" value="x"><button>Send</button></form>';
    const typed = await typeNote(html, '', async () => null);
    expect(typed.reply).toMatchObject({ ok: true });
    expect(typed.value).toBe('');
  });
});

describe("R8 P-2: a screenshot's pixels go out only with the address of their document", () => {
  const isShot = (method: string): boolean => method === 'Page.captureScreenshot';
  const BIG = 'A'.repeat(Math.ceil(((limits.SHOT_MAX_BYTES + 1) * 4) / 3) + 4);

  /** A page at A whose `commit()` puts B in the tab, as the guest tells MAIN; `tell: false` leaves MAIN unaware. */
  function twoPages() {
    const at = { url: 'https://example.com/a', title: 'A' };
    const page = fakePage({ url: () => at.url, title: () => at.title });
    const commit = (driver: Driver, tell = true): void => {
      at.url = 'https://example.com/b';
      at.title = 'B';
      if (!tell) return;
      driver.navigationStarted();
      driver.committed();
    };
    return { page, commit };
  }

  /** {@link heldCdp} whose first capture is over the size cap, so the driver takes it again at lower quality. */
  function bigFirst() {
    const held = heldCdp();
    let shots = 0;
    const cdp: Cdp = {
      ...held.cdp,
      async send(method, params = {}) {
        const answer = await held.cdp.send(method, params);
        if (!isShot(method)) return answer;
        shots += 1;
        return shots === 1 ? { data: BIG } : answer;
      },
    };
    return { ...held, cdp };
  }

  for (const tell of [true, false]) {
    it(`R8 P-2: drops the picture of A when B commits while it is taken${tell ? '' : ', before MAIN hears of it'}`, async () => {
      const { cdp, sent, hold } = heldCdp();
      const { page, commit } = twoPages();
      const driver = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
      const release = hold(isShot);
      const pending = driver.run({ kind: 'screenshot' }, fakeControl());
      await vi.waitFor(() => expect(sent.some((s) => isShot(s.method))).toBe(true));
      commit(driver, tell);
      release();
      const reply = await pending;
      expect(reply).toMatchObject({ ok: false, code: 'page-changed' });
      expect('image' in reply).toBe(false);
    });
  }

  it('R8 P-2: drops the picture of a document a reload of the same address replaced while it was taken', async () => {
    const { cdp, sent, hold } = heldCdp();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const release = hold(isShot);
    const pending = driver.run({ kind: 'screenshot' }, fakeControl());
    await vi.waitFor(() => expect(sent.some((s) => isShot(s.method))).toBe(true));
    driver.navigationStarted();
    driver.committed();
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'page-changed' });
  });

  it('R8 P-2: drops the smaller picture when B commits while it is taken again', async () => {
    const { cdp, sent, hold } = bigFirst();
    const { page, commit } = twoPages();
    const driver = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
    let shots = 0;
    const release = hold((method) => isShot(method) && ++shots === 2);
    const pending = driver.run({ kind: 'screenshot' }, fakeControl());
    await vi.waitFor(() => expect(sent.filter((s) => isShot(s.method))).toHaveLength(2));
    commit(driver);
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'page-changed' });
  });

  it('R8 P-2: takes no second picture once B committed after the first', async () => {
    const { cdp, sent, hold } = bigFirst();
    const { page, commit } = twoPages();
    const driver = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
    const release = hold(isShot);
    const pending = driver.run({ kind: 'screenshot' }, fakeControl());
    await vi.waitFor(() => expect(sent.some((s) => isShot(s.method))).toBe(true));
    commit(driver);
    release();
    expect(await pending).toMatchObject({ ok: false, code: 'page-changed' });
    expect(sent.filter((s) => isShot(s.method))).toHaveLength(1);
  });

  it('R8 P-2: names the address and title the layout was read with', async () => {
    const { cdp } = heldCdp();
    const { page } = twoPages();
    const driver = createDriver({ cdp, page, mode: () => 'chat', dark: () => false });
    expect(await driver.run({ kind: 'screenshot' }, fakeControl())).toMatchObject({
      ok: true,
      page: { url: 'https://example.com/a', title: 'A' },
      image: { data: 'AAAA' },
    });
  });
});

describe('C-4: the highlight keeps no handle on the page', () => {
  /** A debugger like {@link heldCdp} whose page agent hands out the element handle `el-1`; `Overlay.highlightNode` fails when `broken`. */
  function highlighting(broken: boolean) {
    const held = heldCdp();
    const cdp: Cdp = {
      send(method, params = {}) {
        if (method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.el(')) {
          held.sent.push({ method, params });
          return Promise.resolve({ result: { objectId: 'el-1' } });
        }
        if (method === 'Overlay.highlightNode' && broken) {
          held.sent.push({ method, params });
          return Promise.reject(new Error('Could not compute box model.'));
        }
        return held.cdp.send(method, params);
      },
      sendNow(method, params) {
        return this.send(method, params);
      },
      ready: async () => undefined,
    };
    return { cdp, sent: held.sent };
  }

  for (const broken of [false, true]) {
    it(`C-4: releases the element handle after ${broken ? 'a failed' : 'a'} highlight, and the click still goes`, async () => {
      const { cdp, sent } = highlighting(broken);
      const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
      const reply = await driver.run(
        { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO },
        fakeControl({ next: 9 }),
      );
      expect(reply).toMatchObject({ ok: true });
      const lit = sent.findIndex((s) => s.method === 'Overlay.highlightNode');
      const freed = sent.findIndex((s) => s.method === 'Runtime.releaseObject' && s.params.objectId === 'el-1');
      expect(lit).not.toBe(-1);
      expect(freed).toBeGreaterThan(lit);
    });
  }
});

describe('C-3: a page the user reloads after a crash', () => {
  it('C-3: answers the page crashed until a new document commits, then a snapshot works in a new world', async () => {
    const { cdp, sent } = heldCdp();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run({ kind: 'snapshot' }, fakeControl())).toMatchObject({ ok: true });
    driver.crashed();
    expect(await driver.run({ kind: 'snapshot' }, fakeControl())).toMatchObject({
      ok: false,
      code: 'load-failed',
      reason: 'the page crashed',
    });
    driver.navigationStarted();
    driver.committed();
    driver.loadStopped();
    expect(await driver.run({ kind: 'snapshot' }, fakeControl())).toMatchObject({
      ok: true,
      walk: { ...WALK, doc: 'doc-2' },
    });
    expect(sent.filter((s) => s.method === 'Page.createIsolatedWorld')).toHaveLength(2);
  });
});

describe('a debugger that comes back', () => {
  const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };

  it('never sends an input that waited for the debugger to come back', async () => {
    const held = heldCdp();
    let attached = false;
    let started: (() => void) | null = null;
    const cdp = debuggerCdp(
      {
        attached: () => attached,
        attach: () => {
          attached = true;
        },
        command: (method, params) => held.cdp.send(method, params),
      },
      () => new Promise<void>((resolve) => (started = resolve)),
    );
    const key = cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter' }).then(
      () => 'sent',
      () => 'refused',
    );
    await Promise.resolve();
    (started as (() => void) | null)?.();
    expect(await key).toBe('refused');
    expect(held.was('Input.dispatchKeyEvent')).toBe(false);
    const back = cdp.ready();
    expect(cdp.ready()).toBe(back);
    (started as (() => void) | null)?.();
    await back;
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter' });
    expect(held.was('Input.dispatchKeyEvent')).toBe(true);
  });

  it('brings the debugger back before it asks the SPA for focus', async () => {
    const held = heldCdp();
    let attached = true;
    const order: string[] = [];
    const cdp = debuggerCdp(
      {
        attached: () => attached,
        attach: () => {
          attached = true;
          order.push('attach');
        },
        command: (method, params) => {
          order.push(method);
          return held.cdp.send(method, params);
        },
      },
      () => driver.start(),
    );
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(snapshot, fakeControl())).toMatchObject({ ok: true });
    attached = false;
    order.length = 0;
    const focus = async (): Promise<string> => {
      order.push('focus');
      return 'f-1';
    };
    expect(await driver.run(press, fakeControl({ focus }))).toMatchObject({ ok: true });
    expect(order.indexOf('attach')).toBe(0);
    expect(order.indexOf('Overlay.enable')).toBeLessThan(order.indexOf('focus'));
    expect(order.indexOf('focus')).toBeLessThan(order.indexOf('Input.dispatchKeyEvent'));
  });

  /** A driver whose debugger the test detaches; a recovery waits for the test's `started()`. */
  async function detachable(over: { stayDetached?: boolean } = {}) {
    const held = heldCdp();
    let attached = true;
    let started: (() => void) | null = null;
    const cdp = debuggerCdp(
      {
        attached: () => attached,
        attach: () => {
          if (over.stayDetached !== true) attached = true;
        },
        command: (method, params) => held.cdp.send(method, params),
      },
      () => (over.stayDetached === true ? Promise.resolve() : new Promise<void>((resolve) => (started = resolve))),
    );
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(snapshot, fakeControl())).toMatchObject({ ok: true });
    attached = false;
    const wrote = (name: string): boolean => held.sent.some((s) => String(s.params.expression).startsWith(name));
    return { driver, wrote, started: () => started };
  }

  it('drops a scroll that waited for the debugger when Stop lands during the recovery', async () => {
    const d = await detachable();
    let gate: 'stopped' | null = null;
    const acted = vi.fn();
    const pending = d.driver.run({ kind: 'scroll', direction: 'down' }, fakeControl({ gate: () => gate, acted }));
    await vi.waitFor(() => expect(d.started()).not.toBeNull());
    gate = 'stopped';
    d.started()!();
    expect(await pending).toMatchObject({ ok: false, code: 'stopped' });
    expect(d.wrote('__mlx.scroll(')).toBe(false);
    expect(acted).not.toHaveBeenCalled();
  });

  it('drops typing that waited for the debugger past the op deadline', async () => {
    const d = await detachable();
    const control = fakeControl({ next: 9 });
    const pending = d.driver.run(
      { kind: 'type', ref: 3, text: 'cats', press: null, origin: 'https://example.com', tab: 1, seen: SEARCH },
      control,
    );
    await vi.waitFor(() => expect(d.started()).not.toBeNull());
    control.deadline = Date.now() - 1;
    d.started()!();
    expect(await pending).toMatchObject({ ok: false, code: 'timeout' });
    expect(d.wrote('__mlx.type(')).toBe(false);
  });

  it('sends no page write while the debugger is detached, even right after a recovery', async () => {
    const d = await detachable({ stayDetached: true });
    expect(await d.driver.run({ kind: 'scroll', direction: 'down' }, fakeControl())).toMatchObject({ ok: false });
    expect(d.wrote('__mlx.scroll(')).toBe(false);
  });

  /**
   * A debugger over the real page agent on a happy-dom page with one button 2,000 px down, and over it the recovery of
   * {@link debuggerCdp}: the test detaches it, and a recovery waits for the test's `started()`. A scroll into view
   * moves the button to 300 px and is recorded in `revealed`.
   */
  /** A button `Far` out of view, which its reveal scrolls in, renaming it to `rename` when given. */
  async function offscreenButton(rename?: string) {
    const win = new Window({ url: 'https://example.com/' });
    win.document.body.innerHTML = '<button>Far</button>';
    const button = win.document.querySelector('button') as unknown as Element;
    let top = 2_000;
    const revealed: Element[] = [];
    const measure: Partial<Measure> = {
      box: () => ({ left: 10, top, width: 100, height: 20 }),
      view: () => ({ w: 1000, h: 800, x: 0, y: 0 }),
      shown: () => true,
      cursor: () => 'auto',
      at: () => button,
      reveal: (el) => {
        revealed.push(el);
        top = 300;
        if (rename !== undefined) button.textContent = rename;
      },
      scrolls: () => false,
    };
    let agent: PageAgent | null = null;
    const sent: Array<{ method: string; params: Record<string, unknown> }> = [];
    const command = async (method: string, params: Record<string, unknown> = {}): Promise<unknown> => {
      sent.push({ method, params });
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
      if (method === 'Page.getLayoutMetrics') return { cssLayoutViewport: { pageX: 0, pageY: 0 } };
      if (method === 'DOM.getNodeForLocation') return { backendNodeId: 1, frameId: 'main' };
      if (method === 'DOM.resolveNode') return { object: { type: 'object', objectId: 'hit-1' } };
      if (method === 'Runtime.callFunctionOn') {
        const args = (params.arguments as Array<{ value: number }>).map((a) => a.value);
        if (String(params.functionDeclaration).includes('capturedAway')) {
          return { result: { value: agent!.capturedAway(args[0]!) } };
        }
        return { result: { value: agent!.hits(args[0]!, args[1]!, args[2]!, args[3]!, button) } };
      }
      if (method !== 'Runtime.evaluate') return {};
      const expression = String(params.expression);
      if (expression.includes('globalThis.__mlx =')) {
        agent = pageAgent(win as unknown as globalThis.Window & typeof globalThis, PAGE_CAPS, measure);
        return { result: { value: agent.doc } };
      }
      // oxlint-disable-next-line no-implied-eval -- runs MAIN's expression on the page agent, as the isolated world does.
      const ran = new Function('__mlx', `return ${expression};`)(agent) as unknown;
      const value = params.awaitPromise === true ? await ran : ran;
      if (params.returnByValue === false) return { result: value === null ? { value: null } : { objectId: 'node-1' } };
      return { result: { value } };
    };
    let attached = true;
    let started: (() => void) | null = null;
    const cdp = debuggerCdp(
      {
        attached: () => attached,
        attach: () => {
          attached = true;
        },
        command,
      },
      () => new Promise<void>((resolve) => (started = resolve)),
    );
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const control = fakeControl();
    expect(await driver.run(snapshot, control)).toMatchObject({ ok: true });
    return {
      driver,
      sent,
      revealed,
      next: control.next,
      detach: () => {
        attached = false;
      },
      started: () => started,
    };
  }

  const clickFar: AgentTabOp = {
    kind: 'click',
    ref: 1,
    origin: 'https://example.com',
    tab: 1,
    seen: { role: 'button', name: 'Far' },
  };

  it('does not scroll an offscreen target into view when Take over lands while the debugger comes back', async () => {
    const d = await offscreenButton();
    d.detach();
    let gate: 'user-control' | null = null;
    const pending = d.driver.run(clickFar, fakeControl({ gate: () => gate, next: d.next }));
    await vi.waitFor(() => expect(d.started()).not.toBeNull());
    gate = 'user-control';
    d.started()!();
    expect(await pending).toMatchObject({ ok: false, code: 'user-control' });
    expect(d.revealed).toEqual([]);
    expect(d.sent.some((s) => s.params.type === 'mousePressed')).toBe(false);
  });

  it('scrolls an offscreen target into view as a checked page write, then presses where it went', async () => {
    const d = await offscreenButton();
    const reply = await d.driver.run(
      clickFar,
      fakeControl({ next: d.next, deadline: Date.now() + limits.OP_BUDGET_MS.act }),
    );
    expect(reply).toMatchObject({ ok: true, page: { target: { ref: 1, role: 'button', name: 'Far' } } });
    expect(d.revealed).toHaveLength(1);
    const press = d.sent.find((s) => s.params.type === 'mousePressed');
    expect(press?.params).toMatchObject({ x: 60, y: 310 });
  });

  it('V-1: a target its reveal scroll renamed answers page-changed with a fresh list naming it, and gets no mouse event', async () => {
    const d = await offscreenButton('Delete');
    const reply = await d.driver.run(
      clickFar,
      fakeControl({ next: d.next, deadline: Date.now() + limits.OP_BUDGET_MS.act }),
    );
    expect(reply).toMatchObject({ ok: false, code: 'page-changed', reason: null });
    const listed = reply.walk?.items.flatMap((i) => (i.t === 'c' ? [`${i.role}:${i.name}`] : []));
    expect(listed).toEqual(['button:Delete']);
    expect(d.revealed).toHaveLength(1);
    expect(d.sent.filter((s) => s.method === 'Input.dispatchMouseEvent')).toEqual([]);
  });

  it('types into no other document when the checked one went away', async () => {
    const held = heldCdp();
    let gone = true;
    const types: string[] = [];
    const cdp: Cdp = {
      send(method, params = {}) {
        const expression = String(params.expression);
        if (expression.startsWith('__mlx.type(')) {
          types.push(String(params.contextId));
          if (gone) {
            gone = false;
            return Promise.resolve({ exceptionDetails: { text: 'Cannot find context with specified id' } });
          }
        }
        return held.cdp.send(method, params);
      },
      sendNow(method, params) {
        return this.send(method, params);
      },
      ready: async () => undefined,
    };
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const reply = await driver.run(
      { kind: 'type', ref: 3, text: 'cats', press: null, origin: 'https://example.com', tab: 1, seen: SEARCH },
      fakeControl({ next: 9 }),
    );
    expect(types).toHaveLength(1);
    expect(reply).toMatchObject({ ok: false, code: 'page-changed' });
  });
});

type ReplyOf = (op: AgentTabOp, control: OpControl) => Promise<AgentTabReply>;

const okReply = (): AgentTabReply => ({
  ok: true,
  page: {
    url: 'https://example.com/',
    title: '',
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
  walk: WALK,
  read: null,
  image: null,
});

function fakeDriver(run: ReplyOf): Driver {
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

/** The claim of a `<webview>` of the live dashboard document, and the guest made for it. */
const CLAIM = { doc: 'd'.repeat(32), floor: 0 };
const GUEST = 1;

/**
 * The tab manager with a fake window: it plays the SPA by attaching a guest for each `open` and destroying the guest
 * of each `close`. `clear` answers the session clear once the call is recorded.
 */
function harness(
  run: ReplyOf = async (_op, control) => (control.gate() === null ? okReply() : failed(control.gate()!)),
  clear: (partition: string) => Promise<void> = async () => undefined,
) {
  const sent: AgentTabMessage[] = [];
  const bound: BoundTab[] = [];
  const events: AgentTabEvent[] = [];
  const cleared: string[] = [];
  let tickets = 0;
  let where: 'ok' | 'none' | 'external' = 'ok';
  let autoAttach = true;
  const tabs = createAgentTabs({
    window: () => where,
    send: (message) => {
      sent.push(message);
      if (message.type === 'open' && autoAttach) {
        queueMicrotask(() => {
          const partition = tabs.takeTicket(message.ticket, CLAIM);
          if (partition === null) return;
          const tab = tabs.attach(
            GUEST,
            (p) => p === partition,
            () => fakeDriver(run),
          );
          if (tab !== null) bound.push(tab);
        });
      }
      if (message.type === 'close') {
        const guest = bound.find((tab) => tab.ticket === message.ticket);
        if (guest !== undefined) queueMicrotask(() => guest.gone());
      }
    },
    emit: (event) => events.push(event),
    ticket: () => (tickets++).toString(16).padStart(32, '0'),
    clear: (partition) => {
      cleared.push(partition);
      return clear(partition);
    },
  });
  let ids = 0;
  /** The generation of the conversation's newest event, as the Control Panel stamps a call it takes now. */
  const heard = (conv: string): number => events.findLast((event) => event.conv === conv)?.gen ?? 0;
  /** MAIN's whole answer: the reply and `admitted`. */
  const answer = (owner: string, op: AgentTabOp, conv = 'c1', gen = heard(conv)): Promise<AgentTabAnswer> => {
    const request: AgentTabRequest = { conv, mode: 'chat', owner, gen, op };
    ids += 1;
    return tabs.call(`call-${ids}`, request);
  };
  const call = (owner: string, op: AgentTabOp, conv = 'c1', gen = heard(conv)): Promise<AgentTabReply> =>
    answer(owner, op, conv, gen).then((a) => a.reply);
  return {
    tabs,
    sent,
    bound,
    events,
    cleared,
    call,
    answer,
    setWindow: (value: typeof where) => {
      where = value;
    },
    setAutoAttach: (value: boolean) => {
      autoAttach = value;
    },
    ticketOf: (conv = 'c1') => {
      const open = [...sent].reverse().find((m) => m.type === 'open' && m.conv === conv);
      return open === undefined || open.type !== 'open' ? null : open.ticket;
    },
  };
}

function failed(code: 'stopped' | 'user-control'): AgentTabReply {
  return { ok: false, code, reason: null, page: null, walk: null };
}

const open: AgentTabOp = { kind: 'open', url: 'https://example.com/' };
const snapshot: AgentTabOp = { kind: 'snapshot' };

describe('agent tabs', () => {
  it('opens a tab, binds only the guest in its session, and fronts it once per owner', async () => {
    const h = harness();
    h.setAutoAttach(false);
    const opening = h.call('t1', open);
    await vi.waitFor(() => expect(h.ticketOf()).not.toBeNull());
    const ticket = h.ticketOf()!;
    expect(h.tabs.takeTicket(ticket, CLAIM)).toBe(agentPartition('c1'));
    expect(
      h.tabs.attach(
        GUEST,
        (p) => p === WEB_PARTITION,
        () => fakeDriver(async () => okReply()),
      ),
    ).toBeNull();
    const bound = h.tabs.attach(
      GUEST,
      (p) => p === agentPartition('c1'),
      () => fakeDriver(async () => okReply()),
    );
    expect(bound?.conv).toBe('c1');
    expect(await opening).toMatchObject({ ok: true });
    expect(await h.call('t1', snapshot)).toMatchObject({ ok: true });
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: true });
    expect(h.sent.filter((m) => m.type === 'front')).toHaveLength(2);
    expect(h.events).toEqual([{ conv: 'c1', kind: 'state', state: 'driving', gen: 0 }]);
  });

  it('gives up on a tab that does not attach in 10 s', async () => {
    vi.useFakeTimers();
    const h = harness();
    h.setAutoAttach(false);
    const opening = h.call('t1', open);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(await opening).toEqual({
      ok: false,
      code: 'failed',
      reason: 'the tab did not start',
      page: null,
      walk: null,
    });
    expect(h.sent.at(-1)).toEqual({ type: 'close', ticket: h.ticketOf() });
    expect(h.tabs.takeTicket(h.ticketOf()!, CLAIM)).toBeNull();
  });

  it('answers no-window with no window or a paired computer, and no-tab before open', async () => {
    const h = harness();
    h.setWindow('none');
    expect(await h.call('t1', open)).toMatchObject({ ok: false, code: 'no-window', reason: null });
    h.setWindow('external');
    expect(await h.call('t1', open)).toMatchObject({
      ok: false,
      code: 'no-window',
      reason: 'the window shows another computer',
    });
    h.setWindow('ok');
    expect(await h.call('t1', snapshot)).toMatchObject({ ok: false, code: 'no-tab' });
  });

  it('blocks an address the policy refuses before any tab opens', async () => {
    const h = harness();
    expect(await h.call('t1', { kind: 'open', url: 'http://192.168.1.1/' })).toMatchObject({
      ok: false,
      code: 'blocked',
      reason: 'not https',
    });
    expect(await h.call('t1', { kind: 'open', url: 'https://192.168.1.1/' })).toMatchObject({
      code: 'blocked',
      reason: 'local address',
    });
    expect(h.sent).toEqual([]);
  });

  it('R8 C-1: answers admitted only for an owner it holds: no for a refusal before admission, yes once admitted', async () => {
    const h = harness();
    const said = async (owner: string, op: AgentTabOp, gen?: number): Promise<[string, boolean]> => {
      const { reply, admitted } = await h.answer(owner, op, 'c1', gen);
      return [reply.ok ? 'ok' : reply.code, admitted];
    };
    const privateOpen: AgentTabOp = { kind: 'open', url: 'https://192.168.1.1/' };
    h.setWindow('none');
    expect(await said('t1', open)).toEqual(['no-window', false]);
    h.setWindow('ok');
    expect(await said('t1', snapshot)).toEqual(['no-tab', false]);
    expect(await said('t1', privateOpen)).toEqual(['blocked', false]);
    expect(await said('t2', open)).toEqual(['ok', true]);
    // The tab is open, but the policy refused t3's address before MAIN took t3.
    expect(await said('t3', privateOpen)).toEqual(['blocked', false]);
    expect(await said('t2', privateOpen)).toEqual(['blocked', true]);
    const ticket = h.ticketOf()!;
    h.tabs.userAction(ticket, 'take-over');
    expect(await said('t4', snapshot)).toEqual(['user-control', true]);
    h.tabs.userAction(ticket, 'hand-back');
    h.tabs.userAction(ticket, 'stop');
    expect(await said('t5', snapshot, 0)).toEqual(['stopped', false]);
    expect(await said('t2', snapshot, 0)).toEqual(['stopped', true]);
    expect(await said('t2', snapshot)).toEqual(['stopped', true]);
    h.setWindow('none');
    expect(await said('t2', snapshot)).toEqual(['no-window', true]);
    expect(await said('t3', snapshot)).toEqual(['no-window', false]);
    h.setWindow('ok');
    expect(await said('t2', { kind: 'release' })).toEqual(['ok', false]);
  });

  it('stops every owner on Stop, drives for a third, and goes idle when the last owner ends', async () => {
    const h = harness();
    await h.call('t1', open);
    await h.call('t2', snapshot);
    const ticket = h.ticketOf()!;
    h.tabs.userAction(ticket, 'stop');
    expect(await h.call('t1', snapshot)).toMatchObject({ ok: false, code: 'stopped' });
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: false, code: 'stopped' });
    expect(await h.call('t3', snapshot)).toMatchObject({ ok: true });
    for (const owner of ['t1', 't2', 't3'])
      expect(await h.call(owner, { kind: 'release' })).toMatchObject({ ok: true });
    expect(h.events.map((e) => (e.kind === 'state' ? e.state : e.kind))).toEqual([
      'driving',
      'stopped',
      'stop',
      'driving',
      'idle',
    ]);
    expect(h.sent.at(-1)).toMatchObject({ type: 'state', state: 'idle', busy: false });
  });

  it('frees a stopped tab for the user when its last active owner ends before the stopped ones', async () => {
    const h = harness();
    await h.call('A', open);
    await h.call('B', snapshot);
    const bound = h.bound.at(-1)!;
    h.tabs.userAction(bound.ticket, 'stop');
    await h.call('C', snapshot);
    expect(bound.driving()).toBe(true);
    await h.call('C', { kind: 'release' });
    expect(bound.driving()).toBe(false);
    expect(h.events.at(-1)).toEqual({ conv: 'c1', kind: 'state', state: 'stopped', gen: 1 });
  });

  it('tells the Control Panel of a Stop, and of no Stop when the last active owner ends before the stopped ones', async () => {
    const h = harness();
    await h.call('A', open);
    const bound = h.bound.at(-1)!;
    h.tabs.userAction(bound.ticket, 'stop');
    expect(h.events.slice(-2)).toEqual([
      { conv: 'c1', kind: 'state', state: 'stopped', gen: 1 },
      { conv: 'c1', kind: 'stop', gen: 1, owners: ['A'] },
    ]);
    await h.call('C', snapshot);
    const before = h.events.length;
    await h.call('C', { kind: 'release' });
    expect(h.events.slice(before)).toEqual([{ conv: 'c1', kind: 'state', state: 'stopped', gen: 1 }]);
  });

  it('stop generation: refuses a call from before a Stop at once, without waiting for the tab or taking its owner', async () => {
    let release: (() => void) | null = null;
    const h = harness(async (op, control) => {
      if (op.kind === 'read') await new Promise<void>((resolve) => (release = resolve));
      const gate = control.gate();
      return gate === null ? okReply() : failed(gate);
    });
    await h.call('t1', open);
    h.tabs.userAction(h.ticketOf()!, 'stop');
    const reading = h.call('t3', { kind: 'read' });
    await vi.waitFor(() => expect(release).not.toBeNull());
    const fronts = h.sent.filter((m) => m.type === 'front').length;
    expect(await h.call('t2', snapshot, 'c1', 0)).toEqual(failed('stopped'));
    expect(h.sent.filter((m) => m.type === 'front')).toHaveLength(fronts);
    release!();
    expect(await reading).toMatchObject({ ok: true });
    await h.call('t3', { kind: 'release' });
    expect(h.events.at(-1)).toEqual({ conv: 'c1', kind: 'state', state: 'stopped', gen: 1 });
    // A release runs whatever its generation: its owner ended, so the tab must not stay stopped for it.
    await h.call('t1', { kind: 'release' }, 'c1', 0);
    expect(h.events.at(-1)).toEqual({ conv: 'c1', kind: 'state', state: 'idle', gen: 1 });
  });

  it("stop generation: outlives the tab's record, so a call from before a close opens nothing and names the close", async () => {
    const h = harness();
    await h.call('t1', open);
    h.tabs.userAction(h.ticketOf()!, 'close');
    h.bound.at(-1)!.gone();
    await vi.waitFor(() => expect(h.cleared).toHaveLength(1));
    await h.call('none', { kind: 'close' });
    expect(h.tabs.snapshot()).toEqual([{ conv: 'c1', kind: 'state', state: 'idle', gen: 2 }]);
    const opens = h.sent.filter((m) => m.type === 'open').length;
    for (const gen of [0, 1]) {
      expect(await h.call('t2', open, 'c1', gen)).toEqual({ ...failed('stopped'), reason: 'the tab was closed' });
    }
    expect(h.sent.filter((m) => m.type === 'open')).toHaveLength(opens);
    expect(await h.call('t2', open, 'c1', 2)).toMatchObject({ ok: true });
    expect(await h.call('t3', snapshot, 'c1', 1)).toMatchObject({ code: 'stopped', reason: 'the tab was closed' });
    expect(h.tabs.snapshot()).toEqual([{ conv: 'c1', kind: 'state', state: 'driving', gen: 2 }]);
  });

  it('drops a look that a Take over and Hand back crossed, so the Control Panel sends it again', async () => {
    let release: (() => void) | null = null;
    const h = harness(async (op, control) => {
      if (op.kind !== 'open') await new Promise<void>((resolve) => (release = resolve));
      const gate = control.gate();
      return gate === null ? okReply() : failed(gate);
    });
    await h.call('t1', open);
    const look = h.call('t1', snapshot);
    await vi.waitFor(() => expect(release).not.toBeNull());
    const ticket = h.ticketOf()!;
    h.tabs.userAction(ticket, 'take-over');
    h.tabs.userAction(ticket, 'hand-back');
    release!();
    expect(await look).toMatchObject({ ok: false, code: 'user-control' });
    release = null;
    const again = h.call('t1', snapshot);
    await vi.waitFor(() => expect(release).not.toBeNull());
    release!();
    expect(await again).toMatchObject({ ok: true });
  });

  it('holds calls while the user has the tab, a new owner included', async () => {
    const h = harness();
    await h.call('t1', open);
    const ticket = h.ticketOf()!;
    h.tabs.userAction(ticket, 'take-over');
    expect(await h.call('t1', snapshot)).toMatchObject({ ok: false, code: 'user-control' });
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: false, code: 'user-control' });
    h.tabs.userAction(ticket, 'hand-back');
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: true });
  });

  it('ends an op that has not acted when it is stopped or aborted', async () => {
    let release: (() => void) | null = null;
    const h = harness(async (_op, control) => {
      await new Promise<void>((resolve) => {
        release = resolve;
      });
      const gate = control.gate();
      return gate === null ? okReply() : failed(gate);
    });
    const first = h.call('t1', open);
    await vi.waitFor(() => expect(release).not.toBeNull());
    release!();
    await first;
    release = null;
    const second = h.call('t1', snapshot);
    await vi.waitFor(() => expect(release).not.toBeNull());
    h.tabs.userAction(h.ticketOf()!, 'stop');
    release!();
    expect(await second).toMatchObject({ ok: false, code: 'stopped' });
    release = null;
    const third = h.call('t3', snapshot);
    await vi.waitFor(() => expect(release).not.toBeNull());
    h.tabs.abort('call-3');
    release!();
    expect(await third).toMatchObject({ ok: false, code: 'stopped' });
  });

  it('answers the owners of a tab the user closed stopped, with the reason the tab was closed', async () => {
    let release: (() => void) | null = null;
    const h = harness(async (op, control) => {
      if (op.kind === 'snapshot' && release === null) {
        await new Promise<void>((resolve) => {
          release = resolve;
        });
      }
      const gate = control.gate();
      return gate === null ? okReply() : failed(gate);
    });
    await h.call('t1', open);
    const running = h.call('t1', snapshot);
    await vi.waitFor(() => expect(release).not.toBeNull());
    h.tabs.userAction(h.ticketOf()!, 'close');
    release!();
    const closed = { ok: false, code: 'stopped', reason: TAB_CLOSED_REASON };
    expect(await running).toMatchObject(closed);
    expect(await h.call('t1', snapshot)).toMatchObject(closed);
    expect(isBrowserReason('stopped', TAB_CLOSED_REASON)).toBe(true);
    h.bound.at(-1)!.gone();
    await vi.waitFor(() => expect(h.cleared).toHaveLength(1));
    expect(await h.call('t2', open)).toMatchObject({ ok: true });
    h.tabs.userAction(h.ticketOf()!, 'stop');
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: false, code: 'stopped', reason: null });
    expect(await h.call('t1', snapshot)).toMatchObject(closed);
  });

  it('closes on the strip x: stopped owners stay stopped, a new owner needs open', async () => {
    const h = harness();
    await h.call('t1', open);
    const ticket = h.ticketOf()!;
    h.tabs.userAction(ticket, 'close');
    h.bound.at(-1)!.gone();
    await vi.waitFor(() => expect(h.cleared).toEqual([agentPartition('c1')]));
    expect(h.events.at(-1)).toEqual({ conv: 'c1', kind: 'closed', gen: 1, owners: ['t1'] });
    expect(await h.call('t1', open)).toMatchObject({ ok: false, code: 'stopped' });
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: false, code: 'no-tab' });
    expect(await h.call('t2', open)).toMatchObject({ ok: true });
    expect(h.ticketOf()).not.toBe(ticket);
  });

  it('stops a first call that waited in the queue behind a timed-out op, and drives for an owner that calls after Stop', async () => {
    vi.useFakeTimers();
    let release: (() => void) | null = null;
    const ran: string[] = [];
    const h = harness(async (op, control) => {
      ran.push(op.kind);
      if (op.kind === 'snapshot' && release === null) await new Promise<void>((resolve) => (release = resolve));
      const gate = control.gate();
      return gate === null ? okReply() : failed(gate);
    });
    const opening = h.call('A', open);
    await vi.advanceTimersByTimeAsync(0);
    expect(await opening).toMatchObject({ ok: true });
    const slow = h.call('A', snapshot);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(await slow).toMatchObject({ ok: false, code: 'timeout' });
    const queued = h.call('B', { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO });
    h.tabs.userAction(h.ticketOf()!, 'stop');
    release!();
    await vi.advanceTimersByTimeAsync(0);
    expect(await queued).toMatchObject({ ok: false, code: 'stopped', reason: null });
    expect(ran).toEqual(['open', 'snapshot']);
    const later = h.call('B', snapshot);
    await vi.advanceTimersByTimeAsync(0);
    expect(await later).toMatchObject({ ok: false, code: 'stopped', reason: null });
    const fresh = h.call('C', snapshot);
    await vi.advanceTimersByTimeAsync(0);
    expect(await fresh).toMatchObject({ ok: true });
    expect(ran).toEqual(['open', 'snapshot', 'snapshot']);
  });

  it('answers a queued open that the tab was closed, by the user or the Control Panel, and opens no tab for it', async () => {
    for (const how of ['user', 'control-panel'] as const) {
      let release: (() => void) | null = null;
      const h = harness(async (op, control) => {
        if (op.kind === 'snapshot' && release === null) await new Promise<void>((resolve) => (release = resolve));
        const gate = control.gate();
        return gate === null ? okReply() : failed(gate);
      });
      await h.call('A', open);
      const holding = h.call('A', snapshot);
      await vi.waitFor(() => expect(release).not.toBeNull());
      const queued = h.call('B', open);
      if (how === 'user') {
        h.tabs.userAction(h.ticketOf()!, 'close');
        h.bound.at(-1)!.gone();
      } else {
        expect(await h.call('none', { kind: 'close' })).toMatchObject({ ok: true });
      }
      release!();
      expect(await queued).toMatchObject({ ok: false, code: 'stopped', reason: TAB_CLOSED_REASON });
      expect(await holding).toMatchObject({ ok: false, code: 'stopped' });
      await vi.waitFor(() => expect(h.cleared).toHaveLength(1));
      expect(h.sent.filter((m) => m.type === 'open')).toHaveLength(1);
      expect(await h.call('C', open)).toMatchObject({ ok: true });
    }
  });

  it('reopens a closed conversation only after its old guest is gone and its session is cleared', async () => {
    const clears: Array<() => void> = [];
    const h = harness(undefined, () => new Promise<void>((resolve) => clears.push(resolve)));
    const opens = (): number => h.sent.filter((m) => m.type === 'open').length;
    await h.call('t1', open);
    const old = h.bound.at(-1)!;
    h.tabs.userAction(old.ticket, 'close');
    const reopening = h.call('t2', open);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(h.cleared).toEqual([]);
    expect(opens()).toBe(1);
    old.gone();
    await vi.waitFor(() => expect(h.cleared).toEqual([agentPartition('c1')]));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(opens()).toBe(1);
    clears[0]!();
    expect(await reopening).toMatchObject({ ok: true });
    expect(opens()).toBe(2);
  });

  it('opens no tab again in a session whose clear failed, until a retry close recovers it', async () => {
    let shouldFail = true;
    const h = harness(undefined, async () => {
      if (shouldFail) throw new Error('clear failed');
    });
    await h.call('t1', open);
    expect(await h.call('t1', { kind: 'close' })).toEqual({
      ok: false,
      code: 'failed',
      reason: null,
      page: null,
      walk: null,
    });
    expect(await h.call('t2', open)).toEqual({
      ok: false,
      code: 'failed',
      reason: 'the tab did not start',
      page: null,
      walk: null,
    });
    expect(h.sent.filter((m) => m.type === 'open')).toHaveLength(1);

    // Retry close recovers the dirty partition once host.clear succeeds, allowing a fresh open.
    shouldFail = false;
    expect(await h.call('none', { kind: 'close' })).toMatchObject({ ok: true });
    expect(await h.call('t2', open)).toMatchObject({ ok: true });
    expect(h.sent.filter((m) => m.type === 'open')).toHaveLength(2);
  });

  it('close waits for delayed guestGone and delayed clear before answering ok, while emitting closed synchronously', async () => {
    let clearResolve!: () => void;
    let closeCalls = 0;
    const sent: AgentTabMessage[] = [];
    const bound: BoundTab[] = [];
    const events: AgentTabEvent[] = [];
    const cleared: string[] = [];
    let tickets = 0;
    const tabs = createAgentTabs({
      window: () => 'ok',
      send: (message) => {
        sent.push(message);
        if (message.type === 'open') {
          queueMicrotask(() => {
            const partition = tabs.takeTicket(message.ticket, CLAIM);
            if (partition === null) return;
            const tab = tabs.attach(
              GUEST,
              (p) => p === partition,
              () => fakeDriver(async () => okReply()),
            );
            if (tab !== null) bound.push(tab);
          });
        }
      },
      emit: (event) => events.push(event),
      ticket: () => (tickets++).toString(16).padStart(32, '0'),
      clear: (partition) => {
        cleared.push(partition);
        return new Promise<void>((resolve) => {
          clearResolve = resolve;
        });
      },
    });
    const call = (id: string, owner: string, op: AgentTabOp, gen = 0) =>
      tabs.call(id, { conv: 'c1', mode: 'chat', owner, gen, op }).then((a) => a.reply);

    expect(await call('o1', 't1', open)).toMatchObject({ ok: true });
    const guest = bound.at(-1)!;

    let closeSettled = false;
    const closing = call('c1', 'none', { kind: 'close' }).then((reply) => {
      closeSettled = true;
      closeCalls += 1;
      return reply;
    });
    // SPA close and closed event fire synchronously; clear has not started because guest is still alive.
    expect(sent.filter((m) => m.type === 'close')).toEqual([{ type: 'close', ticket: guest.ticket }]);
    expect(events.filter((e) => e.kind === 'closed')).toHaveLength(1);
    await new Promise((resolve) => setTimeout(resolve, 15));
    expect(cleared).toEqual([]);
    expect(closeSettled).toBe(false);

    // Once the guest is destroyed, host.clear runs, but close still waits for clear to resolve.
    guest.gone();
    await vi.waitFor(() => expect(cleared).toEqual([agentPartition('c1')]));
    await new Promise((resolve) => setTimeout(resolve, 15));
    expect(closeSettled).toBe(false);

    clearResolve();
    expect(await closing).toMatchObject({ ok: true });
    expect(closeCalls).toBe(1);
    expect(cleared).toHaveLength(1);
  });

  it('close times out after OP_BUDGET_MS.close while leaving clear running, and a retry close joins the in-flight clear', async () => {
    vi.useFakeTimers();
    let clearResolve!: () => void;
    const cleared: string[] = [];
    const bound: BoundTab[] = [];
    let tickets = 0;
    const tabs = createAgentTabs({
      window: () => 'ok',
      send: (message) => {
        if (message.type === 'open') {
          queueMicrotask(() => {
            const partition = tabs.takeTicket(message.ticket, CLAIM);
            if (partition === null) return;
            const tab = tabs.attach(
              GUEST,
              (p) => p === partition,
              () => fakeDriver(async () => okReply()),
            );
            if (tab !== null) bound.push(tab);
          });
        }
      },
      emit: () => undefined,
      ticket: () => (tickets++).toString(16).padStart(32, '0'),
      clear: (partition) => {
        cleared.push(partition);
        return new Promise<void>((resolve) => {
          clearResolve = resolve;
        });
      },
    });
    const call = (id: string, owner: string, op: AgentTabOp, gen = 0) =>
      tabs.call(id, { conv: 'c1', mode: 'chat', owner, gen, op }).then((a) => a.reply);

    const opening = call('o1', 't1', open);
    await vi.advanceTimersByTimeAsync(0);
    expect(await opening).toMatchObject({ ok: true });

    const firstClose = call('close-1', 'none', { kind: 'close' });
    await vi.advanceTimersByTimeAsync(limits.OP_BUDGET_MS.close - 1);
    let firstDone = false;
    void firstClose.then(() => {
      firstDone = true;
    });
    await vi.advanceTimersByTimeAsync(0);
    expect(firstDone).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    expect(await firstClose).toMatchObject({ ok: false, code: 'timeout', reason: null });

    // A second close joins the still-in-flight cleaning promise without scheduling a duplicate clear.
    const secondClose = call('close-2', 'none', { kind: 'close' }, 1);
    const thirdClose = call('close-3', 'none', { kind: 'close' }, 1);
    // Aborting close-3 answers stopped immediately without cancelling background cleanup or close-2.
    tabs.abort('close-3');
    expect(await thirdClose).toMatchObject({ ok: false, code: 'stopped', reason: null });

    bound[0]!.gone();
    await vi.advanceTimersByTimeAsync(0);
    expect(cleared).toEqual([agentPartition('c1')]);
    clearResolve();
    await vi.advanceTimersByTimeAsync(0);
    expect(await secondClose).toMatchObject({ ok: true });
    expect(cleared).toHaveLength(1);

    // childGone also aborts a pending close immediately without cancelling background clearAfter.
    const opening2 = call('o2', 't2', open, 1);
    await vi.advanceTimersByTimeAsync(0);
    expect(await opening2).toMatchObject({ ok: true });
    const fourthClose = call('close-4', 'none', { kind: 'close' }, 1);
    tabs.childGone();
    expect(await fourthClose).toMatchObject({ ok: false, code: 'stopped', reason: null });
    bound[1]!.gone();
    await vi.advanceTimersByTimeAsync(0);
    expect(cleared).toHaveLength(2);
    clearResolve();
    await vi.advanceTimersByTimeAsync(0);
    expect(await call('close-5', 'none', { kind: 'close' }, 2)).toMatchObject({ ok: true });
  });

  it('aborted pre-attach open wakes immediately with stopped in every pre-attach stage', async () => {
    vi.useFakeTimers();

    // 1. Waiting on partition clearing
    {
      let clearResolve!: () => void;
      const h = harness(undefined, () => new Promise<void>((resolve) => (clearResolve = resolve)));
      const first = h.call('t1', open);
      await vi.advanceTimersByTimeAsync(0);
      expect(await first).toMatchObject({ ok: true });
      h.tabs.userAction(h.ticketOf()!, 'close');
      h.bound.at(-1)!.gone();
      await vi.advanceTimersByTimeAsync(0);

      const second = h.call('t2', open, 'c1', 1);
      await vi.advanceTimersByTimeAsync(0);
      h.tabs.abort('call-2');
      expect(await second).toMatchObject({ ok: false, code: 'stopped' });
      clearResolve();
      await vi.advanceTimersByTimeAsync(0);
    }

    // 2. Waiting on attachSlot behind another conversation
    {
      const h = harness();
      h.setAutoAttach(false);
      const c1 = h.call('t1', open, 'c1');
      await vi.advanceTimersByTimeAsync(0);
      const c2 = h.call('t2', open, 'c2');
      await vi.advanceTimersByTimeAsync(0);
      h.tabs.abort('call-2');
      expect(await c2).toMatchObject({ ok: false, code: 'stopped' });
      expect(h.ticketOf('c2')).toBeNull();
      // Abort c1 while waiting on tab.attached (stage 3)
      const ticket1 = h.ticketOf('c1')!;
      h.tabs.abort('call-1');
      expect(await c1).toMatchObject({ ok: false, code: 'stopped' });
      expect(h.sent).toContainEqual({ type: 'close', ticket: ticket1 });
      expect(h.tabs.takeTicket(ticket1, CLAIM)).toBeNull();
    }

    // 4. Waiting on driver.start() in setUp, plus childGone waking pre-attach open
    {
      let finishStart!: () => void;
      const h = harness();
      h.setAutoAttach(false);
      const opening = h.call('t1', open, 'c1');
      await vi.advanceTimersByTimeAsync(0);
      const ticket = h.ticketOf('c1')!;
      const partition = h.tabs.takeTicket(ticket, CLAIM)!;
      h.tabs.attach(
        GUEST,
        (p) => p === partition,
        () => ({
          ...fakeDriver(async () => okReply()),
          start: () =>
            new Promise<void>((resolve) => {
              finishStart = resolve;
            }),
        }),
      );
      await vi.advanceTimersByTimeAsync(0);
      h.tabs.abort('call-1');
      expect(await opening).toMatchObject({ ok: false, code: 'stopped' });
      finishStart();
      await vi.advanceTimersByTimeAsync(0);

      // childGone wakes an open waiting on tab.attached immediately.
      const opening2 = h.call('t2', open, 'c2');
      await vi.advanceTimersByTimeAsync(0);
      h.tabs.childGone();
      expect(await opening2).toMatchObject({ ok: false, code: 'stopped' });
    }
  });

  it('clears an evicted tab only after the SPA removed its guest', async () => {
    const log: string[] = [];
    const h = harness(undefined, async (partition) => {
      log.push(`clear ${partition}`);
    });
    for (const conv of ['a', 'b', 'c', 'd']) await h.call(`t-${conv}`, open, conv);
    await h.call('t-a', { kind: 'release' }, 'a');
    const evicted = h.bound.find((tab) => tab.conv === 'a')!;
    const gone = evicted.gone.bind(evicted);
    evicted.gone = () => {
      log.push('gone');
      gone();
    };
    expect(await h.call('t-e', open, 'e')).toMatchObject({ ok: true });
    expect(log).toEqual(['gone', `clear ${agentPartition('a')}`]);
  });

  it('closes the least recently used idle tab for a fifth, and refuses when four are busy', async () => {
    const h = harness();
    for (const conv of ['a', 'b', 'c', 'd']) expect(await h.call(`t-${conv}`, open, conv)).toMatchObject({ ok: true });
    expect(await h.call('t-e', open, 'e')).toMatchObject({
      ok: false,
      code: 'failed',
      reason: 'four agent tabs are busy',
    });
    await h.call('t-b', { kind: 'release' }, 'b');
    expect(await h.call('t-e', open, 'e')).toMatchObject({ ok: true });
    expect(h.cleared).toEqual([agentPartition('b')]);
    expect(h.sent.some((m) => m.type === 'close')).toBe(true);
  });

  it('opens no fifth tab when two opens wait for the attach slot together', async () => {
    const h = harness();
    await h.call('t-a', open, 'a');
    await h.call('t-b', open, 'b');
    h.setAutoAttach(false);
    const bind = (conv: string): void => {
      const partition = h.tabs.takeTicket(h.ticketOf(conv)!, CLAIM)!;
      h.tabs.attach(
        GUEST,
        (p) => p === partition,
        () => fakeDriver(async () => okReply()),
      );
    };
    const c = h.call('t-c', open, 'c');
    await vi.waitFor(() => expect(h.ticketOf('c')).not.toBeNull());
    const d = h.call('t-d', open, 'd');
    const e = h.call('t-e', open, 'e');
    await new Promise((resolve) => setTimeout(resolve, 10));
    bind('c');
    expect(await c).toMatchObject({ ok: true });
    await vi.waitFor(() => expect(h.ticketOf('d')).not.toBeNull());
    bind('d');
    expect(await d).toMatchObject({ ok: true });
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(h.ticketOf('e')).toBeNull();
    expect(await e).toMatchObject({ ok: false, code: 'failed', reason: 'four agent tabs are busy' });
  });

  it('closes no tab and opens none for an open aborted while it waited for the attach slot', async () => {
    const h = harness();
    for (const conv of ['a', 'b', 'c']) {
      await h.call(`t-${conv}`, open, conv);
      await h.call(`t-${conv}`, { kind: 'release' }, conv);
    }
    h.setAutoAttach(false);
    const bind = (conv: string): void => {
      const partition = h.tabs.takeTicket(h.ticketOf(conv)!, CLAIM)!;
      h.tabs.attach(
        GUEST,
        (p) => p === partition,
        () => fakeDriver(async () => okReply()),
      );
    };
    const d = h.call('t-d', open, 'd');
    await vi.waitFor(() => expect(h.ticketOf('d')).not.toBeNull());
    const e = h.call('t-e', open, 'e');
    const f = h.call('t-f', open, 'f');
    await new Promise((resolve) => setTimeout(resolve, 10));
    h.tabs.abort('call-8');
    bind('d');
    expect(await d).toMatchObject({ ok: true });
    expect(await e).toMatchObject({ ok: false, code: 'stopped' });
    expect(h.ticketOf('e')).toBeNull();
    await vi.waitFor(() => expect(h.ticketOf('f')).not.toBeNull());
    expect(h.sent.filter((m) => m.type === 'close')).toEqual([{ type: 'close', ticket: h.ticketOf('a') }]);
    bind('f');
    expect(await f).toMatchObject({ ok: true });
  });

  it('opens no tab for an open whose budget ran out while it waited for the attach slot', async () => {
    vi.useFakeTimers();
    const h = harness();
    h.setAutoAttach(false);
    const waits = ['c', 'd', 'e', 'f'].map((conv) => h.call(`t-${conv}`, open, conv));
    await vi.advanceTimersByTimeAsync(30_000);
    expect(h.ticketOf('f')).toBeNull();
    for (const wait of waits.slice(0, 3)) {
      expect(await wait).toMatchObject({ ok: false, code: 'failed', reason: 'the tab did not start' });
    }
    expect(await waits[3]).toMatchObject({ ok: false, code: 'timeout' });
  });

  it('sends at most one key notice per second, and holds keys only while driving', async () => {
    vi.useFakeTimers();
    const h = harness();
    const opening = h.call('t1', open);
    await vi.advanceTimersByTimeAsync(0);
    await opening;
    const bound = h.bound.at(-1)!;
    const notices = (): number => h.sent.filter((m) => m.type === 'notice' && m.notice === 'key-blocked').length;
    expect(bound.driving()).toBe(true);
    bound.keyBlocked();
    bound.keyBlocked();
    expect(notices()).toBe(1);
    await vi.advanceTimersByTimeAsync(1_000);
    bound.keyBlocked();
    expect(notices()).toBe(2);
    h.tabs.userAction(bound.ticket, 'take-over');
    expect(bound.driving()).toBe(false);
  });

  it('lets one tab of the window at a time ask the SPA for key focus', async () => {
    const holding = new Map<string, () => void>();
    const h = harness(async (op, control) => {
      if (op.kind !== 'press') return okReply();
      const id = await control.focus();
      if (id === null) return okReply();
      await new Promise<void>((resolve) => holding.set(id, resolve));
      control.keyDone(id);
      return okReply();
    });
    await h.call('t-a', open, 'a');
    const onB = (await h.answer('t-b', open, 'b')).tab!;
    const enter: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
    const asks = (): Array<Extract<AgentTabMessage, { type: 'focus' }>> =>
      h.sent.filter((m): m is Extract<AgentTabMessage, { type: 'focus' }> => m.type === 'focus');
    const first = h.call('t-a', enter, 'a');
    await vi.waitFor(() => expect(asks()).toHaveLength(1));
    h.tabs.focusAnswer(asks()[0]!.ticket, asks()[0]!.id, true);
    await vi.waitFor(() => expect(holding.size).toBe(1));
    const second = h.call('t-b', { ...enter, tab: onB }, 'b');
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(asks()).toHaveLength(1);
    holding.get(asks()[0]!.id)!();
    await first;
    await vi.waitFor(() => expect(asks()).toHaveLength(2));
    const done = h.sent.findIndex((m) => m.type === 'key-done');
    expect(done).toBeLessThan(h.sent.indexOf(asks()[1]!));
    expect(asks()[1]!.ticket).toBe(h.ticketOf('b'));
    h.tabs.focusAnswer(asks()[1]!.ticket, asks()[1]!.id, false);
    await second;
    const third = h.call('t-a', enter, 'a');
    await vi.waitFor(() => expect(asks()).toHaveLength(3));
    h.tabs.focusAnswer(asks()[2]!.ticket, asks()[2]!.id, true);
    await vi.waitFor(() => expect(holding.size).toBe(2));
    holding.get(asks()[2]!.id)!();
    await third;
  });

  it('C-2: asks the SPA for no focus for a key whose tab was stopped while it waited for the window, and frees the wait', async () => {
    const holding = new Map<string, () => void>();
    const h = harness(async (op, control) => {
      if (op.kind !== 'press') return okReply();
      const id = await control.focus();
      if (id === null) return control.gate() === null ? okReply() : failed(control.gate()!);
      await new Promise<void>((resolve) => holding.set(id, resolve));
      control.keyDone(id);
      return okReply();
    });
    await h.call('t-a', open, 'a');
    const onB = (await h.answer('t-b', open, 'b')).tab!;
    const enter: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
    const asks = (): Array<Extract<AgentTabMessage, { type: 'focus' }>> =>
      h.sent.filter((m): m is Extract<AgentTabMessage, { type: 'focus' }> => m.type === 'focus');
    const first = h.call('t-a', enter, 'a');
    await vi.waitFor(() => expect(asks()).toHaveLength(1));
    h.tabs.focusAnswer(asks()[0]!.ticket, asks()[0]!.id, true);
    await vi.waitFor(() => expect(holding.size).toBe(1));
    const second = h.call('t-b', { ...enter, tab: onB }, 'b');
    await new Promise((resolve) => setTimeout(resolve, 20));
    h.tabs.userAction(h.ticketOf('b')!, 'stop');
    holding.get(asks()[0]!.id)!();
    await first;
    expect(await second).toMatchObject({ ok: false, code: 'stopped' });
    expect(asks().filter((m) => m.ticket === h.ticketOf('b'))).toEqual([]);
    const third = h.call('t-a', enter, 'a');
    await vi.waitFor(() => expect(asks()).toHaveLength(2));
    expect(asks()[1]!.ticket).toBe(h.ticketOf('a'));
    h.tabs.focusAnswer(asks()[1]!.ticket, asks()[1]!.id, false);
    await third;
  });

  it("ends every focus ask with a key-done to the ticket it went to, so the SPA's key guard never outlives the keys", async () => {
    vi.useFakeTimers();
    const holding = new Map<string, () => void>();
    const h = harness(async (op, control) => {
      if (op.kind !== 'press') return okReply();
      const id = await control.focus();
      if (id === null) return okReply();
      await new Promise<void>((resolve) => holding.set(id, resolve));
      control.keyDone(id);
      return okReply();
    });
    const opening = h.call('t1', open);
    await vi.advanceTimersByTimeAsync(0);
    await opening;
    const ticket = h.ticketOf()!;
    const enter: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
    const asks = (): Array<Extract<AgentTabMessage, { type: 'focus' }>> =>
      h.sent.filter((m): m is Extract<AgentTabMessage, { type: 'focus' }> => m.type === 'focus');
    const doneFor = (id: string): AgentTabMessage[] => h.sent.filter((m) => m.type === 'key-done' && m.id === id);

    const late = h.call('t1', enter);
    await vi.advanceTimersByTimeAsync(0);
    expect(asks()).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(limits.FOCUS_ANSWER_MS);
    await late;
    expect(doneFor(asks()[0]!.id)).toEqual([{ type: 'key-done', ticket, id: asks()[0]!.id }]);

    const closed = h.call('t1', enter);
    await vi.advanceTimersByTimeAsync(0);
    const id = asks()[1]!.id;
    h.tabs.focusAnswer(ticket, id, true);
    await vi.advanceTimersByTimeAsync(0);
    expect(doneFor(id)).toEqual([]);
    h.tabs.userAction(ticket, 'close');
    holding.get(id)!();
    await vi.advanceTimersByTimeAsync(0);
    await closed;
    expect(doneFor(id)).toEqual([{ type: 'key-done', ticket, id }]);
  });

  it('tells the SPA and the next reply about a blocked address, and closes when the guest goes', async () => {
    const seen: string[] = [];
    const h = harness();
    await h.call('t1', open);
    const bound = h.bound.at(-1)!;
    bound.driver.blocked = (url) => seen.push(url);
    bound.blocked('http://10.0.0.1/', 'not-https');
    expect(seen).toEqual(['http://10.0.0.1/']);
    expect(h.sent.at(-1)).toEqual({
      type: 'notice',
      ticket: bound.ticket,
      notice: 'blocked',
      url: 'http://10.0.0.1/',
      exact: 'http://10.0.0.1/',
    });
    bound.gone();
    expect(h.events.at(-1)).toEqual({ conv: 'c1', kind: 'closed', gen: 1, owners: ['t1'] });
    await vi.waitFor(() => expect(h.cleared).toEqual([agentPartition('c1')]));
    bound.blocked('http://10.0.0.2/', 'not-https');
    expect(seen).toHaveLength(1);
  });

  describe('leaveWindow (switching the local window to Remote Control)', () => {
    it('closes live tabs, sends close to Peek, emits closed, clears partitions, and preserves stopped owners and raised gen', async () => {
      const h = harness();
      expect(await h.call('t1', open, 'c1')).toMatchObject({ ok: true });
      expect(await h.call('t2', open, 'c2')).toMatchObject({ ok: true });
      expect(await h.call('t2', { kind: 'release' }, 'c2')).toMatchObject({ ok: true });
      const ticket1 = h.ticketOf('c1')!;
      const ticket2 = h.ticketOf('c2')!;

      h.setWindow('external');
      h.tabs.leaveWindow();

      expect(h.sent.filter((m) => m.type === 'close')).toEqual([
        { type: 'close', ticket: ticket1 },
        { type: 'close', ticket: ticket2 },
      ]);
      expect(h.events).toContainEqual({ conv: 'c1', kind: 'closed', gen: 1, owners: ['t1'] });
      expect(h.events).toContainEqual({ conv: 'c2', kind: 'closed', gen: 1, owners: [] });
      await vi.waitFor(() => expect(h.cleared.sort()).toEqual([agentPartition('c1'), agentPartition('c2')].sort()));

      // Calling leaveWindow again with no live/pending tabs is idempotent and does not raise gen again.
      const beforeEvents = h.events.length;
      h.tabs.leaveWindow();
      expect(h.events).toHaveLength(beforeEvents);

      // While external, new calls fail with no-window (or stopped for stale gen).
      expect(await h.call('t3', open, 'c1', 0)).toMatchObject({
        ok: false,
        code: 'stopped',
        reason: TAB_CLOSED_REASON,
      });
      expect(await h.call('t3', open, 'c1', 1)).toMatchObject({
        ok: false,
        code: 'no-window',
        reason: 'the window shows another computer',
      });

      // After returning to the local window, stopped owner t1 remains stopped with TAB_CLOSED_REASON,
      // while a fresh owner opens a new tab in the cleared partition.
      h.setWindow('ok');
      expect(await h.call('t1', open, 'c1', 1)).toMatchObject({
        ok: false,
        code: 'stopped',
        reason: TAB_CLOSED_REASON,
      });
      expect(await h.call('t3', open, 'c1', 1)).toMatchObject({ ok: true });
      expect(h.ticketOf('c1')).not.toBe(ticket1);
    });

    it('cancels a pending attach and wakes other conversations waiting for the attach slot without hanging', async () => {
      vi.useFakeTimers();
      const h = harness();
      h.setAutoAttach(false);

      const pending1 = h.call('t1', open, 'c1');
      await vi.advanceTimersByTimeAsync(0);
      const ticket1 = h.ticketOf('c1');
      expect(ticket1).not.toBeNull();

      // c2 waits in attachWaiters behind c1's pending attach, and t2 queues behind t1 on c1.
      const waitingAttach = h.call('u1', open, 'c2');
      const queuedOnC1 = h.call('t2', open, 'c1');
      await vi.advanceTimersByTimeAsync(0);

      h.setWindow('external');
      h.tabs.leaveWindow();
      await vi.advanceTimersByTimeAsync(0);

      expect(await pending1).toMatchObject({ ok: false, code: 'stopped', reason: TAB_CLOSED_REASON });
      expect(await queuedOnC1).toMatchObject({ ok: false, code: 'stopped', reason: TAB_CLOSED_REASON });
      expect(await waitingAttach).toMatchObject({ ok: false, code: 'stopped', reason: TAB_CLOSED_REASON });
      expect(h.sent).toContainEqual({ type: 'close', ticket: ticket1! });
      expect(h.tabs.takeTicket(ticket1!, CLAIM)).toBeNull();
      expect(h.events).toContainEqual({ conv: 'c1', kind: 'closed', gen: 1, owners: ['t1', 't2'] });
    });

    it('stops both an in-flight op and queued waiters on a live tab', async () => {
      let release: (() => void) | null = null;
      const h = harness(async (op, control) => {
        if (op.kind === 'snapshot' && release === null) {
          await new Promise<void>((resolve) => {
            release = resolve;
          });
        }
        const gate = control.gate();
        return gate === null ? okReply() : failed(gate);
      });
      expect(await h.call('t1', open, 'c1')).toMatchObject({ ok: true });
      const active = h.call('t1', snapshot, 'c1');
      await vi.waitFor(() => expect(release).not.toBeNull());
      const queued = h.call('t2', snapshot, 'c1');

      h.setWindow('external');
      h.tabs.leaveWindow();
      release!();

      expect(await queued).toMatchObject({ ok: false, code: 'stopped', reason: TAB_CLOSED_REASON });
      expect(await active).toMatchObject({ ok: false, code: 'stopped', reason: TAB_CLOSED_REASON });
      expect(h.events).toContainEqual({ conv: 'c1', kind: 'closed', gen: 1, owners: ['t1', 't2'] });
    });

    it('resolves an in-flight focus wait immediately, sends key-done, and frees the key lock', async () => {
      vi.useFakeTimers();
      const h = harness(async (op, control) => {
        if (op.kind !== 'press') return okReply();
        const held = await control.focus();
        if (held !== null) control.keyDone(held);
        const gate = control.gate();
        return gate === null ? okReply() : failed(gate);
      });
      const opening = h.call('t1', open, 'c1');
      await vi.advanceTimersByTimeAsync(0);
      expect(await opening).toMatchObject({ ok: true });
      const ticket = h.ticketOf('c1')!;

      const pressing = h.call('t1', { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 }, 'c1');
      await vi.advanceTimersByTimeAsync(0);
      const focusMsg = h.sent.find((m): m is Extract<AgentTabMessage, { type: 'focus' }> => m.type === 'focus');
      expect(focusMsg).toBeDefined();

      // Leave the window before FOCUS_ANSWER_MS elapses — focus wait resolves false immediately.
      h.setWindow('external');
      h.tabs.leaveWindow();
      await vi.advanceTimersByTimeAsync(0);

      expect(await pressing).toMatchObject({ ok: false, code: 'stopped', reason: TAB_CLOSED_REASON });
      expect(h.sent).toContainEqual({ type: 'key-done', ticket, id: focusMsg!.id });
      expect(h.sent).toContainEqual({ type: 'close', ticket });
    });

    it('emits closed with the raised gen when a ticketless tab has an in-flight open and a queued waiter', async () => {
      for (const how of ['close', 'leaveWindow'] as const) {
        const clears: Array<() => void> = [];
        const h = harness(undefined, () => new Promise<void>((resolve) => clears.push(resolve)));
        expect(await h.call('t1', open, 'c1')).toMatchObject({ ok: true });
        const old = h.bound.at(-1)!;
        h.tabs.userAction(old.ticket, 'close');
        old.gone();
        await vi.waitFor(() => expect(clears).toHaveLength(1));

        // t2 acquires the turn and waits on the partition clear with ticket === null; t3 queues in tab.waiting.
        const active = h.call('t2', open, 'c1', 1);
        const queued = h.call('t3', open, 'c1', 1);
        await new Promise((resolve) => setTimeout(resolve, 10));
        expect(h.events.filter((e) => e.conv === 'c1' && e.kind === 'closed')).toHaveLength(1);

        let closeDone = false;
        let closing: Promise<AgentTabReply> | null = null;
        if (how === 'close') {
          closing = h.call('none', { kind: 'close' }, 'c1', 1).then((reply) => {
            closeDone = true;
            return reply;
          });
        } else {
          h.setWindow('external');
          h.tabs.leaveWindow();
        }

        const closedEvents = h.events.filter(
          (e): e is Extract<AgentTabEvent, { kind: 'closed' }> => e.conv === 'c1' && e.kind === 'closed',
        );
        expect(closedEvents).toHaveLength(2);
        const lastClosed = closedEvents.at(-1)!;
        expect(lastClosed).toMatchObject({ conv: 'c1', kind: 'closed', gen: 2 });
        expect(lastClosed.owners).toContain('t2');
        expect(lastClosed.owners).toContain('t3');
        expect(await queued).toMatchObject({ ok: false, code: 'stopped', reason: TAB_CLOSED_REASON });
        if (how === 'close') {
          await new Promise((resolve) => setTimeout(resolve, 10));
          expect(closeDone).toBe(false);
        }

        clears[0]!();
        if (closing !== null) expect(await closing).toMatchObject({ ok: true });
        expect(clears).toHaveLength(1);
        expect(await active).toMatchObject({ ok: false, code: 'stopped' });

        h.setWindow('ok');
        expect(await h.call('t4', open, 'c1', 2)).toMatchObject({ ok: true });
      }
    });
  });

  it('keeps MAIN and Control Panel stop generations in sync when Rewind closes a tab already closed from Peek', async () => {
    // Subcase 1: owner paused (release) after Peek close leaves an idle, ticketless record holding stopped owner t1.
    {
      const h = harness();
      expect(await h.call('t1', open, 'c1')).toMatchObject({ ok: true });
      const old = h.bound.at(-1)!;
      h.tabs.userAction(old.ticket, 'close');
      old.gone();
      await vi.waitFor(() => expect(h.cleared).toHaveLength(1));
      expect(await h.call('t1', { kind: 'release' }, 'c1', 1)).toMatchObject({ ok: true });
      const eventsBefore = h.events.length;

      expect(await h.call('none', { kind: 'close' }, 'c1', 1)).toMatchObject({ ok: true });
      expect(h.events).toHaveLength(eventsBefore);
      expect(h.tabs.snapshot()).toEqual([{ conv: 'c1', kind: 'state', state: 'idle', gen: 1 }]);
      expect(await h.call('t2', open, 'c1', 1)).toMatchObject({ ok: true });
    }

    // Subcase 2: owner ended before Peek close leaves a stopped, ownerless, ticketless record.
    {
      const h = harness();
      expect(await h.call('t1', open, 'c1')).toMatchObject({ ok: true });
      expect(await h.call('t1', { kind: 'end' }, 'c1', 0)).toMatchObject({ ok: true });
      const old = h.bound.at(-1)!;
      h.tabs.userAction(old.ticket, 'close');
      old.gone();
      await vi.waitFor(() => expect(h.cleared).toHaveLength(1));

      expect(await h.call('none', { kind: 'close' }, 'c1', 1)).toMatchObject({ ok: true });
      expect(h.tabs.snapshot()).toEqual([{ conv: 'c1', kind: 'state', state: 'idle', gen: 1 }]);
      expect(h.events.findLast((e) => e.conv === 'c1')?.gen).toBe(1);
      expect(await h.call('t2', open, 'c1', 1)).toMatchObject({ ok: true });
    }

    // Subcase 3: owner still active when Peek closed -> Rewind close raises gen and emits closed so Control Panel tracks it.
    {
      const h = harness();
      expect(await h.call('t1', open, 'c1')).toMatchObject({ ok: true });
      const old = h.bound.at(-1)!;
      h.tabs.userAction(old.ticket, 'close');
      old.gone();
      await vi.waitFor(() => expect(h.cleared).toHaveLength(1));

      expect(await h.call('none', { kind: 'close' }, 'c1', 1)).toMatchObject({ ok: true });
      expect(h.events).toContainEqual({ conv: 'c1', kind: 'closed', gen: 2, owners: ['t1'] });
      expect(h.events.findLast((e) => e.conv === 'c1')?.gen).toBe(2);
      expect(await h.call('t2', open, 'c1')).toMatchObject({ ok: true });
    }
  });
});

describe("P-5: an open waits until Peek of the dashboard's live document listens", () => {
  const LOAD_A = 'a'.repeat(32);
  const LOAD_B = 'b'.repeat(32);

  /** The tab manager sending through a Peek link; Peek attaches a guest for each open it hears. */
  function linked() {
    vi.useFakeTimers();
    const heard: AgentTabMessage[] = [];
    let tickets = 0;
    let link: PeekLink | null = null;
    const tabs = createAgentTabs({
      window: () => 'ok',
      send: (message) => link!.send(message),
      emit: () => undefined,
      ticket: () => (tickets++).toString(16).padStart(32, '0'),
      clear: async () => undefined,
    });
    link = createPeekLink(
      (message) => {
        heard.push(message);
        if (message.type !== 'open') return;
        queueMicrotask(() => {
          const partition = tabs.takeTicket(message.ticket, CLAIM);
          if (partition !== null) {
            tabs.attach(
              GUEST,
              (p) => p === partition,
              () => fakeDriver(async () => okReply()),
            );
          }
        });
      },
      (ticket) => tabs.unclaimed(ticket),
      (gone) => tabs.documentGone(gone),
      () => tabs.windowGone(),
    );
    let ids = 0;
    const open = (conv: string): Promise<AgentTabReply> => {
      ids += 1;
      return tabs
        .call(`call-${ids}`, {
          conv,
          mode: 'chat',
          owner: 't1',
          gen: 0,
          op: { kind: 'open', url: 'https://example.com/' },
        })
        .then((a) => a.reply);
    };
    const opens = (): number => heard.filter((m) => m.type === 'open').length;
    return { link, open, opens };
  }

  it('P-5: an open sent before Peek listens goes once Peek of that document says it listens', async () => {
    const { link, open, opens } = linked();
    link.loaded(LOAD_A);
    const reply = open('c1');
    await vi.advanceTimersByTimeAsync(5_000);
    expect(opens()).toBe(0);
    link.ready(LOAD_A);
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(1);
    expect(await reply).toMatchObject({ ok: true });
  });

  it('P-5: an open while Peek listens goes at once', async () => {
    const { link, open, opens } = linked();
    link.loaded(LOAD_A);
    link.ready(LOAD_A);
    const reply = open('c1');
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(1);
    expect(await reply).toMatchObject({ ok: true });
  });

  it('P-5: a reload makes an open wait for Peek of the new document, and a late ready of the old one does not count', async () => {
    const { link, open, opens } = linked();
    link.loaded(LOAD_A);
    link.ready(LOAD_A);
    link.leaving();
    const reply = open('c1');
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(0);
    link.committed();
    link.ready(LOAD_A);
    link.loaded(LOAD_B);
    link.ready(LOAD_A);
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(0);
    link.ready(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(1);
    expect(await reply).toMatchObject({ ok: true });
  });

  it("P-5: the new document's load may come before the commit", async () => {
    const { link, open, opens } = linked();
    link.loaded(LOAD_A);
    link.ready(LOAD_A);
    link.leaving();
    link.loaded(LOAD_B);
    link.committed();
    const reply = open('c1');
    link.ready(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(1);
    expect(await reply).toMatchObject({ ok: true });
  });

  it('P-5: a navigation of the dashboard that never commits leaves Peek listening', async () => {
    const { link, open, opens } = linked();
    link.loaded(LOAD_A);
    link.ready(LOAD_A);
    link.leaving();
    link.stopped();
    const reply = open('c1');
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(1);
    expect(await reply).toMatchObject({ ok: true });
  });

  it('P-5: a new window waits for its own Peek', async () => {
    const { link, open, opens } = linked();
    link.loaded(LOAD_A);
    link.ready(LOAD_A);
    link.reset();
    const reply = open('c1');
    link.ready(LOAD_A);
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(0);
    link.loaded(LOAD_B);
    link.ready(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(1);
    expect(await reply).toMatchObject({ ok: true });
  });

  it('P-5: an open that gave up while it waited is never sent later', async () => {
    const { link, open, opens } = linked();
    link.loaded(LOAD_A);
    const reply = open('c1');
    await vi.advanceTimersByTimeAsync(limits.ATTACH_WAIT_MS + 100);
    expect(await reply).toMatchObject({ ok: false, code: 'failed', reason: 'the tab did not start' });
    link.ready(LOAD_A);
    await vi.advanceTimersByTimeAsync(0);
    expect(opens()).toBe(0);
  });
});

describe('P-1: an agent tab whose guest went with Peek leaves the store', () => {
  it('P-1: after a return from /welcome, which unmounts Peek, the transcript chip brings up the live tab of the next open, and no tab MAIN refuses to attach stays', async () => {
    vi.useFakeTimers();
    const win = new Window({ url: 'https://dashboard.invalid/' });
    vi.stubGlobal('window', win);
    try {
      const LOAD = 'a'.repeat(32);
      let tickets = 0;
      let gen = 0;
      let link: PeekLink | null = null;
      const tabs = createAgentTabs({
        window: () => 'ok',
        send: (message) => link!.send(message),
        emit: (event) => {
          gen = event.gen;
        },
        ticket: () => (tickets++).toString(16).padStart(32, '0'),
        clear: async () => undefined,
      });
      /** The guests of the `<webview>`s Peek shows, by ticket; the tickets MAIN refused. */
      const guests = new Map<string, BoundTab>();
      const refused: string[] = [];
      let mounted = false;
      /** Peek renders a `<webview>` for each agent tab of the store, which asks MAIN to attach with its ticket. */
      const render = (): void => {
        if (!mounted) return;
        for (const tab of webPaneSnapshot().tabs) {
          if (tab.kind !== 'agent' || guests.has(tab.ticket) || refused.includes(tab.ticket)) continue;
          const partition = tabs.takeTicket(tab.ticket, CLAIM);
          const bound =
            partition === null
              ? null
              : tabs.attach(
                  GUEST,
                  (p) => p === partition,
                  () => fakeDriver(async () => okReply()),
                );
          if (bound === null) refused.push(tab.ticket);
          else guests.set(tab.ticket, bound);
        }
      };
      link = createPeekLink(
        (message) => {
          // The preload posts MAIN's message into the dashboard's window.
          win.dispatchEvent(
            new win.MessageEvent('message', { data: { type: AGENT_TAB_MESSAGE, event: message }, source: win }),
          );
          queueMicrotask(render);
        },
        (ticket) => tabs.unclaimed(ticket),
        (load) => tabs.documentGone(load),
        () => tabs.windowGone(),
      );
      /** WebPane mounts: it listens, and its tabs' `<webview>`s render. */
      const mount = (): (() => void) => {
        const off = onAgentTab(applyAgentTabMessage);
        mounted = true;
        link!.ready(LOAD);
        render();
        return () => {
          off();
          mounted = false;
          // Their `<webview>`s went with Peek: each guest is destroyed.
          for (const guest of guests.values()) guest.gone();
          guests.clear();
        };
      };
      let ids = 0;
      const open = async (owner: string): Promise<AgentTabReply> => {
        ids += 1;
        const answer = tabs.call(`call-${ids}`, {
          conv: 'c1',
          mode: 'chat',
          owner,
          gen,
          op: { kind: 'open', url: 'https://example.com/' },
        });
        await vi.advanceTimersByTimeAsync(0);
        return (await answer).reply;
      };

      link.loaded(LOAD);
      let unmount = mount();
      expect(await open('t1')).toMatchObject({ ok: true });
      const first = [...guests.keys()];
      expect(first).toHaveLength(1);

      // Choose a model: /welcome has no shell, so Peek and its `<webview>`s unmount; then back to the chat.
      unmount();
      unmount = mount();
      expect(await open('t2')).toMatchObject({ ok: true });
      const live = [...guests.keys()];
      expect(live).toHaveLength(1);
      expect(live).not.toEqual(first);

      showAgentTab('c1');
      const pane = webPaneSnapshot();
      const front = pane.tabs.find((tab) => tab.id === pane.active);
      expect(front?.kind === 'agent' ? front.ticket : null).toBe(live[0]);
      expect(pane.tabs.flatMap((tab) => (tab.kind === 'agent' ? [tab.ticket] : []))).toEqual(live);
      expect(refused).toEqual([]);
      unmount();
      expect(webPaneSnapshot().tabs).toEqual([]);
    } finally {
      vi.unstubAllGlobals();
      await win.happyDOM.close();
    }
  });
});

describe('S-2: what happens while the user has the tab never reaches the agent', () => {
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');
  const DOWNLOAD = { kind: 'download', file: 'statement.pdf' } as const;
  const WINDOW = { kind: 'window', url: 'https://example.com/pop', opened: true } as const;
  const alert = (driver: Driver): void =>
    driver.message('Page.javascriptDialogOpening', { type: 'alert', message: 'Signed in' });

  /** The tab manager over one real driver, opened by t1. */
  async function realTab() {
    const h = harness();
    h.setAutoAttach(false);
    const held = heldCdp();
    const driver = createDriver({ cdp: held.cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const opening = h.call('t1', open);
    await vi.waitFor(() => expect(h.ticketOf()).not.toBeNull());
    const ticket = h.ticketOf()!;
    h.tabs.takeTicket(ticket, CLAIM);
    const bound = h.tabs.attach(
      GUEST,
      (p) => p === agentPartition('c1'),
      () => driver,
    )!;
    expect(await opening).toMatchObject({ ok: true, page: { events: [] } });
    return { h, ticket, bound, driver, held };
  }

  it('S-2: a download, a window and a dialog during Take over are not in the reply after Hand back', async () => {
    const { h, ticket, bound, driver } = await realTab();
    h.tabs.userAction(ticket, 'take-over');
    bound.download('statement.pdf');
    bound.window('https://example.com/pop', 'load');
    alert(driver);
    h.tabs.userAction(ticket, 'hand-back');
    expect(await h.call('t1', snapshot)).toMatchObject({ ok: true, page: { events: [] } });
  });

  it('R7 M-2: a form pop-up the tab refused reaches the host as a form that was not sent, not as a blocked window', async () => {
    const { h, bound } = await realTab();
    bound.window('https://shop.example/pay', 'form');
    bound.window('https://example.com/pop', 'load');
    bound.window('http://example.com/pop', 'refused');
    const reply = await h.call('t1', snapshot);
    expect(reply).toMatchObject({
      ok: true,
      page: {
        events: [
          { kind: 'form-window', url: 'https://shop.example/pay' },
          WINDOW,
          { kind: 'window', url: 'http://example.com/pop', opened: false },
        ],
      },
    });
    expect(readAgentTabReply(reply)).toEqual(reply);
  });

  it('S-2: an event no op reported before a Take over is not in the reply after Hand back', async () => {
    const { h, ticket, bound } = await realTab();
    bound.download('statement.pdf');
    h.tabs.userAction(ticket, 'take-over');
    h.tabs.userAction(ticket, 'hand-back');
    expect(await h.call('t1', snapshot)).toMatchObject({ ok: true, page: { events: [] } });
  });

  it('S-2: a dialog while the user has the tab does not reach a new owner once the last owner ended without Hand back', async () => {
    const { h, ticket, driver } = await realTab();
    h.tabs.userAction(ticket, 'take-over');
    alert(driver);
    await h.call('t1', { kind: 'release' });
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: true, page: { events: [] } });
  });

  it('S-2: an event during an agent op, or between its ops, still shows', async () => {
    const { h, bound, held } = await realTab();
    bound.download('statement.pdf');
    expect(await h.call('t1', snapshot)).toMatchObject({ ok: true, page: { events: [DOWNLOAD] } });
    const release = held.hold(isWalk);
    const walks = held.sent.filter((s) => isWalk(s.method, s.params)).length;
    const look = h.call('t1', snapshot);
    await vi.waitFor(() => expect(held.sent.filter((s) => isWalk(s.method, s.params))).toHaveLength(walks + 1));
    bound.window('https://example.com/pop', 'load');
    release();
    expect(await look).toMatchObject({ ok: true, page: { events: [WINDOW] } });
  });
});

describe("R11 Q-b: the file picker is caught only while the agent drives, so the user's own picker shows", () => {
  it('R11 Q-b: turns the file picker interception off when the user may use the tab and on when the agent drives it again (probed on Electron 45.5.0)', async () => {
    const h = harness();
    h.setAutoAttach(false);
    const held = heldCdp();
    const driver = createDriver({ cdp: held.cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const caught = (): unknown =>
      held.sent.filter((s) => s.method === 'Page.setInterceptFileChooserDialog').at(-1)?.params.enabled;
    const opening = h.call('t1', open);
    await vi.waitFor(() => expect(h.ticketOf()).not.toBeNull());
    const ticket = h.ticketOf()!;
    h.tabs.takeTicket(ticket, CLAIM);
    h.tabs.attach(
      GUEST,
      (p) => p === agentPartition('c1'),
      () => driver,
    );
    expect(await opening).toMatchObject({ ok: true });
    const got: Array<[string, unknown]> = [['open', caught()]];
    h.tabs.userAction(ticket, 'take-over');
    got.push(['take-over', caught()]);
    // A debugger the crashed page took comes back with the user's setting.
    await driver.start();
    got.push(['setup while the user has the tab', caught()]);
    h.tabs.userAction(ticket, 'hand-back');
    got.push(['hand-back', caught()]);
    h.tabs.userAction(ticket, 'stop');
    got.push(['stop', caught()]);
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: true });
    got.push(['a new owner', caught()]);
    await h.call('t2', { kind: 'release' });
    await h.call('t1', { kind: 'release' });
    got.push(['the last owner ended', caught()]);
    expect(got).toEqual([
      ['open', true],
      ['take-over', false],
      ['setup while the user has the tab', false],
      ['hand-back', true],
      ['stop', false],
      ['a new owner', true],
      ['the last owner ended', false],
    ]);
  });
});

describe('P-2: the deadline of an op whose input went keeps that it may have gone through', () => {
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');
  const click: AgentTabOp = { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO };
  const START = {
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
  };

  /** `cdp` with every answer half a second late, as on a slow page: a click's commands take most of its budget. */
  function laggy(cdp: Cdp): Cdp {
    const late = <T>(value: T): Promise<T> => new Promise((resolve) => setTimeout(() => resolve(value), 500));
    return {
      send: (method, params) => cdp.send(method, params).then(late),
      sendNow: (method, params) => cdp.sendNow(method, params).then(late),
      ready: () => cdp.ready(),
    };
  }

  /**
   * The tab manager over a real driver on a slow page. The click's press starts a navigation whose load the click
   * waits for to the edge of its budget; the list it then reads is held past the deadline.
   */
  async function clickHeldPastPress() {
    vi.useFakeTimers();
    const h = harness();
    h.setAutoAttach(false);
    const held = heldCdp();
    const at = { url: 'https://example.com/', title: 'Example' };
    const driver = createDriver({
      cdp: laggy(held.cdp),
      page: fakePage({ url: () => at.url, title: () => at.title }),
      mode: () => 'chat',
      dark: () => false,
    });
    const opening = h.call('t1', open);
    await vi.advanceTimersByTimeAsync(0);
    const ticket = h.ticketOf()!;
    h.tabs.takeTicket(ticket, CLAIM);
    h.tabs.attach(
      GUEST,
      (p) => p === agentPartition('c1'),
      () => driver,
    );
    await vi.advanceTimersByTimeAsync(10_000);
    expect(await opening).toMatchObject({ ok: true });
    const release = held.hold(isWalk);
    const deadline = Date.now() + limits.OP_BUDGET_MS.act;
    let reply: AgentTabReply | null = null;
    void h.call('t1', click).then((value) => {
      reply = value;
    });
    for (let i = 0; i < 200 && !held.was('Input.dispatchMouseEvent', 'mousePressed'); i += 1) {
      await vi.advanceTimersByTimeAsync(100);
    }
    expect(held.was('Input.dispatchMouseEvent', 'mousePressed')).toBe(true);
    driver.navigationStarted();
    const walks = (): number => held.sent.filter((s) => isWalk(s.method, s.params)).length;
    const before = walks();
    for (let i = 0; i < 200 && walks() === before; i += 1) await vi.advanceTimersByTimeAsync(100);
    expect(walks()).toBe(before + 1);
    expect(Date.now()).toBeLessThan(deadline);
    /** The user moves to their account; the deadline passes while the list is still held. */
    const toAccount = (): void => {
      at.url = 'https://example.com/account';
      at.title = 'Your account';
    };
    const pastDeadline = async (): Promise<AgentTabReply | null> => {
      await vi.advanceTimersByTimeAsync(deadline - Date.now() + 1);
      return reply;
    };
    const unwind = async (): Promise<void> => {
      release();
      await vi.advanceTimersByTimeAsync(5_000);
    };
    return { h, ticket, toAccount, pastDeadline, unwind };
  }

  it('P-2: answers sent-stopped with the page it started on when Stop came while the list after the press was read', async () => {
    const { h, ticket, toAccount, pastDeadline, unwind } = await clickHeldPastPress();
    h.tabs.userAction(ticket, 'stop');
    toAccount();
    const reply = await pastDeadline();
    expect(reply).toEqual({ ok: false, code: 'sent-stopped', reason: null, page: START, walk: null });
    expect(readAgentTabReply(reply)).toEqual(reply);
    await unwind();
  });

  it('P-2: answers sent-taken-over with the page it started on when Take over came while the list after the press was read', async () => {
    const { h, ticket, toAccount, pastDeadline, unwind } = await clickHeldPastPress();
    h.tabs.userAction(ticket, 'take-over');
    toAccount();
    const reply = await pastDeadline();
    expect(reply).toEqual({ ok: false, code: 'sent-taken-over', reason: null, page: START, walk: null });
    expect(readAgentTabReply(reply)).toEqual(reply);
    await unwind();
  });

  it('P-2: answers timeout with the reason that the step was sent when nothing crossed it', async () => {
    const { h, pastDeadline, unwind } = await clickHeldPastPress();
    const reply = await pastDeadline();
    expect(reply).toEqual({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON, page: null, walk: null });
    expect(readAgentTabReply(reply)).toEqual(reply);
    await unwind();
    const next = h.call('t1', snapshot);
    await vi.advanceTimersByTimeAsync(5_000);
    expect(await next).toMatchObject({ ok: true });
  });

  it('P-2: the host keeps the reason line of a deadline timeout whose step was sent, so the model reads it may have gone through', () => {
    expect(isBrowserReason('timeout', SENT_TIMEOUT_REASON)).toBe(true);
    expect(formatErrorText('timeout', SENT_TIMEOUT_REASON).split('\n')[2]).toBe(`reason: ${SENT_TIMEOUT_REASON}`);
  });
});

const CLICK: AgentTabOp = { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO };

/** The tab manager over a real driver whose page never ends a load after the first. */
async function slowTab(answers: Parameters<typeof heldCdp>[0] = {}) {
  vi.useFakeTimers();
  const h = harness();
  h.setAutoAttach(false);
  const held = heldCdp(answers);
  let loads = 0;
  const driver = createDriver({
    cdp: held.cdp,
    page: fakePage({
      loading: () => loads > 1,
      load: () => {
        loads += 1;
        return loads === 1 ? Promise.resolve() : new Promise<void>(() => undefined);
      },
    }),
    mode: () => 'chat',
    dark: () => false,
  });
  const opening = h.call('t1', open);
  await vi.advanceTimersByTimeAsync(0);
  const ticket = h.ticketOf()!;
  h.tabs.takeTicket(ticket, CLAIM);
  h.tabs.attach(
    GUEST,
    (p) => p === agentPartition('c1'),
    () => driver,
  );
  await vi.advanceTimersByTimeAsync(1_000);
  expect(await opening).toMatchObject({ ok: true });
  let reply: AgentTabReply | null = null;
  const start = (op: AgentTabOp): void => {
    void h.call('t1', op).then((value) => {
      reply = value;
    });
  };
  return { h, ticket, held, driver, start, reply: () => reply };
}

/** A click whose press starts a navigation that never loads; the click is in its load wait. */
async function clickInLoadWait() {
  const tab = await slowTab();
  tab.start(CLICK);
  for (let i = 0; i < 100 && !tab.held.was('Input.dispatchMouseEvent', 'mousePressed'); i += 1) {
    await vi.advanceTimersByTimeAsync(10);
  }
  expect(tab.held.was('Input.dispatchMouseEvent', 'mousePressed')).toBe(true);
  tab.driver.navigationStarted();
  await vi.advanceTimersByTimeAsync(500);
  expect(tab.reply()).toBeNull();
  return tab;
}

describe('P-3: Take over or Stop cuts a load wait already in progress to a second', () => {
  const next: AgentTabOp = { kind: 'open', url: 'https://example.com/next' };

  for (const [name, act, code] of [
    [
      'Take over',
      (t: Awaited<ReturnType<typeof slowTab>>) => t.h.tabs.userAction(t.ticket, 'take-over'),
      'sent-taken-over',
    ],
    [
      'Take over and a quick Hand back',
      (t: Awaited<ReturnType<typeof slowTab>>) => {
        t.h.tabs.userAction(t.ticket, 'take-over');
        t.h.tabs.userAction(t.ticket, 'hand-back');
      },
      'sent-taken-over',
    ],
    ['Stop', (t: Awaited<ReturnType<typeof slowTab>>) => t.h.tabs.userAction(t.ticket, 'stop'), 'sent-stopped'],
  ] as const) {
    it(`P-3: a click in its load wait answers ${code} about a second after ${name}`, async () => {
      const tab = await clickInLoadWait();
      act(tab);
      await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 100);
      expect(tab.reply()).toMatchObject({ ok: false, code });
    });
  }

  it('P-3: a click whose Take over and Hand back came before its load wait answers sent-taken-over in a second', async () => {
    const tab = await slowTab();
    tab.start(CLICK);
    for (let i = 0; i < 100 && !tab.held.was('Input.dispatchMouseEvent', 'mousePressed'); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    tab.h.tabs.userAction(tab.ticket, 'take-over');
    tab.h.tabs.userAction(tab.ticket, 'hand-back');
    tab.driver.navigationStarted();
    await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 100);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'sent-taken-over' });
  });

  it('P-3: an open in its load wait answers sent-taken-over about a second after Take over', async () => {
    const tab = await slowTab();
    tab.start(next);
    await vi.advanceTimersByTimeAsync(500);
    expect(tab.reply()).toBeNull();
    tab.h.tabs.userAction(tab.ticket, 'take-over');
    await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 100);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'sent-taken-over' });
  });

  it('P-3: a load wait no Take over or Stop crossed keeps its length', async () => {
    const tab = await clickInLoadWait();
    tab.h.tabs.userAction(tab.ticket, 'hand-back');
    await vi.advanceTimersByTimeAsync(5_000);
    expect(tab.reply()).toBeNull();
  });
});

describe('S3-2: Take over or Stop cuts a same-page quiet wait already in progress to a second', () => {
  const scroll: AgentTabOp = { kind: 'scroll', direction: 'down' };
  const evaluates =
    (start: string) =>
    (method: string, params: Record<string, unknown>): boolean =>
      method === 'Runtime.evaluate' && String(params.expression).startsWith(start);
  const isQuiet = evaluates('__mlx.quiet(');

  /** The page never goes quiet; the op waits for it once its input went. */
  async function inQuietWait(op: AgentTabOp) {
    const tab = await slowTab();
    tab.held.hold(isQuiet);
    tab.start(op);
    const waiting = (): boolean => tab.held.sent.some((s) => isQuiet(s.method, s.params));
    for (let i = 0; i < 100 && !waiting(); i += 1) await vi.advanceTimersByTimeAsync(10);
    expect(waiting()).toBe(true);
    expect(tab.reply()).toBeNull();
    return tab;
  }

  for (const [name, op] of [
    ['click', CLICK],
    ['scroll', scroll],
  ] as const) {
    it(`S3-2: a ${name} in its quiet wait answers sent-taken-over about a second after Take over`, async () => {
      const tab = await inQuietWait(op);
      tab.h.tabs.userAction(tab.ticket, 'take-over');
      await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 100);
      expect(tab.reply()).toMatchObject({ ok: false, code: 'sent-taken-over' });
    });
  }

  it('S3-2: a click in its quiet wait answers sent-stopped about a second after Stop', async () => {
    const tab = await inQuietWait(CLICK);
    tab.h.tabs.userAction(tab.ticket, 'stop');
    await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 100);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'sent-stopped' });
  });

  it('S3-2: a scroll whose Take over came while its scroll went waits a second at most for quiet', async () => {
    const tab = await slowTab();
    const isScroll = evaluates('__mlx.scroll(');
    const release = tab.held.hold(isScroll);
    tab.held.hold(isQuiet);
    tab.start(scroll);
    for (let i = 0; i < 100 && !tab.held.sent.some((s) => isScroll(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    tab.h.tabs.userAction(tab.ticket, 'take-over');
    release();
    await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 100);
    expect(tab.held.sent.some((s) => isQuiet(s.method, s.params))).toBe(true);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'sent-taken-over' });
  });

  it('S3-2: a quiet wait no Take over or Stop crossed keeps its length', async () => {
    const tab = await inQuietWait(CLICK);
    await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 1_000);
    expect(tab.reply()).toBeNull();
  });
});

describe("S3-3: the Control Panel's abort cuts a wait already in progress to a second", () => {
  it('S3-3: a click in its load wait answers sent-stopped about a second after its abort', async () => {
    const tab = await clickInLoadWait();
    // The open that made the tab was call-1.
    tab.h.tabs.abort('call-2');
    await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 100);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'sent-stopped', reason: null, walk: null });
    expect(tab.reply()?.page?.url).toBe('https://example.com/');
  });

  it('S3-3: a click in its quiet wait answers sent-stopped about a second after its abort', async () => {
    const tab = await slowTab();
    const isQuiet = (method: string, params: Record<string, unknown>): boolean =>
      method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.quiet(');
    tab.held.hold(isQuiet);
    tab.start(CLICK);
    for (let i = 0; i < 100 && !tab.held.sent.some((s) => isQuiet(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(tab.reply()).toBeNull();
    tab.h.tabs.abort('call-2');
    await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 100);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'sent-stopped', reason: null, walk: null });
    expect(tab.reply()?.page?.url).toBe('https://example.com/');
  });
});

describe('P-2: a quiet wait that Take over cut sends nothing more to the page', () => {
  const evaluates =
    (start: string) =>
    (method: string, params: Record<string, unknown>): boolean =>
      method === 'Runtime.evaluate' && String(params.expression).startsWith(start);
  const isQuiet = evaluates('__mlx.quiet(');

  /** A click cut in its quiet wait by Take over, then Hand back; the page never answers its quiet. */
  async function cutAndHandedBack(answers: Parameters<typeof heldCdp>[0] = {}) {
    const tab = await slowTab(answers);
    const releaseQuiet = tab.held.hold(isQuiet);
    tab.start(CLICK);
    const quietAt = (): number => tab.held.sent.findIndex((s) => isQuiet(s.method, s.params));
    for (let i = 0; i < 100 && quietAt() === -1; i += 1) await vi.advanceTimersByTimeAsync(10);
    expect(quietAt()).not.toBe(-1);
    const sentAt = Date.now();
    tab.h.tabs.userAction(tab.ticket, 'take-over');
    await vi.advanceTimersByTimeAsync(limits.HURRIED_SETTLE_MS + 100);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'sent-taken-over' });
    tab.h.tabs.userAction(tab.ticket, 'hand-back');
    return { tab, releaseQuiet, sentAt };
  }

  it('P-2 T-5: the next op walks before the old quiet evaluate times out, and that timeout sends no Runtime.terminateExecution while the walk is out', async () => {
    const { tab, sentAt } = await cutAndHandedBack();
    // The old quiet's own command cap: its whole wait plus 1.5 s, from about `sentAt`.
    const oldTimeout = sentAt + limits.QUIET_CAP_MS + 1_500;
    await vi.advanceTimersByTimeAsync(sentAt + 2_500 - Date.now());
    const isWalk = evaluates('__mlx.walk(');
    const walks = (): number => tab.held.sent.filter((s) => isWalk(s.method, s.params)).length;
    const before = walks();
    const releaseWalk = tab.held.hold(isWalk);
    let answered = false;
    const next = tab.h.call('t1', snapshot).then((reply) => {
      answered = true;
      return reply;
    });
    for (let i = 0; i < 20 && walks() === before; i += 1) await vi.advanceTimersByTimeAsync(10);
    expect(walks()).toBe(before + 1);
    expect(Date.now()).toBeLessThan(oldTimeout - 1_000);
    await vi.advanceTimersByTimeAsync(oldTimeout + 100 - Date.now());
    expect(answered).toBe(false);
    expect(tab.held.was('Runtime.terminateExecution')).toBe(false);
    releaseWalk();
    expect(await next).toMatchObject({ ok: true });
  });

  it('P-2: the old quiet evaluate makes no new world when its document is gone after its wait ended', async () => {
    const answers: Parameters<typeof heldCdp>[0] = {};
    const { tab, releaseQuiet } = await cutAndHandedBack(answers);
    const worlds = (): number => tab.held.sent.filter((s) => s.method === 'Page.createIsolatedWorld').length;
    const before = worlds();
    answers.quietError = 'Cannot find context with specified id';
    releaseQuiet();
    await vi.advanceTimersByTimeAsync(100);
    expect(worlds()).toBe(before);
    expect(tab.held.sent.filter((s) => isQuiet(s.method, s.params))).toHaveLength(1);
  });
});

describe('R10 P-3: a read that outlived its wait stops no script of the page', () => {
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');

  it('R10 P-3: a snapshot whose walk is held across Take over sends no Runtime.terminateExecution, and answers user-control', async () => {
    const tab = await slowTab();
    const release = tab.held.hold(isWalk);
    const walks = (): number => tab.held.sent.filter((s) => isWalk(s.method, s.params)).length;
    const before = walks();
    tab.start(snapshot);
    for (let i = 0; i < 100 && walks() === before; i += 1) await vi.advanceTimersByTimeAsync(10);
    expect(walks()).toBe(before + 1);
    tab.h.tabs.userAction(tab.ticket, 'take-over');
    await vi.advanceTimersByTimeAsync(limits.CDP_COMMAND_MS + 1_000);
    expect(tab.held.was('Runtime.terminateExecution')).toBe(false);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'user-control' });
    release();
    await vi.advanceTimersByTimeAsync(100);
    expect(tab.held.was('Runtime.terminateExecution')).toBe(false);
  });

  it('R10 P-3: a walk that does not answer in time is cut by its own timeout and sends no Runtime.terminateExecution', async () => {
    vi.useFakeTimers();
    const { cdp, hold, sent, was } = heldCdp();
    hold(isWalk);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(snapshot, fakeControl());
    await vi.advanceTimersByTimeAsync(limits.CDP_COMMAND_MS + 1_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: null });
    expect(sent.find((s) => isWalk(s.method, s.params))?.params.timeout).toBe(limits.CDP_COMMAND_MS);
    expect(was('Runtime.terminateExecution')).toBe(false);
  });

  it('R10 P-3: a walk its own timeout cut in the page answers timeout, as Electron rejects it, not that the browser failed', async () => {
    const { cdp, was } = heldCdp();
    const cut: Cdp = {
      send: (method, params) =>
        method === 'Runtime.evaluate' && isWalk(method, params ?? {})
          ? Promise.reject(new Error('Execution was terminated'))
          : cdp.send(method, params),
      sendNow: (method, params) => cut.send(method, params),
      ready: () => cdp.ready(),
    };
    const driver = createDriver({ cdp: cut, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(snapshot, fakeControl())).toMatchObject({ ok: false, code: 'timeout', reason: null });
    expect(was('Runtime.terminateExecution')).toBe(false);
  });
});

describe("S2-1: the driver's own timeout says the step may have gone through once its input went", () => {
  const click: AgentTabOp = { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO };
  const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };

  it('S2-1: answers a click whose press lost its ack timeout, with the reason that the step was sent', async () => {
    vi.useFakeTimers();
    const { cdp, hold } = heldCdp();
    hold((method, params) => method === 'Input.dispatchMouseEvent' && params.type === 'mousePressed');
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, fakeControl({ next: 9 }));
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
  });

  it('S2-1: answers a key whose key down lost its ack timeout, with the reason that the step was sent', async () => {
    vi.useFakeTimers();
    const { cdp, hold } = heldCdp();
    hold((method, params) => method === 'Input.dispatchKeyEvent' && params.type === 'keyDown');
    const keyDone = vi.fn();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(press, fakeControl({ focus: async () => 'f-1', keyDone }));
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toEqual({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON, page: null, walk: null });
    expect(keyDone).toHaveBeenCalledWith('f-1');
  });

  it('S2-1: answers timeout with no reason when the op timed out before its input went', async () => {
    vi.useFakeTimers();
    const { cdp, hold, was } = heldCdp();
    hold(isInfo);
    const acted = vi.fn();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, fakeControl({ next: 9, acted }));
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toEqual({ ok: false, code: 'timeout', reason: null, page: null, walk: null });
    expect(was('Input.dispatchMouseEvent', 'mousePressed')).toBe(false);
    expect(acted).not.toHaveBeenCalled();
    const late = await driver.run(open, fakeControl({ deadline: Date.now() - 1, acted }));
    expect(late).toMatchObject({ ok: false, code: 'timeout', reason: null });
    expect(acted).not.toHaveBeenCalled();
  });
});

describe('R10 Q-1: a crash once the input went answers that the step was sent', () => {
  const click: AgentTabOp = { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO };
  const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');
  const SENT_CRASH = { ok: false, code: 'timeout', reason: SENT_CRASH_REASON, page: null, walk: null };

  /** Runs `op` with the first command `match` takes held; the renderer crashes once that command went. */
  async function crashWhile(
    op: AgentTabOp,
    match: (method: string, params: Record<string, unknown>) => boolean,
    control: OpControl = fakeControl({ next: 9 }),
  ) {
    vi.useFakeTimers();
    const { cdp, hold, sent } = heldCdp();
    hold(match);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(op, control);
    for (let i = 0; i < 100 && !sent.some((s) => match(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(sent.some((s) => match(s.method, s.params))).toBe(true);
    driver.crashed();
    return { driver, pending };
  }

  it('R10 Q-1: a crash while the key down waits for its ack answers the sent outcome, not that the page crashed', async () => {
    const keyDone = vi.fn();
    const { pending } = await crashWhile(
      press,
      (method, params) => method === 'Input.dispatchKeyEvent' && params.type === 'keyDown',
      fakeControl({ focus: async () => 'f-1', keyDone }),
    );
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toEqual(SENT_CRASH);
    expect(keyDone).toHaveBeenCalledWith('f-1');
  });

  it('R10 Q-1: a crash while the release waits for its ack answers the sent outcome and says the page crashed', async () => {
    const { pending } = await crashWhile(
      click,
      (method, params) => method === 'Input.dispatchMouseEvent' && params.type === 'mouseReleased',
    );
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: SENT_CRASH_REASON });
  });

  it('R10 Q-1: a crash after the click while its list is read answers the sent outcome, not that the page crashed', async () => {
    const { pending } = await crashWhile(click, isWalk);
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toEqual(SENT_CRASH);
  });

  it('R10 Q-1: the deadline of a sent step the page crashed under says the page crashed', async () => {
    const control = fakeControl({ next: 9 });
    const { driver } = await crashWhile(
      click,
      (method, params) => method === 'Input.dispatchMouseEvent' && params.type === 'mouseReleased',
      control,
    );
    expect(driver.overdue(control)).toEqual(SENT_CRASH);
  });

  it('R10 Q-1: a crash before the input still answers that the page crashed, and the host reads both reasons', async () => {
    const { pending } = await crashWhile(click, isInfo);
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'load-failed', reason: 'the page crashed' });
    expect(readAgentTabReply(SENT_CRASH)).toEqual(SENT_CRASH);
    expect(isBrowserReason('timeout', SENT_CRASH_REASON)).toBe(true);
    expect(formatErrorText('timeout', SENT_CRASH_REASON).split('\n')[2]).toBe(`reason: ${SENT_CRASH_REASON}`);
  });
});

describe("R11 P-2: the user's reload after a crash does not erase the crash of a step that was sent", () => {
  const click: AgentTabOp = { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: GO };
  const isQuiet = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.quiet(');
  const SENT_CRASH = { ok: false, code: 'timeout', reason: SENT_CRASH_REASON, page: null, walk: null };

  /** A click whose settle the renderer crashes under; the user reloads the page and the list after it is read. */
  async function crashThenReload(control: OpControl) {
    vi.useFakeTimers();
    const { cdp, hold, sent } = heldCdp();
    const release = hold(isQuiet);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(click, control);
    for (let i = 0; i < 100 && !sent.some((s) => isQuiet(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(sent.some((s) => s.method === 'Input.dispatchMouseEvent' && s.params.type === 'mouseReleased')).toBe(true);
    driver.crashed();
    driver.navigationStarted();
    driver.committed();
    driver.loadStopped();
    return { driver, pending, release, sent };
  }

  it('R11 P-2: a crash during the settle after a click answers the sent crash outcome, though the reload let the list be read', async () => {
    const { pending, release, sent } = await crashThenReload(fakeControl({ next: 9 }));
    release();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(sent.filter((s) => s.method === 'Page.createIsolatedWorld')).toHaveLength(2);
    expect(await pending).toEqual(SENT_CRASH);
  });

  it('R11 P-2: the deadline of a sent click the page crashed under says the page crashed, though the user reloaded it', async () => {
    const control = fakeControl({ next: 9 });
    const { driver } = await crashThenReload(control);
    expect(driver.overdue(control)).toEqual(SENT_CRASH);
  });

  it('R11 M1: a click the page crashed under before its press still says the page crashed, though the user reloaded it', async () => {
    vi.useFakeTimers();
    const { cdp, hold, sent } = heldCdp();
    hold(isInfo);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const control = fakeControl({ next: 9 });
    const pending = driver.run(click, control);
    for (let i = 0; i < 100 && !sent.some((s) => isInfo(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    driver.crashed();
    driver.navigationStarted();
    driver.committed();
    driver.loadStopped();
    expect(driver.overdue(control)).toMatchObject({ ok: false, code: 'load-failed', reason: 'the page crashed' });
    await vi.advanceTimersByTimeAsync(20_000);
    expect(sent.some((s) => s.method === 'Input.dispatchMouseEvent' && s.params.type === 'mousePressed')).toBe(false);
    expect(await pending).toMatchObject({ ok: false, code: 'load-failed', reason: 'the page crashed' });
  });
});

describe('an open past its budget starts no page', () => {
  /** A real driver over a fake debugger; it records each address it loads, and its setup waits for `setup`. */
  function loadingDriver(loads: string[], setup: Promise<void> | null = null): Driver {
    const driver = createDriver({
      cdp: fakeCdp().cdp,
      page: fakePage({
        load: async (url) => {
          loads.push(url);
        },
      }),
      mode: () => 'chat',
      dark: () => false,
    });
    return setup === null ? driver : { ...driver, start: () => setup };
  }

  /** An open of B that waits for the session clear of A's closed tab until `at`, then asks the SPA for its guest. */
  async function openAfterClear(at: number) {
    vi.useFakeTimers();
    const h = harness();
    const first = h.call('A', open);
    await vi.advanceTimersByTimeAsync(0);
    expect(await first).toMatchObject({ ok: true });
    const old = h.bound.at(-1)!;
    h.tabs.userAction(old.ticket, 'close');
    h.setAutoAttach(false);
    const start = Date.now();
    let reply: AgentTabReply | null = null;
    void h.call('B', open).then((value) => {
      reply = value;
    });
    await vi.advanceTimersByTimeAsync(at);
    old.gone();
    await vi.advanceTimersByTimeAsync(0);
    const ticket = h.ticketOf()!;
    expect(ticket).not.toBe(old.ticket);
    return { h, ticket, start, reply: () => reply };
  }

  it('answers timeout at the deadline and binds no guest that attaches after it', async () => {
    const { h, ticket, start, reply } = await openAfterClear(25_000);
    await vi.advanceTimersByTimeAsync(start + 30_000 - Date.now());
    expect(reply()).toMatchObject({ ok: false, code: 'timeout' });
    await vi.advanceTimersByTimeAsync(1_000);
    const loads: string[] = [];
    const partition = h.tabs.takeTicket(ticket, CLAIM);
    if (partition !== null) {
      h.tabs.attach(
        GUEST,
        (p) => p === partition,
        () => loadingDriver(loads),
      );
    }
    await vi.advanceTimersByTimeAsync(5_000);
    expect(loads).toEqual([]);
    expect(partition).toBeNull();
  });

  it('answers timeout at the deadline and loads nothing when the setup of a guest that attached in time ends after it', async () => {
    const { h, ticket, start, reply } = await openAfterClear(29_000);
    let setupDone!: () => void;
    const setup = new Promise<void>((resolve) => (setupDone = resolve));
    const loads: string[] = [];
    await vi.advanceTimersByTimeAsync(500);
    const partition = h.tabs.takeTicket(ticket, CLAIM)!;
    expect(
      h.tabs.attach(
        GUEST,
        (p) => p === partition,
        () => loadingDriver(loads, setup),
      ),
    ).not.toBeNull();
    await vi.advanceTimersByTimeAsync(start + 30_000 - Date.now());
    expect(reply()).toMatchObject({ ok: false, code: 'timeout' });
    await vi.advanceTimersByTimeAsync(200);
    setupDone();
    await vi.advanceTimersByTimeAsync(5_000);
    expect(loads).toEqual([]);
    const next = h.call('B', open);
    await vi.advanceTimersByTimeAsync(5_000);
    expect(await next).toMatchObject({ ok: true });
    expect(loads).toEqual(['https://example.com/']);
  });

  it('loads no address and goes no step back once the op is past its deadline', async () => {
    const loads: string[] = [];
    const acted = vi.fn();
    const late = loadingDriver(loads);
    expect(await late.run(open, fakeControl({ deadline: Date.now() - 1, acted }))).toMatchObject({
      ok: false,
      code: 'timeout',
    });
    expect(loads).toEqual([]);
    const goBack = vi.fn();
    const back = createDriver({
      cdp: fakeCdp().cdp,
      page: fakePage({ canGoBack: () => true, backUrl: () => 'https://example.com/a', goBack }),
      mode: () => 'chat',
      dark: () => false,
    });
    expect(await back.run({ kind: 'back' }, fakeControl({ deadline: Date.now() - 1, acted }))).toMatchObject({
      ok: false,
      code: 'timeout',
    });
    expect(goBack).not.toHaveBeenCalled();
    expect(acted).not.toHaveBeenCalled();
  });
});

describe('R8 P-3: a tab closed while it starts answers that it was closed', () => {
  const closed = { ok: false, code: 'stopped', reason: TAB_CLOSED_REASON };

  /** An open whose guest the test attaches with a driver whose setup ends when `start` settles. */
  async function starting(start: () => Promise<void>) {
    const h = harness();
    h.setAutoAttach(false);
    const opening = h.call('t1', open);
    await vi.waitFor(() => expect(h.ticketOf()).not.toBeNull());
    const ticket = h.ticketOf()!;
    const attach = (): BoundTab | null => {
      const partition = h.tabs.takeTicket(ticket, CLAIM);
      if (partition === null) return null;
      return h.tabs.attach(
        GUEST,
        (p) => p === partition,
        () => ({ ...fakeDriver(async () => okReply()), start }),
      );
    };
    return { h, opening, ticket, attach };
  }

  it('R8 P-3: answers stopped, the tab was closed, when the user closes it before its guest binds', async () => {
    const { h, opening, ticket } = await starting(async () => undefined);
    h.tabs.userAction(ticket, 'close');
    expect(await opening).toMatchObject(closed);
  });

  for (const ends of ['works', 'fails'] as const) {
    it(`R8 P-3: answers stopped, the tab was closed, when the user closes it while its setup runs and the setup ${ends}`, async () => {
      let done!: () => void;
      let broke!: (error: Error) => void;
      const start = (): Promise<void> =>
        new Promise<void>((resolve, reject) => {
          done = resolve;
          broke = reject;
        });
      const { h, opening, ticket, attach } = await starting(start);
      expect(attach()).not.toBeNull();
      await vi.waitFor(() => expect(done).toBeDefined());
      h.tabs.userAction(ticket, 'close');
      if (ends === 'works') done();
      else broke(new Error('the debugger is not attached'));
      expect(await opening).toMatchObject(closed);
    });
  }

  it('R8 P-3: answers stopped, the tab was closed, when its setup outlives the budget after the user closed it', async () => {
    vi.useFakeTimers();
    let started = false;
    const { h, opening, ticket, attach } = await starting(() => {
      started = true;
      return new Promise<void>(() => undefined);
    });
    expect(attach()).not.toBeNull();
    await vi.advanceTimersByTimeAsync(0);
    expect(started).toBe(true);
    h.tabs.userAction(ticket, 'close');
    await vi.advanceTimersByTimeAsync(limits.OP_BUDGET_MS.open);
    expect(await opening).toMatchObject(closed);
  });

  it('R8 P-3: answers stopped, the tab was closed, when the user closes it right after its guest binds', async () => {
    const { h, opening, ticket, attach } = await starting(async () => undefined);
    expect(attach()).not.toBeNull();
    h.tabs.userAction(ticket, 'close');
    expect(await opening).toMatchObject(closed);
  });

  it('R8 P-3: still answers that the tab did not start when its own setup fails', async () => {
    const { opening, attach } = await starting(async () => {
      throw new Error('Page.enable failed');
    });
    expect(attach()).not.toBeNull();
    expect(await opening).toMatchObject({ ok: false, code: 'failed', reason: 'the tab did not start' });
  });
});

describe('R9 P-2: a call that waited starts nothing once the window shows another computer or is gone', () => {
  const answers = {
    external: { ok: false, code: 'no-window', reason: 'the window shows another computer' },
    none: { ok: false, code: 'no-window', reason: null },
  } as const;

  /** The tab manager with guests the test attaches; `ran` lists the ops the drivers ran. */
  function waiting() {
    const ran: AgentTabOp[] = [];
    const h = harness();
    h.setAutoAttach(false);
    const attach = (conv: string): BoundTab | null => {
      const partition = h.tabs.takeTicket(h.ticketOf(conv)!, CLAIM);
      if (partition === null) return null;
      return h.tabs.attach(
        GUEST,
        (p) => p === partition,
        () =>
          fakeDriver(async (op) => {
            ran.push(op);
            return okReply();
          }),
      );
    };
    return { h, ran, attach };
  }

  for (const where of ['external', 'none'] as const) {
    it(`R9 P-2: an open that waited for the attach slot mints no ticket once the window is ${where}`, async () => {
      const { h, attach } = waiting();
      const first = h.call('t1', open, 'c1');
      await vi.waitFor(() => expect(h.ticketOf('c1')).not.toBeNull());
      const second = h.call('t2', open, 'c2');
      await new Promise((resolve) => setTimeout(resolve, 0));
      h.setWindow(where);
      expect(attach('c1')).not.toBeNull();
      expect(await second).toMatchObject(answers[where]);
      expect(h.ticketOf('c2')).toBeNull();
      await first;
    });
  }

  it('R9 P-2: an open whose tab attached and set up after the switch to a paired computer runs no op and fronts nothing', async () => {
    const { h, ran, attach } = waiting();
    const opening = h.call('t1', open, 'c1');
    await vi.waitFor(() => expect(h.ticketOf('c1')).not.toBeNull());
    h.setWindow('external');
    expect(attach('c1')).not.toBeNull();
    expect(await opening).toMatchObject(answers.external);
    expect(ran).toEqual([]);
    expect(h.sent.filter((m) => m.type === 'front')).toEqual([]);
  });

  it('R9 P-2: a call queued behind the running op of its tab runs nothing once the window shows a paired computer', async () => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => (release = resolve));
    const ran: AgentTabOp[] = [];
    const h = harness(async (op) => {
      ran.push(op);
      if (op.kind === 'scroll') await held;
      return okReply();
    });
    expect(await h.call('t1', open)).toMatchObject({ ok: true });
    const running = h.call('t1', { kind: 'scroll', direction: 'down' });
    await vi.waitFor(() => expect(ran.map((op) => op.kind)).toEqual(['open', 'scroll']));
    const queued = h.call('t1', snapshot);
    await new Promise((resolve) => setTimeout(resolve, 0));
    h.setWindow('external');
    release();
    expect(await running).toMatchObject({ ok: true });
    expect(await queued).toMatchObject(answers.external);
    expect(ran.map((op) => op.kind)).toEqual(['open', 'scroll']);
  });
});

describe('R8 P-4: an open posted to a dashboard document a reload replaced goes to the next one', () => {
  const LOAD_A = 'a'.repeat(32);
  const LOAD_B = 'b'.repeat(32);

  /**
   * The tab manager sending through a Peek link to a Peek that attaches a guest only when the test says: `consume()`
   * plays the live document's `<webview>` taking the ticket of the newest open it heard and attaching.
   */
  function reloading() {
    vi.useFakeTimers();
    const heard: Array<{ message: AgentTabMessage; doc: string | null }> = [];
    let doc: string | null = null;
    let tickets = 0;
    let link: PeekLink | null = null;
    let where: 'ok' | 'none' | 'external' = 'ok';
    const tabs = createAgentTabs({
      window: () => where,
      send: (message) => link!.send(message),
      emit: () => undefined,
      ticket: () => (tickets++).toString(16).padStart(32, '0'),
      clear: async () => undefined,
    });
    link = createPeekLink(
      (message) => heard.push({ message, doc }),
      (ticket) => tabs.unclaimed(ticket),
      (gone) => tabs.documentGone(gone),
      () => tabs.windowGone(),
    );
    const opensIn = (load: string): Array<Extract<AgentTabMessage, { type: 'open' }>> =>
      heard.flatMap(({ message, doc: at }) => (message.type === 'open' && at === load ? [message] : []));
    /** The id of the newest guest; each `<webview>` that asks to attach gets the next one. */
    let made = 0;
    /**
     * The document's `<webview>` asks to attach: `will-attach-webview` takes the ticket, and its guest is made with the
     * next id.
     */
    const take = (load: string): { partition: string; guest: number } | null => {
      const ticket = opensIn(load).at(-1)?.ticket;
      if (ticket === undefined) return null;
      const partition = tabs.takeTicket(ticket, { doc: load, floor: made });
      if (partition === null) return null;
      made += 1;
      return { partition, guest: made };
    };
    /** `did-attach-webview` of the guest `took` made. */
    const bind = (took: { partition: string; guest: number }): BoundTab | null =>
      tabs.attach(
        took.guest,
        (p) => p === took.partition,
        () => fakeDriver(async () => okReply()),
      );
    const consume = (load: string): void => {
      const took = take(load);
      if (took !== null) bind(took);
    };
    const reload = (load: string): void => {
      link!.leaving();
      link!.committed();
      doc = load;
      link!.loaded(load);
      link!.ready(load);
    };
    let ids = 0;
    const open = (conv: string): Promise<AgentTabReply> => {
      ids += 1;
      return tabs
        .call(`call-${ids}`, {
          conv,
          mode: 'chat',
          owner: 't1',
          gen: 0,
          op: { kind: 'open', url: 'https://example.com/' },
        })
        .then((a) => a.reply);
    };
    const first = (load: string): void => {
      doc = load;
      link!.loaded(load);
      link!.ready(load);
    };
    /** The document `load` is the one Peek posts reach from now on. */
    const at = (load: string): void => {
      doc = load;
    };
    const windowIs = (now: 'ok' | 'none' | 'external'): void => {
      where = now;
    };
    return { tabs, link: link!, at, windowIs, open, opensIn, take, bind, consume, reload, first, heard };
  }

  it('R8 P-4: the new document gets the open its document before never took, and the tab opens at once', async () => {
    const { open, opensIn, consume, reload, first } = reloading();
    first(LOAD_A);
    const reply = open('c1');
    await vi.advanceTimersByTimeAsync(0);
    expect(opensIn(LOAD_A)).toHaveLength(1);
    reload(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    expect(opensIn(LOAD_B).map((m) => m.ticket)).toEqual(opensIn(LOAD_A).map((m) => m.ticket));
    consume(LOAD_B);
    await vi.advanceTimersByTimeAsync(100);
    expect(await reply).toMatchObject({ ok: true });
  });

  it("R8 P-4: an open of another conversation does not wait out the stranded open's 10 s", async () => {
    const { open, opensIn, consume, reload, first } = reloading();
    first(LOAD_A);
    const one = open('c1');
    await vi.advanceTimersByTimeAsync(0);
    reload(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    consume(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    const two = open('c2');
    await vi.advanceTimersByTimeAsync(0);
    expect(opensIn(LOAD_B).map((m) => m.conv)).toEqual(['c1', 'c2']);
    consume(LOAD_B);
    await vi.advanceTimersByTimeAsync(100);
    expect(await one).toMatchObject({ ok: true });
    expect(await two).toMatchObject({ ok: true });
  });

  it('R14 P-4: an open whose ticket the document before took and never bound goes to the next document as a fresh ticket at once', async () => {
    const { open, opensIn, take, bind, consume, reload, first } = reloading();
    first(LOAD_A);
    const one = open('c1');
    await vi.advanceTimersByTimeAsync(0);
    const old = take(LOAD_A);
    expect(old).not.toBeNull();
    reload(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    expect(opensIn(LOAD_B).map((m) => m.conv)).toEqual(['c1']);
    expect(opensIn(LOAD_B)[0]!.ticket).not.toBe(opensIn(LOAD_A)[0]!.ticket);
    // The old document's guest binding late takes nothing: its ticket is dead.
    expect(bind(old!)).toBeNull();
    // Another conversation's open waits for no stranded slot.
    const two = open('c2');
    await vi.advanceTimersByTimeAsync(0);
    consume(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    consume(LOAD_B);
    await vi.advanceTimersByTimeAsync(100);
    expect(await one).toMatchObject({ ok: true });
    expect(await two).toMatchObject({ ok: true });
  });

  it('R14 P-4: a guest of the document before that binds after the next document took the fresh ticket is not the tab', async () => {
    const { open, take, bind, reload, first } = reloading();
    first(LOAD_A);
    const one = open('c1');
    await vi.advanceTimersByTimeAsync(0);
    const old = take(LOAD_A)!;
    reload(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    const fresh = take(LOAD_B)!;
    expect(bind(old)).toBeNull();
    expect(bind(fresh)).not.toBeNull();
    await vi.advanceTimersByTimeAsync(100);
    expect(await one).toMatchObject({ ok: true });
  });

  it("R14 P-4: the fresh ticket also goes when the next document's preload names itself before the commit, or the window is new", async () => {
    for (const swap of ['early preload', 'new window'] as const) {
      const { link, at, opensIn, take, consume, first, open } = reloading();
      first(LOAD_A);
      const one = open('c1');
      await vi.advanceTimersByTimeAsync(0);
      expect(take(LOAD_A)).not.toBeNull();
      at(LOAD_B);
      if (swap === 'early preload') {
        link.leaving();
        link.loaded(LOAD_B);
        link.committed();
      } else {
        link.reset();
        link.loaded(LOAD_B);
      }
      link.ready(LOAD_B);
      await vi.advanceTimersByTimeAsync(0);
      expect([swap, opensIn(LOAD_B).map((m) => m.conv)]).toEqual([swap, ['c1']]);
      consume(LOAD_B);
      await vi.advanceTimersByTimeAsync(100);
      expect(await one).toMatchObject({ ok: true });
    }
  });

  it('R14 M3: an open waiting for its guest answers no-window at once when the window is destroyed, taken or not, and frees the slot', async () => {
    for (const taken of [false, true]) {
      const { open, take, first, link, windowIs } = reloading();
      first(LOAD_A);
      const settled: Array<AgentTabReply | null> = [null, null];
      void open('c1').then((reply) => (settled[0] = reply));
      await vi.advanceTimersByTimeAsync(0);
      if (taken) expect(take(LOAD_A)).not.toBeNull();
      void open('c2').then((reply) => (settled[1] = reply));
      await vi.advanceTimersByTimeAsync(0);
      // The window code on `closed`: the dashboard document went with its window.
      windowIs('none');
      link.closed();
      await vi.advanceTimersByTimeAsync(100);
      expect([taken, settled.map((reply) => reply?.ok === false && reply.code)]).toEqual([
        taken,
        ['no-window', 'no-window'],
      ]);
    }
  });

  it('R15 P-3: an open waiting before the preload named its document answers no-window at once when the window is destroyed, and the next window gets no old open', async () => {
    const { open, opensIn, consume, link, at, windowIs } = reloading();
    let one: AgentTabReply | null = null;
    void open('c1').then((reply) => (one = reply));
    await vi.advanceTimersByTimeAsync(0);
    // The window code on `closed`, before the preload sent its token.
    windowIs('none');
    link.closed();
    await vi.advanceTimersByTimeAsync(100);
    expect(one).toMatchObject({ ok: false, code: 'no-window' });
    // A new window at once: its Peek gets no open of the window before, and the slot is free.
    windowIs('ok');
    link.reset();
    at(LOAD_B);
    link.loaded(LOAD_B);
    link.ready(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    expect(opensIn(LOAD_B)).toEqual([]);
    const two = open('c2');
    await vi.advanceTimersByTimeAsync(0);
    expect(opensIn(LOAD_B).map((m) => m.conv)).toEqual(['c2']);
    consume(LOAD_B);
    await vi.advanceTimersByTimeAsync(100);
    expect(await two).toMatchObject({ ok: true });
  });

  it('R14 P-4: a reload after the guest bound posts no new open', async () => {
    const { open, opensIn, consume, reload, first } = reloading();
    first(LOAD_A);
    const one = open('c1');
    await vi.advanceTimersByTimeAsync(0);
    consume(LOAD_A);
    await vi.advanceTimersByTimeAsync(100);
    expect(await one).toMatchObject({ ok: true });
    reload(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    expect(opensIn(LOAD_B)).toEqual([]);
  });

  it('R8 P-4: an open that ended before the reload is not posted again', async () => {
    const { open, opensIn, reload, first } = reloading();
    first(LOAD_A);
    const reply = open('c1');
    await vi.advanceTimersByTimeAsync(limits.ATTACH_WAIT_MS + 100);
    expect(await reply).toMatchObject({ ok: false, code: 'failed' });
    reload(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    expect(opensIn(LOAD_B)).toEqual([]);
  });

  it('R8 P-4: the open of a tab the user closed before it attached is not posted again', async () => {
    const { tabs, open, opensIn, reload, first } = reloading();
    first(LOAD_A);
    const reply = open('c1');
    await vi.advanceTimersByTimeAsync(0);
    tabs.userAction(opensIn(LOAD_A)[0]!.ticket, 'close');
    expect(await reply).toMatchObject({ ok: false, code: 'stopped' });
    reload(LOAD_B);
    await vi.advanceTimersByTimeAsync(0);
    expect(opensIn(LOAD_B)).toEqual([]);
  });
});

describe('R8 M3: an open that waited for a session clear answers stopped once its call was stopped', () => {
  /** The tab of `c1` closed and its guest gone; the clear of its session runs until the test ends it. */
  async function clearing() {
    const ends: Array<(ok: boolean) => void> = [];
    const h = harness(
      undefined,
      () =>
        new Promise<void>((resolve, reject) => ends.push((ok) => (ok ? resolve() : reject(new Error('clear failed'))))),
    );
    await h.call('t1', open);
    const old = h.bound.at(-1)!;
    h.tabs.userAction(old.ticket, 'close');
    old.gone();
    return { h, ends };
  }

  it('R8 M3: answers stopped, not that the tab did not start, when the clear failed after the call was aborted', async () => {
    const { h, ends } = await clearing();
    const reopening = h.call('t2', open);
    await vi.waitFor(() => expect(ends).toHaveLength(1));
    h.tabs.abort('call-2');
    ends[0]!(false);
    expect(await reopening).toMatchObject({ ok: false, code: 'stopped' });
  });

  it('R8 M3: answers stopped, not timeout, when the clear outlived the budget of an aborted call', async () => {
    vi.useFakeTimers();
    const { h, ends } = await clearing();
    const reopening = h.call('t2', open);
    await vi.advanceTimersByTimeAsync(0);
    expect(ends).toHaveLength(1);
    h.tabs.abort('call-2');
    await vi.advanceTimersByTimeAsync(limits.OP_BUDGET_MS.open);
    expect(await reopening).toMatchObject({ ok: false, code: 'stopped' });
  });
});

describe('R9 C-1: a ref is good only on the tab whose list it came from', () => {
  const at = 'https://example.com';
  const replaced: AgentTabAnswer = {
    reply: { ok: false, code: 'page-changed', reason: TAB_REPLACED_REASON, page: null, walk: null },
    admitted: false,
    tab: null,
  };

  it('R9 C-1: a click or type for a ref of a closed tab sends nothing to the same-origin tab that replaced it; a fresh snapshot works', async () => {
    const ops: string[] = [];
    const h = harness(async (op, control) => {
      ops.push(op.kind);
      return control.gate() === null ? okReply() : failed(control.gate()!);
    });
    expect(await h.call('run:r1', open)).toMatchObject({ ok: true });
    const listed = await h.answer('run:r1', snapshot);
    h.tabs.userAction(h.ticketOf()!, 'close');
    h.bound.at(-1)!.gone();
    // The last owner ends: MAIN forgets the closed tab's record, so the next tab is a new record.
    expect(await h.call('run:r1', { kind: 'end' })).toMatchObject({ ok: true });
    expect(await h.call('run:r2', open)).toMatchObject({ ok: true });
    expect(await h.call('run:r2', snapshot)).toMatchObject({ ok: true });
    ops.length = 0;
    const old = listed.tab ?? 1;
    const stale = [
      await h.answer('t-parent', { kind: 'click', ref: 1, origin: at, tab: old, seen: GO }),
      await h.answer('t-parent', { kind: 'type', ref: 1, text: 'x', press: 'Enter', origin: at, tab: old, seen: GO }),
    ];
    expect(ops).toEqual([]);
    expect(stale).toEqual([replaced, replaced]);
    const fresh = await h.answer('t-parent', snapshot);
    expect(fresh.tab).not.toBe(old);
    expect(await h.call('t-parent', { kind: 'click', ref: 1, origin: at, tab: fresh.tab!, seen: GO })).toMatchObject({
      ok: true,
    });
    expect(ops).toEqual(['snapshot', 'click']);
  });

  it('R18 H-1 dispatch: a press granted on a closed tab sends no key to the same-origin tab that replaced it; one granted on the new tab goes', async () => {
    const ops: string[] = [];
    const h = harness(async (op, control) => {
      ops.push(op.kind);
      return control.gate() === null ? okReply() : failed(control.gate()!);
    });
    const first = await h.answer('run:r1', open);
    h.tabs.userAction(h.ticketOf()!, 'close');
    h.bound.at(-1)!.gone();
    expect(await h.call('run:r1', { kind: 'end' })).toMatchObject({ ok: true });
    const reopened = await h.answer('run:r2', open);
    expect(reopened.tab).not.toBe(first.tab);
    ops.length = 0;
    const press = { kind: 'press', key: 'Enter', origin: at } as const;
    expect(await h.answer('t-parent', { ...press, tab: first.tab! })).toEqual(replaced);
    expect(ops).toEqual([]);
    expect(await h.call('t-parent', { ...press, tab: reopened.tab! })).toMatchObject({ ok: true });
    expect(ops).toEqual(['press']);
  });

  it('R9 C-1: each tab gets a number never used before, in a kept record too, and each answer that ran names it', async () => {
    const h = harness();
    expect(await h.answer('t1', open)).toMatchObject({ reply: { ok: true }, tab: 1 });
    expect(await h.answer('t1', snapshot)).toMatchObject({ reply: { ok: true }, tab: 1 });
    h.tabs.userAction(h.ticketOf()!, 'close');
    h.bound.at(-1)!.gone();
    // t1 stays a stopped owner, so the record stays; its next tab is still a new one.
    expect(await h.answer('t1', snapshot)).toMatchObject({ reply: { code: 'stopped' }, tab: null });
    expect(await h.answer('t2', open)).toMatchObject({ reply: { ok: true }, tab: 2 });
    expect(h.bound.map((bound) => bound.tab)).toEqual([1, 2]);
    expect(await h.answer('t2', { kind: 'click', ref: 1, origin: at, tab: 1, seen: GO })).toEqual({
      ...replaced,
      admitted: true,
    });
    expect(await h.answer('t2', { kind: 'click', ref: 1, origin: at, tab: 2, seen: GO })).toMatchObject({ tab: 2 });
  });

  it('R9 C-1 sweep: a ref of a closed tab whose record MAIN forgot names no control of the new tab, though the act names the new tab', async () => {
    // As the page agent: a list numbers its controls from the tab's next ref; a click finds only a ref of its page.
    const starts: number[] = [];
    let minted = new Set<number>();
    const clicked: number[] = [];
    const h = harness(async (op, control) => {
      if (op.kind === 'open') minted = new Set();
      if (op.kind === 'open' || op.kind === 'snapshot') {
        starts.push(control.next);
        for (let i = 0; i < 3; i++) minted.add(control.next + i);
        control.next += 3;
      }
      if (op.kind === 'click') {
        if (!minted.has(op.ref)) return { ok: false, code: 'stale-ref', reason: null, page: null, walk: null };
        clicked.push(op.ref);
      }
      return okReply();
    });
    expect(await h.call('run:r1', open)).toMatchObject({ ok: true });
    expect(await h.call('run:r1', snapshot)).toMatchObject({ ok: true });
    h.tabs.userAction(h.ticketOf()!, 'close');
    h.bound.at(-1)!.gone();
    expect(await h.call('run:r1', { kind: 'end' })).toMatchObject({ ok: true });
    const reopened = await h.answer('run:r2', open);
    // A Bypass grant names the tab the host knows now: the new one.
    const act = await h.answer('run:r2', { kind: 'click', ref: 1, origin: at, tab: reopened.tab!, seen: GO });
    expect(act.reply).toMatchObject({ ok: false, code: 'stale-ref' });
    expect(clicked).toEqual([]);
    expect(starts).toEqual([1, 4, 7]);
  });
});

describe("R12 C-1: a pause's release never erases a browser-bar Stop", () => {
  it('R12 C-1: Stop names the owners it stopped, each owner the tab held at that moment', async () => {
    const h = harness();
    await h.call('run:r1', open);
    await h.call('t1', snapshot);
    h.tabs.userAction(h.ticketOf()!, 'stop');
    expect(h.events.at(-1)).toEqual({ conv: 'c1', kind: 'stop', gen: 1, owners: ['run:r1', 't1'] });
  });

  it('R12 C-1: a release that crossed the Stop keeps the stop: the resumed owner answers stopped until its real end', async () => {
    const h = harness();
    await h.call('run:r1', open);
    h.tabs.userAction(h.ticketOf()!, 'stop');
    // The run paused: the host let it go after MAIN stopped it.
    expect(await h.call('run:r1', { kind: 'release' })).toMatchObject({ ok: true });
    // Resumed, under a grant minted after the Stop.
    expect(await h.answer('run:r1', snapshot)).toMatchObject({
      reply: { ok: false, code: 'stopped' },
      admitted: false,
    });
    expect(await h.call('run:r1', { kind: 'end' })).toMatchObject({ ok: true });
    expect(await h.answer('run:r1', snapshot)).toMatchObject({ reply: { ok: true }, admitted: true });
  });

  it("R12 C-1 sweep: a closed tab's record keeps the stop of an owner that waits, so its resumed open opens no tab until its end", async () => {
    for (const barStop of [true, false]) {
      const h = harness();
      await h.call('run:r1', open);
      if (barStop) h.tabs.userAction(h.ticketOf()!, 'stop');
      h.tabs.userAction(h.ticketOf()!, 'close');
      h.bound.at(-1)!.gone();
      expect(await h.call('run:r1', { kind: 'release' })).toMatchObject({ ok: true });
      const opens = h.sent.filter((m) => m.type === 'open').length;
      expect(await h.call('run:r1', open), String(barStop)).toMatchObject({ ok: false, code: 'stopped' });
      expect(h.sent.filter((m) => m.type === 'open')).toHaveLength(opens);
      expect(await h.call('run:r1', { kind: 'end' })).toMatchObject({ ok: true });
      expect(await h.call('run:r1', open)).toMatchObject({ ok: true });
    }
  });

  it('R12 C-1 sweep: the close names the owners it stopped, as a Stop does', async () => {
    const h = harness();
    await h.call('run:r1', open);
    await h.call('t1', snapshot);
    h.tabs.userAction(h.ticketOf()!, 'close');
    expect(h.events.at(-1)).toEqual({ conv: 'c1', kind: 'closed', gen: 1, owners: ['run:r1', 't1'] });
  });
});

/** A real driver over the real page agent on a happy-dom page with `html`; every element measures as in view. */
function livePage(html: string, hit: () => Element | null = () => null) {
  const win = new Window({ url: 'https://example.com/' });
  win.document.body.innerHTML = html;
  const measure: Partial<Measure> = {
    box: (el) => (el.hasAttribute('data-gone') ? null : { left: 10, top: 10, width: 100, height: 20 }),
    view: () => ({ w: 1000, h: 800, x: 0, y: 0 }),
    shown: (el) => !el.hasAttribute('data-gone'),
    cursor: () => 'auto',
    at: () => hit(),
    reveal: () => undefined,
    scrolls: () => false,
  };
  let agent: PageAgent | null = null;
  const sent: string[] = [];
  const send = async (method: string, params: Record<string, unknown> = {}): Promise<unknown> => {
    sent.push(method);
    if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
    if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
    if (method === 'Page.getLayoutMetrics') {
      const view = { pageX: 0, pageY: 0, clientWidth: 1000, clientHeight: 800 };
      return { cssLayoutViewport: view, cssVisualViewport: view };
    }
    // Chromium's own hit test finds what the page agent's does.
    if (method === 'DOM.getNodeForLocation') return { backendNodeId: 1, frameId: 'main' };
    if (method === 'DOM.resolveNode') return { object: { type: 'object', objectId: 'hit-1' } };
    if (method === 'Runtime.callFunctionOn') {
      const args = (params.arguments as Array<{ value: unknown }>).map((a) => a.value);
      // oxlint-disable-next-line no-implied-eval -- runs MAIN's function on the page agent, as the isolated world does.
      const fn = new Function('__mlx', `return (${String(params.functionDeclaration)});`)(agent) as (
        ...a: unknown[]
      ) => unknown;
      return { result: { value: fn.apply(hit(), args) } };
    }
    if (method !== 'Runtime.evaluate') return {};
    const expression = String(params.expression);
    if (expression.includes('globalThis.__mlx =')) {
      agent = pageAgent(win as unknown as globalThis.Window & typeof globalThis, PAGE_CAPS, measure);
      return { result: { value: agent.doc } };
    }
    if (expression.startsWith('__mlx.quiet(')) return { result: { value: true } };
    // oxlint-disable-next-line no-implied-eval -- runs MAIN's expression on the page agent, as the isolated world does.
    const ran = new Function('__mlx', `return ${expression};`)(agent) as unknown;
    return { result: { value: ran } };
  };
  const driver = createDriver({
    cdp: { send, sendNow: send, ready: async () => undefined },
    page: fakePage({ url: () => win.location.href, title: () => win.document.title }),
    mode: () => 'chat',
    dark: () => false,
  });
  const q = (selector: string): HTMLElement => win.document.querySelector(selector) as unknown as HTMLElement;
  return { win, driver, q, sent };
}

describe('R12 P-2: a type revalidates its field right before it writes', () => {
  it('R12 P-2: a listed field whose form became inert gets no text, and the type answers not-clickable hidden with a list', async () => {
    const { driver, q } = livePage('<form id="step"><input id="f" aria-label="Name"></form>');
    const control = fakeControl();
    const listed = await driver.run(snapshot, control);
    const field = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Name');
    if (field === undefined || field.t !== 'c') throw new Error('no field');
    const seen: string[] = [];
    q('#f').addEventListener('input', () => seen.push('input'));
    q('#step').setAttribute('inert', '');
    const reply = await driver.run(
      {
        kind: 'type',
        ref: field.ref,
        text: 'Ada',
        press: 'Enter',
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(field),
      },
      fakeControl({ next: control.next }),
    );
    expect(reply).toMatchObject({ ok: false, code: 'not-clickable', reason: 'hidden' });
    expect(reply.walk).not.toBeNull();
    expect(readAgentTabReply(reply)).toEqual(reply);
    expect((q('#f') as HTMLInputElement).value).toBe('');
    expect(seen).toEqual([]);
  });
});

describe('M-1: a pick or a type keeps to the aria-modal dialog the list keeps to', () => {
  const DIALOG =
    '<div role="dialog" aria-modal="true" aria-label="Confirm address"><button>OK</button><select id="in" aria-label="Country"><option>NZ</option><option>AU</option></select></div>';

  /**
   * A checkout whose shipping list and name field the model was shown, then an aria-modal dialog with no `inert` opened:
   * in the page's own DOM, or (`shadow`) as a web component draws it, in its open shadow root around the slotted parts.
   */
  async function checkout(shadow = false) {
    const page = livePage(
      '<select id="s" aria-label="Shipping"><option>Standard</option><option>Express</option></select><input id="f" aria-label="Name">',
    );
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const item = (name: string) => {
      const found = listed.walk?.items.find((i) => i.t === 'c' && i.name === name);
      if (found === undefined || found.t !== 'c') throw new Error(`${name} is not listed`);
      return found;
    };
    const events: string[] = [];
    for (const type of ['focus', 'input', 'change']) {
      page.q('#s').addEventListener(type, () => events.push(`s:${type}`));
      page.q('#f').addEventListener(type, () => events.push(`f:${type}`));
    }
    if (shadow) {
      page
        .q('body')
        .insertAdjacentHTML(
          'beforeend',
          '<x-dialog id="host"><select id="in" aria-label="Country"><option>NZ</option><option>AU</option></select></x-dialog>',
        );
      const root = page.q('#host').attachShadow({ mode: 'open' });
      root.innerHTML =
        '<div part="panel" role="dialog" aria-modal="true" aria-label="Confirm address"><button>OK</button><input id="code" aria-label="Code"><slot></slot></div>';
      // As Chromium has it; happy-dom has no `assignedSlot`.
      Object.defineProperty(page.q('#in'), 'assignedSlot', { value: root.querySelector('slot') });
    } else {
      page.q('body').insertAdjacentHTML('beforeend', DIALOG);
    }
    return { ...page, next: control.next, select: item('Shipping'), field: item('Name'), events };
  }

  const typeOp = (item: { ref: number; role: string; name: string }, text: string): AgentTabOp => ({
    kind: 'type',
    ref: item.ref,
    text,
    press: null,
    origin: 'https://example.com',
    tab: 1,
    seen: seenOf(item),
  });

  it('M-1: a pick of a select behind an aria-modal dialog that opened after the list sends no input or change, and answers page-changed with the dialog listed', async () => {
    const page = await checkout();
    const reply = await page.driver.run(typeOp(page.select, 'Express'), fakeControl({ next: page.next }));
    expect(reply).toMatchObject({ ok: false, code: 'page-changed', reason: null, walk: { modal: 'Confirm address' } });
    expect(reply.walk?.items).toContainEqual(expect.objectContaining({ role: 'button', name: 'OK' }));
    expect(readAgentTabReply(reply)).toEqual(reply);
    expect([(page.q('#s') as HTMLSelectElement).value, page.events]).toEqual(['Standard', []]);
  });

  it('M-1: a type into a field behind an aria-modal dialog that opened after the list gets no focus and no text, and answers page-changed with the dialog listed', async () => {
    const page = await checkout();
    const reply = await page.driver.run(typeOp(page.field, 'Ada'), fakeControl({ next: page.next }));
    expect(reply).toMatchObject({ ok: false, code: 'page-changed', reason: null, walk: { modal: 'Confirm address' } });
    expect([(page.q('#f') as HTMLInputElement).value, page.events]).toEqual(['', []]);
  });

  it('M-1: a select inside the open aria-modal dialog still picks', async () => {
    const page = await checkout();
    const control = fakeControl({ next: page.next });
    const listed = await page.driver.run(snapshot, control);
    const country = listed.walk?.items.find((i) => i.t === 'c' && i.name === 'Country');
    if (country === undefined || country.t !== 'c') throw new Error('Country is not listed');
    const reply = await page.driver.run(typeOp(country, 'AU'), fakeControl({ next: control.next }));
    expect(reply).toMatchObject({ ok: true, page: { picked: 'AU' } });
    expect((page.q('#in') as HTMLSelectElement).value).toBe('AU');
  });

  it('S-1: a pick or a type behind an aria-modal dialog a web component opened in its open shadow root after the list sends no event, and answers page-changed with only the dialog listed', async () => {
    for (const [name, text] of [
      ['Shipping', 'Express'],
      ['Name', 'Ada'],
    ] as const) {
      const page = await checkout(true);
      const reply = await page.driver.run(
        typeOp(name === 'Name' ? page.field : page.select, text),
        fakeControl({ next: page.next }),
      );
      expect(reply).toMatchObject({
        ok: false,
        code: 'page-changed',
        reason: null,
        walk: { modal: 'Confirm address' },
      });
      const listed = reply.walk?.items.flatMap((i) => (i.t === 'c' ? [i.name] : [])).sort();
      expect(listed).toEqual(['Code', 'Country', 'OK']);
      expect(readAgentTabReply(reply)).toEqual(reply);
      expect([
        (page.q('#s') as HTMLSelectElement).value,
        (page.q('#f') as HTMLInputElement).value,
        page.events,
      ]).toEqual(['Standard', '', []]);
    }
  });

  it('S-1: a select slotted into, and a field inside, an aria-modal dialog in an open shadow root still pick and type', async () => {
    const page = await checkout(true);
    const control = fakeControl({ next: page.next });
    const listed = await page.driver.run(snapshot, control);
    const item = (name: string) => {
      const found = listed.walk?.items.find((i) => i.t === 'c' && i.name === name);
      if (found === undefined || found.t !== 'c') throw new Error(`${name} is not listed`);
      return found;
    };
    const picked = await page.driver.run(typeOp(item('Country'), 'AU'), fakeControl({ next: control.next }));
    expect(picked).toMatchObject({ ok: true, page: { picked: 'AU' } });
    expect((page.q('#in') as HTMLSelectElement).value).toBe('AU');
    const typed = await page.driver.run(typeOp(item('Code'), '42'), fakeControl({ next: control.next }));
    expect(typed).toMatchObject({ ok: true });
    const code = page.q('#host').shadowRoot!.querySelector('#code') as HTMLInputElement;
    expect(code.value).toBe('42');
  });
});

describe('K-4: a pick or a type keeps to a confirmation nested in its aria-modal dialog', () => {
  /**
   * A checkout dialog whose shipping list and name field the model was shown, then a confirmation opened inside it:
   * the hit test at either dialog's middle lands in the confirmation.
   */
  async function nested() {
    let hit: Element | null = null;
    const page = livePage(
      '<div id="checkout" role="dialog" aria-modal="true" aria-label="Checkout"><select id="s" aria-label="Shipping"><option>Standard</option><option>Express</option></select><input id="f" aria-label="Name"></div>',
      () => hit,
    );
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const item = (name: string) => {
      const found = listed.walk?.items.find((i) => i.t === 'c' && i.name === name);
      if (found === undefined || found.t !== 'c') throw new Error(`${name} is not listed`);
      return found;
    };
    const events: string[] = [];
    for (const type of ['focus', 'input', 'change']) {
      page.q('#s').addEventListener(type, () => events.push(`s:${type}`));
      page.q('#f').addEventListener(type, () => events.push(`f:${type}`));
    }
    page
      .q('#checkout')
      .insertAdjacentHTML(
        'beforeend',
        '<div role="dialog" aria-modal="true" aria-label="Confirm order"><button id="ok">Place order</button><select id="tip" aria-label="Tip"><option>None</option><option>10%</option></select></div>',
      );
    hit = page.q('#ok') as unknown as Element;
    return { ...page, next: control.next, select: item('Shipping'), field: item('Name'), events };
  }

  const typeOp = (item: { ref: number; role: string; name: string }, text: string): AgentTabOp => ({
    kind: 'type',
    ref: item.ref,
    text,
    press: null,
    origin: 'https://example.com',
    tab: 1,
    seen: seenOf(item),
  });

  it('K-4: a pick or a type of a field of the dialog under a nested confirmation changes no value, sends no event, and answers page-changed with the confirmation listed', async () => {
    for (const [name, text] of [
      ['Shipping', 'Express'],
      ['Name', 'Ada'],
    ] as const) {
      const page = await nested();
      const reply = await page.driver.run(
        typeOp(name === 'Name' ? page.field : page.select, text),
        fakeControl({ next: page.next }),
      );
      expect(reply, name).toMatchObject({
        ok: false,
        code: 'page-changed',
        reason: null,
        walk: { modal: 'Confirm order' },
      });
      const listed = reply.walk?.items.flatMap((i) => (i.t === 'c' ? [i.name] : []));
      expect(listed).toEqual(['Place order', 'Tip']);
      expect(readAgentTabReply(reply)).toEqual(reply);
      expect([
        (page.q('#s') as HTMLSelectElement).value,
        (page.q('#f') as HTMLInputElement).value,
        page.events,
      ]).toEqual(['Standard', '', []]);
    }
  });

  it("K-4: the nested confirmation's own select still picks", async () => {
    const page = await nested();
    const control = fakeControl({ next: page.next });
    const listed = await page.driver.run(snapshot, control);
    const tip = listed.walk?.items.find((i) => i.t === 'c' && i.name === 'Tip');
    if (tip === undefined || tip.t !== 'c') throw new Error('Tip is not listed');
    const reply = await page.driver.run(typeOp(tip, '10%'), fakeControl({ next: control.next }));
    expect(reply).toMatchObject({ ok: true, page: { picked: '10%' } });
    expect((page.q('#tip') as HTMLSelectElement).value).toBe('10%');
  });
});

describe('X-1: a pick or a type keeps to an aria-modal confirmation nested in a modal dialog', () => {
  /**
   * A checkout opened with showModal() whose shipping list and name field the model was shown, then an aria-modal
   * confirmation opened inside it: the hit test at the checkout's middle lands in the confirmation.
   */
  async function nestedInNative() {
    let hit: Element | null = null;
    const page = livePage(
      '<button>Page</button><dialog id="checkout" open aria-label="Checkout"><select id="s" aria-label="Shipping"><option>Standard</option><option>Express</option></select><input id="f" aria-label="Name"></dialog>',
      () => hit,
    );
    Object.defineProperty(page.q('#checkout'), 'matches', { value: (selector: string) => selector === ':modal' });
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const item = (name: string) => {
      const found = listed.walk?.items.find((i) => i.t === 'c' && i.name === name);
      if (found === undefined || found.t !== 'c') throw new Error(`${name} is not listed`);
      return found;
    };
    const events: string[] = [];
    for (const type of ['focus', 'input', 'change']) {
      page.q('#s').addEventListener(type, () => events.push(`s:${type}`));
      page.q('#f').addEventListener(type, () => events.push(`f:${type}`));
    }
    page
      .q('#checkout')
      .insertAdjacentHTML(
        'beforeend',
        '<div role="alertdialog" aria-modal="true" aria-label="Confirm order"><button id="ok">Place order</button><select id="tip" aria-label="Tip"><option>None</option><option>10%</option></select></div>',
      );
    hit = page.q('#ok') as unknown as Element;
    return { ...page, next: control.next, select: item('Shipping'), field: item('Name'), events };
  }

  const typeOp = (item: { ref: number; role: string; name: string }, text: string): AgentTabOp => ({
    kind: 'type',
    ref: item.ref,
    text,
    press: null,
    origin: 'https://example.com',
    tab: 1,
    seen: seenOf(item),
  });

  it('X-1: a pick or a type of a field of the modal dialog under a nested aria-modal confirmation changes no value, sends no event, and answers page-changed with the confirmation listed', async () => {
    for (const [name, text] of [
      ['Shipping', 'Express'],
      ['Name', 'Ada'],
    ] as const) {
      const page = await nestedInNative();
      const reply = await page.driver.run(
        typeOp(name === 'Name' ? page.field : page.select, text),
        fakeControl({ next: page.next }),
      );
      expect(reply, name).toMatchObject({
        ok: false,
        code: 'page-changed',
        reason: null,
        walk: { modal: 'Confirm order' },
      });
      const listed = reply.walk?.items.flatMap((i) => (i.t === 'c' ? [i.name] : []));
      expect(listed).toEqual(['Place order', 'Tip']);
      expect(readAgentTabReply(reply)).toEqual(reply);
      expect([
        (page.q('#s') as HTMLSelectElement).value,
        (page.q('#f') as HTMLInputElement).value,
        page.events,
      ]).toEqual(['Standard', '', []]);
    }
  });

  it("X-1: the nested aria-modal confirmation's own select still picks", async () => {
    const page = await nestedInNative();
    const control = fakeControl({ next: page.next });
    const listed = await page.driver.run(snapshot, control);
    const tip = listed.walk?.items.find((i) => i.t === 'c' && i.name === 'Tip');
    if (tip === undefined || tip.t !== 'c') throw new Error('Tip is not listed');
    const reply = await page.driver.run(typeOp(tip, '10%'), fakeControl({ next: control.next }));
    expect(reply).toMatchObject({ ok: true, page: { picked: '10%' } });
    expect((page.q('#tip') as HTMLSelectElement).value).toBe('10%');
  });
});

describe('R14 P-1: a type into a modal dialog another one opened over is refused, naming what covers it', () => {
  it('R14 P-1: a field of the lower dialog gets no text, and the type answers not-clickable covered with a ref it can use', async () => {
    let hit: Element | null = null;
    const { driver, q, win } = livePage(
      '<button>Page</button><dialog id="a" open aria-label="First"><input id="f" aria-label="Name"></dialog>',
      () => hit,
    );
    const modal = (el: Element): void => {
      Object.defineProperty(el, 'matches', { value: (selector: string) => selector === ':modal' });
    };
    modal(q('#a'));
    const control = fakeControl();
    const listed = await driver.run(snapshot, control);
    const field = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Name');
    if (field === undefined || field.t !== 'c') throw new Error('no field');
    const seen: string[] = [];
    for (const type of ['focus', 'input', 'change']) q('#f').addEventListener(type, () => seen.push(type));
    const second = win.document.createElement('dialog');
    second.setAttribute('open', '');
    second.setAttribute('aria-label', 'Second');
    modal(second as unknown as Element);
    win.document.body.prepend(second);
    hit = second as unknown as Element;
    const after = fakeControl({ next: control.next });
    const reply = await driver.run(
      {
        kind: 'type',
        ref: field.ref,
        text: 'Ada',
        press: null,
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(field),
      },
      after,
    );
    expect(reply).toMatchObject({ ok: false, code: 'not-clickable' });
    const reason = reply.ok ? '' : (reply.reason ?? '');
    const by = Number(reason.slice('covered by [e'.length, reason.indexOf(']')));
    expect(reason).toBe(`covered by [e${by}] clickable "Second"`);
    expect(by).toBeLessThan(after.next);
    expect(readAgentTabReply(reply)).toEqual(reply);
    expect([(q('#f') as HTMLInputElement).value, seen]).toEqual(['', []]);
  });
});

describe('R12 P-3: every reply says the page crashed before the input, also one whose last check answered', () => {
  const isHitCheck = (method: string): boolean => method === 'Runtime.callFunctionOn';

  it('R12 P-3: a click whose last hit check answers after a crash and the reload says the page crashed, with no press', async () => {
    vi.useFakeTimers();
    const { cdp, hold, sent } = heldCdp();
    const release = hold(isHitCheck);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(CLICK, fakeControl({ next: 9 }));
    for (let i = 0; i < 100 && !sent.some((s) => isHitCheck(s.method)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(sent.some((s) => isHitCheck(s.method))).toBe(true);
    driver.crashed();
    driver.navigationStarted();
    driver.committed();
    driver.loadStopped();
    release();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(sent.some((s) => s.method === 'Input.dispatchMouseEvent' && s.params.type === 'mousePressed')).toBe(false);
    expect(await pending).toEqual({
      ok: false,
      code: 'load-failed',
      reason: 'the page crashed',
      page: null,
      walk: null,
    });
  });

  it('R12 P-3: a snapshot whose walk answers on the reloaded page after a crash says the page crashed', async () => {
    vi.useFakeTimers();
    const { cdp, hold, sent } = heldCdp();
    const isWalk = (method: string, params: Record<string, unknown>): boolean =>
      method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    await driver.run(snapshot, fakeControl());
    const release = hold(isWalk);
    const pending = driver.run(snapshot, fakeControl({ next: 9 }));
    for (let i = 0; i < 100 && sent.filter((s) => isWalk(s.method, s.params)).length < 2; i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    driver.crashed();
    driver.navigationStarted();
    driver.committed();
    driver.loadStopped();
    release();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toEqual({
      ok: false,
      code: 'load-failed',
      reason: 'the page crashed',
      page: null,
      walk: null,
    });
  });
});

describe("R12 P-4: MAIN's state message says how a step ended, never done for one it refused or could not confirm", () => {
  type Step = { acted: boolean; reply: AgentTabReply };
  const notClickable: AgentTabReply = {
    ok: false,
    code: 'not-clickable',
    reason: 'covered by [e9] dialog "Sale"',
    page: null,
    walk: null,
  };
  const timeout: AgentTabReply = { ok: false, code: 'timeout', reason: null, page: null, walk: null };

  /** The final state message of one click on "Pay" whose driver answers `step`, after the tab opened. */
  async function lastState(step: Step) {
    const h = harness(async (op, control) => {
      if (op.kind !== 'click') return okReply();
      control.action('click', 'Pay');
      if (step.acted) control.acted();
      return step.reply;
    });
    await h.call('t1', open);
    const mark = h.sent.length;
    await h.call('t1', { kind: 'click', ref: 3, origin: 'https://example.com', tab: h.bound.at(-1)!.tab, seen: GO });
    await vi.waitFor(() => expect(h.sent.at(-1)).toMatchObject({ type: 'state', busy: false }));
    const states = h.sent.slice(mark).filter((m) => m.type === 'state');
    return { states, last: states.at(-1)! };
  }

  it('R12 P-4: a click MAIN refused ends with outcome refused, and the running step said none', async () => {
    const { states, last } = await lastState({ acted: false, reply: notClickable });
    expect(last).toMatchObject({ busy: false, action: { verb: 'click', target: 'Pay' }, outcome: 'refused' });
    for (const state of states) if (state.type === 'state' && state.busy) expect(state.outcome).toBeNull();
  });

  it('R12 P-4: a click whose input went and was not acknowledged ends with outcome unconfirmed', async () => {
    expect((await lastState({ acted: true, reply: timeout })).last).toMatchObject({
      busy: false,
      outcome: 'unconfirmed',
    });
    const sentStopped: AgentTabReply = { ok: false, code: 'sent-taken-over', reason: null, page: null, walk: null };
    expect((await lastState({ acted: true, reply: sentStopped })).last).toMatchObject({ outcome: 'unconfirmed' });
  });

  it('R12 P-4: a click the Control Panel aborted after its input went ends with outcome unconfirmed, not refused', async () => {
    let finish!: () => void;
    const h = harness(async (op, control) => {
      if (op.kind !== 'click') return okReply();
      control.action('click', 'Pay');
      control.acted();
      await new Promise<void>((resolve) => (finish = resolve));
      return okReply();
    });
    await h.call('t1', open);
    const clicking = h.call('t1', {
      kind: 'click',
      ref: 3,
      origin: 'https://example.com',
      tab: h.bound.at(-1)!.tab,
      seen: GO,
    });
    await vi.waitFor(() =>
      expect(h.sent.at(-1)).toMatchObject({ type: 'state', busy: true, action: { verb: 'click' } }),
    );
    h.tabs.abort('call-2');
    finish();
    expect(await clicking).toMatchObject({ ok: false, code: 'sent-stopped', reason: null, walk: null });
    await vi.waitFor(() => expect(h.sent.at(-1)).toMatchObject({ type: 'state', busy: false, outcome: 'unconfirmed' }));
  });

  it('a click whose tab is closed after input went answers sent-stopped when the driver returns failed or timeout', async () => {
    for (const driverCode of ['failed', 'timeout'] as const) {
      let finish!: () => void;
      const h = harness(async (op, control) => {
        if (op.kind !== 'click') return okReply();
        control.action('click', 'Pay');
        control.acted();
        await new Promise<void>((resolve) => (finish = resolve));
        return { ok: false, code: driverCode, reason: null, page: null, walk: null };
      });
      await h.call('t1', open);
      const ticket = h.ticketOf()!;
      const clicking = h.call('t1', {
        kind: 'click',
        ref: 3,
        origin: 'https://example.com',
        tab: h.bound.at(-1)!.tab,
        seen: GO,
      });
      await vi.waitFor(() => expect(finish).toBeDefined());
      h.tabs.userAction(ticket, 'close');
      finish();
      expect(await clicking, driverCode).toMatchObject({ ok: false, code: 'sent-stopped', reason: null, walk: null });
    }
  });

  it("R12 P-4: an op that ends before it names a step leaves the last step's outcome as it was", async () => {
    const crashed: AgentTabReply = {
      ok: false,
      code: 'load-failed',
      reason: 'the page crashed',
      page: null,
      walk: null,
    };
    const h = harness(async (op, control) => {
      if (op.kind === 'snapshot') return crashed;
      if (op.kind === 'click') control.action('click', 'Pay');
      return okReply();
    });
    await h.call('t1', open);
    await h.call('t1', { kind: 'click', ref: 3, origin: 'https://example.com', tab: h.bound.at(-1)!.tab, seen: GO });
    expect(await h.call('t1', snapshot)).toMatchObject({ ok: false, code: 'load-failed' });
    await vi.waitFor(() => expect(h.sent.at(-1)).toMatchObject({ type: 'state', busy: false }));
    expect(h.sent.at(-1)).toMatchObject({ action: { verb: 'click', target: 'Pay' }, outcome: 'done' });
  });

  it('R12 P-4: only a confirmed click ends with outcome done; a timeout before any input is failed', async () => {
    expect((await lastState({ acted: true, reply: okReply() })).last).toMatchObject({ outcome: 'done' });
    expect((await lastState({ acted: false, reply: timeout })).last).toMatchObject({ outcome: 'failed' });
  });
});

describe('R13 P-3: a click is done only once its press and its release were both acknowledged on its document', () => {
  const isPress = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchMouseEvent' && params.type === 'mousePressed';
  const isRelease = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchMouseEvent' && params.type === 'mouseReleased';

  async function pressSent(sent: Array<{ method: string; params: Record<string, unknown> }>): Promise<void> {
    for (let i = 0; i < 100 && !sent.some((s) => isPress(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(sent.some((s) => isPress(s.method, s.params))).toBe(true);
  }

  it('R13 P-3: a press acknowledged after a new document committed answers sent, not clicked, and sends no release', async () => {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp();
    const ack = hold(isPress);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(CLICK, fakeControl({ next: 9 }));
    await pressSent(sent);
    driver.navigationStarted();
    driver.committed();
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(sent.some((s) => isRelease(s.method, s.params))).toBe(false);
  });

  it('R13 P-3: a release acknowledged after a new document committed answers sent, not clicked', async () => {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp();
    const ack = hold(isRelease);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(CLICK, fakeControl({ next: 9 }));
    for (let i = 0; i < 100 && !sent.some((s) => isRelease(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    driver.navigationStarted();
    driver.committed();
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
  });

  it('R13 P-3: the agent bar says the click may have gone, not that it clicked, when its release never went', async () => {
    const tab = await slowTab();
    const ack = tab.held.hold(isPress);
    tab.start(CLICK);
    await pressSent(tab.held.sent);
    tab.driver.navigationStarted();
    tab.driver.committed();
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(tab.h.sent.filter((m) => m.type === 'state').at(-1)).toMatchObject({
      busy: false,
      outcome: 'unconfirmed',
    });
  });
});

describe('R14 P-2: a click in a frame is done only once its press and release were acknowledged on that frame document', () => {
  const isPress = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchMouseEvent' && params.type === 'mousePressed';
  const isRelease = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchMouseEvent' && params.type === 'mouseReleased';
  const changes: Array<[string, (driver: ReturnType<typeof createDriver>) => void]> = [
    [
      'commits a new document',
      (driver) => driver.message('Page.frameNavigated', { frame: { id: 'child', parentId: 'main', loaderId: 'L2' } }),
    ],
    ['goes to another site', (driver) => driver.message('Page.frameDetached', { frameId: 'child', reason: 'swap' })],
  ];

  /** Clicks with the `nth` command `held` takes held, and changes the frame before its answer goes. */
  async function clickWhile(
    held: (method: string, params: Record<string, unknown>) => boolean,
    change: (driver: ReturnType<typeof createDriver>) => void,
    nth = 1,
  ) {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp({ hitFrame: 'child' });
    const count = (): number => sent.filter((s) => held(s.method, s.params)).length;
    const ack = hold((method, params) => held(method, params) && count() === nth);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(CLICK, fakeControl({ next: 9 }));
    for (let i = 0; i < 100 && count() < nth; i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(count()).toBe(nth);
    change(driver);
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    return { reply: await pending, sent };
  }

  for (const [name, change] of changes) {
    it(`R14 P-2: a press in a same-origin frame that ${name} before its ack answers sent, not clicked, and sends no release`, async () => {
      const { reply, sent } = await clickWhile(isPress, change);
      expect(reply).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
      expect(sent.some((s) => isRelease(s.method, s.params))).toBe(false);
    });

    it(`R14 P-2: a release in a same-origin frame that ${name} before its ack answers sent, not clicked`, async () => {
      const { reply } = await clickWhile(isRelease, change);
      expect(reply).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    });

    it(`R14 P-2: a frame that ${name} during the hover's hit check gets no move and no press, and nothing was done`, async () => {
      const isHit = (method: string): boolean => method === 'DOM.getNodeForLocation';
      const { reply, sent } = await clickWhile(isHit, change, 2);
      expect(reply).toMatchObject({ ok: false, code: 'page-changed' });
      expect(sent.some((s) => s.method === 'Input.dispatchMouseEvent')).toBe(false);
    });

    it(`R25 T-2: a frame that ${name} during the last hit check before the press, after the hover went, gets no press, and nothing was done`, async () => {
      const isHit = (method: string): boolean => method === 'DOM.getNodeForLocation';
      const isMove = (method: string, params: Record<string, unknown>): boolean =>
        method === 'Input.dispatchMouseEvent' && params.type === 'mouseMoved';
      // The hover's check sends two hit tests, the press's two more: the press's second is the last before the press.
      const { reply, sent } = await clickWhile(isHit, change, 4);
      const hits = sent.flatMap((s, i) => (isHit(s.method) ? [i] : []));
      const moves = sent.flatMap((s, i) => (isMove(s.method, s.params) ? [i] : []));
      expect(hits).toHaveLength(4);
      expect(moves).toHaveLength(1);
      expect(moves[0]!).toBeGreaterThan(hits[1]!);
      expect(moves[0]!).toBeLessThan(hits[2]!);
      expect(reply).toMatchObject({ ok: false, code: 'page-changed' });
      expect(sent.some((s) => isPress(s.method, s.params))).toBe(false);
    });
  }

  it('R14 P-2: a commit of another frame leaves the click done', async () => {
    const { reply } = await clickWhile(isRelease, (driver) =>
      driver.message('Page.frameNavigated', { frame: { id: 'ad', parentId: 'main', loaderId: 'L3' } }),
    );
    expect(reply).toMatchObject({ ok: true });
  });
});

describe('R14 M1: a real key into a same-origin frame is done only on acks from that frame document', () => {
  const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
  const typeEnter: AgentTabOp = {
    kind: 'type',
    ref: 3,
    text: 'cats',
    press: 'Enter',
    origin: 'https://example.com',
    tab: 1,
    seen: SEARCH,
  };
  const isKey = (type: string) => (method: string, params: Record<string, unknown>) =>
    method === 'Input.dispatchKeyEvent' && params.type === type;
  const isStill = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && params.expression === '__mlx.keyStill()';

  /** Runs `op` with the focus in frame `child`; the frame commits while the `nth` command `held` takes waits. */
  async function frameMoves(
    op: AgentTabOp,
    held: (method: string, params: Record<string, unknown>) => boolean,
    frame = 'child',
  ) {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp({ keyFrame: 'child' });
    const ack = hold(held);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(op, fakeControl({ next: 9, focus: async () => 'f-1' }));
    for (let i = 0; i < 100 && !sent.some((s) => held(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(sent.some((s) => held(s.method, s.params))).toBe(true);
    driver.message('Page.frameNavigated', { frame: { id: frame, parentId: 'main', loaderId: 'L2' } });
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    const keys = sent.filter((s) => s.method === 'Input.dispatchKeyEvent').map((s) => s.params.type);
    return { reply: await pending, keys };
  }

  for (const type of ['keyDown', 'keyUp']) {
    it(`R14 M1: a press whose ${type} is acknowledged after the focused frame committed answers sent, not pressed`, async () => {
      const { reply } = await frameMoves(press, isKey(type));
      expect(reply).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    });

    it(`R14 M1: a type whose Enter ${type} is acknowledged after the focused frame committed leaves the key out`, async () => {
      const { reply } = await frameMoves(typeEnter, isKey(type));
      expect(reply).toMatchObject({ ok: true, page: { pressed: null } });
    });
  }

  it('R14 M1: a press whose focused frame commits right before the key down sends no key, and nothing was done', async () => {
    const { reply, keys } = await frameMoves(press, isStill);
    expect(reply).toMatchObject({ ok: false, code: 'page-changed' });
    expect(keys).toEqual([]);
  });

  it('R14 M1: a commit of another frame leaves the key pressed', async () => {
    const { reply, keys } = await frameMoves(press, isKey('keyUp'), 'ad');
    expect(reply).toMatchObject({ ok: true });
    expect(keys).toEqual(['keyDown', 'keyUp']);
  });
});

describe('R13 M1: a real key is done only once each of its events was acknowledged on its page', () => {
  const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
  const typeEnter: AgentTabOp = {
    kind: 'type',
    ref: 3,
    text: 'cats',
    press: 'Enter',
    origin: 'https://example.com',
    tab: 1,
    seen: SEARCH,
  };

  /** Runs `op` with real keys; the ack of its `type` key event comes after a new document committed. */
  async function ackAfterCommit(op: AgentTabOp, type: 'keyDown' | 'keyUp') {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp();
    const isKey = (method: string, params: Record<string, unknown>): boolean =>
      method === 'Input.dispatchKeyEvent' && params.type === type;
    const ack = hold(isKey);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(op, fakeControl({ next: 9, focus: async () => 'f-1' }));
    for (let i = 0; i < 100 && !sent.some((s) => isKey(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(sent.some((s) => isKey(s.method, s.params))).toBe(true);
    driver.navigationStarted();
    driver.committed();
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    return pending;
  }

  for (const type of ['keyDown', 'keyUp'] as const) {
    it(`R13 M1: a press whose ${type} is acknowledged after a new document committed answers sent, not pressed`, async () => {
      expect(await ackAfterCommit(press, type)).toMatchObject({
        ok: false,
        code: 'timeout',
        reason: SENT_TIMEOUT_REASON,
      });
    });

    it(`R13 M1: a type whose Enter ${type} is acknowledged after a new document committed leaves the key out`, async () => {
      expect(await ackAfterCommit(typeEnter, type)).toMatchObject({ ok: true, page: { pressed: null } });
    });
  }
});

describe('B-5: a real key whose key down starts a navigation sends its key up there, and is pressed', () => {
  const press: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
  const typeEnter: AgentTabOp = {
    kind: 'type',
    ref: 3,
    text: 'cats',
    press: 'Enter',
    origin: 'https://example.com',
    tab: 1,
    seen: SEARCH,
  };
  const isKeyDown = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchKeyEvent' && params.type === 'keyDown';

  /**
   * Runs `op` with real keys; a navigation starts, and does not commit, while the command `held` takes waits: the key
   * down's ack, or the focus check before the key up.
   */
  async function submits(op: AgentTabOp, held: 'ack' | 'check') {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp();
    const stills = (): number =>
      sent.filter((s) => s.method === 'Runtime.evaluate' && s.params.expression === '__mlx.keyStill()').length;
    const match =
      held === 'ack'
        ? isKeyDown
        : (method: string, params: Record<string, unknown>): boolean =>
            method === 'Runtime.evaluate' &&
            params.expression === '__mlx.keyStill()' &&
            sent.some((s) => isKeyDown(s.method, s.params)) &&
            stills() === 2;
    const ack = hold(match);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(op, fakeControl({ next: 9, focus: async () => 'f-1' }));
    for (let i = 0; i < 100 && !sent.some((s) => match(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(sent.some((s) => match(s.method, s.params))).toBe(true);
    driver.navigationStarted();
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    const keys = sent.filter((s) => s.method === 'Input.dispatchKeyEvent').map((s) => s.params.type);
    return { reply: await pending, keys };
  }

  for (const held of ['ack', 'check'] as const) {
    it(`B-5: a press of Enter whose key down starts a form submit (seen at the ${held}) sends its key up, and answers pressed with the list after it`, async () => {
      const { reply, keys } = await submits(press, held);
      expect(keys).toEqual(['keyDown', 'keyUp']);
      expect(reply).toMatchObject({ ok: true, walk: { items: expect.any(Array) } });
    });

    it(`B-5: a type whose Enter key down starts a form submit (seen at the ${held}) sends its key up, and names the key pressed`, async () => {
      const { reply, keys } = await submits(typeEnter, held);
      expect(keys).toEqual(['keyDown', 'keyUp']);
      expect(reply).toMatchObject({ ok: true, page: { pressed: 'Enter' }, walk: { items: expect.any(Array) } });
    });
  }
});

describe('R15 P-1: an open is done only on the document it asked for', () => {
  const toB: AgentTabOp = { kind: 'open', url: 'https://example.com/b' };
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');

  it('R15 P-1: an open of B that has not committed when its load wait ends answers sent timeout, with no list of A, and the bar does not say opened', async () => {
    const tab = await slowTab();
    const walks = (): number => tab.held.sent.filter((s) => isWalk(s.method, s.params)).length;
    const before = walks();
    tab.start(toB);
    await vi.advanceTimersByTimeAsync(500);
    tab.driver.navigationStarted();
    await vi.advanceTimersByTimeAsync(limits.LOAD_WAIT_MS);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON, walk: null });
    expect(walks()).toBe(before);
    await vi.advanceTimersByTimeAsync(0);
    expect(tab.h.sent.filter((m) => m.type === 'state').at(-1)).toMatchObject({
      action: { verb: 'open' },
      busy: false,
      outcome: 'unconfirmed',
    });
  });

  it('R15 P-1: an open of B that committed and still loads when its load wait ends lists B, loading', async () => {
    const tab = await slowTab();
    tab.start(toB);
    await vi.advanceTimersByTimeAsync(500);
    tab.driver.navigationStarted();
    tab.driver.committed();
    await vi.advanceTimersByTimeAsync(limits.LOAD_WAIT_MS);
    expect(tab.reply()).toMatchObject({ ok: true, page: { loading: true }, walk: { doc: 'doc-2' } });
  });
});

describe('R15 P-2: a call that waited for its tab past its budget sends nothing to the page', () => {
  const toB: AgentTabOp = { kind: 'open', url: 'https://example.com/b' };
  const NOT_SENT: AgentTabReply = { ok: false, code: 'timeout', reason: null, page: null, walk: null };

  /** A tab whose second open runs until `finish`, or for `ms`; `ran` lists the ops its driver got. */
  async function busyTab(ms: number | null = null) {
    vi.useFakeTimers();
    let finish!: () => void;
    const ran: string[] = [];
    const h = harness(async (op, control) => {
      ran.push(op.kind);
      if (op.kind === 'open' && ran.length > 1) {
        control.acted();
        await new Promise<void>((resolve) => {
          finish = resolve;
          if (ms !== null) setTimeout(resolve, ms);
        });
      }
      return okReply();
    });
    const opening = h.call('t1', open);
    await vi.advanceTimersByTimeAsync(0);
    expect(await opening).toMatchObject({ ok: true });
    const navigating = h.call('t1', toB);
    let look: AgentTabReply | null = null;
    void h.call('t1', snapshot).then((reply) => {
      look = reply;
    });
    await vi.advanceTimersByTimeAsync(0);
    return { h, ran, navigating, finish: () => finish(), look: () => look };
  }

  it('R15 P-2: a look queued behind a navigation that outlasts its budget answers at its deadline that nothing was sent, never runs, and holds up no later call', async () => {
    const tab = await busyTab();
    await vi.advanceTimersByTimeAsync(limits.OP_BUDGET_MS.look);
    expect(tab.look()).toEqual(NOT_SENT);
    await vi.advanceTimersByTimeAsync(2_000);
    let next: AgentTabReply | null = null;
    void tab.h.call('t1', snapshot).then((reply) => {
      next = reply;
    });
    tab.finish();
    await vi.advanceTimersByTimeAsync(0);
    expect(await tab.navigating).toMatchObject({ ok: true });
    expect(next).toMatchObject({ ok: true });
    expect(tab.ran).toEqual(['open', 'open', 'snapshot']);
  });

  it('R15 P-2: a look that gets the tab right at its deadline answers that nothing was sent and never runs', async () => {
    const tab = await busyTab(limits.OP_BUDGET_MS.look);
    await vi.advanceTimersByTimeAsync(limits.OP_BUDGET_MS.look);
    expect(await tab.navigating).toMatchObject({ ok: true });
    expect(tab.look()).toEqual(NOT_SENT);
    expect(tab.ran).toEqual(['open', 'open']);
  });
});

describe('R15 P-4: a blocked address goes to Peek for display and, only when whole, as the address to open', () => {
  const long = `http://10.0.0.1/?q=${'x'.repeat(limits.NOTICE_URL_MAX_CHARS)}`;

  it('R15 P-4: a blocked address over 2,048 characters is shortened for display and has no address to open; a short one opens exactly', async () => {
    const h = harness();
    await h.call('t1', open);
    const bound = h.bound.at(-1)!;
    bound.blocked(long, 'not-https');
    expect(h.sent.at(-1)).toEqual({
      type: 'notice',
      ticket: bound.ticket,
      notice: 'blocked',
      url: `${long.slice(0, limits.NOTICE_URL_MAX_CHARS - 1)}…`,
      exact: null,
    });
    bound.blocked('http://10.0.0.1/a?b=c', 'not-https');
    expect(h.sent.at(-1)).toMatchObject({ url: 'http://10.0.0.1/a?b=c', exact: 'http://10.0.0.1/a?b=c' });
    expect(await h.call('t1', { kind: 'open', url: long })).toMatchObject({ ok: false, code: 'blocked' });
    expect(h.sent.findLast((m) => m.type === 'notice')).toMatchObject({ notice: 'blocked', exact: null });
    expect(h.sent.filter((m) => m.type === 'notice')).toHaveLength(3);
  });
});

describe('R15 M2: an open or a back is done only on the document it went to', () => {
  const isWalk = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Runtime.evaluate' && String(params.expression).startsWith('__mlx.walk(');
  const aborted = (): Error => Object.assign(new Error('ERR_ABORTED (-3)'), { code: 'ERR_ABORTED' });

  /** A real driver on a page whose `load` and `goBack` do what `on` says, with the world made first. */
  async function drive(on: { load?: (driver: Driver) => Promise<void>; goBack?: (driver: Driver) => void }) {
    vi.useFakeTimers();
    const held = heldCdp();
    let loading = false;
    const driver: Driver = createDriver({
      cdp: held.cdp,
      page: fakePage({
        loading: () => loading,
        load: () => on.load!(driver),
        canGoBack: () => true,
        backUrl: () => 'https://example.com/a',
        goBack: () => {
          loading = true;
          on.goBack!(driver);
        },
      }),
      mode: () => 'chat',
      dark: () => false,
    });
    const first = driver.run(snapshot, fakeControl({ next: 9 }));
    await vi.advanceTimersByTimeAsync(0);
    expect(await first).toMatchObject({ ok: true });
    const walks = (): number => held.sent.filter((s) => isWalk(s.method, s.params)).length;
    const run = async (op: AgentTabOp): Promise<{ reply: AgentTabReply; walked: boolean }> => {
      const before = walks();
      const pending = driver.run(op, fakeControl({ next: 9, deadline: Date.now() + limits.OP_BUDGET_MS.act }));
      await vi.advanceTimersByTimeAsync(limits.OP_BUDGET_MS.act);
      return { reply: await pending, walked: walks() > before };
    };
    return { run, stopLoading: () => (loading = false) };
  }

  it('R15 M2: an open whose load is aborted before the page committed, as a download, answers load-failed and lists no page', async () => {
    const { run } = await drive({ load: async () => Promise.reject(aborted()) });
    const { reply, walked } = await run({ kind: 'open', url: 'https://example.com/file.zip' });
    expect(reply).toMatchObject({ ok: false, code: 'load-failed', reason: 'ERR_ABORTED', walk: null });
    expect(walked).toBe(false);
  });

  it('R15 M2: an open whose page committed and then went on to another address still lists the page', async () => {
    const { run } = await drive({
      load: async (driver) => {
        driver.navigationStarted();
        driver.committed();
        throw aborted();
      },
    });
    expect((await run({ kind: 'open', url: 'https://example.com/b' })).reply).toMatchObject({ ok: true });
  });

  it('R15 M2: a back whose entry has not committed when its load wait ends answers sent timeout, with no list of the page before', async () => {
    const { run } = await drive({ goBack: (driver) => driver.navigationStarted() });
    const { reply, walked } = await run({ kind: 'back' });
    expect(reply).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON, walk: null });
    expect(walked).toBe(false);
  });

  it('R15 M2: a back that committed, or went back within the same document, lists the page', async () => {
    const crossed = await drive({
      goBack: (driver) => {
        driver.navigationStarted();
        driver.committed();
      },
    });
    expect((await crossed.run({ kind: 'back' })).reply).toMatchObject({ ok: true, walk: { doc: 'doc-2' } });
    const within = await drive({
      goBack: (driver) => driver.message('Page.navigatedWithinDocument', { frameId: 'main', url: 'https://x.test/' }),
    });
    expect((await within.run({ kind: 'back' })).reply).toMatchObject({ ok: true, walk: { doc: 'doc-1' } });
  });
});

describe('R15 M1: an open that waits for the attach slot answers at its deadline', () => {
  it('R15 M1: an open still waiting for the slot of a later open at its deadline answers then that nothing was sent', async () => {
    vi.useFakeTimers();
    let cleared!: () => void;
    const h = harness(undefined, (partition) =>
      partition === agentPartition('c1') ? new Promise<void>((resolve) => (cleared = resolve)) : Promise.resolve(),
    );
    expect(await h.call('t1', open)).toMatchObject({ ok: true });
    h.tabs.userAction(h.ticketOf()!, 'close');
    h.bound.at(-1)!.gone();
    h.setAutoAttach(false);
    let one: AgentTabReply | null = null;
    void h.call('t2', open).then((reply) => (one = reply));
    await vi.advanceTimersByTimeAsync(24_000);
    void h.call('t3', open, 'c2');
    await vi.advanceTimersByTimeAsync(1_000);
    cleared();
    await vi.advanceTimersByTimeAsync(5_000);
    expect(one).toEqual({ ok: false, code: 'timeout', reason: null, page: null, walk: null });
    expect(h.sent.filter((m) => m.type === 'open' && m.conv === 'c1')).toHaveLength(1);
  });
});

describe('R16 P-1: a release goes only where a hit test right before it finds the target pressed, in its frame', () => {
  const isPress = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchMouseEvent' && params.type === 'mousePressed';
  const isRelease = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchMouseEvent' && params.type === 'mouseReleased';

  async function pressSent(sent: Array<{ method: string; params: Record<string, unknown> }>): Promise<void> {
    for (let i = 0; i < 100 && !sent.some((s) => isPress(s.method, s.params)); i += 1) {
      await vi.advanceTimersByTimeAsync(10);
    }
    expect(sent.some((s) => isPress(s.method, s.params))).toBe(true);
  }

  it('R16 P-1: a press that moves another frame under the pointer gets no release there, and answers sent, not clicked', async () => {
    vi.useFakeTimers();
    const answers: Parameters<typeof heldCdp>[0] = {};
    const { cdp, sent, hold } = heldCdp(answers);
    const ack = hold(isPress);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(CLICK, fakeControl({ next: 9 }));
    await pressSent(sent);
    answers.hitFrame = 'ad';
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(sent.some((s) => isRelease(s.method, s.params))).toBe(false);
  });

  it('R16 P-1: a press whose target no longer takes the point gets no release, and the bar does not say clicked', async () => {
    const answers: Parameters<typeof heldCdp>[0] = {};
    const tab = await slowTab(answers);
    const ack = tab.held.hold(isPress);
    tab.start(CLICK);
    await pressSent(tab.held.sent);
    answers.hits = {
      ok: false,
      error: 'covered',
      by: { ref: 10, role: 'clickable', name: 'Ad' },
      target: { role: 'button', name: 'Go' },
      next: 11,
    };
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON });
    expect(tab.held.sent.some((s) => isRelease(s.method, s.params))).toBe(false);
    expect(tab.h.sent.filter((m) => m.type === 'state').at(-1)).toMatchObject({ busy: false, outcome: 'unconfirmed' });
  });

  it('R16 P-1: a press that leaves the target and its frame in place is released and done', async () => {
    vi.useFakeTimers();
    const { cdp, sent, hold } = heldCdp({ hitFrame: 'child' });
    const ack = hold(isPress);
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const pending = driver.run(CLICK, fakeControl({ next: 9 }));
    await pressSent(sent);
    ack();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await pending).toMatchObject({ ok: true, page: { target: { ref: 3, role: 'button', name: 'Go' } } });
    expect(sent.some((s) => isRelease(s.method, s.params))).toBe(true);
  });
});

describe('R16 P-2: a click presses only the control it measured, by role and name', () => {
  const CLICK: AgentTabOp = { kind: 'click', ref: 3, origin: 'https://example.com', tab: 1, seen: PREVIEW };
  const at = { ok: true, x: 60, y: 20, next: 9 };
  const preview = { ...at, target: { role: 'button', name: 'Preview' } };
  const publish = { ...at, target: { role: 'button', name: 'Publish' } };
  const isPress = (method: string, params: Record<string, unknown>): boolean =>
    method === 'Input.dispatchMouseEvent' && params.type === 'mousePressed';

  it('R16 P-2: a button renamed from Preview to Publish during the highlight gets no press, and a fresh list asks for a new click', async () => {
    const { cdp, sent } = heldCdp({ point: preview, hits: publish });
    const acted = vi.fn();
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    const reply = await driver.run(CLICK, fakeControl({ next: 9, acted }));
    expect(reply).toMatchObject({ ok: false, code: 'page-changed', reason: null, walk: { doc: 'doc-1' } });
    expect(sent.some((s) => isPress(s.method, s.params))).toBe(false);
    expect(acted).not.toHaveBeenCalled();
  });

  it('R16 P-2: a control whose role changed during the highlight gets no press', async () => {
    const { cdp, sent } = heldCdp({ point: preview, hits: { ...at, target: { role: 'link', name: 'Preview' } } });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(CLICK, fakeControl({ next: 9 }))).toMatchObject({ ok: false, code: 'page-changed' });
    expect(sent.some((s) => isPress(s.method, s.params))).toBe(false);
  });

  it('R16 P-2: the agent bar does not say Clicked for a renamed button it did not press', async () => {
    const tab = await slowTab({ point: preview, hits: publish });
    tab.start(CLICK);
    await vi.advanceTimersByTimeAsync(5_000);
    expect(tab.reply()).toMatchObject({ ok: false, code: 'page-changed' });
    expect(tab.h.sent.filter((m) => m.type === 'state').at(-1)).toMatchObject({
      busy: false,
      action: { verb: 'click', target: 'Preview' },
      outcome: 'refused',
    });
  });

  it('R16 P-2: a control with the role and name measured is pressed and named in the reply', async () => {
    const { cdp, sent } = heldCdp({ point: preview, hits: preview });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(CLICK, fakeControl({ next: 9 }))).toMatchObject({
      ok: true,
      page: { target: { ref: 3, role: 'button', name: 'Preview' } },
    });
    expect(sent.some((s) => isPress(s.method, s.params))).toBe(true);
  });
});

describe('R16 P-3: the right-click menu of an agent tab does nothing once the agent drives the tab', () => {
  /** Pops the menu as the window code does: its Reload, its close, and whether it showed. */
  function popMenu(bound: BoundTab) {
    const reload = vi.fn();
    const close = vi.fn();
    let pick: (() => void) | null = null;
    let closed: (() => void) | null = null;
    agentMenu(bound, (item, onClosed) => {
      pick = item(reload);
      closed = onClosed;
      return close;
    });
    return { reload, close, shown: () => pick !== null, pick: () => pick?.(), dismiss: () => closed?.() };
  }

  it('R16 P-3: a menu opened on an idle agent tab closes when an op is admitted, and its Reload picked then does nothing', async () => {
    let menu: ReturnType<typeof popMenu> | null = null;
    let closedWhenRun: number | null = null;
    const h = harness(async (op) => {
      if (op.kind === 'snapshot') closedWhenRun = menu!.close.mock.calls.length;
      return okReply();
    });
    expect(await h.call('t1', open)).toMatchObject({ ok: true });
    expect(await h.call('t1', { kind: 'end' })).toMatchObject({ ok: true });
    const bound = h.bound.at(-1)!;
    menu = popMenu(bound);
    expect(menu.shown()).toBe(true);
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: true });
    expect(closedWhenRun).toBe(1);
    menu.pick();
    expect(menu.reload).not.toHaveBeenCalled();
  });

  it('R16 P-3: no menu opens while the agent drives the tab', async () => {
    const h = harness();
    expect(await h.call('t1', open)).toMatchObject({ ok: true });
    expect(popMenu(h.bound.at(-1)!).shown()).toBe(false);
  });

  it('R16 P-3: an item picked while no agent drives the tab runs, and a menu the user closed is not closed again', async () => {
    const h = harness();
    expect(await h.call('t1', open)).toMatchObject({ ok: true });
    expect(await h.call('t1', { kind: 'end' })).toMatchObject({ ok: true });
    const menu = popMenu(h.bound.at(-1)!);
    menu.pick();
    expect(menu.reload).toHaveBeenCalledTimes(1);
    menu.dismiss();
    expect(await h.call('t2', snapshot)).toMatchObject({ ok: true });
    expect(menu.close).not.toHaveBeenCalled();
  });

  it('R16 P-3: a menu opened while the user holds the tab closes at Hand back, when the agent drives again', async () => {
    const h = harness();
    expect(await h.call('t1', open)).toMatchObject({ ok: true });
    h.tabs.userAction(h.ticketOf()!, 'take-over');
    const menu = popMenu(h.bound.at(-1)!);
    expect(menu.shown()).toBe(true);
    h.tabs.userAction(h.ticketOf()!, 'hand-back');
    expect(menu.close).toHaveBeenCalledTimes(1);
    menu.pick();
    expect(menu.reload).not.toHaveBeenCalled();
  });
});

describe('R16 M1: each mouse event of a click goes only where a hit test right before it finds the target', () => {
  const isMove = (s: { method: string; params: Record<string, unknown> }): boolean =>
    s.method === 'Input.dispatchMouseEvent' && s.params.type === 'mouseMoved';

  it('R16 M1: a target renamed before the mouse move gets no move, so no hover reaches a control it did not measure', async () => {
    const at = { ok: true, x: 60, y: 20, next: 9 };
    const { cdp, sent } = heldCdp({
      point: { ...at, target: PREVIEW },
      hits: { ...at, target: { role: 'button', name: 'Publish' } },
    });
    const driver = createDriver({ cdp, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run({ ...CLICK, seen: PREVIEW }, fakeControl({ next: 9 }))).toMatchObject({
      ok: false,
      code: 'page-changed',
    });
    expect(sent.some(isMove)).toBe(false);
  });

  it('R16 M1: a hit test that finds a node this world cannot reach before the mouse move sends no move', async () => {
    const { cdp, sent } = heldCdp();
    const unreachable: Cdp = {
      ...cdp,
      send: (method, params) =>
        method === 'DOM.resolveNode'
          ? Promise.resolve({ object: { type: 'object', subtype: 'null' } })
          : cdp.send(method, params),
    };
    const driver = createDriver({ cdp: unreachable, page: fakePage(), mode: () => 'chat', dark: () => false });
    expect(await driver.run(CLICK, fakeControl({ next: 9 }))).toMatchObject({
      ok: false,
      code: 'not-clickable',
      reason: CLICK_ELSEWHERE_REASON,
    });
    expect(sent.some(isMove)).toBe(false);
  });
});

describe('R17 P-3: a key as page events goes only where MAIN sees the focus; a Tab goes only as a real key', () => {
  /**
   * A real driver over the real page agent on a happy-dom page with `html`; each element of `closed` gets a closed
   * shadow root holding `inner`. The debugger answers as Chromium's: an object of the world for a script that returns
   * one, its own properties, and a node's shadow roots, closed ones included, which this world cannot see. `real` runs
   * as Chromium takes each real key event, before the page has it.
   */
  function shadowForm(
    html: string,
    closed: Record<string, string>,
    real: (params: Record<string, unknown>) => void = () => undefined,
  ) {
    const win = new Window({ url: 'https://example.com/' });
    win.document.body.innerHTML = html;
    (win.document as unknown as { hasFocus(): boolean }).hasFocus = () => true;
    const hosts = new Set<unknown>();
    const roots = new Map<string, { querySelector(selector: string): HTMLElement | null }>();
    for (const [selector, inner] of Object.entries(closed)) {
      const host = win.document.querySelector(selector) as unknown as HTMLElement;
      const root = host.attachShadow({ mode: 'closed' });
      root.innerHTML = inner;
      hosts.add(host);
      roots.set(selector, root as unknown as { querySelector(selector: string): HTMLElement | null });
    }
    const measure: Partial<Measure> = {
      box: () => ({ left: 10, top: 10, width: 100, height: 20 }),
      view: () => ({ w: 1000, h: 800, x: 0, y: 0 }),
      shown: () => true,
      cursor: () => 'auto',
      at: () => null,
      reveal: () => undefined,
      scrolls: () => false,
    };
    let agent: PageAgent | null = null;
    const objects = new Map<string, unknown>();
    const wrap = (value: unknown): { objectId: string } | { value: null } => {
      if (value === null || value === undefined) return { value: null };
      const objectId = `obj-${objects.size + 1}`;
      objects.set(objectId, value);
      return { objectId };
    };
    const sent: Array<{ method: string; params: Record<string, unknown> }> = [];
    const send = async (method: string, params: Record<string, unknown> = {}): Promise<unknown> => {
      sent.push({ method, params });
      if (method === 'Input.dispatchKeyEvent') real(params);
      if (method === 'Page.getFrameTree') return { frameTree: { frame: { id: 'main' } } };
      if (method === 'Page.createIsolatedWorld') return { executionContextId: 7 };
      if (method === 'DOM.describeNode') {
        const node = objects.get(String(params.objectId));
        return { node: hosts.has(node) ? { shadowRoots: [{ shadowRootType: 'closed' }] } : {} };
      }
      if (method === 'Runtime.getProperties') {
        const list = objects.get(String(params.objectId)) as unknown[];
        const indexes = list.map((value, i) => ({ name: String(i), value: wrap(value) }));
        return { result: [...indexes, { name: 'length', value: { type: 'number', value: list.length } }] };
      }
      if (method === 'Runtime.callFunctionOn') {
        const self = objects.get(String(params.objectId));
        // oxlint-disable-next-line no-implied-eval -- runs MAIN's function on the node, as the isolated world does.
        const fn = new Function(`return (${String(params.functionDeclaration)});`)() as (...a: unknown[]) => unknown;
        const ran = fn.apply(self, []);
        return { result: params.returnByValue === false ? wrap(ran) : { value: ran } };
      }
      if (method !== 'Runtime.evaluate') return {};
      const expression = String(params.expression);
      if (expression.includes('globalThis.__mlx =')) {
        agent = pageAgent(win as unknown as globalThis.Window & typeof globalThis, PAGE_CAPS, measure);
        return { result: { value: agent.doc } };
      }
      if (expression.startsWith('__mlx.quiet(')) return { result: { value: true } };
      // oxlint-disable-next-line no-implied-eval -- runs MAIN's expression on the page agent, as the isolated world does.
      const ran = new Function('__mlx', `return ${expression};`)(agent) as unknown;
      return { result: params.returnByValue === false ? wrap(ran) : { value: ran } };
    };
    const driver = createDriver({
      cdp: { send, sendNow: send, ready: async () => undefined },
      page: fakePage(),
      mode: () => 'chat',
      dark: () => false,
    });
    const q = (selector: string): HTMLElement => win.document.querySelector(selector) as unknown as HTMLElement;
    const inner = (host: string, selector: string): HTMLElement => roots.get(host)!.querySelector(selector)!;
    const keys = (): unknown[] => sent.filter((s) => s.method === 'Input.dispatchKeyEvent').map((s) => s.params.type);
    /** The key events the page saw, and its submits. */
    const seen: string[] = [];
    win.document.addEventListener('keydown', (event) =>
      seen.push(`keydown:${(event as unknown as { key: string }).key}`),
    );
    win.document.addEventListener('submit', (event) => {
      event.preventDefault();
      seen.push('submit');
    });
    return { win, driver, q, inner, keys, seen, sent };
  }

  const enter: AgentTabOp = { kind: 'press', key: 'Enter', origin: 'https://example.com', tab: 1 };
  const PAY =
    '<form id="f"><input id="email" aria-label="Email"><x-card id="card" tabindex="0"></x-card><button id="pay">Pay</button></form>';

  it('R18 P-3: opaque focus: a key as page events while the focus is inside a closed shadow root is refused before its key down', async () => {
    for (const key of ['Enter', 'Space', 'Escape', 'ArrowDown'] as const) {
      const page = shadowForm(PAY, { '#card': '<iframe title="Card"></iframe><input id="number">' });
      page.inner('#card', '#number').focus();
      expect(page.win.document.activeElement).toBe(page.q('#card'));
      // Peek declines the focus: the key goes as page events.
      const op: AgentTabOp = { kind: 'press', key, origin: 'https://example.com', tab: 1 };
      expect([key, await page.driver.run(op, fakeControl())]).toMatchObject([
        key,
        { ok: false, code: 'not-clickable' },
      ]);
      expect(page.seen).toEqual([]);
      expect(page.keys()).toEqual([]);
    }
  });

  it('R18 P-3: a key as page events on a custom element Chromium finds no closed shadow root on still goes', async () => {
    const page = shadowForm(PAY, {});
    page.q('#card').focus();
    expect(await page.driver.run(enter, fakeControl())).toMatchObject({ ok: true });
    expect(page.seen).toEqual(['keydown:Enter']);
  });

  const BETWEEN =
    '<form id="f"><input id="email" aria-label="Email"><x-card id="card"></x-card><button id="pay">Pay</button></form>';

  it('R19 B-3, T-1: a Tab or Shift+Tab the app declined the focus for sends no key event, keeps the focus, and says the app cannot give the tab the keyboard now', async () => {
    expect(TAB_IN_APP_REASON).toBe('the app cannot give this tab the keyboard now; click the next item instead');
    for (const key of ['Tab', 'Shift+Tab'] as const) {
      const page = shadowForm(BETWEEN, {});
      page.q('#email').focus();
      const op: AgentTabOp = { kind: 'press', key, origin: 'https://example.com', tab: 1 };
      expect([key, await page.driver.run(op, fakeControl())]).toMatchObject([
        key,
        { ok: false, code: 'not-clickable', reason: TAB_IN_APP_REASON },
      ]);
      expect(page.win.document.activeElement).toBe(page.q('#email'));
      expect(page.seen).toEqual([]);
      expect(page.keys()).toEqual([]);
    }
  });

  it('R22 M-1: the host keeps the reason line of a Tab MAIN declined because the app could not give the tab the keyboard', async () => {
    const page = shadowForm(BETWEEN, {});
    page.q('#email').focus();
    const shared = fakeControl();
    const control: BrowserControl = {
      call: async (_id, request) => {
        const read = readAgentTabRequest(JSON.parse(JSON.stringify(request)));
        if (read === null) throw new Error('MAIN refuses the call');
        const reply = await page.driver.run(read.op, shared);
        return readAgentTabAnswer(JSON.parse(JSON.stringify({ reply, admitted: true, tab: 1 })));
      },
      abort: () => undefined,
      onEvent: () => () => undefined,
    };
    const service = new BrowserService({ dir: join(mkdtempSync(join(tmpdir(), 'mlxr22m1-')), 'browser'), control });
    service.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => undefined,
      holdCap: () => undefined,
    });
    try {
      await service.fresh();
      const key = service.issueKey('chat')!;
      const signal = new AbortController().signal;
      const run = async (call: BrowserCall): Promise<string> =>
        (
          await service.run(
            {
              key,
              mode: 'chat',
              conv: 'c1',
              owner: 't1',
              origin: 'https://example.com',
              tab: service.refTab('c1'),
              seen: null,
              gen: 0,
              call,
            },
            signal,
          )
        ).text;
      await run({ tool: 'browser_snapshot', offset: 0, find: null });
      const declined = await run({ tool: 'browser_press', key: 'Tab' });
      expect(declined.split('\n').slice(0, 3), declined).toEqual([
        'BROWSER_ERROR not-clickable',
        BROWSER_ERROR_SENTENCES['not-clickable'],
        `reason: ${TAB_IN_APP_REASON}`,
      ]);
      expect(page.keys()).toEqual([]);
    } finally {
      await service.close();
    }
  });

  it("R19 B-3: a type's Tab the app declined the focus for is left out: no key event, the focus kept, pressed null", async () => {
    const page = shadowForm(BETWEEN, {});
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const email = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Email');
    if (email === undefined || email.t !== 'c') throw new Error('no email field');
    const reply = await page.driver.run(
      {
        kind: 'type',
        ref: email.ref,
        text: 'a@example.com',
        press: 'Tab',
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(email),
      },
      fakeControl({ next: control.next }),
    );
    expect(reply).toMatchObject({ ok: true, page: { target: { name: 'Email' }, pressed: null } });
    expect(page.win.document.activeElement).toBe(page.q('#email'));
    expect(page.seen).toEqual([]);
    expect(page.keys()).toEqual([]);
  });

  it('R19 B-3: a Tab or Shift+Tab with the focus on the tab goes as a real key, Shift held for Shift+Tab', async () => {
    for (const [key, modifiers] of [
      ['Tab', 0],
      ['Shift+Tab', 8],
    ] as const) {
      const page = shadowForm(BETWEEN, {});
      page.q('#email').focus();
      const op: AgentTabOp = { kind: 'press', key, origin: 'https://example.com', tab: 1 };
      expect(await page.driver.run(op, fakeControl({ focus: async () => 'f-1' }))).toMatchObject({ ok: true });
      expect(page.sent.filter((s) => s.method === 'Input.dispatchKeyEvent').map((s) => s.params)).toEqual([
        { type: 'keyDown', key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9, modifiers },
        { type: 'keyUp', key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9, modifiers },
      ]);
      expect(page.seen).toEqual([]);
    }
  });

  describe('S-2: the key up of a real key goes where its key down moved the focus, once MAIN finds it there', () => {
    const FIELDS =
      '<form id="f"><input id="email" aria-label="Email"><input id="name" aria-label="Name"><x-card id="card" tabindex="0"></x-card><iframe id="ad" tabindex="0"></iframe></form>';
    /** A page whose real key down for Tab moves the focus as `moveTo` does, and the key events the page saw. */
    function tabbing(moveTo: (page: ReturnType<typeof shadowForm>) => void) {
      let page: ReturnType<typeof shadowForm> | null = null;
      page = shadowForm(FIELDS, { '#card': '<input id="number">' }, (params) => {
        if (params.type === 'keyDown' && params.key === 'Tab') moveTo(page!);
      });
      // Another site's frame: this world cannot read its document.
      Object.defineProperty(page.q('#ad'), 'contentDocument', { get: () => null });
      const heard: string[] = [];
      for (const type of ['keydown', 'keyup']) {
        page.win.document.addEventListener(type, (event) => {
          const el = event.target as unknown as HTMLElement;
          heard.push(`${type}:${el.id}`);
        });
      }
      page.q('#email').focus();
      return { ...page, heard };
    }
    const tab = (key: 'Tab' | 'Shift+Tab'): AgentTabOp => ({
      kind: 'press',
      key,
      origin: 'https://example.com',
      tab: 1,
    });

    it('S-2: a real Tab whose key down moves the focus to the next field of the same page sends its key up there, and answers the key pressed', async () => {
      for (const key of ['Tab', 'Shift+Tab'] as const) {
        const page = tabbing((p) => p.q('#name').focus());
        expect([key, await page.driver.run(tab(key), fakeControl({ focus: async () => 'f-1' }))]).toMatchObject([
          key,
          { ok: true },
        ]);
        expect([key, page.keys()]).toEqual([key, ['keyDown', 'keyUp']]);
        expect(page.win.document.activeElement).toBe(page.q('#name'));
      }
    });

    it("S-2: a type's Tab whose key down moves the focus to the next field sends its key up there, and names the key pressed", async () => {
      const page = tabbing((p) => p.q('#name').focus());
      const control = fakeControl();
      const listed = await page.driver.run(snapshot, control);
      const email = listed.walk?.items.find((item) => item.t === 'c' && item.name === 'Email');
      if (email === undefined || email.t !== 'c') throw new Error('no email field');
      const reply = await page.driver.run(
        {
          kind: 'type',
          ref: email.ref,
          text: 'a@example.com',
          press: 'Tab',
          origin: 'https://example.com',
          tab: 1,
          seen: seenOf(email),
        },
        fakeControl({ next: control.next, focus: async () => 'f-1' }),
      );
      expect(reply).toMatchObject({ ok: true, page: { target: { name: 'Email' }, pressed: 'Tab' } });
      expect(page.keys()).toEqual(['keyDown', 'keyUp']);
    });

    it("S-2: a key up whose key down moved the focus into a closed shadow root, into another site's frame or out of the page, or whose tab changed hands, is held, and the key answers sent, not pressed", async () => {
      let gate: 'user-control' | null = null;
      const cases: Array<[string, (page: ReturnType<typeof shadowForm>) => void]> = [
        ['closed root', (p) => p.inner('#card', '#number').focus()],
        ['other site', (p) => p.q('#ad').focus()],
        [
          'out of the page',
          (p) => {
            p.q('#name').focus();
            (p.win.document as unknown as { hasFocus(): boolean }).hasFocus = () => false;
          },
        ],
        [
          'taken over',
          (p) => {
            p.q('#name').focus();
            gate = 'user-control';
          },
        ],
      ];
      for (const [name, moveTo] of cases) {
        gate = null;
        const page = tabbing(moveTo);
        const reply = await page.driver.run(tab('Tab'), fakeControl({ focus: async () => 'f-1', gate: () => gate }));
        const sent =
          name === 'taken over'
            ? { ok: false, code: 'sent-taken-over' }
            : { ok: false, code: 'timeout', reason: SENT_TIMEOUT_REASON };
        expect([name, reply]).toMatchObject([name, sent]);
        expect([name, page.keys()]).toEqual([name, ['keyDown']]);
      }
    });
  });
});

describe('S-1: an act goes to its ref only while the ref has the role and name the model was shown for it', () => {
  /** An issue page whose list the model was shown: the button "Resolve" and the field "Comment". */
  async function issue() {
    let hit: Element | null = null;
    const page = livePage(
      '<button id="b">Resolve</button><textarea id="t" aria-label="Comment"></textarea>',
      () => hit,
    );
    hit = page.q('#b') as unknown as Element;
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const item = (name: string) => {
      const found = listed.walk?.items.find((i) => i.t === 'c' && i.name === name);
      if (found === undefined || found.t !== 'c') throw new Error(`${name} is not listed`);
      return found;
    };
    const events: string[] = [];
    for (const type of ['mousedown', 'click', 'focus', 'input', 'change']) {
      page.q('#b').addEventListener(type, () => events.push(`b:${type}`));
      page.q('#t').addEventListener(type, () => events.push(`t:${type}`));
    }
    return { ...page, next: control.next, button: item('Resolve'), field: item('Comment'), events };
  }
  const input = (sent: string[]): string[] => sent.filter((method) => method.startsWith('Input.'));

  it('S-1: a click whose button a collaborator turned from Resolve into Reopen while its card waited sends no input, and answers page-changed with a fresh list', async () => {
    const page = await issue();
    page.q('#b').textContent = 'Reopen';
    const reply = await page.driver.run(
      { kind: 'click', ref: page.button.ref, origin: 'https://example.com', tab: 1, seen: seenOf(page.button) },
      fakeControl({ next: page.next }),
    );
    expect(reply).toMatchObject({ ok: false, code: 'page-changed', reason: null });
    expect(reply.walk?.items).toContainEqual(expect.objectContaining({ ref: page.button.ref, name: 'Reopen' }));
    expect(readAgentTabReply(reply)).toEqual(reply);
    expect([input(page.sent), page.events]).toEqual([[], []]);
  });

  it('S-1: a click or a type whose ref the model was shown no item for sends no input, and answers page-changed with a fresh list', async () => {
    for (const kind of ['click', 'type'] as const) {
      const page = await issue();
      const ref = kind === 'click' ? page.button.ref : page.field.ref;
      const op: AgentTabOp =
        kind === 'click'
          ? { kind, ref, origin: 'https://example.com', tab: 1, seen: null }
          : { kind, ref, text: 'Done', press: null, origin: 'https://example.com', tab: 1, seen: null };
      const reply = await page.driver.run(op, fakeControl({ next: page.next }));
      expect([kind, reply]).toMatchObject([
        kind,
        { ok: false, code: 'page-changed', walk: { items: expect.any(Array) } },
      ]);
      expect([kind, input(page.sent), page.events, (page.q('#t') as HTMLTextAreaElement).value]).toEqual([
        kind,
        [],
        [],
        '',
      ]);
    }
  });

  it('S-1: a type whose field the page renamed since the model was shown it gets no focus and no text, and answers page-changed with a fresh list', async () => {
    const page = await issue();
    page.q('#t').setAttribute('aria-label', 'Reason to delete');
    const reply = await page.driver.run(
      {
        kind: 'type',
        ref: page.field.ref,
        text: 'Done',
        press: null,
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(page.field),
      },
      fakeControl({ next: page.next }),
    );
    expect(reply).toMatchObject({ ok: false, code: 'page-changed', reason: null });
    expect(reply.walk?.items).toContainEqual(
      expect.objectContaining({ ref: page.field.ref, name: 'Reason to delete' }),
    );
    expect([page.events, (page.q('#t') as HTMLTextAreaElement).value]).toEqual([[], '']);
  });

  it('S-1: a click and a type on refs that still show what the model was shown go through', async () => {
    const page = await issue();
    const clicked = await page.driver.run(
      { kind: 'click', ref: page.button.ref, origin: 'https://example.com', tab: 1, seen: seenOf(page.button) },
      fakeControl({ next: page.next }),
    );
    expect(clicked).toMatchObject({ ok: true, page: { target: { ref: page.button.ref, name: 'Resolve' } } });
    expect(input(page.sent)).toEqual([
      'Input.dispatchMouseEvent',
      'Input.dispatchMouseEvent',
      'Input.dispatchMouseEvent',
    ]);
    const typed = await page.driver.run(
      {
        kind: 'type',
        ref: page.field.ref,
        text: 'Done',
        press: null,
        origin: 'https://example.com',
        tab: 1,
        seen: seenOf(page.field),
      },
      fakeControl({ next: page.next }),
    );
    expect(typed).toMatchObject({ ok: true, page: { target: { ref: page.field.ref, name: 'Comment' } } });
    expect((page.q('#t') as HTMLTextAreaElement).value).toBe('Done');
  });
});

describe('R25 N-1: a slotted button is named from the text its slot shows', () => {
  it('R25 N-1: a click on a slotted button whose assigned text changed since the list sends no input, and answers page-changed', async () => {
    let hit: Element | null = null;
    const page = livePage('<x-btn id="h">Keep account</x-btn>', () => hit);
    const root = page.q('#h').attachShadow({ mode: 'open' });
    root.innerHTML = '<button><slot>Continue</slot></button>';
    hit = root.querySelector('button') as unknown as Element;
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const button = listed.walk?.items.find((i) => i.t === 'c' && i.role === 'button');
    if (button === undefined || button.t !== 'c') throw new Error('no button');
    expect(button.name).toBe('Keep account');
    const clicks: string[] = [];
    root.querySelector('button')!.addEventListener('click', () => clicks.push('click'));
    page.q('#h').textContent = 'Delete account';
    const reply = await page.driver.run(
      { kind: 'click', ref: button.ref, origin: 'https://example.com', tab: 1, seen: seenOf(button) },
      fakeControl({ next: control.next }),
    );
    expect(reply).toMatchObject({ ok: false, code: 'page-changed', reason: null });
    expect(reply.walk?.items).toContainEqual(expect.objectContaining({ ref: button.ref, name: 'Delete account' }));
    expect([page.sent.filter((method) => method.startsWith('Input.')), clicks]).toEqual([[], []]);
  });
});

describe('M-1: the Control Panel and MAIN agree on the item a click or type carries', () => {
  it('M-1: a click and a type the host builds from its newest list reach MAIN as sent and go through, names at the walk cap included; an op without its seen key is no call', async () => {
    const ORIGIN = 'https://example.com';
    let hit: Element | null = null;
    // 300 UTF-16 units, cut at 200 by the walk; the label's cut splits its last character.
    const page = livePage(
      `<button id="b">${'🙂'.repeat(150)}</button><textarea id="t" aria-label="${'a'.repeat(199)}🙂"></textarea>`,
      () => hit,
    );
    hit = page.q('#b') as unknown as Element;
    const shared = fakeControl();
    const reached: AgentTabOp[] = [];
    const control: BrowserControl = {
      call: async (_id, request) => {
        const read = readAgentTabRequest(JSON.parse(JSON.stringify(request)));
        if (read === null) throw new Error('MAIN refuses the call');
        reached.push(read.op);
        const reply = await page.driver.run(read.op, shared);
        return readAgentTabAnswer(JSON.parse(JSON.stringify({ reply, admitted: true, tab: 1 })));
      },
      abort: () => undefined,
      onEvent: () => () => undefined,
    };
    const service = new BrowserService({ dir: join(mkdtempSync(join(tmpdir(), 'mlxm1-')), 'browser'), control });
    service.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => undefined,
      holdCap: () => undefined,
    });
    try {
      await service.fresh();
      const key = service.issueKey('chat')!;
      const signal = new AbortController().signal;
      const run = async (call: BrowserCall, seen: wire.RefSeen | null): Promise<string> =>
        (
          await service.run(
            {
              key,
              mode: 'chat',
              conv: 'c1',
              owner: 't1',
              origin: ORIGIN,
              tab: service.refTab('c1'),
              seen,
              gen: 0,
              call,
            },
            signal,
          )
        ).text;
      await run({ tool: 'browser_snapshot', offset: 0, find: null }, null);
      // As the agent host reads a ref's item when it allows the call.
      const seenAt = (role: string): { ref: string; seen: wire.RefSeen } => {
        for (let n = 1; n < 10; n += 1) {
          const info = service.describeRef('c1', `e${n}`);
          if (info?.role === role) return { ref: `e${n}`, seen: { role: info.role, name: info.name } };
        }
        throw new Error(`no ${role} listed`);
      };
      const button = seenAt('button');
      const field = seenAt('textbox');
      expect([button.seen.name, field.seen.name]).toEqual(['🙂'.repeat(100), `${'a'.repeat(199)}\ud83d`]);

      const clicked = await run({ tool: 'browser_click', ref: button.ref }, button.seen);
      expect(clicked.startsWith('BROWSER_ERROR'), clicked).toBe(false);
      expect(page.sent.filter((method) => method === 'Input.dispatchMouseEvent')).toHaveLength(3);
      const typed = await run({ tool: 'browser_type', ref: field.ref, text: 'Done', press: null }, field.seen);
      expect(typed.startsWith('BROWSER_ERROR'), typed).toBe(false);
      expect((page.q('#t') as HTMLTextAreaElement).value).toBe('Done');
      expect(reached.slice(1)).toEqual([
        { kind: 'click', ref: Number(button.ref.slice(1)), origin: ORIGIN, tab: 1, seen: button.seen },
        {
          kind: 'type',
          ref: Number(field.ref.slice(1)),
          text: 'Done',
          press: null,
          origin: ORIGIN,
          tab: 1,
          seen: field.seen,
        },
      ]);

      for (const op of reached.slice(1)) {
        const { seen: _, ...bare } = op as Extract<AgentTabOp, { kind: 'click' | 'type' }>;
        expect(readAgentTabRequest({ conv: 'c1', mode: 'chat', owner: 't1', gen: 0, op: bare }), op.kind).toBeNull();
      }
    } finally {
      await service.close();
    }
  });
});

describe('C-1: a cover a not-clickable reason names is clicked with the role and name the reason shows', () => {
  /** The ref, role and name of `covered by [eN] <role> "<name>"`, as the Control Panel reads them. */
  function coverOf(reason: string): { ref: number; seen: { role: string; name: string } } {
    const close = reason.indexOf('] ');
    const space = reason.indexOf(' ', close + 2);
    const quoted = reason.slice(space + 1);
    return {
      ref: Number(reason.slice('covered by [e'.length, close)),
      seen: {
        role: reason.slice(close + 2, space),
        name: quoted === '(no name)' ? '' : (JSON.parse(quoted) as string),
      },
    };
  }

  it('C-1: a click on a button a role=dialog cookie banner covers names the banner as a line shows it, and a click of that ref with that role and name goes through, not page-changed', async () => {
    const banner =
      'We use cookies to make this site work and to see how you use it. Choose what to allow, then go on reading.';
    let hit: Element | null = null;
    const page = livePage(`<button id="b">Pay</button><div id="d" role="dialog">${banner}</div>`, () => hit);
    hit = page.q('#d') as unknown as Element;
    const control = fakeControl();
    const listed = await page.driver.run(snapshot, control);
    const pay = listed.walk?.items.find((i) => i.t === 'c' && i.name === 'Pay');
    if (pay === undefined || pay.t !== 'c') throw new Error('Pay is not listed');
    const first = fakeControl({ next: control.next });
    const covered = await page.driver.run(
      { kind: 'click', ref: pay.ref, origin: 'https://example.com', tab: 1, seen: seenOf(pay) },
      first,
    );
    const reason = covered.ok ? '' : (covered.reason ?? '');
    const cover = coverOf(reason);
    expect(reason).toBe(coveredReason(cover.ref, 'clickable', banner));
    expect(cover.seen.name.endsWith('…')).toBe(true);
    const input = page.sent.filter((method) => method.startsWith('Input.')).length;
    const clicked = await page.driver.run(
      { kind: 'click', ref: cover.ref, origin: 'https://example.com', tab: 1, seen: cover.seen },
      fakeControl({ next: first.next }),
    );
    expect(clicked).toMatchObject({ ok: true, page: { target: { ref: cover.ref, role: 'clickable', name: banner } } });
    expect(page.sent.filter((method) => method.startsWith('Input.')).length - input).toBe(3);
  });
});

describe('R21 M-1: a cover the host shows in a covered reason is clicked through the host with the identity it showed', () => {
  it('R21 M-1: a role=dialog banner with a long name and a zero-width space covers a button; the host shows the reason MAIN wrote, names the cover from it, and a click of that ref reaches MAIN with that seen and goes through', async () => {
    const ORIGIN = 'https://example.com';
    const banner =
      'We use cookies​ to make this site work and to see how you use it. Choose what to allow, then go on reading.';
    let hit: Element | null = null;
    const page = livePage(`<button id="b">Pay</button><div id="d" role="dialog">${banner}</div>`, () => hit);
    hit = page.q('#d') as unknown as Element;
    const shared = fakeControl();
    const reached: AgentTabOp[] = [];
    const control: BrowserControl = {
      call: async (_id, request) => {
        const read = readAgentTabRequest(JSON.parse(JSON.stringify(request)));
        if (read === null) throw new Error('MAIN refuses the call');
        reached.push(read.op);
        const reply = await page.driver.run(read.op, shared);
        return readAgentTabAnswer(JSON.parse(JSON.stringify({ reply, admitted: true, tab: 1 })));
      },
      abort: () => undefined,
      onEvent: () => () => undefined,
    };
    const service = new BrowserService({ dir: join(mkdtempSync(join(tmpdir(), 'mlxr21m1-')), 'browser'), control });
    service.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => undefined,
      holdCap: () => undefined,
    });
    try {
      await service.fresh();
      const key = service.issueKey('chat')!;
      const signal = new AbortController().signal;
      const run = async (call: BrowserCall, seen: wire.RefSeen | null): Promise<string> =>
        (
          await service.run(
            {
              key,
              mode: 'chat',
              conv: 'c1',
              owner: 't1',
              origin: ORIGIN,
              tab: service.refTab('c1'),
              seen,
              gen: 0,
              call,
            },
            signal,
          )
        ).text;
      await run({ tool: 'browser_snapshot', offset: 0, find: null }, null);
      const pay = service.describeRef('c1', 'e1');
      expect(pay).toEqual({ role: 'button', name: 'Pay' });

      const covered = await run({ tool: 'browser_click', ref: 'e1' }, pay);
      const shown = coveredReason(2, 'clickable', banner);
      expect(shown.endsWith('…"'), shown).toBe(true);
      expect(covered.split('\n').slice(0, 3), covered).toEqual([
        'BROWSER_ERROR not-clickable',
        BROWSER_ERROR_SENTENCES['not-clickable'],
        `reason: ${shown}`,
      ]);
      const cover = service.describeRef('c1', 'e2');
      expect(cover).not.toBeNull();

      const input = page.sent.filter((method) => method === 'Input.dispatchMouseEvent').length;
      const clicked = await run({ tool: 'browser_click', ref: 'e2' }, cover);
      expect(clicked.startsWith('BROWSER_PAGE'), clicked).toBe(true);
      expect(reached.at(-1)).toEqual({ kind: 'click', ref: 2, origin: ORIGIN, tab: 1, seen: cover });
      expect(page.sent.filter((method) => method === 'Input.dispatchMouseEvent').length - input).toBe(3);
    } finally {
      await service.close();
    }
  });
});
