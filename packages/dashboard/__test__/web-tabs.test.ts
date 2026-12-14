/** Peek's tab store (`ui/src/lib/web-view.ts`): kinds, dedupe, the cap, closing, the address field's Enter. */

import { readFileSync } from 'node:fs';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { BROWSER } from '../ui/src/lib/browser-strings.js';
import { paneToggleTooltip, WEB } from '../ui/src/lib/web-strings.js';
import {
  activateTab,
  applyAgentTabMessage,
  closeTab,
  dropAgentTabs,
  navigateTab,
  onWebCommand,
  openEmptyTab,
  openLocalServer,
  openPreview,
  openWebView,
  registerAgentFocus,
  reportTab,
  setPaneShown,
  setScreenConversation,
  TAB_CAP,
  webPaneSnapshot,
} from '../ui/src/lib/web-view.js';
import { peekCommands } from '../ui/src/shell/web-pane.js';

function closeAll(): void {
  for (const tab of webPaneSnapshot().tabs) closeTab(tab.id);
}

function kinds(): string[] {
  return webPaneSnapshot().tabs.map((tab) => tab.kind);
}

function activeTab() {
  const state = webPaneSnapshot();
  return state.tabs.find((tab) => tab.id === state.active);
}

afterEach(closeAll);

describe('web pane tabs', () => {
  it('opens a server on this machine as a local tab and an https page as a web tab, and shows the pane', () => {
    openWebView('http://localhost:5173/');
    openWebView('https://github.com/');
    expect(kinds()).toEqual(['local', 'web']);
    expect(webPaneSnapshot().shown).toBe(true);
    expect(activeTab()?.kind).toBe('web');
    expect(webPaneSnapshot().focus?.tab).toBe(webPaneSnapshot().active);
  });

  it('brings up the tab already at an address, where its page is now', () => {
    openWebView('https://github.com/');
    const first = webPaneSnapshot().active!;
    openWebView('https://example.com/');
    reportTab(first, { url: 'https://github.com/nodejs' });
    openWebView('https://github.com/nodejs');
    expect(kinds()).toEqual(['web', 'web']);
    expect(webPaneSnapshot().active).toBe(first);
  });

  it("brings up a server's local tab by its origin", () => {
    openWebView('http://localhost:5173/');
    const local = webPaneSnapshot().active!;
    reportTab(local, { url: 'http://localhost:5173/about' });
    openWebView('https://github.com/');
    openLocalServer('http://localhost:5173/');
    expect(webPaneSnapshot().active).toBe(local);
    openLocalServer('http://localhost:3000/');
    expect(kinds()).toEqual(['local', 'web', 'local']);
  });

  it('starts the preview of the same code again in its own tab', () => {
    openPreview({ url: 'preview://a/', previewId: 'a', code: '<p>x</p>' });
    const tab = activeTab()!;
    openWebView('https://github.com/');
    openPreview({ url: 'preview://b/', previewId: 'b', code: '<p>x</p>' });
    expect(kinds()).toEqual(['preview', 'web']);
    const again = activeTab()!;
    expect(again.id).toBe(tab.id);
    expect(again.kind === 'preview' && again.src).toBe('preview://b/');
    expect(again.kind === 'preview' && tab.kind === 'preview' && again.mount).toBe(1);
  });

  // Mutation: closing the oldest tab whatever its place closes the tab in front when it is the oldest.
  it(`keeps ${TAB_CAP} tabs: one more closes the oldest that is not in front`, () => {
    for (let index = 0; index < TAB_CAP; index += 1) openWebView(`https://example.com/${index}`);
    const oldest = webPaneSnapshot().tabs[0]!.id;
    openWebView('https://example.com/0');
    expect(webPaneSnapshot().active).toBe(oldest);
    openWebView('https://example.com/new');
    const tabs = webPaneSnapshot().tabs;
    expect(tabs).toHaveLength(TAB_CAP);
    expect(tabs.some((tab) => tab.id === oldest)).toBe(true);
    expect(tabs.some((tab) => tab.kind === 'web' && tab.src === 'https://example.com/1')).toBe(false);
  });

  it('closing the tab in front brings up its neighbour; closing the last hides and clears the pane', () => {
    openWebView('https://a.example/');
    openWebView('https://b.example/');
    openWebView('https://c.example/');
    const [a, b, c] = webPaneSnapshot().tabs.map((tab) => tab.id);
    activateTab(b!);
    closeTab(b!);
    expect(webPaneSnapshot().active).toBe(c);
    closeTab(c!);
    expect(webPaneSnapshot().active).toBe(a);
    closeTab(a!);
    expect(webPaneSnapshot()).toMatchObject({ tabs: [], active: null, shown: false });
  });

  // Mutation: the pane draws the pages of its held tabs while it slides away → this fails.
  it('is wired so: a closed tab’s page goes at once, the last one too, while the pane slides away with its tab row', () => {
    openWebView('https://a.example/');
    const held = webPaneSnapshot();
    closeTab(held.tabs[0]!.id);
    // The live pane has no tab once the last one closed; only the row it held is drawn while it goes.
    expect(webPaneSnapshot().tabs).toEqual([]);
    const pane = readFileSync(new URL('../ui/src/shell/web-pane.tsx', import.meta.url), 'utf8');
    expect(pane).toContain('const view = pane.tabs.length > 0 ? pane : held;');
    expect(pane).toContain('<TabStrip pane={view} mac={mac} waiting={waiting} />');
    expect(pane).toContain('{pane.tabs.map((tab) => (');
    expect(pane).toContain('active={tab.id === pane.active}');
    expect(pane).not.toContain('view.tabs.map');
    expect(pane.split('<TabPage')).toHaveLength(2);
    // The focus the page held goes to the composer, as it did while the page stayed for the slide.
    expect(pane).toContain('closedLast.current = pane.tabs.length === 0 && held.tabs.length > 0;');
    expect(pane).toContain('const dropped = closedLast.current && document.activeElement === document.body;');
    expect(pane).toContain('if (dropped || aside.current?.contains(document.activeElement) === true) focusMain();');
  });

  it('keeps tabs alive while the pane hides', () => {
    openWebView('https://github.com/');
    setPaneShown(false);
    expect(webPaneSnapshot()).toMatchObject({ shown: false });
    expect(kinds()).toEqual(['web']);
  });

  it("turns an empty tab into the page typed, starts a tab of the same kind again, opens another kind's tab", () => {
    openEmptyTab();
    const id = webPaneSnapshot().active!;
    navigateTab(id, 'http://localhost:5173/');
    expect(activeTab()).toMatchObject({ id, kind: 'local', src: 'http://localhost:5173/', mount: 0 });
    navigateTab(id, 'http://localhost:3000/');
    expect(activeTab()).toMatchObject({ id, kind: 'local', src: 'http://localhost:3000/', mount: 1 });
    navigateTab(id, 'https://github.com/');
    expect(kinds()).toEqual(['local', 'web']);
    expect(activeTab()?.id).not.toBe(id);
  });

  it('dropAgentTabs removes agent tabs, clears early state and active key guard, and preserves user tabs', () => {
    const TICKET_A = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const TICKET_B = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
    const added: string[] = [];
    const removed: string[] = [];
    const prevWindow = globalThis.window;
    const fakeWindow = {
      postMessage: () => undefined,
      addEventListener: (name: string) => added.push(name),
      removeEventListener: (name: string) => removed.push(name),
    };
    (globalThis as unknown as { window: unknown }).window = fakeWindow;
    try {
      openWebView('https://github.com/');
      const userId = webPaneSnapshot().active!;
      applyAgentTabMessage({ type: 'open', ticket: TICKET_A, conv: 'conv-1', mode: 'work' });
      // Stash an early message for a not-yet-opened ticket and arm keyGuard via focus.
      applyAgentTabMessage({ type: 'front', ticket: TICKET_B, conv: 'conv-2' });
      const unregister = registerAgentFocus(TICKET_A, { focus: () => true });
      applyAgentTabMessage({ type: 'focus', ticket: TICKET_A, id: 'focus-1' });
      expect(added).toEqual(['keydown', 'keypress', 'keyup', 'beforeinput']);

      dropAgentTabs();
      unregister();
      expect(removed).toEqual(['keydown', 'keypress', 'keyup', 'beforeinput']);
      expect(kinds()).toEqual(['web']);
      expect(webPaneSnapshot().active).toBe(userId);
      expect(webPaneSnapshot().agents).toEqual({});

      // Because early messages were cleared, opening TICKET_B later does not auto-front even on its screen conversation.
      setScreenConversation('conv-2');
      setPaneShown(false);
      applyAgentTabMessage({ type: 'open', ticket: TICKET_B, conv: 'conv-2', mode: 'chat' });
      expect(webPaneSnapshot().shown).toBe(false);
      dropAgentTabs();
      setScreenConversation(null);
      expect(kinds()).toEqual(['web']);
    } finally {
      (globalThis as unknown as { window: unknown }).window = prevWindow;
    }
  });

  it('paneToggleTooltip reflects shown state and platform keys', () => {
    expect(paneToggleTooltip(false, true)).toBe('Show Peek (⌥⌘B)');
    expect(paneToggleTooltip(true, true)).toBe('Hide Peek (⌥⌘B)');
    expect(paneToggleTooltip(false, false)).toBe('Show Peek (Ctrl+Alt+B)');
    expect(paneToggleTooltip(true, false)).toBe('Hide Peek (Ctrl+Alt+B)');
  });

  it('peekCommands builds reactive Peek and agent browser commands', () => {
    const TICKET = 'cccccccccccccccccccccccccccccccc';
    // With empty pane, offers toggle (Show) + new-tab only.
    const empty = peekCommands({ pane: webPaneSnapshot(), waiting: new Set(), screen: null, mac: true });
    expect(empty.map((c) => c.id)).toEqual(['peek:toggle', 'peek:new-tab']);
    expect(empty[0]!.label).toBe(WEB.pane.show);
    expect(empty[0]!.shortcut).toBe('⌥ ⌘ B');

    // Non-mac shortcuts and close-tab when shown with an active tab.
    openWebView('https://example.com/');
    const withWeb = peekCommands({ pane: webPaneSnapshot(), waiting: new Set(), screen: null, mac: false });
    expect(withWeb.map((c) => c.id)).toEqual(['peek:toggle', 'peek:new-tab', 'peek:close-tab']);
    expect(withWeb[0]!.label).toBe(WEB.pane.hide);
    expect(withWeb[0]!.shortcut).toBe('Ctrl Alt B');
    expect(withWeb[2]!.shortcut).toBe('Ctrl W');

    // Screen conversation has a driving agent tab not currently active -> show + take-over + stop.
    applyAgentTabMessage({ type: 'open', ticket: TICKET, conv: 'conv-a', mode: 'work' });
    const driving = peekCommands({ pane: webPaneSnapshot(), waiting: new Set(), screen: 'conv-a', mac: true });
    expect(driving.map((c) => c.id)).toEqual([
      'peek:toggle',
      'peek:new-tab',
      'peek:close-tab',
      'peek:agent-show',
      'peek:agent-take',
      'peek:agent-stop',
    ]);
    expect(driving.find((c) => c.id === 'peek:agent-take')?.label).toBe(BROWSER.commands.takeOver);

    // Waiting conversation (`asking`): no take-over, still offers show + stop.
    const asking = peekCommands({
      pane: webPaneSnapshot(),
      waiting: new Set(['conv-a']),
      screen: 'conv-a',
      mac: true,
    });
    expect(asking.map((c) => c.id)).toEqual([
      'peek:toggle',
      'peek:new-tab',
      'peek:close-tab',
      'peek:agent-show',
      'peek:agent-stop',
    ]);

    // User took over and agent tab is active -> no agent-show, offers hand-back + stop.
    const agentTab = webPaneSnapshot().tabs.find((t) => t.kind === 'agent')!;
    activateTab(agentTab.id);
    applyAgentTabMessage({
      type: 'state',
      ticket: TICKET,
      state: 'user',
      action: null,
      busy: false,
      outcome: null,
    });
    const taken = peekCommands({ pane: webPaneSnapshot(), waiting: new Set(), screen: 'conv-a', mac: true });
    expect(taken.map((c) => c.id)).toEqual([
      'peek:toggle',
      'peek:new-tab',
      'peek:close-tab',
      'peek:agent-take',
      'peek:agent-stop',
    ]);
    expect(taken.find((c) => c.id === 'peek:agent-take')?.label).toBe(BROWSER.commands.handBack);

    // Stopped -> neither take-over nor stop.
    applyAgentTabMessage({
      type: 'state',
      ticket: TICKET,
      state: 'stopped',
      action: null,
      busy: false,
      outcome: null,
    });
    const stopped = peekCommands({ pane: webPaneSnapshot(), waiting: new Set(), screen: 'conv-a', mac: true });
    expect(stopped.map((c) => c.id)).toEqual(['peek:toggle', 'peek:new-tab', 'peek:close-tab']);
    dropAgentTabs();
  });

  it('wires data-shown, data-active-tab, and remote-control agent tab cleanup in web-pane.tsx', () => {
    const pane = readFileSync(new URL('../ui/src/shell/web-pane.tsx', import.meta.url), 'utf8');
    expect(pane).toContain("data-shown={shown ? '' : undefined}");
    expect(pane).toContain('data-active-tab={shown && pane.active !== null ? String(pane.active) : undefined}');
    expect(pane).toContain("if (command === 'close' && tabId !== undefined)");
    expect(pane).toContain("useRemoteSnapshot()?.active?.mode === 'remote-control'");
    expect(pane).toContain('if (isRemoteControl) dropAgentTabs();');
  });

  it('onWebCommand forwards bound tabId so a close closes the queried user tab even if an agent tab comes to the front', () => {
    const TICKET = 'cccccccccccccccccccccccccccccccc';
    const listeners: Array<(event: MessageEvent) => void> = [];
    const prevWindow = globalThis.window;
    const fakeWindow = {
      postMessage: () => undefined,
      addEventListener: (name: string, fn: (event: MessageEvent) => void) => {
        if (name === 'message') listeners.push(fn);
      },
      removeEventListener: (name: string, fn: (event: MessageEvent) => void) => {
        if (name === 'message') {
          const at = listeners.indexOf(fn);
          if (at !== -1) listeners.splice(at, 1);
        }
      },
    };
    Object.defineProperty(globalThis, 'window', { value: fakeWindow, configurable: true, writable: true });
    const received: Array<{ command: string; tabId?: number }> = [];
    const off = onWebCommand((command, tabId) => {
      received.push({ command, tabId });
      if (command === 'close' && tabId !== undefined && webPaneSnapshot().shown) closeTab(tabId);
    });
    try {
      setScreenConversation('conv-race');
      openWebView('https://docs.example/');
      const userTabId = webPaneSnapshot().active!;
      // An agent tab surfaces to the front before the close message bound to `userTabId` runs.
      applyAgentTabMessage({ type: 'open', ticket: TICKET, conv: 'conv-race', mode: 'work' });
      const agentTab = webPaneSnapshot().tabs.find((t) => t.kind === 'agent')!;
      activateTab(agentTab.id);
      expect(webPaneSnapshot().active).toBe(agentTab.id);

      for (const listener of listeners) {
        listener({
          source: fakeWindow,
          data: { type: 'mlx:web-command', command: 'close', tabId: userTabId },
        } as unknown as MessageEvent);
      }

      expect(received).toEqual([{ command: 'close', tabId: userTabId }]);
      expect(webPaneSnapshot().tabs.map((t) => t.id)).toEqual([agentTab.id]);
      expect(webPaneSnapshot().active).toBe(agentTab.id);
    } finally {
      dropAgentTabs();
      setScreenConversation(null);
      off();
      Object.defineProperty(globalThis, 'window', { value: prevWindow, configurable: true, writable: true });
    }
  });
});
