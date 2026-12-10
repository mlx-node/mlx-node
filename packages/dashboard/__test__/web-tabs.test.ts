/** Peek's tab store (`ui/src/lib/web-view.ts`): kinds, dedupe, the cap, closing, the address field's Enter. */

import { readFileSync } from 'node:fs';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import {
  activateTab,
  closeTab,
  navigateTab,
  openEmptyTab,
  openLocalServer,
  openPreview,
  openWebView,
  reportTab,
  setPaneShown,
  TAB_CAP,
  webPaneSnapshot,
} from '../ui/src/lib/web-view.js';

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
});
