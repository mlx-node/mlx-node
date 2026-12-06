/**
 * Peek: the shell's docked pane of in-app pages, in tabs beside the main column. A link opens a web tab there instead
 * of the user's browser, a server on this machine a local tab, and a finished `html` or `svg` code block a preview tab.
 * Only the desktop app has `<webview>`; anywhere else a link opens as before and nothing opens here. Tabs live for the
 * window's life and are not kept.
 */

import { useSyncExternalStore } from 'react';

import { readLinkTarget } from './link-target';
import { originOf, tabKindOf } from './web-address';
import { isWebCommand, WEB_COMMAND_MESSAGE, WEB_PEEK_MESSAGE, type WebCommand } from './web-commands';

/** How a web page came to open: only a plain click with the Peek setting shows the one-time notice. */
export type PeekVia = 'click' | 'shift-click' | 'menu' | 'actions';

/**
 * One tab. A page tab's `<webview>` is mounted at `src` for the tab's life; `mount` changes when the page must start
 * again at a new `src` (an address the user typed, a preview of the same code asked again).
 */
export type WebTab =
  | { id: number; kind: 'web' | 'local'; src: string; mount: number; via: PeekVia }
  | { id: number; kind: 'preview'; src: string; mount: number; previewId: string; code: string }
  | { id: number; kind: 'empty' };

export type PageTab = Exclude<WebTab, { kind: 'empty' }>;

/** `loaded`: the last load finished; `failed`: it did not (a server that is down). */
export type TabStatus = 'loading' | 'loaded' | 'failed';

/** What a tab's page reported last: where it is now, its title (empty until it names itself), its last load. */
export interface TabMeta {
  url: string;
  title: string;
  status: TabStatus;
}

export interface WebPaneState {
  tabs: readonly WebTab[];
  active: number | null;
  /** The pane shows. Hidden, its tabs stay alive. */
  shown: boolean;
  meta: Readonly<Record<number, TabMeta>>;
  /** The tab whose page (or address field) takes the focus, with a serial that changes on every request. */
  focus: { tab: number; serial: number } | null;
}

/** A tab past this many closes the oldest one that is not in front. */
export const TAB_CAP = 6;

const EMPTY: WebPaneState = { tabs: [], active: null, shown: false, meta: {}, focus: null };

let state: WebPaneState = EMPTY;
let nextId = 0;
let serial = 0;
const listeners = new Set<() => void>();

function set(next: WebPaneState): void {
  state = next;
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot(): WebPaneState {
  return state;
}

function getShown(): boolean {
  return state.shown;
}

function getHasTabs(): boolean {
  return state.tabs.length > 0;
}

export function useWebPane(): WebPaneState {
  return useSyncExternalStore(subscribe, getSnapshot, () => EMPTY);
}

export function useWebPaneShown(): boolean {
  return useSyncExternalStore(subscribe, getShown, () => false);
}

export function useWebPaneHasTabs(): boolean {
  return useSyncExternalStore(subscribe, getHasTabs, () => false);
}

export function webPaneSnapshot(): WebPaneState {
  return state;
}

function focusOn(tab: number): WebPaneState['focus'] {
  serial += 1;
  return { tab, serial };
}

function freshMeta(url: string): TabMeta {
  return { url, title: '', status: 'loading' };
}

/** Where a page tab is now: what its page reported, else where it started. */
export function tabUrl(tab: WebTab, meta: WebPaneState['meta'] = state.meta): string {
  if (tab.kind === 'empty') return '';
  return meta[tab.id]?.url ?? tab.src;
}

function normalized(url: string): string {
  try {
    return new URL(url).href;
  } catch {
    return url;
  }
}

/** Adds `tab` in front and shows the pane. Past {@link TAB_CAP}, the oldest tab that was not in front goes. */
function add(tab: WebTab, meta: TabMeta): void {
  let tabs = [...state.tabs];
  const nextMeta = { ...state.meta, [tab.id]: meta };
  while (tabs.length >= TAB_CAP) {
    const behind = tabs.filter((each) => each.id !== state.active);
    const oldest = behind.reduce<WebTab | null>((min, each) => (min === null || each.id < min.id ? each : min), null);
    if (oldest === null) break;
    tabs = tabs.filter((each) => each.id !== oldest.id);
    delete nextMeta[oldest.id];
  }
  tabs.push(tab);
  set({ tabs, active: tab.id, shown: true, meta: nextMeta, focus: focusOn(tab.id) });
}

/** Brings a tab in front, shows the pane, and gives its page the focus. */
function bringUp(id: number, change: Partial<WebPaneState> = {}): void {
  set({ ...state, ...change, active: id, shown: true, focus: focusOn(id) });
}

/** Webview is defined at DOMContentLoaded, after the SPA's module script ran: ask at use, not at load. */
export function webViewAvailable(): boolean {
  return typeof customElements !== 'undefined' && customElements.get('webview') !== undefined;
}

/** Peek can show this address: an `https:` page or a server on this machine, in the desktop app. */
export function canPeek(url: string): boolean {
  return tabKindOf(url) !== null && webViewAvailable();
}

/**
 * Opens a web or local tab at `url`, or brings up the tab already there. An address Peek cannot show opens in the
 * browser.
 */
export function openWebView(url: string, options: { via?: PeekVia } = {}): void {
  const kind = tabKindOf(url);
  if (kind === null) {
    openInBrowser(url);
    return;
  }
  const href = normalized(url);
  const open = state.tabs.find(
    (tab) => (tab.kind === 'web' || tab.kind === 'local') && normalized(tabUrl(tab)) === href,
  );
  if (open !== undefined) {
    bringUp(open.id);
    return;
  }
  nextId += 1;
  add({ id: nextId, kind, src: href, mount: 0, via: options.via ?? 'actions' }, freshMeta(href));
}

/** A server a command printed: the local tab already on its origin comes up, else a new one opens at `url`. */
export function openLocalServer(url: string): void {
  const origin = originOf(url);
  const open = state.tabs.find((tab) => tab.kind === 'local' && originOf(tabUrl(tab)) === origin);
  if (origin !== null && open !== undefined) bringUp(open.id);
  else openWebView(url, { via: 'actions' });
}

/**
 * A code block running at MAIN's `preview://<id>/` address; the tab keeps the code for its Copy button. The same code
 * again brings up its tab and starts it again at the new address.
 */
export function openPreview(preview: { url: string; previewId: string; code: string }): void {
  const open = state.tabs.find((tab) => tab.kind === 'preview' && tab.code === preview.code);
  if (open !== undefined && open.kind === 'preview') {
    const restarted: WebTab = { ...open, src: preview.url, previewId: preview.previewId, mount: open.mount + 1 };
    bringUp(open.id, {
      tabs: state.tabs.map((tab) => (tab.id === open.id ? restarted : tab)),
      meta: { ...state.meta, [open.id]: { ...freshMeta(preview.url), title: state.meta[open.id]?.title ?? '' } },
    });
    return;
  }
  nextId += 1;
  add(
    { id: nextId, kind: 'preview', src: preview.url, mount: 0, previewId: preview.previewId, code: preview.code },
    freshMeta(preview.url),
  );
}

/** A new tab with nothing in it: its address field takes the focus. */
export function openEmptyTab(): void {
  nextId += 1;
  add({ id: nextId, kind: 'empty' }, { url: '', title: '', status: 'loaded' });
}

/**
 * The address field's Enter on tab `id`: a tab of the same kind (and an empty tab) starts again at `url`; another kind
 * opens a new tab.
 */
export function navigateTab(id: number, url: string): void {
  const kind = tabKindOf(url);
  const tab = state.tabs.find((each) => each.id === id);
  if (kind === null || tab === undefined || tab.kind === 'preview') return;
  const href = normalized(url);
  if (tab.kind !== 'empty' && tab.kind !== kind) {
    openWebView(href, { via: 'actions' });
    return;
  }
  const next: WebTab = { id, kind, src: href, mount: tab.kind === 'empty' ? 0 : tab.mount + 1, via: 'actions' };
  bringUp(id, {
    tabs: state.tabs.map((each) => (each.id === id ? next : each)),
    meta: { ...state.meta, [id]: freshMeta(href) },
  });
}

export function activateTab(id: number): void {
  if (!state.tabs.some((tab) => tab.id === id) || (state.active === id && state.shown)) return;
  set({ ...state, active: id, shown: true });
}

/**
 * Closes a tab. The tab in front goes to its right-hand neighbour (else its left), whose page takes the focus.
 * Closing the last tab hides the pane and clears it.
 */
export function closeTab(id: number): void {
  const at = state.tabs.findIndex((tab) => tab.id === id);
  if (at === -1) return;
  const tabs = state.tabs.filter((tab) => tab.id !== id);
  if (tabs.length === 0) {
    set(EMPTY);
    return;
  }
  const meta = { ...state.meta };
  delete meta[id];
  if (state.active !== id) {
    set({ ...state, tabs, meta });
    return;
  }
  const next = tabs[Math.min(at, tabs.length - 1)]!;
  set({ ...state, tabs, meta, active: next.id, focus: focusOn(next.id) });
}

/** A tab's page reports where it is, its title or how its load went. */
export function reportTab(id: number, change: Partial<TabMeta>): void {
  const was = state.meta[id];
  if (was === undefined) return;
  const next = { ...was, ...change };
  if (next.url === was.url && next.title === was.title && next.status === was.status) return;
  set({ ...state, meta: { ...state.meta, [id]: next } });
}

export function setPaneShown(shown: boolean): void {
  if (state.tabs.length === 0 || state.shown === shown) return;
  set({ ...state, shown });
}

/** ⌥⌘B and the title bar: hides or shows the pane; with no tab, opens an empty one. */
export function togglePane(): void {
  if (state.tabs.length === 0) {
    if (webViewAvailable()) openEmptyTab();
    return;
  }
  setPaneShown(!state.shown);
}

/** The user's browser: the window-open handler in MAIN hands every pop-up to it. */
export function openInBrowser(url: string): void {
  window.open(url, '_blank', 'noopener,noreferrer');
}

/** An anchor with this attribute gets the link bar on hover, and the shell routes its clicks through {@link takeLinkClick}. */
export const LINK_ACTIONS = { 'data-link-actions': '' } as const;
export const LINK_ACTIONS_SELECTOR = 'a[data-link-actions]';

/** The fields of a click that {@link takeLinkClick} reads: a React click and a DOM click both fit. */
export interface LinkClick {
  button: number;
  metaKey: boolean;
  ctrlKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
  preventDefault(): void;
}

function isWebLink(url: string): boolean {
  return url.startsWith('https://') || url.startsWith('http://');
}

/**
 * A click on a web link in the desktop app. ⌘ or Ctrl, and any button but the main one, are not taken: the anchor's
 * `target="_blank"` reaches MAIN's window-open handler, which opens the browser. ⇧ always peeks (an `http:` link that
 * is not on this machine goes to the browser). A plain or ⌥ click follows the Settings choice. ⇧ and ⌥ are taken even
 * when they open the browser: Chromium opens a new window on ⇧ and downloads the link on ⌥. Returns whether it took
 * the click.
 */
export function takeLinkClick(event: LinkClick, href: string): boolean {
  if (event.button !== 0 || event.metaKey || event.ctrlKey || !isWebLink(href) || !webViewAvailable()) return false;
  event.preventDefault();
  const peek = event.shiftKey || readLinkTarget() === 'peek';
  if (peek && tabKindOf(href) !== null) openWebView(href, { via: event.shiftKey ? 'shift-click' : 'click' });
  else openInBrowser(href);
  return true;
}

function windowMessage(event: MessageEvent): Record<string, unknown> | null {
  if (event.source !== window) return null;
  const data: unknown = event.data;
  return typeof data === 'object' && data !== null ? (data as Record<string, unknown>) : null;
}

/** A Peek shortcut pressed while a page has the focus, as the desktop preload posts it. Returns the unsubscribe. */
export function onWebCommand(listener: (command: WebCommand) => void): () => void {
  const onMessage = (event: MessageEvent): void => {
    const message = windowMessage(event);
    if (message?.type === WEB_COMMAND_MESSAGE && isWebCommand(message.command)) listener(message.command);
  };
  window.addEventListener('message', onMessage);
  return () => window.removeEventListener('message', onMessage);
}

/** Peek chosen in the native link menu, as the desktop preload posts it. Returns the unsubscribe. */
export function onWebPeek(listener: (url: string) => void): () => void {
  const onMessage = (event: MessageEvent): void => {
    const message = windowMessage(event);
    if (message?.type === WEB_PEEK_MESSAGE && typeof message.url === 'string' && tabKindOf(message.url) !== null) {
      listener(message.url);
    }
  };
  window.addEventListener('message', onMessage);
  return () => window.removeEventListener('message', onMessage);
}
