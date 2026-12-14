/**
 * Peek: the shell's docked pane of in-app pages, in tabs beside the main column. A link opens a web tab there instead
 * of the user's browser, a server on this machine a local tab, and a finished `html` or `svg` code block a preview tab.
 * The agent's browser tools drive agent tabs, which MAIN opens, drives and closes. Only the desktop app has
 * `<webview>`; anywhere else a link opens as before and nothing opens here. Tabs live for the window's life and are
 * not kept.
 */

import { useSyncExternalStore } from 'react';

import { readLinkTarget } from './link-target';
import { hostLabel, originOf, tabKindOf } from './web-address';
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
  | AgentTab
  | { id: number; kind: 'empty' };

/**
 * A tab the agent's browser tools drive. MAIN minted `ticket` for its `<webview>` and loads every page in it; the tab
 * never starts again at a new `src`. `conv`: the conversation whose agent drives it.
 */
export interface AgentTab {
  id: number;
  kind: 'agent';
  src: 'about:blank';
  mount: 0;
  ticket: string;
  conv: string;
  mode: 'chat' | 'work';
}

export type PageTab = Exclude<WebTab, { kind: 'empty' }>;

/** `loaded`: the last load finished; `failed`: it did not (a server that is down). */
export type TabStatus = 'loading' | 'loaded' | 'failed';

/** What a tab's page reported last: where it is now, its title (empty until it names itself), its last load. */
export interface TabMeta {
  url: string;
  title: string;
  status: TabStatus;
}

/** Who has an agent tab, as MAIN says: the agent, the user (Take over), nobody for this turn (Stop), or no turn. */
export type AgentTabState = 'driving' | 'user' | 'stopped' | 'idle';

export const AGENT_VERBS = ['open', 'read', 'click', 'type', 'pick', 'press', 'scroll', 'screenshot', 'back'] as const;
export type AgentVerb = (typeof AGENT_VERBS)[number];

/** The agent's step on its tab: `target` is the item's name, the host, the key or the option. */
export interface AgentAction {
  verb: AgentVerb;
  target: string | null;
}

/**
 * How MAIN says the step ended: `done` only for a step the page took; `unconfirmed` once its input went with no answer
 * that it took; `refused` and `failed` for one that did not go through.
 */
export type AgentOutcome = 'done' | 'refused' | 'unconfirmed' | 'failed';

/**
 * The agent bar's caption form of a step: present tense while it runs; past tense only once MAIN says the page took
 * it; a may-have once its input went with no answer; a did-not once it did not go through, or with no outcome.
 */
export function captionForm(busy: boolean, outcome: AgentOutcome | null): 'busy' | 'done' | 'maybe' | 'not' {
  if (busy) return 'busy';
  if (outcome === 'done') return 'done';
  return outcome === 'unconfirmed' ? 'maybe' : 'not';
}

export interface AgentLive {
  state: AgentTabState;
  /** The last step; null before the first. */
  action: AgentAction | null;
  /** The step runs now. */
  busy: boolean;
  /** How the last step ended; null while it runs. */
  outcome: AgentOutcome | null;
  /** An address MAIN did not open, until the user dismisses it: `url` to show, `exact` to open. */
  blocked: { url: string | null; exact: string | null; serial: number } | null;
  /** Changes on each key the page did not take because the agent drives. */
  nudge: number;
  /** Changes each time MAIN says the page crashed. */
  crash: number;
}

export interface WebPaneState {
  tabs: readonly WebTab[];
  active: number | null;
  /** The pane shows. Hidden, its tabs stay alive. */
  shown: boolean;
  meta: Readonly<Record<number, TabMeta>>;
  /** The tab whose page (or address field) takes the focus, with a serial that changes on every request. */
  focus: { tab: number; serial: number } | null;
  /** Each agent tab's state, by tab id. */
  agents: Readonly<Record<number, AgentLive>>;
}

/** A user's tab past this many closes the oldest user's tab that is not in front. Agent tabs are not counted. */
export const TAB_CAP = 6;

const EMPTY: WebPaneState = { tabs: [], active: null, shown: false, meta: {}, focus: null, agents: {} };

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

function userTabs(tabs: readonly WebTab[]): number {
  let n = 0;
  for (const tab of tabs) if (tab.kind !== 'agent') n += 1;
  return n;
}

/**
 * Adds `tab` in front and shows the pane. Past {@link TAB_CAP}, the oldest user's tab that was not in front goes; MAIN
 * alone closes agent tabs.
 */
function add(tab: WebTab, meta: TabMeta): void {
  let tabs = [...state.tabs];
  const nextMeta = { ...state.meta, [tab.id]: meta };
  while (userTabs(tabs) >= TAB_CAP) {
    const behind = tabs.filter((each) => each.id !== state.active && each.kind !== 'agent');
    const oldest = behind.reduce<WebTab | null>((min, each) => (min === null || each.id < min.id ? each : min), null);
    if (oldest === null) break;
    tabs = tabs.filter((each) => each.id !== oldest.id);
    delete nextMeta[oldest.id];
  }
  tabs.push(tab);
  set({ ...state, tabs, active: tab.id, shown: true, meta: nextMeta, focus: focusOn(tab.id) });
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
  if (kind === null || tab === undefined || tab.kind === 'preview' || tab.kind === 'agent') return;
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

function removeTab(id: number): void {
  const at = state.tabs.findIndex((tab) => tab.id === id);
  if (at === -1) return;
  const tabs = state.tabs.filter((tab) => tab.id !== id);
  if (tabs.length === 0) {
    set(EMPTY);
    return;
  }
  const meta = { ...state.meta };
  delete meta[id];
  const agents = { ...state.agents };
  delete agents[id];
  if (state.active !== id) {
    set({ ...state, tabs, meta, agents });
    return;
  }
  const next = tabs[Math.min(at, tabs.length - 1)]!;
  set({ ...state, tabs, meta, agents, active: next.id, focus: focusOn(next.id) });
}

/**
 * Closes a tab. The tab in front goes to its right-hand neighbour (else its left), whose page takes the focus.
 * Closing the last tab hides the pane and clears it. An agent tab tells MAIN first, which stops the agent's browsing.
 */
export function closeTab(id: number): void {
  const tab = state.tabs.find((each) => each.id === id);
  if (tab === undefined) return;
  if (tab.kind === 'agent') postAgentAction(tab.ticket, 'close');
  removeTab(id);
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

/** The agent tab of a conversation, or null. */
export function agentTabOf(conv: string, from: WebPaneState = state): AgentTab | null {
  for (const tab of from.tabs) if (tab.kind === 'agent' && tab.conv === conv) return tab;
  return null;
}

function agentTabByTicket(ticket: string): AgentTab | null {
  for (const tab of state.tabs) if (tab.kind === 'agent' && tab.ticket === ticket) return tab;
  return null;
}

/** The agent drives the tab: it is `driving` (the conversation may wait on a card meanwhile). */
export function agentDrives(live: AgentLive | undefined): boolean {
  return live?.state === 'driving';
}

function getAnyDriving(): boolean {
  for (const tab of state.tabs) if (tab.kind === 'agent' && agentDrives(state.agents[tab.id])) return true;
  return false;
}

const NO_CONVS: readonly string[] = [];
let drivingConvsCache: { state: WebPaneState; convs: readonly string[] } = { state: EMPTY, convs: NO_CONVS };

function getDrivingConvs(): readonly string[] {
  if (drivingConvsCache.state === state) return drivingConvsCache.convs;
  const convs: string[] = [];
  for (const tab of state.tabs) {
    if (tab.kind === 'agent' && agentDrives(state.agents[tab.id])) convs.push(tab.conv);
  }
  const next = convs.length === 0 ? NO_CONVS : convs;
  drivingConvsCache = { state, convs: next };
  return next;
}

/** Conversations whose agent tab is driven now, shown or not. */
export function useAgentDrivingConvs(): readonly string[] {
  return useSyncExternalStore(subscribe, getDrivingConvs, () => NO_CONVS);
}

/** Some agent tab is driven now, shown or not. */
export function useAgentDriving(): boolean {
  return useSyncExternalStore(subscribe, getAnyDriving, () => false);
}

/**
 * The host of the page a conversation's agent tab shows (`host:port`), `''` while it shows no web page, or null when
 * the conversation has no agent tab.
 */
export function useAgentTabHost(conv: string | null): string | null {
  const read = (): string | null => {
    const tab = conv === null ? null : agentTabOf(conv);
    if (tab === null) return null;
    const url = tabUrl(tab);
    return tabKindOf(url) === null ? '' : hostLabel(url);
  };
  return useSyncExternalStore(subscribe, read, () => null);
}

/** Brings a conversation's agent tab up and shows the pane; the focus stays where it is. */
export function showAgentTab(conv: string): void {
  const tab = agentTabOf(conv);
  if (tab !== null) set({ ...state, active: tab.id, shown: true });
}

/** The user dismissed the line of an address MAIN did not open. */
export function dismissAgentBlocked(id: number): void {
  const live = state.agents[id];
  if (live === undefined || live.blocked === null) return;
  set({ ...state, agents: { ...state.agents, [id]: { ...live, blocked: null } } });
}

/** The user's choices on an agent tab, as MAIN reads them. */
export type AgentTabAction = 'take-over' | 'hand-back' | 'stop' | 'close';

export const AGENT_TAB_MESSAGE = 'mlx:agent-tab';
export const AGENT_TAB_ACTION_MESSAGE = 'mlx:agent-tab-action';
export const AGENT_TAB_FOCUS_MESSAGE = 'mlx:agent-tab-focus';
/** Peek listens: MAIN holds an agent tab open until Peek of this document says so. */
export const AGENT_TAB_READY_MESSAGE = 'mlx:agent-tab-ready';

/** The desktop preload checks the shape again and hands it to MAIN; anywhere else nobody hears it. */
function postAgentAction(ticket: string, action: AgentTabAction): void {
  window.postMessage({ type: AGENT_TAB_ACTION_MESSAGE, ticket, action }, '*');
}

export function agentTabAction(id: number, action: Exclude<AgentTabAction, 'close'>): void {
  const tab = state.tabs.find((each) => each.id === id);
  if (tab !== undefined && tab.kind === 'agent') postAgentAction(tab.ticket, action);
}

/** What MAIN says about an agent tab, as the desktop preload posts it. */
export type AgentTabMessage =
  | { type: 'open'; ticket: string; conv: string; mode: 'chat' | 'work' }
  | { type: 'front'; ticket: string; conv: string }
  | {
      type: 'state';
      ticket: string;
      state: AgentTabState;
      action: AgentAction | null;
      busy: boolean;
      outcome: AgentOutcome | null;
    }
  | { type: 'close'; ticket: string }
  | {
      type: 'notice';
      ticket: string;
      notice: 'blocked' | 'key-blocked' | 'crashed';
      /** For display only: MAIN cuts a long one. */
      url: string | null;
      /** The address itself, the only one to open: null when `url` was cut. */
      exact: string | null;
    }
  | { type: 'focus'; ticket: string; id: string }
  | { type: 'key-done'; ticket: string; id: string };

const TICKET_CHARS = 32;
const CONV_MAX_CHARS = 128;
const TARGET_MAX_CHARS = 200;
/** MAIN cuts a longer address to 2,048 characters and adds `…`. */
const NOTICE_URL_MAX_CHARS = 2_049;
const FOCUS_ID_MAX_CHARS = 64;

function isTicket(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== TICKET_CHARS) return false;
  for (const ch of value) if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
  return true;
}

function isText(value: unknown, max: number): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= max;
}

function hasOnly(record: Record<string, unknown>, keys: readonly string[]): boolean {
  const own = Object.keys(record);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(record, key));
}

function readAction(value: unknown): AgentAction | null | undefined {
  if (value === null) return null;
  if (typeof value !== 'object' || Array.isArray(value)) return undefined;
  const record = value as Record<string, unknown>;
  if (!hasOnly(record, ['verb', 'target'])) return undefined;
  if (!(AGENT_VERBS as readonly unknown[]).includes(record.verb)) return undefined;
  if (record.target !== null && !isText(record.target, TARGET_MAX_CHARS)) return undefined;
  return { verb: record.verb as AgentVerb, target: record.target as string | null };
}

function readOutcome(value: unknown): AgentOutcome | null | undefined {
  if (value === null || value === 'done' || value === 'refused' || value === 'unconfirmed' || value === 'failed') {
    return value;
  }
  return undefined;
}

function readNoticeUrl(value: unknown): string | null | undefined {
  if (value === null) return null;
  if (!isText(value, NOTICE_URL_MAX_CHARS)) return undefined;
  return value.startsWith('https://') || value.startsWith('http://') ? value : undefined;
}

/** One message of MAIN's, with exactly its keys and values in range; else null. */
export function readAgentTabMessage(value: unknown): AgentTabMessage | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const r = value as Record<string, unknown>;
  if (!isTicket(r.ticket)) return null;
  const ticket = r.ticket;
  switch (r.type) {
    case 'open':
      if (!hasOnly(r, ['type', 'ticket', 'conv', 'mode']) || !isText(r.conv, CONV_MAX_CHARS)) return null;
      return r.mode === 'chat' || r.mode === 'work' ? { type: 'open', ticket, conv: r.conv, mode: r.mode } : null;
    case 'front':
      if (!hasOnly(r, ['type', 'ticket', 'conv']) || !isText(r.conv, CONV_MAX_CHARS)) return null;
      return { type: 'front', ticket, conv: r.conv };
    case 'state': {
      if (!hasOnly(r, ['type', 'ticket', 'state', 'action', 'busy', 'outcome']) || typeof r.busy !== 'boolean') {
        return null;
      }
      const tabState = r.state;
      if (tabState !== 'driving' && tabState !== 'user' && tabState !== 'stopped' && tabState !== 'idle') return null;
      const action = readAction(r.action);
      const outcome = readOutcome(r.outcome);
      if (action === undefined || outcome === undefined) return null;
      return { type: 'state', ticket, state: tabState, action, busy: r.busy, outcome };
    }
    case 'close':
      return hasOnly(r, ['type', 'ticket']) ? { type: 'close', ticket } : null;
    case 'notice': {
      if (!hasOnly(r, ['type', 'ticket', 'notice', 'url', 'exact'])) return null;
      const notice = r.notice;
      if (notice !== 'blocked' && notice !== 'key-blocked' && notice !== 'crashed') return null;
      const url = readNoticeUrl(r.url);
      const exact = readNoticeUrl(r.exact);
      if (url === undefined || exact === undefined || (exact !== null && exact !== url)) return null;
      return { type: 'notice', ticket, notice, url, exact };
    }
    case 'focus':
    case 'key-done':
      if (!hasOnly(r, ['type', 'ticket', 'id']) || !isText(r.id, FOCUS_ID_MAX_CHARS)) return null;
      return { type: r.type, ticket, id: r.id };
    default:
      return null;
  }
}

/** What an agent tab's page does with MAIN's focus ask: whether its `<webview>` took the focus. */
export interface AgentFocusHandler {
  focus(): boolean;
}

const focusHandlers = new Map<string, AgentFocusHandler>();

/**
 * The key guard: while MAIN sends the agent's keys to a focused agent tab, the app's own key handlers hear none of
 * them. MAIN's keys go to whatever the window has focused, and the focus can move between the page's answer and the
 * keys; a key that lands outside the page is lost, never delivered to the app. Off at MAIN's `key-done` for the same
 * ask, which MAIN sends after its last key, also when the tab has closed since. The cap is only for a `key-done` that
 * never comes: it is longer than MAIN's longest act (20 s).
 */
const KEY_GUARD_MAX_MS = 30_000;
const GUARDED_EVENTS = ['keydown', 'keypress', 'keyup', 'beforeinput'] as const;
let keyGuard: { id: string; timer: ReturnType<typeof setTimeout> } | null = null;

function swallowKey(event: Event): void {
  event.preventDefault();
  event.stopImmediatePropagation();
}

function keyGuardOn(id: string): void {
  if (keyGuard === null) for (const name of GUARDED_EVENTS) window.addEventListener(name, swallowKey, true);
  else clearTimeout(keyGuard.timer);
  keyGuard = { id, timer: setTimeout(() => keyGuardOff(id), KEY_GUARD_MAX_MS) };
}

function keyGuardOff(id: string): void {
  if (keyGuard === null || keyGuard.id !== id) return;
  clearTimeout(keyGuard.timer);
  keyGuard = null;
  for (const name of GUARDED_EVENTS) window.removeEventListener(name, swallowKey, true);
}

/** An agent tab's page answers MAIN's focus asks for its ticket. Returns the unregister. */
export function registerAgentFocus(ticket: string, handler: AgentFocusHandler): () => void {
  focusHandlers.set(ticket, handler);
  return () => {
    if (focusHandlers.get(ticket) === handler) focusHandlers.delete(ticket);
  };
}

/** The conversation the window shows now, or null: `front` brings its agent tab up only then. */
let screenConversation: string | null = null;

export function setScreenConversation(conv: string | null): void {
  screenConversation = conv;
}

/** Messages MAIN sent for a ticket the page has no tab for yet: the tab starts from them when `open` comes. */
const early = new Map<string, { live: AgentLive | null; front: boolean }>();
const EARLY_MAX = 8;

function freshLive(): AgentLive {
  return { state: 'driving', action: null, busy: true, outcome: null, blocked: null, nudge: 0, crash: 0 };
}

function keepEarly(ticket: string, change: { live?: AgentLive; front?: boolean }): void {
  const was = early.get(ticket) ?? { live: null, front: false };
  early.delete(ticket);
  early.set(ticket, { live: change.live ?? was.live, front: change.front ?? was.front });
  while (early.size > EARLY_MAX) early.delete(early.keys().next().value!);
}

function setLive(id: number, live: AgentLive): void {
  set({ ...state, agents: { ...state.agents, [id]: live } });
}

/** Brings the tab up and shows the pane when its conversation is the one on screen; never moves the focus. */
function front(tab: AgentTab): void {
  if (tab.conv !== screenConversation) return;
  if (state.active === tab.id && state.shown) return;
  set({ ...state, active: tab.id, shown: true, focus: null });
}

/** Applies one message of MAIN's to the tabs. The focus ask and its end go to the tab's page. */
export function applyAgentTabMessage(message: AgentTabMessage): void {
  if (message.type === 'open') {
    if (agentTabByTicket(message.ticket) !== null) return;
    const kept = early.get(message.ticket);
    early.delete(message.ticket);
    nextId += 1;
    const tab: AgentTab = {
      id: nextId,
      kind: 'agent',
      src: 'about:blank',
      mount: 0,
      ticket: message.ticket,
      conv: message.conv,
      mode: message.mode,
    };
    set({
      ...state,
      tabs: [...state.tabs, tab],
      active: state.active ?? tab.id,
      meta: { ...state.meta, [tab.id]: freshMeta(tab.src) },
      agents: { ...state.agents, [tab.id]: kept?.live ?? freshLive() },
    });
    if (kept?.front === true) front(tab);
    return;
  }
  const tab = agentTabByTicket(message.ticket);
  switch (message.type) {
    case 'front':
      if (tab === null) keepEarly(message.ticket, { front: true });
      else if (tab.conv === message.conv) front(tab);
      return;
    case 'state': {
      const was =
        tab === null ? (early.get(message.ticket)?.live ?? freshLive()) : (state.agents[tab.id] ?? freshLive());
      const live = {
        ...was,
        state: message.state,
        action: message.action,
        busy: message.busy,
        outcome: message.outcome,
      };
      if (tab === null) keepEarly(message.ticket, { live });
      else setLive(tab.id, live);
      return;
    }
    case 'close':
      early.delete(message.ticket);
      if (tab !== null) removeTab(tab.id);
      return;
    case 'notice': {
      if (tab === null) return;
      const was = state.agents[tab.id] ?? freshLive();
      if (message.notice === 'blocked') {
        setLive(tab.id, {
          ...was,
          blocked: { url: message.url, exact: message.exact, serial: (was.blocked?.serial ?? 0) + 1 },
        });
      } else if (message.notice === 'key-blocked') {
        setLive(tab.id, { ...was, nudge: was.nudge + 1 });
      } else {
        setLive(tab.id, { ...was, crash: was.crash + 1 });
      }
      return;
    }
    case 'focus': {
      const ok = tab !== null && focusHandlers.get(message.ticket)?.focus() === true;
      if (ok) keyGuardOn(message.id);
      window.postMessage({ type: AGENT_TAB_FOCUS_MESSAGE, ticket: message.ticket, id: message.id, ok }, '*');
      return;
    }
    case 'key-done':
      keyGuardOff(message.id);
      return;
  }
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
export function onWebCommand(listener: (command: WebCommand, tabId?: number) => void): () => void {
  const onMessage = (event: MessageEvent): void => {
    const message = windowMessage(event);
    if (message?.type !== WEB_COMMAND_MESSAGE || !isWebCommand(message.command)) return;
    const tabId = typeof message.tabId === 'number' && Number.isInteger(message.tabId) ? message.tabId : undefined;
    listener(message.command, tabId);
  };
  window.addEventListener('message', onMessage);
  return () => window.removeEventListener('message', onMessage);
}

/** Every agent tab leaves the pane; early messages and any active key guard are cleared, and focus moves nowhere. */
export function dropAgentTabs(): void {
  early.clear();
  if (keyGuard !== null) keyGuardOff(keyGuard.id);
  const tabs = state.tabs.filter((tab) => tab.kind !== 'agent');
  if (tabs.length === state.tabs.length) return;
  if (tabs.length === 0) {
    set(EMPTY);
    return;
  }
  const meta = { ...state.meta };
  for (const tab of state.tabs) if (tab.kind === 'agent') delete meta[tab.id];
  const kept = (id: number | undefined): boolean => tabs.some((tab) => tab.id === id);
  set({
    ...state,
    tabs,
    meta,
    agents: {},
    active: kept(state.active ?? undefined) ? state.active : tabs.at(-1)!.id,
    focus: kept(state.focus?.tab) ? state.focus : null,
  });
}

/**
 * MAIN's messages about agent tabs, as the desktop preload posts them; MAIN hears that Peek listens. Returns the
 * unsubscribe, for Peek's unmount (`/welcome` has no shell): the agent tabs go with it, as their guests went with its
 * `<webview>`s, MAIN retires them unheard, and a ticket never attaches twice.
 */
export function onAgentTab(listener: (message: AgentTabMessage) => void): () => void {
  const onMessage = (event: MessageEvent): void => {
    const message = windowMessage(event);
    if (message?.type !== AGENT_TAB_MESSAGE) return;
    const read = readAgentTabMessage(message.event);
    if (read !== null) listener(read);
  };
  window.addEventListener('message', onMessage);
  window.postMessage({ type: AGENT_TAB_READY_MESSAGE }, '*');
  return () => {
    window.removeEventListener('message', onMessage);
    dropAgentTabs();
  };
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
