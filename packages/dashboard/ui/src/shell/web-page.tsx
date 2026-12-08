import {
  AppWindow,
  ArrowLeft,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  Code,
  Compass,
  Globe,
  Lock,
  RotateCw,
  Search,
  Server,
  X,
} from 'lucide-react';
import {
  type KeyboardEvent,
  memo,
  type ReactElement,
  type ReactNode,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
} from 'react';
import { useNavigate } from 'react-router-dom';

import { CompactField } from '../components/arc-x/compact-field/compact-field';
import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { MiddleText } from '../components/arc-x/middle-text/middle-text';
import { NoticeLine } from '../components/arc-x/notice-line/notice-line';
import { Button } from '../components/arc/button/button';
import { CopyButton } from '../components/arc/copy-button/copy-button';
import { EmptyState } from '../components/arc/empty-state/empty-state';
import { SearchField } from '../components/arc/search-field/search-field';
import { Tooltip } from '../components/arc/tooltip/tooltip';
import { useBrowserInfo } from '../lib/browser-info';
import { BROWSER } from '../lib/browser-strings';
import { fill } from '../lib/chat-strings';
import { isMacPlatform } from '../lib/platform';
import { openPreviewInBrowser } from '../lib/preview';
import { hostLabel, parseAddress, tabKindOf } from '../lib/web-address';
import type { WebCommand } from '../lib/web-commands';
import { WEB, withKeys } from '../lib/web-strings';
import {
  type AgentLive,
  agentTabAction,
  closeTab,
  dismissAgentBlocked,
  navigateTab,
  openInBrowser,
  type PageTab,
  registerAgentFocus,
  reportTab,
  type WebTab,
} from '../lib/web-view';
import { AgentBar, AgentBlocked, agentView, focusTakeOver } from './agent-bar';
import styles from './web-pane.module.css';

/** What a tab uses of Electron's `<webview>`. Every method throws until `dom-ready`. */
interface WebviewElement extends HTMLElement {
  getURL(): string;
  getTitle(): string;
  canGoBack(): boolean;
  canGoForward(): boolean;
  goBack(): void;
  goForward(): void;
  reload(): void;
  stop(): void;
  findInPage(text: string, options?: { forward?: boolean; findNext?: boolean }): number;
  stopFindInPage(action: 'clearSelection' | 'keepSelection' | 'activateSelection'): void;
  openDevTools(): void;
  closeDevTools(): void;
  isDevToolsOpened(): boolean;
}

/**
 * React 19 drops an unknown attribute whose value is a boolean, and `@types/react` types this one as a boolean. Electron
 * reads it by presence, so it goes in as a string. Without it a pop-up never reaches main's window-open handler.
 */
const POPUPS = { allowpopups: 'true' } as unknown as { allowpopups: boolean };

/**
 * The session MAIN gives each kind; it decides from the address whatever this says, and the two agree. An agent tab
 * names only its ticket: MAIN gives it its conversation's own session.
 */
const PARTITIONS = { web: 'persist:web', local: 'persist:dev', preview: 'preview', agent: 'agent:' } as const;

function partitionOf(tab: PageTab): string {
  return tab.kind === 'agent' ? PARTITIONS.agent + tab.ticket : PARTITIONS[tab.kind];
}

/** A field the user may be typing in: the agent's keys must never land there. */
function isEditable(node: Element | null): node is HTMLElement {
  if (!(node instanceof HTMLElement)) return false;
  return (
    node.isContentEditable ||
    node instanceof HTMLInputElement ||
    node instanceof HTMLTextAreaElement ||
    node instanceof HTMLSelectElement
  );
}

/**
 * The key guard: while MAIN sends the agent's keys to a focused agent tab, the app's own key handlers hear none of
 * them. MAIN's keys go to whatever the window has focused, and the focus can move between the SPA's answer and the
 * keys; a key that lands outside the page is lost, never delivered to the app. Off at `key-done`, or after 2 s.
 */
const KEY_GUARD_MS = 2_000;
const GUARDED_EVENTS = ['keydown', 'keypress', 'keyup', 'beforeinput'] as const;
let keyGuard: { id: string; timer: ReturnType<typeof setTimeout> } | null = null;

function swallowKey(event: Event): void {
  event.preventDefault();
  event.stopImmediatePropagation();
}

function keyGuardOn(id: string): void {
  if (keyGuard === null) for (const name of GUARDED_EVENTS) window.addEventListener(name, swallowKey, true);
  else clearTimeout(keyGuard.timer);
  keyGuard = { id, timer: setTimeout(() => keyGuardOff(id), KEY_GUARD_MS) };
}

function keyGuardOff(id: string): void {
  if (keyGuard === null || keyGuard.id !== id) return;
  clearTimeout(keyGuard.timer);
  keyGuard = null;
  for (const name of GUARDED_EVENTS) window.removeEventListener(name, swallowKey, true);
}

/** Chromium net error codes a web tab words itself; the rest read as "did not answer". */
const ERR_TIMED_OUT = -7;
const ERR_CONNECTION_REFUSED = -102;
const ERR_NAME_NOT_RESOLVED = -105;
const ERR_INTERNET_DISCONNECTED = -106;
const ERR_CONNECTION_TIMED_OUT = -118;
const ERR_NAME_RESOLUTION_FAILED = -137;
/** A navigation that a newer one replaced: not a failure. */
const ERR_ABORTED = -3;

function failureText(code: number): string {
  if (code === ERR_INTERNET_DISCONNECTED) return WEB.failed.offline;
  if (code === ERR_NAME_NOT_RESOLVED || code === ERR_NAME_RESOLUTION_FAILED) return WEB.failed.notFound;
  if (code === ERR_CONNECTION_REFUSED) return WEB.failed.refused;
  if (code === ERR_TIMED_OUT || code === ERR_CONNECTION_TIMED_OUT) return WEB.failed.timedOut;
  if (code <= -200 && code > -300) return WEB.failed.certificate;
  return WEB.failed.other;
}

interface PageState {
  url: string;
  title: string;
  loading: boolean;
  canBack: boolean;
  canForward: boolean;
  /** The net error code of the main frame's last load, or null. */
  failure: number | null;
  /** The page's renderer went away; a new load starts it again. */
  crashed: boolean;
}

interface FindState {
  open: boolean;
  query: string;
  active: number;
  total: number;
}

const FIND_CLOSED: FindState = { open: false, query: '', active: 0, total: 0 };

/** Set once the first plain click that peeked showed its notice. */
const PEEK_NOTICE_KEY = 'mlx-node:peek-notice:v1';

function peekNoticeSeen(): boolean {
  try {
    return globalThis.localStorage?.getItem(PEEK_NOTICE_KEY) !== null;
  } catch {
    return true;
  }
}

function markPeekNoticeSeen(): void {
  try {
    globalThis.localStorage?.setItem(PEEK_NOTICE_KEY, '1');
  } catch {
    // Unstored, it shows again on the next plain click that peeks.
  }
}

/** A tab's commands, as the pane hands them on: from a key in the pane, or from MAIN for a key inside the page. */
export type TabRunner = (command: WebCommand) => void;

export interface TabPageProps {
  tab: WebTab;
  active: boolean;
  /** Changes each time this tab's page should take the focus. */
  focusSerial: number | null;
  /** The pane registers the tab in front as the one its keys go to. */
  register: (id: number, run: TabRunner | null) => void;
  /** An agent tab's state. */
  agent?: AgentLive;
  /** An agent tab's conversation waits on the user. */
  waiting?: boolean;
}

/** The text field of an address, with its error line below the toolbar. */
function AddressInput({
  initial,
  errorId,
  inputRef,
  onSubmit,
  onCancel,
  onBlur,
  error,
}: {
  initial: string;
  errorId: string;
  inputRef: (node: HTMLInputElement | null) => void;
  onSubmit: (text: string) => void;
  /** Escape; null: the field stays (an empty tab has nothing else to show). */
  onCancel: (() => void) | null;
  onBlur?: () => void;
  error: boolean;
}): ReactElement {
  const [text, setText] = useState(initial);
  return (
    <input
      ref={inputRef}
      className={styles.addressInput}
      type="text"
      inputMode="url"
      autoComplete="off"
      autoCapitalize="off"
      autoCorrect="off"
      spellCheck={false}
      aria-label={WEB.address}
      aria-invalid={error || undefined}
      aria-describedby={error ? errorId : undefined}
      placeholder={WEB.address}
      value={text}
      onChange={(event) => setText(event.target.value)}
      onKeyDown={(event) => {
        if (event.key === 'Enter') {
          event.preventDefault();
          onSubmit(text);
        } else if (event.key === 'Escape' && onCancel !== null) {
          event.preventDefault();
          event.stopPropagation();
          onCancel();
        }
      }}
      onBlur={onBlur}
    />
  );
}

/** Where Enter in a tab's address field goes. Returns false when the text opens nothing. */
function submitAddress(id: number, text: string): boolean {
  const target = parseAddress(text);
  if (target.kind === 'invalid') return false;
  if (target.kind === 'browser') openInBrowser(target.url);
  else navigateTab(id, target.url);
  return true;
}

function AddressError({ id, shown, mac }: { id: string; shown: boolean; mac: boolean }): ReactElement {
  return (
    <div className={styles.foldWrap} data-open={shown ? '' : undefined}>
      <div className={styles.foldInner} inert={!shown}>
        <p id={id} className={styles.addressError} role={shown ? 'alert' : undefined}>
          {mac ? WEB.addressInvalid.mac : WEB.addressInvalid.other}
        </p>
      </div>
    </div>
  );
}

/** A tab with no page yet: an address field and a line that says what it opens. */
function EmptyTabPage({ tab, active, focusSerial, register }: TabPageProps): ReactElement {
  const mac = isMacPlatform();
  const input = useRef<HTMLInputElement | null>(null);
  const errorId = useId();
  const [error, setError] = useState(false);

  useEffect(() => {
    if (focusSerial === null) return;
    input.current?.focus();
    input.current?.select();
  }, [focusSerial]);

  const run = useCallback(
    (command: WebCommand): void => {
      if (command === 'close') closeTab(tab.id);
      else if (command === 'address') {
        input.current?.focus();
        input.current?.select();
      }
    },
    [tab.id],
  );

  useEffect(() => {
    if (!active) return;
    register(tab.id, run);
    return () => register(tab.id, null);
  }, [active, register, run, tab.id]);

  return (
    <>
      <div className={styles.toolbar}>
        <AddressInput
          initial=""
          errorId={errorId}
          error={error}
          inputRef={(node) => {
            input.current = node;
          }}
          onSubmit={(text) => setError(!submitAddress(tab.id, text))}
          onCancel={null}
        />
      </div>
      <AddressError id={errorId} shown={error} mac={mac} />
      <div className={styles.stage}>
        <div className={styles.blank}>
          <EmptyState
            icon={<Globe size={22} strokeWidth={1.5} aria-hidden="true" />}
            title={WEB.empty.title}
            description={mac ? WEB.empty.description.mac : WEB.empty.description.other}
          />
        </div>
      </div>
    </>
  );
}

/** One page tab: a web page, a server on this machine, or a code block's preview. */
function PageTabPage({
  tab,
  active,
  focusSerial,
  register,
  agent,
  waiting = false,
}: TabPageProps & { tab: PageTab }): ReactElement {
  const kind = tab.kind;
  const isPreview = kind === 'preview';
  const isAgent = kind === 'agent';
  const via = kind === 'web' || kind === 'local' ? tab.via : null;
  const src = tab.src;
  const control = isAgent ? agentView(agent, waiting) : null;
  // The agent drives the tab: the user's back, forward, reload and pointer are held off the page.
  const locked = control === 'driving' || control === 'asking';
  const lockedRef = useRef(locked);
  lockedRef.current = locked;
  const barRef = useRef<HTMLDivElement | null>(null);
  const [pressNudge, setPressNudge] = useState(0);
  const mac = isMacPlatform();
  const navigate = useNavigate();
  const browser = useBrowserInfo();
  const openIn = fill(WEB.openIn, { browser: browser.name });
  const ref = useRef<WebviewElement | null>(null);
  // Bound by a callback ref, so its events attach once the element exists.
  const [element, setElement] = useState<WebviewElement | null>(null);
  const attach = useCallback((node: WebviewElement | null): void => {
    ref.current = node;
    setElement(node);
  }, []);
  const findRef = useRef<HTMLInputElement | null>(null);
  const addressRef = useRef<HTMLInputElement | null>(null);
  const ready = useRef(false);
  /**
   * A focus asked for before `dom-ready`: what held the focus right after the ask. The page takes the focus at
   * `dom-ready` only from that holder (or itself), never from a field the user moved to while it loaded.
   */
  const focusHolder = useRef<Element | null>(null);
  const errorId = useId();
  const [page, setPage] = useState<PageState>({
    url: src,
    title: '',
    loading: true,
    canBack: false,
    canForward: false,
    failure: null,
    crashed: false,
  });
  const [find, setFind] = useState<FindState>(FIND_CLOSED);
  const [editing, setEditing] = useState(false);
  // Each ask for the find field or the address field: they take the focus once they are rendered and reachable.
  const [findAsk, setFindAsk] = useState(0);
  const [editAsk, setEditAsk] = useState(0);
  const [addressError, setAddressError] = useState(false);
  const [googleDismissed, setGoogleDismissed] = useState(false);
  const [notice, setNotice] = useState(() => via === 'click' && !peekNoticeSeen());
  const [hadNotice] = useState(notice);

  useEffect(() => {
    if (notice) markPeekNoticeSeen();
  }, [notice]);

  const view = useCallback((): WebviewElement | null => (ready.current ? ref.current : null), []);

  useEffect(() => {
    if (focusSerial === null) return;
    ref.current?.focus();
    focusHolder.current = ready.current ? null : document.activeElement;
  }, [focusSerial]);

  useEffect(() => {
    if (element === null) return;
    const read = (change: Partial<PageState> = {}): void => {
      if (!ready.current) {
        setPage((was) => ({ ...was, ...change }));
        return;
      }
      setPage((was) => ({
        ...was,
        url: element.getURL(),
        // A page with no <title> reads as its address, which for a preview means nothing to the user.
        title: isPreview ? was.title : element.getTitle(),
        canBack: element.canGoBack(),
        canForward: element.canGoForward(),
        ...change,
      }));
    };
    const onReady = (): void => {
      ready.current = true;
      read();
      const holder = focusHolder.current;
      focusHolder.current = null;
      const active = document.activeElement;
      if (holder !== null && (active === holder || active === element)) element.focus();
    };
    const onStart = (): void => read({ loading: true, failure: null, crashed: false });
    const onStop = (): void => read({ loading: false });
    const onNavigate = (): void => {
      read();
      setGoogleDismissed(false);
      setFind((was) => ({ ...was, active: 0, total: 0 }));
    };
    const onTitle = (event: Event): void => {
      const { title, explicitSet } = event as Event & { title: string; explicitSet: boolean };
      read({ title: isPreview && !explicitSet ? '' : title });
    };
    const onFail = (event: Event): void => {
      const fail = event as Event & { errorCode: number; isMainFrame: boolean };
      if (fail.isMainFrame && fail.errorCode !== ERR_ABORTED) read({ loading: false, failure: fail.errorCode });
    };
    const onGone = (): void => read({ loading: false, crashed: true });
    // A field the user typed in keeps its focus: while the agent drives, the page takes it only by the agent's click.
    const onFocus = (event: Event): void => {
      const before = (event as FocusEvent).relatedTarget;
      if (lockedRef.current && before instanceof Element && isEditable(before)) before.focus({ preventScroll: true });
    };
    const onFound = (event: Event): void => {
      const { result } = event as Event & { result: { activeMatchOrdinal?: number; matches?: number } };
      if (result.matches === undefined) return;
      setFind((was) => ({ ...was, total: result.matches ?? 0, active: result.activeMatchOrdinal ?? 0 }));
    };
    const events: Array<[string, (event: Event) => void]> = [
      ['dom-ready', onReady],
      ['did-start-loading', onStart],
      ['did-stop-loading', onStop],
      ['did-navigate', onNavigate],
      ['did-navigate-in-page', onNavigate],
      ['page-title-updated', onTitle],
      ['did-fail-load', onFail],
      ['render-process-gone', onGone],
      ['focus', onFocus],
      ['found-in-page', onFound],
    ];
    for (const [name, listener] of events) element.addEventListener(name, listener);
    return () => {
      for (const [name, listener] of events) element.removeEventListener(name, listener);
    };
  }, [element, isPreview]);

  const crash = agent?.crash ?? 0;
  useEffect(() => {
    if (crash > 0) setPage((was) => ({ ...was, loading: false, crashed: true }));
  }, [crash]);

  const ticket = tab.kind === 'agent' ? tab.ticket : null;
  useEffect(() => {
    if (ticket === null) return;
    return registerAgentFocus(ticket, {
      // The agent's next key goes to this page only when the user is not typing in a field of the app.
      focus: (id) => {
        const element = ref.current;
        if (element === null || isEditable(document.activeElement)) return false;
        element.focus({ preventScroll: true });
        if (document.activeElement !== element) return false;
        keyGuardOn(id);
        return true;
      },
      keyDone: keyGuardOff,
    });
  }, [ticket]);

  const status = page.failure !== null || page.crashed ? 'failed' : page.loading ? 'loading' : 'loaded';
  useEffect(() => {
    reportTab(tab.id, { url: page.url, title: page.title, status });
  }, [tab.id, page.url, page.title, status]);

  const search = useCallback(
    (query: string, forward: boolean, step: boolean): void => {
      const element = view();
      if (element === null) return;
      if (query === '') {
        element.stopFindInPage('clearSelection');
        setFind((was) => ({ ...was, active: 0, total: 0 }));
        return;
      }
      // Electron's `findNext: true` starts a new search; a step to the next or previous match passes false.
      element.findInPage(query, { forward, findNext: !step });
    },
    [view],
  );

  const openFind = useCallback((): void => {
    setFind((was) => ({ ...was, open: true }));
    setFindAsk((n) => n + 1);
  }, []);

  useEffect(() => {
    if (findAsk === 0) return;
    findRef.current?.focus();
    findRef.current?.select();
  }, [findAsk]);

  const closeFind = useCallback((): void => {
    view()?.stopFindInPage('clearSelection');
    setFind(FIND_CLOSED);
    ref.current?.focus();
  }, [view]);

  const startEdit = useCallback((): void => {
    if (isPreview || isAgent) return;
    setEditing(true);
    setAddressError(false);
    setEditAsk((n) => n + 1);
  }, [isPreview, isAgent]);

  useEffect(() => {
    if (editAsk === 0) return;
    addressRef.current?.focus();
    addressRef.current?.select();
  }, [editAsk]);

  /** `toPage`: the page takes the focus back, as after Enter or Escape in a browser's address bar. */
  const endEdit = useCallback((toPage: boolean): void => {
    setEditing(false);
    setAddressError(false);
    if (toPage) ref.current?.focus();
  }, []);

  const run = useCallback(
    (command: WebCommand): void => {
      const element = view();
      if (locked && (command === 'back' || command === 'forward' || command === 'reload')) return;
      switch (command) {
        case 'back':
          if (!isPreview && element?.canGoBack()) element.goBack();
          return;
        case 'forward':
          if (!isPreview && element?.canGoForward()) element.goForward();
          return;
        case 'reload':
          element?.reload();
          // A game restarted from the toolbar hears its keys; left on the button, Space would press Reload again.
          if (isPreview) ref.current?.focus();
          return;
        case 'find':
          openFind();
          return;
        case 'find-next':
        case 'find-previous':
          if (!find.open) openFind();
          else search(find.query, command === 'find-next', true);
          return;
        case 'address':
          startEdit();
          return;
        case 'devtools':
          if (element === null || kind === 'web' || kind === 'agent') return;
          if (element.isDevToolsOpened()) element.closeDevTools();
          else element.openDevTools();
          return;
        case 'close':
          closeTab(tab.id);
          return;
        case 'toggle-pane':
          return;
      }
    },
    [find.open, find.query, isPreview, kind, locked, openFind, search, startEdit, tab.id, view],
  );

  useEffect(() => {
    if (!active) return;
    register(tab.id, run);
    return () => register(tab.id, null);
  }, [active, register, run, tab.id]);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key !== 'Escape' || event.defaultPrevented) return;
    if (find.open) {
      event.preventDefault();
      closeFind();
    }
  };

  const onFindKey = (event: KeyboardEvent<HTMLInputElement>): void => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    search(find.query, !event.shiftKey, true);
  };

  const onGoogle = kind === 'web' && hostLabel(page.url) === 'accounts.google.com';
  const openOutside = (): void => {
    if (tab.kind === 'preview') openPreviewInBrowser(tab.previewId);
    else if (tab.kind !== 'agent' || tabKindOf(page.url) !== null) openInBrowser(page.url);
  };
  const count =
    find.query === ''
      ? ''
      : find.total === 0
        ? WEB.noMatches
        : fill(WEB.matches, { n: find.active, total: find.total });

  let address: ReactNode;
  if (tab.kind === 'preview') {
    address = (
      <div className={styles.address} role="group" aria-label={WEB.address}>
        <span className={styles.addressText}>{WEB.preview.title}</span>
      </div>
    );
  } else if (tab.kind === 'agent') {
    const pill = (
      <div
        className={styles.address}
        role="group"
        aria-label={WEB.address}
        aria-disabled={locked || undefined}
        data-locked={locked ? '' : undefined}
      >
        {tabKindOf(page.url) === 'local' ? (
          <Server className={styles.addressIcon} size={14} strokeWidth={1.75} aria-hidden="true" />
        ) : (
          <Lock className={styles.addressIcon} size={14} strokeWidth={1.75} aria-hidden="true" />
        )}
        <MiddleText className={styles.addressText} text={page.url} title={locked ? undefined : page.url} />
      </div>
    );
    address = locked ? <Tooltip content={BROWSER.busyTab}>{pill}</Tooltip> : pill;
  } else if (editing) {
    address = (
      <AddressInput
        initial={page.url}
        errorId={errorId}
        error={addressError}
        inputRef={(node) => {
          addressRef.current = node;
        }}
        onSubmit={(text) => {
          if (submitAddress(tab.id, text)) endEdit(true);
          else setAddressError(true);
        }}
        onCancel={() => endEdit(true)}
        onBlur={() => endEdit(false)}
      />
    );
  } else {
    address = (
      <Tooltip content={withKeys(WEB.editAddress, WEB.keys.address, mac)}>
        <button type="button" className={styles.address} onClick={startEdit}>
          {kind === 'local' ? (
            <Server className={styles.addressIcon} size={14} strokeWidth={1.75} aria-hidden="true" />
          ) : (
            <Lock className={styles.addressIcon} size={14} strokeWidth={1.75} aria-hidden="true" />
          )}
          <MiddleText className={styles.addressText} text={page.url} title={page.url} />
        </button>
      </Tooltip>
    );
  }

  const local = kind === 'local';
  const busyTip = (tip: string): string => (locked ? BROWSER.busyTab : tip);
  const live = agent;
  const [blocked, setBlocked] = useState<{ url: string | null; serial: number } | null>(null);
  if (live !== undefined && live.blocked !== null && live.blocked !== blocked) setBlocked(live.blocked);
  const pageText = (text: string): string => (isAgent ? `${text} ${BROWSER.agentTold}` : text);
  const pageIcon = local ? (
    <Server size={22} strokeWidth={1.5} aria-hidden="true" />
  ) : isPreview ? (
    <AppWindow size={22} strokeWidth={1.5} aria-hidden="true" />
  ) : (
    <Globe size={22} strokeWidth={1.5} aria-hidden="true" />
  );
  return (
    <div className={styles.pageRoot} onKeyDown={onKeyDown}>
      <div className={styles.toolbar}>
        {isPreview ? null : (
          <>
            <IconButton
              label={WEB.back}
              tooltip={busyTip(withKeys(WEB.back, WEB.keys.back, mac))}
              icon={<ArrowLeft size={16} strokeWidth={1.75} />}
              disabled={locked || !page.canBack}
              onClick={() => run('back')}
            />
            <IconButton
              label={WEB.forward}
              tooltip={busyTip(withKeys(WEB.forward, WEB.keys.forward, mac))}
              icon={<ArrowRight size={16} strokeWidth={1.75} />}
              disabled={locked || !page.canForward}
              onClick={() => run('forward')}
            />
          </>
        )}
        {page.loading ? (
          <IconButton
            label={WEB.stop}
            tooltip={busyTip(WEB.stop)}
            icon={<X size={16} strokeWidth={1.75} />}
            disabled={locked}
            onClick={() => view()?.stop()}
          />
        ) : (
          <IconButton
            label={WEB.reload}
            tooltip={busyTip(withKeys(WEB.reload, WEB.keys.reload, mac))}
            icon={<RotateCw size={16} strokeWidth={1.75} />}
            disabled={locked}
            onClick={() => run('reload')}
          />
        )}
        {address}
        <IconButton
          label={WEB.find}
          tooltip={withKeys(WEB.find, WEB.keys.find, mac)}
          icon={<Search size={16} strokeWidth={1.75} />}
          aria-pressed={find.open}
          onClick={() => (find.open ? closeFind() : openFind())}
        />
        {kind === 'web' || kind === 'agent' ? null : (
          <IconButton
            label={WEB.devtools}
            tooltip={withKeys(WEB.devtools, WEB.keys.devtools, mac)}
            icon={<Code size={16} strokeWidth={1.75} />}
            onClick={() => run('devtools')}
          />
        )}
        {tab.kind === 'preview' ? (
          <Tooltip content={WEB.preview.copyCode}>
            <span>
              <CopyButton value={tab.code} label={WEB.preview.copyCode} iconOnly variant="plain" />
            </span>
          </Tooltip>
        ) : (
          <Tooltip content={WEB.copyLink}>
            <span>
              <CopyButton value={page.url} label={WEB.copyLink} iconOnly variant="plain" />
            </span>
          </Tooltip>
        )}
        <Tooltip content={openIn}>
          <Button variant="ghost" size="sm" aria-label={openIn} onClick={openOutside}>
            {browser.icon === null ? (
              <Compass size={16} strokeWidth={1.75} aria-hidden="true" />
            ) : (
              <img className={styles.appIcon} src={browser.icon} alt="" />
            )}
            <span className={styles.browserName}>{browser.name}</span>
          </Button>
        </Tooltip>
      </div>
      {isPreview || isAgent ? null : <AddressError id={errorId} shown={editing && addressError} mac={mac} />}
      {live !== undefined && control !== null ? (
        <AgentBar
          view={control}
          live={live}
          nudge={live.nudge + pressNudge}
          rootRef={barRef}
          onTakeOver={() => {
            agentTabAction(tab.id, 'take-over');
            ref.current?.focus();
          }}
          onHandBack={() => agentTabAction(tab.id, 'hand-back')}
          onStop={() => agentTabAction(tab.id, 'stop')}
        />
      ) : null}
      {tab.kind === 'agent' && blocked !== null ? (
        <AgentBlocked
          url={blocked.url}
          mode={tab.mode}
          mac={mac}
          open={live !== undefined && live.blocked !== null}
          browser={openIn}
          onOpen={() => {
            if (blocked.url !== null) openInBrowser(blocked.url);
          }}
          onDismiss={() => dismissAgentBlocked(tab.id)}
        />
      ) : null}
      {hadNotice ? (
        <div className={styles.foldWrap} data-open={notice ? '' : undefined}>
          <div className={styles.foldInner} inert={!notice}>
            <div className={styles.peekNotice}>
              <p className={styles.peekText} role="status">
                {WEB.peekNotice.text}{' '}
                <span className={styles.peekHint}>
                  {fill(mac ? WEB.peekNotice.hint.mac : WEB.peekNotice.hint.other, { browser: browser.name })}
                </span>
              </p>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => {
                  setNotice(false);
                  void navigate('/settings');
                }}
              >
                {WEB.peekNotice.settings}
              </Button>
              <Button variant="ghost" size="sm" onClick={() => setNotice(false)}>
                {WEB.peekNotice.gotIt}
              </Button>
            </div>
          </div>
        </div>
      ) : null}
      <div className={styles.foldWrap} data-open={find.open ? '' : undefined}>
        <div className={styles.foldInner} inert={!find.open}>
          <div className={styles.find}>
            <CompactField className={styles.findField}>
              <SearchField
                ref={findRef}
                label={WEB.find}
                placeholder={WEB.find}
                value={find.query}
                onValueChange={(query) => {
                  setFind((was) => ({ ...was, query }));
                  search(query, true, false);
                }}
                onKeyDown={onFindKey}
              />
            </CompactField>
            <span className={styles.count} aria-live="polite">
              {count}
            </span>
            <IconButton
              label={WEB.findPrevious}
              icon={<ChevronUp size={16} strokeWidth={1.75} />}
              disabled={find.total === 0}
              onClick={() => search(find.query, false, true)}
            />
            <IconButton
              label={WEB.findNext}
              icon={<ChevronDown size={16} strokeWidth={1.75} />}
              disabled={find.total === 0}
              onClick={() => search(find.query, true, true)}
            />
            <IconButton label={WEB.findClose} icon={<X size={16} strokeWidth={1.75} />} onClick={closeFind} />
          </div>
        </div>
      </div>
      {onGoogle && !googleDismissed ? (
        <div className={styles.notice}>
          <NoticeLine
            tone="warning"
            text={WEB.googleSignIn}
            onClose={{ label: WEB.dismiss, run: () => setGoogleDismissed(true) }}
          />
        </div>
      ) : null}
      <div className={styles.stage}>
        <div className={styles.bar} data-loading={page.loading ? '' : undefined} aria-hidden="true" />
        <webview
          ref={attach}
          className={styles.page}
          src={src}
          partition={partitionOf(tab)}
          data-agent-ticket={ticket ?? undefined}
          {...POPUPS}
        />
        {locked ? (
          <div
            className={styles.agentShield}
            aria-hidden="true"
            onPointerDown={(event) => {
              event.preventDefault();
              if (control !== 'driving') return;
              focusTakeOver(barRef.current);
              setPressNudge((n) => n + 1);
            }}
          />
        ) : null}
        {page.crashed ? (
          <div className={styles.failed}>
            <EmptyState
              icon={pageIcon}
              title={WEB.crashedTitle}
              description={pageText(WEB.crashed)}
              action={
                <div className={styles.actions}>
                  <Button variant="secondary" size="sm" onClick={() => ref.current?.reload()}>
                    {WEB.reloadPage}
                  </Button>
                  <Button variant="ghost" size="sm" onClick={() => closeTab(tab.id)}>
                    {WEB.pane.closeTab}
                  </Button>
                </div>
              }
            />
          </div>
        ) : page.failure !== null ? (
          <div className={styles.failed}>
            <EmptyState
              icon={pageIcon}
              title={
                local
                  ? fill(WEB.local.failedTitle, { host: hostLabel(page.url) })
                  : isPreview
                    ? WEB.preview.failedTitle
                    : WEB.failedTitle
              }
              description={pageText(
                local ? WEB.local.failed : isPreview ? WEB.preview.failed : failureText(page.failure),
              )}
              action={
                <div className={styles.actions}>
                  {locked ? null : (
                    <Button variant="secondary" size="sm" onClick={() => run('reload')}>
                      {WEB.retry}
                    </Button>
                  )}
                  <Button variant="ghost" size="sm" onClick={openOutside}>
                    {local ? openIn : WEB.openInBrowser}
                  </Button>
                </div>
              }
            />
          </div>
        ) : null}
      </div>
    </div>
  );
}

/**
 * One tab's page, toolbar and bars. Mounted for the tab's life: a tab behind the one in front stays alive, hidden and
 * out of reach, so its page keeps its state.
 */
export const TabPage = memo(function TabPage(props: TabPageProps): ReactElement {
  const { tab, active } = props;
  return (
    <div
      className={styles.tabPage}
      role="tabpanel"
      id={tabPanelId(tab.id)}
      aria-labelledby={tabButtonId(tab.id)}
      data-active={active ? '' : undefined}
      inert={!active}
    >
      {tab.kind === 'empty' ? <EmptyTabPage {...props} /> : <PageTabPage {...props} tab={tab} />}
    </div>
  );
});

export function tabPanelId(id: number): string {
  return `web-tab-panel-${id}`;
}

export function tabButtonId(id: number): string {
  return `web-tab-${id}`;
}
