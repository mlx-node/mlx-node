import { AppWindow, ChevronDown, ChevronUp, Code, Compass, Globe, Search, Server, X } from 'lucide-react';
import {
  type KeyboardEvent,
  memo,
  type ReactElement,
  type ReactNode,
  type RefObject,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';
import { useLocation, useNavigate } from 'react-router-dom';

import { CompactField } from '../components/arc-x/compact-field/compact-field';
import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { NoticeLine } from '../components/arc-x/notice-line/notice-line';
import { Button } from '../components/arc/button/button';
import { CopyButton } from '../components/arc/copy-button/copy-button';
import { EmptyState } from '../components/arc/empty-state/empty-state';
import { SearchField } from '../components/arc/search-field/search-field';
import { Tooltip } from '../components/arc/tooltip/tooltip';
import { bookGeneration, subscribeBookChanged } from '../lib/book-changed';
import { useBrowserInfo } from '../lib/browser-info';
import { BROWSER } from '../lib/browser-strings';
import { fill } from '../lib/chat-strings';
import type { OnePasswordAccount } from '../lib/onepassword-types';
import { bookUsernames } from '../lib/password-book-calls';
import { makeOutcomeAt, makeOutcomes } from '../lib/peek-make-outcomes';
import { setTabGuest, useSignin, useSigninField } from '../lib/peek-signin';
import {
  onePasswordAccounts,
  peekCancel,
  peekClear,
  peekClearCancelled,
  peekFill,
  peekMake,
  peekMatchAgain,
  peekNever,
  peekNotNow,
  peekOffer,
  peekOpenOnePassword,
  peekPasskeySeen,
  peekSave,
  peekSearch,
  peekUpdate,
  removeFromBook,
} from '../lib/peek-signin-calls';
import {
  cancelOutFills,
  chooseFrame,
  chosenVault,
  clearsCancelledFill,
  codeForm,
  codeRideAfter,
  type FilledPick,
  flowKey,
  formGone,
  foundKey,
  foundLogin,
  type HintModel,
  hintModel,
  keyButtonModel,
  makeHeld,
  makeTarget,
  matchOrigins,
  menuCodeForm,
  neverHold,
  type NoticeAction,
  noticeModel,
  offerTakesLine,
  type OutFill,
  passkeyAsked,
  passkeyKey,
  passkeySheetModel,
  pickerModel,
  retryForm,
  ridesGrant,
  sameSignUpMenu,
  type SaveAction,
  saveAfter,
  type SaveKind,
  saveNoticeModel,
  type SaveStage,
  saveVaultChoices,
  searchModel,
  searchOrigin,
  searchUsernameAsks,
  searchWithUsernames,
  sendOutFill,
  settleOutFill,
  sheetAfter,
  sheetModel,
  type SheetStage,
  type SheetStep,
  type SignUpMenuModel,
  signUpMenuModel,
} from '../lib/peek-signin-view';
import type {
  PeekCode,
  PeekFieldAt,
  PeekForm,
  PeekLogin,
  PeekMakeResult,
  PeekMatch,
  PeekOffer,
  PeekPick,
  PeekSaveResult,
  PeekSearch,
  PeekSearchResult,
  PeekSnapshot,
} from '../lib/peek-types';
import { hostOs, isMacPlatform } from '../lib/platform';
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
import { AgentBar, AgentBlocked, agentView, focusBarAction, focusTakeOver } from './agent-bar';
import { PeekHint } from './peek-hint';
import { PeekKey } from './peek-key';
import { PeekNotice, PeekSaveNotice } from './peek-notice';
import { PeekSheet } from './peek-sheet';
import peekStyles from './peek-signin.module.css';
import { AgentAddress, PageAddress, PeekNav } from './peek-toolbar';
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
  /** The guest's `webContents` id: MAIN names a page's sign-in snapshot by it. */
  getWebContentsId(): number;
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

/** The approval sheet of one tab: the login, the frame it shows, and where it is. */
interface SheetState {
  guest: number;
  login: PeekLogin;
  /** A login search found: the person's fill only, once, and it joins no book. Null: a book login. */
  found: PeekSearchResult | null;
  form: PeekForm | null;
  /** `code-only`: the login's one-time code alone, into a code form. */
  step: SheetStep;
  stage: SheetStage;
}

/** The picker's search: what the person typed, the origin it asks about, and its answer (null while it runs). */
interface SearchState {
  query: string;
  origin: string;
  answer: PeekSearch | 'failed' | null;
}

/** Typing waits this long before it asks 1Password. */
const SEARCH_PAUSE_MS = 250;

/** The save line of one tab: the held login or the make it is about, its offer, and where it is. */
interface SaveState {
  /** The held login ({@link holdKey}) or the make this line is about. */
  key: string;
  guest: number;
  /** The page's main origin when the line began: its answer goes once the page shows another. */
  origin: string | null;
  offer: PeekOffer | null;
  stage: SaveStage;
  /** The chosen vault's key; null: the first. */
  vault: string | null;
  /** The held login's `until`, which names it to MAIN on Save or Update; null for a make. */
  until: number | null;
}

/** Names one held login: each submit MAIN holds has its own `until`. */
function holdKey(s: PeekSnapshot | null): string | null {
  const typed = s?.typed ?? null;
  return s === null || typed === null ? null : JSON.stringify([s.guest, typed.host, typed.username, typed.until]);
}

/**
 * Save and Make in one tab. A login MAIN holds for the page gets one offer; Save, Update, Not now and Never for this
 * site answer it, and Make a strong password starts from the sign-up menu. The page names the vault, the held login
 * and the frame, never a value: MAIN and the helper hold the password. The offer goes when MAIN drops the login (the
 * page left the site, or 2 minutes), and an answer when the page shows another origin. A save waits for its answer,
 * however long 1Password takes: once 1Password has it, it may save the login whatever the page does. A login held
 * meanwhile keeps its offer back until the person closed that answer, so the answer and the hold on Make stay. Make's
 * line is also kept by its form's origin and the page's main origin for the Control Panel page's life
 * ({@link makeOutcomes}): a page of any tab at that main origin shows it, and Make for that form there is held by it.
 */
function usePeekSave(signin: PeekSnapshot | null, tab: number) {
  const hold = holdKey(signin);
  const guest = signin?.guest ?? null;
  const mainOrigin = signin?.mainOrigin ?? null;
  const originRef = useRef(mainOrigin);
  originRef.current = mainOrigin;
  const [line, setLine] = useState<SaveState | null>(null);
  const outcomes = useSyncExternalStore(makeOutcomes.subscribe, makeOutcomes.list, makeOutcomes.list);
  /** Make's line at this main origin, whichever page of whichever tab started it. */
  const carried = makeOutcomeAt(outcomes, mainOrigin);
  const [accounts, setAccounts] = useState<Array<Pick<OnePasswordAccount, 'id' | 'label'>>>([]);
  /** Set past the held login's `until` when MAIN's hold ends. */
  const [now, setNow] = useState(0);
  /** Each offer, save and make: an answer to an older one is dropped. */
  const serial = useRef(0);
  const until = signin?.typed?.until ?? null;
  /** The held login whose offer waits for the line ({@link offerTakesLine}); null with none. */
  const waitingOffer = useRef<{ key: string; guest: number; until: number | null } | null>(null);

  const offer = (key: string, onGuest: number, heldUntil: number | null): void => {
    waitingOffer.current = null;
    serial.current += 1;
    const mine = serial.current;
    const origin = originRef.current;
    setLine({ key, guest: onGuest, origin, offer: null, stage: { phase: 'asking' }, vault: null, until: heldUntil });
    onePasswordAccounts().then(setAccounts, () => {});
    peekOffer(onGuest).then(
      (answer) => {
        if (serial.current === mine)
          setLine((was) => (was === null || was.key !== key ? was : { ...was, offer: answer }));
      },
      () => {},
    );
  };

  useEffect(() => {
    waitingOffer.current = null;
    if (hold === null || guest === null) return;
    if (carried === null && offerTakesLine(line, guest, mainOrigin, false)) offer(hold, guest, until);
    else waitingOffer.current = { key: hold, guest, until };
  }, [hold, guest, until]);

  useEffect(() => {
    const waiting = waitingOffer.current;
    if (waiting === null || waiting.guest !== guest || carried !== null) return;
    if (offerTakesLine(line, waiting.guest, mainOrigin, true)) offer(waiting.key, waiting.guest, waiting.until);
  }, [line, guest, mainOrigin, carried]);

  useEffect(() => {
    if (until === null) return;
    const timer = setTimeout(() => setNow(Date.now()), Math.max(0, until - Date.now()));
    return () => clearTimeout(timer);
  }, [until]);

  const close = (): void => {
    if (line !== null) makeOutcomes.close(line.key);
    setLine((was) => (was === null ? null : { ...was, stage: { phase: 'closed' } }));
  };

  const start = (
    kind: SaveKind,
    key: string,
    title: string,
    call: () => Promise<PeekSaveResult | PeekMakeResult>,
  ): void => {
    if (guest === null) return;
    serial.current += 1;
    const mine = serial.current;
    const settle = (stage: SaveStage): void => {
      if (serial.current !== mine) return;
      setLine((was) => (was === null || was.key !== key ? was : { ...was, stage }));
    };
    setLine((was) => ({
      key,
      guest,
      origin: originRef.current,
      offer: was?.key === key ? was.offer : null,
      stage: { phase: 'waiting', kind },
      vault: was?.key === key ? was.vault : null,
      until: was?.key === key ? was.until : null,
    }));
    // Make's line is kept by key whatever this page does meanwhile: a page started over in the tab reads it.
    const answer = (stage: SaveStage): void => {
      if (kind === 'make') makeOutcomes.settle(key, stage);
      settle(stage);
    };
    call().then(
      (result) => answer(saveAfter(kind, result, title)),
      // No answer is not a failure: 1Password may have saved what MAIN sent it.
      () => answer({ phase: 'unknown', kind }),
    );
  };

  /** True when the line's buttons went: Not now, or a Save or Update that started. */
  const onAction = (kind: SaveAction): boolean => {
    if (line === null || guest === null || line.guest !== guest) return false;
    const { offer, until: held } = line;
    if (kind === 'not-now') {
      if (held !== null) void peekNotNow({ guest, until: held }).catch(() => {});
      close();
      return true;
    }
    if (kind === 'save' && offer?.kind === 'save' && held !== null) {
      const chosen = chosenVault(saveVaultChoices(offer.vaults, accounts), line.vault);
      if (chosen === null) return false;
      const { account, vaultId } = chosen;
      start('save', line.key, '', () => peekSave({ guest, account, vaultId, until: held }));
      return true;
    }
    if (kind === 'update' && offer?.kind === 'update' && held !== null) {
      start('update', line.key, offer.title, () => peekUpdate({ guest, book: offer.book, until: held }));
      return true;
    }
    return false;
  };

  /** Make, for the page and form the open sign-up menu named. */
  const make = (menu: SignUpMenuModel): void => {
    if (guest === null || menu.guest !== guest) return;
    // One save at a time: MAIN would answer a second one busy, and the line would lose the first one's answer.
    if (line !== null && makeHeld(line, guest, mainOrigin)) return;
    const key = JSON.stringify(['make', tab, guest, serial.current + 1]);
    const { form } = menu;
    // A Make for this form and page that waits or whose answer was lost holds this one, whichever tab started it.
    if (!makeOutcomes.begin(form.origin, originRef.current, key)) return;
    start('make', key, '', async (): Promise<PeekMakeResult> => {
      const accounts = await onePasswordAccounts().catch(() => null);
      // Nothing went to MAIN, so nothing was saved.
      if (accounts === null) return { ok: false, code: 'failed' };
      const target = makeTarget(accounts);
      if (target === null) return { ok: false, code: 'not-found' };
      return peekMake({ guest, frame: form.frame, origin: form.origin, ...target });
    });
  };

  const shown = line !== null && line.guest === guest && (line.stage.phase === 'asking' || line.origin === mainOrigin);
  const own = shown
    ? saveNoticeModel({
        typed: line.key === hold ? (signin?.typed ?? null) : null,
        offer: line.offer,
        stage: line.stage,
        vault: line.vault,
        accounts,
        now,
      })
    : null;
  // With no line of its own shown, the page shows Make's line kept for its main origin.
  const kept =
    own !== null || carried === null
      ? null
      : saveNoticeModel({ typed: null, offer: null, stage: carried.stage, vault: null, accounts, now });
  return {
    notice: own ?? kept,
    onAction,
    onVault: (key: string): void => setLine((was) => (was === null ? null : { ...was, vault: key })),
    onNever: (until: number): void => {
      const held = neverHold(line, guest, until);
      if (held === null) return;
      void peekNever(held).catch(() => {});
      close();
    },
    onClose: (): void => {
      if (kept !== null && carried !== null) makeOutcomes.close(carried.key);
      else close();
    },
    make,
  };
}

/** The default browser's name, and what opens the tab's page there. */
interface OutsideBrowser {
  name: string;
  open: () => void;
}

/**
 * Sign in with 1Password in one tab: the page's snapshot from MAIN, the book logins that match it, the picker and its
 * search, the sheet and the fill, the line under the toolbar, and the sheet for a page that asks for a passkey. The
 * page never holds a value: a fill names the login and the frame, and MAIN does the rest. `hidden`: the key is out of
 * sight (the address is being edited), its picker closes, and the passkey sheet waits. Also the hint under the page's
 * focused login field; `behind`: the page is out of sight (another tab is in front, or it failed), so is the hint.
 */
function usePeekSignin(
  tabId: number,
  enabled: boolean,
  hidden: boolean,
  behind: boolean,
  page: RefObject<WebviewElement | null>,
  outside: OutsideBrowser,
) {
  const snapshot = useSignin(tabId);
  const signin = enabled ? snapshot : null;
  const focusedField = useSigninField(tabId);
  const field = enabled ? focusedField : null;
  const fieldNow = useRef(field);
  fieldNow.current = field;
  /** A press on the hint is in progress: the field's blur it causes may come first, and the hint stays for its click. */
  const [pressing, setPressing] = useState(false);
  /** The field the hint showed for when the press began. */
  const pressedField = useRef<PeekFieldAt | null>(null);
  const onHintPress = useCallback((down: boolean): void => {
    if (down) pressedField.current = fieldNow.current;
    setPressing(down);
  }, []);
  const origins = signin === null ? [] : matchOrigins(signin);
  const originsKey = origins.length === 0 ? null : JSON.stringify(origins);
  const [matchAsk, setMatchAsk] = useState(0);
  const [matched, setMatched] = useState<{ key: string; match: PeekMatch } | null>(null);
  // Whether the key shows comes from the book and its settings, which change elsewhere: the match is asked again then.
  const bookChanges = useSyncExternalStore(subscribeBookChanged, bookGeneration, bookGeneration);

  useEffect(() => {
    const onFocus = (): void => setMatchAsk((n) => n + 1);
    window.addEventListener('focus', onFocus);
    return () => window.removeEventListener('focus', onFocus);
  }, []);

  useEffect(() => {
    if (originsKey === null) return;
    let live = true;
    const stop = new AbortController();
    peekMatchAgain(JSON.parse(originsKey) as string[], stop.signal).then(
      (match) => {
        if (live) setMatched({ key: originsKey, match });
      },
      () => {
        if (live) setMatched(null);
      },
    );
    return () => {
      live = false;
      stop.abort();
    };
  }, [originsKey, matchAsk, bookChanges]);

  const match = matched !== null && matched.key === originsKey ? matched.match : null;
  const key = keyButtonModel(signin, match);
  const signUp = signUpMenuModel(signin, match);
  const save = usePeekSave(signin, tabId);
  const keyShown = key.visible && !hidden;
  const [pickerOpen, setPickerOpen] = useState(false);
  const [search, setSearch] = useState<SearchState | null>(null);
  /** The sign-up menu the key menu opened with (null: it opened as the picker); Make goes only where it named. */
  const [menuFor, setMenuFor] = useState<SignUpMenuModel | null>(null);
  const signUpNow = useRef(signUp);
  signUpNow.current = signUp;
  const menuHolds = sameSignUpMenu(menuFor, signUp);

  useEffect(() => {
    if (!keyShown) setPickerOpen(false);
  }, [keyShown]);

  // The page changed what the open menu names (another form, frame or origin): the person did not see that one.
  useEffect(() => {
    if (!menuHolds) setPickerOpen(false);
  }, [menuHolds]);

  const pickerShown = pickerOpen && keyShown && menuHolds;
  const searchQuery = search?.query.trim() ?? '';
  const searchAt = search?.origin ?? null;
  useEffect(() => {
    // Closing the picker ends its search: a cold book read there can ask for 1Password's approval.
    if (!pickerShown || searchQuery === '' || searchAt === null) return;
    let live = true;
    const answer = (value: PeekSearch | 'failed'): void => {
      if (!live) return;
      setSearch((was) => (was === null || was.query.trim() !== searchQuery ? was : { ...was, answer: value }));
    };
    // The rows show at once; the usernames of those with none fill in as each account answers, or never on a failure.
    const usernames = (found: PeekSearch): void => {
      for (const ask of searchUsernameAsks(found)) {
        bookUsernames(ask).then(
          (read) => {
            if (!live) return;
            setSearch((was) =>
              was === null || was.query.trim() !== searchQuery || was.answer === null || was.answer === 'failed'
                ? was
                : { ...was, answer: searchWithUsernames(was.answer, ask.account, read) },
            );
          },
          () => {},
        );
      }
    };
    const timer = setTimeout(() => {
      peekSearch(searchQuery, searchAt).then(
        (found) => {
          answer(found);
          if (live) usernames(found);
        },
        () => answer('failed'),
      );
    }, SEARCH_PAUSE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [searchQuery, searchAt, pickerShown]);

  /** What held the focus when the picker opened: it gets it back when the sheet closes. */
  const returnTo = useRef<Element | null>(null);
  const [sheet, setSheet] = useState<SheetState | null>(null);
  const [filled, setFilled] = useState<FilledPick | null>(null);
  const [codeRefused, setCodeRefused] = useState<{ guest: number; code: PeekCode } | null>(null);
  /** The flow whose line the person closed. */
  const [closed, setClosed] = useState<string | null>(null);
  /** Each fill sent: an answer to an older one is dropped. */
  const serial = useRef(0);
  /** The login fills sent and not answered yet. */
  const out = useRef<OutFill[]>([]);

  const phase = signin?.flow?.phase ?? null;
  useEffect(() => {
    // A refused code fill is told until the page's fill moves on: a code prompt that comes after asks anew.
    if (phase !== 'refused' && phase !== 'waiting') setCodeRefused(null);
  }, [phase]);

  /** The hint of the latest render. */
  const hintNow = useRef<HintModel | null>(null);
  /** The hint that showed as the key menu opened: a pick there fills the code of its code field ({@link menuCodeForm}). */
  const menuHint = useRef<HintModel | null>(null);
  /** The hint that showed as a press on the key began: the click that opens the menu comes after the field's blur. */
  const pressHint = useRef<HintModel | null>(null);

  const openMenu = useCallback((over: HintModel | null): void => {
    returnTo.current = document.activeElement;
    menuHint.current = over;
    setSearch(null);
    setMenuFor(signUpNow.current);
    setPickerOpen(true);
    setMatchAsk((n) => n + 1);
  }, []);
  const openPicker = useCallback((): void => openMenu(hintNow.current), [openMenu]);

  const onKeyPress = useCallback((): void => {
    pressHint.current = hintNow.current;
    const end = (): void => {
      window.removeEventListener('pointerup', end, true);
      window.removeEventListener('pointercancel', end, true);
      // After the click this press makes, which comes in the same task as its pointerup.
      setTimeout(() => {
        pressHint.current = null;
      }, 0);
    };
    window.addEventListener('pointerup', end, true);
    window.addEventListener('pointercancel', end, true);
  }, []);

  /** The picker closed with no sheet taking the focus: the page gets it back when the picker was opened from there. */
  const pickerCloseFocus = (): HTMLElement | null => {
    const back = returnTo.current;
    returnTo.current = null;
    return back !== null && back === page.current ? page.current : null;
  };

  /** A line's control that goes with its own press would leave the focus on nothing: the page takes it. */
  const toPage = (): void => {
    page.current?.focus();
  };

  const closeSheet = useCallback(
    (focus: 'back' | 'page'): void => {
      serial.current += 1;
      setSheet(null);
      const back = returnTo.current;
      returnTo.current = null;
      if (focus === 'back' && back instanceof HTMLElement && back.isConnected) back.focus();
      else page.current?.focus();
    },
    [page],
  );

  // A page that moved on while the sheet asks: the form it names is gone, so there is nothing to approve.
  useEffect(() => {
    if (sheet === null || sheet.stage.phase !== 'asking' || sheet.form === null) return;
    if (formGone(signin, sheet.form)) closeSheet('back');
  }, [signin, sheet, closeSheet]);

  const answer = (mine: number, next: SheetStage | null): void => {
    if (serial.current !== mine) return;
    if (next === null) closeSheet('page');
    else setSheet((was) => (was === null ? null : { ...was, stage: next }));
  };

  const pickOf = (current: SheetState): PeekPick =>
    current.found === null
      ? { book: current.login.id }
      : { account: current.found.account, vaultId: current.found.vaultId, itemId: current.found.itemId };

  const send = (current: SheetState, form: PeekForm): void => {
    serial.current += 1;
    const mine = serial.current;
    // The sheet waits for MAIN's answer, whatever it takes: MAIN may fill until it answers, and the route's deadline
    // ends the fill in MAIN.
    setSheet({ ...current, form, stage: { phase: 'waiting' } });
    setCodeRefused(null);
    const pick = pickOf(current);
    const { step } = current;
    const sent = sendOutFill(out.current, current.guest);
    const settled = (): void => settleOutFill(out.current, sent);
    peekFill({ guest: current.guest, frame: form.frame, origin: form.origin, pick, step }).then(
      (result) => {
        settled();
        if (clearsCancelledFill(sent, result)) void peekClearCancelled(sent.guest).catch(() => {});
        if (result.ok && step === 'login' && serial.current === mine) {
          setFilled({ guest: current.guest, pick, otp: current.found === null && current.login.methods.otp });
        }
        answer(mine, sheetAfter(result));
      },
      () => {
        settled();
        answer(mine, { phase: 'error', code: 'failed' });
      },
    );
  };

  /** The passkey request whose sheet the person closed, or answered with a fill sheet. */
  const [passkeyClosed, setPasskeyClosed] = useState<string | null>(null);

  /** `at`: the form the sheet names, when the person picked the login for one (the hint under its field). */
  const open = (login: PeekLogin, found: PeekSearchResult | null, at: PeekForm | null = null): void => {
    setPickerOpen(false);
    if (signin === null) return;
    // A fill sheet answers the page's passkey request: its sheet does not come back when the fill sheet closes.
    const request = passkeyKey(signin);
    if (request !== null) setPasskeyClosed(request);
    const form = at ?? chooseFrame(signin, login);
    serial.current += 1;
    setSheet({
      guest: signin.guest,
      login,
      found,
      form,
      step: 'login',
      stage: form === null ? { phase: 'error', code: 'no-form' } : { phase: 'asking' },
    });
  };

  /**
   * The book login's one-time code into code form `form`: on the approval of the person's own fill of that login on
   * this page when there was one ({@link ridesGrant}), else, or once MAIN says no approval covers it, on its own sheet.
   */
  const pickCode = (login: PeekLogin, form: PeekForm): void => {
    setPickerOpen(false);
    if (signin === null) return;
    const guest = signin.guest;
    const ask = (): void => {
      serial.current += 1;
      setSheet({ guest, login, found: null, form, step: 'code-only', stage: { phase: 'asking' } });
    };
    if (!ridesGrant(signin, filled, login)) return ask();
    const mine = serial.current;
    setCodeRefused(null);
    toPage();
    peekFill({ guest, frame: form.frame, origin: form.origin, pick: filled.pick, step: 'code' }).then(
      (result) => {
        const after = codeRideAfter(result);
        // The sheet only while no other came or went since the pick.
        if (after === 'sheet') {
          if (serial.current === mine) ask();
        } else if (after !== null) setCodeRefused({ guest, code: after });
      },
      () => setCodeRefused({ guest, code: 'failed' }),
    );
  };

  const pick = (id: string): void => {
    const login = match?.logins.find((one) => one.id === id);
    if (login === undefined || login.missing) return setPickerOpen(false);
    const code = signin === null ? null : menuCodeForm(signin, login, menuHint.current);
    if (code !== null) pickCode(login, code);
    else open(login, null);
  };

  const pickFound = (found: string): void => {
    const answered = search?.answer;
    const result =
      typeof answered === 'object' && answered !== null
        ? answered.results.find((one) => foundKey(one) === found)
        : undefined;
    if (search === null || result === undefined || !result.matches) return;
    open(foundLogin(result, search.origin), result);
  };

  const remove = (id: string): void => {
    void removeFromBook(id).catch(() => {});
  };

  const primary = (): void => {
    if (sheet === null) return;
    if (sheet.stage.phase === 'asking') {
      if (sheet.form !== null) send(sheet, sheet.form);
      return;
    }
    if (sheet.stage.phase !== 'error') return;
    if (sheet.stage.code === 'not-found') {
      if (sheet.found === null) remove(sheet.login.id);
      closeSheet('back');
      return;
    }
    const next = retryForm(signin, sheet.login, sheet.form, sheet.step);
    const current = signin === null ? sheet : { ...sheet, guest: signin.guest };
    if (next.send && next.form !== null) send(current, next.form);
    else
      setSheet({
        ...current,
        form: next.form,
        stage: next.form === null ? { phase: 'error', code: 'no-form' } : { phase: 'asking' },
      });
  };

  const cancel = (): void => {
    for (const guest of cancelOutFills(out.current)) void peekCancel(guest).catch(() => {});
    closeSheet('back');
  };

  const fillCode = (): void => {
    if (signin === null || filled === null || filled.guest !== signin.guest) return;
    const guest = signin.guest;
    const form = codeForm(signin);
    setCodeRefused(null);
    if (form === null) {
      setCodeRefused({ guest, code: 'no-form' });
      return;
    }
    peekFill({ guest, frame: form.frame, origin: form.origin, pick: filled.pick, step: 'code' }).then(
      (result) => {
        if (!result.ok && result.code !== 'cancelled') setCodeRefused({ guest, code: result.code });
      },
      () => setCodeRefused({ guest, code: 'failed' }),
    );
  };

  const onNotice = (kind: NoticeAction): void => {
    if (signin === null) return;
    if (kind === 'clear') {
      void peekClear(signin.guest).catch(() => {});
      toPage();
    } else if (kind === 'fill-code') {
      fillCode();
      toPage();
    } else if (kind === 'try-another') openPicker();
    else void peekOpenOnePassword().catch(() => {});
  };

  const os = hostOs();
  // A page that asks for a passkey: the Password book learns its logins have one, once per request.
  const asked = passkeyAsked(signin);
  const askedKey = asked?.key ?? null;
  const askedOrigin = asked?.origin ?? null;
  const told = useRef<string | null>(null);
  useEffect(() => {
    if (askedKey === null || askedOrigin === null || told.current === askedKey) return;
    told.current = askedKey;
    void peekPasskeySeen(askedOrigin).catch(() => {});
  }, [askedKey, askedOrigin]);
  const passkey = sheet === null ? passkeySheetModel(signin, match, os, outside.name, passkeyClosed, hidden) : null;

  const passkeyPrimary = (): void => {
    if (passkey === null) return;
    setPasskeyClosed(passkey.key);
    if (passkey.action?.kind === 'open-browser') outside.open();
    else if (passkey.action?.kind === 'use-password') {
      // The fill sheet's Cancel gives the focus to the page that asked, not to whatever opened the picker last.
      returnTo.current = null;
      open(passkey.action.login, null);
    }
  };

  const passkeyCancel = (): void => {
    if (passkey === null) return;
    setPasskeyClosed(passkey.key);
    page.current?.focus();
  };

  const hint = hintModel(
    signin,
    match,
    field ?? (pressing ? pressedField.current : null),
    hidden || behind || pickerShown || sheet !== null || passkey !== null,
    isMacPlatform(),
  );
  hintNow.current = hint;

  /**
   * A row of the hint: the sheet for that login and the form of the focused field, as the picker's row opens it; under
   * a code field, its code ({@link pickCode}). Only a row the hint shows now, in the same show (`show`), so a pick from
   * a show that ended does nothing.
   */
  const hintPick = (show: string, id: string): void => {
    if (hint === null || hint.key !== show || !hint.rows.some((row) => row.id === id && !row.missing)) return;
    const login = match?.logins.find((one) => one.id === id);
    if (login === undefined || login.missing || !login.origins.includes(hint.form.origin)) return;
    // The sheet gives the focus back to the page, whose field had it.
    returnTo.current = page.current;
    if (hint.form.kind === 'code') {
      if (login.methods.otp) pickCode(login, hint.form);
    } else open(login, null, hint.form);
  };
  const hintPickNow = useRef(hintPick);
  hintPickNow.current = hintPick;
  // A fading panel keeps the handler it last rendered with: this one always asks the hint of the latest render.
  const onHintPick = useCallback((show: string, id: string): void => hintPickNow.current(show, id), []);

  const model =
    sheet === null || signin === null
      ? null
      : sheetModel(
          signin,
          sheet.login,
          sheet.form,
          sheet.stage.phase,
          sheet.stage.phase === 'error' ? sheet.stage.code : null,
          os,
          sheet.found !== null,
          sheet.step,
        );
  const guest = signin?.guest ?? null;
  const shownFlow = flowKey(signin);
  const notice =
    shownFlow !== null && shownFlow === closed
      ? null
      : noticeModel(signin, {
          otp: filled !== null && filled.guest === guest && filled.otp,
          codeRefused: codeRefused !== null && codeRefused.guest === guest ? codeRefused.code : null,
          os,
        });
  return {
    key,
    keyShown,
    picker: signin === null || match === null ? null : pickerModel(signin, match),
    pickerOpen: pickerShown,
    onPickerOpenChange: (next: boolean): void => {
      if (next) openMenu(pressHint.current ?? hintNow.current);
      else setPickerOpen(false);
    },
    onKeyPress,
    openPicker,
    pick,
    search: search === null ? null : searchModel(search.query, search.answer),
    query: search?.query ?? '',
    onSearchAll: (): void => {
      const origin = signin === null ? null : searchOrigin(signin);
      if (origin !== null) setSearch({ query: '', origin, answer: null });
    },
    onQuery: (query: string): void => {
      setSearch((was) => (was === null ? null : { ...was, query, answer: null }));
    },
    pickFound,
    openOnePassword: (): void => {
      void peekOpenOnePassword().catch(() => {});
    },
    remove,
    sheet: model ?? passkey?.model ?? null,
    sheetShown:
      sheet !== null
        ? JSON.stringify([
            sheet.login.id,
            sheet.step,
            sheet.form?.frame ?? null,
            sheet.form?.origin ?? null,
            sheet.stage,
          ])
        : passkey !== null
          ? JSON.stringify(['passkey', passkey.key, passkey.model.primary])
          : '',
    live: sheet === null ? (passkey?.live ?? false) : signin?.flow?.phase === 'waiting',
    sheetLinkOff: model !== null && sheet?.stage.phase === 'error' && sheet.stage.code === 'link-off',
    primary: sheet === null ? passkeyPrimary : primary,
    cancel: sheet === null ? passkeyCancel : cancel,
    notice,
    onNotice,
    onNoticeClose: (): void => {
      setClosed(shownFlow);
      toPage();
    },
    signUp: pickerOpen ? menuFor : signUp,
    onMake: (): void => {
      setPickerOpen(false);
      if (menuFor !== null && menuHolds) save.make(menuFor);
    },
    saveNotice: save.notice,
    onSaveAction: (kind: SaveAction): void => {
      if (save.onAction(kind)) toPage();
    },
    onVault: save.onVault,
    onNever: (until: number): void => {
      save.onNever(until);
      toPage();
    },
    onSaveClose: (): void => {
      save.onClose();
      toPage();
    },
    pickerCloseFocus,
    hint,
    onHintPick,
    onHintPress,
  };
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
  const signsIn = kind === 'web' || kind === 'local';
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
  const location = useLocation();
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
  const hasPageUrl = tab.kind === 'preview' || !isAgent || tabKindOf(page.url) !== null;
  const openOutside = (): void => {
    if (!hasPageUrl) return;
    if (tab.kind === 'preview') openPreviewInBrowser(tab.previewId);
    else openInBrowser(page.url);
  };
  const onSameChat =
    tab.kind === 'agent' && location.pathname === '/chat' && new URLSearchParams(location.search).get('c') === tab.conv;
  const openChat =
    tab.kind === 'agent' && (!onSameChat || control === 'asking')
      ? (): void => {
          if (!onSameChat) {
            void navigate(`/chat?c=${encodeURIComponent(tab.conv)}`);
            return;
          }
          const card = document.querySelector<HTMLElement>('[data-interaction-card]');
          if (card !== null) {
            card.scrollIntoView({ block: 'nearest' });
            (card.querySelector<HTMLElement>('button:not([disabled])') ?? card).focus({ preventScroll: true });
          } else {
            focusBarAction(barRef.current);
          }
        }
      : undefined;
  // MAIN reads sign-in forms of web and local guests only: an agent tab's session runs no frame preload.
  const pageGone = page.crashed || page.failure !== null;
  const signIn = usePeekSignin(tab.id, signsIn, editing, !active || pageGone, ref, {
    name: browser.name,
    open: openOutside,
  });
  /** The key's slot in the address pill, while it shows. */
  const [keySlot, setKeySlot] = useState<HTMLSpanElement | null>(null);
  const keyShown = signIn.keyShown && signIn.picker !== null;
  const keyShownRef = useRef(keyShown);
  keyShownRef.current = keyShown;
  const openKeyMenu = signIn.openPicker;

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
      if (signsIn) setTabGuest(tab.id, element.getWebContentsId());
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
      setTabGuest(tab.id, null);
    };
  }, [element, isPreview, signsIn, tab.id]);

  const crash = agent?.crash ?? 0;
  useEffect(() => {
    if (crash > 0) setPage((was) => ({ ...was, loading: false, crashed: true }));
  }, [crash]);

  const ticket = tab.kind === 'agent' ? tab.ticket : null;
  useEffect(() => {
    if (ticket === null) return;
    return registerAgentFocus(ticket, {
      // The agent's next key goes to this page only when the user is not typing in a field of the app.
      focus: () => {
        const element = ref.current;
        if (element === null || isEditable(document.activeElement)) return false;
        element.focus({ preventScroll: true });
        return document.activeElement === element;
      },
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
        case 'key-menu':
          if (keyShownRef.current) openKeyMenu();
          return;
      }
    },
    [find.open, find.query, isPreview, kind, locked, openFind, openKeyMenu, search, startEdit, tab.id, view],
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
    address = <AgentAddress url={page.url} local={tabKindOf(page.url) === 'local'} locked={locked} />;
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
      <PageAddress
        url={page.url}
        local={kind === 'local'}
        mac={mac}
        keyShown={keyShown}
        onEdit={startEdit}
        keyRef={setKeySlot}
        signInKey={
          keyShown && signIn.picker !== null ? (
            <PeekKey
              model={signIn.key}
              picker={signIn.picker}
              open={signIn.pickerOpen}
              onOpenChange={signIn.onPickerOpenChange}
              onPress={signIn.onKeyPress}
              onPick={signIn.pick}
              mac={mac}
              search={signIn.search}
              query={signIn.query}
              onSearchAll={signIn.onSearchAll}
              onQuery={signIn.onQuery}
              onPickFound={signIn.pickFound}
              onOpenOnePassword={signIn.openOnePassword}
              onRemove={signIn.remove}
              signUp={signIn.signUp}
              onMake={signIn.onMake}
              closeFocus={signIn.pickerCloseFocus}
            />
          ) : null
        }
      />
    );
  }

  const local = kind === 'local';
  const live = agent;
  const [blocked, setBlocked] = useState<{ url: string | null; exact: string | null; serial: number } | null>(null);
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
        <PeekNav
          mac={mac}
          locked={locked}
          canBack={page.canBack}
          canForward={page.canForward}
          loading={page.loading}
          history={!isPreview}
          onBack={() => run('back')}
          onForward={() => run('forward')}
          onReload={() => run('reload')}
          onStop={() => view()?.stop()}
        />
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
              <CopyButton value={page.url} label={WEB.copyLink} iconOnly variant="plain" disabled={!hasPageUrl} />
            </span>
          </Tooltip>
        )}
        <Tooltip content={openIn}>
          <Button variant="ghost" size="sm" aria-label={openIn} disabled={!hasPageUrl} onClick={openOutside}>
            {browser.icon === null ? (
              <Compass size={16} strokeWidth={1.75} aria-hidden="true" />
            ) : (
              <img className={styles.appIcon} src={browser.icon} alt="" />
            )}
            <span className={styles.browserName}>{browser.name}</span>
          </Button>
        </Tooltip>
      </div>
      <div className={peekStyles.below}>
        <PeekSheet
          model={signIn.sheet}
          shown={signIn.sheetShown}
          live={signIn.live}
          linkOff={signIn.sheetLinkOff}
          onPrimary={signIn.primary}
          onCancel={signIn.cancel}
        />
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
            onOpenChat={openChat}
            onFoldFocus={() => ref.current?.focus({ preventScroll: true })}
          />
        ) : null}
        {tab.kind === 'agent' && blocked !== null ? (
          <AgentBlocked
            url={blocked.url}
            mode={tab.mode}
            mac={mac}
            open={live !== undefined && live.blocked !== null}
            browser={blocked.exact === null ? null : openIn}
            onOpen={() => {
              if (blocked.exact !== null) openInBrowser(blocked.exact);
            }}
            onDismiss={() => dismissAgentBlocked(tab.id)}
          />
        ) : null}
        <PeekNotice model={signIn.notice} onAction={signIn.onNotice} onClose={signIn.onNoticeClose} />
        <PeekSaveNotice
          model={signIn.saveNotice}
          onAction={signIn.onSaveAction}
          onVault={signIn.onVault}
          onNever={signIn.onNever}
          onClose={signIn.onSaveClose}
        />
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
                if (control === 'asking') {
                  if (openChat !== undefined) openChat();
                  else focusBarAction(barRef.current);
                  return;
                }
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
                    {locked ? null : (
                      <Button variant="secondary" size="sm" onClick={() => run('reload')}>
                        {WEB.reloadPage}
                      </Button>
                    )}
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
                    {hasPageUrl ? (
                      <Button variant="ghost" size="sm" onClick={openOutside}>
                        {local ? openIn : WEB.openInBrowser}
                      </Button>
                    ) : null}
                  </div>
                }
              />
            </div>
          ) : null}
        </div>
        {signsIn ? (
          <PeekHint
            model={signIn.hint}
            page={element}
            keyAnchor={keySlot}
            onPick={signIn.onHintPick}
            onPress={signIn.onHintPress}
          />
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
