/**
 * Pure rules of Sign in with 1Password in Peek: when the key button shows, what its picker and its search list, which
 * frame a login fills, what the approval sheet and the line under the toolbar say, and how a fill's answer moves the
 * sheet. Also the save line for a login the person typed, the sign-up menu's Make a strong password, the sheet for a
 * page that asks for a passkey, and the hint under a focused login or code field and where it goes. Every input is a snapshot
 * or a focused field from MAIN, or a route answer; nothing here holds a value.
 */

import { fill } from './chat-strings';
import { SECRET_STORES } from './gmail-strings';
import { INTEGRATIONS } from './integrations-strings';
import {
  BOOK_USERNAMES_MAX,
  type BookUsernames,
  type BookUsernamesInput,
  type OnePasswordAccount,
} from './onepassword-types';
import { titleLetter } from './password-book-view';
import {
  type FieldRect,
  PASSWORD_UPDATE_ENABLED,
  PEEK_MATCH_ORIGINS_MAX,
  type PeekCode,
  type PeekFieldAt,
  type PeekFillResult,
  type PeekFlow,
  type PeekForm,
  type PeekHoldInput,
  type PeekLogin,
  type PeekMakeResult,
  type PeekMatch,
  type PeekOffer,
  type PeekPick,
  type PeekSaveResult,
  type PeekSaveVault,
  type PeekSearch,
  type PeekSearchResult,
  type PeekSnapshot,
  type PeekStep,
  type PeekTyped,
} from './peek-types';
import type { HostOs } from './platform';
import { WEB, withKeys } from './web-strings';

const OP = INTEGRATIONS.onePassword;
const BOOK = INTEGRATIONS.book;
const S = WEB.signIn;
const SAVE = S.save;
const SIGN_UP = S.signUp;
const PASSKEY = S.passkey;

/**
 * The fill route's deadline: past MAIN's whole wait (2 minutes for 1Password, then the frame), so MAIN answers first.
 * The sheet shows "Waiting for 1Password" until the route answers; the route's end stops the fill in MAIN.
 */
export const PEEK_FILL_CALL_MS = 2 * 60_000 + 15_000;
/**
 * The save, update and make routes' deadline. Once 1Password has a save it may finish it whatever the page does, so
 * MAIN waits for its answer, as long as the helper may take (about 5 minutes at worst), and the Control Panel waits
 * past that. The save line shows "Waiting for 1Password" until the route answers, never a failure before it.
 */
export const PEEK_SAVE_CALL_MS = 6 * 60_000;

export type SheetPhase = 'asking' | 'waiting' | 'error';

/** What the sheet approves: a login, or one one-time code alone (`code-only`). */
export type SheetStep = Exclude<PeekStep, 'code'>;

/** Where the sheet is: approving, waiting for MAIN's answer, or showing why nothing was filled. */
export type SheetStage = { phase: 'asking' } | { phase: 'waiting' } | { phase: 'error'; code: PeekCode };

/** Text with parts drawn in medium weight. */
export type RichText = Array<string | { strong: string }>;

export interface KeyButtonModel {
  visible: boolean;
  /** At least one book login matches the page. */
  dot: boolean;
  label: string;
}

export interface PickerRow {
  /** The book id. */
  id: string;
  letter: string;
  title: string;
  /** "{username} · {vault}", or the vault alone; "Not found in 1Password" for a missing login. */
  line: string;
  methods: string;
  /** 1Password answered that the login is gone: the row is dimmed, cannot be picked, and offers Remove from book. */
  missing: boolean;
}

export interface PickerModel {
  header: string;
  rows: PickerRow[];
  empty: { text: string; hint: string } | null;
  searchAll: string;
}

/** A login search found. */
export interface FoundRow {
  /** Names the result among the others: its account, vault and item. */
  key: string;
  letter: string;
  title: string;
  /**
   * After the title on its line, in secondary text: " · {username}", as the Password book's Add list shows it; null
   * with none. It is in the row's text, so in its accessible name too.
   */
  user: string | null;
  /** "Saved for {host}". */
  line: string;
  /** One of its websites fills the page: the person may pick it. Else it is dimmed. */
  pickable: boolean;
}

export interface SearchModel {
  label: string;
  rows: FoundRow[];
  /** Under the rows when one of them lists only other sites, with Open in 1Password. */
  otherSites: string | null;
  /** In place of rows: still searching (`live`), nothing found, or the search failed. */
  status: { text: string; live: boolean } | null;
  /** How many logins the search found, for a screen reader only; null with no rows. */
  found: string | null;
}

export interface SheetItem {
  letter: string;
  title: string;
  line: string | null;
  /** The login is gone from 1Password. */
  dimmed: boolean;
}

export interface SheetModel {
  /** The dialog's name when it is not its title. */
  label?: string;
  title: string;
  item: SheetItem | null;
  body: RichText;
  /** Beside the buttons while it asks. */
  note: string | null;
  /** The live label while it waits. */
  waiting: string | null;
  error: string | null;
  /** Fill, Try again, or none. */
  primary: string | null;
  cancel: string;
  /**
   * The page opened it, not the person: it takes the focus on Cancel, so a key the person meant for the page presses
   * nothing that leads to a fill. Otherwise the primary takes it.
   */
  focusCancel?: true;
}

export type NoticeAction = 'clear' | 'fill-code' | 'try-another' | 'open-1password';

export interface NoticeButton {
  label: string;
  kind: NoticeAction;
  primary: boolean;
}

export interface NoticeModel {
  tone: 'neutral' | 'success' | 'danger';
  text: string;
  /** The text names a wait that is still running. */
  live: boolean;
  actions: NoticeButton[];
  /** The close button's name; null: the line has none. */
  close: string | null;
  /** The code fill was refused with 1Password's SDK switch off: the line offers the guide. */
  howTo?: true;
}

/** What the page knows of its own fill, beside MAIN's snapshot. */
export interface NoticeKnown {
  /** The login the page filled last on this page has a one-time code. */
  otp: boolean;
  /** The page's own code fill was refused with this code. */
  codeRefused: PeekCode | null;
  os: HostOs;
}

const NOTHING_KNOWN: NoticeKnown = { otp: false, codeRefused: null, os: 'mac' };

/** The page's host, as the picker names it. */
function mainHost(s: PeekSnapshot): string {
  if (s.mainOrigin !== null) {
    try {
      return new URL(s.mainOrigin).hostname;
    } catch {
      // An origin `URL` cannot read: the first form's host names the page instead.
    }
  }
  return s.forms[0]?.host ?? '';
}

/**
 * How a form in a frame of another origin than the page, and the page, are named; null for the page's own form. One
 * host on two ports or schemes would read as one place: both are named by their whole origin.
 */
function crossSites(s: PeekSnapshot, form: PeekForm): { frameHost: string; mainHost: string } | null {
  if (form.top || form.origin === s.mainOrigin) return null;
  const page = mainHost(s);
  return form.host === page && s.mainOrigin !== null
    ? { frameHost: form.origin, mainHost: s.mainOrigin }
    : { frameHost: form.host, mainHost: page };
}

/** `template` filled like `fill()`, with the value of `strong` as its own part. */
function richFill(template: string, values: Readonly<Record<string, string>>, strong: string): RichText {
  const out: RichText = [];
  let text = '';
  let i = 0;
  while (i < template.length) {
    const open = template.indexOf('{', i);
    if (open === -1) break;
    const close = template.indexOf('}', open + 1);
    if (close === -1) break;
    const name = template.slice(open + 1, close);
    const value = values[name];
    text += template.slice(i, open);
    if (value === undefined) {
      text += template.slice(open, close + 1);
    } else if (name === strong) {
      if (text !== '') out.push(text);
      text = '';
      out.push({ strong: value });
    } else {
      text += value;
    }
    i = close + 1;
  }
  text += template.slice(i);
  if (text !== '') out.push(text);
  return out;
}

/** The origins `POST /peek/match` asks about: the main origin, then each form's; none when the page may not be filled. */
export function matchOrigins(s: PeekSnapshot): string[] {
  if (!s.fillable) return [];
  const origins: string[] = [];
  for (const origin of [s.mainOrigin, ...s.forms.map((form) => form.origin)]) {
    if (origin === null || origins.includes(origin)) continue;
    if (origins.length === PEEK_MATCH_ORIGINS_MAX) break;
    origins.push(origin);
  }
  return origins;
}

/**
 * The sign-up form Make a strong password fills: on a page that may be filled and has a sign-up form but no login
 * form, the top frame's first. A page with both (a change of password) gets the picker, so Make never makes a second
 * login there.
 */
export function signUpForm(s: PeekSnapshot): PeekForm | null {
  if (!s.fillable || s.forms.some((form) => form.kind === 'login')) return null;
  const forms = s.forms.filter((form) => form.kind === 'signup');
  return forms.find((form) => form.top) ?? forms[0] ?? null;
}

/**
 * The key shows when Peek may fill, the page may be filled, and it has a login form, a book login matches it, or it
 * has a sign-up form. On a sign-up page it opens the sign-up menu: no count and no dot.
 */
export function keyButtonModel(s: PeekSnapshot | null, m: PeekMatch | null): KeyButtonModel {
  const count = m?.logins.length ?? 0;
  const signUp = s !== null && signUpForm(s) !== null;
  const label = signUp ? SIGN_UP.key : count === 0 ? S.key : count === 1 ? S.keyOne : fill(S.keyMany, { n: count });
  if (s === null || m === null) return { visible: false, dot: false, label };
  const loginForm = s.forms.some((form) => form.kind === 'login');
  const visible = m.enabled && s.fillable && (loginForm || count > 0 || signUp);
  return { visible, dot: visible && !signUp && count > 0, label };
}

export interface SignUpMenuModel {
  /** The dialog's name. */
  label: string;
  header: string;
  /** Under the header when the form is in a frame of another origin than the page: both named, as the sheet does. */
  frame: string | null;
  make: string;
  makeNote: string;
  foot: string;
  /** Non-null for a form that declares GET: this line shows in place of Make, which is not offered. */
  blocked: string | null;
  /** The page and the sign-up form Make fills. */
  guest: number;
  form: PeekForm;
}

/**
 * The key menu of a sign-up page, or null when the key opens the picker. No sheet: the click approves the new item, so
 * the menu names the form's origin as the sheet names a fill's.
 */
export function signUpMenuModel(s: PeekSnapshot | null, m: PeekMatch | null): SignUpMenuModel | null {
  if (s === null || m === null || !m.enabled) return null;
  const form = signUpForm(s);
  if (form === null) return null;
  const sites = crossSites(s, form);
  const host = sites?.frameHost ?? form.host;
  return {
    label: fill(SIGN_UP.label, { host }),
    header: fill(SIGN_UP.header, { host }),
    frame: sites === null ? null : fill(SIGN_UP.crossSite, sites),
    make: SIGN_UP.make,
    makeNote: SIGN_UP.makeNote,
    foot: SIGN_UP.foot,
    blocked: form.getForm ? S.getForm : null,
    guest: s.guest,
    form,
  };
}

/**
 * The menu still shows what it showed when it opened (both null: it opened as the picker, and is one still). Make goes
 * only where the open menu named; any change closes it.
 */
export function sameSignUpMenu(a: SignUpMenuModel | null, b: SignUpMenuModel | null): boolean {
  if (a === null || b === null) return a === b;
  return (
    a.guest === b.guest &&
    sameForm(a.form, b.form) &&
    a.form.host === b.form.host &&
    a.label === b.label &&
    a.header === b.header &&
    a.frame === b.frame &&
    a.blocked === b.blocked
  );
}

/**
 * The key menu opens with the focus on its first row, but the sign-up menu on itself: its one row makes a login, and
 * the key that opened the menu may still be down.
 */
export function menuFocusesRow(menu: SignUpMenuModel | null): boolean {
  return menu === null;
}

/** What the Make row reads of one of its events. `trusted`: the browser made it (`isTrusted`). */
export type MakeRowEvent =
  | { type: 'pointerdown'; trusted: boolean }
  | { type: 'click'; trusted: boolean }
  | { type: 'keydown'; trusted: boolean; key: string; repeat: boolean };

/**
 * The Make row's rule. A click makes only when trusted and ending a press that began on the row since its menu opened:
 * a pointer down (a screen reader's press sends one too), or the first keydown of Enter or Space. A held key repeats
 * its keydown; those are stopped (`prevent`), so a key held down since it opened the menu never makes.
 */
export function makeRowStep(
  pressed: boolean,
  event: MakeRowEvent,
): { pressed: boolean; prevent: boolean; make: boolean } {
  if (event.type === 'pointerdown') return { pressed: event.trusted, prevent: false, make: false };
  if (event.type === 'click') return { pressed: false, prevent: false, make: pressed && event.trusted };
  if (event.key !== 'Enter' && event.key !== ' ') return { pressed, prevent: false, make: false };
  if (event.repeat) return { pressed, prevent: true, make: false };
  return { pressed: event.trusted, prevent: false, make: false };
}

/** The account and vault Make saves to: the first saved account's personal vault; null with no account. */
export function makeTarget(
  accounts: readonly Pick<OnePasswordAccount, 'id'>[],
): { account: string; vaultId: null } | null {
  const first = accounts[0];
  return first === undefined ? null : { account: first.id, vaultId: null };
}

function methodsText(login: PeekLogin): string {
  const { password, otp } = login.methods;
  if (password && otp) return S.methods.both;
  if (password) return S.methods.password;
  return otp ? S.methods.code : '';
}

function loginLine(login: PeekLogin): string {
  if (login.missing) return S.notFoundLine;
  return login.username === null ? login.vault : fill(S.rowLine, { username: login.username, vault: login.vault });
}

export function pickerModel(s: PeekSnapshot, m: PeekMatch): PickerModel {
  const host = mainHost(s);
  const rows = m.logins.map((login) => ({
    id: login.id,
    letter: titleLetter(login.title),
    title: login.title,
    line: loginLine(login),
    methods: login.missing ? '' : methodsText(login),
    missing: login.missing,
  }));
  return {
    header: fill(S.pickerTitle, { host }),
    rows,
    empty: rows.length === 0 ? { text: fill(S.noLogin, { host }), hint: S.noLoginHint } : null,
    searchAll: S.searchAll,
  };
}

/** The origin a search asks about: the login form a found login would fill, the top frame first; else the page's. */
export function searchOrigin(s: PeekSnapshot): string | null {
  if (!s.fillable) return null;
  const forms = s.forms.filter((form) => form.kind === 'login');
  return (forms.find((form) => form.top) ?? forms[0])?.origin ?? s.mainOrigin;
}

export function foundKey(result: PeekSearchResult): string {
  return JSON.stringify([result.account, result.vaultId, result.itemId]);
}

/** The usernames a search asks for once its rows show: one call per account, for its rows that have none. */
export function searchUsernameAsks(search: PeekSearch): BookUsernamesInput[] {
  const asks: BookUsernamesInput[] = [];
  for (const result of search.results) {
    if (result.username !== null) continue;
    const place = { vaultId: result.vaultId, itemId: result.itemId };
    const ask = asks.find((one) => one.account === result.account);
    if (ask === undefined) asks.push({ account: result.account, items: [place] });
    else if (ask.items.length < BOOK_USERNAMES_MAX) ask.items.push(place);
  }
  return asks;
}

/** The search with the usernames 1Password gave for `account`'s rows; every other row as it was. */
export function searchWithUsernames(search: PeekSearch, account: string, answer: BookUsernames): PeekSearch {
  const read = new Map(
    answer.usernames.map((one) => [JSON.stringify([account, one.vaultId, one.itemId]), one.username]),
  );
  if (read.size === 0) return search;
  return {
    ...search,
    results: search.results.map((result) => {
      const username = read.get(foundKey(result));
      return username === undefined ? result : { ...result, username };
    }),
  };
}

/** The search as the picker lists it: nothing before a query, then its answer; `answer` is null while it runs. */
export function searchModel(query: string, answer: PeekSearch | 'failed' | null): SearchModel {
  const base: SearchModel = { label: S.searchLabel, rows: [], otherSites: null, status: null, found: null };
  if (query.trim() === '') return base;
  if (answer === null) return { ...base, status: { text: S.searching, live: true } };
  if (answer === 'failed') return { ...base, status: { text: S.searchFailed, live: false } };
  if (answer.results.length === 0) return { ...base, status: { text: S.searchNone, live: false } };
  const rows = answer.results.map((result) => ({
    key: foundKey(result),
    letter: titleLetter(result.title),
    title: result.title,
    user:
      result.username === null || result.username === '' ? null : fill(BOOK.titleLine, { username: result.username }),
    line: result.savedFor === null ? S.savedForNone : fill(S.savedFor, { host: result.savedFor }),
    pickable: result.matches,
  }));
  const found = rows.length === 1 ? S.searchFoundOne : fill(S.searchFoundMany, { n: rows.length });
  return { ...base, rows, otherSites: rows.some((row) => !row.pickable) ? S.notForSite : null, found };
}

/**
 * A login search found, as the sheet and `chooseFrame` read a login: it fills the origin the search asked about. Its
 * username and one-time code are not known until 1Password gives them to the frame.
 */
export function foundLogin(result: PeekSearchResult, origin: string): PeekLogin {
  return {
    id: foundKey(result),
    title: result.title,
    username: null,
    vault: result.vault,
    methods: { password: true, otp: false, passkey: false },
    origins: result.matches ? [origin] : [],
    missing: false,
  };
}

/** The login form the login may fill: one at an origin it matches, the top frame first. */
export function chooseFrame(s: PeekSnapshot, login: PeekLogin): PeekForm | null {
  const fits = s.forms.filter((form) => form.kind === 'login' && login.origins.includes(form.origin));
  return fits.find((form) => form.top) ?? fits[0] ?? null;
}

/**
 * The code form the login's one-time code alone may fill, on a page with no login form it fills: one at an origin it
 * matches, the top frame first. Null for a login with no one-time code.
 */
export function chooseCodeFrame(s: PeekSnapshot, login: PeekLogin): PeekForm | null {
  if (!login.methods.otp || chooseFrame(s, login) !== null) return null;
  const fits = s.forms.filter((form) => form.kind === 'code' && login.origins.includes(form.origin));
  return fits.find((form) => form.top) ?? fits[0] ?? null;
}

/**
 * Where the key menu's pick of `login` fills its code alone: under the code field whose hint showed as the menu opened
 * (`over`), that field's code form while the page still has it, for a login with a one-time code that lists its
 * origin; else {@link chooseCodeFrame}. Null: the login's own sheet.
 */
export function menuCodeForm(s: PeekSnapshot, login: PeekLogin, over: HintModel | null): PeekForm | null {
  if (over !== null && over.form.kind === 'code' && over.field.guest === s.guest && login.methods.otp) {
    const form = s.forms.find((one) => sameForm(one, over.form));
    if (form !== undefined && login.origins.includes(form.origin)) return form;
  }
  return chooseCodeFrame(s, login);
}

/** The login the person's own sheet last filled on a page, for its one-time code. */
export interface FilledPick {
  guest: number;
  pick: PeekPick;
  otp: boolean;
}

/**
 * Whether a pick of `login`'s one-time code first asks MAIN to fill it on the approval of the person's own fill of
 * that login on this page (`filled`), whatever the line under the toolbar names: MAIN alone knows whether that approval
 * still covers a code there ({@link codeRideAfter}). Otherwise the code asks on its own sheet.
 */
export function ridesGrant(s: PeekSnapshot, filled: FilledPick | null, login: PeekLogin): filled is FilledPick {
  if (filled === null || filled.guest !== s.guest || !filled.otp) return false;
  return 'book' in filled.pick && filled.pick.book === login.id;
}

/**
 * What a code pick that asked MAIN on the approval of the person's fill does with the answer: nothing more once it
 * filled or was cancelled; `'sheet'` when no approval covers that code (`no-grant`), so the person approves it on its
 * own sheet and no line tells it; else the code the line under the toolbar tells.
 */
export function codeRideAfter(result: PeekFillResult): 'sheet' | PeekCode | null {
  if (result.ok || result.code === 'cancelled') return null;
  return result.code === 'no-grant' ? 'sheet' : result.code;
}

export function sameForm(a: PeekForm | null, b: PeekForm | null): boolean {
  if (a === null || b === null) return false;
  return a.frame === b.frame && a.origin === b.origin && a.kind === b.kind && a.top === b.top;
}

/** The form the sheet shows is no longer in the page's snapshot. */
export function formGone(s: PeekSnapshot | null, form: PeekForm): boolean {
  return s === null || !s.forms.some((one) => sameForm(one, form));
}

/**
 * Try again: the frame the login, or its code alone, fills now. A code alone keeps the code form its sheet shows while
 * the page still has it, a login form of the login beside it or not. `send` only when it is the frame the sheet shows;
 * another frame goes back to asking, so the person approves the frame they see.
 */
export function retryForm(
  s: PeekSnapshot | null,
  login: PeekLogin,
  shown: PeekForm | null,
  step: SheetStep = 'login',
): { form: PeekForm | null; send: boolean } {
  if (s === null) return { form: null, send: false };
  const kept = step === 'code-only' ? s.forms.find((form) => sameForm(form, shown)) : undefined;
  const form = kept ?? (step === 'login' ? chooseFrame(s, login) : chooseCodeFrame(s, login));
  return { form, send: sameForm(form, shown) };
}

type CodeLine =
  | 'noPassword'
  | 'linkOff'
  | 'notForSite'
  | 'notFound'
  | 'notHttps'
  | 'off'
  | 'noForm'
  | 'getForm'
  | 'busy';

/** Each code's line, and whether Try again can help. */
const CODE_LINES = {
  'link-off': ['linkOff', true],
  channel: ['noPassword', true],
  expired: ['noPassword', true],
  'rate-limited': ['noPassword', true],
  refused: ['noPassword', true],
  'not-found': ['notFound', false],
  'not-for-site': ['notForSite', false],
  'not-https': ['notHttps', false],
  'no-field': ['noPassword', true],
  'not-allowed': ['noPassword', true],
  unchanged: ['noPassword', true],
  busy: ['busy', true],
  'timed-out': ['noPassword', true],
  failed: ['noPassword', true],
  off: ['off', false],
  'no-guest': ['noForm', true],
  'no-frame': ['noForm', true],
  'frame-moved': ['noForm', true],
  'no-form': ['noForm', true],
  'get-form': ['getForm', false],
  'no-grant': ['noPassword', true],
  cancelled: ['noPassword', true],
} as const satisfies Record<PeekCode, readonly [CodeLine, boolean]>;

/** Why nothing was filled, in Portato's words; never 1Password's text. */
export function codeText(code: PeekCode, os: HostOs): string {
  const line = CODE_LINES[code][0];
  switch (line) {
    case 'linkOff':
      return OP.linkOff;
    case 'notHttps':
      return fill(S.notHttps, { device: SECRET_STORES[os].device });
    default:
      return S[line];
  }
}

function bodyOf(s: PeekSnapshot, login: PeekLogin, form: PeekForm, found: boolean, step: SheetStep): RichText {
  const sites = crossSites(s, form);
  if (sites !== null) return richFill(S.crossSite, sites, 'frameHost');
  if (step === 'code-only') return richFill(S.bodyCode, { host: form.host }, 'host');
  if (found) return richFill(S.bodyFound, { host: form.host }, 'host');
  const username = login.username;
  const parts = username === null ? S.parts.password : username.includes('@') ? S.parts.email : S.parts.username;
  return richFill(login.methods.otp ? S.body : S.bodyNoCode, { parts, host: form.host }, 'host');
}

/** `found`: a login search found (`foundLogin`), not a book login. `step` `code-only`: the login's one-time code alone. */
export function sheetModel(
  s: PeekSnapshot,
  login: PeekLogin,
  form: PeekForm | null,
  phase: SheetPhase,
  code: PeekCode | null,
  os: HostOs,
  found = false,
  step: SheetStep = 'login',
): SheetModel {
  const item: SheetItem = {
    letter: titleLetter(login.title),
    title: login.title,
    line: found ? login.vault : login.username,
    dimmed: false,
  };
  const base: SheetModel = {
    title: step === 'login' ? S.sheetTitle : S.codeSheetTitle,
    item,
    body: form === null ? [] : bodyOf(s, login, form, found, step),
    note: null,
    waiting: null,
    error: null,
    primary: null,
    cancel: S.cancel,
  };
  if (phase === 'asking') return { ...base, note: fill(S.unlock, { unlock: OP.unlock[os] }), primary: S.fill };
  if (phase === 'waiting') return { ...base, waiting: OP.waiting };
  const why = code ?? 'failed';
  const retry = CODE_LINES[why][1];
  const error = step === 'login' ? codeText(why, os) : codeFillText(why, os);
  if (why === 'not-found') {
    const missing = { ...item, line: S.notFoundLine, dimmed: true };
    return { ...base, item: missing, body: [], error, primary: found ? null : S.removeFromBook };
  }
  return { ...base, item: null, body: [], error, primary: retry ? S.tryAgain : null };
}

/** Why a code fill filled nothing: the login's lines, with the code named where they name the password. */
export function codeFillText(code: PeekCode, os: HostOs): string {
  if (code === 'get-form') return S.getFormCode;
  return CODE_LINES[code][0] === 'noPassword' ? S.noCode : codeText(code, os);
}

/**
 * The code form a code fill goes to: the one in the frame MAIN's code prompt names, which is on the login's site. Null
 * with no code prompt, or once that frame shows no code form.
 */
export function codeForm(s: PeekSnapshot | null): PeekForm | null {
  const flow = s?.flow ?? null;
  if (s === null || flow?.phase !== 'code') return null;
  return s.forms.find((form) => form.kind === 'code' && form.frame === flow.frame) ?? null;
}

/** Names the page's flow: a line closed for one flow stays closed until the flow changes. */
export function flowKey(s: PeekSnapshot | null): string | null {
  return s === null || s.flow === null ? null : JSON.stringify([s.guest, s.flow]);
}

function noticeLine(
  tone: NoticeModel['tone'],
  text: string,
  actions: NoticeButton[],
  close: string | null,
): NoticeModel {
  return {
    tone,
    text,
    live: false,
    actions,
    close,
  };
}

/**
 * The line under the toolbar for the page's fill. The sheet shows a login fill that waits or was refused; this line
 * shows the rest: filled, the code the next page asks for and its fill, and what the page did after the sign-in.
 */
export function noticeModel(s: PeekSnapshot | null, known: NoticeKnown = NOTHING_KNOWN): NoticeModel | null {
  const flow = s?.flow ?? null;
  if (flow === null) return null;
  const refusedCode = known.codeRefused === null ? null : codeFillText(known.codeRefused, known.os);
  const refusedLine = (text: string): NoticeModel => {
    const line = noticeLine('danger', text, [], S.close);
    return known.codeRefused === 'link-off' ? { ...line, howTo: true } : line;
  };
  switch (flow.phase) {
    case 'filled':
      return noticeLine(
        'neutral',
        fill(S.filled, { title: flow.title }),
        [{ label: S.clearFields, kind: 'clear', primary: false }],
        null,
      );
    case 'code':
      if (refusedCode !== null) return refusedLine(refusedCode);
      if (!known.otp) return null;
      return noticeLine(
        'neutral',
        fill(S.otp, { title: flow.title }),
        [{ label: S.fillCode, kind: 'fill-code', primary: true }],
        null,
      );
    case 'waiting':
      return flow.step === 'code' ? { ...noticeLine('neutral', OP.waiting, [], null), live: true } : null;
    case 'refused':
      return refusedCode === null ? null : refusedLine(refusedCode);
    case 'signed-in':
      return noticeLine('success', fill(S.signedIn, { host: flow.host }), [], S.close);
    case 'failed':
      return noticeLine(
        'danger',
        S.failed,
        [
          { label: S.tryAnother, kind: 'try-another', primary: false },
          { label: S.openOnePassword, kind: 'open-1password', primary: false },
        ],
        null,
      );
    case 'left':
      return noticeLine('neutral', S.left, [], S.close);
    case 'code-filled':
      return null;
  }
}

/**
 * Tab in the sheet: the index of its control to focus, among `count` (Cancel, then Fill or Try again), from the one at
 * `at` (-1: none of them). It wraps at either end: the focus never leaves the sheet for the page under its scrim, where
 * keys would reach the page and Escape would no longer close the sheet. Null: the sheet has no control.
 */
export function sheetTab(at: number, count: number, back: boolean): number | null {
  if (count <= 0) return null;
  if (at < 0 || at >= count) return back ? count - 1 : 0;
  return (at + (back ? count - 1 : 1)) % count;
}

/** Where a fill's answer leaves the sheet: closed when it filled or was cancelled, else showing why. */
export function sheetAfter(result: PeekFillResult): SheetStage | null {
  if (result.ok || result.code === 'cancelled') return null;
  return { phase: 'error', code: result.code };
}

/** A login fill the sheet sent, until MAIN's answer to it comes back. */
export interface OutFill {
  guest: number;
  /** The person pressed Cancel while it was out. */
  cancelled: boolean;
}

/** Adds a fill the sheet sends to `out`, the fills still out, oldest first. A Try again adds one and replaces none. */
export function sendOutFill(out: OutFill[], guest: number): OutFill {
  const sent: OutFill = { guest, cancelled: false };
  out.push(sent);
  return sent;
}

/** MAIN answered `sent`, or its call failed: only that fill leaves `out`. */
export function settleOutFill(out: OutFill[], sent: OutFill): void {
  const at = out.indexOf(sent);
  if (at !== -1) out.splice(at, 1);
}

/**
 * Cancel: marks every fill still out as cancelled and gives each guest whose fill MAIN must stop, once. A fill whose
 * sheet was closed is still out until MAIN answers it: MAIN may still be asking 1Password.
 */
export function cancelOutFills(out: readonly OutFill[]): number[] {
  const guests: number[] = [];
  for (const one of out) {
    one.cancelled = true;
    if (!guests.includes(one.guest)) guests.push(one.guest);
  }
  return guests;
}

/**
 * True when MAIN filled a fill the person had cancelled (it finished before the cancel reached MAIN): the page then
 * clears it, which empties the fields and drops its code grant.
 */
export function clearsCancelledFill(out: OutFill, result: PeekFillResult): boolean {
  return out.cancelled && result.ok;
}

export type SaveKind = 'save' | 'update' | 'make';

/** Where the page's save line is, beside MAIN's snapshot: the offer asks, a call waits, or its answer. */
export type SaveStage =
  | { phase: 'asking' }
  | { phase: 'waiting'; kind: SaveKind }
  | { phase: 'saved'; kind: 'save' | 'make'; vault: string; inBook: boolean; filled: boolean }
  | { phase: 'updated'; title: string }
  | { phase: 'failed'; kind: SaveKind; code: PeekCode }
  /** The call got no answer (the Control Panel closed, or the route gave up): 1Password may have saved. */
  | { phase: 'unknown'; kind: SaveKind }
  | { phase: 'closed' };

export type SaveAction = 'not-now' | 'save' | 'update';

/** A vault the save line's select offers; `key` names it among the others. */
export interface SaveVaultChoice {
  key: string;
  account: string;
  vaultId: string | null;
  label: string;
}

export interface SaveNoticeModel {
  tone: NoticeModel['tone'];
  text: string;
  /** In mono after the text: the username a save names. */
  username: string | null;
  /** The text names a wait that is still running. */
  live: boolean;
  /** The vault select of a save: its name, the chosen vault, and every choice. */
  vault: { name: string; label: string; choices: Array<{ key: string; label: string; checked: boolean }> } | null;
  actions: Array<{ label: string; kind: SaveAction; primary: boolean }>;
  /** The "…" menu: its name and its one row, Never for this site, for the held login `until` names; null: no menu. */
  never: { menu: string; label: string; until: number } | null;
  /** The close button's name; null: the line has none. */
  close: string | null;
}

/** What the save line reads: MAIN's held login, the offer for it, and the page's own stage. */
export interface SaveLine {
  /** The login MAIN holds for the page; null once it dropped it. */
  typed: PeekTyped | null;
  /** `POST /peek/offer`'s answer for that login; null while it is asked. */
  offer: PeekOffer | null;
  stage: SaveStage;
  /** The vault the person chose, by its key; null: the first. */
  vault: string | null;
  /** The saved accounts' names, for a select that spans several accounts. */
  accounts: readonly Pick<OnePasswordAccount, 'id' | 'label'>[];
  /** Epoch ms: the offer goes once MAIN's hold ends, as Save would have nothing to save. */
  now: number;
  /** Update is offered; {@link PASSWORD_UPDATE_ENABLED} unless a test turns it on. */
  updates?: boolean;
}

/** The vaults a save may go to, each named by its vault, and by its account too when they span several accounts. */
export function saveVaultChoices(
  vaults: readonly PeekSaveVault[],
  accounts: readonly Pick<OnePasswordAccount, 'id' | 'label'>[],
): SaveVaultChoice[] {
  const several = new Set(vaults.map((vault) => vault.account)).size > 1;
  return vaults.map(({ account, vaultId, label }) => ({
    key: JSON.stringify([account, vaultId]),
    account,
    vaultId,
    label: several
      ? fill(SAVE.vaultOf, { vault: label, account: accounts.find((one) => one.id === account)?.label ?? account })
      : label,
  }));
}

/** The chosen vault, or the first when the choice is gone or none was made. */
export function chosenVault(choices: readonly SaveVaultChoice[], key: string | null): SaveVaultChoice | null {
  return choices.find((choice) => choice.key === key) ?? choices[0] ?? null;
}

/** Make failed before 1Password was asked: the sign-up form was gone. */
const MAKE_NO_FORM: ReadonlySet<PeekCode> = new Set<PeekCode>(['no-guest', 'no-frame', 'frame-moved', 'no-form']);

function failedText(kind: SaveKind, code: PeekCode): string {
  if (kind === 'update') return SAVE.updateFailed;
  if (kind === 'make' && MAKE_NO_FORM.has(code)) return SAVE.makeNoForm;
  if (kind === 'make' && code === 'get-form') return S.getForm;
  if (kind === 'make' && code === 'busy') return S.busy;
  return SAVE.failed;
}

function saveLine(
  tone: SaveNoticeModel['tone'],
  text: string,
  over: Partial<Omit<SaveNoticeModel, 'tone' | 'text'>> = {},
): SaveNoticeModel {
  return { tone, text, username: null, live: false, vault: null, actions: [], never: null, close: S.close, ...over };
}

function askLine(line: SaveLine): SaveNoticeModel | null {
  const { typed, offer } = line;
  if (typed === null || offer === null || line.now >= typed.until) return null;
  if (offer.kind === 'update') {
    if (!(line.updates ?? PASSWORD_UPDATE_ENABLED)) return null;
    return saveLine('neutral', fill(SAVE.update, { title: offer.title }), {
      actions: [
        { label: SAVE.notNow, kind: 'not-now', primary: false },
        { label: SAVE.updateButton, kind: 'update', primary: true },
      ],
      close: null,
    });
  }
  if (offer.kind !== 'save') return null;
  const choices = saveVaultChoices(offer.vaults, line.accounts);
  const chosen = chosenVault(choices, line.vault);
  if (chosen === null) return null;
  return saveLine('neutral', SAVE.ask, {
    username: offer.username,
    vault: {
      name: fill(SAVE.vault, { vault: chosen.label }),
      label: chosen.label,
      choices: choices.map(({ key, label }) => ({ key, label, checked: key === chosen.key })),
    },
    actions: [
      { label: SAVE.notNow, kind: 'not-now', primary: false },
      { label: SAVE.save, kind: 'save', primary: true },
    ],
    never: { menu: SAVE.more, label: SAVE.never, until: typed.until },
    close: null,
  });
}

/**
 * The line under the toolbar for a login the person typed, and for Make: Save (or Update) while MAIN holds the login,
 * "Waiting for 1Password" while 1Password works, then where it was saved or why not. Never a value: the line knows the
 * host, the username and the vault.
 */
export function saveNoticeModel(line: SaveLine): SaveNoticeModel | null {
  const { stage } = line;
  switch (stage.phase) {
    case 'asking':
      return askLine(line);
    case 'waiting':
      return saveLine('neutral', OP.waiting, { live: true, close: null });
    case 'saved': {
      const { vault } = stage;
      if (!stage.filled) {
        return saveLine('neutral', fill(stage.inBook ? SAVE.madeNotFilled : SAVE.madeNotFilledNotInBook, { vault }));
      }
      return saveLine(
        stage.inBook ? 'success' : 'neutral',
        fill(stage.inBook ? SAVE.saved : SAVE.savedNotInBook, { vault }),
      );
    }
    case 'updated':
      return saveLine('success', fill(SAVE.updated, { title: stage.title }));
    case 'failed':
      return saveLine('danger', failedText(stage.kind, stage.code));
    case 'unknown':
      return saveLine('neutral', stage.kind === 'update' ? SAVE.updateLost : SAVE.lost);
    case 'closed':
      return null;
  }
}

/**
 * Make waits while the page's line runs a save (MAIN would answer it busy), and while its line, shown, says
 * 1Password's answer was lost: 1Password may have saved that login, and a second Make would save another one.
 */
export function makeHeld(
  line: Pick<SaveLine, 'stage'> & { guest: number; origin: string | null },
  guest: number,
  mainOrigin: string | null,
): boolean {
  if (line.guest !== guest) return false;
  if (line.stage.phase === 'waiting') return true;
  return line.stage.phase === 'unknown' && line.origin === mainOrigin;
}

/**
 * Whether the offer for a login MAIN newly holds may take the page's line. Not while {@link makeHeld}: the offer would
 * drop the answer of the save or Make that waits, or the lost-answer line, and Make would no longer be held. Such an
 * offer waits (`waited`) until the person closed the answer the write got, or the page shows another origin.
 */
export function offerTakesLine(
  line: (Pick<SaveLine, 'stage'> & { guest: number; origin: string | null }) | null,
  guest: number,
  mainOrigin: string | null,
  waited: boolean,
): boolean {
  if (line === null || line.guest !== guest) return true;
  if (!waited) return !makeHeld(line, guest, mainOrigin);
  if (line.stage.phase === 'waiting') return false;
  return line.stage.phase === 'closed' || line.origin !== mainOrigin;
}

/**
 * What Never for this site sends MAIN from a menu shown for the held login `until`: that login, while the page's line
 * still asks about it; null when the line moved on to another login or past asking, and then nothing is done.
 */
export function neverHold(
  line: (Pick<SaveLine, 'stage'> & { guest: number; until: number | null }) | null,
  guest: number | null,
  until: number,
): PeekHoldInput | null {
  if (line === null || guest === null || line.guest !== guest || line.until !== until) return null;
  return line.stage.phase === 'asking' ? { guest, until } : null;
}

/** Where a save, update or make answer leaves the line. `title`: the login an update named. */
export function saveAfter(kind: SaveKind, result: PeekSaveResult | PeekMakeResult, title: string): SaveStage {
  if (!result.ok) return { phase: 'failed', kind, code: result.code };
  if (kind === 'update') return { phase: 'updated', title };
  const filled = 'filled' in result ? result.filled : true;
  return { phase: 'saved', kind, vault: result.vault, inBook: result.inBook, filled };
}

/** What the passkey sheet's primary does: open the page in the default browser, or the fill sheet for a book login. */
export type PasskeyAction = { kind: 'open-browser' } | { kind: 'use-password'; login: PeekLogin };

export interface PasskeySheet {
  model: SheetModel;
  action: PasskeyAction | null;
  /** Names the request: a sheet the person closed stays closed for it. */
  key: string;
  /** Still waits for the system window. */
  live: boolean;
}

/** Names the page's last passkey request; null with none. */
export function passkeyKey(s: PeekSnapshot | null): string | null {
  const passkey = s?.passkey ?? null;
  return s === null || passkey === null ? null : JSON.stringify([s.guest, passkey.at, passkey.origin, passkey.op]);
}

/**
 * A book login with a password for `origin`, the one that asked for a passkey, whose fill goes to a sign-in form at
 * that same origin; null when Peek may not fill or none does.
 */
function passwordLogin(s: PeekSnapshot, m: PeekMatch | null, origin: string): PeekLogin | null {
  if (m === null || !m.enabled) return null;
  return m.logins.find((one) => one.methods.password && !one.missing && chooseFrame(s, one)?.origin === origin) ?? null;
}

/**
 * The sheet for the page's passkey request, by system. macOS: Portato cannot use passkeys yet, so it offers the page
 * in the default browser (`browser`, its name), or, to sign in when a book login has a password for a form at the
 * origin that asked, Use the password; it stays until the person answers. Windows: Windows Security draws its own
 * window, and the sheet waits beside it until the request ends. Linux: none. Null also once the person closed it
 * (`closed`, its key), and while the person edits the address (`editing`). The page starts it, so it takes the focus
 * on Cancel.
 */
export function passkeySheetModel(
  s: PeekSnapshot | null,
  m: PeekMatch | null,
  os: HostOs,
  browser: string,
  closed: string | null = null,
  editing = false,
): PasskeySheet | null {
  const passkey = s?.passkey ?? null;
  const key = passkeyKey(s);
  if (s === null || passkey === null || key === null || key === closed || editing || os === 'linux') return null;
  const base: SheetModel = {
    title: '',
    item: null,
    body: [],
    note: null,
    waiting: null,
    error: null,
    primary: null,
    cancel: PASSKEY.cancel,
    focusCancel: true,
  };
  const { host } = passkey;
  if (os === 'windows') {
    if (passkey.phase === 'end') return null;
    const create = passkey.op === 'create';
    const model: SheetModel = {
      ...base,
      label: create ? PASSKEY.createLabel : PASSKEY.waitLabel,
      title: fill(create ? PASSKEY.createTitle : PASSKEY.waitTitle, { host }),
      waiting: PASSKEY.waiting,
    };
    return { model, action: null, key, live: true };
  }
  const login = passkey.op === 'get' ? passwordLogin(s, m, passkey.origin) : null;
  const action: PasskeyAction = login === null ? { kind: 'open-browser' } : { kind: 'use-password', login };
  const model: SheetModel = {
    ...base,
    label: PASSKEY.label,
    title: fill(PASSKEY.title, { host }),
    body: [PASSKEY.body],
    primary: login === null ? fill(WEB.openIn, { browser }) : PASSKEY.usePassword,
    cancel: PASSKEY.close,
  };
  return { model, action, key, live: false };
}

/**
 * The passkey request the page should tell the Password book about, once per key, whether it still waits or already
 * ended: a request that ends within MAIN's push delay reaches the page only as ended. Null with none.
 */
export function passkeyAsked(s: PeekSnapshot | null): { key: string; origin: string } | null {
  const key = passkeyKey(s);
  const passkey = s?.passkey ?? null;
  return key === null || passkey === null ? null : { key, origin: passkey.origin };
}

/** A login the hint under a focused field lists. */
export interface HintRow {
  /** The book id. */
  id: string;
  letter: string;
  title: string;
  /** " · {username}" after the title, as the search rows show it; null with none. */
  user: string | null;
  line: string;
  /** Gone from 1Password: dimmed, and it cannot be picked. */
  missing: boolean;
}

export interface HintModel {
  /** Names the show: another field, or the form's other field, pops a new panel. */
  key: string;
  /** The login form the focused field is in (for a `code` field, its code form): a pick fills there. */
  form: PeekForm;
  /** The focused field, in view: its box in its frame's viewport. */
  field: PeekFieldAt & { rect: FieldRect };
  rows: HintRow[];
  /** After the rows when more logins that fill the field match than {@link HINT_ROWS_MAX}, with the key menu's keys. */
  more: string | null;
  /** The key menu's keys, when every login shows. */
  foot: string | null;
  /** Read to a screen reader once per show. */
  live: string;
}

export const HINT_ROWS_MAX = 3;

/** While the page's fill runs or what it filled stands, there is no hint: the fields hold the login, or a code is next. */
const HINT_QUIET_PHASES: ReadonlySet<PeekFlow['phase']> = new Set<PeekFlow['phase']>([
  'waiting',
  'filled',
  'code',
  'code-filled',
]);

/** Under a code field, only a fill that runs or a code that was filled quiets the hint: the code is what is next. */
const HINT_QUIET_CODE_PHASES: ReadonlySet<PeekFlow['phase']> = new Set<PeekFlow['phase']>(['waiting', 'code-filled']);

/**
 * The hint under a focused login or code field, or null when it does not show. It shows for the field MAIN says has
 * the focus and is in view, in a login form of the snapshot (a code form for a `code` field), while the key shows with
 * its dot (for a `code` field, while Peek may fill the page: a page that also makes a new password has a sign-up key
 * with no dot, and the hint is the way to its code), nothing is open over the page (`blocked`: the address is edited,
 * the picker or a sheet is open, the tab is behind) and no fill runs or stands. It lists the book logins that list that
 * form's origin and can fill the field (a password, or a one-time code for a `code` field), those 1Password still has
 * first, while one of them can be picked. The rest stay in the key menu; where that is the sign-up menu, every one
 * shows. A pick opens the sheet, or fills the code ({@link ridesGrant}).
 */
export function hintModel(
  s: PeekSnapshot | null,
  m: PeekMatch | null,
  field: PeekFieldAt | null,
  blocked: boolean,
  mac: boolean,
): HintModel | null {
  if (s === null || m === null || field === null || blocked || field.guest !== s.guest) return null;
  const key = keyButtonModel(s, m);
  const code = field.role === 'code';
  const quiet = code ? HINT_QUIET_CODE_PHASES : HINT_QUIET_PHASES;
  const shows = code ? m.enabled && s.fillable : key.visible && key.dot;
  if (!shows || (s.flow !== null && quiet.has(s.flow.phase))) return null;
  const kind = code ? 'code' : 'login';
  const form = s.forms.find((one) => one.kind === kind && one.frame === field.frame);
  const rect = field.rect;
  if (form === undefined || rect === null) return null;
  const fits = m.logins.filter(
    (login) => login.origins.includes(form.origin) && (code ? login.methods.otp : login.methods.password),
  );
  const pickable = fits.filter((login) => !login.missing);
  const first = pickable[0];
  if (first === undefined) return null;
  const logins = [...pickable, ...fits.filter((login) => login.missing)];
  // On a sign-up page the key opens the sign-up menu, which lists no login: the hint shows them all and names no keys.
  const menu = signUpForm(s) === null;
  const shown = menu ? logins.slice(0, HINT_ROWS_MAX) : logins;
  const rest = logins.length - shown.length;
  const keys = mac ? WEB.keys.keyMenu.mac : WEB.keys.keyMenu.other;
  const said = code
    ? pickable.length === 1
      ? fill(S.hint.liveCodeOne, { title: first.title })
      : fill(S.hint.liveCodeMany, { n: pickable.length })
    : pickable.length === 1
      ? fill(S.hint.liveOne, { title: first.title })
      : fill(S.hint.liveMany, { n: pickable.length });
  const live = menu ? `${said} ${fill(S.hint.liveKeys, { keys })}` : said;
  return {
    key: JSON.stringify([s.guest, field.frame, field.role]),
    form,
    field: { ...field, rect },
    rows: shown.map((login) => ({
      id: login.id,
      letter: titleLetter(login.title),
      title: login.title,
      user:
        login.username === null || login.username === '' ? null : fill(BOOK.titleLine, { username: login.username }),
      line: login.missing ? S.notFoundLine : code ? S.hint.code : S.hint.fill,
      missing: login.missing,
    })),
    more: rest > 0 ? withKeys(fill(S.hint.more, { n: rest }), WEB.keys.keyMenu, mac) : null,
    foot: rest > 0 || !menu ? null : withKeys(S.keyMenu, WEB.keys.keyMenu, mac),
    live,
  };
}

/** A box in the hint layer's own coordinates (CSS px): `getBoundingClientRect` less the layer's. */
export interface HintBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface HintPlace {
  x: number;
  /** The panel's top edge; above the field (`origin` 'bottom left'), its bottom edge, so it grows up from there. */
  y: number;
  width: number;
  /** The room on its side of the field or under the key: more rows scroll. */
  maxHeight: number;
  /** Where it grows from: the field's start edge below or above it, or the key's end. */
  origin: 'top left' | 'bottom left' | 'top right';
}

export const HINT_WIDTH_MIN = 272;
export const HINT_WIDTH_MAX = 360;
/** Under the key, the picker's width. */
const HINT_KEY_WIDTH = 340;
const HINT_GAP = 4;
const HINT_INSET = 4;
/** With less room than this under the field, and more above, the hint opens above it. */
const HINT_FLIP_ROOM = 300;
/** One login row (52 px) with the panel's padding and border: with less room than this, no hint. */
const HINT_ROOM_MIN = 72;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

/**
 * Where the hint goes for a field of the page's top frame. `page` is the `<webview>` box and `scale` its client width
 * over the guest's `innerWidth`, which covers any page and window zoom, so the field's box maps onto it. As wide as the
 * field within [{@link HINT_WIDTH_MIN}, {@link HINT_WIDTH_MAX}], at its start edge, 4 px under it; above it with less
 * than {@link HINT_FLIP_ROOM} px left below and more above. No taller than the room on that side, so never over the
 * field, and wholly inside the page, so never over the toolbar. Null when that side has less than
 * {@link HINT_ROOM_MIN} px, the page has no width or the scale is unknown.
 */
export function hintPlace(page: HintBox, scale: number, rect: FieldRect): HintPlace | null {
  if (!Number.isFinite(scale) || scale <= 0 || page.width <= 2 * HINT_INSET) return null;
  const left = page.x + rect.x * scale;
  const top = page.y + rect.y * scale;
  const bottom = top + rect.height * scale;
  const width = Math.min(clamp(rect.width * scale, HINT_WIDTH_MIN, HINT_WIDTH_MAX), page.width - 2 * HINT_INSET);
  const roomBelow = page.y + page.height - HINT_INSET - (bottom + HINT_GAP);
  const roomAbove = top - HINT_GAP - (page.y + HINT_INSET);
  const flip = roomBelow < HINT_FLIP_ROOM && roomAbove > roomBelow;
  const maxHeight = flip ? roomAbove : roomBelow;
  if (maxHeight < HINT_ROOM_MIN) return null;
  const x = clamp(left, page.x + HINT_INSET, page.x + page.width - HINT_INSET - width);
  return flip
    ? { x, y: top - HINT_GAP, width, maxHeight, origin: 'bottom left' }
    : { x, y: bottom + HINT_GAP, width, maxHeight, origin: 'top left' };
}

/**
 * Where the hint goes for a field of a subframe: under the key button (`key`), end-aligned as the picker is, wholly
 * inside the page and no taller than the room under its top. Null when that room is less than {@link HINT_ROOM_MIN} px
 * or the page has no width.
 */
export function hintKeyPlace(page: HintBox, key: HintBox): HintPlace | null {
  if (page.width <= 2 * HINT_INSET) return null;
  const width = Math.min(HINT_KEY_WIDTH, page.width - 2 * HINT_INSET);
  const y = Math.max(key.y + key.height + HINT_GAP, page.y + HINT_INSET);
  const maxHeight = page.y + page.height - HINT_INSET - y;
  if (maxHeight < HINT_ROOM_MIN) return null;
  const x = clamp(key.x + key.width - width, page.x + HINT_INSET, page.x + page.width - HINT_INSET - width);
  return { x, y, width, maxHeight, origin: 'top right' };
}
