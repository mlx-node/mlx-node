/**
 * Wire shapes of the 1Password routes, and of the calls the Control Panel sends to the 1Password helper through MAIN.
 * The page keeps a copy (`ui/src/lib/onepassword-types.ts`), pinned equal by type. No route shape here holds a secret,
 * an item value or an email: an account is the string DesktopAuth gets (the name the user typed or the account UUID),
 * the label the row shows, and the sign-in address 1Password CLI lists. The one helper reply that carries a value,
 * `key-secret`, has its own reader ({@link readKeyReply}) and never reaches a route.
 */

import type { KeyedProviderId } from '../chat/providers/types.js';

/** No app; the app without the SDK library; the library at the SDK's own path. */
export type OnePasswordAppState = 'not-found' | 'too-old' | 'ready';

export interface OnePasswordApp {
  state: OnePasswordAppState;
  /** The app version, as its Info.plist says (macOS only); null when unknown. */
  version: string | null;
}

/** allowed: approved and used in the last 10 minutes. asks: 1Password asks on next use. waiting: a Connect runs. */
export type OnePasswordAccountStatus = 'allowed' | 'asks' | 'waiting';

export interface OnePasswordAccount {
  /** What DesktopAuth gets: the account name the user typed, or the account UUID of a picked CLI account. */
  id: string;
  /** What the row shows: the typed name, or the sign-in address of a picked CLI account. */
  label: string;
  /** The sign-in address, when 1Password CLI listed it; null for a typed name. */
  url: string | null;
  status: OnePasswordAccountStatus;
}

/** How a Connect ended. */
export type OnePasswordOutcome =
  | 'allowed'
  /** 1Password answered that the approval ended: it asks again on next use. */
  | 'expired'
  | 'denied'
  | 'wrong-name'
  /** "Integrate with 1Password SDKs" is off in 1Password's Developer settings. */
  | 'link-off'
  /** Locked, quit, no answer in time, the helper stopped, or any text the table does not know (`message` holds it). */
  | 'no-answer'
  | 'cancelled';

export type OnePasswordAttemptPhase = 'waiting' | OnePasswordOutcome;

/** The last Connect: one at a time. */
export interface OnePasswordAttempt {
  /** Tells one attempt from the next. */
  seq: number;
  /** The account id DesktopAuth got. */
  account: string;
  label: string;
  /** The sign-in address of a picked CLI account, so Try again keeps it; null for a typed name. */
  url: string | null;
  phase: OnePasswordAttemptPhase;
  /** The SDK's or the helper's own words for `no-answer`; null otherwise. Never an item value. */
  message: string | null;
}

/** `GET /api/onepassword` and the answer of every 1Password mutation. */
export interface OnePasswordState {
  /** Connect can reach the helper in this build (the desktop app); false in a dev harness without MAIN. */
  available: boolean;
  app: OnePasswordApp;
  accounts: OnePasswordAccount[];
  attempt: OnePasswordAttempt | null;
  /** When the app was last looked for, ms since the epoch. */
  checkedAt: number;
}

/** One account 1Password CLI lists: its sign-in address and the account UUID DesktopAuth also takes. */
export interface OnePasswordCliAccount {
  url: string;
  accountUuid: string;
}

/** `GET /api/onepassword/cli-accounts`: empty when 1Password CLI is not installed or did not answer. */
export interface OnePasswordCliAccounts {
  installed: boolean;
  accounts: OnePasswordCliAccount[];
}

/** `POST /api/onepassword/connect`: a typed name (`account` only), or a picked CLI account (its UUID and address). */
export interface OnePasswordConnectInput {
  account: string;
  url?: string;
}

/**
 * `GET /api/onepassword/switch`: whether the 1Password app runs, and whether "Integrate with 1Password SDKs" is on, as
 * MAIN reads them from launchd with no prompt (macOS only). `unknown` when MAIN cannot tell: another system, a failed
 * read, or 1Password closed, which then publishes nothing of its switch.
 */
export interface OnePasswordSwitch {
  app: 'running' | 'closed' | 'unknown';
  sdk: 'on' | 'off' | 'unknown';
}

/** At most this many accounts are kept. */
export const ONEPASSWORD_ACCOUNTS_MAX = 10;
/** An account id, label or address is at most this long. */
export const ONEPASSWORD_FIELD_MAX = 128;
/** 1Password ends an approval after this long without use. */
export const ONEPASSWORD_IDLE_MS = 10 * 60_000;

// ── The Password book ───────────────────────────────────────────────────────────────────────────────────────────
// The 1Password items Portato may ask for, by reference: where each lives and what it holds, never a value.

/** A website's autofill rule, as 1Password keeps it. */
export type BookAutofill = 'anywhere' | 'exact' | 'never';

export interface BookWebsite {
  url: string;
  autofill: BookAutofill;
}

/** Which ways of signing in the item has. */
export interface BookMethods {
  password: boolean;
  otp: boolean;
  passkey: boolean;
}

export interface BookLogin {
  /** `pb_` and 8 lowercase hex digits, minted when the login is added. */
  id: string;
  /** The 1Password account id (`OnePasswordAccount.id`). */
  account: string;
  vaultId: string;
  itemId: string;
  title: string;
  username: string | null;
  /** The vault's title when the login was added. */
  vault: string;
  websites: BookWebsite[];
  methods: BookMethods;
  addedAt: number;
}

export interface BookSettings {
  /** "Sign in from Peek". */
  peek: boolean;
  /** "Agents can ask to sign in". */
  agents: boolean;
}

export interface BookLoginView extends BookLogin {
  /** The host of the first website, ASCII; null with no website. */
  host: string | null;
  /** False when the login has websites and none of them can ever fill: plain http on a host that is not loopback. */
  https: boolean;
  /** 1Password answered that the item is gone. */
  missing: boolean;
}

/** What a linked key is for: a web search provider's key, or a saved remote host's bearer token. */
export type BookKeyUse = { kind: 'provider'; provider: KeyedProviderId } | { kind: 'remote'; hostId: string };

/** One field of a 1Password item that holds an API key, by reference, and what it is for; never its value. */
export interface BookKey {
  /** `pb_` and 8 lowercase hex digits, minted when the key is added; no login has the same id. */
  id: string;
  /** The 1Password account id (`OnePasswordAccount.id`). */
  account: string;
  vaultId: string;
  itemId: string;
  /** The field's section; null for a built-in field. */
  sectionId: string | null;
  fieldId: string;
  /** The item's title when the key was added. */
  item: string;
  /** The field's title when the key was added. */
  field: string;
  /** The vault's title when the key was added. */
  vault: string;
  use: BookKeyUse;
  addedAt: number;
}

/** `GET /api/onepassword/book` and the answer of every Password book change. */
export interface PasswordBookState {
  /** The book can reach 1Password in this build (the desktop app). */
  available: boolean;
  /** At least one 1Password account is saved. */
  connected: boolean;
  settings: BookSettings;
  logins: BookLoginView[];
  keys: BookKey[];
}

/** One item Add from 1Password may offer. */
export interface BookCandidate {
  vaultId: string;
  itemId: string;
  title: string;
  /**
   * A login's username once `POST /api/onepassword/book/usernames` read it (the book keeps it for later lists); null for
   * an API key item, a login with none, or one not read yet.
   */
  username: string | null;
  /** The host of the first website, ASCII; null with no website. */
  host: string | null;
  /** The vault's title. */
  vault: string;
  inBook: boolean;
}

export interface BookCandidateAccount {
  account: string;
  label: string;
  items: BookCandidate[];
  /** Why this account listed nothing; null when it answered. */
  error: OnePasswordHelperCode | null;
}

/** `GET /api/onepassword/book/candidates?kind=logins|keys`: one entry per saved account, in their order. */
export interface BookCandidates {
  kind: 'logins' | 'keys';
  accounts: BookCandidateAccount[];
}

/** `POST /api/onepassword/book`: picked items of one account. */
export interface BookAddInput {
  account: string;
  picks: Array<{ vaultId: string; itemId: string }>;
}

/** `POST /api/onepassword/book/usernames`: logins of one account whose usernames to read. */
export interface BookUsernamesInput {
  account: string;
  items: Array<{ vaultId: string; itemId: string }>;
}

/**
 * The answer of `POST /api/onepassword/book/usernames`: the logins 1Password read in time, each once; one not read is
 * left out. Only usernames: no password or code leaves the helper.
 */
export interface BookUsernames {
  usernames: Array<{ vaultId: string; itemId: string; username: string | null }>;
}

/** `PUT /api/onepassword/book/settings`: the switches to change. */
export interface BookSettingsInput {
  peek?: boolean;
  agents?: boolean;
}

/** `GET /api/onepassword/book/fields?account=&vaultId=&itemId=`: the fields of one key item; never a value. */
export interface BookKeyFields {
  account: string;
  vaultId: string;
  itemId: string;
  /** The item's title. */
  title: string;
  /** Every field but a one-time code field, by place and kind. */
  fields: OnePasswordHelperField[];
}

/** `POST /api/onepassword/book/keys`: one field of one item of a saved account, and what it is for. */
export interface BookKeyAddInput {
  account: string;
  vaultId: string;
  itemId: string;
  sectionId: string | null;
  fieldId: string;
  use: BookKeyUse;
}

/** At most this many logins are kept. */
export const BOOK_LOGINS_MAX = 500;
/** One Add takes at most this many picks. */
export const BOOK_PICKS_MAX = 50;
/** One usernames read takes at most this many logins: the helper's own bound. */
export const BOOK_USERNAMES_MAX = 300;
/** At most this many API keys are kept. */
export const BOOK_KEYS_MAX = 50;
/** Every 1Password call of one book list or one Add shares this wait: the first may wait for Touch ID. */
export const BOOK_WAIT_MS = 120_000;
/** The page waits this long for a book list or an Add, past the server's whole wait, so it never gives up first. */
export const BOOK_CALL_MS = BOOK_WAIT_MS + 15_000;

// ── The helper calls (Control Panel → MAIN → helper) ────────────────────────────────────────────────────────────
// A copy of the relay half of `@mlx-node/desktop`'s `onepassword/protocol.ts`, pinned equal by type there.

/**
 * switch: MAIN reads it from launchd and asks the helper nothing; it names no account. status: MAIN answers it itself
 * and asks the helper nothing. connect: create the account's SDK client when there is none, then list vaults once. forget: drop its client. vaults, items, describe: metadata only (titles, websites, field
 * names and kinds), never a value. usernames: the usernames of the logins it names, read for at most 15 s. resolve-key:
 * the value of one field of an item that is not a login, never a one-time code; a null section is a built-in field.
 */
export type OnePasswordHelperRequest =
  | { op: 'switch' }
  | { op: 'status'; account: string }
  | { op: 'connect'; account: string }
  | { op: 'forget'; account: string }
  | { op: 'vaults'; account: string }
  | { op: 'items'; account: string; kind: 'logins' | 'keys' }
  | { op: 'usernames'; account: string; items: OnePasswordHelperItemPlace[] }
  | { op: 'describe'; account: string; vaultId: string; itemId: string }
  | { op: 'resolve-key'; account: string; vaultId: string; itemId: string; sectionId: string | null; fieldId: string };

/** What went wrong, for every op except Connect: never the SDK's text. */
export type OnePasswordHelperCode =
  | 'link-off'
  | 'channel'
  | 'expired'
  | 'rate-limited'
  | 'refused'
  | 'not-found'
  | 'not-for-site'
  | 'not-https'
  | 'no-field'
  | 'not-allowed'
  | 'unchanged'
  | 'busy'
  | 'timed-out'
  | 'failed';

/** The SDK error classes the helper can tell apart; null for any other error. */
export type OnePasswordSdkErrorName = 'DesktopSessionExpired' | 'RateLimitExceeded' | 'AuthExpired';

export type OnePasswordHelperAutofill = 'anywhere' | 'exact' | 'never';

export interface OnePasswordHelperWebsite {
  url: string;
  autofill: OnePasswordHelperAutofill;
}

export type OnePasswordHelperCategory = 'login' | 'password' | 'api' | 'note' | 'server' | 'database';

export interface OnePasswordHelperVault {
  id: string;
  title: string;
  personal: boolean;
}

export interface OnePasswordHelperItem {
  vaultId: string;
  /** The vault's title. */
  vault: string;
  itemId: string;
  title: string;
  category: OnePasswordHelperCategory;
  websites: OnePasswordHelperWebsite[];
  /** Always null: a list reads no item whole. A login's username comes from the `usernames` op. */
  username: null;
}

/** Where one item lives: what the `usernames` op asks for. */
export interface OnePasswordHelperItemPlace {
  vaultId: string;
  itemId: string;
}

/** A login's username as the `usernames` op read it; null for none, an item that is not a login, or a failed read. */
export interface OnePasswordHelperUsername {
  vaultId: string;
  itemId: string;
  username: string | null;
}

/** A field's place and kind; never its value, and never a one-time code field. */
export interface OnePasswordHelperField {
  id: string;
  sectionId: string | null;
  title: string;
  type: 'text' | 'concealed' | 'email' | 'url' | 'other';
}

export interface OnePasswordHelperItemInfo {
  vaultId: string;
  itemId: string;
  title: string;
  category: OnePasswordHelperCategory;
  websites: OnePasswordHelperWebsite[];
  /** Logins only. */
  username: string | null;
  methods: { password: boolean; otp: boolean };
  /** Items other than logins only; `[]` for a login. */
  fields: OnePasswordHelperField[];
}

export type OnePasswordHelperReply =
  /** `switch` only: MAIN's read of the app and its SDK switch. */
  | { kind: 'switch'; app: OnePasswordSwitch['app']; sdk: OnePasswordSwitch['sdk'] }
  /**
   * `status` only: when 1Password last answered a call of the account in the helper running now (epoch ms); null for
   * none. A restarted helper, a Forget, or an answer that says the approval ended or failed clears it.
   */
  | { kind: 'status'; okAt: number | null }
  | { kind: 'ok' }
  /** Connect only: the SDK threw: its class when typed, and its message. */
  | { kind: 'sdk-error'; name: OnePasswordSdkErrorName | null; message: string }
  /** No answer from the helper: it stopped, never started, or the app is quitting. */
  | { kind: 'stopped'; message: string }
  | { kind: 'code'; code: OnePasswordHelperCode }
  | { kind: 'vaults'; vaults: OnePasswordHelperVault[] }
  | { kind: 'items'; items: OnePasswordHelperItem[] }
  /** `usernames` only: the items it read, each once, by vault; an item not read in time is left out. */
  | { kind: 'usernames'; usernames: OnePasswordHelperUsername[] }
  | { kind: 'item'; item: OnePasswordHelperItemInfo }
  /** `resolve-key` only: the field's value. Read by {@link readKeyReply} alone. */
  | { kind: 'key-secret'; value: string };

/** The replies {@link readHelperReply} reads: every kind but the one that carries a value. */
export type OnePasswordInfoReply = Exclude<OnePasswordHelperReply, { kind: 'key-secret' }>;

/** The replies a `resolve-key` can get. */
export type OnePasswordKeyReply = Extract<OnePasswordHelperReply, { kind: 'key-secret' | 'stopped' | 'code' }>;

/** The replies a Connect can get. */
export type OnePasswordConnectReply = Extract<
  OnePasswordHelperReply,
  { kind: 'ok' | 'sdk-error' | 'stopped' | 'code' }
>;

/** A login's username is 1 to this many characters: the helper cuts a longer one here. */
export const HELPER_USERNAME_MAX = 256;

const SDK_ERROR_NAMES: ReadonlySet<string> = new Set(['DesktopSessionExpired', 'RateLimitExceeded', 'AuthExpired']);

const HELPER_CODES: ReadonlySet<string> = new Set<OnePasswordHelperCode>([
  'link-off',
  'channel',
  'expired',
  'rate-limited',
  'refused',
  'not-found',
  'not-for-site',
  'not-https',
  'no-field',
  'not-allowed',
  'unchanged',
  'busy',
  'timed-out',
  'failed',
]);

const CATEGORIES: ReadonlySet<string> = new Set<OnePasswordHelperCategory>([
  'login',
  'password',
  'api',
  'note',
  'server',
  'database',
]);

const AUTOFILLS: ReadonlySet<string> = new Set<OnePasswordHelperAutofill>(['anywhere', 'exact', 'never']);

const SWITCH_APPS: ReadonlySet<unknown> = new Set<OnePasswordSwitch['app']>(['running', 'closed', 'unknown']);
const SWITCH_SDKS: ReadonlySet<unknown> = new Set<OnePasswordSwitch['sdk']>(['on', 'off', 'unknown']);

const FIELD_TYPES: ReadonlySet<string> = new Set<OnePasswordHelperField['type']>([
  'text',
  'concealed',
  'email',
  'url',
  'other',
]);

type Fields = Record<string, unknown>;

/** A plain object with exactly `count` keys. */
function exact(value: unknown, count: number): value is Fields {
  return typeof value === 'object' && value !== null && !Array.isArray(value) && Object.keys(value).length === count;
}

/** Every element read by `read`, or null when any one is not. */
function listOf<T>(value: unknown, read: (element: unknown) => T | null): T[] | null {
  if (!Array.isArray(value)) return null;
  const out: T[] = [];
  for (const element of value) {
    const checked = read(element);
    if (checked === null) return null;
    out.push(checked);
  }
  return out;
}

function isText(value: unknown): value is string {
  return typeof value === 'string';
}

function readWebsite(value: unknown): OnePasswordHelperWebsite | null {
  if (!exact(value, 2) || !isText(value.url) || !isText(value.autofill) || !AUTOFILLS.has(value.autofill)) return null;
  return { url: value.url, autofill: value.autofill as OnePasswordHelperAutofill };
}

function readVault(value: unknown): OnePasswordHelperVault | null {
  if (!exact(value, 3) || !isText(value.id) || !isText(value.title) || typeof value.personal !== 'boolean') return null;
  return { id: value.id, title: value.title, personal: value.personal };
}

function readCategory(value: unknown): OnePasswordHelperCategory | null {
  return isText(value) && CATEGORIES.has(value) ? (value as OnePasswordHelperCategory) : null;
}

function readItem(value: unknown): OnePasswordHelperItem | null {
  if (!exact(value, 7) || !isText(value.vaultId) || !isText(value.vault) || !isText(value.itemId)) return null;
  if (!isText(value.title) || value.username !== null) return null;
  const category = readCategory(value.category);
  const websites = listOf(value.websites, readWebsite);
  if (category === null || websites === null) return null;
  return {
    vaultId: value.vaultId,
    vault: value.vault,
    itemId: value.itemId,
    title: value.title,
    category,
    websites,
    username: null,
  };
}

/** A username the helper sends: null, or 1 to {@link HELPER_USERNAME_MAX} characters. */
function isUsername(value: unknown): value is string | null {
  return value === null || (isText(value) && value !== '' && value.length <= HELPER_USERNAME_MAX);
}

function readUsername(value: unknown): OnePasswordHelperUsername | null {
  if (!exact(value, 3) || !isText(value.vaultId) || !isText(value.itemId) || !isUsername(value.username)) return null;
  return { vaultId: value.vaultId, itemId: value.itemId, username: value.username };
}

function readField(value: unknown): OnePasswordHelperField | null {
  if (!exact(value, 4) || !isText(value.id) || !isText(value.title)) return null;
  if (value.sectionId !== null && !isText(value.sectionId)) return null;
  if (!isText(value.type) || !FIELD_TYPES.has(value.type)) return null;
  return {
    id: value.id,
    sectionId: value.sectionId,
    title: value.title,
    type: value.type as OnePasswordHelperField['type'],
  };
}

function readItemInfo(value: unknown): OnePasswordHelperItemInfo | null {
  if (!exact(value, 8) || !isText(value.vaultId) || !isText(value.itemId) || !isText(value.title)) return null;
  if (value.username !== null && !isText(value.username)) return null;
  const methods = value.methods;
  if (!exact(methods, 2) || typeof methods.password !== 'boolean' || typeof methods.otp !== 'boolean') return null;
  const category = readCategory(value.category);
  const websites = listOf(value.websites, readWebsite);
  const fields = listOf(value.fields, readField);
  if (category === null || websites === null || fields === null) return null;
  return {
    vaultId: value.vaultId,
    itemId: value.itemId,
    title: value.title,
    category,
    websites,
    username: value.username,
    methods: { password: methods.password, otp: methods.otp },
    fields,
  };
}

/**
 * The helper's reply, or null for any other shape: every kind with exactly its keys, and every list element checked.
 * No kind that carries a value is read here, `key-secret` included.
 */
export function readHelperReply(value: unknown): OnePasswordInfoReply | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const v = value as Fields;
  const keys = Object.keys(v).length;
  switch (v.kind) {
    case 'switch':
      return keys === 3 && SWITCH_APPS.has(v.app) && SWITCH_SDKS.has(v.sdk)
        ? { kind: 'switch', app: v.app as OnePasswordSwitch['app'], sdk: v.sdk as OnePasswordSwitch['sdk'] }
        : null;
    case 'status':
      return keys === 2 && (v.okAt === null || (typeof v.okAt === 'number' && Number.isFinite(v.okAt)))
        ? { kind: 'status', okAt: v.okAt }
        : null;
    case 'ok':
      return keys === 1 ? { kind: 'ok' } : null;
    case 'stopped':
      return keys === 2 && isText(v.message) ? { kind: 'stopped', message: v.message } : null;
    case 'sdk-error':
      if (keys !== 3 || !isText(v.message)) return null;
      if (v.name !== null && !(isText(v.name) && SDK_ERROR_NAMES.has(v.name))) return null;
      return { kind: 'sdk-error', name: v.name as OnePasswordSdkErrorName | null, message: v.message };
    case 'code':
      return keys === 2 && isText(v.code) && HELPER_CODES.has(v.code)
        ? { kind: 'code', code: v.code as OnePasswordHelperCode }
        : null;
    case 'vaults': {
      const vaults = keys === 2 ? listOf(v.vaults, readVault) : null;
      return vaults === null ? null : { kind: 'vaults', vaults };
    }
    case 'items': {
      const items = keys === 2 ? listOf(v.items, readItem) : null;
      return items === null ? null : { kind: 'items', items };
    }
    case 'usernames': {
      if (keys !== 2 || !Array.isArray(v.usernames) || v.usernames.length > BOOK_USERNAMES_MAX) return null;
      const usernames = listOf(v.usernames, readUsername);
      return usernames === null ? null : { kind: 'usernames', usernames };
    }
    case 'item': {
      const item = keys === 2 ? readItemInfo(v.item) : null;
      return item === null ? null : { kind: 'item', item };
    }
    default:
      return null;
  }
}

/** A `resolve-key` reply, or null for any other: the only reader that takes `key-secret`, with a non-empty value. */
export function readKeyReply(value: unknown): OnePasswordKeyReply | null {
  if (typeof value === 'object' && value !== null && !Array.isArray(value) && (value as Fields).kind === 'key-secret') {
    const v = value as Fields;
    return Object.keys(v).length === 2 && isText(v.value) && v.value !== ''
      ? { kind: 'key-secret', value: v.value }
      : null;
  }
  const reply = readHelperReply(value);
  return reply !== null && (reply.kind === 'stopped' || reply.kind === 'code') ? reply : null;
}

/** The time a `status` reply holds; null for none, and for any other reply. */
export function readStatusReply(value: unknown): number | null {
  const reply = readHelperReply(value);
  return reply?.kind === 'status' ? reply.okAt : null;
}

/** What a `switch` reply says; both `unknown` for any other reply. */
export function readSwitchReply(value: unknown): OnePasswordSwitch {
  const reply = readHelperReply(value);
  return reply?.kind === 'switch' ? { app: reply.app, sdk: reply.sdk } : { app: 'unknown', sdk: 'unknown' };
}

/** A Connect's reply, or null for any other. */
export function readConnectReply(value: unknown): OnePasswordConnectReply | null {
  const reply = readHelperReply(value);
  if (reply === null) return null;
  return reply.kind === 'ok' || reply.kind === 'sdk-error' || reply.kind === 'stopped' || reply.kind === 'code'
    ? reply
    : null;
}
