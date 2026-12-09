/**
 * Wire shapes of the 1Password routes. The host keeps a copy (`src/onepassword/types.ts`), pinned equal by type. No
 * shape here holds a secret, an item value or an email.
 */

import type { KeyedProviderId } from './providers-types';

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

/**
 * `GET /api/onepassword/switch`: whether the 1Password app runs, and whether "Integrate with 1Password SDKs" is on, as
 * MAIN reads them with no prompt (macOS only). `unknown` when MAIN cannot tell; a closed app says nothing of its switch.
 */
export interface OnePasswordSwitch {
  app: 'running' | 'closed' | 'unknown';
  sdk: 'on' | 'off' | 'unknown';
}

/** `POST /api/onepassword/connect`: a typed name (`account` only), or a picked CLI account (its UUID and address). */
export interface OnePasswordConnectInput {
  account: string;
  url?: string;
}

/** At most this many accounts are kept. */
export const ONEPASSWORD_ACCOUNTS_MAX = 10;
/** An account id, label or address is at most this long. */
export const ONEPASSWORD_FIELD_MAX = 128;
/** 1Password ends an approval after this long without use. */
export const ONEPASSWORD_IDLE_MS = 10 * 60_000;

/** What went wrong in a 1Password call other than Connect: never 1Password's own text. */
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

/** The answer of `POST /api/onepassword/book/usernames`: the logins 1Password read in time; one not read is left out. */
export interface BookUsernames {
  usernames: Array<{ vaultId: string; itemId: string; username: string | null }>;
}

/** `PUT /api/onepassword/book/settings`: the switches to change. */
export interface BookSettingsInput {
  peek?: boolean;
  agents?: boolean;
}

/** A field's place and kind; never its value, and never a one-time code field. */
export interface OnePasswordHelperField {
  id: string;
  sectionId: string | null;
  title: string;
  type: 'text' | 'concealed' | 'email' | 'url' | 'other';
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
/** One usernames read takes at most this many logins. */
export const BOOK_USERNAMES_MAX = 300;
/** At most this many API keys are kept. */
export const BOOK_KEYS_MAX = 50;
/** Every 1Password call of one book list or one Add shares this wait: the first may wait for Touch ID. */
export const BOOK_WAIT_MS = 120_000;
/** The page waits this long for a book list or an Add, past the server's whole wait, so it never gives up first. */
export const BOOK_CALL_MS = BOOK_WAIT_MS + 15_000;
