/**
 * Peek sign-in as the Control Panel sees it: a copy of the call half of `@mlx-node/desktop`'s
 * `onepassword/peek-protocol.ts` (the calls MAIN's coordinator takes and what it answers, pinned equal by type there),
 * and the shapes of the `/api/onepassword/peek/*` routes, which the page copies (`ui/src/lib/peek-types.ts`). No shape
 * here holds a value: a fill's answer names the parts it filled, never their text, and a save names where the login
 * went, never its password, which stays in MAIN and the helper.
 */

import type { BookMethods, OnePasswordHelperCode } from './types.js';

export type PeekFormKind = 'login' | 'code' | 'signup';

/** One kind of form in one frame of a page. */
export interface PeekForm {
  /** MAIN's key for the frame. */
  frame: string;
  /** The frame's origin when it reported; always one a login may be filled into. */
  origin: string;
  host: string;
  kind: PeekFormKind;
  /** The page's main frame. */
  top: boolean;
  /** A `signup` form that declares GET: Make is not offered for it. False for any other kind. */
  getForm: boolean;
}

/**
 * Which fill a sheet or an agent card approved: the login, the one-time code after it that the login's approval covers
 * (`code`), or, from the person's own sheet only, one one-time code alone (`code-only`).
 */
export type PeekStep = 'login' | 'code' | 'code-only';

export type FilledPart = 'username' | 'password' | 'one-time code';

/** Why MAIN did not fill: 1Password's code, or one of MAIN's own. */
export type PeekCode =
  | OnePasswordHelperCode
  | 'off'
  | 'no-guest'
  | 'no-frame'
  | 'frame-moved'
  | 'no-form'
  | 'get-form'
  | 'no-grant'
  | 'cancelled';

/** Who approved a fill: the person, or the agent session (its id; never its socket key). */
export type PeekOwner = 'person' | `agent:${string}`;

/** What one Peek page's live grant allows: the one-time code of the login the person or an agent approved. */
export interface PeekGrant {
  account: string;
  vaultId: string;
  itemId: string;
  title: string;
  /** The registrable domain of the filled frame, or its origin when it has none. */
  site: string;
  /** Epoch ms. */
  until: number;
  /** The one code was released. */
  codeDone: boolean;
  owner: PeekOwner;
}

/** A Peek page with a sign-in form, for a caller that picks the page itself (an agent). */
export interface PeekTarget {
  guest: number;
  title: string;
  mainOrigin: string | null;
  /** When the page last took the focus (epoch ms); 0 when it never did. */
  focusedAt: number;
  /** Forms in frames a login may fill; a page with none is listed only for {@link PeekTarget.httpLogin}. */
  forms: PeekForm[];
  grant: PeekGrant | null;
  /** A frame of plain http on a host that is not loopback shows a login form: no login may fill it. */
  httpLogin: boolean;
}

/** A login the person typed into a page and submitted, which MAIN holds for a save: never its password. */
export interface PeekHeld {
  /** The origin of the frame it was typed in. */
  origin: string;
  host: string;
  username: string | null;
  /** Epoch ms: MAIN drops it then. */
  until: number;
}

/** A login saved to 1Password from Peek, as the Password book keeps it: never its password. */
export interface PeekSaved {
  vaultId: string;
  itemId: string;
  /** The vault's title. */
  vault: string;
  title: string;
  username: string | null;
  /** Its one website: the origin it was typed or made at. */
  url: string;
}

/** Where a login MAIN said 1Password saved is; the Control Panel names it to MAIN once its book took it. */
export interface PeekKept {
  account: string;
  vaultId: string;
  itemId: string;
}

/** Control Panel → MAIN. */
export type PeekRequest =
  | { op: 'targets' }
  | {
      op: 'fill';
      guest: number;
      frame: string;
      /** The frame origin the sheet or the agent card showed. */
      origin: string;
      account: string;
      vaultId: string;
      itemId: string;
      title: string;
      step: PeekStep;
      owner: PeekOwner;
      /**
       * Epoch ms: the end of the approval's 2 minutes, from the person's Fill or Fill once. MAIN takes no later end than
       * its own now plus `CODE_GRANT_MS`; the password goes out and the code's grant ends by then.
       */
      until: number;
    }
  | { op: 'cancel'; guest: number }
  /** Ends the page's fill in flight only when `owner` asked for it: an agent's call went before 1Password answered. */
  | { op: 'cancel-fill'; guest: number; owner: PeekOwner }
  /** Ends the page's fill in flight, then empties the last fill and drops its grant and its notice. */
  | { op: 'clear'; guest: number }
  /**
   * Empties the person's fill that MAIN filled before the page's Cancel came, as `clear` does, only while it is still the
   * page's last fill and no fill runs: a fill that came after is left alone.
   */
  | { op: 'clear-cancelled'; guest: number }
  /** Drops every page's one-time code grant of `owner`: what its Fill once ran for ended or was stopped. */
  | { op: 'drop-grant'; owner: PeekOwner }
  /** Opens the 1Password app; no item in it. */
  | { op: 'open-1password' }
  /**
   * Whether MAIN keeps a password the person types into a page and submits, for a save: only while `on`, and never
   * for a site in `neverSave` (registrable domains, or origins where there is none).
   */
  | { op: 'capture'; on: boolean; neverSave: string[] }
  /** The page's held login. */
  | { op: 'typed'; guest: number }
  /** Not now and Never: drops the page's held login while it is the one `until` names (as for a save). */
  | { op: 'drop-typed'; guest: number; until: number }
  /**
   * Saves the held login as a new 1Password login; a null vault is the account's personal vault. `until` names the
   * held login the person was shown (its {@link PeekHeld.until}): a page that holds another one is not saved.
   */
  | { op: 'save'; guest: number; account: string; vaultId: string | null; until: number }
  /** Writes the held password into the login the Control Panel offered to update; `until` as for a save. */
  | { op: 'update'; guest: number; account: string; vaultId: string; itemId: string; until: number }
  /**
   * Make a strong password: 1Password makes and saves it, and MAIN fills the frame's new-password fields. `origin` is
   * the frame origin the sign-up menu showed.
   */
  | { op: 'make'; guest: number; frame: string; origin: string; account: string; vaultId: string | null };

/** MAIN → Control Panel. */
export type PeekReply =
  | { kind: 'targets'; targets: PeekTarget[] }
  | { kind: 'filled'; filled: FilledPart[] }
  | { kind: 'ok' }
  | { kind: 'refused'; code: PeekCode }
  | { kind: 'typed'; typed: PeekHeld | null }
  | { kind: 'saved'; saved: PeekSaved }
  /** `code`: why the made password was not filled; null when it was. */
  | { kind: 'made'; saved: PeekSaved; code: PeekCode | null }
  /** A save, an update or a make 1Password got and never answered: it may have saved the login. */
  | { kind: 'lost' };

/**
 * Whether Update is offered: a copy of MAIN's `PASSWORD_UPDATE_ENABLED`, off until the owner checked that 1Password
 * keeps a passkey and the password history through it.
 */
export const PASSWORD_UPDATE_ENABLED = false;

/** MAIN's bounds, so every call the Control Panel sends is one MAIN's reader takes. */
export const PEEK_FRAME_KEY_MAX = 64;
export const PEEK_ORIGIN_MAX = 2048;
export const PEEK_TITLE_MAX = 256;
export const PEEK_FORMS_MAX = 64;
export const PEEK_NEVER_SAVE_MAX = 500;
export const PEEK_USERNAME_MAX = 256;
const PEEK_ID_MAX = 128;
/** The 2 minutes one approval covers, a password and then one one-time code: MAIN's `CODE_GRANT_MS`. */
export const PEEK_APPROVAL_MS = 2 * 60_000;

// ── The routes ──────────────────────────────────────────────────────────────────────────────────────────────────

/** A Password book login that may fill one of the asked origins (the Control Panel's hint; MAIN decides). */
export interface PeekLogin {
  /** The book id. */
  id: string;
  title: string;
  username: string | null;
  /** The vault's title. */
  vault: string;
  methods: BookMethods;
  /** Which of the asked origins it matches. */
  origins: string[];
  /** 1Password answered that the item is gone. */
  missing: boolean;
}

/** `POST /api/onepassword/peek/match`. */
export interface PeekMatch {
  /** 1Password is reachable, an account is connected, and "Sign in from Peek" is on. */
  enabled: boolean;
  logins: PeekLogin[];
}

/** A book login by its id, or an item of a saved account that search found (the person's fill only). */
export type PeekPick = { book: string } | { account: string; vaultId: string; itemId: string };

/** `POST /api/onepassword/peek/fill`. */
export interface PeekFillInput {
  guest: number;
  frame: string;
  /** The form origin the sheet showed. */
  origin: string;
  pick: PeekPick;
  step: PeekStep;
}

export type PeekFillResult = { ok: true; filled: FilledPart[] } | { ok: false; code: PeekCode };

/** `POST /api/onepassword/peek/match` takes 1 to this many origins. */
export const PEEK_MATCH_ORIGINS_MAX = 16;

/** One login that search found in 1Password: picked, it fills once and is not added to the book. */
export interface PeekSearchResult {
  account: string;
  vaultId: string;
  itemId: string;
  title: string;
  /** Once the book read it (`POST /api/onepassword/book/usernames`); null with none, or not read yet. */
  username: string | null;
  /** The vault's title. */
  vault: string;
  /** The host of its first website; null with none. */
  savedFor: string | null;
  /** One of its websites fills the asked origin, so the person may pick it. */
  matches: boolean;
}

/** `GET /api/onepassword/peek/search?q=&origin=`. */
export interface PeekSearch {
  results: PeekSearchResult[];
}

/** A search names at most this many characters, and answers at most this many logins. */
export const PEEK_SEARCH_QUERY_MAX = 128;
export const PEEK_SEARCH_RESULTS_MAX = 20;

/** A vault a save may go to. A null vault is the account's personal vault, which 1Password finds by itself. */
export interface PeekSaveVault {
  account: string;
  vaultId: string | null;
  label: string;
}

/** What the person is offered for the page's held login: nothing, Save, or Update of the book login it matches. */
export type PeekOffer =
  | { kind: 'none' }
  | { kind: 'save'; username: string | null; vaults: PeekSaveVault[] }
  | { kind: 'update'; book: string; title: string };

/** `POST /api/onepassword/peek/save`. `until`: the held login the line showed, by its `until`. */
export interface PeekSaveInput {
  guest: number;
  account: string;
  vaultId: string | null;
  until: number;
}

/** `POST /api/onepassword/peek/update`: the book login the offer named; `until` as for a save. */
export interface PeekUpdateInput {
  guest: number;
  book: string;
  until: number;
}

/** `POST /api/onepassword/peek/not-now` and `/never`: the held login the line showed, by its `until`. */
export interface PeekHoldInput {
  guest: number;
  until: number;
}

/** `POST /api/onepassword/peek/make`: the frame whose sign-up form gets the password, at the origin the menu showed. */
export interface PeekMakeInput {
  guest: number;
  frame: string;
  origin: string;
  account: string;
  vaultId: string | null;
}

/** Save and Update: the vault the login is in now, and whether the Password book has it. */
export type PeekSaveResult = { ok: true; vault: string; inBook: boolean } | { ok: false; code: PeekCode };

/**
 * Make: the vault the login was saved in, whether the Password book took it, and whether the page's form got the
 * password.
 */
export type PeekMakeResult =
  | { ok: true; vault: string; inBook: boolean; filled: boolean }
  | { ok: false; code: PeekCode };

/** `POST /api/onepassword/peek/passkey-seen`: the origin of a page that asked for a passkey. */
export interface PeekPasskeySeenInput {
  origin: string;
}

// ── Reading MAIN's reply ────────────────────────────────────────────────────────────────────────────────────────

const PEEK_CODES: Readonly<Record<PeekCode, true>> = {
  'link-off': true,
  channel: true,
  expired: true,
  'rate-limited': true,
  refused: true,
  'not-found': true,
  'not-for-site': true,
  'not-https': true,
  'no-field': true,
  'not-allowed': true,
  unchanged: true,
  busy: true,
  'timed-out': true,
  failed: true,
  off: true,
  'no-guest': true,
  'no-frame': true,
  'frame-moved': true,
  'no-form': true,
  'get-form': true,
  'no-grant': true,
  cancelled: true,
};

export function isPeekCode(value: unknown): value is PeekCode {
  return typeof value === 'string' && Object.hasOwn(PEEK_CODES, value);
}

type Fields = Record<string, unknown>;

/** A plain object with exactly `count` keys. */
function exact(value: unknown, count: number): value is Fields {
  return typeof value === 'object' && value !== null && !Array.isArray(value) && Object.keys(value).length === count;
}

function isText(value: unknown, min: number, max: number): value is string {
  return typeof value === 'string' && value.length >= min && value.length <= max;
}

/** 1 to `max` characters, no control character: an id, an account or an origin as MAIN's reader takes it. */
export function isPeekWireText(value: unknown, max: number): value is string {
  if (!isText(value, 1, max)) return false;
  for (const ch of value) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) return false;
  }
  return true;
}

function isCount(value: unknown, min: number): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= min;
}

export function isPeekOwner(value: unknown): value is PeekOwner {
  if (value === 'person') return true;
  return typeof value === 'string' && value.startsWith('agent:') && isPeekWireText(value.slice(6), PEEK_ID_MAX);
}

const FORM_KINDS: ReadonlySet<unknown> = new Set<PeekFormKind>(['login', 'code', 'signup']);
const FILLED_PARTS: ReadonlySet<unknown> = new Set<FilledPart>(['username', 'password', 'one-time code']);

function readForm(value: unknown): PeekForm | null {
  if (!exact(value, 6)) return null;
  const { frame, origin, host, kind, top, getForm } = value;
  if (!isText(frame, 1, PEEK_FRAME_KEY_MAX) || !isText(origin, 1, PEEK_ORIGIN_MAX)) return null;
  if (!isText(host, 1, PEEK_ORIGIN_MAX) || !FORM_KINDS.has(kind) || typeof top !== 'boolean') return null;
  if (typeof getForm !== 'boolean' || (getForm && kind !== 'signup')) return null;
  return { frame, origin, host, kind: kind as PeekFormKind, top, getForm };
}

function readGrant(value: unknown): PeekGrant | null {
  if (!exact(value, 8)) return null;
  const { account, vaultId, itemId, title, site, until, codeDone, owner } = value;
  if (!isPeekWireText(account, PEEK_ID_MAX) || !isPeekWireText(vaultId, PEEK_ID_MAX)) return null;
  if (!isPeekWireText(itemId, PEEK_ID_MAX) || !isText(title, 0, PEEK_TITLE_MAX)) return null;
  if (!isText(site, 1, PEEK_ORIGIN_MAX) || !isCount(until, 0) || typeof codeDone !== 'boolean') return null;
  if (!isPeekOwner(owner)) return null;
  return { account, vaultId, itemId, title, site, until, codeDone, owner };
}

function readTarget(value: unknown): PeekTarget | null {
  if (!exact(value, 7)) return null;
  const { guest, title, mainOrigin, focusedAt, forms, grant, httpLogin } = value;
  if (!isCount(guest, 1) || !isText(title, 0, PEEK_TITLE_MAX) || !isCount(focusedAt, 0)) return null;
  if (typeof httpLogin !== 'boolean') return null;
  if (mainOrigin !== null && !isText(mainOrigin, 1, PEEK_ORIGIN_MAX)) return null;
  if (!Array.isArray(forms) || forms.length > PEEK_FORMS_MAX) return null;
  const read: PeekForm[] = [];
  for (const form of forms) {
    const one = readForm(form);
    if (one === null) return null;
    read.push(one);
  }
  const readGrantValue = grant === null ? null : readGrant(grant);
  if (grant !== null && readGrantValue === null) return null;
  return { guest, title, mainOrigin, focusedAt, forms: read, grant: readGrantValue, httpLogin };
}

function readHeld(value: unknown): PeekHeld | null {
  if (!exact(value, 4)) return null;
  const { origin, host, username, until } = value;
  if (!isPeekWireText(origin, PEEK_ORIGIN_MAX) || !isText(host, 1, PEEK_ORIGIN_MAX) || !isCount(until, 0)) return null;
  if (username !== null && !isPeekWireText(username, PEEK_USERNAME_MAX)) return null;
  return { origin, host, username, until };
}

/** A saved login with exactly its six fields, within the bounds MAIN writes; null for anything else. */
export function readSaved(value: unknown): PeekSaved | null {
  if (!exact(value, 6)) return null;
  const { vaultId, itemId, vault, title, username, url } = value;
  if (!isPeekWireText(vaultId, PEEK_ID_MAX) || !isPeekWireText(itemId, PEEK_ID_MAX)) return null;
  if (!isText(vault, 0, PEEK_TITLE_MAX) || !isPeekWireText(title, PEEK_TITLE_MAX)) return null;
  if (username !== null && !isPeekWireText(username, PEEK_USERNAME_MAX)) return null;
  if (!isPeekWireText(url, PEEK_ORIGIN_MAX)) return null;
  return { vaultId, itemId, vault, title, username, url };
}

/** 1 to 3 parts, none twice. */
function readFilled(value: unknown): FilledPart[] | null {
  if (!Array.isArray(value) || value.length < 1 || value.length > FILLED_PARTS.size) return null;
  const parts: FilledPart[] = [];
  for (const part of value) {
    if (!FILLED_PARTS.has(part) || parts.includes(part as FilledPart)) return null;
    parts.push(part as FilledPart);
  }
  return parts;
}

/** MAIN's reply, or null for any other shape: every kind with exactly its keys, every element checked. */
export function readPeekReply(value: unknown): PeekReply | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const v = value as Fields;
  const keys = Object.keys(v).length;
  switch (v.kind) {
    case 'ok':
      return keys === 1 ? { kind: 'ok' } : null;
    case 'lost':
      return keys === 1 ? { kind: 'lost' } : null;
    case 'refused':
      return keys === 2 && isPeekCode(v.code) ? { kind: 'refused', code: v.code } : null;
    case 'filled': {
      const filled = keys === 2 ? readFilled(v.filled) : null;
      return filled === null ? null : { kind: 'filled', filled };
    }
    case 'targets': {
      if (keys !== 2 || !Array.isArray(v.targets)) return null;
      const targets: PeekTarget[] = [];
      for (const target of v.targets) {
        const one = readTarget(target);
        if (one === null) return null;
        targets.push(one);
      }
      return { kind: 'targets', targets };
    }
    case 'typed': {
      if (keys !== 2) return null;
      if (v.typed === null) return { kind: 'typed', typed: null };
      const typed = readHeld(v.typed);
      return typed === null ? null : { kind: 'typed', typed };
    }
    case 'saved': {
      const saved = keys === 2 ? readSaved(v.saved) : null;
      return saved === null ? null : { kind: 'saved', saved };
    }
    case 'made': {
      const saved = keys === 3 ? readSaved(v.saved) : null;
      if (saved === null || (v.code !== null && !isPeekCode(v.code))) return null;
      return { kind: 'made', saved, code: v.code };
    }
    default:
      return null;
  }
}
