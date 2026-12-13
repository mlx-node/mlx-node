/**
 * Peek sign-in snapshots and focused fields, as the page reads them, and the `/api/onepassword/peek/*` route shapes.
 * The snapshot and field half is a copy of `packages/desktop/src/onepassword/peek-protocol.ts`, pinned equal by type in
 * `packages/desktop/__test__/peek-signin-registry.test.ts`; the route half is a copy of
 * `packages/dashboard/src/onepassword/peek-types.ts`, pinned in `packages/dashboard/__test__/peek-service.test.ts`. No
 * shape here holds a value.
 */

import type { BookMethods, OnePasswordHelperCode } from './onepassword-types';

/** The `type` of the window message the desktop preload posts with a snapshot. */
export const WEB_SIGNIN_MESSAGE = 'mlx:web-signin';

export type PeekFormKind = 'login' | 'code' | 'signup';

/** One kind of form in one frame of a page. */
export interface PeekForm {
  /** MAIN's key for the frame. */
  frame: string;
  /** The frame's origin; always one a login may be filled into. */
  origin: string;
  host: string;
  kind: PeekFormKind;
  /** The page's main frame. */
  top: boolean;
  /** A `signup` form that declares GET: Make is not offered for it. False for any other kind. */
  getForm: boolean;
}

/**
 * The login, the one-time code the login's approval covers (`code`), or one one-time code alone that the person's sheet
 * approved (`code-only`).
 */
export type PeekStep = 'login' | 'code' | 'code-only';

export type FilledPart = 'username' | 'password' | 'one-time code';

/** Why a fill did not happen: 1Password's code, or one of MAIN's own. */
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

/**
 * The fill in a page. `until`: when its one-time code can no longer be filled without a new approval (epoch ms). After
 * the filled form was submitted: `code` (the next page asks for the code), `signed-in`, `failed` (what was filled is
 * emptied), or `left` (the page went to another site before the code). `host` is where the login was filled. A `code`
 * flow's `frame` is the frame whose code form MAIN lets the login's grant fill: never another site's.
 */
export type PeekFlow =
  | { phase: 'waiting'; title: string; host: string; step: PeekStep }
  | { phase: 'filled' | 'code-filled'; title: string; host: string; until: number }
  | { phase: 'refused'; title: string; host: string; code: PeekCode }
  | { phase: 'code'; title: string; host: string; frame: string }
  | { phase: 'signed-in' | 'failed' | 'left'; title: string; host: string };

/** A login the person typed into a page and submitted, which MAIN holds for a save: never its password. */
export interface PeekTyped {
  /** Where it was typed. */
  host: string;
  username: string | null;
  /** Epoch ms: MAIN drops it then. */
  until: number;
}

/**
 * The page's last passkey request: where, `get` (sign in) or `create` (a new passkey), whether it still waits for the
 * system window (`start`) or ended, and when it started (epoch ms).
 */
export interface PeekPasskey {
  origin: string;
  host: string;
  op: 'get' | 'create';
  phase: 'start' | 'end';
  at: number;
}

/** One Peek page, by its guest `webContents` id. */
export interface PeekSnapshot {
  guest: number;
  mainOrigin: string | null;
  /** The main frame's origin is one a login may be filled into. */
  fillable: boolean;
  /** Top frame first. */
  forms: PeekForm[];
  flow: PeekFlow | null;
  passkey: PeekPasskey | null;
  typed: PeekTyped | null;
}

export const PEEK_FORMS_MAX = 64;
export const PEEK_FRAME_KEY_MAX = 64;
export const PEEK_ORIGIN_MAX = 2048;
export const PEEK_TITLE_MAX = 256;
export const PEEK_USERNAME_MAX = 256;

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

const FORM_KINDS: ReadonlySet<unknown> = new Set<PeekFormKind>(['login', 'code', 'signup']);

function isText(value: unknown, min: number, max: number): value is string {
  return typeof value === 'string' && value.length >= min && value.length <= max;
}

function readPeekForm(value: unknown): PeekForm | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const { frame, origin, host, kind, top, getForm } = value as Record<string, unknown>;
  if (!isText(frame, 1, PEEK_FRAME_KEY_MAX) || !isText(origin, 1, PEEK_ORIGIN_MAX)) return null;
  if (!isText(host, 1, PEEK_ORIGIN_MAX) || !FORM_KINDS.has(kind) || typeof top !== 'boolean') return null;
  if (typeof getForm !== 'boolean' || (getForm && kind !== 'signup')) return null;
  return { frame, origin, host, kind: kind as PeekFormKind, top, getForm };
}

function isTime(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function readPeekFlow(value: unknown): PeekFlow | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const { phase, title, host, step, until, code, frame } = value as Record<string, unknown>;
  if (!isText(title, 0, PEEK_TITLE_MAX) || !isText(host, 1, PEEK_ORIGIN_MAX)) return null;
  switch (phase) {
    case 'waiting':
      return step === 'login' || step === 'code' || step === 'code-only' ? { phase, title, host, step } : null;
    case 'filled':
    case 'code-filled':
      return isTime(until) ? { phase, title, host, until } : null;
    case 'refused':
      return isPeekCode(code) ? { phase, title, host, code } : null;
    case 'code':
      return isText(frame, 1, PEEK_FRAME_KEY_MAX) ? { phase, title, host, frame } : null;
    case 'signed-in':
    case 'failed':
    case 'left':
      return { phase, title, host };
    default:
      return null;
  }
}

function readPeekTyped(value: unknown): PeekTyped | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 3)
    return null;
  const { host, username, until } = value as Record<string, unknown>;
  if (!isText(host, 1, PEEK_ORIGIN_MAX) || !isTime(until)) return null;
  if (username !== null && !isText(username, 1, PEEK_USERNAME_MAX)) return null;
  return { host, username, until };
}

function readPeekPasskey(value: unknown): PeekPasskey | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 5) {
    return null;
  }
  const { origin, host, op, phase, at } = value as Record<string, unknown>;
  if (!isText(origin, 1, PEEK_ORIGIN_MAX) || !isText(host, 1, PEEK_ORIGIN_MAX) || !isTime(at)) return null;
  if ((op !== 'get' && op !== 'create') || (phase !== 'start' && phase !== 'end')) return null;
  return { origin, host, op, phase, at };
}

export function readPeekSnapshot(value: unknown): PeekSnapshot | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const { guest, mainOrigin, fillable, forms, flow, passkey, typed } = value as Record<string, unknown>;
  if (typeof guest !== 'number' || !Number.isSafeInteger(guest) || guest < 1) return null;
  if (mainOrigin !== null && !isText(mainOrigin, 1, PEEK_ORIGIN_MAX)) return null;
  if (typeof fillable !== 'boolean' || !Array.isArray(forms) || forms.length > PEEK_FORMS_MAX) return null;
  const readPasskey = passkey === null ? null : readPeekPasskey(passkey);
  if (passkey !== null && readPasskey === null) return null;
  const readTyped = typed === null ? null : readPeekTyped(typed);
  if (typed !== null && readTyped === null) return null;
  const readFlow = flow === null ? null : readPeekFlow(flow);
  if (flow !== null && readFlow === null) return null;
  const read: PeekForm[] = [];
  for (const form of forms) {
    const one = readPeekForm(form);
    if (one === null) return null;
    read.push(one);
  }
  return { guest, mainOrigin, fillable, forms: read, flow: readFlow, passkey: readPasskey, typed: readTyped };
}

/** The `type` of the window message the desktop preload posts with a page's focused login or code field. */
export const WEB_SIGNIN_FIELD_MESSAGE = 'mlx:web-signin-field';

/** A field's box and a viewport's size are whole CSS px, each coordinate within this. */
export const PEEK_FIELD_PX_MAX = 100_000;

export type FieldRole = 'username' | 'password' | 'code';

/** A field's box in its frame's viewport. */
export interface FieldRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FieldViewport {
  width: number;
  height: number;
}

/**
 * A page's focused login or code field: `frame` names a frame of the snapshot's forms whose login form (for `code`, its
 * code form) holds it, `rect` is its box in that frame's viewport (null while it is out of view), `viewport` that
 * viewport's size. `frame` null: no such field has the focus.
 */
export type PeekField =
  | { guest: number; frame: string; role: FieldRole; rect: FieldRect | null; viewport: FieldViewport }
  | { guest: number; frame: null };

export type PeekFieldAt = Extract<PeekField, { frame: string }>;

function isPx(value: unknown, min: number): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= min && value <= PEEK_FIELD_PX_MAX;
}

function readFieldRect(value: unknown): FieldRect | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 4) {
    return null;
  }
  const { x, y, width, height } = value as Record<string, unknown>;
  if (!isPx(x, -PEEK_FIELD_PX_MAX) || !isPx(y, -PEEK_FIELD_PX_MAX) || !isPx(width, 1) || !isPx(height, 1)) return null;
  return { x, y, width, height };
}

function readFieldViewport(value: unknown): FieldViewport | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 2) {
    return null;
  }
  const { width, height } = value as Record<string, unknown>;
  return isPx(width, 1) && isPx(height, 1) ? { width, height } : null;
}

export function readPeekField(value: unknown): PeekField | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const { guest, frame, role, rect, viewport } = record;
  const keys = Object.keys(record).length;
  if (typeof guest !== 'number' || !Number.isSafeInteger(guest) || guest < 1) return null;
  if (frame === null) return keys === 2 ? { guest, frame: null } : null;
  if (keys !== 5 || !isText(frame, 1, PEEK_FRAME_KEY_MAX)) return null;
  if (role !== 'username' && role !== 'password' && role !== 'code') return null;
  const box = rect === null ? null : readFieldRect(rect);
  const view = readFieldViewport(viewport);
  if ((rect !== null && box === null) || view === null) return null;
  return { guest, frame, role, rect: box, viewport: view };
}

/** A Password book login that may fill one of the asked origins (a hint; MAIN decides). */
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

/**
 * Whether the page offers Update: a copy of the Control Panel's `PASSWORD_UPDATE_ENABLED` (pinned equal in
 * `packages/dashboard/__test__/peek-signin-view.test.ts`), off until the owner checked that 1Password keeps a passkey
 * and the password history through it.
 */
export const PASSWORD_UPDATE_ENABLED = false;

/** A vault a save may go to. A null vault is the account's personal vault, which 1Password finds by itself. */
export interface PeekSaveVault {
  account: string;
  vaultId: string | null;
  label: string;
}

/** `POST /api/onepassword/peek/offer`: nothing, Save, or Update of the book login the held login matches. */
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
