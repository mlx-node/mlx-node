/**
 * The wire of Peek sign-in, Electron-free: what a page's frames report to MAIN, the metadata snapshots and focused
 * field boxes MAIN sends the app window, the calls that fill a frame or save a login, and the two messages that carry a
 * value: `FrameFill` (MAIN to the one frame a fill goes to) and `FrameSubmit` (a frame to MAIN, the password the person
 * typed). No other shape here holds a value. The frame preload (`src/preload/frame.cts`) and the app preload
 * (`src/preload/index.cts`) keep literal copies of the channel names and the shapes they read; the page keeps a copy of
 * the snapshot and field types and readers (`packages/dashboard/ui/src/lib/peek-types.ts`). Tests pin each copy.
 */

import {
  HELPER_ORIGIN_MAX,
  HELPER_TEXT_MAX,
  isHelperAccount,
  isHelperCode,
  isHelperId,
  isHelperOrigin,
  isHelperSecret,
  isHelperText,
  type HelperCode,
} from './protocol.js';

/** Frame → MAIN, on the guest's own `ipc`: which forms the frame holds. */
export const FRAME_FORMS_CHANNEL = 'mlx:frame-forms';

/** Split code boxes count as one code field only in runs of this many. */
export const FRAME_CODE_LENGTH_MIN = 4;
export const FRAME_CODE_LENGTH_MAX = 8;

/**
 * A frame's report. `login`: a password field that is not for a new password or a code. `signup`: a new-password field.
 * `signupGet`: the form Make fills declares GET (its `method`, or a submit button's `formmethod`), so the made password
 * would go in the page address. `code`: a one-time code field, or a run of split code boxes, whose count is
 * `codeLength` (null for one field).
 */
export interface FrameForms {
  v: 1;
  login: boolean;
  code: boolean;
  signup: boolean;
  signupGet: boolean;
  codeLength: number | null;
}

export function readFrameForms(value: unknown): FrameForms | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const { login, code, signup, signupGet, codeLength } = record;
  if (record.v !== 1 || typeof login !== 'boolean' || typeof code !== 'boolean' || typeof signup !== 'boolean') {
    return null;
  }
  if (typeof signupGet !== 'boolean' || (signupGet && !signup)) return null;
  if (codeLength !== null) {
    if (!code || typeof codeLength !== 'number' || !Number.isInteger(codeLength)) return null;
    if (codeLength < FRAME_CODE_LENGTH_MIN || codeLength > FRAME_CODE_LENGTH_MAX) return null;
  }
  return { v: 1, login, code, signup, signupGet, codeLength };
}

/**
 * Frame → MAIN, on the guest's own `ipc`: the username or password field a login fill of the frame writes, or the field
 * a code fill writes the one-time code into, has the focus, its box in the frame's viewport and that viewport's size,
 * again as either changes; or (`role` null) no such field has it now. `start` is true only on the first report of a focus: frames of other sites run in other processes,
 * so MAIN may hear a frame's last move or its blur after another frame's start, and only a start takes the focus from
 * another frame. `rect` is null while no part of the field shows. Never a value or any text of the page.
 */
export const FRAME_FIELD_CHANNEL = 'mlx:frame-field';

/** A field's box and a viewport's size are whole CSS px, each coordinate within this. */
export const FIELD_PX_MAX = 100_000;

export type FieldRole = 'username' | 'password' | 'code';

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

export type FrameField =
  | { role: FieldRole; start: boolean; rect: FieldRect | null; viewport: FieldViewport }
  | { role: null };

function isPx(value: unknown, min: number): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= min && value <= FIELD_PX_MAX;
}

function readFieldRect(value: unknown): FieldRect | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 4) {
    return null;
  }
  const { x, y, width, height } = value as Record<string, unknown>;
  if (!isPx(x, -FIELD_PX_MAX) || !isPx(y, -FIELD_PX_MAX) || !isPx(width, 1) || !isPx(height, 1)) return null;
  return { x, y, width, height };
}

function readFieldViewport(value: unknown): FieldViewport | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 2) {
    return null;
  }
  const { width, height } = value as Record<string, unknown>;
  return isPx(width, 1) && isPx(height, 1) ? { width, height } : null;
}

/** Where a frame's field is, as {@link readFrameField} and {@link readPeekField} read it past their own keys. */
function readFieldAt(
  record: Record<string, unknown>,
): { role: FieldRole; rect: FieldRect | null; viewport: FieldViewport } | null {
  const { role, rect, viewport } = record;
  if (role !== 'username' && role !== 'password' && role !== 'code') return null;
  const box = rect === null ? null : readFieldRect(rect);
  const view = readFieldViewport(viewport);
  if ((rect !== null && box === null) || view === null) return null;
  return { role, rect: box, viewport: view };
}

/**
 * A frame's field report: exactly `{role: null}`, or `{role, start, rect, viewport}` within {@link FIELD_PX_MAX}; null
 * otherwise.
 */
export function readFrameField(value: unknown): FrameField | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).length;
  if (record.role === null) return keys === 1 ? { role: null } : null;
  const { start } = record;
  if (keys !== 4 || typeof start !== 'boolean') return null;
  const at = readFieldAt(record);
  return at === null ? null : { role: at.role, start, rect: at.rect, viewport: at.viewport };
}

/**
 * Frame → MAIN, on the guest's own `ipc`: the page called `navigator.credentials.get` or `create` for a passkey
 * (`start`), or that call settled (`end`, `ok` when it gave a credential). A page can send this itself: it may show a
 * sheet and the Password book's Passkey chip for its own site, and nothing more.
 */
export const FRAME_PASSKEY_CHANNEL = 'mlx:frame-passkey';

export type PasskeyOp = 'get' | 'create';

export type FramePasskey = { op: PasskeyOp; phase: 'start' } | { op: PasskeyOp; phase: 'end'; ok: boolean };

/** A frame's passkey report: exactly `{op, phase: 'start'}` or `{op, phase: 'end', ok}`; null otherwise. */
export function readFramePasskey(value: unknown): FramePasskey | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const { op, phase, ok } = record;
  const keys = Object.keys(record).length;
  if (op !== 'get' && op !== 'create') return null;
  if (phase === 'start') return keys === 2 ? { op, phase } : null;
  if (phase === 'end' && keys === 3 && typeof ok === 'boolean') return { op, phase, ok };
  return null;
}

/** MAIN → app window: a guest's snapshot. */
export const WEB_SIGNIN_CHANNEL = 'mlx:web-signin';
/** App preload → page: the `type` of the window message that carries a snapshot. */
export const WEB_SIGNIN_MESSAGE = 'mlx:web-signin';

export type PeekFormKind = 'login' | 'code' | 'signup';

/** One kind of form in one frame. A frame with a login and a code field gives two. */
export interface PeekForm {
  /** MAIN's key for the frame; it names no process or frame token. */
  frame: string;
  /** The frame's origin when it reported; always fillable. */
  origin: string;
  host: string;
  kind: PeekFormKind;
  /** The guest's main frame. */
  top: boolean;
  /** A `signup` form that declares GET: Make is not offered for it. False for any other kind. */
  getForm: boolean;
}

/**
 * Which fill a sheet or an agent card approved: the login, the one-time code after it that the login's approval covers
 * (`code`), or, from the person's own sheet only, one one-time code alone (`code-only`).
 */
export type PeekStep = 'login' | 'code' | 'code-only';

function isPeekStep(value: unknown): value is PeekStep {
  return value === 'login' || value === 'code' || value === 'code-only';
}

export type FilledPart = 'username' | 'password' | 'one-time code';

/** Why MAIN did not fill: the helper's code, or one of MAIN's own. */
export type PeekCode =
  | HelperCode
  | 'off'
  | 'no-guest'
  | 'no-frame'
  | 'frame-moved'
  | 'no-form'
  | 'get-form'
  | 'no-grant'
  | 'cancelled';

/** Who approved a fill: the person, or the agent session (its id, 1 to 128 characters; never its socket key). */
export type PeekOwner = 'person' | `agent:${string}`;

/**
 * The fill in a page, as the window shows it. `until`: when the one-time code the login approval covers can no longer
 * be filled (epoch ms). After a filled form was submitted: `code`, the next page asks for the one-time code the grant
 * still covers; `signed-in` or `failed`, what the page did (`failed` emptied what was filled); `left`, the page went to
 * another site while that code was still to come. `host` is where the login was filled. A `code` flow's `frame` is the
 * live frame on the login's site whose code form the grant may fill, top frame first: another site's code form is
 * never it.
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
 * The page's last passkey request, as a frame of it reported one: where (a fillable origin), `get` (sign in) or
 * `create` (a new passkey), whether it still waits for the system window (`start`) or ended, and when it started
 * (epoch ms, MAIN's clock). Never anything the page or the system window gave.
 */
export interface PeekPasskey {
  origin: string;
  host: string;
  op: PasskeyOp;
  phase: 'start' | 'end';
  at: number;
}

export interface PeekSnapshot {
  /** The guest's `webContents` id, as `<webview>.getWebContentsId()` gives it. */
  guest: number;
  mainOrigin: string | null;
  /** `fillableOrigin(mainOrigin) !== null`. */
  fillable: boolean;
  /** Forms in live frames whose origin has not changed since they reported. Top frame first. */
  forms: PeekForm[];
  flow: PeekFlow | null;
  passkey: PeekPasskey | null;
  typed: PeekTyped | null;
}

/** Most forms one snapshot carries; MAIN drops the rest. */
export const PEEK_FORMS_MAX = 64;
/** Frame keys MAIN mints are at most this long. */
export const PEEK_FRAME_KEY_MAX = 64;
/** A login's or a page's title is cut to this many characters. */
export const PEEK_TITLE_MAX = 256;

const PEEK_ONLY_CODES: Readonly<Record<Exclude<PeekCode, HelperCode>, true>> = {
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
  return isHelperCode(value) || (typeof value === 'string' && Object.hasOwn(PEEK_ONLY_CODES, value));
}

const FORM_KINDS: ReadonlySet<unknown> = new Set<PeekFormKind>(['login', 'code', 'signup']);

function isText(value: unknown, min: number, max: number): value is string {
  return typeof value === 'string' && value.length >= min && value.length <= max;
}

function readPeekForm(value: unknown): PeekForm | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const { frame, origin, host, kind, top, getForm } = value as Record<string, unknown>;
  if (!isText(frame, 1, PEEK_FRAME_KEY_MAX) || !isText(origin, 1, HELPER_ORIGIN_MAX)) return null;
  if (!isText(host, 1, HELPER_ORIGIN_MAX) || !FORM_KINDS.has(kind) || typeof top !== 'boolean') return null;
  if (typeof getForm !== 'boolean' || (getForm && kind !== 'signup')) return null;
  return { frame, origin, host, kind: kind as PeekFormKind, top, getForm };
}

function isTime(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function readPeekFlow(value: unknown): PeekFlow | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const { phase, title, host, step, until, code, frame } = value as Record<string, unknown>;
  if (!isText(title, 0, PEEK_TITLE_MAX) || !isText(host, 1, HELPER_ORIGIN_MAX)) return null;
  switch (phase) {
    case 'waiting':
      return isPeekStep(step) ? { phase, title, host, step } : null;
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

/** A username as MAIN keeps it: 1 to this many characters. */
export const PEEK_USERNAME_MAX = HELPER_TEXT_MAX;

function readPeekTyped(value: unknown): PeekTyped | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 3)
    return null;
  const { host, username, until } = value as Record<string, unknown>;
  if (!isText(host, 1, HELPER_ORIGIN_MAX) || !isTime(until)) return null;
  if (username !== null && !isText(username, 1, PEEK_USERNAME_MAX)) return null;
  return { host, username, until };
}

function readPeekPasskey(value: unknown): PeekPasskey | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 5) {
    return null;
  }
  const { origin, host, op, phase, at } = value as Record<string, unknown>;
  if (!isText(origin, 1, HELPER_ORIGIN_MAX) || !isText(host, 1, HELPER_ORIGIN_MAX) || !isTime(at)) return null;
  if ((op !== 'get' && op !== 'create') || (phase !== 'start' && phase !== 'end')) return null;
  return { origin, host, op, phase, at };
}

export function readPeekSnapshot(value: unknown): PeekSnapshot | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const { guest, mainOrigin, fillable, forms, flow, passkey, typed } = value as Record<string, unknown>;
  if (typeof guest !== 'number' || !Number.isSafeInteger(guest) || guest < 1) return null;
  if (mainOrigin !== null && !isText(mainOrigin, 1, HELPER_ORIGIN_MAX)) return null;
  if (typeof fillable !== 'boolean' || !Array.isArray(forms) || forms.length > PEEK_FORMS_MAX) return null;
  const readPasskey = passkey === null ? null : readPeekPasskey(passkey);
  if (passkey !== null && readPasskey === null) return null;
  const readFlow = flow === null ? null : readPeekFlow(flow);
  if (flow !== null && readFlow === null) return null;
  const readTyped = typed === null ? null : readPeekTyped(typed);
  if (typed !== null && readTyped === null) return null;
  const read: PeekForm[] = [];
  for (const form of forms) {
    const one = readPeekForm(form);
    if (one === null) return null;
    read.push(one);
  }
  return { guest, mainOrigin, fillable, forms: read, flow: readFlow, passkey: readPasskey, typed: readTyped };
}

/** MAIN → app window: where a guest's focused login or code field is. Apart from the snapshot, which it never rebuilds. */
export const WEB_SIGNIN_FIELD_CHANNEL = 'mlx:web-signin-field';
/** App preload → page: the `type` of the window message that carries it. */
export const WEB_SIGNIN_FIELD_MESSAGE = 'mlx:web-signin-field';

/**
 * A page's focused login or code field: `frame` is MAIN's key of a live frame whose last report showed a form of that
 * kind (a login form, or for `code` a code form) at its live origin; `role`, `rect` and `viewport` are what that frame
 * said. `frame` null: no such field has the focus.
 */
export type PeekField =
  | { guest: number; frame: string; role: FieldRole; rect: FieldRect | null; viewport: FieldViewport }
  | { guest: number; frame: null };

/** A field message: exactly `{guest, frame: null}`, or `{guest, frame, role, rect, viewport}`; null otherwise. */
export function readPeekField(value: unknown): PeekField | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const { guest, frame } = record;
  const keys = Object.keys(record).length;
  if (typeof guest !== 'number' || !Number.isSafeInteger(guest) || guest < 1) return null;
  if (frame === null) return keys === 2 ? { guest, frame: null } : null;
  if (keys !== 5 || !isText(frame, 1, PEEK_FRAME_KEY_MAX)) return null;
  const at = readFieldAt(record);
  return at === null ? null : { guest, frame, ...at };
}

/** What one Peek page's live grant allows: the one-time code of the login the person or an agent approved. */
export interface PeekGrant {
  account: string;
  vaultId: string;
  itemId: string;
  title: string;
  /** The registrable domain of the filled frame, or its origin when it has none (loopback, an IP). */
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

/** The held login, as the Control Panel asks for it to offer a save: where it was typed, never its password. */
export interface PeekHeld extends PeekTyped {
  /** The origin of the frame it was typed in. */
  origin: string;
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
   * held login the person was shown (its {@link PeekTyped.until}): a page that holds another one is not saved.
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

/** At most this many never-save sites; MAIN drops a capture call with more. */
export const PEEK_NEVER_SAVE_MAX = 500;

function isGuestId(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 1;
}

function isPeekOwner(value: unknown): value is PeekOwner {
  if (value === 'person') return true;
  return typeof value === 'string' && value.startsWith('agent:') && isHelperId(value.slice('agent:'.length));
}

function readNeverSave(value: unknown): string[] | null {
  if (!Array.isArray(value) || value.length > PEEK_NEVER_SAVE_MAX) return null;
  const sites: string[] = [];
  for (const site of value) {
    if (!isHelperOrigin(site)) return null;
    sites.push(site);
  }
  return sites;
}

function isHoldTime(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

/** `save`, `update` and `make`, read by {@link readPeekRequest}. */
function readSaveRequest(record: Record<string, unknown>, keys: number): PeekRequest | null {
  const { op, guest, account, vaultId, itemId, frame, origin, until } = record;
  if (!isGuestId(guest) || !isHelperAccount(account)) return null;
  if (op === 'update') {
    if (keys !== 6 || !isHelperId(vaultId) || !isHelperId(itemId) || !isHoldTime(until)) return null;
    return { op, guest, account, vaultId, itemId, until };
  }
  if (vaultId !== null && !isHelperId(vaultId)) return null;
  if (op === 'save') return keys === 5 && isHoldTime(until) ? { op, guest, account, vaultId, until } : null;
  if (op !== 'make' || keys !== 6 || !isText(frame, 1, PEEK_FRAME_KEY_MAX) || !isHelperOrigin(origin)) return null;
  return { op, guest, frame, origin, account, vaultId };
}

/** A request with exactly its op's keys; null for anything else. */
export function readPeekRequest(value: unknown): PeekRequest | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).length;
  switch (record.op) {
    case 'targets':
    case 'open-1password':
      return keys === 1 ? { op: record.op } : null;
    case 'cancel':
    case 'clear':
    case 'clear-cancelled':
    case 'typed':
      return keys === 2 && isGuestId(record.guest) ? { op: record.op, guest: record.guest } : null;
    case 'cancel-fill':
      return keys === 3 && isGuestId(record.guest) && isPeekOwner(record.owner)
        ? { op: 'cancel-fill', guest: record.guest, owner: record.owner }
        : null;
    case 'drop-grant':
      return keys === 2 && isPeekOwner(record.owner) ? { op: 'drop-grant', owner: record.owner } : null;
    case 'drop-typed':
      return keys === 3 && isGuestId(record.guest) && isHoldTime(record.until)
        ? { op: 'drop-typed', guest: record.guest, until: record.until }
        : null;
    case 'capture': {
      const neverSave = readNeverSave(record.neverSave);
      return keys === 3 && typeof record.on === 'boolean' && neverSave !== null
        ? { op: 'capture', on: record.on, neverSave }
        : null;
    }
    case 'save':
    case 'update':
    case 'make':
      return readSaveRequest(record, keys);
    case 'fill': {
      const { guest, frame, origin, account, vaultId, itemId, title, step, owner, until } = record;
      if (keys !== 11 || !isGuestId(guest) || !isText(frame, 1, PEEK_FRAME_KEY_MAX) || !isHelperOrigin(origin)) {
        return null;
      }
      if (!isHelperAccount(account) || !isHelperId(vaultId) || !isHelperId(itemId) || !isHoldTime(until)) return null;
      if (!isText(title, 0, PEEK_TITLE_MAX) || !isPeekStep(step) || !isPeekOwner(owner)) return null;
      return { op: 'fill', guest, frame, origin, account, vaultId, itemId, title, step, owner, until };
    }
    default:
      return null;
  }
}

/** MAIN → one frame: the one message that carries a value, sent to the frame whose fill was approved. */
export const FRAME_FILL_CHANNEL = 'mlx:frame-fill';
/** Frame → MAIN, on the guest's own `ipc`: what that frame filled. */
export const FRAME_FILLED_CHANNEL = 'mlx:frame-filled';
/** MAIN → one frame: empty the fields of a fill (`FrameClear`). */
export const FRAME_CLEAR_CHANNEL = 'mlx:frame-clear';
/** Frame → MAIN, on the guest's own `ipc`: a form holding fields of the frame's last fill was submitted. */
export const FRAME_SUBMITTED_CHANNEL = 'mlx:frame-submitted';

/** MAIN mints fill ids this long at most. */
export const FRAME_FILL_ID_MAX = 64;

/**
 * `target` says which fields the frame writes: the username and password of a login, the one-time code, or a made
 * password into every new-password field of a sign-up form (`username` and `code` null).
 */
export interface FrameFill {
  fillId: string;
  /** The frame refuses unless its own `location.origin` is this. */
  origin: string;
  target: 'login' | 'code' | 'new-password';
  username: string | null;
  password: string | null;
  code: string | null;
  /**
   * Epoch ms, {@link FRAME_ANSWER_MS} after MAIN sent it: MAIN stops waiting then and says the fill did not land, so a
   * frame busy until then writes nothing.
   */
  until: number;
}

/**
 * `refused`: `origin`, the frame is at another origin now; `no-field`, it found no field to fill; `get-form`, the form
 * would submit with GET, which puts what its fields hold in the page address.
 */
export type FrameFilled =
  | { fillId: string; filled: FilledPart[] }
  | { fillId: string; refused: 'origin' | 'no-field' | 'get-form' };

export interface FrameClear {
  fillId: string;
}

/** A submit report says nothing but that it happened: no fill id, no field, no value. */
export type FrameSubmitted = Record<string, never>;

/** A frame's submit report: exactly `{}`. */
export function readFrameSubmitted(value: unknown): FrameSubmitted | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  return Object.keys(value).length === 0 ? {} : null;
}

const FILLED_PARTS: ReadonlySet<unknown> = new Set<FilledPart>(['username', 'password', 'one-time code']);

/** A frame's answer: exactly `{fillId, filled}` (1 to 3 parts, none twice) or `{fillId, refused}`; null otherwise. */
export function readFrameFilled(value: unknown): FrameFilled | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const { fillId, filled, refused } = record;
  if (Object.keys(record).length !== 2 || !isText(fillId, 1, FRAME_FILL_ID_MAX)) return null;
  if (refused === 'origin' || refused === 'no-field' || refused === 'get-form') return { fillId, refused };
  if (!Array.isArray(filled) || filled.length < 1 || filled.length > FILLED_PARTS.size) return null;
  const parts: FilledPart[] = [];
  for (const part of filled) {
    if (!FILLED_PARTS.has(part) || parts.includes(part as FilledPart)) return null;
    parts.push(part as FilledPart);
  }
  return { fillId, filled: parts };
}

/**
 * Frame → MAIN, on the guest's own `ipc`: a form the person typed a password into was submitted. It carries the
 * password, so MAIN keeps it only while capture is on and for {@link TYPED_HOLD_MS} at most.
 */
export const FRAME_SUBMIT_CHANNEL = 'mlx:frame-submit';
/** MAIN → one frame: which username its sign-up form holds (`FrameAskUsername`). */
export const FRAME_ASK_USERNAME_CHANNEL = 'mlx:frame-ask-username';
/** Frame → MAIN, on the guest's own `ipc`: the answer (`FrameUsername`). */
export const FRAME_USERNAME_CHANNEL = 'mlx:frame-username';

/** `login`: a form with a password for signing in; `signup`: one with a new password. */
export interface FrameSubmit {
  kind: 'login' | 'signup';
  username: string | null;
  password: string;
}

export interface FrameAskUsername {
  fillId: string;
}

export interface FrameUsername {
  fillId: string;
  username: string | null;
}

/** A frame's submit: exactly `{kind, username, password}`, within the bounds a save takes; null otherwise. */
export function readFrameSubmit(value: unknown): FrameSubmit | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const { kind, username, password } = record;
  if (Object.keys(record).length !== 3 || (kind !== 'login' && kind !== 'signup')) return null;
  if (username !== null && !isHelperText(username)) return null;
  return isHelperSecret(password) ? { kind, username, password } : null;
}

/** A frame's answer to {@link FRAME_ASK_USERNAME_CHANNEL}: exactly `{fillId, username}`; null otherwise. */
export function readFrameUsername(value: unknown): FrameUsername | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const { fillId, username } = record;
  if (Object.keys(record).length !== 2 || !isText(fillId, 1, FRAME_FILL_ID_MAX)) return null;
  if (username !== null && !isHelperText(username)) return null;
  return { fillId, username };
}

/** How long a fill waits for 1Password (Touch ID included) before it is answered `timed-out`. */
export const FILL_WAIT_MS = 2 * 60_000;
/**
 * How long a save, an update or a make waits for 1Password. Once it is sent, 1Password may save the login whatever
 * MAIN does, so MAIN waits for the helper's own answer: the helper host answers every call within the deadline a call
 * has to start (`HELPER_OP_MS`) and its silence watchdog (`HELPER_STUCK_MS`). This only bounds a host that would not.
 */
export const SAVE_WAIT_MS = 5 * 60_000 + 15_000;
/** How long MAIN holds a login the person typed and submitted, for a save. */
export const TYPED_HOLD_MS = 2 * 60_000;
/** How long Make waits for the frame to say which username its sign-up form holds; past it there is none. */
export const USERNAME_ASK_MS = 2_000;
/** How long MAIN waits for the frame to say what it filled. */
export const FRAME_ANSWER_MS = 5_000;
/**
 * How long one approval (the person's Fill, an agent card's Fill once) lets a password and then one one-time code go,
 * from the approval: a fill's `until`, taken at most this far past MAIN's now when the fill arrives.
 */
export const CODE_GRANT_MS = 2 * 60_000;
