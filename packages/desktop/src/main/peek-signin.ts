/**
 * Peek sign-in in MAIN, Electron-free: which frames of which Peek page hold a sign-in form, from the frames' own
 * reports; the metadata snapshot of each page that the app window shows; and the fill. `peek-signin-electron.ts` feeds
 * it from the guests and carries its snapshots to the window.
 *
 * A fill asks the helper for one login's username and password, or its one-time code, and sends them to the one frame
 * whose origin the approval showed. MAIN holds a value only inside the one synchronous callback between the helper's
 * reply and `frame.send`; no map, field or closure keeps it, and a reply that comes after its fill ended (cancelled,
 * timed out, the page gone or moved on, its account removed) is dropped unread. Such an end also cancels the reveal, so
 * the helper starts no read or 1Password prompt for it later. A login fill leaves a grant: the same owner may fill that
 * login's one-time code once, on the same site, within `CODE_GRANT_MS` of the approval (the fill's `until`), which
 * bounds the password's release too, and until `drop-grant` for that owner (what an agent's Fill once ran for ended).
 * The person's own sheet may also approve one one-time code alone (`code-only`), with no grant: the code is checked as
 * a login is, and once it went nothing of that approval is left to fill. An agent's card never approves one.
 *
 * After a fill, MAIN watches the page: once the frame says a form holding the filled fields was submitted, what the page
 * does next gives a verdict (`signin-verdict.ts`) that the snapshot's flow shows. A page that fails the sign-in has the
 * filled fields emptied. Only a code form on the login's site counts as the code being next. One that shows up after
 * the verdict, while the grant may still fill its code, asks for that code too: a two-factor page can come after a step
 * with no form. One that shows up after a filled code was submitted, or a new focus at a code field of its frame, ends
 * that code's line: the site did not take it.
 *
 * Save: while the Control Panel has capture on, a password the person typed into a page and submitted is held, one per
 * page, until a Save or Update sends it to the helper, Not now drops it, the page goes to another site or away, or
 * {@link TYPED_HOLD_MS} passes; a submit while capture is off, or from a never-save site, is dropped on arrival. The
 * snapshot shows only where it was typed and the username. Make asks the frame for the username of its sign-up form,
 * has the helper make and save a password, and sends it to the frame's new-password fields in the same one block a
 * fill uses. Once a save, an update or a make is sent, MAIN waits for 1Password's answer, as 1Password may save the
 * login whatever happens to the page meanwhile; a Make whose page moved on or went meanwhile skips only the fill. One
 * whose answer never comes (the helper went after it took the call) answers `lost`, never a failure.
 *
 * Passkeys: a frame on a fillable origin of the page's own site says when the page asks for a passkey and when that
 * ends; the snapshot shows the last such request, so the window can say what the system does with it. A page can send
 * these itself, so a start counts once per {@link PASSKEY_REPORT_MS} per page, and an end only ends a shown start of
 * the same origin and kind; a frame of another site is not heard.
 *
 * The focused field: a frame says which of its fields a login fill or a code fill writes has the focus and where it is,
 * as it moves, and when none has it. MAIN forwards that to the window that holds the page only while the frame is live
 * and its last report showed a form of that kind at its live origin, apart from the snapshot and at most once per
 * {@link FIELD_PUSH_MS} per page, the last state always; a new main document ends it. Frames of other sites run in
 * other processes, so their reports may cross: only a frame's start takes the focus from another frame, and a move or
 * a blur counts only from the frame that holds it.
 */

import {
  CODE_GRANT_MS,
  FILL_WAIT_MS,
  FRAME_ANSWER_MS,
  FRAME_ASK_USERNAME_CHANNEL,
  FRAME_CLEAR_CHANNEL,
  FRAME_FILL_CHANNEL,
  type FieldRole,
  type FilledPart,
  type FrameField,
  type FramePasskey,
  type FrameAskUsername,
  type FrameClear,
  type FrameFill,
  type FrameFilled,
  type FrameForms,
  type FrameSubmit,
  type FrameUsername,
  PEEK_FORMS_MAX,
  PEEK_TITLE_MAX,
  type PeekCode,
  type PeekField,
  type PeekFlow,
  type PeekForm,
  type PeekFormKind,
  type PeekGrant,
  type PeekHeld,
  type PeekOwner,
  type PeekPasskey,
  type PeekReply,
  type PeekRequest,
  type PeekSaved,
  type PeekSnapshot,
  type PeekTarget,
  SAVE_WAIT_MS,
  TYPED_HOLD_MS,
  USERNAME_ASK_MS,
} from '../onepassword/peek-protocol.js';
import {
  HELPER_ORIGIN_MAX,
  HELPER_TEXT_MAX,
  isHelperCode,
  isHelperId,
  isHelperSecret,
  type HelperRequest,
} from '../onepassword/protocol.js';
import { type FillableOrigin, fillableOrigin } from '../onepassword/site-match.js';
import { signInVerdict, type VerdictEvent, verdictWakeAt } from './signin-verdict.js';

/** One frame of a guest. `origin()` is the frame's live origin, null once it is gone or detached. */
export interface FrameHandle {
  /** Minted by MAIN per frame; names no process or frame token. */
  key: string;
  /** The guest's main frame. */
  top: boolean;
  origin(): string | null;
  send(channel: string, payload: unknown): boolean;
}

/** One Peek web or local page: its `webContents`. */
export interface GuestHandle {
  id: number;
  title(): string;
  mainOrigin(): string | null;
  /** The main document's origin and path, with no query or fragment; null when unknown. */
  mainPath(): string | null;
  alive(): boolean;
}

export interface PeekSigninDeps {
  /** `cancel` aborts once a reveal's fill stopped waiting for it: the helper then reads no item it has not read yet. */
  helper(request: HelperRequest, cancel?: AbortSignal): Promise<unknown>;
  now(): number;
  delay(fn: () => void, ms: number): () => void;
  push(snapshot: PeekSnapshot): void;
  /** Where a page's focused login or code field is, for the window that holds the page. */
  pushField(field: PeekField): void;
  log(line: string): void;
  /** Opens the 1Password app. */
  openApp(): void;
}

export interface PeekSignin {
  report(guest: GuestHandle, frame: FrameHandle, forms: FrameForms): void;
  /**
   * The main frame committed a new document: the guest's forms are gone, a fill in flight ends `frame-moved`, and a
   * grant made while the page was on another site is dropped.
   */
  navigated(guestId: number): void;
  /** The main frame went to another path within its document (`history.pushState` and the like). */
  movedInPage(guestId: number): void;
  /** A frame said a form holding the fields of its last fill was submitted. */
  submitted(guestId: number, frameKey: string): void;
  /** A frame said a form the person typed a password into was submitted: held only while capture is on. */
  typedSubmit(guest: GuestHandle, frame: FrameHandle, submit: FrameSubmit): void;
  /**
   * A frame at `origin` (its live origin) said the page asked for a passkey, or that the ask ended; dropped unless
   * `origin` is of the main frame's site.
   */
  passkey(guest: GuestHandle, origin: string | null, report: FramePasskey): void;
  /** A frame said where its focused login or code field is, or that none has the focus. */
  field(guest: GuestHandle, frame: FrameHandle, report: FrameField): void;
  focused(guestId: number): void;
  gone(guestId: number): void;
  snapshot(guestId: number): PeekSnapshot | null;
  /** One call of the Control Panel. Never rejects. */
  call(request: PeekRequest): Promise<PeekReply>;
  /** A frame's answer to a fill, read on its guest's own `ipc`; one that does not answer the fill in flight is dropped. */
  frameAnswer(guestId: number, frameKey: string, answer: FrameFilled): void;
  /** A frame's answer to Make's username ask; one that does not answer the Make in flight is dropped. */
  frameUsername(guestId: number, frameKey: string, answer: FrameUsername): void;
  /** Values MAIN holds right now: a held typed login counts one. */
  heldValues(): number;
  /**
   * The Control Panel forgot `account` (Remove): a fill or Make of it in flight ends as a Cancel ends it, so nothing of
   * it reaches a page from now on, and its one-time code grant goes.
   */
  forgot(account: string): void;
}

/** A guest's changes within this long go to the window as one snapshot. */
export const PUSH_DEBOUNCE_MS = 100;

/** Most frames with a form MAIN keeps per guest; a report from one more frame is dropped. */
export const PEEK_FRAMES_MAX = 32;

/** A page's passkey start counts once in this long; a start sooner after the last one is dropped. */
export const PASSKEY_REPORT_MS = 5_000;

/** A page's focused field goes to the window at most once in this long; what comes between, only its last state. */
export const FIELD_PUSH_MS = 16;

/** Every line the fill logs: none names an account, origin, title, username, or says what 1Password answered. */
export const PEEK_LOG = {
  lateAnswer: '[mlx] peek sign-in: a 1Password answer came after its fill ended and was dropped',
  noFrameAnswer: '[mlx] peek sign-in: a frame did not say what it filled',
} as const;

type FillRequest = Extract<PeekRequest, { op: 'fill' }>;

interface GrantEntry {
  grant: PeekGrant;
  /** The host of the frame the login was filled into. */
  host: string;
  /** The page's site when the grant was made: a main document on another site drops the grant. */
  mainSite: string | null;
  /** A form holding the filled fields was submitted. */
  submitted: boolean;
  cancelExpiry: () => void;
}

/** A page watched after a fill: what it does once the filled form is submitted. */
interface Watch {
  /** The frame the fill went to, and the fill: `failed` empties it. */
  frame: FrameHandle;
  fillId: string;
  title: string;
  host: string;
  /** The login's site: only a code form there can take its code, so only one there says a code is next. */
  site: string;
  /** The main document's origin and path at the last submit; null until a submit. */
  path: string | null;
  events: VerdictEvent[];
  cancelWake: () => void;
}

/** A fill or a Make, from its request until it answers: one per guest at a time. Nothing here holds a value. */
interface Job {
  id: string;
  /** Who asked: the person for a Make, which `cancel-fill` for the person stops like their fill. */
  owner: PeekOwner;
  /** The 1Password account it reads or writes. */
  account: string;
  /** The frame the approval or the person's Make showed, read live at every check. */
  frame: FrameHandle;
  /** Ends the current wait with this code. */
  stop: (code: PeekCode) => void;
  /** Takes the frame's answer, once the value was sent. */
  answered: ((answer: FrameFilled) => void) | null;
  /** Takes the frame's username, while Make asks for it. */
  named: ((answer: FrameUsername) => void) | null;
}

interface Fill extends Job {
  request: FillRequest;
  /** The grant a code fill uses; null for a login fill. */
  grant: GrantEntry | null;
}

/** A login the person typed and submitted, held for a save: the one place MAIN keeps a typed password. */
interface TypedLogin {
  /** The origin of the frame it was typed in. */
  origin: string;
  host: string;
  /** How the never-save list names its site. */
  site: string;
  /** The page's site when it was typed: a main document on another site drops it. */
  mainSite: string | null;
  username: string | null;
  password: string;
  until: number;
  cancelExpiry: () => void;
}

/** What a save or a Make knows of the login it sends, apart from its password. */
interface NewLogin {
  title: string;
  username: string | null;
  url: string;
}

/** The helper's answer to a reveal: the value for the step, or the code the fill is refused with. */
type Revealed = { username: string | null; password: string } | { code: string } | PeekCode;

interface FrameEntry {
  frame: FrameHandle;
  /** The frame's origin when it reported. A frame now at another origin holds another document. */
  origin: string;
  host: string;
  forms: FrameForms;
}

/** The frame whose login or code field has the focus, and its last report. */
interface FieldEntry {
  frame: FrameHandle;
  report: Extract<FrameField, { role: FieldRole }>;
}

interface LastFill {
  frame: FrameHandle;
  fillId: string;
  owner: PeekOwner;
}

interface GuestEntry {
  guest: GuestHandle;
  frames: Map<string, FrameEntry>;
  /** Frames of plain http, not loopback, whose last report showed a login form, at that origin: never filled. */
  httpLogins: Map<string, { frame: FrameHandle; origin: string }>;
  cancelPush: (() => void) | null;
  /** The last snapshot pushed, serialized; a push that would repeat it is skipped. */
  pushed: string | null;
  flow: PeekFlow | null;
  /** At most one fill or Make per guest at a time. */
  fill: Job | null;
  grant: GrantEntry | null;
  /** The last fill that reached a frame, for Clear. */
  lastFill: LastFill | null;
  /** The person's last fill when a Cancel of the page came: the one `clear-cancelled` may empty. */
  cancelled: LastFill | null;
  watch: Watch | null;
  typed: TypedLogin | null;
  passkey: PeekPasskey | null;
  /** When the last passkey start counted; null before any. */
  passkeyAt: number | null;
  field: FieldEntry | null;
  /** The last field message pushed, serialized; null before any. */
  fieldSent: string | null;
  /** Ends the wait before the next field push; null when none waits. */
  fieldWait: (() => void) | null;
  /** The field changed during that wait. */
  fieldDue: boolean;
}

function kindsOf(forms: FrameForms): PeekFormKind[] {
  const kinds: PeekFormKind[] = [];
  if (forms.login) kinds.push('login');
  if (forms.signup) kinds.push('signup');
  if (forms.code) kinds.push('code');
  return kinds;
}

function isOrigin(value: string | null): value is string {
  return value !== null && value.length >= 1 && value.length <= HELPER_ORIGIN_MAX;
}

/** The registrable domain, or the origin when there is none (loopback, an IP, a suffix the list does not know). */
function siteOf(target: FillableOrigin): string {
  return target.site ?? target.origin;
}

/** Plain http on a host that is not loopback; with no login to fill there, it is never fillable. */
function isPlainHttp(origin: string): boolean {
  return fillableOrigin(origin) === null && URL.parse(origin)?.protocol === 'http:';
}

function siteOfOrigin(origin: string | null): string | null {
  const target = isOrigin(origin) ? fillableOrigin(origin) : null;
  return target === null ? null : siteOf(target);
}

function readRevealed(reply: unknown, step: FillRequest['step']): Revealed {
  if (typeof reply !== 'object' || reply === null || Array.isArray(reply)) return 'failed';
  const record = reply as Record<string, unknown>;
  const keys = Object.keys(record).length;
  const { kind, username, password, code } = record;
  if (kind === 'code') return keys === 2 && isHelperCode(code) ? code : 'failed';
  if (step === 'login' && kind === 'login-secret' && keys === 3) {
    if (typeof password === 'string' && password !== '' && (username === null || typeof username === 'string')) {
      return { username, password };
    }
  }
  if (step !== 'login' && kind === 'code-secret' && keys === 2 && typeof code === 'string' && code !== '') {
    return { code };
  }
  return 'failed';
}

/** Which fields a fill of `step` writes. */
function targetOf(step: FillRequest['step']): FrameFill['target'] {
  return step === 'login' ? 'login' : 'code';
}

/** What a frame's answer means for the fill: the parts it filled, or why it filled none. */
function frameResult(target: FrameFill['target'], answer: FrameFilled | PeekCode): FilledPart[] | PeekCode {
  if (typeof answer === 'string') return answer;
  if ('refused' in answer) {
    if (answer.refused === 'get-form') return 'get-form';
    return answer.refused === 'origin' ? 'frame-moved' : 'no-form';
  }
  return answer.filled.includes(target === 'code' ? 'one-time code' : 'password') ? answer.filled : 'no-form';
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** The code of a helper's `{kind: 'code'}` reply; `failed` for any other reply. */
function codeOf(reply: unknown): PeekCode {
  if (!isRecord(reply) || reply.kind !== 'code' || Object.keys(reply).length !== 2) return 'failed';
  return isHelperCode(reply.code) ? reply.code : 'failed';
}

/** A saved login's place in 1Password, from a `created` (`password` absent) or `made` reply; else the code. */
function readSavedPlace(
  reply: unknown,
  kind: 'created' | 'made',
): { vaultId: string; itemId: string; vault: string; password: string | null } | PeekCode {
  if (!isRecord(reply) || reply.kind === 'code') return codeOf(reply);
  const { vaultId, itemId, vault, password } = reply;
  if (reply.kind !== kind || Object.keys(reply).length !== (kind === 'made' ? 5 : 4)) return 'failed';
  if (!isHelperId(vaultId) || !isHelperId(itemId) || typeof vault !== 'string' || vault.length > PEEK_TITLE_MAX) {
    return 'failed';
  }
  if (kind === 'created') return { vaultId, itemId, vault, password: null };
  return isHelperSecret(password) ? { vaultId, itemId, vault, password } : 'failed';
}

/** The title a login saved from a page gets: the page's host, past a leading `www.`. */
export function loginTitle(host: string): string {
  const title = host.startsWith('www.') && host.length > 'www.'.length ? host.slice('www.'.length) : host;
  return title.slice(0, HELPER_TEXT_MAX);
}

const refused = (code: PeekCode): PeekReply => ({ kind: 'refused', code });

export function createPeekSignin(deps: PeekSigninDeps): PeekSignin {
  const guests = new Map<number, GuestEntry>();
  /** When each guest last took the focus; kept apart so a focus before any report counts. */
  const focusedAt = new Map<number, number>();
  let fillsMinted = 0;
  /** Values inside the synchronous block of `deliver` or `deliverMade`; 0 at any other moment. */
  let held = 0;
  /** Off until the Control Panel turns it on. */
  let capture: { on: boolean; neverSave: ReadonlySet<string> } = { on: false, neverSave: new Set() };

  /** The frames still at the origin they reported from; the rest are dropped here. */
  function liveFrames(entry: GuestEntry): FrameEntry[] {
    const live: FrameEntry[] = [];
    for (const [key, frame] of entry.frames) {
      if (frame.frame.origin() === frame.origin) live.push(frame);
      else entry.frames.delete(key);
    }
    return live;
  }

  /** The plain http login frames still at the origin they reported from; the rest are dropped here. */
  function liveHttpLogins(entry: GuestEntry): number {
    for (const [key, kept] of entry.httpLogins) if (kept.frame.origin() !== kept.origin) entry.httpLogins.delete(key);
    return entry.httpLogins.size;
  }

  function build(entry: GuestEntry): PeekSnapshot {
    const frames = liveFrames(entry);
    const ordered = [...frames.filter((frame) => frame.frame.top), ...frames.filter((frame) => !frame.frame.top)];
    const forms: PeekForm[] = [];
    for (const frame of ordered) {
      for (const kind of kindsOf(frame.forms)) {
        if (forms.length === PEEK_FORMS_MAX) break;
        const getForm = kind === 'signup' && frame.forms.signupGet;
        forms.push({
          frame: frame.frame.key,
          origin: frame.origin,
          host: frame.host,
          kind,
          top: frame.frame.top,
          getForm,
        });
      }
    }
    const main = entry.guest.mainOrigin();
    const mainOrigin = isOrigin(main) ? main : null;
    const typed = entry.typed;
    return {
      guest: entry.guest.id,
      mainOrigin,
      fillable: mainOrigin !== null && fillableOrigin(mainOrigin) !== null,
      forms,
      flow: entry.flow,
      passkey: entry.passkey,
      typed: typed === null ? null : { host: typed.host, username: typed.username, until: typed.until },
    };
  }

  function entryOf(guest: GuestHandle): GuestEntry {
    let entry = guests.get(guest.id);
    if (entry === undefined) {
      entry = {
        guest,
        frames: new Map(),
        httpLogins: new Map(),
        cancelPush: null,
        pushed: null,
        flow: null,
        fill: null,
        grant: null,
        lastFill: null,
        cancelled: null,
        watch: null,
        typed: null,
        passkey: null,
        passkeyAt: null,
        field: null,
        fieldSent: null,
        fieldWait: null,
        fieldDue: false,
      };
      guests.set(guest.id, entry);
    }
    entry.guest = guest;
    return entry;
  }

  /** Takes the page's held login away: its password stays only where the caller passes it at once. */
  function takeTyped(entry: GuestEntry): TypedLogin | null {
    const typed = entry.typed;
    if (typed === null) return null;
    typed.cancelExpiry();
    entry.typed = null;
    schedulePush(entry);
    return typed;
  }

  /**
   * The page's held login while its 2 minutes last by the clock. The expiry timer alone is not enough: a timer that has
   * not run yet (the Mac slept) would keep a password held past `until`, so a read past it drops the hold here.
   */
  function liveTyped(entry: GuestEntry): TypedLogin | null {
    const typed = entry.typed;
    if (typed === null) return null;
    if (deps.now() < typed.until) return typed;
    takeTyped(entry);
    return null;
  }

  /** Holds a login the person submitted, while capture allows its site; else it is dropped here. */
  function holdTyped(entry: GuestEntry, origin: string | null, submit: FrameSubmit): void {
    const target = isOrigin(origin) ? fillableOrigin(origin) : null;
    if (!capture.on || target === null || capture.neverSave.has(siteOf(target))) return;
    takeTyped(entry);
    const typed: TypedLogin = {
      origin: target.origin,
      host: target.host,
      site: siteOf(target),
      mainSite: siteOfOrigin(entry.guest.mainOrigin()),
      username: submit.username,
      password: submit.password,
      until: deps.now() + TYPED_HOLD_MS,
      cancelExpiry: () => {},
    };
    typed.cancelExpiry = deps.delay(() => {
      if (entry.typed === typed) takeTyped(entry);
    }, TYPED_HOLD_MS);
    entry.typed = typed;
    schedulePush(entry);
  }

  /**
   * Sends a save, an update or a make to the helper as one call, and waits for its answer: nothing MAIN does stops
   * 1Password once it has the call. `lost` when no answer will come and 1Password may have saved it: the helper host
   * says the helper went after it took the call, or {@link SAVE_WAIT_MS} passed, which the host never lets happen.
   */
  function helperWrite(request: HelperRequest): Promise<{ reply: unknown } | 'lost'> {
    let sent: Promise<unknown>;
    try {
      sent = deps.helper(request);
    } catch {
      sent = Promise.resolve(null);
    }
    return new Promise((resolve) => {
      const cancelTimer = deps.delay(() => resolve('lost'), SAVE_WAIT_MS);
      const answer = (reply: unknown): void => {
        cancelTimer();
        resolve(isRecord(reply) && reply.kind === 'lost' && Object.keys(reply).length === 1 ? 'lost' : { reply });
      };
      sent.then(answer, () => answer(null));
    });
  }

  /**
   * Save and Update: the held login's password goes to the helper in the call this makes, and MAIN keeps nothing of it
   * once this returns. Null when the page holds none.
   */
  function sendTyped(
    entry: GuestEntry,
    request: Extract<PeekRequest, { op: 'save' | 'update' }>,
  ): { reply: Promise<{ reply: unknown } | 'lost'>; login: NewLogin } | null {
    const typed = takeTyped(entry);
    if (typed === null) return null;
    const login: NewLogin = { title: loginTitle(typed.host), username: typed.username, url: typed.origin };
    const { account } = request;
    const call: HelperRequest =
      request.op === 'save'
        ? { op: 'create-login', account, vaultId: request.vaultId, ...login, password: typed.password }
        : {
            op: 'update-password',
            account,
            vaultId: request.vaultId,
            itemId: request.itemId,
            password: typed.password,
            origin: typed.origin,
          };
    return { reply: helperWrite(call), login };
  }

  async function save(request: Extract<PeekRequest, { op: 'save' | 'update' }>): Promise<PeekReply> {
    const entry = guests.get(request.guest);
    if (entry === undefined || !entry.guest.alive()) return refused('no-guest');
    // The hold the person was shown ended (2 minutes, Not now, the page moved on), or a later submit took its place.
    if (liveTyped(entry)?.until !== request.until) return refused('timed-out');
    const sent = sendTyped(entry, request);
    if (sent === null) return refused('timed-out');
    const answer = await sent.reply;
    if (answer === 'lost') return { kind: 'lost' };
    const { reply } = answer;
    if (request.op === 'update') {
      if (isRecord(reply) && reply.kind === 'ok' && Object.keys(reply).length === 1) return { kind: 'ok' };
      return refused(codeOf(reply));
    }
    const place = readSavedPlace(reply, 'created');
    if (typeof place === 'string') return refused(place);
    const { vaultId, itemId, vault } = place;
    return { kind: 'saved', saved: { vaultId, itemId, vault, ...sent.login } };
  }

  /**
   * The page's focused field, while its frame is live and its last report showed a form of its kind (a code form for a
   * code field, else a login form) at its live origin.
   */
  function fieldOf(entry: GuestEntry): PeekField {
    const kept = entry.field;
    const known = kept === null ? undefined : entry.frames.get(kept.frame.key);
    const shown = known !== undefined && (kept?.report.role === 'code' ? known.forms.code : known.forms.login);
    if (kept === null || known === undefined || !shown || kept.frame.origin() !== known.origin) {
      return { guest: entry.guest.id, frame: null };
    }
    const { role, rect, viewport } = kept.report;
    return { guest: entry.guest.id, frame: kept.frame.key, role, rect, viewport };
  }

  /** Pushes the page's focused field when it changed, at most once per {@link FIELD_PUSH_MS}. */
  function pushField(entry: GuestEntry): void {
    if (entry.fieldWait !== null) {
      entry.fieldDue = true;
      return;
    }
    const field = fieldOf(entry);
    const serialized = JSON.stringify(field);
    if (serialized === entry.fieldSent || (entry.fieldSent === null && field.frame === null)) return;
    entry.fieldSent = serialized;
    deps.pushField(field);
    entry.fieldWait = deps.delay(() => {
      entry.fieldWait = null;
      if (!entry.fieldDue) return;
      entry.fieldDue = false;
      if (guests.get(entry.guest.id) === entry && entry.guest.alive()) pushField(entry);
    }, FIELD_PUSH_MS);
  }

  function schedulePush(entry: GuestEntry): void {
    if (entry.cancelPush !== null) return;
    entry.cancelPush = deps.delay(() => {
      entry.cancelPush = null;
      if (guests.get(entry.guest.id) !== entry || !entry.guest.alive()) return;
      const snapshot = build(entry);
      const serialized = JSON.stringify(snapshot);
      if (serialized === entry.pushed) return;
      entry.pushed = serialized;
      deps.push(snapshot);
    }, PUSH_DEBOUNCE_MS);
  }

  function dropGrant(entry: GuestEntry): void {
    entry.grant?.cancelExpiry();
    entry.grant = null;
  }

  /** The grant goes before its time: the code prompt and the filled line it kept go with it. */
  function endGrant(entry: GuestEntry): void {
    dropGrant(entry);
    const phase = entry.flow?.phase;
    if (phase === 'filled' || phase === 'code-filled' || phase === 'code') entry.flow = null;
    schedulePush(entry);
  }

  /** Drops a finished flow; a fill in flight keeps its own. */
  function dropFlow(entry: GuestEntry): void {
    if (entry.flow?.phase !== 'waiting') entry.flow = null;
  }

  /** The grant of a login fill, until the end of its approval (`until`). */
  function setGrant(entry: GuestEntry, request: FillRequest, target: FillableOrigin, until: number): GrantEntry {
    dropGrant(entry);
    const { account, vaultId, itemId, title, owner } = request;
    const grant: GrantEntry = {
      grant: {
        account,
        vaultId,
        itemId,
        title: title.slice(0, PEEK_TITLE_MAX),
        site: siteOf(target),
        until,
        codeDone: false,
        owner,
      },
      host: target.host,
      mainSite: siteOfOrigin(entry.guest.mainOrigin()),
      submitted: false,
      cancelExpiry: () => {},
    };
    grant.cancelExpiry = deps.delay(() => {
      if (entry.grant !== grant) return;
      entry.grant = null;
      const phase = entry.flow?.phase;
      if (phase === 'filled' || phase === 'code-filled' || phase === 'code') entry.flow = null;
      schedulePush(entry);
    }, until - deps.now());
    entry.grant = grant;
    return grant;
  }

  /**
   * While the grant may still fill a one-time code: the live frame on its site that holds a code form, top frame first.
   * The code prompt names it, so the page's Fill code never picks another site's code form.
   */
  function codeFrame(entry: GuestEntry): FrameEntry | null {
    const grant = entry.grant?.grant;
    if (grant === undefined || grant.codeDone || deps.now() >= grant.until) return null;
    const asked = liveFrames(entry).filter((frame) => frame.forms.code && siteOfOrigin(frame.origin) === grant.site);
    return asked.find((frame) => frame.frame.top) ?? asked[0] ?? null;
  }

  function endWatch(entry: GuestEntry): void {
    entry.watch?.cancelWake();
    entry.watch = null;
  }

  /** Watches the page the fill went to, until its verdict. */
  function startWatch(entry: GuestEntry, fill: Job, title: string, target: FillableOrigin): void {
    endWatch(entry);
    const { host } = target;
    const site = siteOf(target);
    entry.watch = {
      frame: fill.frame,
      fillId: fill.id,
      title,
      host,
      site,
      path: null,
      events: [],
      cancelWake: () => {},
    };
  }

  /** The verdict on the page's events so far, and what it changes; a page still pending is asked again later. */
  function judge(entry: GuestEntry): void {
    const watch = entry.watch;
    if (watch === null || watch.path === null) return;
    watch.cancelWake();
    watch.cancelWake = () => {};
    const now = deps.now();
    const { title, host } = watch;
    switch (signInVerdict(watch.events, now)) {
      case 'pending': {
        const at = verdictWakeAt(watch.events, now);
        if (at === null) return;
        watch.cancelWake = deps.delay(
          () => {
            if (guests.get(entry.guest.id) === entry && entry.watch === watch) judge(entry);
          },
          Math.max(0, at - now),
        );
        return;
      }
      case 'code': {
        endWatch(entry);
        const asked = codeFrame(entry);
        if (asked !== null) entry.flow = { phase: 'code', title, host, frame: asked.frame.key };
        // The site did not take the code that went: its line ends, and the next code needs the person's own sheet.
        else if (entry.flow?.phase === 'code-filled') entry.flow = null;
        break;
      }
      case 'signed-in':
        endWatch(entry);
        entry.flow = { phase: 'signed-in', title, host };
        break;
      case 'failed':
        endWatch(entry);
        watch.frame.send(FRAME_CLEAR_CHANNEL, { fillId: watch.fillId } satisfies FrameClear);
        if (entry.lastFill?.fillId === watch.fillId) entry.lastFill = null;
        dropGrant(entry);
        entry.flow = { phase: 'failed', title, host };
        break;
      case 'unknown':
        endWatch(entry);
        if (entry.flow?.phase === 'filled' || entry.flow?.phase === 'code-filled') entry.flow = null;
        break;
    }
    schedulePush(entry);
  }

  /** Records one of the page's moves for its verdict, once the filled form was submitted. */
  function witness(entry: GuestEntry, event: VerdictEvent): void {
    if (entry.watch === null || entry.watch.path === null) return;
    entry.watch.events.push(event);
    judge(entry);
  }

  /**
   * Drops a notice the page no longer backs, where no verdict will: a code prompt once no live frame holds a code form
   * the grant can fill (one that still has such a frame names the one now first), or a filled login whose frame has no
   * login form left before any submit. The grant stays.
   */
  function recheckFlow(entry: GuestEntry): void {
    const flow = entry.flow;
    if (flow?.phase === 'code') {
      const asked = codeFrame(entry);
      if (asked === null) entry.flow = null;
      else if (asked.frame.key !== flow.frame) entry.flow = { ...flow, frame: asked.frame.key };
    }
    const watch = entry.watch;
    if (flow?.phase !== 'filled' || watch === null || watch.path !== null) return;
    const filled = liveFrames(entry).find((frame) => frame.frame.key === watch.frame.key);
    if (filled === undefined || (!filled.forms.login && !filled.forms.signup)) entry.flow = null;
  }

  /**
   * A code form on the login's site that shows up once the verdict is over, while the grant may still fill its code and
   * the filled form went: a two-factor page reached through a step with no form (a passkey, a phone prompt) settled as
   * signed in first. Only over no notice or that signed-in one.
   */
  function lateCode(entry: GuestEntry): void {
    const kept = entry.grant;
    const phase = entry.flow?.phase ?? null;
    if (kept === null || !kept.submitted || entry.watch !== null || (phase !== null && phase !== 'signed-in')) return;
    const asked = codeFrame(entry);
    if (asked !== null)
      entry.flow = { phase: 'code', title: kept.grant.title, host: kept.host, frame: asked.frame.key };
  }

  /**
   * A new focus at a code field of the frame whose code fill was submitted, while its code-filled line stands: the site
   * asks for a code again in a field it swapped in faster than a forms report tells. The line ends as when the code
   * form comes back, and the grant stays spent. The frame's own fill never starts a focus.
   */
  function codeAgain(entry: GuestEntry, frame: FrameHandle): void {
    const watch = entry.watch;
    const shown = fieldOf(entry);
    if (entry.flow?.phase !== 'code-filled' || watch === null || watch.path === null) return;
    if (watch.frame.key !== frame.key || shown.frame !== frame.key || shown.role !== 'code') return;
    endWatch(entry);
    entry.flow = null;
    schedulePush(entry);
  }

  /** Whether the page's live frames hold a login form, and a code form on the watched login's site, as one event. */
  function formsEvent(entry: GuestEntry): VerdictEvent {
    const frames = liveFrames(entry);
    const site = entry.watch?.site ?? null;
    return {
      t: deps.now(),
      kind: 'forms',
      login: frames.some((frame) => frame.forms.login),
      code: frames.some((frame) => frame.forms.code && siteOfOrigin(frame.origin) === site),
    };
  }

  /** The guest's grant, when it lets this request fill the login's one-time code now. */
  function grantFor(entry: GuestEntry, request: FillRequest, target: FillableOrigin): GrantEntry | null {
    const kept = entry.grant;
    if (kept === null) return null;
    const { grant } = kept;
    if (grant.account !== request.account || grant.vaultId !== request.vaultId || grant.itemId !== request.itemId) {
      return null;
    }
    if (grant.owner !== request.owner || grant.codeDone || deps.now() >= grant.until) return null;
    return grant.site === siteOf(target) ? kept : null;
  }

  /**
   * The one synchronous block that holds a value: read the helper's reply, check the frame is still where the approval
   * showed it, send, and let go. Answers null when the value reached the frame. The clock decides the fill's wait
   * (`waitUntil`) and the code's grant, not whether their timers ran yet.
   */
  function deliver(entry: GuestEntry, fill: Fill, reply: unknown, waitUntil: number): PeekCode | null {
    held += 1;
    try {
      if (deps.now() >= waitUntil) return 'timed-out';
      const revealed = readRevealed(reply, fill.request.step);
      if (typeof revealed === 'string') return revealed;
      if (fill.grant !== null) {
        // The code is out of 1Password: the approval's one code is used, whatever the frame does with it.
        if (entry.grant !== fill.grant || deps.now() >= fill.grant.grant.until) return 'no-grant';
        fill.grant.grant.codeDone = true;
      }
      const live = fill.frame.origin();
      if (live === null) return 'no-frame';
      if (live !== fill.request.origin) return 'frame-moved';
      const until = deps.now() + FRAME_ANSWER_MS;
      const payload: FrameFill =
        'code' in revealed
          ? {
              fillId: fill.id,
              origin: live,
              target: 'code',
              username: null,
              password: null,
              code: revealed.code,
              until,
            }
          : {
              fillId: fill.id,
              origin: live,
              target: 'login',
              username: revealed.username,
              password: revealed.password,
              code: null,
              until,
            };
      if (!fill.frame.send(FRAME_FILL_CHANNEL, payload)) return 'no-frame';
      entry.lastFill = { frame: fill.frame, fillId: fill.id, owner: fill.owner };
      return null;
    } finally {
      held -= 1;
    }
  }

  /**
   * Asks 1Password, racing {@link FILL_WAIT_MS}, the approval's end `until` and `fill.stop`. Null: the value reached
   * the frame. A wait that ends before the reply cancels the reveal, so a stopped fill starts no read or prompt later.
   */
  function askHelper(entry: GuestEntry, fill: Fill, until: number): Promise<PeekCode | null> {
    const { account, vaultId, itemId, origin, step } = fill.request;
    const request: HelperRequest = {
      op: step === 'login' ? 'reveal-login' : 'reveal-code',
      account,
      vaultId,
      itemId,
      origin,
    };
    const cancel = new AbortController();
    return new Promise((resolve) => {
      let open = true;
      let cancelTimer = (): void => {};
      const settle = (code: PeekCode | null): void => {
        if (!open) return;
        open = false;
        cancelTimer();
        cancel.abort();
        resolve(code);
      };
      fill.stop = settle;
      const waitUntil = Math.min(deps.now() + FILL_WAIT_MS, until);
      cancelTimer = deps.delay(() => settle('timed-out'), waitUntil - deps.now());
      Promise.resolve()
        .then(() => deps.helper(request, cancel.signal))
        .then(
          (reply) => {
            if (!open) {
              deps.log(PEEK_LOG.lateAnswer);
              return;
            }
            settle(deliver(entry, fill, reply, waitUntil));
          },
          () => settle('failed'),
        );
    });
  }

  /** Waits {@link FRAME_ANSWER_MS} for the frame to say what it filled. */
  function awaitFrame(fill: Job): Promise<FrameFilled | PeekCode> {
    return new Promise((resolve) => {
      let open = true;
      let cancelTimer = (): void => {};
      const settle = (answer: FrameFilled | PeekCode): void => {
        if (!open) return;
        open = false;
        cancelTimer();
        fill.answered = null;
        resolve(answer);
      };
      fill.stop = settle;
      fill.answered = settle;
      cancelTimer = deps.delay(() => {
        deps.log(PEEK_LOG.noFrameAnswer);
        settle('no-frame');
      }, FRAME_ANSWER_MS);
    });
  }

  async function fill(request: FillRequest): Promise<PeekReply> {
    // A code alone is released only on the person's own sheet: an agent's card approves a login.
    if (request.step === 'code-only' && request.owner !== 'person') return refused('not-allowed');
    // The approval's end as MAIN takes it: never past its own 2 minutes from now.
    const approved = Math.min(request.until, deps.now() + CODE_GRANT_MS);
    if (deps.now() >= approved) return refused('timed-out');
    const entry = guests.get(request.guest);
    if (entry === undefined || !entry.guest.alive()) return refused('no-guest');
    const target = fillableOrigin(request.origin);
    if (target === null) return refused('not-https');
    const known = entry.frames.get(request.frame);
    const live = known?.frame.origin() ?? null;
    if (known === undefined || live === null) return refused('no-frame');
    // The frame shows another document than the one the approval showed, or than the one it reported.
    if (live !== request.origin || known.origin !== live) return refused('frame-moved');
    const forms = known.forms;
    if (request.step === 'login' ? !forms.login && !forms.signup : !forms.code) return refused('no-form');
    if (entry.fill !== null) return refused('busy');
    const grant = request.step === 'code' ? grantFor(entry, request, target) : null;
    if (request.step === 'code' && grant === null) return refused('no-grant');

    endWatch(entry);
    fillsMinted += 1;
    const title = request.title.slice(0, PEEK_TITLE_MAX);
    const current: Fill = {
      id: `p${fillsMinted}`,
      owner: request.owner,
      account: request.account,
      request,
      frame: known.frame,
      grant,
      stop: () => {},
      answered: null,
      named: null,
    };
    entry.fill = current;
    entry.flow = { phase: 'waiting', title, host: target.host, step: request.step };
    schedulePush(entry);

    const sent = await askHelper(entry, current, approved);
    const result = sent === null ? frameResult(targetOf(request.step), await awaitFrame(current)) : sent;
    if (guests.get(request.guest) !== entry) return refused('no-guest');
    if (entry.fill === current) entry.fill = null;
    if (typeof result === 'string' && entry.lastFill?.fillId === current.id) {
      // The value reached the frame, but the fill ended cancelled, refused or unanswered: a frame that writes it late
      // writes it before this clear, so nothing of a fill that did not end filled stays in the page.
      entry.lastFill.frame.send(FRAME_CLEAR_CHANNEL, { fillId: current.id } satisfies FrameClear);
      entry.lastFill = null;
    }
    let reply: PeekReply;
    if (typeof result === 'string') {
      entry.flow = result === 'cancelled' ? null : { phase: 'refused', title, host: target.host, code: result };
      reply = refused(result);
    } else {
      let until: number;
      if (grant !== null) until = grant.grant.until;
      else {
        const made = setGrant(entry, request, target, approved);
        // The sheet approved this one code: its grant has nothing left to fill, and stands only for the notice.
        if (request.step === 'code-only') made.grant.codeDone = true;
        until = made.grant.until;
      }
      entry.flow = { phase: request.step === 'login' ? 'filled' : 'code-filled', title, host: target.host, until };
      startWatch(entry, current, title, target);
      reply = { kind: 'filled', filled: result };
    }
    schedulePush(entry);
    return reply;
  }

  /** Waits {@link USERNAME_ASK_MS} for the frame to say which username its sign-up form holds; none past it. */
  function askUsername(job: Job): Promise<{ username: string | null } | PeekCode> {
    return new Promise((resolve) => {
      let open = true;
      let cancelTimer = (): void => {};
      const settle = (answer: { username: string | null } | PeekCode): void => {
        if (!open) return;
        open = false;
        cancelTimer();
        job.named = null;
        resolve(answer);
      };
      job.stop = settle;
      job.named = (answer) => settle({ username: answer.username });
      cancelTimer = deps.delay(() => settle({ username: null }), USERNAME_ASK_MS);
      if (!job.frame.send(FRAME_ASK_USERNAME_CHANNEL, { fillId: job.id } satisfies FrameAskUsername)) {
        settle('no-frame');
      }
    });
  }

  /**
   * The one synchronous block that holds a made password: read the helper's reply, check the frame is still at the
   * origin the login was made for, send it to the frame's new-password fields, and let go. The login is saved in
   * 1Password whatever the frame does, so a fill that did not go still answers where it was saved; `stopped` is why
   * the Make was stopped while 1Password made it (the page moved on or went, a Cancel), and then nothing is sent.
   */
  function deliverMade(
    entry: GuestEntry,
    job: Job,
    reply: unknown,
    login: NewLogin,
    stopped: PeekCode | null,
  ): { saved: PeekSaved; code: PeekCode | null } | PeekCode {
    held += 1;
    try {
      const made = readSavedPlace(reply, 'made');
      if (typeof made === 'string') return made;
      const saved: PeekSaved = { vaultId: made.vaultId, itemId: made.itemId, vault: made.vault, ...login };
      if (stopped !== null) return { saved, code: stopped };
      const live = job.frame.origin();
      if (live === null) return { saved, code: 'no-frame' };
      if (live !== login.url) return { saved, code: 'frame-moved' };
      if (made.password === null) return { saved, code: 'failed' };
      const payload: FrameFill = {
        fillId: job.id,
        origin: live,
        target: 'new-password',
        username: null,
        password: made.password,
        code: null,
        until: deps.now() + FRAME_ANSWER_MS,
      };
      if (!job.frame.send(FRAME_FILL_CHANNEL, payload)) return { saved, code: 'no-frame' };
      entry.lastFill = { frame: job.frame, fillId: job.id, owner: job.owner };
      return { saved, code: null };
    } finally {
      held -= 1;
    }
  }

  /**
   * Has the helper make and save a password, and waits for its answer (as a save does): a `job.stop` meanwhile only
   * keeps the password from the frame.
   */
  async function askMake(
    entry: GuestEntry,
    job: Job,
    request: HelperRequest,
    login: NewLogin,
  ): Promise<{ saved: PeekSaved; code: PeekCode | null } | PeekCode | 'lost'> {
    let stopped: PeekCode | null = null;
    job.stop = (code) => {
      stopped ??= code;
    };
    const answer = await helperWrite(request);
    return answer === 'lost' ? answer : deliverMade(entry, job, answer.reply, login, stopped);
  }

  /**
   * Make a strong password, on the person's own click in the sign-up menu: the frame's username, then 1Password makes
   * and saves the login, then the frame's new-password fields get the password. The frame must still be at the origin
   * the menu showed when the click arrives and when 1Password is asked, and its last report must not say the sign-up
   * form declares GET (`get-form`): 1Password is not asked for such a form.
   */
  async function make(request: Extract<PeekRequest, { op: 'make' }>): Promise<PeekReply> {
    const entry = guests.get(request.guest);
    if (entry === undefined || !entry.guest.alive()) return refused('no-guest');
    const target = fillableOrigin(request.origin);
    if (target === null) return refused('not-https');
    const known = entry.frames.get(request.frame);
    const live = known?.frame.origin() ?? null;
    if (known === undefined || live === null) return refused('no-frame');
    if (live !== request.origin || known.origin !== live) return refused('frame-moved');
    if (!known.forms.signup) return refused('no-form');
    if (known.forms.signupGet) return refused('get-form');
    if (entry.fill !== null) return refused('busy');

    fillsMinted += 1;
    const job: Job = {
      id: `p${fillsMinted}`,
      owner: 'person',
      account: request.account,
      frame: known.frame,
      stop: () => {},
      answered: null,
      named: null,
    };
    entry.fill = job;
    const asked = await askUsername(job);
    let result: { saved: PeekSaved; code: PeekCode | null } | PeekCode | 'lost' =
      typeof asked === 'string' ? asked : 'failed';
    if (typeof asked !== 'string') {
      // The frame's last report counts, one that came while it was asked too.
      const getForm = entry.frames.get(request.frame)?.forms.signupGet === true;
      if (job.frame.origin() !== request.origin) result = 'frame-moved';
      else if (getForm) result = 'get-form';
      else {
        const login: NewLogin = { title: loginTitle(target.host), username: asked.username, url: request.origin };
        const { account, vaultId } = request;
        result = await askMake(entry, job, { op: 'make-login', account, vaultId, ...login }, login);
        if (typeof result !== 'string' && result.code === null) {
          const filled = frameResult('new-password', await awaitFrame(job));
          if (typeof filled === 'string') result = { saved: result.saved, code: filled };
        }
      }
    }
    if (entry.fill === job) entry.fill = null;
    // No password reached MAIN, so none went to the frame.
    if (result === 'lost') return { kind: 'lost' };
    const code = typeof result === 'string' ? result : result.code;
    if (code !== null && entry.lastFill?.fillId === job.id) {
      // As for a fill: a frame that writes the password late writes it before this clear.
      entry.lastFill.frame.send(FRAME_CLEAR_CHANNEL, { fillId: job.id } satisfies FrameClear);
      entry.lastFill = null;
    }
    return typeof result === 'string' ? refused(result) : { kind: 'made', saved: result.saved, code: result.code };
  }

  function targets(): PeekTarget[] {
    const now = deps.now();
    const found: PeekTarget[] = [];
    for (const entry of guests.values()) {
      if (!entry.guest.alive()) continue;
      const { mainOrigin, forms } = build(entry);
      const httpLogin = liveHttpLogins(entry) > 0;
      if (forms.length === 0 && !httpLogin) continue;
      const grant = entry.grant !== null && now < entry.grant.grant.until ? { ...entry.grant.grant } : null;
      found.push({
        guest: entry.guest.id,
        title: entry.guest.title().slice(0, PEEK_TITLE_MAX),
        mainOrigin,
        focusedAt: focusedAt.get(entry.guest.id) ?? 0,
        forms,
        grant,
        httpLogin,
      });
    }
    return found.sort((a, b) => b.focusedAt - a.focusedAt);
  }

  async function respond(request: PeekRequest): Promise<PeekReply> {
    switch (request.op) {
      case 'targets':
        return { kind: 'targets', targets: targets() };
      case 'fill':
        return fill(request);
      case 'cancel': {
        const entry = guests.get(request.guest);
        if (entry === undefined) return { kind: 'ok' };
        entry.fill?.stop('cancelled');
        entry.cancelled = entry.lastFill?.owner === 'person' ? entry.lastFill : null;
        return { kind: 'ok' };
      }
      case 'cancel-fill': {
        const job = guests.get(request.guest)?.fill ?? null;
        if (job !== null && job.owner === request.owner) job.stop('cancelled');
        return { kind: 'ok' };
      }
      case 'drop-grant':
        for (const entry of guests.values()) if (entry.grant?.grant.owner === request.owner) endGrant(entry);
        return { kind: 'ok' };
      case 'open-1password':
        deps.openApp();
        return { kind: 'ok' };
      case 'clear':
      case 'clear-cancelled': {
        const entry = guests.get(request.guest);
        if (entry === undefined) return { kind: 'ok' };
        if (request.op === 'clear') entry.fill?.stop('cancelled');
        // Only the fill the Cancel found filled, while nothing came after it.
        else if (entry.fill !== null || entry.lastFill === null || entry.lastFill !== entry.cancelled) {
          return { kind: 'ok' };
        }
        if (entry.lastFill !== null) {
          entry.lastFill.frame.send(FRAME_CLEAR_CHANNEL, { fillId: entry.lastFill.fillId } satisfies FrameClear);
          entry.lastFill = null;
        }
        dropGrant(entry);
        endWatch(entry);
        dropFlow(entry);
        schedulePush(entry);
        return { kind: 'ok' };
      }
      case 'capture': {
        capture = { on: request.on, neverSave: new Set(request.neverSave) };
        for (const entry of guests.values()) {
          const typed = liveTyped(entry);
          if (typed !== null && (!capture.on || capture.neverSave.has(typed.site))) takeTyped(entry);
        }
        return { kind: 'ok' };
      }
      case 'typed': {
        const entry = guests.get(request.guest);
        const typed = entry === undefined ? null : liveTyped(entry);
        if (typed === null) return { kind: 'typed', typed: null };
        const info: PeekHeld = { origin: typed.origin, host: typed.host, username: typed.username, until: typed.until };
        return { kind: 'typed', typed: info };
      }
      case 'drop-typed': {
        const entry = guests.get(request.guest);
        // A later submit took the shown hold's place: the person has not seen that one yet.
        if (entry !== undefined && liveTyped(entry)?.until === request.until) takeTyped(entry);
        return { kind: 'ok' };
      }
      case 'save':
      case 'update':
        return save(request);
      case 'make':
        return make(request);
    }
  }

  return {
    report(guest, frame, forms): void {
      if (!guest.alive()) return;
      const entry = entryOf(guest);
      const origin = frame.origin();
      const fillable = isOrigin(origin) ? fillableOrigin(origin) : null;
      if (isOrigin(origin) && forms.login && isPlainHttp(origin)) {
        if (entry.httpLogins.has(frame.key) || liveHttpLogins(entry) < PEEK_FRAMES_MAX) {
          entry.httpLogins.set(frame.key, { frame, origin });
        }
      } else {
        entry.httpLogins.delete(frame.key);
      }
      if (origin === null || fillable === null || kindsOf(forms).length === 0) {
        entry.frames.delete(frame.key);
      } else if (entry.frames.has(frame.key) || liveFrames(entry).length < PEEK_FRAMES_MAX) {
        entry.frames.set(frame.key, { frame, origin, host: fillable.host, forms });
      }
      witness(entry, formsEvent(entry));
      recheckFlow(entry);
      lateCode(entry);
      schedulePush(entry);
      pushField(entry);
    },
    navigated(guestId): void {
      const entry = guests.get(guestId);
      if (entry === undefined) return;
      entry.frames.clear();
      entry.httpLogins.clear();
      entry.passkey = null;
      entry.field = null;
      pushField(entry);
      entry.fill?.stop('frame-moved');
      entry.lastFill = null;
      dropFlow(entry);
      const kept = entry.grant;
      if (kept !== null && siteOfOrigin(entry.guest.mainOrigin()) !== kept.mainSite) {
        const { grant } = kept;
        // The code the login's approval covers is not filled on another site.
        if (!grant.codeDone && deps.now() < grant.until)
          entry.flow = { phase: 'left', title: grant.title, host: kept.host };
        dropGrant(entry);
      }
      const typed = entry.typed;
      if (typed !== null && siteOfOrigin(entry.guest.mainOrigin()) !== typed.mainSite) takeTyped(entry);
      const path = entry.watch?.path ?? null;
      // A page that moves on before its filled form was submitted gives no verdict.
      if (path === null) endWatch(entry);
      else witness(entry, { t: deps.now(), kind: 'navigated', samePath: entry.guest.mainPath() === path });
      schedulePush(entry);
    },
    movedInPage(guestId): void {
      const entry = guests.get(guestId);
      if (entry === undefined) return;
      const before = entry.flow;
      recheckFlow(entry);
      if (entry.flow !== before) schedulePush(entry);
      const path = entry.watch?.path ?? null;
      // A move within the submitted path (a fragment, a query) says nothing about the sign-in.
      if (path === null || entry.guest.mainPath() === path) return;
      entry.watch?.events.push({ t: deps.now(), kind: 'navigated', samePath: false });
      witness(entry, formsEvent(entry));
    },
    submitted(guestId, frameKey): void {
      const entry = guests.get(guestId);
      const watch = entry?.watch ?? null;
      if (entry === undefined || watch === null || watch.frame.key !== frameKey) return;
      if (entry.grant !== null) entry.grant.submitted = true;
      watch.path = entry.guest.mainPath() ?? '';
      watch.events = [{ t: deps.now(), kind: 'submitted' }];
      judge(entry);
    },
    typedSubmit(guest, frame, submit): void {
      if (!guest.alive() || !capture.on) return;
      holdTyped(entryOf(guest), frame.origin(), submit);
    },
    passkey(guest, origin, report): void {
      const target = isOrigin(origin) ? fillableOrigin(origin) : null;
      if (!guest.alive() || target === null) return;
      // A frame of another site (an ad, an embed) neither puts its sheet over the page nor uses up the page's window.
      if (siteOf(target) !== siteOfOrigin(guest.mainOrigin())) return;
      const entry = entryOf(guest);
      const now = deps.now();
      if (report.phase === 'start') {
        if (entry.passkeyAt !== null && now - entry.passkeyAt < PASSKEY_REPORT_MS) return;
        entry.passkeyAt = now;
        entry.passkey = { origin: target.origin, host: target.host, op: report.op, phase: 'start', at: now };
      } else {
        const shown = entry.passkey;
        if (shown?.phase !== 'start' || shown.origin !== target.origin || shown.op !== report.op) return;
        entry.passkey = { ...shown, phase: 'end' };
      }
      schedulePush(entry);
    },
    field(guest, frame, report): void {
      if (!guest.alive()) return;
      const entry = entryOf(guest);
      const holds = entry.field?.frame.key === frame.key;
      if (report.role === null) {
        if (!holds) return;
        entry.field = null;
      } else if ((!report.start && !holds) || frame.origin() === null) {
        return;
      } else {
        entry.field = { frame, report };
        if (report.start) codeAgain(entry, frame);
      }
      pushField(entry);
    },
    focused(guestId): void {
      focusedAt.set(guestId, deps.now());
    },
    gone(guestId): void {
      const entry = guests.get(guestId);
      entry?.cancelPush?.();
      entry?.fieldWait?.();
      entry?.fill?.stop('no-guest');
      if (entry !== undefined) {
        dropGrant(entry);
        endWatch(entry);
        entry.typed?.cancelExpiry();
        entry.typed = null;
      }
      guests.delete(guestId);
      focusedAt.delete(guestId);
    },
    snapshot(guestId): PeekSnapshot | null {
      const entry = guests.get(guestId);
      if (entry === undefined || !entry.guest.alive()) return null;
      return build(entry);
    },
    call(request): Promise<PeekReply> {
      return respond(request).catch(() => refused('failed'));
    },
    frameAnswer(guestId, frameKey, answer): void {
      const current = guests.get(guestId)?.fill;
      if (current === undefined || current === null || current.answered === null) return;
      if (current.frame.key !== frameKey || answer.fillId !== current.id) return;
      current.answered(answer);
    },
    frameUsername(guestId, frameKey, answer): void {
      const current = guests.get(guestId)?.fill;
      if (current === undefined || current === null || current.named === null) return;
      if (current.frame.key !== frameKey || answer.fillId !== current.id) return;
      current.named(answer);
    },
    heldValues(): number {
      let typed = 0;
      for (const entry of guests.values()) if (liveTyped(entry) !== null) typed += 1;
      return held + typed;
    },
    forgot(account): void {
      for (const entry of guests.values()) {
        if (entry.fill?.account === account) entry.fill.stop('cancelled');
        if (entry.grant?.grant.account === account) endGrant(entry);
      }
    },
  };
}
