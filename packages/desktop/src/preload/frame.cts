/**
 * The frame preload. The `persist:web` and `persist:dev` sessions register it, so it runs in every frame of a Peek web
 * or local page, sandboxed, in its own isolated world. It tells MAIN whether the frame holds a login, sign-up or
 * one-time code form, and never a value. It exposes nothing to the page.
 *
 * It writes a login, a one-time code or a made password only when MAIN sends this frame a fill, and only while its own
 * origin is the one the fill names, never into a form that declares GET; it keeps no value after the fill, and Clear
 * empties the fields it filled. When a form holding those fields is submitted, it tells MAIN that much and nothing more,
 * so MAIN can tell whether the sign-in worked; a submit of such a form that would go with GET, once the page's own
 * handlers let it go, is stopped and those fields emptied instead.
 *
 * It reads a field's value in three places only. As the person types into a field that is or was a password, it keeps
 * what they typed there, in this world, weakly with the field, for {@link TYPED_KEEP_MS}. When the person submits a
 * form (their click on its submit button or Enter in it, {@link SUBMIT_ACT_MS} before at most) whose password they
 * typed into that very field, and the field still holds what they typed (not what Portato wrote, nor what the page's
 * script set or changed it to), it sends MAIN that password and the form's username, so MAIN can offer to save them.
 * It sends what they typed once: another submit needs new typing.
 * When MAIN asks before Make, it sends the username of the frame's sign-up form. Either way the username is never a
 * field that is or was for a password, nor one Portato wrote a password or a code into, nor equal to such a field's
 * value.
 *
 * Passkeys: {@link watchPasskeys} runs once in the page's own world, before any page script, and wraps
 * `navigator.credentials.get` and `create` so that a call for a passkey posts the page a message when it starts and when
 * it settles; the call and its result are the page's, unchanged. This world tells MAIN of such messages from its own
 * window and origin, as far as {@link passkeyGate} lets. On Windows the page also learns that conditional mediation is
 * not there: Electron would open the Windows Security window on page load for it. Nothing else is run in, or exposed
 * to, the page's world.
 *
 * Sandboxed CommonJS, like `index.cts`: it may require only `electron`, so the channel names, the code box bounds and
 * the fill shapes are copied from `src/onepassword/peek-protocol.ts`, and `__test__/frame-preload.test.ts` pins them.
 * The rules are pure functions over plain field descriptors, so tests run this real file
 * (`__test__/frame-preload-load.ts`).
 */

import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron';

/** Keep in sync with `FRAME_FORMS_CHANNEL` in `src/onepassword/peek-protocol.ts`. */
const FRAME_FORMS_CHANNEL = 'mlx:frame-forms';

/**
 * Keep in sync with `FRAME_FILL_CHANNEL`, `FRAME_FILLED_CHANNEL`, `FRAME_CLEAR_CHANNEL`, `FRAME_SUBMITTED_CHANNEL` and
 * `FRAME_FILL_ID_MAX` in `src/onepassword/peek-protocol.ts`.
 */
const FRAME_FILL_CHANNEL = 'mlx:frame-fill';
const FRAME_FILLED_CHANNEL = 'mlx:frame-filled';
const FRAME_CLEAR_CHANNEL = 'mlx:frame-clear';
const FRAME_SUBMITTED_CHANNEL = 'mlx:frame-submitted';
const FILL_ID_MAX = 64;

/**
 * Keep in sync with `FRAME_SUBMIT_CHANNEL`, `FRAME_ASK_USERNAME_CHANNEL`, `FRAME_USERNAME_CHANNEL` and
 * `PEEK_USERNAME_MAX` in `src/onepassword/peek-protocol.ts`, and `HELPER_SECRET_MAX` in `src/onepassword/protocol.ts`.
 */
const FRAME_SUBMIT_CHANNEL = 'mlx:frame-submit';
const FRAME_ASK_USERNAME_CHANNEL = 'mlx:frame-ask-username';
const FRAME_USERNAME_CHANNEL = 'mlx:frame-username';
const USERNAME_MAX = 256;
const SECRET_MAX = 4096;

/** Keep in sync with `FRAME_CODE_LENGTH_MIN` and `FRAME_CODE_LENGTH_MAX` in `src/onepassword/peek-protocol.ts`. */
const CODE_BOXES_MIN = 4;
const CODE_BOXES_MAX = 8;

/** Keep in sync with `FRAME_PASSKEY_CHANNEL` in `src/onepassword/peek-protocol.ts`. */
const FRAME_PASSKEY_CHANNEL = 'mlx:frame-passkey';

/** The `type` of the page message {@link watchPasskeys} posts; the literal inside it is pinned equal by a test. */
const PASSKEY_MESSAGE = 'mlx:passkey';

/** Keep in sync with `PASSKEY_REPORT_MS` in `src/main/peek-signin.ts`. */
const PASSKEY_REPORT_MS = 5_000;

/** Keep in sync with `TYPED_HOLD_MS` in `src/onepassword/peek-protocol.ts`: what the person typed counts this long. */
export const TYPED_KEEP_MS = 2 * 60_000;

/** A submit is the person's only this soon after their click on one of the form's submit buttons, or Enter in it. */
export const SUBMIT_ACT_MS = 5_000;

/** One `<input>` as the rules see it: never its value. */
export interface FieldInfo {
  /** `input.type`: lower case, `text` for an unknown type. */
  type: string;
  /**
   * It is `type=password`, or was when this frame read it before (a page's show-password toggle makes it `text`), or
   * Portato wrote a password or a one-time code into it, whatever the page made of it since.
   */
  secret: boolean;
  /** The attribute, lower case; empty when absent. */
  autocomplete: string;
  name: string;
  id: string;
  /** Its `<label>` texts and `aria-label`. */
  label: string;
  placeholder: string;
  /** `input.maxLength`: -1 when unset. */
  maxLength: number;
  visible: boolean;
  readOnly: boolean;
  disabled: boolean;
  /** The form that holds it (its form owner): one number per form of the scan, -1 for an input in no form. */
  form: number;
  /** Its form declares GET ({@link FormReads.declaresGet}): false for an input in no form. */
  getForm: boolean;
}

/** A copy of `FrameForms` in `src/onepassword/peek-protocol.ts`, pinned equal by type. */
export interface FrameForms {
  v: 1;
  login: boolean;
  code: boolean;
  signup: boolean;
  /** The sign-up form Make fills declares GET. */
  signupGet: boolean;
  codeLength: number | null;
}

/** Copies of `FilledPart`, `FrameFill` and `FrameFilled` in `src/onepassword/peek-protocol.ts`, pinned equal by type. */
export type FilledPart = 'username' | 'password' | 'one-time code';

export interface FrameFill {
  fillId: string;
  origin: string;
  target: 'login' | 'code' | 'new-password';
  username: string | null;
  password: string | null;
  code: string | null;
  until: number;
}

export type FrameFilled =
  | { fillId: string; filled: FilledPart[] }
  | { fillId: string; refused: 'origin' | 'no-field' | 'get-form' };

/** A copy of `FrameSubmitted` in `src/onepassword/peek-protocol.ts`, pinned equal by type. */
export type FrameSubmitted = Record<string, never>;

/** Copies of `FrameSubmit` and `FrameUsername` in `src/onepassword/peek-protocol.ts`, pinned equal by type. */
export interface FrameSubmit {
  kind: 'login' | 'signup';
  username: string | null;
  password: string;
}

export interface FrameUsername {
  fillId: string;
  username: string | null;
}

/** Copies of `PasskeyOp` and `FramePasskey` in `src/onepassword/peek-protocol.ts`, pinned equal by type. */
export type PasskeyOp = 'get' | 'create';

export type FramePasskey = { op: PasskeyOp; phase: 'start' } | { op: PasskeyOp; phase: 'end'; ok: boolean };

/** One field a fill writes, as an index into the frame's fields, and which part goes there. */
export interface PlannedField {
  index: number;
  part: FilledPart;
}

/** Words that make a field a code field. */
const CODE_WORDS: ReadonlySet<string> = new Set(['otp', 'code', '2fa', 'totp', 'verification']);

/** Before `code`, these words name another kind of code (`zip code`, `promo code`, `security code` of a card). */
const NOT_CODE_BEFORE: ReadonlySet<string> = new Set([
  'zip',
  'postal',
  'post',
  'promo',
  'promotion',
  'coupon',
  'discount',
  'gift',
  'voucher',
  'country',
  'area',
  'dial',
  'region',
  'referral',
  'invite',
  'invitation',
  'source',
  'qr',
  'bar',
  'security',
  'card',
]);

/** Input types a code may be typed into. */
const CODE_TYPES: ReadonlySet<string> = new Set(['text', 'tel', 'number', 'password']);

/** Input types a username may be typed into. */
const USERNAME_TYPES: ReadonlySet<string> = new Set(['text', 'email', 'tel']);

/** `autocomplete` tokens that say nothing about what the field is for. */
const NEUTRAL_AUTOCOMPLETE: ReadonlySet<string> = new Set(['on', 'off']);

/** Words that name a password field whatever its type: a password the person made visible is `text`. */
const PASSWORD_WORDS: ReadonlySet<string> = new Set(['password', 'passwd', 'pwd', 'pass', 'passphrase', 'passcode']);

function isUpper(ch: string): boolean {
  return ch >= 'A' && ch <= 'Z';
}

function isLower(ch: string): boolean {
  return ch >= 'a' && ch <= 'z';
}

function isDigit(ch: string): boolean {
  return ch >= '0' && ch <= '9';
}

/**
 * Lower-case words of a name, id or label: split at anything that is not an ASCII letter or digit, and at camel case
 * (`otpCode`, `TOTPCode`). A digit never splits, so `2FA` is one word.
 */
function wordsOf(text: string): string[] {
  const words: string[] = [];
  let word = '';
  for (let at = 0; at < text.length; at += 1) {
    const ch = text.charAt(at);
    if (!isUpper(ch) && !isLower(ch) && !isDigit(ch)) {
      if (word !== '') words.push(word.toLowerCase());
      word = '';
      continue;
    }
    const before = at > 0 ? text.charAt(at - 1) : '';
    const after = at + 1 < text.length ? text.charAt(at + 1) : '';
    const camel = isUpper(ch) && (isLower(before) || (isUpper(before) && isLower(after)));
    if (camel && word !== '') {
      words.push(word.toLowerCase());
      word = '';
    }
    word += ch;
  }
  if (word !== '') words.push(word.toLowerCase());
  return words;
}

/** The whitespace-separated tokens of an `autocomplete` value. */
function tokensOf(autocomplete: string): string[] {
  const tokens: string[] = [];
  let token = '';
  for (const ch of autocomplete) {
    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r' || ch === '\f') {
      if (token !== '') tokens.push(token);
      token = '';
    } else {
      token += ch;
    }
  }
  if (token !== '') tokens.push(token);
  return tokens;
}

function hasToken(field: FieldInfo, token: string): boolean {
  return tokensOf(field.autocomplete).includes(token);
}

function usable(field: FieldInfo): boolean {
  return field.visible && !field.disabled && !field.readOnly;
}

/** A field for a password, shown or not: its `autocomplete`, or a password word in its name, id, label or placeholder. */
function namesPassword(field: FieldInfo): boolean {
  if (hasToken(field, 'current-password') || hasToken(field, 'new-password')) return true;
  return [field.name, field.id, field.label, field.placeholder].some((text) =>
    wordsOf(text).some((word) => PASSWORD_WORDS.has(word)),
  );
}

function namesCode(text: string): boolean {
  const words = wordsOf(text);
  for (let at = 0; at < words.length; at += 1) {
    const word = words[at] as string;
    if (!CODE_WORDS.has(word)) continue;
    if (word === 'code' && at > 0 && NOT_CODE_BEFORE.has(words[at - 1] as string)) continue;
    return true;
  }
  return false;
}

/**
 * A single one-time code field: `autocomplete=one-time-code`, or, when `autocomplete` names nothing else, a code word
 * in its name, id, label or placeholder.
 */
function isCodeField(field: FieldInfo): boolean {
  if (!CODE_TYPES.has(field.type)) return false;
  if (hasToken(field, 'one-time-code')) return true;
  const tokens = tokensOf(field.autocomplete);
  if (tokens.some((token) => !NEUTRAL_AUTOCOMPLETE.has(token))) return false;
  return namesCode(field.name) || namesCode(field.id) || namesCode(field.label) || namesCode(field.placeholder);
}

function isCodeBox(field: FieldInfo): boolean {
  return usable(field) && CODE_TYPES.has(field.type) && field.maxLength === 1;
}

/**
 * The first run of split code boxes, as indexes into `fields`; empty when there is none. Fields that are not usable do
 * not break a run.
 */
function codeBoxes(fields: readonly FieldInfo[]): number[] {
  let run: number[] = [];
  for (let at = 0; at <= fields.length; at += 1) {
    const field = fields[at];
    if (field !== undefined && !usable(field)) continue;
    if (field !== undefined && isCodeBox(field)) {
      run.push(at);
      continue;
    }
    if (run.length >= CODE_BOXES_MIN && run.length <= CODE_BOXES_MAX) return run;
    run = [];
  }
  return [];
}

/** A password field a login fills: usable, not a code field, not a code box, not for a new password. */
function isLoginPassword(field: FieldInfo, boxes: readonly number[], at: number): boolean {
  return (
    usable(field) &&
    field.type === 'password' &&
    !boxes.includes(at) &&
    !isCodeField(field) &&
    !hasToken(field, 'new-password')
  );
}

/** A password field a sign-up form asks for a new password in. */
function isNewPassword(field: FieldInfo): boolean {
  return usable(field) && field.type === 'password' && hasToken(field, 'new-password');
}

/** The password a username goes with: the first one a login fills, or the first new password; -1 for none. */
function anchorPassword(fields: readonly FieldInfo[], boxes: readonly number[], anchor: 'login' | 'signup'): number {
  for (let at = 0; at < fields.length; at += 1) {
    const field = fields[at] as FieldInfo;
    if (anchor === 'login' ? isLoginPassword(field, boxes, at) : isNewPassword(field)) return at;
  }
  return -1;
}

export function classifyFields(fields: readonly FieldInfo[]): FrameForms {
  const boxes = codeBoxes(fields);
  let login = false;
  let signup = false;
  let code = boxes.length > 0;
  for (let at = 0; at < fields.length; at += 1) {
    const field = fields[at] as FieldInfo;
    if (!usable(field) || boxes.includes(at)) continue;
    if (isCodeField(field)) {
      code = true;
      continue;
    }
    if (field.type !== 'password') continue;
    if (hasToken(field, 'new-password')) signup = true;
    else login = true;
  }
  const made = anchorPassword(fields, boxes, 'signup');
  const signupGet = signup && made >= 0 && (fields[made] as FieldInfo).getForm;
  return { v: 1, login, code, signup, signupGet, codeLength: boxes.length > 0 ? boxes.length : null };
}

/**
 * The username field a login fills, as an index into `fields` (document order), or null. Only a usable `text`,
 * `email` or `tel` field before the first password a login fills (with `anchor` `signup`: the first new-password
 * field), in that password's form (or, for a password in no form, in no form), and never one for a password or a code
 * (a password the person made visible is `text`: its `secret` or a password word tells); `autocomplete=username` or
 * `email` first, else the last one before that password.
 */
export function pickUsernameField(fields: readonly FieldInfo[], anchor: 'login' | 'signup' = 'login'): number | null {
  const password = anchorPassword(fields, codeBoxes(fields), anchor);
  if (password < 0) return null;
  const form = (fields[password] as FieldInfo).form;
  let last: number | null = null;
  let preferred: number | null = null;
  for (let at = 0; at < password; at += 1) {
    const field = fields[at] as FieldInfo;
    if (field.form !== form) continue;
    if (!usable(field) || !USERNAME_TYPES.has(field.type) || field.maxLength === 1) continue;
    // `isCodeField` is false for an email field, so the token check stays.
    if (field.secret || hasToken(field, 'one-time-code') || isCodeField(field) || namesPassword(field)) continue;
    last = at;
    if (hasToken(field, 'username') || hasToken(field, 'email')) preferred = at;
  }
  return preferred ?? last;
}

/** What the frame sends on `FRAME_FORMS_CHANNEL`, and nothing else. */
export function formsReport(fields: readonly FieldInfo[]): FrameForms {
  const forms = classifyFields(fields);
  const { login, code, signup, signupGet, codeLength } = forms;
  return { v: 1, login, code, signup, signupGet, codeLength };
}

function isFillId(value: unknown): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= FILL_ID_MAX;
}

function isFilledText(value: unknown): value is string {
  return typeof value === 'string' && value !== '';
}

/**
 * MAIN's fill: exactly its seven keys; a login with a password (the username may be null), a code alone, or a new
 * password alone, and when MAIN stops waiting. Null for anything else.
 */
export function readFrameFill(value: unknown): FrameFill | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  const { fillId, origin, target, username, password, code, until } = record;
  if (Object.keys(record).length !== 7 || !isFillId(fillId) || !isFilledText(origin)) return null;
  if (typeof until !== 'number' || !Number.isSafeInteger(until) || until < 0) return null;
  if (target === 'login' && isFilledText(password) && code === null) {
    if (username !== null && typeof username !== 'string') return null;
    return { fillId, origin, target, username, password, code: null, until };
  }
  if (target === 'code' && isFilledText(code) && username === null && password === null) {
    return { fillId, origin, target, username: null, password: null, code, until };
  }
  if (target === 'new-password' && isFilledText(password) && username === null && code === null) {
    return { fillId, origin, target, username: null, password, code: null, until };
  }
  return null;
}

/** MAIN's clear: its fill id, or null. */
export function readFrameClear(value: unknown): string | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  return Object.keys(record).length === 1 && isFillId(record.fillId) ? record.fillId : null;
}

/** MAIN's username ask before Make: `{fillId}`, as a clear is; its fill id, or null. */
export function readFrameAsk(value: unknown): string | null {
  return readFrameClear(value);
}

/** The parts a fill carries; it never says what they hold. */
export function partsOf(fill: FrameFill): FilledPart[] {
  const parts: FilledPart[] = [];
  if (fill.username !== null) parts.push('username');
  if (fill.password !== null) parts.push('password');
  if (fill.code !== null) parts.push('one-time code');
  return parts;
}

/** The password a login fills: the first one {@link pickUsernameField} anchors on, else any usable non-code one. */
function loginPasswordField(fields: readonly FieldInfo[], boxes: readonly number[]): number | null {
  let fallback: number | null = null;
  for (let at = 0; at < fields.length; at += 1) {
    const field = fields[at] as FieldInfo;
    if (isLoginPassword(field, boxes, at)) return at;
    const other = usable(field) && field.type === 'password' && !boxes.includes(at) && !isCodeField(field);
    if (fallback === null && other) fallback = at;
  }
  return fallback;
}

/**
 * Which fields a fill writes, seeing no value: for a login, the username field {@link pickUsernameField} picks and the
 * password field; for a code, the first code field, else the run of split code boxes; for a new password, every
 * new-password field (a confirm box included) of the first one's form, and no username. Only usable fields (visible,
 * enabled, not read-only), and only the parts the fill carries. Empty when the frame has no field for it.
 */
export function planFill(
  fields: readonly FieldInfo[],
  target: FrameFill['target'],
  parts: readonly FilledPart[],
): PlannedField[] {
  const boxes = codeBoxes(fields);
  if (target === 'new-password') {
    const first = anchorPassword(fields, boxes, 'signup');
    if (!parts.includes('password') || first < 0) return [];
    const form = (fields[first] as FieldInfo).form;
    const plan: PlannedField[] = [];
    fields.forEach((field, index) => {
      if (field.form === form && isNewPassword(field)) plan.push({ index, part: 'password' });
    });
    return plan;
  }
  if (target === 'code') {
    if (!parts.includes('one-time code')) return [];
    for (let at = 0; at < fields.length; at += 1) {
      const field = fields[at] as FieldInfo;
      if (usable(field) && !boxes.includes(at) && isCodeField(field)) return [{ index: at, part: 'one-time code' }];
    }
    return boxes.map((index) => ({ index, part: 'one-time code' }));
  }
  const password = loginPasswordField(fields, boxes);
  if (password === null) return [];
  const plan: PlannedField[] = [];
  const username = parts.includes('username') ? pickUsernameField(fields) : null;
  if (username !== null) plan.push({ index: username, part: 'username' });
  if (parts.includes('password')) plan.push({ index: password, part: 'password' });
  return plan;
}

/**
 * The text each planned field gets: the whole username, password or code, or one character of the code per split box.
 * Null when the code does not have one character per box.
 */
export function fillTexts(
  plan: readonly PlannedField[],
  fill: FrameFill,
): Array<{ index: number; text: string }> | null {
  const texts: Array<{ index: number; text: string }> = [];
  const boxes = plan.filter((field) => field.part === 'one-time code');
  for (const field of plan) {
    if (field.part === 'username' && fill.username !== null) texts.push({ index: field.index, text: fill.username });
    if (field.part === 'password' && fill.password !== null) texts.push({ index: field.index, text: fill.password });
  }
  if (boxes.length === 0 || fill.code === null) return texts;
  if (boxes.length === 1) return [...texts, { index: (boxes[0] as PlannedField).index, text: fill.code }];
  const chars = Array.from(fill.code);
  if (chars.length !== boxes.length) return null;
  boxes.forEach((field, at) => texts.push({ index: field.index, text: chars[at] as string }));
  return texts;
}

/** What the frame sends on `FRAME_SUBMITTED_CHANNEL`, and nothing else: that a filled form was submitted. */
export function submittedReport(): FrameSubmitted {
  return {};
}

function isUsernameText(text: string): boolean {
  if (text === '' || text.length > USERNAME_MAX) return false;
  for (const ch of text) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) return false;
  }
  return true;
}

/** Every field that is, or was, `type=password`: the values a username must not equal. */
function passwordFields(fields: readonly FieldInfo[]): number[] {
  const found: number[] = [];
  fields.forEach((field, at) => {
    if (field.type === 'password' || field.secret) found.push(at);
  });
  return found;
}

/** The fields of a submitted form whose values {@link submitReport} reads: its password fields and its username. */
export function submitFields(fields: readonly FieldInfo[], kind: FrameSubmit['kind']): number[] {
  const wanted = passwordFields(fields);
  const username = pickUsernameField(fields, kind);
  if (username !== null && !wanted.includes(username)) wanted.push(username);
  return wanted;
}

/**
 * What the person last typed into the field {@link submitReport} reads a submit's password from, since Portato last
 * wrote it (`typed[i]`, null when they typed nothing there); null when there is none. Typing into another field of the
 * form does not count, and neither does a value the page's script set.
 */
export function typedPassword(
  fields: readonly FieldInfo[],
  typed: readonly (string | null)[],
  kind: FrameSubmit['kind'],
): string | null {
  const at = anchorPassword(fields, codeBoxes(fields), kind);
  return at < 0 ? null : (typed[at] ?? null);
}

/**
 * What the frame sends on `FRAME_SUBMIT_CHANNEL` for a submitted form (`fields` and `values` of that form alone), and
 * nothing else; null when it holds no password. The password is the first one a login fills (`signup`: the first new
 * password). The username is the value of {@link pickUsernameField}, null when it is empty, too long, or equal to any
 * password field's value (a confirm box or a PIN form has none).
 */
export function submitReport(
  fields: readonly FieldInfo[],
  values: readonly string[],
  kind: FrameSubmit['kind'],
): FrameSubmit | null {
  const at = anchorPassword(fields, codeBoxes(fields), kind);
  const password = at < 0 ? '' : (values[at] ?? '');
  if (password === '' || password.length > SECRET_MAX) return null;
  const named = pickUsernameField(fields, kind);
  const text = named === null ? '' : (values[named] ?? '');
  const clash = passwordFields(fields).some((one) => values[one] === text);
  return { kind, username: isUsernameText(text) && !clash ? text : null, password };
}

/**
 * What the frame sends on `FRAME_USERNAME_CHANNEL` (`fields` and `values` of the whole frame, read for
 * {@link submitFields} with `signup`): the text of its sign-up form's username field, null when it is empty, too long,
 * or equal to any password field's value.
 */
export function usernameAnswer(fillId: string, fields: readonly FieldInfo[], values: readonly string[]): FrameUsername {
  const at = pickUsernameField(fields, 'signup');
  const text = at === null ? '' : (values[at] ?? '');
  const clash = passwordFields(fields).some((one) => values[one] === text);
  return { fillId, username: isUsernameText(text) && !clash ? text : null };
}

const PART_ORDER: readonly FilledPart[] = ['username', 'password', 'one-time code'];

/** What the frame sends on `FRAME_FILLED_CHANNEL`, and nothing else: the parts it wrote, or why it wrote none. */
export function fillAnswer(
  fillId: string,
  result: readonly PlannedField[] | 'origin' | 'no-field' | 'get-form',
): FrameFilled {
  if (typeof result === 'string') return { fillId, refused: result };
  return { fillId, filled: PART_ORDER.filter((part) => result.some((field) => field.part === part)) };
}

/**
 * Runs in the page's own world (`contextBridge.executeInMainWorld`), which serializes it: it may use only its argument
 * and the page's globals, nothing of this file. It wraps `get` and `create` of `CredentialsContainer` so that a call
 * whose options hold `publicKey`, and do not ask for conditional mediation (a quiet autofill offer, not a request),
 * posts `{type: 'mlx:passkey', op, phase: 'start'}` to the page's own window, then `{..., phase: 'end', ok}` when its
 * promise settles. It passes the call on as made and returns what it returns. On Windows (`platform` `win32`),
 * `PublicKeyCredential.isConditionalMediationAvailable()` resolves false and `getClientCapabilities()` says
 * `conditionalGet: false`.
 */
export function watchPasskeys(platform: string): void {
  const page = window;
  const post = Reflect.get(page, 'postMessage') as (...args: unknown[]) => unknown;
  const then = Reflect.get(Promise.prototype, 'then') as (...args: unknown[]) => unknown;
  const send = (op: string, phase: string, ok?: boolean): void => {
    const message = ok === undefined ? { type: 'mlx:passkey', op, phase } : { type: 'mlx:passkey', op, phase, ok };
    Reflect.apply(post, page, [message, '/']);
  };
  const replace = (target: object, name: string, method: unknown): void => {
    const kept = Object.getOwnPropertyDescriptor(target, name);
    Object.defineProperty(target, name, {
      writable: true,
      enumerable: true,
      configurable: true,
      ...kept,
      value: method,
    });
  };
  const credentials: unknown = page.navigator?.credentials;
  const container: unknown =
    typeof credentials === 'object' && credentials !== null ? Object.getPrototypeOf(credentials) : null;
  for (const op of ['get', 'create']) {
    const original: unknown = typeof container === 'object' && container !== null ? Reflect.get(container, op) : null;
    if (typeof original !== 'function') continue;
    const wrapped = {
      [op](this: unknown, ...args: unknown[]): unknown {
        const options: unknown = args[0];
        const asked = typeof options === 'object' && options !== null;
        const key: unknown = asked ? Reflect.get(options, 'publicKey') : undefined;
        if (key === undefined || key === null || (asked && Reflect.get(options, 'mediation') === 'conditional')) {
          return Reflect.apply(original, this, args);
        }
        send(op, 'start');
        let result: unknown;
        try {
          result = Reflect.apply(original, this, args);
        } catch (error) {
          send(op, 'end', false);
          throw error;
        }
        try {
          Reflect.apply(then, result, [() => send(op, 'end', true), () => send(op, 'end', false)]);
        } catch {
          send(op, 'end', false);
        }
        return result;
      },
    }[op];
    replace(container as object, op, wrapped);
  }
  const credential: unknown = Reflect.get(page, 'PublicKeyCredential');
  if (platform !== 'win32' || typeof credential !== 'function') return;
  const resolve = Promise.resolve.bind(Promise);
  const capabilities: unknown = Reflect.get(credential, 'getClientCapabilities');
  function isConditionalMediationAvailable(): Promise<boolean> {
    return resolve(false);
  }
  function getClientCapabilities(this: unknown, ...args: unknown[]): unknown {
    const found: unknown = Reflect.apply(capabilities as (...args: unknown[]) => unknown, this, args);
    return Reflect.apply(then, found, [(record: object) => ({ ...record, conditionalGet: false })]);
  }
  replace(credential, 'isConditionalMediationAvailable', isConditionalMediationAvailable);
  if (typeof capabilities === 'function') replace(credential, 'getClientCapabilities', getClientCapabilities);
}

/**
 * A passkey message {@link watchPasskeys} posted, read in this world: only from this frame's own window (`self`) and
 * origin, so another frame (an ad, an embed) cannot speak for this page; exactly its keys. What MAIN gets, or null.
 */
export function acceptPasskeyMessage(
  event: { source: unknown; origin: string; data: unknown },
  self: unknown,
  ownOrigin: string,
): FramePasskey | null {
  if (event.source !== self || event.origin !== ownOrigin) return null;
  const { data } = event;
  if (typeof data !== 'object' || data === null || Array.isArray(data)) return null;
  const record = data as Record<string, unknown>;
  const { type, op, phase, ok } = record;
  const keys = Object.keys(record).length;
  if (type !== PASSKEY_MESSAGE || (op !== 'get' && op !== 'create')) return null;
  if (phase === 'start') return keys === 3 ? { op, phase } : null;
  if (phase === 'end' && keys === 4 && typeof ok === 'boolean') return { op, phase, ok };
  return null;
}

/**
 * Which of this frame's passkey reports go to MAIN, by the clock `now` (ms): the page can post them itself, so a start
 * at most once per {@link PASSKEY_REPORT_MS}, and an end only once every call of its kind has settled since a start
 * was told. A call made while another waits (which the browser refuses at once) does not end the one MAIN shows.
 */
export function passkeyGate(now: () => number): (report: FramePasskey) => boolean {
  const open: Record<PasskeyOp, number> = { get: 0, create: 0 };
  const told: Record<PasskeyOp, boolean> = { get: false, create: false };
  let toldAt: number | null = null;
  return (report) => {
    const { op } = report;
    if (report.phase === 'start') {
      open[op] += 1;
      const at = now();
      if (toldAt !== null && at - toldAt < PASSKEY_REPORT_MS) return false;
      toldAt = at;
      told[op] = true;
      return true;
    }
    if (open[op] === 0) return false;
    open[op] -= 1;
    if (open[op] > 0 || !told[op]) return false;
    told[op] = false;
    return true;
  };
}

/** Text a rule reads is cut to this many characters. */
const TEXT_MAX = 256;

/** A page change is scanned once, this long after the first mutation since the last scan. */
const SCAN_DELAY_MS = 300;

function clip(text: string | null | undefined): string {
  return (text ?? '').slice(0, TEXT_MAX);
}

function labelOf(input: HTMLInputElement): string {
  const parts: string[] = [];
  const aria = input.getAttribute('aria-label');
  if (aria !== null) parts.push(aria);
  // Null for a hidden input.
  const labels = input.labels as NodeListOf<HTMLLabelElement> | null;
  for (let at = 0; labels !== null && at < labels.length; at += 1) parts.push(labels[at]?.textContent ?? '');
  return clip(parts.join(' '));
}

function shown(input: HTMLInputElement): boolean {
  if (input.type === 'hidden') return false;
  const box = input.getBoundingClientRect();
  if (box.width <= 0 || box.height <= 0) return false;
  return input.checkVisibility({ opacityProperty: true, visibilityProperty: true });
}

/** Every input this frame read, or saw the person type in, while it was `type=password`. */
const wasPassword = new WeakSet<HTMLInputElement>();

/** Every input a fill wrote, or was about to write, a password or a one-time code into. */
const filledSecret = new WeakSet<HTMLInputElement>();

function fieldOf(input: HTMLInputElement, form: number, getForm: boolean): FieldInfo {
  if (input.type === 'password') wasPassword.add(input);
  return {
    type: input.type,
    secret: wasPassword.has(input) || filledSecret.has(input),
    autocomplete: clip(input.getAttribute('autocomplete')).toLowerCase(),
    name: clip(input.name),
    id: clip(input.id),
    label: labelOf(input),
    placeholder: clip(input.placeholder),
    maxLength: input.maxLength,
    visible: shown(input),
    readOnly: input.readOnly,
    disabled: input.matches(':disabled'),
    form,
    getForm,
  };
}

/** The fields of `inputs`, each form numbered by its first input. */
function fieldsOf(inputs: readonly HTMLInputElement[], reads: FormReads): FieldInfo[] {
  const forms: HTMLFormElement[] = [];
  const gets: boolean[] = [];
  return inputs.map((input) => {
    const owner = input.form;
    if (owner === null) return fieldOf(input, -1, false);
    let known = forms.indexOf(owner);
    if (known < 0) {
      known = forms.push(owner) - 1;
      gets.push(reads.declaresGet(owner));
    }
    return fieldOf(input, known, gets[known] as boolean);
  });
}

function inputsOf(doc: Document): HTMLInputElement[] {
  return Array.from(doc.querySelectorAll('input'));
}

function reportKey(forms: FrameForms): string {
  const flags = [forms.login, forms.code, forms.signup, forms.signupGet].map((flag) => (flag ? 1 : 0)).join('');
  return `${flags}:${forms.codeLength ?? ''}`;
}

/**
 * The first report of a document is always sent, so a frame that MAIN still knows from its last document is
 * corrected; after that, only a changed report. A page restored from the back-forward cache sends again: MAIN dropped
 * its forms when that navigation committed.
 */
function watch(doc: Document, win: Window, reads: FormReads): void {
  let lastSent: string | null = null;
  let scan: ReturnType<typeof setTimeout> | null = null;
  const report = (always: boolean): void => {
    const forms = formsReport(fieldsOf(inputsOf(doc), reads));
    const key = reportKey(forms);
    if (!always && key === lastSent) return;
    lastSent = key;
    ipcRenderer.send(FRAME_FORMS_CHANNEL, forms);
  };
  const scanSoon = (): void => {
    if (scan !== null) return;
    scan = setTimeout(() => {
      scan = null;
      report(false);
    }, SCAN_DELAY_MS);
  };
  const start = (): void => {
    report(true);
    new MutationObserver(scanSoon).observe(doc, {
      subtree: true,
      childList: true,
      attributes: true,
      attributeFilter: [
        'type',
        'autocomplete',
        'maxlength',
        'hidden',
        'disabled',
        'readonly',
        'style',
        'class',
        'method',
        'formmethod',
      ],
    });
  };
  win.addEventListener('pageshow', (event: PageTransitionEvent) => report(event.persisted));
  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', start, { once: true });
  else start();
}

/** The text, then `input` and `change`, as typing does. The page's handlers for both run inside this call. */
function put(input: HTMLInputElement, text: string): void {
  input.value = text;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new Event('change', { bubbles: true }));
}

/** The values of the `wanted` inputs, the only ones read; every other input reads as empty. */
function valuesOf(inputs: readonly HTMLInputElement[], wanted: readonly number[]): string[] {
  return inputs.map((input, at) => (wanted.includes(at) ? input.value : ''));
}

/** What the person last typed into a field that is or was a password, and when (epoch ms). */
interface Typed {
  text: string;
  at: number;
}

/**
 * The submit report of one form's inputs; null, with no value read, unless the person typed the password it would
 * carry within {@link TYPED_KEEP_MS} of `now`, and null when its field no longer holds what they typed: the page's
 * script changed it since. `typed` holds what the person last typed into each field that is or was a password, since
 * Portato last wrote it and since the last report.
 */
function typedReport(
  inputs: readonly HTMLInputElement[],
  typed: WeakMap<HTMLInputElement, Typed>,
  now: number,
  reads: FormReads,
): FrameSubmit | null {
  const fields = fieldsOf(inputs, reads);
  const kind: FrameSubmit['kind'] = classifyFields(fields).signup ? 'signup' : 'login';
  const mine = typedPassword(
    fields,
    inputs.map((input) => {
      const mark = typed.get(input);
      return mark !== undefined && now - mark.at < TYPED_KEEP_MS ? mark.text : null;
    }),
    kind,
  );
  if (mine === null) return null;
  const values = valuesOf(inputs, submitFields(fields, kind));
  const report = submitReport(fields, values, kind);
  return report?.password === mine ? report : null;
}

/** The form a click on `target` submits: that of the submit button it is, or is inside; null for any other click. */
function submitsForm(target: EventTarget | null): HTMLFormElement | null {
  const element = target as Element | null;
  if (element === null || typeof element.closest !== 'function') return null;
  const control = element.closest('button, input');
  return control !== null && isSubmitter(control) ? control.form : null;
}

/** A submit button: a `<button>` of type submit, or an `<input>` of type submit or image. */
function isSubmitter(element: Element): element is HTMLButtonElement | HTMLInputElement {
  const { type } = element as HTMLButtonElement | HTMLInputElement;
  if (element.localName === 'button') return type === 'submit';
  return element.localName === 'input' && (type === 'submit' || type === 'image');
}

/** A `method` or `formmethod` attribute that says `get`, whatever its case and the spaces around it. */
function saysGet(value: string | null): boolean {
  return value !== null && value.trim().toLowerCase() === 'get';
}

/**
 * What the GET checks read of a `<form>`. A form puts a control's name ahead of its own properties, in this world too:
 * with an `<input name="method">` in it, `form.method` is that input. So a form is read only through
 * `HTMLFormElement.prototype` and `Element.prototype`, as they are when the preload starts, before any page script.
 */
interface FormReads {
  /**
   * `form` declares GET, which would put what its fields hold in the page address: its `method` attribute, or the
   * `formmethod` of one of its submit buttons (an image button too, which `form.elements` leaves out), says `get`. A
   * form with no `method`, or one the browser does not know, declares nothing, though it submits with GET: the submit
   * guard in `listen` stops that submit when the page's own handlers let it go.
   */
  declaresGet(form: HTMLFormElement): boolean;
  /**
   * A submit of `form` by `submitter` (null for none) goes with GET: the submitter's `formmethod` when it has one, else
   * the form's method, which is GET for a form with no method or one the browser does not know.
   */
  submitsGet(form: HTMLFormElement, submitter: HTMLElement | null): boolean;
}

/** {@link FormReads} for the forms of `doc`. Without those getters it throws, and the preload fills nothing. */
function formReads(doc: Document): FormReads {
  const method: unknown = Reflect.get(
    Object.getOwnPropertyDescriptor(HTMLFormElement.prototype, 'method') ?? {},
    'get',
  );
  const getAttribute: unknown = Reflect.get(Element.prototype, 'getAttribute');
  if (typeof method !== 'function' || typeof getAttribute !== 'function') throw new Error('no form getters');
  return {
    declaresGet(form) {
      const declared: unknown = Reflect.apply(getAttribute, form, ['method']);
      if (typeof declared === 'string' && saysGet(declared)) return true;
      const controls = Array.from(doc.querySelectorAll('button, input'));
      return controls.some(
        (control) => isSubmitter(control) && control.form === form && saysGet(control.getAttribute('formmethod')),
      );
    },
    submitsGet(form, submitter) {
      const own = submitter !== null && isSubmitter(submitter) ? submitter.formMethod : '';
      const used: unknown = own === '' ? Reflect.apply(method, form, []) : own;
      return used === 'get';
    },
  };
}

/** The form an Enter in `target` submits: that of the `<input>` it is in; null for any other element. */
function enterForm(target: EventTarget | null): HTMLFormElement | null {
  const input = target as HTMLInputElement | null;
  return input !== null && input.localName === 'input' ? input.form : null;
}

/** A trusted submit of a form holding a field this frame wrote, until the frame has decided whether it may go. */
interface HeldSubmit {
  event: SubmitEvent;
  form: HTMLFormElement;
  decided: boolean;
  /** The submission's own `formdata` came. */
  data: boolean;
  /** Sends what the submit tells MAIN. */
  reports: () => void;
}

/**
 * Fills on MAIN's word only, never on its own: on `FRAME_FILL_CHANNEL`, while `location.origin` is the fill's origin
 * and before its `until` (MAIN's clock and this one are the machine's). Both hold at each value it writes: a field is
 * clicked and focused as a person would, and the page's handlers for those and for the earlier fields' events run
 * inside this handler, for as long as they take. Once either fails, it writes no more, empties the fields it wrote,
 * and answers nothing. Otherwise it answers on `FRAME_FILLED_CHANNEL` and keeps only the fields it wrote, weakly, so
 * Clear can empty them and a submit of their form can be told apart; the fill and its texts are let go when the
 * handler returns.
 */
function listen(doc: Document, win: Window, reads: FormReads): void {
  let last: { fillId: string; inputs: Array<WeakRef<HTMLInputElement>> } | null = null;
  const typed = new WeakMap<HTMLInputElement, Typed>();
  /** Every input a fill wrote, until this frame empties it. */
  const wrote = new WeakSet<HTMLInputElement>();
  // Only the person's own typing is trusted; the page's scripts and Portato's writes are not. Only a field that is or
  // was a password can carry a submit's password, so only its text is kept.
  doc.addEventListener(
    'input',
    (event: Event) => {
      if (!event.isTrusted) return;
      const input = event.target as HTMLInputElement;
      if (input.type === 'password') wasPassword.add(input);
      if (wasPassword.has(input)) typed.set(input, { text: input.value, at: Date.now() });
    },
    { capture: true },
  );
  // The person's last act that submits a form: a click on one of its submit buttons, or Enter in one of its inputs. A
  // page's script can submit a form itself, and that submit event is trusted too.
  let act: { form: HTMLFormElement; at: number } | null = null;
  const acted = (form: HTMLFormElement | null): void => {
    if (form !== null) act = { form, at: Date.now() };
  };
  doc.addEventListener(
    'click',
    (event: Event) => {
      if (event.isTrusted) acted(submitsForm(event.target));
    },
    { capture: true },
  );
  doc.addEventListener(
    'keydown',
    (event: KeyboardEvent) => {
      if (event.isTrusted && event.key === 'Enter') acted(enterForm(event.target));
    },
    { capture: true },
  );
  /** The fields this frame wrote that `form` holds now: what a submit of it would carry. */
  const writtenIn = (form: HTMLFormElement): HTMLInputElement[] =>
    inputsOf(doc).filter((input) => input.form === form && wrote.has(input));
  /**
   * What a submit of `form` tells MAIN, read now and sent when called: that a form holding the last fill's fields went,
   * and what the person typed. Only the person's own submit offers a save: what they typed is told once, so a page
   * that submits again, by itself, starts no second hold in MAIN.
   */
  const reportsOf = (event: SubmitEvent, form: HTMLFormElement): (() => void) => {
    const filled = last !== null && last.inputs.some((ref) => ref.deref()?.form === form);
    const now = Date.now();
    const person = event.isTrusted && act !== null && act.form === form && now - act.at <= SUBMIT_ACT_MS;
    const inputs = person ? inputsOf(doc).filter((input) => input.form === form) : [];
    const report = person ? typedReport(inputs, typed, now, reads) : null;
    return () => {
      if (filled) ipcRenderer.send(FRAME_SUBMITTED_CHANNEL, submittedReport());
      if (report === null) return;
      for (const input of inputs) typed.delete(input);
      ipcRenderer.send(FRAME_SUBMIT_CHANNEL, report);
    };
  };
  const open: HeldSubmit[] = [];
  /**
   * Once the page's own submit handlers ran: a submit they did not cancel that goes with GET carries no field this
   * frame wrote and tells MAIN nothing. In the dispatch it is cancelled; from the submission's `formdata` on it can no
   * longer be, so those fields' entries go out empty. Either way the fields are emptied.
   */
  const decide = (held: HeldSubmit, data: FormData | null): void => {
    const first = !held.decided;
    held.decided = true;
    const { event, form } = held;
    const mine = writtenIn(form);
    if (event.defaultPrevented || mine.length === 0 || !reads.submitsGet(form, event.submitter)) {
      if (first) held.reports();
      return;
    }
    if (data === null) event.preventDefault();
    else for (const input of mine) if (data.has(input.name)) data.set(input.name, '');
    empty(mine);
  };
  const guard = (event: Event): void => {
    const held = open.find((one) => one.event === event);
    if (held !== undefined && !held.decided) decide(held, null);
  };
  // Added before any page script, at the start of the path: the first submit listener of every dispatch.
  win.addEventListener(
    'submit',
    (event: SubmitEvent) => {
      const form = event.target as HTMLFormElement | null;
      if (form === null) return;
      const reports = reportsOf(event, form);
      // A page's own `dispatchEvent` submits nothing, and a form without a field Portato wrote has none to keep out.
      if (!event.isTrusted || writtenIn(form).length === 0) {
        reports();
        return;
      }
      const held: HeldSubmit = { event, form, decided: false, data: false, reports };
      open.push(held);
      // Moved to the end of the window's list: the last listener this dispatch calls, after every page handler but one
      // the page adds to the window during the dispatch, which the `formdata` check below covers.
      win.removeEventListener('submit', guard);
      win.addEventListener('submit', guard);
      // A page handler that stopped the event kept the guard from running: the submission's `formdata` decides, or,
      // when there is none (the page cancelled it), the next task.
      setTimeout(() => {
        open.splice(open.indexOf(held), 1);
        if (!held.decided) decide(held, null);
      }, 0);
    },
    { capture: true },
  );
  // The submission's own `formdata` is the first one of the form after its submit's dispatch ended uncancelled; the
  // browser has read its method by then. One inside the dispatch, or after a cancel, is the page's `new FormData`.
  win.addEventListener(
    'formdata',
    (event: FormDataEvent) => {
      const held = open.find(
        (one) =>
          one.form === event.target && !one.data && one.event.eventPhase === Event.NONE && !one.event.defaultPrevented,
      );
      if (held === undefined) return;
      held.data = true;
      decide(held, event.formData);
    },
    { capture: true },
  );
  /** Empties fields this frame wrote; what they held then is no typing of the person's. */
  const empty = (inputs: readonly HTMLInputElement[]): void => {
    for (const input of inputs) {
      typed.delete(input);
      wrote.delete(input);
      put(input, '');
    }
  };
  ipcRenderer.on(FRAME_FILL_CHANNEL, (_event: IpcRendererEvent, raw: unknown) => {
    const fill = readFrameFill(raw);
    // From `until` on, MAIN has stopped waiting and told the person the fill did not land: no write, no answer.
    if (fill === null || Date.now() >= fill.until) return;
    let answer: FrameFilled;
    if (fill.origin !== win.location.origin) {
      answer = fillAnswer(fill.fillId, 'origin');
    } else {
      const inputs = inputsOf(doc);
      const fields = fieldsOf(inputs, reads);
      const plan = planFill(fields, fill.target, partsOf(fill));
      const texts = plan.length === 0 ? null : fillTexts(plan, fill);
      if (texts === null || texts.length === 0) {
        answer = fillAnswer(fill.fillId, 'no-field');
      } else if (plan.some(({ index }) => (fields[index] as FieldInfo).getForm)) {
        answer = fillAnswer(fill.fillId, 'get-form');
      } else {
        // Before any page handler runs: a field that gets a password or a code is never read as a username after.
        for (const { index, part } of plan)
          if (part !== 'username') filledSecret.add(inputs[index] as HTMLInputElement);
        const written: HTMLInputElement[] = [];
        for (const { index, text } of texts) {
          const input = inputs[index] as HTMLInputElement;
          input.click();
          input.focus();
          if (Date.now() >= fill.until || win.location.origin !== fill.origin) {
            empty(written);
            return;
          }
          wrote.add(input);
          put(input, text);
          typed.delete(input);
          written.push(input);
        }
        last = { fillId: fill.fillId, inputs: written.map((input) => new WeakRef(input)) };
        answer = fillAnswer(fill.fillId, plan);
      }
    }
    ipcRenderer.send(FRAME_FILLED_CHANNEL, answer);
  });
  ipcRenderer.on(FRAME_CLEAR_CHANNEL, (_event: IpcRendererEvent, raw: unknown) => {
    const fillId = readFrameClear(raw);
    if (fillId === null || last === null || last.fillId !== fillId) return;
    empty(last.inputs.map((ref) => ref.deref()).filter((input) => input !== undefined));
    last = null;
  });
  ipcRenderer.on(FRAME_ASK_USERNAME_CHANNEL, (_event: IpcRendererEvent, raw: unknown) => {
    const fillId = readFrameAsk(raw);
    if (fillId === null) return;
    const inputs = inputsOf(doc);
    const fields = fieldsOf(inputs, reads);
    const values = valuesOf(inputs, submitFields(fields, 'signup'));
    ipcRenderer.send(FRAME_USERNAME_CHANNEL, usernameAnswer(fillId, fields, values));
  });
}

/** Wraps the page's passkey calls in its own world, and tells MAIN what the wrapper posts, as far as the gate lets. */
function passkeys(win: Window): void {
  const gate = passkeyGate(() => performance.now());
  win.addEventListener('message', (event: MessageEvent) => {
    const report = acceptPasskeyMessage(event, win, win.location.origin);
    if (report !== null && gate(report)) ipcRenderer.send(FRAME_PASSKEY_CHANNEL, report);
  });
  contextBridge.executeInMainWorld({ func: watchPasskeys, args: [process.platform] });
}

if (typeof document !== 'undefined' && typeof window !== 'undefined') {
  const reads = formReads(document);
  watch(document, window, reads);
  listen(document, window, reads);
  passkeys(window);
}
