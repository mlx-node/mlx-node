/**
 * The frame preload's rules, run from the real `src/preload/frame.cts` (see `frame-preload-load.ts`), and the source
 * rules a sandboxed preload must keep. Its reports and fill answers go through MAIN's real readers after a
 * `structuredClone`, as IPC carries them. Its fill and clear handlers run once over a few plain objects that play the
 * page's inputs, as do the typed-password submit report and the username answer before Make. The passkey watch runs
 * rebuilt from its own source in a fake page world, as `contextBridge.executeInMainWorld` runs it.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { afterEach, beforeEach, describe, expect, expectTypeOf, it, vi } from 'vite-plus/test';

import { PASSKEY_REPORT_MS } from '../src/main/peek-signin.js';
import {
  FIELD_PX_MAX,
  type FieldRect,
  type FieldRole,
  type FieldViewport,
  type FilledPart,
  FRAME_ASK_USERNAME_CHANNEL,
  FRAME_CLEAR_CHANNEL,
  FRAME_CODE_LENGTH_MAX,
  FRAME_CODE_LENGTH_MIN,
  FRAME_FIELD_CHANNEL,
  FRAME_FILL_CHANNEL,
  FRAME_FILL_ID_MAX,
  FRAME_FILLED_CHANNEL,
  FRAME_FORMS_CHANNEL,
  FRAME_PASSKEY_CHANNEL,
  FRAME_SUBMIT_CHANNEL,
  FRAME_SUBMITTED_CHANNEL,
  FRAME_USERNAME_CHANNEL,
  type FrameField,
  type FrameFill,
  type FrameFilled,
  type FrameForms,
  type FramePasskey,
  type PasskeyOp,
  type FrameSubmit,
  type FrameSubmitted,
  type FrameUsername,
  PEEK_USERNAME_MAX,
  readFrameField,
  readFrameFilled,
  readFrameForms,
  readFramePasskey,
  readFrameSubmit,
  readFrameSubmitted,
  readFrameUsername,
  TYPED_HOLD_MS,
} from '../src/onepassword/peek-protocol.js';
import { HELPER_SECRET_MAX } from '../src/onepassword/protocol.js';
import type {
  ClipAncestor,
  FieldClip,
  FieldInfo,
  FieldRect as FieldRectCopy,
  FieldRole as FieldRoleCopy,
  FieldViewport as FieldViewportCopy,
  FilledPart as FilledPartCopy,
  FrameField as FrameFieldCopy,
  FrameFill as FrameFillCopy,
  FrameFilled as FrameFilledCopy,
  FrameForms as FrameCopy,
  FramePasskey as FramePasskeyCopy,
  FrameSubmit as FrameSubmitCopy,
  FrameSubmitted as FrameSubmittedCopy,
  FrameUsername as FrameUsernameCopy,
  PasskeyOp as PasskeyOpCopy,
  PlannedField,
} from '../src/preload/frame.cjs';
import {
  dispatch,
  fakeButton,
  fakeElectron,
  type FakeEvent,
  fakeEvent,
  fakeForm,
  type FakeForm,
  FakeFormData,
  fakeInput,
  type FakeNavigation,
  FakeTarget,
  type FramePreload,
  loadFramePreload,
  loadPreload,
  nameControl,
  passkeyWorld,
  runInMainWorld,
  submitForm,
} from './frame-preload-load.js';

const frame = loadFramePreload();
const { LOOK_IDLE_MS, SUBMIT_ACT_MS } = frame;
const source = readFileSync(fileURLToPath(new URL('../src/preload/frame.cts', import.meta.url)), 'utf8');

function field(over: Partial<FieldInfo> = {}): FieldInfo {
  return {
    type: 'text',
    secret: over.type === 'password',
    autocomplete: '',
    name: '',
    id: '',
    label: '',
    placeholder: '',
    maxLength: -1,
    visible: true,
    readOnly: false,
    disabled: false,
    form: 0,
    getForm: false,
    ...over,
  };
}

const email = (over: Partial<FieldInfo> = {}): FieldInfo => field({ type: 'email', name: 'email', ...over });
const password = (over: Partial<FieldInfo> = {}): FieldInfo => field({ type: 'password', name: 'password', ...over });
const newPassword = (over: Partial<FieldInfo> = {}): FieldInfo => password({ autocomplete: 'new-password', ...over });
const box = (over: Partial<FieldInfo> = {}): FieldInfo => field({ type: 'tel', maxLength: 1, ...over });
const boxes = (count: number): FieldInfo[] => Array.from({ length: count }, (_, at) => box({ id: `digit-${at}` }));

const NONE: FrameForms = { v: 1, login: false, code: false, signup: false, signupGet: false, codeLength: null };
const forms = (over: Partial<FrameForms>): FrameForms => ({ ...NONE, ...over });

const CLASSIFY: Array<[string, FieldInfo[], FrameForms]> = [
  ['a login form', [email(), password()], forms({ login: true })],
  [
    'a login form with autocomplete=current-password',
    [password({ autocomplete: 'current-password' })],
    forms({ login: true }),
  ],
  ['a sign-up form', [email(), password({ autocomplete: 'new-password' })], forms({ signup: true })],
  [
    'a change-password form',
    [password({ autocomplete: 'current-password' }), password({ autocomplete: 'section-a new-password' })],
    forms({ login: true, signup: true }),
  ],
  ['a confirm-password form', [password(), password({ name: 'confirm' })], forms({ login: true })],
  ['a code by autocomplete', [field({ autocomplete: 'one-time-code' })], forms({ code: true })],
  [
    'a code by autocomplete on a number field',
    [field({ type: 'number', autocomplete: 'one-time-code' })],
    forms({ code: true }),
  ],
  ['a code by name', [field({ name: 'otp' })], forms({ code: true })],
  ['a code by camel-case id', [field({ id: 'totpCode' })], forms({ code: true })],
  ['a code by an upper-case run', [field({ id: 'TOTPInput' })], forms({ code: true })],
  ['a code by label', [field({ label: 'Verification code' })], forms({ code: true })],
  ['a code by placeholder', [field({ placeholder: 'Enter your 2FA code' })], forms({ code: true })],
  ['a masked code field', [field({ type: 'password', name: 'otp' })], forms({ code: true })],
  [
    'a login and a code on one page',
    [email(), password(), field({ name: 'code' })],
    forms({ login: true, code: true }),
  ],
  ['split boxes of 6', boxes(6), forms({ code: true, codeLength: 6 })],
  ['split boxes of 4', boxes(4), forms({ code: true, codeLength: 4 })],
  ['split boxes of 8', boxes(8), forms({ code: true, codeLength: 8 })],
  ['split boxes of 3', boxes(3), NONE],
  ['split boxes of 9', boxes(9), NONE],
  [
    'split masked boxes of 6 (a PIN)',
    boxes(6).map((one) => ({ ...one, type: 'password' })),
    forms({ code: true, codeLength: 6 }),
  ],
  [
    'split boxes with a hidden input among them',
    [...boxes(3), field({ type: 'hidden', visible: false }), ...boxes(3)],
    forms({ code: true, codeLength: 6 }),
  ],
  ['a readonly password', [email(), password({ readOnly: true })], NONE],
  ['a disabled password', [email(), password({ disabled: true })], NONE],
  ['a hidden password', [email(), password({ visible: false })], NONE],
  ['a hidden code field', [field({ name: 'otp', visible: false })], NONE],
  ['a readonly code field', [field({ autocomplete: 'one-time-code', readOnly: true })], NONE],
  ['a search form', [field({ type: 'search', name: 'q' })], NONE],
  ['no fields', [], NONE],
  ['a zip code', [field({ name: 'zip_code' })], NONE],
  ['a postal code by label', [field({ label: 'Postal code' })], NONE],
  ['a promo code', [field({ placeholder: 'Promo code' })], NONE],
  ['a card security code', [field({ label: 'Security code' })], NONE],
  ['a code word inside a longer word', [field({ name: 'passcode' }), field({ id: 'zipcode' })], NONE],
  ['an email field named for verification', [field({ type: 'email', name: 'verification_email' })], NONE],
  ['a code word on a field whose autocomplete names it', [field({ name: 'code', autocomplete: 'postal-code' })], NONE],
  [
    'a sign-up form that declares GET',
    [email({ getForm: true }), newPassword({ getForm: true }), newPassword({ name: 'confirm', getForm: true })],
    forms({ signup: true, signupGet: true }),
  ],
  [
    'a GET search form before the sign-up form Make fills',
    [field({ name: 'q', getForm: true }), email({ form: 1 }), newPassword({ form: 1 })],
    forms({ signup: true }),
  ],
  [
    'a GET sign-up form after the first one, which Make fills',
    [newPassword(), newPassword({ form: 1, getForm: true })],
    forms({ signup: true }),
  ],
  ['a login form that declares GET', [email({ getForm: true }), password({ getForm: true })], forms({ login: true })],
];

describe('classifyFields', () => {
  it.each(CLASSIFY)('%s', (_name, fields, expected) => {
    expect(frame.classifyFields(fields)).toEqual(expected);
  });

  it('sends exactly what it classifies', () => {
    for (const [, fields] of CLASSIFY) expect(frame.formsReport(fields)).toEqual(frame.classifyFields(fields));
  });
});

const PICK: Array<[string, FieldInfo[], number | null]> = [
  ['an email before the password', [email(), password()], 0],
  ['a text field before the password', [field({ name: 'login' }), password()], 0],
  ['a tel field before the password', [field({ type: 'tel', name: 'phone' }), password()], 0],
  [
    'autocomplete=username over a later text field',
    [field({ name: 'user', autocomplete: 'username' }), field({ name: 'company' }), password()],
    0,
  ],
  [
    'autocomplete=email over a later text field',
    [field({ autocomplete: 'email' }), field({ name: 'nick' }), password()],
    0,
  ],
  ['the last text field when none says username', [field({ name: 'company' }), field({ name: 'nick' }), password()], 1],
  ['a confirm-password form gives null', [password(), password({ name: 'confirm' })], null],
  ['a PIN form of password fields gives null', [password({ name: 'pin' }), password({ name: 'pin2' })], null],
  ['a text field after the password is never picked', [password(), field({ name: 'login' })], null],
  ['a hidden text field is skipped', [email({ visible: false }), password()], null],
  ['a readonly text field is skipped', [field({ name: 'fixed', readOnly: true }), password()], null],
  ['a disabled text field is skipped', [email({ disabled: true }), field({ name: 'login' }), password()], 1],
  ['a hidden or readonly field before a usable one', [email(), field({ readOnly: true }), password()], 0],
  ['only the first password counts', [email(), password(), field({ name: 'nick' }), password({ name: 'again' })], 0],
  [
    'a field that was a password, now shown as text, is skipped',
    [field({ name: 'login' }), field({ name: 'old', secret: true }), password({ name: 'pin' })],
    0,
  ],
  [
    'a search or checkbox field is never a username',
    [field({ type: 'search' }), field({ type: 'checkbox' }), password()],
    null,
  ],
  ['no password field gives null', [email()], null],
  ['a one-time code field is never the username', [field({ autocomplete: 'one-time-code' }), password()], null],
  ['a code field named otp is never the username', [field({ name: 'otp' }), password()], null],
  [
    'a code field by its label is never the username, so the field before it is',
    [field({ name: 'user' }), field({ label: 'Verification code' }), password()],
    0,
  ],
  [
    'a tel code field is never the username',
    [field({ name: 'login' }), field({ type: 'tel', name: 'verificationCode', maxLength: 6 }), password()],
    0,
  ],
  ['a sign-up form has no login password', [email(), password({ autocomplete: 'new-password' })], null],
  ['the password after a code password', [email(), password({ name: 'otp' }), password()], 0],
  [
    "a newsletter email in an earlier form is not the login form's username",
    [email({ autocomplete: 'email', form: 0 }), field({ name: 'login', form: 1 }), password({ form: 1 })],
    1,
  ],
  ["a field of another form is never the password's username", [email({ form: 0 }), password({ form: 1 })], null],
  ['fields in no form go with a password in no form', [email({ form: -1 }), password({ form: -1 })], 0],
  ['a field in no form is not the username of a password in a form', [email({ form: -1 }), password()], null],
  ['a field in a form is not the username of a password in no form', [email(), password({ form: -1 })], null],
  [
    'a current password the person made visible is never the username',
    [email(), field({ name: 'old', autocomplete: 'current-password' }), password({ name: 'new' })],
    0,
  ],
  ...['password', 'currentPassword', 'user_pass', 'pwd', 'passcode'].map((name): [string, FieldInfo[], number] => [
    `a visible field named ${name} is never the username`,
    [field({ name: 'login' }), field({ name }), password({ name: 'pin' })],
    0,
  ]),
  [
    'a visible field labelled or holding a password placeholder is never the username',
    [email(), field({ label: 'Current password' }), field({ placeholder: 'Password' }), password({ name: 'pin' })],
    0,
  ],
];

describe('pickUsernameField', () => {
  it.each(PICK)('%s', (_name, fields, expected) => {
    expect(frame.pickUsernameField(fields)).toBe(expected);
  });
});

const PICK_SIGNUP: Array<[string, FieldInfo[], number | null]> = [
  ['an email before the new password', [email(), newPassword()], 0],
  [
    'the email of a sign-up form with a confirm box',
    [field({ name: 'name' }), email({ autocomplete: 'email' }), newPassword(), newPassword()],
    1,
  ],
  ['a confirm-password form gives null', [newPassword(), newPassword({ name: 'confirm' })], null],
  [
    'a current password the page showed as text, with no password word, gives null',
    [field({ name: 'old', secret: true }), newPassword(), newPassword({ name: 'confirm' })],
    null,
  ],
  ['a login form has no new password', [email(), password()], null],
  ['a field of another form is not the username', [email({ form: 0 }), newPassword({ form: 1 })], null],
  ['a hidden new password is skipped', [email(), newPassword({ visible: false })], null],
  [
    'a code field is never the username of a new password',
    [field({ type: 'tel', name: 'phone' }), field({ name: 'smsCode' }), newPassword()],
    0,
  ],
  [
    'a reset form with only a code field has no username',
    [field({ label: 'Verification code' }), newPassword(), newPassword()],
    null,
  ],
  [
    'a current password the person made visible on a change-password form is never the username',
    [field({ name: 'current', id: 'current', autocomplete: 'current-password' }), newPassword(), newPassword()],
    null,
  ],
  [
    'a new password shown as text is never the username of its confirm box',
    [email({ form: 0 }), field({ name: 'new', autocomplete: 'new-password' }), newPassword({ name: 'confirm' })],
    0,
  ],
];

describe('pickUsernameField of a sign-up form', () => {
  it.each(PICK_SIGNUP)('%s', (_name, fields, expected) => {
    expect(frame.pickUsernameField(fields, 'signup')).toBe(expected);
  });
});

describe('the report crosses to MAIN', () => {
  it("MAIN's reader takes every report after a structured clone", () => {
    for (const [name, fields] of CLASSIFY) {
      const report = frame.formsReport(fields);
      expect(readFrameForms(structuredClone(report)), name).toEqual(report);
    }
  });

  it('refuses any other shape', () => {
    const good = frame.formsReport(boxes(6));
    for (const bad of [
      null,
      'x',
      [],
      { ...good, v: 2 },
      { ...good, login: 'yes' },
      { ...good, code: 1 },
      { ...good, signup: undefined },
      { ...good, signupGet: undefined },
      { ...good, signupGet: 'yes' },
      { ...good, signupGet: true },
      { ...good, codeLength: 3 },
      { ...good, codeLength: 9 },
      { ...good, codeLength: 6.5 },
      { ...good, codeLength: '6' },
      { ...good, code: false },
      { v: 1, login: true, code: false, signup: false, signupGet: false },
      { v: 1, login: true, code: false, signup: false, codeLength: null },
    ]) {
      expect(readFrameForms(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it('drops keys it does not know', () => {
    expect(readFrameForms({ ...NONE, login: true, value: 'S3CRET' })).toEqual(forms({ login: true }));
  });

  it('keeps its copy of the report type equal to MAIN', () => {
    expectTypeOf<FrameCopy>().toEqualTypeOf<FrameForms>();
    expectTypeOf(frame.formsReport).returns.toEqualTypeOf<FrameForms>();
  });
});

describe('the frame preload source', () => {
  it('imports only electron', () => {
    const specifiers: string[] = [];
    let at = source.indexOf("from '");
    while (at >= 0) {
      const start = at + "from '".length;
      const end = source.indexOf("'", start);
      specifiers.push(source.slice(start, end));
      at = source.indexOf("from '", end);
    }
    expect(specifiers).toEqual(['electron']);
    expect(source).not.toContain('require(');
    expect(source).not.toContain('import(');
  });

  it('exposes nothing to the page, writes a field value, and reads one only for a submit report and a username ask', () => {
    const bridge = source
      .split('\n')
      .filter((line) => line.includes('contextBridge') && !line.trimStart().startsWith('*'))
      .map((line) => line.trim());
    expect(bridge).toEqual([
      "import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron';",
      'contextBridge.executeInMainWorld({ func: watchPasskeys, args: [process.platform] });',
    ]);
    expect(source).not.toContain('exposeInMainWorld');
    expect(source).not.toContain('exposeInIsolatedWorld');
    expect(source).not.toContain('clipboard');
    const values: string[] = [];
    let at = source.indexOf('.value');
    while (at >= 0) {
      values.push(source.slice(source.lastIndexOf('\n', at) + 1, source.indexOf('\n', at)).trim());
      at = source.indexOf('.value', at + 1);
    }
    expect(values).toEqual([
      'input.value = text;',
      "return inputs.map((input, at) => (wanted.includes(at) ? input.value : ''));",
      'if (wasPassword.has(input)) typed.set(input, { text: input.value, at: Date.now() });',
    ]);
    expect(source.split('put(input, ').length).toBe(3);
    expect(source).toContain('put(input, text);');
    expect(source).toContain("put(input, '');");
    expect(source).toContain('const values = valuesOf(inputs, submitFields(fields, kind));');
    expect(source).toContain("const values = valuesOf(inputs, submitFields(fields, 'signup'));");
    expect(source.split('valuesOf(').length).toBe(4);
  });

  it('copies the channel names, the code box bounds and the fill id bound of the protocol', () => {
    expect(source).toContain(`const FRAME_FORMS_CHANNEL = '${FRAME_FORMS_CHANNEL}';`);
    expect(source).toContain(`const CODE_BOXES_MIN = ${FRAME_CODE_LENGTH_MIN};`);
    expect(source).toContain(`const CODE_BOXES_MAX = ${FRAME_CODE_LENGTH_MAX};`);
    expect(source).toContain(`const FRAME_FILL_CHANNEL = '${FRAME_FILL_CHANNEL}';`);
    expect(source).toContain(`const FRAME_FILLED_CHANNEL = '${FRAME_FILLED_CHANNEL}';`);
    expect(source).toContain(`const FRAME_CLEAR_CHANNEL = '${FRAME_CLEAR_CHANNEL}';`);
    expect(source).toContain(`const FRAME_SUBMITTED_CHANNEL = '${FRAME_SUBMITTED_CHANNEL}';`);
    expect(source).toContain(`const FILL_ID_MAX = ${FRAME_FILL_ID_MAX};`);
    expect(source).toContain(`const FRAME_SUBMIT_CHANNEL = '${FRAME_SUBMIT_CHANNEL}';`);
    expect(source).toContain(`const FRAME_ASK_USERNAME_CHANNEL = '${FRAME_ASK_USERNAME_CHANNEL}';`);
    expect(source).toContain(`const FRAME_USERNAME_CHANNEL = '${FRAME_USERNAME_CHANNEL}';`);
    expect(source).toContain(`const USERNAME_MAX = ${PEEK_USERNAME_MAX};`);
    expect(source).toContain(`const SECRET_MAX = ${HELPER_SECRET_MAX};`);
    expect(frame.TYPED_KEEP_MS).toBe(TYPED_HOLD_MS);
    expect(source).toContain(`const FRAME_PASSKEY_CHANNEL = '${FRAME_PASSKEY_CHANNEL}';`);
    expect(source).toContain("const PASSKEY_MESSAGE = 'mlx:passkey';");
    expect(source).toContain(`const FRAME_FIELD_CHANNEL = '${FRAME_FIELD_CHANNEL}';`);
    expect(source).toContain('const FIELD_PX_MAX = 100_000;');
    expect(FIELD_PX_MAX).toBe(100_000);
  });

  it('sends only its reports and answers, and listens only for a fill, a clear and a username ask', () => {
    const calls: string[] = [];
    let at = source.indexOf('ipcRenderer.');
    while (at >= 0) {
      const end = source.indexOf(',', at);
      calls.push(source.slice(at, end));
      at = source.indexOf('ipcRenderer.', end);
    }
    expect(calls).toEqual([
      'ipcRenderer.send(FRAME_FORMS_CHANNEL',
      'ipcRenderer.send(FRAME_FIELD_CHANNEL',
      'ipcRenderer.send(FRAME_SUBMITTED_CHANNEL',
      'ipcRenderer.send(FRAME_SUBMIT_CHANNEL',
      'ipcRenderer.on(FRAME_FILL_CHANNEL',
      'ipcRenderer.send(FRAME_FILLED_CHANNEL',
      'ipcRenderer.on(FRAME_CLEAR_CHANNEL',
      'ipcRenderer.on(FRAME_ASK_USERNAME_CHANNEL',
      'ipcRenderer.send(FRAME_USERNAME_CHANNEL',
      'ipcRenderer.send(FRAME_PASSKEY_CHANNEL',
    ]);
    expect(source).toContain('const gate = passkeyGate(() => performance.now());');
    expect(source).toContain('if (report !== null && gate(report)) ipcRenderer.send(FRAME_PASSKEY_CHANNEL, report);');
    expect(source).toContain(
      '      if (report === null) return;\n      for (const input of inputs) typed.delete(input);\n      ipcRenderer.send(FRAME_SUBMIT_CHANNEL, report);',
    );
    expect(source).toContain('ipcRenderer.send(FRAME_USERNAME_CHANNEL, usernameAnswer(fillId, fields, values));');
    expect(source).toContain('ipcRenderer.send(FRAME_FORMS_CHANNEL, forms);');
    expect(source).toContain(
      'const send = (report: FrameField): void => ipcRenderer.send(FRAME_FIELD_CHANNEL, report);',
    );
    expect(source).toContain('const forms = formsReport(fieldsOf(inputsOf(doc), reads));');
    expect(source).toContain('ipcRenderer.send(FRAME_FILLED_CHANNEL, answer);');
    expect(source).toContain('ipcRenderer.send(FRAME_SUBMITTED_CHANNEL, submittedReport());');
    const answers: string[] = [];
    at = source.indexOf('answer = ');
    while (at >= 0) {
      answers.push(source.slice(at, source.indexOf('(', at)));
      at = source.indexOf('answer = ', at + 1);
    }
    expect(answers).toEqual([
      'answer = fillAnswer',
      'answer = fillAnswer',
      'answer = fillAnswer',
      'answer = fillAnswer',
    ]);
  });

  it('starts its page half only where a document exists, with the form getters taken before any page script', () => {
    expect(source).toContain(
      "if (typeof document !== 'undefined' && typeof window !== 'undefined') {\n  const reads = formReads(document);\n  let rescan = (): void => {};\n  watch(document, window, reads, () => rescan());\n  const field = watchField(document, window, reads);\n  rescan = field.scanned;\n  listen(document, window, reads, field.gave);\n  passkeys(window);\n}",
    );
  });
});

const parts = (...list: FilledPart[]): FilledPart[] => list;
const login = parts('username', 'password');
const code = parts('one-time code');
const planned = (index: number, part: FilledPart): PlannedField => ({ index, part });

const PLAN: Array<[string, FieldInfo[], FrameFill['target'], FilledPart[], PlannedField[]]> = [
  ['a login form', [email(), password()], 'login', login, [planned(0, 'username'), planned(1, 'password')]],
  ['only the parts the fill carries', [email(), password()], 'login', parts('password'), [planned(1, 'password')]],
  [
    'a confirm-password form never maps the username to a password field',
    [password(), password({ name: 'confirm' })],
    'login',
    login,
    [planned(0, 'password')],
  ],
  ['a form with no username field fills the password only', [password()], 'login', login, [planned(0, 'password')]],
  [
    'a read-only password is skipped',
    [email(), password({ readOnly: true }), password()],
    'login',
    login,
    [planned(0, 'username'), planned(2, 'password')],
  ],
  [
    'a hidden and a disabled password are skipped',
    [email(), password({ visible: false }), password({ disabled: true }), password()],
    'login',
    login,
    [planned(0, 'username'), planned(3, 'password')],
  ],
  ['a hidden username is skipped', [email({ visible: false }), password()], 'login', login, [planned(1, 'password')]],
  [
    'a masked code field is not the password',
    [email(), password({ name: 'otp' }), password()],
    'login',
    login,
    [planned(0, 'username'), planned(2, 'password')],
  ],
  [
    'a sign-up form: its new password, no username',
    [email(), password({ autocomplete: 'new-password' })],
    'login',
    login,
    [planned(1, 'password')],
  ],
  ['no password field: nothing', [email()], 'login', login, []],
  ['a code form is no login', [field({ name: 'otp' })], 'login', login, []],
  [
    'a login never writes the username into a code field',
    [field({ name: 'user' }), field({ type: 'tel', name: 'verificationCode', maxLength: 6 }), password()],
    'login',
    login,
    [planned(0, 'username'), planned(2, 'password')],
  ],
  ['a code field', [email(), field({ autocomplete: 'one-time-code' })], 'code', code, [planned(1, 'one-time code')]],
  ['split boxes, one per box', boxes(6), 'code', code, boxes(6).map((_, at) => planned(at, 'one-time code'))],
  [
    'split boxes beside a hidden code field',
    [field({ name: 'otp', visible: false }), ...boxes(4)],
    'code',
    code,
    [1, 2, 3, 4].map((at) => planned(at, 'one-time code')),
  ],
  ['a read-only code field is skipped', [field({ name: 'otp', readOnly: true })], 'code', code, []],
  ['a code fill with no code part', [field({ name: 'otp' })], 'code', parts(), []],
  ['a login form has no code field', [email(), password()], 'code', code, []],
  [
    "the username only from the password's form",
    [email({ autocomplete: 'email', form: 0 }), field({ name: 'login', form: 1 }), password({ form: 1 })],
    'login',
    login,
    [planned(1, 'username'), planned(2, 'password')],
  ],
  [
    'a new password: every new-password box, the confirm box included, and no username',
    [email(), newPassword(), newPassword({ name: 'confirm' })],
    'new-password',
    parts('password'),
    [planned(1, 'password'), planned(2, 'password')],
  ],
  [
    'a new password skips a login password and a hidden or read-only box',
    [email(), password(), newPassword({ visible: false }), newPassword({ readOnly: true }), newPassword()],
    'new-password',
    parts('password'),
    [planned(4, 'password')],
  ],
  [
    "a new password stays in the first box's form",
    [newPassword({ form: 0 }), newPassword({ form: 1 })],
    'new-password',
    parts('password'),
    [planned(0, 'password')],
  ],
  ['a new password with no sign-up form: nothing', [email(), password()], 'new-password', parts('password'), []],
  ['a new password fill with no password part', [newPassword()], 'new-password', parts(), []],
];

describe('planFill', () => {
  it.each(PLAN)('%s', (_name, fields, target, carried, expected) => {
    expect(frame.planFill(fields, target, carried)).toEqual(expected);
  });
});

/** A fill MAIN still waits on, whatever the test's clock: its `until` is far ahead. */
const FAR = Date.UTC(2100, 0, 1);
const fillOf = (over: Partial<FrameFill> = {}): FrameFill => ({
  fillId: 'p1',
  origin: 'https://github.com',
  target: 'login',
  username: 'octo',
  password: 'S3CRET',
  code: null,
  until: FAR,
  ...over,
});
const codeFill = (value: string): FrameFill => fillOf({ target: 'code', username: null, password: null, code: value });
const madeFill = (value: string): FrameFill =>
  fillOf({ target: 'new-password', username: null, password: value, code: null });

describe('fillTexts', () => {
  it('gives the username and password to their fields', () => {
    expect(frame.fillTexts([planned(0, 'username'), planned(1, 'password')], fillOf())).toEqual([
      { index: 0, text: 'octo' },
      { index: 1, text: 'S3CRET' },
    ]);
  });

  it('gives a code field the whole code, and split boxes one character each', () => {
    expect(frame.fillTexts([planned(3, 'one-time code')], codeFill('482913'))).toEqual([{ index: 3, text: '482913' }]);
    const run = [2, 3, 4, 5, 6, 7].map((at) => planned(at, 'one-time code'));
    expect(frame.fillTexts(run, codeFill('482913'))).toEqual(
      ['4', '8', '2', '9', '1', '3'].map((text, at) => ({ index: at + 2, text })),
    );
  });

  it('fills no box when the code does not have one character per box', () => {
    const run = [0, 1, 2, 3, 4, 5].map((at) => planned(at, 'one-time code'));
    expect(frame.fillTexts(run, codeFill('48291'))).toBeNull();
    expect(frame.fillTexts(run, codeFill('4829130'))).toBeNull();
  });
});

describe("MAIN's fill as the frame reads it", () => {
  it('takes a login, a login with no username, a code and a new password, each with exactly its keys', () => {
    for (const good of [fillOf(), fillOf({ username: null }), codeFill('482913'), madeFill('S3CRET-made')]) {
      expect(frame.readFrameFill(structuredClone(good))).toEqual(good);
      expect(frame.partsOf(good)).toEqual(
        good.target === 'code' ? code : good.username === null ? parts('password') : login,
      );
    }
  });

  it('refuses any other shape', () => {
    for (const bad of [
      null,
      'fill',
      [],
      { ...fillOf(), extra: 1 },
      { fillId: 'p1', origin: 'https://github.com', target: 'login', password: 'S3CRET', code: null, until: FAR },
      { fillId: 'p1', origin: 'https://github.com', target: 'login', username: 'octo', password: 'S3CRET', code: null },
      { ...fillOf(), until: '4102444800000' },
      fillOf({ until: 1.5 }),
      fillOf({ until: -1 }),
      fillOf({ until: Number.MAX_SAFE_INTEGER + 1 }),
      fillOf({ fillId: '' }),
      fillOf({ fillId: 'p'.repeat(FRAME_FILL_ID_MAX + 1) }),
      fillOf({ origin: '' }),
      fillOf({ password: '' }),
      fillOf({ password: null }),
      fillOf({ code: '482913' }),
      { ...fillOf(), username: 7 },
      { ...fillOf(), target: 'new-password' },
      fillOf({ target: 'code', username: null, password: null, code: '' }),
      fillOf({ target: 'code', username: null, code: '482913' }),
      fillOf({ target: 'code', password: null, code: '482913' }),
      fillOf({ target: 'new-password', password: 'S3CRET' }),
      fillOf({ target: 'new-password', username: null, password: '' }),
      fillOf({ target: 'new-password', username: null, password: 'S3CRET', code: '482913' }),
    ]) {
      expect(frame.readFrameFill(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it('reads a clear by its fill id alone', () => {
    expect(frame.readFrameClear({ fillId: 'p1' })).toBe('p1');
    for (const bad of [null, {}, { fillId: '' }, { fillId: 'p1', extra: 1 }, { fillId: 1 }]) {
      expect(frame.readFrameClear(bad)).toBeNull();
    }
  });

  it('keeps its copies of the fill shapes equal to MAIN', () => {
    expectTypeOf<FrameFillCopy>().toEqualTypeOf<FrameFill>();
    expectTypeOf<FrameFilledCopy>().toEqualTypeOf<FrameFilled>();
    expectTypeOf<FilledPartCopy>().toEqualTypeOf<FilledPart>();
    expectTypeOf(frame.fillAnswer).returns.toEqualTypeOf<FrameFilled>();
  });
});

describe("the frame's answer crosses to MAIN", () => {
  it('names the parts it filled, in one order, and MAIN reads each answer after a structured clone', () => {
    const answers: Array<[FrameFilled, FrameFilled]> = [
      [
        frame.fillAnswer('p1', [planned(1, 'password'), planned(0, 'username')]),
        { fillId: 'p1', filled: ['username', 'password'] },
      ],
      [frame.fillAnswer('p2', [planned(1, 'password')]), { fillId: 'p2', filled: ['password'] }],
      [
        frame.fillAnswer('p3', [planned(0, 'one-time code'), planned(1, 'one-time code')]),
        { fillId: 'p3', filled: ['one-time code'] },
      ],
      [frame.fillAnswer('p4', 'origin'), { fillId: 'p4', refused: 'origin' }],
      [frame.fillAnswer('p5', 'no-field'), { fillId: 'p5', refused: 'no-field' }],
    ];
    for (const [answer, expected] of answers) {
      expect(answer).toEqual(expected);
      expect(readFrameFilled(structuredClone(answer))).toEqual(expected);
    }
  });

  it('refuses any other answer', () => {
    for (const bad of [
      null,
      [],
      { fillId: 'p1' },
      { fillId: 'p1', filled: [] },
      { fillId: 'p1', filled: ['password', 'password'] },
      { fillId: 'p1', filled: ['password', 'value'] },
      { fillId: 'p1', filled: ['username', 'password', 'one-time code', 'password'] },
      { fillId: 'p1', filled: ['password'], refused: 'origin' },
      { fillId: 'p1', refused: 'timeout' },
      { fillId: '', filled: ['password'] },
      { fillId: 'p'.repeat(FRAME_FILL_ID_MAX + 1), filled: ['password'] },
      { fillId: 'p1', filled: ['password'], value: 'S3CRET' },
    ]) {
      expect(readFrameFilled(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

/**
 * The real `frame.cts` over a page of fake inputs at `origin`. Each input sits in the form `forms[i]` names (`'a'` for
 * all by default); each form declares POST until a test changes its `method`. Unless `loaded`, the page never finishes
 * loading, so it never scans; a loaded page scans once, at load, and never again. A submit runs as the browser's: its
 * event goes from the window to the form and back, then, unless cancelled, the navigation it makes is kept.
 */
function framePage(origin: string, fields: FieldInfo[], forms: string[] = fields.map(() => 'a'), loaded = false) {
  const { electron, sent, listeners } = fakeElectron();
  const named = new Map<string, FakeForm>();
  const document = Object.assign(new FakeTarget(), {
    readyState: loaded ? 'complete' : 'loading',
    querySelectorAll: (selector: string): unknown[] => {
      if (selector === 'input') return inputs;
      return selector === 'button, input' ? [...inputs, ...controls] : [];
    },
  });
  const formOf = (name: string): FakeForm => {
    const known = named.get(name);
    if (known !== undefined) return known;
    const form = fakeForm(name, document);
    named.set(name, form);
    return form;
  };
  const inputs: Array<ReturnType<typeof fakeInput>> = fields.map((info, at) => {
    const name = forms[at];
    const form = name === undefined ? null : formOf(name);
    const input = Object.assign(fakeInput(info), { form });
    form?.elements.push(input);
    return input;
  });
  /** The page's buttons and the inputs that are buttons, of every form. */
  const controls: Array<Record<string, unknown>> = [];
  /** A new control of form `form` ({@link fakeButton}). */
  const control = (form: string, kind: Parameters<typeof fakeButton>[1] = {}): Record<string, unknown> => {
    const made = fakeButton(formOf(form), kind);
    controls.push(made);
    return made;
  };
  const buttons = new Map<string, Record<string, unknown>>();
  /** Form `form`'s submit button, whose `closest` finds itself; no `formmethod`. */
  const buttonOf = (form: string): Record<string, unknown> => {
    const known = buttons.get(form);
    if (known !== undefined) return known;
    const button = control(form);
    buttons.set(form, button);
    return button;
  };
  const window = Object.assign(new FakeTarget(), { location: { origin } });
  class StillPage {
    observe(): void {}
  }
  loadPreload<FramePreload>('frame', { electron, document, window, MutationObserver: StillPage });
  const on = (channel: string) => {
    const listener = listeners.get(channel);
    if (listener === undefined) throw new Error(`the frame does not listen on ${channel}`);
    return (payload: unknown) => listener({}, structuredClone(payload));
  };
  /** Calls the document's listeners of `type` with `event`. */
  const tell = (type: string, event: Record<string, unknown>): void => {
    for (const { listener } of document.listenersOf(type)) listener(event as unknown as FakeEvent);
  };
  /** A click on `target`: by the person (`isTrusted`), or the page's own `click()`. */
  const click = (target: unknown, isTrusted = true): void => tell('click', { target, isTrusted });
  /** A key pressed in input `at`. */
  const press = (at: number, key: string, isTrusted = true): void =>
    tell('keydown', { target: inputs[at], isTrusted, key });
  /** Where each submit the browser made went, in order. */
  const navigations: FakeNavigation[] = [];
  /**
   * The submit of form `form`: the browser's (`requestSubmit()` too), unless the page made the event with
   * `dispatchEvent` (`isTrusted` false). Its event, after the dispatch.
   */
  const submitEvent = (form: string, submitter: unknown, isTrusted = true): FakeEvent => {
    const target = formOf(form);
    const { event, navigation } = submitForm([window, document, target], target, submitter, isTrusted);
    if (navigation !== null) navigations.push(navigation);
    return event;
  };
  /** The person clicks form `form`'s submit button, which submits it. */
  const submit = (form: string): FakeEvent => {
    click(buttonOf(form));
    return submitEvent(form, buttonOf(form));
  };
  /** Input `at` now holds `text`: typed by the person (`isTrusted`), or set by the page's own script. */
  const type = (at: number, text: string, isTrusted = true): void => {
    const input = inputs[at];
    if (input === undefined) throw new Error(`no input ${at}`);
    input.typed = text;
    tell('input', { target: input, isTrusted });
  };
  /** The page's show-password toggle: input `at`, the same element, becomes `type=text`. */
  const reveal = (at: number): void => {
    const input = inputs[at];
    if (input === undefined) throw new Error(`no input ${at}`);
    input.type = 'text';
  };
  return {
    inputs,
    window,
    document,
    sent,
    navigations,
    fill: on(FRAME_FILL_CHANNEL),
    clear: on(FRAME_CLEAR_CHANNEL),
    ask: on(FRAME_ASK_USERNAME_CHANNEL),
    formOf,
    control,
    buttonOf,
    click,
    press,
    submitEvent,
    submit,
    type,
    reveal,
  };
}

const WRITE = (text: string) => ['click', 'focus', `value=${text}`, 'input bubbles', 'change bubbles'];

type PageStep = 'click' | 'focus' | 'input' | 'change';

/**
 * The page's own handler for `step` on `input` runs `handler` inside the preload's call, as a page's click, focus, input
 * and change handlers run synchronously inside `click()`, `focus()` and `dispatchEvent()`.
 */
function onPage(input: Record<string, unknown> | undefined, step: PageStep, handler: () => void): void {
  if (input === undefined) throw new Error('no input');
  if (step === 'click' || step === 'focus') {
    const own = input[step] as () => void;
    input[step] = (): void => {
      own();
      handler();
    };
    return;
  }
  const own = input.dispatchEvent as (event: Event) => boolean;
  input.dispatchEvent = (event: Event): boolean => {
    const result = own(event);
    if (event.type === step) handler();
    return result;
  };
}

/**
 * The real `frame.cts` over a page that loads and changes: it keeps the `DOMContentLoaded` and `pageshow` listeners and
 * the `MutationObserver` the preload starts, so a test drives each one.
 */
function livePage(fields: FieldInfo[], readyState = 'loading') {
  const { electron, sent } = fakeElectron();
  const form = fakeForm('a', { querySelectorAll: () => [] });
  let inputs = fields.map((info) => Object.assign(fakeInput(info), { form }));
  const loaded: Array<() => void> = [];
  const shows: Array<(event: { persisted: boolean }) => void> = [];
  const observers: Array<{ callback: () => void; target: unknown; options: unknown }> = [];
  class FakeMutationObserver {
    constructor(private readonly callback: () => void) {}
    observe(target: unknown, options: unknown): void {
      observers.push({ callback: this.callback, target, options });
    }
  }
  const document = {
    readyState,
    addEventListener: (type: string, listener: () => void, options: unknown) => {
      if (type !== 'DOMContentLoaded') return;
      expect(options).toEqual({ once: true });
      loaded.push(listener);
    },
    querySelectorAll: (selector: string) => (selector === 'input' ? inputs : []),
  };
  const window = {
    location: { origin: 'https://github.com' },
    addEventListener: (type: string, listener: (event: { persisted: boolean }) => void) => {
      if (type === 'pageshow') shows.push(listener);
    },
  };
  loadPreload<FramePreload>('frame', { electron, document, window, MutationObserver: FakeMutationObserver });
  return {
    document,
    /** The `<form>` of every input, which declares POST until a test changes its `method`. */
    form,
    observers,
    reports: () => sent.filter((one) => one.channel === FRAME_FORMS_CHANNEL).map((one) => one.args),
    load(): void {
      document.readyState = 'interactive';
      for (const listener of loaded.splice(0)) listener();
    },
    /** The page's inputs become `next`, and each observer hears one mutation. */
    change(next: FieldInfo[]): void {
      inputs = next.map((info) => Object.assign(fakeInput(info), { form }));
      for (const { callback } of observers) callback();
    },
    show(persisted: boolean): void {
      for (const listener of shows) listener({ persisted });
    },
  };
}

describe('the forms report as the page loads and changes', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('goes once when the document loads, and watches the whole document from then on', () => {
    const page = livePage([email(), password()]);
    expect(page.reports()).toEqual([]);
    expect(page.observers).toEqual([]);
    page.load();
    expect(page.reports()).toEqual([[forms({ login: true })]]);
    expect(page.observers).toEqual([
      {
        callback: expect.any(Function),
        target: page.document,
        options: {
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
        },
      },
    ]);
  });

  it('goes at once for a document that already loaded', () => {
    const page = livePage([email(), password()], 'complete');
    expect(page.reports()).toEqual([[forms({ login: true })]]);
    expect(page.observers).toHaveLength(1);
  });

  it('scans a change once, 300 ms after its first mutation, and sends only a report that changed', () => {
    const page = livePage([email(), password()]);
    page.load();
    page.change([field({ autocomplete: 'one-time-code' })]);
    vi.advanceTimersByTime(200);
    page.change([field({ autocomplete: 'one-time-code' })]);
    vi.advanceTimersByTime(99);
    expect(page.reports()).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(page.reports()).toEqual([[forms({ login: true })], [forms({ code: true })]]);
    vi.advanceTimersByTime(300);
    expect(page.reports()).toHaveLength(2);
    page.change([field({ name: 'otp' })]);
    vi.advanceTimersByTime(300);
    expect(page.reports()).toHaveLength(2);
    page.change([]);
    vi.advanceTimersByTime(300);
    expect(page.reports().at(-1)).toEqual([NONE]);
  });

  it('goes again for a page restored from the back-forward cache, and not for a fresh show of the same forms', () => {
    const page = livePage([email(), password()]);
    page.load();
    page.show(false);
    expect(page.reports()).toHaveLength(1);
    page.show(true);
    expect(page.reports()).toEqual([[forms({ login: true })], [forms({ login: true })]]);
  });
});

describe('the fill and clear handlers', () => {
  it('write a login as a person would, field by field, and say what they filled', () => {
    const page = framePage('https://github.com', [field({ type: 'search' }), email(), password()]);
    page.fill(fillOf());
    expect(page.inputs.map((input) => input.log)).toEqual([[], WRITE('octo'), WRITE('S3CRET')]);
    expect(page.sent).toEqual([{ channel: FRAME_FILLED_CHANNEL, args: [{ fillId: 'p1', filled: login }] }]);
  });

  it("write the username into the password's own form, never into an earlier form", () => {
    const page = framePage(
      'https://github.com',
      [email({ autocomplete: 'email' }), field({ name: 'login' }), password()],
      ['newsletter', 'login', 'login'],
    );
    page.fill(fillOf());
    expect(page.inputs.map((input) => input.log)).toEqual([[], WRITE('octo'), WRITE('S3CRET')]);
    expect(page.sent).toEqual([{ channel: FRAME_FILLED_CHANNEL, args: [{ fillId: 'p1', filled: login }] }]);
  });

  it('write one character per split code box', () => {
    const page = framePage('https://github.com', boxes(6));
    page.fill(codeFill('482913'));
    expect(page.inputs.map((input) => input.log)).toEqual(['4', '8', '2', '9', '1', '3'].map(WRITE));
    expect(page.sent).toEqual([{ channel: FRAME_FILLED_CHANNEL, args: [{ fillId: 'p1', filled: code }] }]);
  });

  it('refuse, writing nothing, at another origin, with no field, or when the code does not fit the boxes', () => {
    const cases: Array<[string, FieldInfo[], FrameFill, FrameFilled]> = [
      ['https://evil.test', [email(), password()], fillOf(), { fillId: 'p1', refused: 'origin' }],
      ['https://github.com', [email()], fillOf(), { fillId: 'p1', refused: 'no-field' }],
      ['https://github.com', boxes(6), codeFill('48291'), { fillId: 'p1', refused: 'no-field' }],
    ];
    for (const [origin, fields, fill, expected] of cases) {
      const page = framePage(origin, fields);
      page.fill(fill);
      expect(page.inputs.every((input) => input.log.length === 0)).toBe(true);
      expect(page.sent).toEqual([{ channel: FRAME_FILLED_CHANNEL, args: [expected] }]);
    }
  });

  it("write nothing and answer nothing from the fill's until on: MAIN has stopped waiting and said it did not land", () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    try {
      const until = Date.UTC(2026, 11, 9, 12);
      // A page busy until MAIN's wait ends runs the fill late: at `until` and after it, nothing.
      for (const late of [until, until + 60_000]) {
        vi.setSystemTime(late);
        for (const fill of [fillOf({ until }), codeFill('482913'), madeFill('S3CRET-made')]) {
          const page = framePage('https://github.com', [email(), password(), newPassword(), ...boxes(6)]);
          page.fill({ ...fill, until });
          expect(page.inputs.every((input) => input.log.length === 0)).toBe(true);
          expect(page.sent).toEqual([]);
        }
      }
      vi.setSystemTime(until - 1);
      const page = framePage('https://github.com', [email(), password()]);
      page.fill(fillOf({ until }));
      expect(page.inputs.map((input) => input.log)).toEqual([WRITE('octo'), WRITE('S3CRET')]);
      expect(page.sent).toEqual([{ channel: FRAME_FILLED_CHANNEL, args: [{ fillId: 'p1', filled: login }] }]);
    } finally {
      vi.useRealTimers();
    }
  });

  it("stop where the page's own handlers ran past until or moved the page, empty what they wrote, and answer nothing", () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    try {
      const until = Date.UTC(2026, 11, 9, 12);
      const emptied = ['value=', 'input bubbles', 'change bubbles'];
      const late = (): void => {
        vi.setSystemTime(until);
      };
      const cases: Array<{
        name: string;
        fields: FieldInfo[];
        fill: FrameFill;
        at: number;
        step: PageStep;
        handler: (page: ReturnType<typeof framePage>) => void;
        logs: string[][];
      }> = [
        {
          name: "the password's click handler",
          fields: [email(), password()],
          fill: fillOf({ until }),
          at: 1,
          step: 'click',
          handler: late,
          logs: [
            [...WRITE('octo'), ...emptied],
            ['click', 'focus'],
          ],
        },
        {
          name: "the password's focus handler, a minute late",
          fields: [email(), password()],
          fill: fillOf({ until }),
          at: 1,
          step: 'focus',
          handler: () => {
            vi.setSystemTime(until + 60_000);
          },
          logs: [
            [...WRITE('octo'), ...emptied],
            ['click', 'focus'],
          ],
        },
        {
          name: "the username's change handler",
          fields: [email(), password()],
          fill: fillOf({ until }),
          at: 0,
          step: 'change',
          handler: late,
          logs: [
            [...WRITE('octo'), ...emptied],
            ['click', 'focus'],
          ],
        },
        {
          name: "the third code box's focus handler",
          fields: boxes(6),
          fill: { ...codeFill('482913'), until },
          at: 2,
          step: 'focus',
          handler: late,
          logs: [[...WRITE('4'), ...emptied], [...WRITE('8'), ...emptied], ['click', 'focus'], [], [], []],
        },
        {
          name: "the confirm box's click handler of a made password",
          fields: [email(), newPassword(), newPassword({ name: 'confirm' })],
          fill: { ...madeFill('S3CRET-made'), until },
          at: 2,
          step: 'click',
          handler: late,
          logs: [[], [...WRITE('S3CRET-made'), ...emptied], ['click', 'focus']],
        },
        {
          name: "the password's click handler, moving the frame to another origin",
          fields: [email(), password()],
          fill: fillOf({ until }),
          at: 1,
          step: 'click',
          handler: (page) => {
            page.window.location.origin = 'https://evil.test';
          },
          logs: [
            [...WRITE('octo'), ...emptied],
            ['click', 'focus'],
          ],
        },
      ];
      for (const { name, fields, fill, at, step, handler, logs } of cases) {
        vi.setSystemTime(until - 5_000);
        const page = framePage('https://github.com', fields);
        onPage(page.inputs[at], step, () => handler(page));
        page.fill(fill);
        expect(
          page.inputs.map((input) => input.log),
          name,
        ).toEqual(logs);
        expect(page.sent, name).toEqual([]);
        // MAIN's Clear for that fill finds nothing of it, and a submit is no submit of a filled form.
        page.clear({ fillId: fill.fillId });
        page.submit('a');
        expect(
          page.inputs.map((input) => input.log),
          name,
        ).toEqual(logs);
        expect(page.sent, name).toEqual([]);
      }

      // A handler that ends before until holds nothing back.
      vi.setSystemTime(until - 5_000);
      const page = framePage('https://github.com', [email(), password()]);
      onPage(page.inputs[1], 'click', () => {
        vi.setSystemTime(until - 1);
      });
      page.fill(fillOf({ until }));
      expect(page.inputs.map((input) => input.log)).toEqual([WRITE('octo'), WRITE('S3CRET')]);
      expect(page.sent).toEqual([{ channel: FRAME_FILLED_CHANNEL, args: [{ fillId: 'p1', filled: login }] }]);
    } finally {
      vi.useRealTimers();
    }
  });

  it('ignore a fill of any other shape, and answer nothing', () => {
    const page = framePage('https://github.com', [email(), password()]);
    page.fill({ ...fillOf(), extra: 1 });
    page.fill('S3CRET');
    expect(page.inputs.every((input) => input.log.length === 0)).toBe(true);
    expect(page.sent).toEqual([]);
  });

  it('clear empties only the fields of that fill, once', () => {
    const page = framePage('https://github.com', [field({ name: 'nick' }), email(), password()]);
    page.fill(fillOf({ fillId: 'p7' }));
    for (const input of page.inputs) input.log.length = 0;
    page.clear({ fillId: 'p6' });
    expect(page.inputs.every((input) => input.log.length === 0)).toBe(true);
    page.clear({ fillId: 'p7' });
    const cleared = ['value=', 'input bubbles', 'change bubbles'];
    expect(page.inputs.map((input) => input.log)).toEqual([[], cleared, cleared]);
    page.clear({ fillId: 'p7' });
    expect(page.inputs[1]?.log).toEqual(cleared);
    expect(page.sent).toHaveLength(1);
  });
});

describe('a form that would put what it holds in the page address', () => {
  type Page = ReturnType<typeof framePage>;
  afterEach(() => {
    vi.useRealTimers();
  });
  const cleared = ['value=', 'input bubbles', 'change bubbles'];
  const filledLogin = { channel: FRAME_FILLED_CHANNEL, args: [{ fillId: 'p1', filled: login }] };
  /** A login form, `nick` typed by the person and the login Portato filled; nothing logged or sent yet. */
  const filledPage = (method: string | null = 'post') => {
    const page = framePage('https://github.com', [field({ name: 'nick' }), email(), password()]);
    if (method === null) page.formOf('a').removeAttribute('method');
    else page.formOf('a').setAttribute('method', method);
    page.fill(fillOf());
    page.type(0, 'octocat');
    page.sent.length = 0;
    for (const input of page.inputs) input.log.length = 0;
    return page;
  };

  it('fills a form that declares no GET: no method, one the browser does not know, POST, or GET elsewhere only', () => {
    const cases: Array<[string, (page: Page) => void]> = [
      ['no method attribute', (page) => page.formOf('a').removeAttribute('method')],
      ['a method the browser does not know', (page) => page.formOf('a').setAttribute('method', 'fetch')],
      ['method post', () => undefined],
      ['a GET search form beside it', (page) => page.formOf('search').setAttribute('method', 'get')],
      ['a plain button set to get', (page) => page.control('a', { type: 'button', formmethod: 'get' })],
      ['a submit button set to post', (page) => page.control('a', { formmethod: 'post' })],
      ['a submit button with no formmethod', (page) => page.buttonOf('a')],
      [
        'a reset input set to get',
        (page) => page.control('a', { localName: 'input', type: 'reset', formmethod: 'get' }),
      ],
      ['a submit button of the GET search form', (page) => page.control('search', { formmethod: 'get' })],
    ];
    for (const [name, make] of cases) {
      const page = framePage('https://github.com', [field({ name: 'q' }), email(), password()], ['search', 'a', 'a']);
      make(page);
      page.fill(fillOf());
      expect(
        page.inputs.map((input) => input.log),
        name,
      ).toEqual([[], WRITE('octo'), WRITE('S3CRET')]);
      expect(page.sent, name).toEqual([filledLogin]);
    }
    const formless = framePage('https://github.com', [email(), password()], []);
    formless.fill(fillOf());
    expect(formless.sent).toEqual([filledLogin]);
  });

  it('never fills a form that declares GET: its method, or a submit button of it, says get in any case', () => {
    const cases: Array<[string, (page: Page) => void, FrameFill]> = [
      ['method get', (page) => page.formOf('a').setAttribute('method', 'get'), fillOf()],
      ['method " GET "', (page) => page.formOf('a').setAttribute('method', ' GET '), fillOf()],
      ['a code into a method get form', (page) => page.formOf('a').setAttribute('method', 'get'), codeFill('482913')],
      ['a submit button set to get', (page) => page.control('a', { formmethod: 'get' }), fillOf()],
      ['a submit button set to "Get "', (page) => page.control('a', { formmethod: 'Get ' }), fillOf()],
      ['a submit input set to get', (page) => page.control('a', { localName: 'input', formmethod: 'get' }), fillOf()],
      [
        'an image button set to get, which form.elements leaves out',
        (page) => page.control('a', { localName: 'input', type: 'image', formmethod: 'get' }),
        fillOf(),
      ],
    ];
    for (const [name, make, fill] of cases) {
      const fields = fill.target === 'code' ? [field({ autocomplete: 'one-time-code' })] : [email(), password()];
      const page = framePage('https://github.com', fields);
      make(page);
      page.fill(fill);
      expect(
        page.inputs.map((input) => input.log),
        name,
      ).toEqual(fields.map(() => []));
      expect(page.sent, name).toEqual([
        { channel: FRAME_FILLED_CHANNEL, args: [{ fillId: 'p1', refused: 'get-form' }] },
      ]);
      expect(readFrameFilled(structuredClone(page.sent[0]?.args[0])), name).toEqual({
        fillId: 'p1',
        refused: 'get-form',
      });
    }
  });

  it('tells MAIN whether the sign-up form Make fills declares GET, and again when the page changes its method', () => {
    vi.useFakeTimers();
    const page = livePage([email(), newPassword(), newPassword({ name: 'confirm' })]);
    page.load();
    page.form.setAttribute('method', ' Get');
    page.change([email(), newPassword(), newPassword({ name: 'confirm' })]);
    vi.advanceTimersByTime(300);
    page.form.removeAttribute('method');
    page.change([email(), newPassword(), newPassword({ name: 'confirm' })]);
    vi.advanceTimersByTime(300);
    const reports = page.reports().map(([report]) => report);
    expect(reports).toEqual([
      forms({ signup: true }),
      forms({ signup: true, signupGet: true }),
      forms({ signup: true }),
    ]);
    for (const report of reports) expect(readFrameForms(structuredClone(report))).toEqual(report);
  });

  it('a form with no method whose page sends it by script keeps what Portato wrote, and reports as before', () => {
    vi.useFakeTimers();
    for (const how of ['cancels', 'cancels and stops the event'] as const) {
      const page = filledPage(null);
      const read: string[] = [];
      page.formOf('a').addEventListener('submit', (event) => {
        // The page reads the form for its own fetch, then keeps the browser from submitting it.
        const formData = new FakeFormData([['email', page.inputs[1]?.typed ?? '']]);
        dispatch(
          [page.window, page.document, page.formOf('a')],
          fakeEvent('formdata', page.formOf('a'), {
            isTrusted: true,
            bubbles: false,
            cancelable: false,
            formData,
          }),
        );
        read.push(...formData.entries.map(([, value]) => value));
        event.preventDefault();
        if (how !== 'cancels') event.stopPropagation();
      });
      page.click(page.buttonOf('a'));
      page.submitEvent('a', page.buttonOf('a'));
      vi.advanceTimersByTime(0);
      expect(read, how).toEqual(['octo']);
      expect(page.navigations, how).toEqual([]);
      expect(
        page.inputs.map((input) => input.log),
        how,
      ).toEqual([[], [], []]);
      expect(page.sent, how).toEqual([{ channel: FRAME_SUBMITTED_CHANNEL, args: [{}] }]);
    }
  });

  it('a submit that would go with GET is stopped once the page let it go, what Portato wrote emptied, and MAIN told nothing', () => {
    const cases: Array<[string, (page: Page) => unknown]> = [
      [
        'a form with no method, by its button',
        (page) => (page.formOf('a').removeAttribute('method'), page.buttonOf('a')),
      ],
      ['a method the browser does not know', (page) => (page.formOf('a').setAttribute('method', 'fetch'), null)],
      ['the page made the form GET', (page) => (page.formOf('a').setAttribute('method', 'get'), page.buttonOf('a'))],
      ['the page added a submit button set to GET', (page) => page.control('a', { formmethod: 'get' })],
      ['a submit button set to a method the browser does not know', (page) => page.control('a', { formmethod: 'x' })],
      [
        "the page's own handler let it go",
        (page) => {
          page.formOf('a').removeAttribute('method');
          page.formOf('a').addEventListener('submit', () => undefined);
          page.window.addEventListener('submit', () => undefined);
          return null;
        },
      ],
    ];
    for (const [name, make] of cases) {
      const page = filledPage();
      const by = make(page);
      page.click(by ?? page.buttonOf('a'));
      const event = page.submitEvent('a', by);
      expect(event.defaultPrevented, name).toBe(true);
      expect(page.navigations, name).toEqual([]);
      // Only what Portato wrote: the person's own field stays.
      expect(
        page.inputs.map((input) => input.log),
        name,
      ).toEqual([[], cleared, cleared]);
      expect(page.sent, name).toEqual([]);
      // Emptied once: the person's own new typing then goes as the page says.
      for (const input of page.inputs) input.log.length = 0;
      expect(page.submitEvent('a', by).defaultPrevented, name).toBe(false);
      expect(page.navigations, name).toEqual([
        {
          method: 'get',
          entries: [
            ['nick', 'octocat'],
            ['email', ''],
            ['password', ''],
          ],
        },
      ]);
      expect(
        page.inputs.every((input) => input.log.length === 0),
        name,
      ).toBe(true);
    }
  });

  it('a page listener after the guard gets no GET navigation with what Portato wrote', () => {
    // Added on the window when the page loaded, after the preload: it still runs before the guard.
    const early = filledPage();
    early.window.addEventListener('submit', () => early.formOf('a').removeAttribute('method'));
    early.click(early.buttonOf('a'));
    expect(early.submitEvent('a', early.buttonOf('a')).defaultPrevented).toBe(true);
    expect(early.navigations).toEqual([]);
    expect(early.inputs.map((input) => input.log)).toEqual([[], cleared, cleared]);
    expect(early.sent).toEqual([]);
    // Added on the window by the page's own handler, during the dispatch: it runs after the guard let a POST go, and
    // makes it GET. The submission's entries go out empty, and what Portato wrote is emptied.
    const late = filledPage();
    late.formOf('a').addEventListener('submit', () => {
      late.window.addEventListener('submit', () => late.formOf('a').removeAttribute('method'));
    });
    late.click(late.buttonOf('a'));
    const made = late.submitEvent('a', null);
    expect(made.defaultPrevented).toBe(false);
    expect(late.navigations).toEqual([
      {
        method: 'get',
        entries: [
          ['nick', 'octocat'],
          ['email', ''],
          ['password', ''],
        ],
      },
    ]);
    expect(late.inputs.map((input) => input.log)).toEqual([[], cleared, cleared]);
    expect(JSON.stringify(late.navigations)).not.toContain('S3CRET');
    // A page handler that stops the event keeps the guard from running: the submission's own `formdata` decides.
    for (const stop of ['stopPropagation', 'stopImmediatePropagation'] as const) {
      const stopped = filledPage(null);
      stopped.formOf('a').addEventListener('submit', (event) => event[stop]());
      stopped.click(stopped.buttonOf('a'));
      expect(stopped.submitEvent('a', stopped.buttonOf('a')).defaultPrevented, stop).toBe(false);
      expect(stopped.navigations, stop).toEqual([
        {
          method: 'get',
          entries: [
            ['nick', 'octocat'],
            ['email', ''],
            ['password', ''],
          ],
        },
      ]);
      expect(
        stopped.inputs.map((input) => input.log),
        stop,
      ).toEqual([[], cleared, cleared]);
      expect(stopped.sent, stop).toEqual([]);
    }
  });

  it('reads the form past a control named for one of its properties: method, getAttribute, ownerDocument and more', () => {
    /** A login form holding `<input type="hidden" name="${name}">`, which the form gives for `form[name]`. */
    const namedPage = (name: string, method: string | null): Page => {
      const page = framePage('https://github.com', [
        field({ name, type: 'hidden', visible: false }),
        email(),
        password(),
      ]);
      const form = page.formOf('a');
      if (method === null) form.removeAttribute('method');
      else form.setAttribute('method', method);
      nameControl(form, name, page.inputs[0]);
      return page;
    };
    const declared: Array<[string, (page: Page) => void]> = [
      ['its method says get', (page) => page.formOf('a').setAttribute('method', 'get')],
      ['its submit button says get', (page) => page.control('a', { formmethod: 'get' })],
    ];
    for (const name of ['method', 'getAttribute', 'ownerDocument', 'elements', 'action', 'submit']) {
      for (const [how, declare] of declared) {
        const page = namedPage(name, 'post');
        declare(page);
        page.fill(fillOf());
        expect(
          page.inputs.map((input) => input.log),
          `${name}: ${how}`,
        ).toEqual([[], [], []]);
        expect(page.sent, `${name}: ${how}`).toEqual([
          { channel: FRAME_FILLED_CHANNEL, args: [{ fillId: 'p1', refused: 'get-form' }] },
        ]);
      }
      // No method: filled, then the submit that would go with GET is stopped, or its entries go out empty.
      for (const stop of [false, true]) {
        const page = namedPage(name, null);
        page.fill(fillOf());
        expect(page.sent, name).toEqual([filledLogin]);
        page.sent.length = 0;
        for (const input of page.inputs) input.log.length = 0;
        if (stop) page.formOf('a').addEventListener('submit', (event) => event.stopPropagation());
        page.click(page.buttonOf('a'));
        const event = page.submitEvent('a', page.buttonOf('a'));
        const entries = [
          [name, ''],
          ['email', ''],
          ['password', ''],
        ];
        expect(event.defaultPrevented, `${name} stop=${String(stop)}`).toBe(!stop);
        expect(page.navigations, `${name} stop=${String(stop)}`).toEqual(stop ? [{ method: 'get', entries }] : []);
        expect(
          page.inputs.map((input) => input.log),
          `${name} stop=${String(stop)}`,
        ).toEqual([[], cleared, cleared]);
        expect(page.sent, `${name} stop=${String(stop)}`).toEqual([]);
      }
    }
  });

  it("goes as made when its method is POST: the submitter's formmethod POST, another form's GET, or Clear first", () => {
    const post = framePage('https://github.com', [email(), password()]);
    post.fill(fillOf());
    post.formOf('a').setAttribute('method', 'get');
    const button = post.control('a', { formmethod: 'post' });
    expect(post.submitEvent('a', button).defaultPrevented).toBe(false);
    expect(post.navigations).toEqual([
      {
        method: 'post',
        entries: [
          ['email', 'octo'],
          ['password', 'S3CRET'],
        ],
      },
    ]);
    expect(post.inputs.map((input) => input.log)).toEqual([WRITE('octo'), WRITE('S3CRET')]);
    const other = framePage('https://github.com', [field({ name: 'q' }), email(), password()], ['search', 'a', 'a']);
    other.formOf('search').setAttribute('method', 'get');
    other.fill(fillOf());
    expect(other.submitEvent('search', null).defaultPrevented).toBe(false);
    expect(other.submitEvent('a', other.buttonOf('a')).defaultPrevented).toBe(false);
    const clear = framePage('https://github.com', [email(), password()]);
    clear.fill(fillOf({ fillId: 'p7' }));
    clear.clear({ fillId: 'p7' });
    clear.formOf('a').setAttribute('method', 'get');
    expect(clear.submitEvent('a', null).defaultPrevented).toBe(false);
  });
});

describe('the submit report', () => {
  it('is an empty object, which MAIN reads after a structured clone', () => {
    expect(frame.submittedReport()).toEqual({});
    expect(readFrameSubmitted(structuredClone(frame.submittedReport()))).toEqual({});
    expectTypeOf<FrameSubmittedCopy>().toEqualTypeOf<FrameSubmitted>();
    expectTypeOf(frame.submittedReport).returns.toEqualTypeOf<FrameSubmitted>();
  });

  it('MAIN refuses any report that carries something', () => {
    for (const bad of [null, [], 'submitted', { fillId: 'p1' }, { value: 'S3CRET' }]) {
      expect(readFrameSubmitted(bad), JSON.stringify(bad)).toBeNull();
    }
  });

  it('goes once per submit of the form that holds a filled field, listened for in the capture phase', () => {
    const page = framePage('https://github.com', [field({ name: 'q' }), email(), password()], ['search', 'a', 'a']);
    expect(page.window.listenersOf('submit').map((one) => one.capture)).toEqual([true]);
    expect(page.document.listenersOf('submit')).toEqual([]);
    page.fill(fillOf());
    page.sent.length = 0;
    page.submit('search');
    expect(page.sent).toEqual([]);
    page.submit('a');
    page.submit('a');
    expect(page.sent).toEqual([
      { channel: FRAME_SUBMITTED_CHANNEL, args: [{}] },
      { channel: FRAME_SUBMITTED_CHANNEL, args: [{}] },
    ]);
  });

  it('says nothing before a fill, after a refused fill, or once the fill was cleared', () => {
    const before = framePage('https://github.com', [email(), password()]);
    before.submit('a');
    expect(before.sent).toEqual([]);
    const refused = framePage('https://evil.test', [email(), password()]);
    refused.fill(fillOf());
    refused.submit('a');
    expect(refused.sent.map((one) => one.channel)).toEqual([FRAME_FILLED_CHANNEL]);
    const cleared = framePage('https://github.com', [email(), password()]);
    cleared.fill(fillOf({ fillId: 'p7' }));
    cleared.clear({ fillId: 'p7' });
    cleared.submit('a');
    expect(cleared.sent.map((one) => one.channel)).toEqual([FRAME_FILLED_CHANNEL]);
  });
});

describe('the typed-password submit report', () => {
  const values = (...list: string[]): string[] => list;

  it("carries the login form's username and its password, and MAIN reads it after a structured clone", () => {
    const report = frame.submitReport([email(), password()], values('octo@example.com', 'S3CRET'), 'login');
    expect(report).toEqual({ kind: 'login', username: 'octo@example.com', password: 'S3CRET' });
    expect(readFrameSubmit(structuredClone(report))).toEqual(report);
    expectTypeOf<FrameSubmitCopy>().toEqualTypeOf<FrameSubmit>();
    expectTypeOf<FrameUsernameCopy>().toEqualTypeOf<FrameUsername>();
  });

  it("carries a sign-up form's email and its first new password", () => {
    const fields = [field({ name: 'name' }), email({ autocomplete: 'email' }), newPassword(), newPassword()];
    expect(frame.submitReport(fields, values('Octo', 'me@example.com', 'S3CRET', 'S3CRET'), 'signup')).toEqual({
      kind: 'signup',
      username: 'me@example.com',
      password: 'S3CRET',
    });
  });

  it('has no username for a confirm-password form, a PIN form, or a username equal to a password', () => {
    const cases: Array<[FieldInfo[], string[], 'login' | 'signup']> = [
      [[newPassword(), newPassword({ name: 'confirm' })], values('S3CRET', 'S3CRET'), 'signup'],
      [[password({ name: 'pin' }), password({ name: 'pin2' })], values('S3CRET', '1234'), 'login'],
      [[field({ name: 'login' }), password()], values('S3CRET', 'S3CRET'), 'login'],
      [[email(), newPassword(), newPassword()], values('S3CRET', 'S3CRET', 'S3CRET'), 'signup'],
    ];
    for (const [fields, typed, kind] of cases) {
      expect(frame.submitReport(fields, typed, kind)?.username).toBeNull();
    }
  });

  it('reads a field that was a password, and has no username equal to its value', () => {
    const fields = [email(), field({ name: 'old', secret: true }), newPassword(), newPassword({ name: 'confirm' })];
    expect(frame.submitFields(fields, 'signup')).toEqual([1, 2, 3, 0]);
    const same = values('S3CRET-old', 'S3CRET-old', 'S3CRET', 'S3CRET');
    expect(frame.submitReport(fields, same, 'signup')?.username).toBeNull();
    expect(frame.usernameAnswer('p3', fields, same)).toEqual({ fillId: 'p3', username: null });
    const other = values('me@example.com', 'S3CRET-old', 'S3CRET', 'S3CRET');
    expect(frame.submitReport(fields, other, 'signup')?.username).toBe('me@example.com');
    expect(frame.usernameAnswer('p3', fields, other)).toEqual({ fillId: 'p3', username: 'me@example.com' });
  });

  it('has no username that is empty, too long or holds a control character', () => {
    for (const name of ['', 'x'.repeat(PEEK_USERNAME_MAX + 1), 'a\nb', 'a\u007fb']) {
      expect(frame.submitReport([email(), password()], values(name, 'S3CRET'), 'login')?.username).toBeNull();
    }
    const longest = 'x'.repeat(PEEK_USERNAME_MAX);
    expect(frame.submitReport([email(), password()], values(longest, 'S3CRET'), 'login')?.username).toBe(longest);
  });

  it('is null with no password or one too long to keep', () => {
    expect(frame.submitReport([email(), password()], values('octo', ''), 'login')).toBeNull();
    expect(frame.submitReport([email()], values('octo'), 'login')).toBeNull();
    expect(
      frame.submitReport([email(), password()], values('octo', 'x'.repeat(HELPER_SECRET_MAX + 1)), 'login'),
    ).toBeNull();
    expect(frame.submitReport([email(), password()], values('octo', 'S3CRET'), 'signup')).toBeNull();
  });

  it('reads only the password fields and the username', () => {
    const fields = [
      field({ name: 'q', form: 1 }),
      field({ name: 'nick' }),
      email(),
      password(),
      field({ name: 'note' }),
    ];
    expect(frame.submitFields(fields, 'login')).toEqual([3, 2]);
  });

  it('counts a submit as typed only when the person typed into the very password field it carries', () => {
    const fields = [email(), password(), password({ name: 'pin' })];
    expect(frame.typedPassword(fields, [null, 'S3CRET', null], 'login')).toBe('S3CRET');
    expect(frame.typedPassword(fields, ['octo', 'S3CRET', '1234'], 'login')).toBe('S3CRET');
    // Portato filled the login password (or the page's script set it); the person typed only a PIN or the username.
    expect(frame.typedPassword(fields, [null, null, '1234'], 'login')).toBeNull();
    expect(frame.typedPassword(fields, ['octo', null, null], 'login')).toBeNull();
    expect(frame.typedPassword([email(), password(), password({ name: 'otp' })], [null, null, '482913'], 'login')).toBe(
      null,
    );
    const signup = [email(), newPassword(), newPassword()];
    expect(frame.typedPassword(signup, [null, 'N3W', null], 'signup')).toBe('N3W');
    expect(frame.typedPassword(signup, [null, null, 'N3W'], 'signup')).toBeNull();
    expect(frame.typedPassword([email()], ['octo'], 'login')).toBeNull();
  });

  it('MAIN refuses any other shape', () => {
    const good = { kind: 'login', username: null, password: 'S3CRET' };
    expect(readFrameSubmit(good)).toEqual(good);
    for (const bad of [
      null,
      [],
      { ...good, extra: 1 },
      { ...good, kind: 'code' },
      { ...good, password: '' },
      { ...good, password: 'x'.repeat(HELPER_SECRET_MAX + 1) },
      { ...good, username: '' },
      { ...good, username: 'a\nb' },
      { ...good, username: 'x'.repeat(PEEK_USERNAME_MAX + 1) },
      { kind: 'login', password: 'S3CRET' },
    ]) {
      expect(readFrameSubmit(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

describe('the typed-password submit in the page', () => {
  const submitted = (page: ReturnType<typeof framePage>) =>
    page.sent.filter((one) => one.channel === FRAME_SUBMIT_CHANNEL).map((one) => one.args[0]);

  it('goes when the person typed the password, in the capture phase, with only the submitted form', () => {
    const page = framePage(
      'https://github.com',
      [email(), password(), field({ name: 'q' }), password({ name: 'other' })],
      ['a', 'a', 'b', 'b'],
    );
    expect(page.document.listenersOf('input').map((one) => one.capture)).toEqual([true]);
    page.type(0, 'octo');
    page.type(1, 'S3CRET');
    page.type(3, 'S3CRET-other');
    page.submit('a');
    expect(submitted(page)).toEqual([{ kind: 'login', username: 'octo', password: 'S3CRET' }]);
    expect(page.sent.map((one) => one.channel)).toEqual([FRAME_SUBMIT_CHANNEL]);
  });

  it('says nothing for a password Portato filled and the person left as it was, even if the page set it again', () => {
    const page = framePage('https://github.com', [email(), password()]);
    page.fill(fillOf());
    page.type(1, 'S3CRET', false);
    page.submit('a');
    expect(submitted(page)).toEqual([]);
    expect(page.sent.map((one) => one.channel)).toEqual([FRAME_FILLED_CHANNEL, FRAME_SUBMITTED_CHANNEL]);
  });

  it('says nothing when Portato filled the password and the person typed only into another password field', () => {
    for (const other of [password({ name: 'pin' }), password({ name: 'otp' })]) {
      const page = framePage('https://github.com', [email(), password(), other]);
      page.fill(fillOf());
      page.type(2, '123456');
      page.submit('a');
      expect(submitted(page)).toEqual([]);
    }
  });

  it('never sends a one-time code Portato filled as the username', () => {
    const page = framePage('https://bank.example', [field({ name: 'otp', label: 'One-time code' }), password()]);
    page.fill(
      fillOf({ origin: 'https://bank.example', target: 'code', username: null, password: null, code: '482913' }),
    );
    expect(page.inputs[0]?.log).toContain('value=482913');
    page.type(1, 'S3CRET-typed');
    page.submit('a');
    expect(submitted(page)).toEqual([{ kind: 'login', username: null, password: 'S3CRET-typed' }]);
  });

  it('never sends a code or password Portato filled as the username, after the page makes that field a username field', () => {
    type Reuse = (input: Record<string, unknown> & { info: FieldInfo }) => void;
    const reuses: Array<[string, Reuse]> = [
      [
        'an email field',
        (input) => {
          input.type = 'email';
          input.name = 'email';
          input.info.autocomplete = 'email';
        },
      ],
      [
        'a username field',
        (input) => {
          input.name = 'login';
          input.info.autocomplete = 'username';
        },
      ],
    ];
    for (const [how, reuse] of reuses) {
      const page = framePage('https://github.com', [
        field({ name: 'otp', autocomplete: 'one-time-code' }),
        newPassword({ visible: false }),
        newPassword({ name: 'confirm', visible: false }),
      ]);
      page.fill(codeFill('482913'));
      expect(page.inputs[0]?.log, how).toEqual(WRITE('482913'));
      // The page's next step keeps the box and its text, and shows the sign-up form around it.
      const box = page.inputs[0];
      if (box === undefined) throw new Error('no code box');
      reuse(box);
      for (const at of [1, 2]) (page.inputs[at] as { info: FieldInfo }).info.visible = true;
      page.ask({ fillId: 'p9' });
      page.type(1, 'N3W');
      page.type(2, 'N3W');
      page.submit('a');
      const answers = page.sent.filter((one) => one.channel === FRAME_USERNAME_CHANNEL).map((one) => one.args[0]);
      expect(answers, how).toEqual([{ fillId: 'p9', username: null }]);
      expect(submitted(page), how).toEqual([{ kind: 'signup', username: null, password: 'N3W' }]);
      expect(JSON.stringify(page.sent), how).not.toContain('482913');
    }
  });

  it("marks the field before the page's own handlers run inside the fill, so a submit they make sends no code", () => {
    const page = framePage('https://github.com', [
      field({ name: 'otp', autocomplete: 'one-time-code' }),
      newPassword(),
      newPassword({ name: 'confirm' }),
    ]);
    page.type(1, 'N3W');
    page.type(2, 'N3W');
    // The person pressed the button; the page waits for the code, then makes the box the email and submits.
    page.click(page.buttonOf('a'));
    const box = page.inputs[0];
    if (box === undefined) throw new Error('no code box');
    onPage(box, 'input', () => {
      box.type = 'email';
      box.name = 'email';
      box.info.autocomplete = 'email';
      page.submitEvent('a', null);
    });
    page.fill(codeFill('482913'));
    expect(submitted(page)).toEqual([{ kind: 'signup', username: null, password: 'N3W' }]);
  });

  it("says nothing once the page's script changed the password the person typed, until they type it again", () => {
    type Page = ReturnType<typeof framePage>;
    const scripts: Array<[string, (page: Page, text: string) => void]> = [
      ['with an input event of its own', (page, text) => page.type(1, text, false)],
      [
        'with no event',
        (page, text) => {
          const field = page.inputs[1];
          if (field === undefined) throw new Error('no password field');
          field.typed = text;
        },
      ],
    ];
    // The page's own handlers rewrite the field before the submit event: an encrypted blob, a cut, an empty box.
    for (const changed of ['ENC(a1b2c3)', 'S3CRE', '']) {
      for (const [how, script] of scripts) {
        const page = framePage('https://github.com', [email(), password()]);
        page.type(0, 'octo');
        page.type(1, 'S3CRET');
        script(page, changed);
        page.submit('a');
        expect(submitted(page), `${changed} ${how}`).toEqual([]);
        page.type(1, 'S3CRET-again');
        page.submit('a');
        expect(submitted(page), `${changed} ${how}`).toEqual([
          { kind: 'login', username: 'octo', password: 'S3CRET-again' },
        ]);
      }
    }
    // Set to another text and back: the field holds what the person typed.
    const page = framePage('https://github.com', [email(), password()]);
    page.type(1, 'S3CRET');
    page.type(1, 'ENC(a1b2c3)', false);
    page.type(1, 'S3CRET', false);
    page.submit('a');
    expect(submitted(page)).toEqual([{ kind: 'login', username: null, password: 'S3CRET' }]);
  });

  it('keeps what the person typed into a password field shown as text, and not what they type into any other field', () => {
    const page = framePage('https://github.com', [email(), password(), field({ name: 'note' })], undefined, true);
    page.reveal(1);
    page.type(0, 'octo');
    page.type(1, 'S3CRET');
    page.type(2, 'hello');
    const field1 = page.inputs[1];
    if (field1 === undefined) throw new Error('no password field');
    field1.type = 'password';
    page.submit('a');
    expect(submitted(page)).toEqual([{ kind: 'login', username: 'octo', password: 'S3CRET' }]);
    // A field that was never a password is never read as the person types.
    expect(page.inputs.map((input) => input.reads)).toEqual([1, 2, 0]);
  });

  it("says nothing for a password the page's script set and submitted with no typing", () => {
    const page = framePage('https://github.com', [email(), password()]);
    page.type(0, 'octo', false);
    page.type(1, 'S3CRET-page', false);
    page.submit('a');
    expect(submitted(page)).toEqual([]);
  });

  it('says nothing once Portato filled over what the person typed, until they type again', () => {
    const page = framePage('https://github.com', [email(), password()]);
    page.type(1, 'S3CRET-mine');
    page.fill(fillOf());
    page.submit('a');
    expect(submitted(page)).toEqual([]);
  });

  it('never sends a current password the person made visible as the username of a change-password form', () => {
    const page = framePage('https://github.com', [
      field({ name: 'current', autocomplete: 'current-password' }),
      newPassword(),
      newPassword({ name: 'confirm' }),
    ]);
    page.type(0, 'S3CRET-old');
    page.type(1, 'S3CRET');
    page.type(2, 'S3CRET');
    page.submit('a');
    expect(submitted(page)).toEqual([{ kind: 'signup', username: null, password: 'S3CRET' }]);
  });

  it('never sends a current password typed while hidden, then shown by the page, as the username', () => {
    const page = framePage('https://example.com', [
      password({ name: 'old' }),
      newPassword(),
      newPassword({ name: 'confirm' }),
    ]);
    page.type(0, 'S3CRET-old');
    page.reveal(0);
    page.type(1, 'N3W');
    page.type(2, 'N3W');
    page.submit('a');
    expect(submitted(page)).toEqual([{ kind: 'signup', username: null, password: 'N3W' }]);
  });

  it('never sends as the username a field the load scan saw as a password, shown before the person typed in it', () => {
    const page = framePage(
      'https://example.com',
      [password({ name: 'old' }), newPassword(), newPassword({ name: 'confirm' })],
      undefined,
      true,
    );
    expect(page.sent.map((one) => one.channel)).toEqual([FRAME_FORMS_CHANNEL]);
    page.reveal(0);
    page.type(0, 'S3CRET-old');
    page.type(1, 'N3W');
    page.type(2, 'N3W');
    page.submit('a');
    expect(submitted(page)).toEqual([{ kind: 'signup', username: null, password: 'N3W' }]);
  });

  it('goes once the person typed over the password Portato filled', () => {
    const page = framePage('https://github.com', [email(), password()]);
    page.fill(fillOf());
    page.type(1, 'S3CRET-new');
    page.submit('a');
    expect(submitted(page)).toEqual([{ kind: 'login', username: 'octo', password: 'S3CRET-new' }]);
  });

  it('says nothing for a made password the person did not change', () => {
    const page = framePage('https://github.com', [email(), newPassword(), newPassword()]);
    page.type(0, 'me@example.com');
    page.fill(madeFill('S3CRET-made'));
    expect(page.inputs.map((input) => input.log)).toEqual([[], WRITE('S3CRET-made'), WRITE('S3CRET-made')]);
    page.submit('a');
    expect(submitted(page)).toEqual([]);
  });

  it('sends a sign-up form as a sign-up', () => {
    const page = framePage('https://github.com', [email(), newPassword(), newPassword()]);
    page.type(0, 'me@example.com');
    page.type(1, 'S3CRET');
    page.type(2, 'S3CRET');
    page.submit('a');
    expect(submitted(page)).toEqual([{ kind: 'signup', username: 'me@example.com', password: 'S3CRET' }]);
  });
});

describe("the typed-password submit is the person's, and told once", () => {
  const submitted = (page: ReturnType<typeof framePage>) =>
    page.sent.filter((one) => one.channel === FRAME_SUBMIT_CHANNEL).map((one) => one.args[0]);
  const REPORT = { kind: 'login', username: 'octo', password: 'S3CRET' };

  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  /** A login form, the person's username and password typed into it. */
  const typedPage = () => {
    const page = framePage('https://github.com', [email(), password(), field({ name: 'q' })], ['a', 'a', 'b']);
    page.type(0, 'octo');
    page.type(1, 'S3CRET');
    return page;
  };

  it('listens for clicks and keys in the capture phase', () => {
    const page = typedPage();
    expect(page.document.listenersOf('click').map((one) => one.capture)).toEqual([true]);
    expect(page.document.listenersOf('keydown').map((one) => one.capture)).toEqual([true]);
  });

  it('tells what the person typed once: a page that submits it again, or a second submit with no new typing, says nothing', () => {
    const page = typedPage();
    page.submit('a');
    expect(submitted(page)).toEqual([REPORT]);
    // After Not now, or once the hold ran out in MAIN: the page submits the same form again by itself.
    page.submitEvent('a', null);
    page.submitEvent('a', page.buttonOf('a'));
    page.submitEvent('a', null, false);
    page.submit('a');
    expect(submitted(page)).toEqual([REPORT]);
    page.type(1, 'S3CRET-2');
    page.submit('a');
    expect(submitted(page)).toEqual([REPORT, { ...REPORT, password: 'S3CRET-2' }]);
  });

  it("goes after the person's click on the form's submit button, or on what is inside it, or after Enter in its field", () => {
    const span = typedPage();
    span.click({ closest: () => span.buttonOf('a') });
    span.submitEvent('a', span.buttonOf('a'));
    expect(submitted(span)).toEqual([REPORT]);
    const image = typedPage();
    const control = {
      localName: 'input',
      type: 'image',
      formMethod: '',
      form: image.formOf('a'),
      closest: (): unknown => control,
    };
    image.click(control);
    image.submitEvent('a', control);
    expect(submitted(image)).toEqual([REPORT]);
    const enter = typedPage();
    enter.press(1, 'Enter');
    enter.submitEvent('a', null);
    expect(submitted(enter)).toEqual([REPORT]);
    // The page checks the form for a moment, then submits it itself.
    const later = typedPage();
    later.click(later.buttonOf('a'));
    vi.advanceTimersByTime(SUBMIT_ACT_MS);
    later.submitEvent('a', null);
    expect(submitted(later)).toEqual([REPORT]);
  });

  it("says nothing for a submit the person did not make: the page's own, a fake one, another form's act, or one too old", () => {
    type Page = ReturnType<typeof framePage>;
    const cases: Array<[string, (page: Page) => void]> = [
      ['the page submits by itself', (page) => page.submitEvent('a', null)],
      [
        "the page's own click on the button",
        (page) => {
          page.click(page.buttonOf('a'), false);
          page.submitEvent('a', page.buttonOf('a'));
        },
      ],
      [
        'a submit event the page made',
        (page) => {
          page.click(page.buttonOf('a'));
          page.submitEvent('a', page.buttonOf('a'), false);
        },
      ],
      [
        "the person's click on another form's button",
        (page) => {
          page.click(page.buttonOf('b'));
          page.submitEvent('a', null);
        },
      ],
      [
        "the person's click on a field, not a submit button",
        (page) => {
          page.click(page.inputs[1]);
          page.submitEvent('a', null);
        },
      ],
      [
        'a button that does not submit',
        (page) => {
          const plain = { localName: 'button', type: 'button', form: page.formOf('a'), closest: (): unknown => plain };
          page.click(plain);
          page.submitEvent('a', null);
        },
      ],
      [
        'Enter in another form, another key, or an Enter the page made',
        (page) => {
          page.press(2, 'Enter');
          page.press(1, 'a');
          page.press(1, 'Enter', false);
          page.submitEvent('a', null);
        },
      ],
      [
        `a click ${SUBMIT_ACT_MS + 1} ms before`,
        (page) => {
          page.click(page.buttonOf('a'));
          vi.advanceTimersByTime(SUBMIT_ACT_MS + 1);
          page.submitEvent('a', null);
        },
      ],
    ];
    for (const [name, act] of cases) {
      const page = typedPage();
      act(page);
      expect(submitted(page), name).toEqual([]);
      // What the person typed still counts for their own submit.
      page.submit('a');
      expect(submitted(page), name).toEqual([REPORT]);
    }
  });

  it(`forgets what the person typed ${TYPED_HOLD_MS} ms later, as long as MAIN would hold it`, () => {
    const page = typedPage();
    vi.advanceTimersByTime(TYPED_HOLD_MS - 1);
    page.click(page.buttonOf('b'));
    page.submit('a');
    expect(submitted(page)).toEqual([REPORT]);
    const old = typedPage();
    vi.advanceTimersByTime(TYPED_HOLD_MS);
    old.submit('a');
    expect(submitted(old)).toEqual([]);
    old.type(1, 'S3CRET');
    old.submit('a');
    expect(submitted(old)).toEqual([REPORT]);
  });
});

describe('the username ask before Make', () => {
  it("answers the sign-up form's username, which MAIN reads after a structured clone", () => {
    const page = framePage('https://github.com', [email(), newPassword(), newPassword()]);
    page.type(0, 'me@example.com');
    page.ask({ fillId: 'p3' });
    const expected: FrameUsername = { fillId: 'p3', username: 'me@example.com' };
    expect(page.sent).toEqual([{ channel: FRAME_USERNAME_CHANNEL, args: [expected] }]);
    expect(readFrameUsername(structuredClone(page.sent[0]?.args[0]))).toEqual(expected);
  });

  it('answers null for a username that is a password field or holds what a password field holds', () => {
    const shown = framePage('https://github.com', [
      field({ name: 'current', autocomplete: 'current-password' }),
      newPassword(),
      newPassword({ name: 'confirm' }),
    ]);
    shown.type(0, 'S3CRET-old');
    shown.ask({ fillId: 'p3' });
    const same = framePage('https://github.com', [field({ name: 'nick' }), newPassword(), newPassword()]);
    same.type(0, 'S3CRET');
    same.type(1, 'S3CRET');
    same.ask({ fillId: 'p4' });
    expect([...shown.sent, ...same.sent].map((one) => one.args[0])).toEqual([
      { fillId: 'p3', username: null },
      { fillId: 'p4', username: null },
    ]);
  });

  it('answers null for a current password typed while hidden, then shown by the page', () => {
    const page = framePage('https://example.com', [
      password({ name: 'old' }),
      newPassword(),
      newPassword({ name: 'confirm' }),
    ]);
    page.type(0, 'S3CRET-old');
    page.reveal(0);
    page.ask({ fillId: 'p3' });
    expect(page.sent).toEqual([{ channel: FRAME_USERNAME_CHANNEL, args: [{ fillId: 'p3', username: null }] }]);
  });

  it('answers null with no username field or an empty one, and nothing for an ask of another shape', () => {
    const none = framePage('https://github.com', [newPassword(), newPassword()]);
    none.ask({ fillId: 'p3' });
    const empty = framePage('https://github.com', [email(), newPassword()]);
    empty.ask({ fillId: 'p4' });
    expect([...none.sent, ...empty.sent].map((one) => one.args[0])).toEqual([
      { fillId: 'p3', username: null },
      { fillId: 'p4', username: null },
    ]);
    const odd = framePage('https://github.com', [email(), newPassword()]);
    odd.ask({ fillId: 'p3', extra: 1 });
    odd.ask('p3');
    expect(odd.sent).toEqual([]);
  });

  it('MAIN refuses any other answer', () => {
    for (const bad of [
      null,
      { fillId: 'p3' },
      { fillId: 'p3', username: '' },
      { fillId: 'p3', username: 'x'.repeat(PEEK_USERNAME_MAX + 1) },
      { fillId: '', username: 'octo' },
      { fillId: 'p3', username: 'octo', password: 'S3CRET' },
    ]) {
      expect(readFrameUsername(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

/** A promise the test settles. */
function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void; reject: (error: unknown) => void } {
  let resolve: (value: T) => void = () => undefined;
  let reject: (error: unknown) => void = () => undefined;
  const promise = new Promise<T>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 5; i += 1) await Promise.resolve();
};

const PASSKEY_ASK = { publicKey: { challenge: new Uint8Array([1, 2, 3]), rpId: 'github.com' } };

describe('the passkey watch in the page world', () => {
  it('posts a start and an end for a passkey call, and hands the page its own call and result', async () => {
    const answer = deferred<string>();
    const world = passkeyWorld(() => answer.promise);
    runInMainWorld({ func: frame.watchPasskeys as (...args: unknown[]) => unknown, args: ['darwin'] }, world.window);
    const signal = { aborted: false };
    const options = { ...PASSKEY_ASK, signal };
    const result = world.credentials.get(options, 'more');
    expect(result).toBe(answer.promise);
    expect(world.calls).toEqual([{ op: 'get', self: world.credentials, args: [options, 'more'] }]);
    expect(world.calls[0]?.args[0]).toBe(options);
    expect(world.posted).toEqual([{ message: { type: 'mlx:passkey', op: 'get', phase: 'start' }, target: '/' }]);
    answer.resolve('credential');
    await expect(result).resolves.toBe('credential');
    await flush();
    expect(world.posted.map((one) => one.message)).toEqual([
      { type: 'mlx:passkey', op: 'get', phase: 'start' },
      { type: 'mlx:passkey', op: 'get', phase: 'end', ok: true },
    ]);
  });

  it('says ok false when the call fails or throws, and the page still gets that failure', async () => {
    const refusal = new Error('NotAllowedError');
    const failing = passkeyWorld(() => Promise.reject(refusal));
    runInMainWorld({ func: frame.watchPasskeys as (...args: unknown[]) => unknown, args: ['darwin'] }, failing.window);
    await expect(failing.credentials.create(PASSKEY_ASK)).rejects.toBe(refusal);
    await flush();
    expect(failing.posted.map((one) => one.message)).toEqual([
      { type: 'mlx:passkey', op: 'create', phase: 'start' },
      { type: 'mlx:passkey', op: 'create', phase: 'end', ok: false },
    ]);

    const thrown = new TypeError('bad options');
    const throwing = passkeyWorld(() => {
      throw thrown;
    });
    runInMainWorld({ func: frame.watchPasskeys as (...args: unknown[]) => unknown, args: ['darwin'] }, throwing.window);
    expect(() => throwing.credentials.get(PASSKEY_ASK)).toThrow(thrown);
    expect(throwing.posted.map((one) => one.message)).toEqual([
      { type: 'mlx:passkey', op: 'get', phase: 'start' },
      { type: 'mlx:passkey', op: 'get', phase: 'end', ok: false },
    ]);
  });

  it('says nothing for a call with no passkey, or a quiet conditional offer, and passes it on as made', () => {
    const world = passkeyWorld((op) => `answer-${op}`);
    runInMainWorld({ func: frame.watchPasskeys as (...args: unknown[]) => unknown, args: ['darwin'] }, world.window);
    const quiet = { ...PASSKEY_ASK, mediation: 'conditional' };
    expect(world.credentials.get()).toBe('answer-get');
    expect(world.credentials.get({ password: true })).toBe('answer-get');
    expect(world.credentials.get({ publicKey: null })).toBe('answer-get');
    expect(world.credentials.get(quiet)).toBe('answer-get');
    expect(world.credentials.create({ password: { id: 'octo' } })).toBe('answer-create');
    expect(world.calls.map((one) => one.args)).toEqual([
      [],
      [{ password: true }],
      [{ publicKey: null }],
      [quiet],
      [{ password: { id: 'octo' } }],
    ]);
    expect(world.posted).toEqual([]);
    // A required ask is a request; an answer that is no promise has ended at once.
    expect(world.credentials.get({ ...PASSKEY_ASK, mediation: 'required' })).toBe('answer-get');
    expect(world.posted.map((one) => one.message)).toEqual([
      { type: 'mlx:passkey', op: 'get', phase: 'start' },
      { type: 'mlx:passkey', op: 'get', phase: 'end', ok: false },
    ]);
  });

  it('on Windows only, tells the page conditional mediation is not there', async () => {
    const windows = passkeyWorld(() => Promise.resolve(null));
    runInMainWorld({ func: frame.watchPasskeys as (...args: unknown[]) => unknown, args: ['win32'] }, windows.window);
    await expect(windows.credential.isConditionalMediationAvailable()).resolves.toBe(false);
    await expect(windows.credential.getClientCapabilities()).resolves.toEqual({
      conditionalGet: false,
      passkeyPlatformAuthenticator: true,
    });
    for (const platform of ['darwin', 'linux']) {
      const other = passkeyWorld(() => Promise.resolve(null));
      runInMainWorld({ func: frame.watchPasskeys as (...args: unknown[]) => unknown, args: [platform] }, other.window);
      await expect(other.credential.isConditionalMediationAvailable()).resolves.toBe(true);
      await expect(other.credential.getClientCapabilities()).resolves.toEqual({
        conditionalGet: true,
        passkeyPlatformAuthenticator: true,
      });
    }
  });

  it('does nothing on a page with no credentials (plain http)', () => {
    expect(() =>
      runInMainWorld(
        { func: frame.watchPasskeys as (...args: unknown[]) => unknown, args: ['win32'] },
        {
          navigator: {},
          postMessage: () => undefined,
        },
      ),
    ).not.toThrow();
  });
});

describe('the passkey message in this world', () => {
  const ORIGIN = 'https://github.com';
  const self = { name: 'top window' };
  const posted = (op: PasskeyOp, ok?: boolean): unknown =>
    ok === undefined ? { type: 'mlx:passkey', op, phase: 'start' } : { type: 'mlx:passkey', op, phase: 'end', ok };

  it("takes the page world's own message, and MAIN reads what it sends after a structured clone", () => {
    const world = passkeyWorld(() => Promise.resolve(null));
    runInMainWorld({ func: frame.watchPasskeys as (...args: unknown[]) => unknown, args: ['darwin'] }, world.window);
    void world.credentials.get(PASSKEY_ASK);
    const [start] = world.posted;
    const report = frame.acceptPasskeyMessage({ source: self, origin: ORIGIN, data: start?.message }, self, ORIGIN);
    expect(report).toEqual({ op: 'get', phase: 'start' });
    expect(readFramePasskey(structuredClone(report))).toEqual(report);
    const end = frame.acceptPasskeyMessage(
      { source: self, origin: ORIGIN, data: posted('create', false) },
      self,
      ORIGIN,
    );
    expect(end).toEqual({ op: 'create', phase: 'end', ok: false });
    expect(readFramePasskey(structuredClone(end))).toEqual(end);
    expectTypeOf<FramePasskeyCopy>().toEqualTypeOf<FramePasskey>();
    expectTypeOf<PasskeyOpCopy>().toEqualTypeOf<PasskeyOp>();
    expectTypeOf(frame.acceptPasskeyMessage).returns.toEqualTypeOf<FramePasskey | null>();
  });

  it('refuses a message from another window (an iframe) or another origin', () => {
    const iframe = { name: 'ad frame' };
    expect(
      frame.acceptPasskeyMessage({ source: iframe, origin: ORIGIN, data: posted('get') }, self, ORIGIN),
    ).toBeNull();
    expect(
      frame.acceptPasskeyMessage({ source: iframe, origin: 'https://ads.test', data: posted('get') }, self, ORIGIN),
    ).toBeNull();
    expect(
      frame.acceptPasskeyMessage({ source: self, origin: 'https://ads.test', data: posted('get') }, self, ORIGIN),
    ).toBeNull();
    expect(frame.acceptPasskeyMessage({ source: null, origin: ORIGIN, data: posted('get') }, self, ORIGIN)).toBeNull();
  });

  it('refuses any other shape, as MAIN does', () => {
    for (const data of [
      null,
      'mlx:passkey',
      [],
      { op: 'get', phase: 'start' },
      { type: 'mlx:other', op: 'get', phase: 'start' },
      { type: 'mlx:passkey', op: 'store', phase: 'start' },
      { type: 'mlx:passkey', op: 'get', phase: 'middle' },
      { type: 'mlx:passkey', op: 'get', phase: 'start', ok: true },
      { type: 'mlx:passkey', op: 'get', phase: 'end' },
      { type: 'mlx:passkey', op: 'get', phase: 'end', ok: 'yes' },
      { type: 'mlx:passkey', op: 'get', phase: 'start', credential: 'S3CRET' },
      { type: 'mlx:passkey', op: 'get', phase: 'end', ok: true, id: 'cred-1' },
    ]) {
      expect(
        frame.acceptPasskeyMessage({ source: self, origin: ORIGIN, data }, self, ORIGIN),
        JSON.stringify(data),
      ).toBeNull();
    }
    for (const bad of [
      null,
      [],
      { op: 'get' },
      { op: 'get', phase: 'start', ok: true },
      { op: 'get', phase: 'end' },
      { op: 'get', phase: 'end', ok: 1 },
      { op: 'store', phase: 'start' },
      { op: 'get', phase: 'start', type: 'mlx:passkey' },
      { op: 'get', phase: 'end', ok: true, origin: 'https://github.com' },
    ]) {
      expect(readFramePasskey(bad), JSON.stringify(bad)).toBeNull();
    }
  });
});

describe('the passkey gate', () => {
  const start = (op: PasskeyOp = 'get'): FramePasskey => ({ op, phase: 'start' });
  const end = (op: PasskeyOp = 'get', ok = false): FramePasskey => ({ op, phase: 'end', ok });

  it(`tells MAIN a start at most once in ${PASSKEY_REPORT_MS} ms, as MAIN counts them`, () => {
    let now = 1_000;
    const gate = frame.passkeyGate(() => now);
    expect(gate(start())).toBe(true);
    for (let i = 0; i < 1_000; i += 1) expect(gate(start())).toBe(false);
    now += PASSKEY_REPORT_MS - 1;
    expect(gate(start('create'))).toBe(false);
    now += 1;
    expect(gate(start('create'))).toBe(true);
    expect(gate(start())).toBe(false);
  });

  it('tells an end only once every call of its kind settled, and only after a start it told', () => {
    const gate = frame.passkeyGate(() => 0);
    expect(gate(end())).toBe(false);
    // Call A is told. Call B, made while A waits, is refused at once by the browser: its end ends nothing.
    expect(gate(start())).toBe(true);
    expect(gate(start())).toBe(false);
    expect(gate(end())).toBe(false);
    expect(gate(end('create'))).toBe(false);
    expect(gate(end('get', true))).toBe(true);
    expect(gate(end())).toBe(false);
    // A start inside the window is not told, so neither is its end.
    expect(gate(start())).toBe(false);
    expect(gate(end())).toBe(false);
  });

  it('keeps each kind apart: a told start of one kind ends with that kind', () => {
    let now = 0;
    const gate = frame.passkeyGate(() => now);
    expect(gate(start('get'))).toBe(true);
    now += PASSKEY_REPORT_MS;
    expect(gate(start('create'))).toBe(true);
    expect(gate(end('create'))).toBe(true);
    expect(gate(end('get'))).toBe(true);
  });
});

describe('the passkey watch as the frame preload starts it', () => {
  /** The real `frame.cts` in a frame at `origin`, keeping its `message` listeners. */
  function passkeyPage(origin: string) {
    const { electron, sent, mainWorld } = fakeElectron();
    const messages: Array<(event: { source: unknown; origin: string; data: unknown }) => void> = [];
    const document = { readyState: 'loading', addEventListener: () => undefined, querySelectorAll: () => [] };
    const window = {
      location: { origin },
      addEventListener: (
        type: string,
        listener: (event: { source: unknown; origin: string; data: unknown }) => void,
      ) => {
        if (type === 'message') messages.push(listener);
      },
    };
    loadPreload<FramePreload>('frame', { electron, document, window });
    const post = (source: unknown, from: string, data: unknown): void => {
      for (const listener of messages) listener({ source, origin: from, data: structuredClone(data) });
    };
    return {
      window,
      mainWorld,
      post,
      reports: () => sent.filter((one) => one.channel === FRAME_PASSKEY_CHANNEL).map((one) => one.args),
    };
  }

  it('runs the watch once in the page world, with the platform, and tells MAIN what it posts', async () => {
    const page = passkeyPage('https://github.com');
    expect(page.mainWorld).toHaveLength(1);
    const script = page.mainWorld[0]!;
    expect(script.func.name).toBe('watchPasskeys');
    expect(script.args).toEqual([process.platform]);
    const world = passkeyWorld(
      () => Promise.resolve('credential'),
      (data) => page.post(page.window, 'https://github.com', data),
    );
    runInMainWorld(script, world.window);
    await world.credentials.get(PASSKEY_ASK);
    await flush();
    expect(page.reports()).toEqual([[{ op: 'get', phase: 'start' }], [{ op: 'get', phase: 'end', ok: true }]]);
  });

  it('tells MAIN nothing that another frame posts', () => {
    const page = passkeyPage('https://github.com');
    page.post({ name: 'ad frame' }, 'https://ads.test', { type: 'mlx:passkey', op: 'get', phase: 'start' });
    page.post({ name: 'ad frame' }, 'https://github.com', { type: 'mlx:passkey', op: 'get', phase: 'start' });
    page.post(page.window, 'https://github.com', { type: 'mlx:passkey', op: 'get', phase: 'start', note: 'x' });
    expect(page.reports()).toEqual([]);
  });

  it('sends MAIN one start and one end per window however often the page posts', () => {
    vi.useFakeTimers({ toFake: ['performance'] });
    try {
      const page = passkeyPage('https://github.com');
      const flood = (): void => {
        for (let i = 0; i < 5_000; i += 1) {
          page.post(page.window, 'https://github.com', { type: 'mlx:passkey', op: 'get', phase: 'start' });
          page.post(page.window, 'https://github.com', { type: 'mlx:passkey', op: 'get', phase: 'end', ok: false });
        }
      };
      flood();
      const once = [[{ op: 'get', phase: 'start' }], [{ op: 'get', phase: 'end', ok: false }]];
      expect(page.reports()).toEqual(once);
      vi.advanceTimersByTime(PASSKEY_REPORT_MS - 1);
      flood();
      expect(page.reports()).toEqual(once);
      vi.advanceTimersByTime(1);
      flood();
      expect(page.reports()).toEqual([...once, ...once]);
    } finally {
      vi.useRealTimers();
    }
  });

  it('does not end a waiting call when a second one, refused at once, settles', async () => {
    const page = passkeyPage('https://github.com');
    const first = deferred<string>();
    const refusal = new Error('A request is already pending.');
    const answers = [first.promise, Promise.reject(refusal)];
    const world = passkeyWorld(
      () => answers.shift(),
      (data) => page.post(page.window, 'https://github.com', data),
    );
    runInMainWorld(page.mainWorld[0]!, world.window);
    const waiting = world.credentials.get(PASSKEY_ASK);
    await expect(world.credentials.get(PASSKEY_ASK)).rejects.toBe(refusal);
    await flush();
    expect(page.reports()).toEqual([[{ op: 'get', phase: 'start' }]]);
    first.resolve('credential');
    await expect(waiting).resolves.toBe('credential');
    await flush();
    expect(page.reports()).toEqual([[{ op: 'get', phase: 'start' }], [{ op: 'get', phase: 'end', ok: true }]]);
  });
});

/** GitHub's two-factor field (`/sessions/two-factor/app`), as the frame reads it. */
const GITHUB_OTP = field({
  name: 'app_otp',
  id: 'app_totp',
  autocomplete: 'one-time-code',
  label: 'Authentication code',
  placeholder: 'XXXXXX',
});

describe('the focused login field', () => {
  it('names the part a login fill writes into the field, in a login form only', () => {
    expect(frame.focusRole([email(), password()], 0)).toBe('username');
    expect(frame.focusRole([email(), password()], 1)).toBe('password');
    expect(frame.focusRole([password({ autocomplete: 'current-password' })], 0)).toBe('password');
    expect(frame.focusRole([email(), password(), field({ type: 'search', form: 1 })], 2)).toBeNull();
    expect(frame.focusRole([email(), password()], 2)).toBeNull();
    expect(frame.focusRole([email(), newPassword(), newPassword()], 0)).toBeNull();
    expect(frame.focusRole([field({ type: 'search' })], 0)).toBeNull();
    expect(frame.focusRole([email({ getForm: true }), password({ getForm: true })], 1)).toBeNull();
  });

  it('names the field a code fill writes the one-time code into, in a code form only', () => {
    expect(frame.classifyFields([GITHUB_OTP])).toEqual(forms({ code: true }));
    expect(frame.focusRole([GITHUB_OTP], 0)).toBe('code');
    expect(boxes(6).map((_, at) => frame.focusRole(boxes(6), at))).toEqual(Array(6).fill('code'));
    // The fill writes the first code field: a second one, and an email beside it, get nothing.
    const two = [email(), GITHUB_OTP, field({ name: 'otp' })];
    expect(two.map((_, at) => frame.focusRole(two, at))).toEqual([null, 'code', null]);
    const both = [email(), password(), field({ name: 'code' })];
    expect(both.map((_, at) => frame.focusRole(both, at))).toEqual(['username', 'password', 'code']);
    expect(frame.focusRole([field({ name: 'otp', readOnly: true })], 0)).toBeNull();
    expect(frame.focusRole([field({ name: 'otp', getForm: true })], 0)).toBeNull();
    expect(frame.focusRole([field({ name: 'zip_code' })], 0)).toBeNull();
    expect(frame.focusRole(boxes(3), 0)).toBeNull();
  });

  it('reports whole px within the bound, whether it starts the focus, and no box while the field is out of view', () => {
    const at = { x: 10.4, y: 200.6, width: 300.2, height: 31.5 };
    expect(frame.fieldReport('username', true, at, 1280.4, 800, [])).toEqual({
      role: 'username',
      start: true,
      rect: { x: 10, y: 201, width: 300, height: 32 },
      viewport: { width: 1280, height: 800 },
    });
    expect(frame.fieldReport('password', false, { x: -40, y: -10, width: 300, height: 32 }, 1280, 800, [])).toEqual({
      role: 'password',
      start: false,
      rect: { x: -40, y: -10, width: 300, height: 32 },
      viewport: { width: 1280, height: 800 },
    });
    const out = [
      { x: 0, y: -32, width: 300, height: 32 },
      { x: 0, y: 800, width: 300, height: 32 },
      { x: -300, y: 0, width: 300, height: 32 },
      { x: 1280, y: 0, width: 300, height: 32 },
      { x: 0, y: 0, width: 0, height: 32 },
    ];
    for (const box of out) {
      expect(frame.fieldReport('username', false, box, 1280, 800, []), JSON.stringify(box)).toEqual({
        role: 'username',
        start: false,
        rect: null,
        viewport: { width: 1280, height: 800 },
      });
    }
    const huge = frame.fieldReport('username', true, { x: -1e9, y: 10, width: 2e9, height: 0.4 }, 1e7, 1e7, []);
    expect(huge).toEqual({
      role: 'username',
      start: true,
      rect: { x: -FIELD_PX_MAX, y: 10, width: FIELD_PX_MAX, height: 1 },
      viewport: { width: FIELD_PX_MAX, height: FIELD_PX_MAX },
    });
    expect(frame.fieldReport('password', true, { x: 0, y: 0, width: 10, height: 10 }, 0, 0.2, []).viewport).toEqual({
      width: 1,
      height: 1,
    });
    for (const report of [huge, frame.fieldReport('password', false, out[0]!, 1280, 800, [])]) {
      expect(readFrameField(structuredClone(report))).toEqual(report);
    }
  });

  it('shows no box for a field no part of which shows inside every box that clips it', () => {
    const box = { x: 24, y: 300, width: 320, height: 36 };
    const rect = (clips: FieldClip[]) => frame.fieldReport('username', false, box, 1280, 800, clips).rect;
    const all = Number.POSITIVE_INFINITY;
    // A scroller from y 100 to 300: the field just below it shows nowhere; one px in, and its whole box goes.
    expect(rect([{ left: 0, top: 100, right: 600, bottom: 300 }])).toBeNull();
    expect(rect([{ left: 0, top: 100, right: 600, bottom: 301 }])).toEqual(box);
    expect(rect([{ left: -all, top: -all, right: all, bottom: 200 }])).toBeNull();
    expect(rect([{ left: 344, top: -all, right: all, bottom: all }])).toBeNull();
    expect(rect([{ left: 343, top: -all, right: all, bottom: all }])).toEqual(box);
    // Each clip holds a part of the field, but no part is in both.
    const leftPart = { left: 0, top: 0, right: 100, bottom: 800 };
    expect(rect([leftPart, { left: 200, top: 0, right: 1280, bottom: 800 }])).toBeNull();
    expect(rect([leftPart, { left: 50, top: 0, right: 1280, bottom: 800 }])).toEqual(box);
    // Out of the viewport, a clip that holds it shows nothing either.
    expect(frame.fieldReport('username', false, { ...box, y: 900 }, 1280, 800, [leftPart]).rect).toBeNull();
  });

  it('clips a field only by the ancestors on its chain of containing blocks', () => {
    const plain = (over: Partial<ClipAncestor> = {}): ClipAncestor => ({
      position: 'static',
      overflowX: 'visible',
      overflowY: 'visible',
      paint: false,
      holdsFixed: false,
      box: null,
      ...over,
    });
    const scroller = (over: Partial<ClipAncestor> = {}): ClipAncestor =>
      plain({ overflowX: 'auto', overflowY: 'hidden', box: { x: 0, y: 100, width: 600, height: 200 }, ...over });
    const edges = { left: 0, top: 100, right: 600, bottom: 300 };
    const small = { x: 10, y: 10, width: 50, height: 50 };
    const smallEdges = { left: 10, top: 10, right: 60, bottom: 60 };
    const all = Number.POSITIVE_INFINITY;
    expect(frame.fieldClips('static', [plain(), scroller()])).toEqual([edges]);
    expect(frame.fieldClips('relative', [scroller(), scroller({ box: small })])).toEqual([edges, smallEdges]);
    expect(frame.fieldClips('static', [scroller({ overflowX: 'visible' })])).toEqual([
      { left: -all, top: 100, right: all, bottom: 300 },
    ]);
    expect(frame.fieldClips('static', [scroller({ overflowY: 'visible', overflowX: 'clip' })])).toEqual([
      { left: 0, top: -all, right: 600, bottom: all },
    ]);
    expect(frame.fieldClips('static', [scroller({ overflowX: 'visible', overflowY: 'visible' })])).toEqual([]);
    expect(frame.fieldClips('static', [scroller({ overflowX: 'visible', overflowY: 'visible', paint: true })])).toEqual(
      [edges],
    );
    // An absolutely placed field passes the unpositioned ancestors up to its containing block.
    expect(
      frame.fieldClips('absolute', [scroller(), plain({ position: 'relative' }), scroller({ box: small })]),
    ).toEqual([smallEdges]);
    expect(frame.fieldClips('absolute', [scroller({ position: 'sticky' })])).toEqual([edges]);
    expect(frame.fieldClips('absolute', [scroller({ holdsFixed: true })])).toEqual([edges]);
    // A fixed one passes every ancestor up to one that holds fixed boxes.
    const positioned = [scroller(), scroller({ position: 'relative' }), scroller({ position: 'absolute' })];
    expect(frame.fieldClips('fixed', positioned)).toEqual([]);
    expect(frame.fieldClips('fixed', [scroller(), plain({ holdsFixed: true }), scroller({ box: small })])).toEqual([
      smallEdges,
    ]);
    // An ancestor placed absolutely takes the field past the unpositioned ones above it.
    expect(
      frame.fieldClips('static', [
        plain({ position: 'absolute' }),
        scroller(),
        scroller({ position: 'relative', box: small }),
      ]),
    ).toEqual([smallEdges]);
  });

  it('is read by MAIN only as exactly what the frame sends', () => {
    const at = {
      role: 'password',
      start: false,
      rect: { x: 0, y: -5, width: 10, height: 10 },
      viewport: { width: 9, height: 9 },
    };
    expect(readFrameField(at)).toEqual(at);
    expect(readFrameField({ ...at, start: true })).toEqual({ ...at, start: true });
    expect(readFrameField({ ...at, rect: null })).toEqual({ ...at, rect: null });
    expect(readFrameField({ role: null })).toEqual({ role: null });
    const { start: _start, ...noStart } = at;
    const refused: unknown[] = [
      null,
      [],
      'username',
      { role: null, rect: null },
      { role: null, start: true },
      noStart,
      { ...at, start: 1 },
      { ...at, start: 'true' },
      { ...at, start: null },
      { role: 'email', start: true, rect: null, viewport: at.viewport },
      { ...at, value: 'S3CRET' },
      { role: 'username', start: true, rect: null },
      { ...at, rect: { ...at.rect, x: 0.5 } },
      { ...at, rect: { ...at.rect, width: 0 } },
      { ...at, rect: { ...at.rect, y: -FIELD_PX_MAX - 1 } },
      { ...at, rect: { ...at.rect, name: 'password' } },
      { ...at, rect: { x: 0, y: 0, width: 10 } },
      { ...at, viewport: { width: 0, height: 9 } },
      { ...at, viewport: { width: FIELD_PX_MAX + 1, height: 9 } },
      { ...at, viewport: { width: Number.NaN, height: 9 } },
      { ...at, viewport: { width: 9, height: 9, scale: 2 } },
      { ...at, viewport: [9, 9] },
    ];
    for (const value of refused) expect(readFrameField(value), JSON.stringify(value)).toBeNull();
  });

  it('keeps its copies of the field types equal to MAIN', () => {
    expectTypeOf<FieldRoleCopy>().toEqualTypeOf<FieldRole>();
    expectTypeOf<FieldRectCopy>().toEqualTypeOf<FieldRect>();
    expectTypeOf<FieldViewportCopy>().toEqualTypeOf<FieldViewport>();
    expectTypeOf<FrameFieldCopy>().toEqualTypeOf<FrameField>();
    expectTypeOf(frame.fieldReport).returns.toEqualTypeOf<Extract<FrameField, { role: FieldRole }>>();
  });
});

/** What the fake page's `getComputedStyle` gives an element that sets none of it. */
const STYLE = {
  display: 'block',
  position: 'static',
  overflowX: 'visible',
  overflowY: 'visible',
  contain: 'none',
  transform: 'none',
  perspective: 'none',
  filter: 'none',
};

/** An ancestor of the page's inputs, nearest first: its computed style and its border box, `border` px wide. */
interface FakeBlock {
  style?: Partial<typeof STYLE>;
  box?: FieldRect;
  border?: number;
}

/**
 * The real `frame.cts` over a page whose inputs take the focus, move and get typed in: its window is a {@link FakeTarget}
 * that keeps the listeners the preload adds, and it runs each animation frame and resize callback when the test says.
 * Its intersection observers answer whether their field is in the page's view: first after the frame that follows
 * `observe`, as the browser's do, then whenever the test says it changed. The inputs sit in `blocks`, nearest first,
 * then the body.
 */
function fieldPage(
  fields: FieldInfo[],
  {
    readyState = 'complete',
    method = 'post',
    blocks = [] as FakeBlock[],
  }: { readyState?: string; method?: string; blocks?: FakeBlock[] } = {},
) {
  const { electron, sent, listeners } = fakeElectron();
  const form = fakeForm('a', { querySelectorAll: () => [] }, method);
  const documentElement = { localName: 'html', parentElement: null };
  const body = { localName: 'body', parentElement: documentElement };
  const ancestors = blocks.map((block) => {
    const box = block.box ?? { x: 0, y: 0, width: 1280, height: 800 };
    const border = block.border ?? 0;
    const style = { ...STYLE, ...block.style };
    // An inline box has no client area.
    const inline = style.display === 'inline';
    return Object.assign(new FakeTarget(), {
      localName: 'div',
      parentElement: null as unknown,
      computed: style,
      clientLeft: inline ? 0 : border,
      clientTop: inline ? 0 : border,
      clientWidth: inline ? 0 : box.width - 2 * border,
      clientHeight: inline ? 0 : box.height - 2 * border,
      getBoundingClientRect: () => box,
    });
  });
  ancestors.forEach((block, at) => {
    block.parentElement = ancestors[at + 1] ?? body;
  });
  const inputs = fields.map((info) => {
    const input = Object.assign(fakeInput(info), {
      form,
      listening: [],
      parentElement: ancestors[0] ?? body,
      box: { x: 24, y: 300, width: 320, height: 36 },
      /** How often its box was read. */
      boxReads: 0,
      getBoundingClientRect: () => {
        input.boxReads += 1;
        return input.box;
      },
    });
    return input;
  });
  const frames = new Map<number, (time: number) => void>();
  let frameIds = 0;
  /** The time an animation frame runs at (ms): each run of the frames that wait is one 16 ms frame later. */
  let clock = 0;
  const resizes: Array<() => void> = [];
  const observed: unknown[] = [];
  let disconnected = 0;
  class FakeResizeObserver {
    constructor(callback: () => void) {
      resizes.push(callback);
    }
    observe(target: unknown): void {
      observed.push(target);
    }
    disconnect(): void {
      disconnected += 1;
    }
  }
  const mutations: Array<() => void> = [];
  class FakeMutationObserver {
    constructor(callback: () => void) {
      mutations.push(callback);
    }
    observe(): void {}
  }
  /** Each intersection observer the preload made, in order: what it watches, and whether it answered yet. */
  const views: Array<{
    callback: (entries: Array<{ target: unknown; isIntersecting: boolean }>) => void;
    targets: unknown[];
    answered: boolean;
  }> = [];
  let inView = true;
  const answer = (view: (typeof views)[number]): void => {
    view.answered = true;
    view.callback(view.targets.map((target) => ({ target, isIntersecting: inView })));
  };
  class FakeIntersectionObserver {
    readonly #view: (typeof views)[number];
    constructor(callback: (typeof views)[number]['callback'], options?: unknown) {
      expect(options).toBeUndefined();
      this.#view = { callback, targets: [], answered: false };
      views.push(this.#view);
    }
    observe(target: unknown): void {
      this.#view.targets.push(target);
    }
    disconnect(): void {
      this.#view.targets = [];
    }
  }
  let styleReads = 0;
  const loaded: Array<() => void> = [];
  const document = {
    readyState,
    hidden: false,
    activeElement: null as unknown,
    documentElement,
    body,
    addEventListener: (type: string, listener: () => void, options: unknown) => {
      if (type !== 'DOMContentLoaded') return;
      expect(options).toEqual({ once: true });
      loaded.push(listener);
    },
    querySelectorAll: (selector: string) => (selector === 'input' ? inputs : []),
  };
  const window = Object.assign(new FakeTarget(), {
    location: { origin: 'https://github.com' },
    innerWidth: 1280,
    innerHeight: 800,
    getComputedStyle: (element: { computed?: typeof STYLE }) => {
      styleReads += 1;
      return element.computed ?? STYLE;
    },
    requestAnimationFrame: (callback: (time: number) => void) => {
      frameIds += 1;
      frames.set(frameIds, callback);
      return frameIds;
    },
    cancelAnimationFrame: (id: number) => {
      frames.delete(id);
    },
  });
  loadPreload<FramePreload>('frame', {
    electron,
    document,
    window,
    MutationObserver: FakeMutationObserver,
    ResizeObserver: FakeResizeObserver,
    IntersectionObserver: FakeIntersectionObserver,
  });
  const target = (at: number): FakeTarget => inputs[at] as unknown as FakeTarget;
  const event = (type: string, on: unknown, isTrusted = true, bubbles = true) =>
    fakeEvent(type, on, { isTrusted, bubbles, cancelable: false });
  return {
    document,
    inputs,
    ancestors,
    observed,
    disconnected: () => disconnected,
    channels: () => sent.map((one) => one.channel),
    reports: () => sent.filter((one) => one.channel === FRAME_FIELD_CHANNEL).map((one) => one.args[0]),
    /** MAIN's fill reaches the frame. */
    fill(payload: FrameFill): void {
      listeners.get(FRAME_FILL_CHANNEL)?.({}, structuredClone(payload));
    },
    load(): void {
      document.readyState = 'interactive';
      for (const listener of loaded.splice(0)) listener();
    },
    /** The browser moves the focus to the field: it is the active element first, then its `focusin` comes. */
    focus(at: number): void {
      document.activeElement = inputs[at];
      dispatch([window, target(at)], event('focusin', inputs[at]));
    },
    /** A `focusin` at the field that leaves the active element as it is: the page's own, unless `isTrusted`. */
    focusEvent(at: number, isTrusted = false): void {
      dispatch([window, target(at)], event('focusin', inputs[at], isTrusted));
    },
    blur(at: number): void {
      dispatch([window, target(at)], event('focusout', inputs[at]));
      document.activeElement = null;
    },
    /** The frame loses the focus, as when the app takes it: the field's own blur, then the window's. */
    frameBlur(at: number): void {
      dispatch([window, target(at)], event('focusout', inputs[at]));
      dispatch([window], event('blur', window, true, false));
    },
    /** The frame gets the focus back: the window's, then the field's own. */
    frameFocus(at: number): void {
      document.activeElement = inputs[at];
      dispatch([window], event('focus', window, true, false));
      dispatch([window, target(at)], event('focusin', inputs[at]));
    },
    press(at: number, isTrusted = true): void {
      dispatch([window, target(at)], event('pointerdown', inputs[at], isTrusted));
    },
    type(at: number, isTrusted = true): void {
      dispatch([window, target(at)], event('input', inputs[at], isTrusted));
    },
    key(at: number, key: string, isTrusted = true): void {
      dispatch([window, target(at)], Object.assign(event('keydown', inputs[at], isTrusted), { key }));
    },
    scroll(): void {
      dispatch([window], event('scroll', window, true, false));
    },
    /** A scroll of the block `at` of the page: fired at it, not bubbling. */
    scrollBlock(at: number): void {
      const block = ancestors[at];
      if (block === undefined) throw new Error('no such block');
      dispatch([window, block], event('scroll', block, true, false));
    },
    resize(): void {
      dispatch([window], event('resize', window, true, false));
    },
    hide(): void {
      dispatch([window], event('pagehide', window, true, false));
    },
    observerFires(): void {
      for (const callback of resizes) callback();
    },
    /** A transition or an animation of an element of the page (the first input) starts or ends: fired at it. */
    moves(type: string): void {
      dispatch([window, target(0)], event(type, inputs[0]));
    },
    /** The page changed what the scan reads: the mutation observer hears it, then the scan runs 300 ms later. */
    changed(): void {
      for (const callback of mutations) callback();
      vi.advanceTimersByTime(300);
    },
    pendingFrames: () => frames.size,
    /** Runs the animation frames that wait; then, unless `answers` is false, the observers that did not answer yet do. */
    runFrames(answers = true): void {
      clock += 16;
      const due = [...frames.values()];
      frames.clear();
      for (const callback of due) callback(clock);
      if (answers) for (const view of views) if (!view.answered && view.targets.length > 0) answer(view);
    },
    /** Runs animation frames for `ms`, while any waits. */
    idle(ms: number): void {
      const until = clock + ms;
      while (clock < until && frames.size > 0) this.runFrames();
    },
    styleReads: () => styleReads,
    /** What each intersection observer watches now, in the order the preload made them. */
    watched: () => views.map((view) => view.targets),
    /** Whether the field is in the page's view changes: each observer that answered and watches it answers now. */
    intersect(shows: boolean): void {
      inView = shows;
      for (const view of views) if (view.answered && view.targets.length > 0) answer(view);
    },
    /** Observer `at` answers whatever it watches now: a callback the browser queued before its disconnect. */
    staleAnswer(at: number, shows: boolean): void {
      views[at]?.callback(inputs.map((input) => ({ target: input, isIntersecting: shows })));
    },
    /** The document is hidden or shows again, as the browser says it. */
    setHidden(hidden: boolean): void {
      document.hidden = hidden;
      dispatch([window], event('visibilitychange', document, true, true));
    },
  };
}

/** A focus's first report, of the username field where the fake page puts it. */
const AT = {
  role: 'username',
  start: true,
  rect: { x: 24, y: 300, width: 320, height: 36 },
  viewport: { width: 1280, height: 800 },
};
const PASSWORD_AT = { ...AT, role: 'password' };
/** A later report of the same focus. */
const movedTo = (rect: FieldRect | null) => ({ ...AT, start: false, rect });

describe('the focused field report as the page runs', () => {
  it('tells where the focused field is at the next animation frame, again once per frame as it moves, and never its value', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    expect(page.reports()).toEqual([]);
    page.runFrames();
    expect(page.reports()).toEqual([AT]);
    expect(page.observed).toEqual([page.inputs[0], page.document.documentElement]);
    page.inputs[0]!.box = { x: 24, y: 250, width: 320, height: 36 };
    page.scroll();
    page.scroll();
    page.resize();
    page.observerFires();
    expect(page.pendingFrames()).toBe(1);
    expect(page.reports()).toHaveLength(1);
    page.runFrames();
    const moved = movedTo({ ...AT.rect, y: 250 });
    expect(page.reports()).toEqual([AT, moved]);
    page.scroll();
    page.runFrames();
    expect(page.reports()).toEqual([AT, moved]);
    page.inputs[0]!.box = { x: 24, y: 900, width: 320, height: 36 };
    page.observerFires();
    page.runFrames();
    expect(page.reports().at(-1)).toEqual(movedTo(null));
    for (const report of page.reports()) {
      expect(readFrameField(structuredClone(report))).toEqual(report);
      expect(Object.keys(report as object).sort()).toEqual(['rect', 'role', 'start', 'viewport']);
    }
    expect(page.inputs.map((input) => input.reads)).toEqual([0, 0]);
  });

  it('tells that no field has the focus once the field loses it, and stops reporting', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    page.scroll();
    page.blur(0);
    expect(page.pendingFrames()).toBe(0);
    expect(page.disconnected()).toBe(1);
    page.focus(1);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }, PASSWORD_AT]);
    // Another field's blur ends nothing.
    page.blur(0);
    expect(page.reports()).toHaveLength(3);
    page.hide();
    expect(page.reports().at(-1)).toEqual({ role: null });
    page.scroll();
    page.runFrames();
    expect(page.reports()).toHaveLength(4);
  });

  it('tells about no field outside a login form or a code form', () => {
    for (const [fields, method] of [
      [[email(), newPassword(), newPassword()], 'post'],
      [boxes(3), 'post'],
      [[field({ type: 'search' })], 'post'],
      [[email(), password()], 'get'],
      [[GITHUB_OTP], 'get'],
    ] as const) {
      const page = fieldPage([...fields], { method });
      for (let at = 0; at < page.inputs.length; at += 1) {
        page.focus(at);
        page.runFrames();
      }
      expect(page.reports(), JSON.stringify(fields)).toEqual([]);
    }
  });

  it('ends at the first trusted input or Escape in the field, and tells again only at a new focus', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    page.type(0, false);
    page.key(0, 'Escape', false);
    page.key(0, 'Enter');
    page.type(1);
    expect(page.reports()).toEqual([AT]);
    page.type(0);
    expect(page.reports()).toEqual([AT, { role: null }]);
    page.type(0);
    page.scroll();
    page.runFrames();
    page.blur(0);
    expect(page.reports()).toEqual([AT, { role: null }]);
    page.focus(0);
    page.runFrames();
    page.key(0, 'Escape');
    page.key(0, 'Escape');
    expect(page.reports()).toEqual([AT, { role: null }, AT, { role: null }]);
    // A focus that ends before its frame is never told, its end neither.
    page.focus(1);
    page.type(1);
    page.runFrames();
    expect(page.reports()).toHaveLength(4);
  });

  it('keeps quiet when the field gets the focus back with its frame, and a press in the page makes the next focus new', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    page.frameBlur(0);
    page.frameFocus(0);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }]);
    page.frameBlur(0);
    page.press(0, false);
    page.frameFocus(0);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }]);
    page.frameBlur(0);
    page.press(0);
    page.focus(0);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }, AT]);
    // Another field than the one that had it is a new focus too.
    page.frameBlur(0);
    page.frameFocus(1);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }, AT, { role: null }, PASSWORD_AT]);
  });

  it("starts no focus at the field the frame's fill focused, at once or once the frame has the focus back", () => {
    const codeAt = { ...AT, role: 'code' };
    // The frame has the focus: the browser moves it inside the fill.
    const page = fieldPage([GITHUB_OTP]);
    page.inputs[0]!.focus = () => page.focus(0);
    page.fill(codeFill('482913'));
    page.runFrames();
    expect(page.channels()).toContain(FRAME_FILLED_CHANNEL);
    expect(page.reports()).toEqual([]);
    page.blur(0);
    page.focus(0);
    page.runFrames();
    expect(page.reports()).toEqual([codeAt]);

    // The app holds the focus: the browser tells the fill's focus once the frame gets it back.
    const later = fieldPage([GITHUB_OTP]);
    later.fill(codeFill('482913'));
    later.frameFocus(0);
    later.runFrames();
    expect(later.reports()).toEqual([]);
    later.blur(0);
    later.focus(0);
    later.runFrames();
    expect(later.reports()).toEqual([codeAt]);

    // A focus at another field first, a press in the page, or the field's blur before its focus came, makes the next
    // focus at it new.
    const moved = fieldPage([email(), password()]);
    moved.fill(fillOf());
    moved.frameFocus(0);
    moved.runFrames();
    moved.blur(0);
    moved.focus(1);
    moved.runFrames();
    expect(moved.reports()).toEqual([AT, { role: null }, PASSWORD_AT]);
    const pressed = fieldPage([GITHUB_OTP]);
    pressed.fill(codeFill('482913'));
    pressed.press(0);
    pressed.focus(0);
    pressed.runFrames();
    expect(pressed.reports()).toEqual([codeAt]);
    const kept = fieldPage([GITHUB_OTP]);
    kept.focus(0);
    kept.runFrames();
    kept.fill(codeFill('482913'));
    kept.blur(0);
    kept.focus(0);
    kept.runFrames();
    expect(kept.reports()).toEqual([codeAt, { role: null }, codeAt]);
  });

  it('waits for the document to load, after its forms report, then tells about the field focused before', () => {
    const page = fieldPage([email(), password()], { readyState: 'loading' });
    page.focus(1);
    page.runFrames();
    expect(page.reports()).toEqual([]);
    page.load();
    page.runFrames();
    expect(page.reports()).toEqual([PASSWORD_AT]);
    expect(page.channels()).toEqual([FRAME_FORMS_CHANNEL, FRAME_FIELD_CHANNEL]);
  });

  it('tells no focus the page fakes, nor one at a field that is not the active element, nor the same focus twice', () => {
    const page = fieldPage([email(), password()]);
    page.focusEvent(0);
    page.document.activeElement = page.inputs[0];
    page.focusEvent(0);
    page.focusEvent(1, true);
    for (let turn = 0; turn < 100; turn += 1) page.focusEvent(turn % 2);
    expect(page.pendingFrames()).toBe(0);
    page.runFrames();
    expect(page.reports()).toEqual([]);
    page.focus(0);
    page.runFrames();
    for (let turn = 0; turn < 100; turn += 1) page.focusEvent(turn % 2);
    page.focusEvent(0, true);
    page.runFrames();
    expect(page.reports()).toEqual([AT]);
    // The page's own focus event does not make the field that had the focus when the frame lost it new again.
    page.frameBlur(0);
    page.focusEvent(0);
    page.frameFocus(0);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }]);
  });

  it('tells at most one end and one start per animation frame, however fast the page moves the focus', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    for (let turn = 0; turn < 100; turn += 1) {
      page.blur(turn % 2);
      page.focus((turn + 1) % 2);
    }
    expect(page.reports()).toEqual([AT, { role: null }]);
    expect(page.pendingFrames()).toBe(0);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }, AT]);
  });

  it('shows no box once the field scrolls out of a block that clips it, and tells so at the next frame', () => {
    // A scroller from y 100 to 300 with a 10 px border, in an inline box that clips nothing, in a plain block.
    const page = fieldPage([email(), password()], {
      blocks: [
        {
          style: { overflowY: 'auto', overflowX: 'hidden' },
          box: { x: 0, y: 100, width: 600, height: 200 },
          border: 10,
        },
        { style: { display: 'inline', overflowX: 'hidden', overflowY: 'hidden' } },
        {},
      ],
    });
    const at = { x: 24, y: 150, width: 320, height: 36 };
    page.inputs[0]!.box = at;
    page.focus(0);
    page.runFrames();
    expect(page.reports()).toEqual([{ ...AT, rect: at }]);
    // Under the scroller's border, in the viewport: nothing of it shows.
    page.inputs[0]!.box = { ...at, y: 292 };
    page.scrollBlock(0);
    expect(page.pendingFrames()).toBe(1);
    page.runFrames();
    expect(page.reports().at(-1)).toEqual(movedTo(null));
    page.inputs[0]!.box = { ...at, y: 280 };
    page.scrollBlock(0);
    page.runFrames();
    expect(page.reports().at(-1)).toEqual(movedTo({ ...at, y: 280 }));
    expect(page.reports()).toHaveLength(3);
  });

  it('lets a fixed field pass the blocks that clip only what flows in them', () => {
    const page = fieldPage([email(), password()], {
      blocks: [{ style: { overflowY: 'hidden' }, box: { x: 0, y: 0, width: 600, height: 100 } }],
    });
    Object.assign(page.inputs[0]!, { computed: { ...STYLE, position: 'fixed' } });
    page.focus(0);
    page.runFrames();
    expect(page.reports()).toEqual([AT]);
    page.blur(0);
    page.focus(1);
    page.runFrames();
    expect(page.reports().at(-1)).toEqual({ ...PASSWORD_AT, rect: null });
  });

  it('tells a move that no scroll, resize or size change signals, at one box read per animation frame while it holds still', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    expect(page.reports()).toEqual([AT]);
    const input = page.inputs[0]!;
    const reads = input.boxReads;
    const styles = page.styleReads();
    page.runFrames();
    page.runFrames();
    expect(input.boxReads - reads).toBe(2);
    expect(page.styleReads()).toBe(styles);
    expect(page.reports()).toEqual([AT]);
    // A login modal slides into place by a transform after the focus: only the field's box tells.
    input.box = { ...AT.rect, y: 120 };
    page.runFrames();
    expect(page.reports()).toEqual([AT, movedTo({ ...AT.rect, y: 120 })]);
    page.runFrames();
    expect(page.reports()).toHaveLength(2);
  });

  it('looks no more once the focus ends, nor while the document is hidden, and looks again once it shows', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    expect(page.pendingFrames()).toBe(1);
    page.blur(0);
    expect(page.pendingFrames()).toBe(0);
    page.inputs[0]!.box = { ...AT.rect, y: 120 };
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }]);
    page.inputs[0]!.box = AT.rect;
    page.focus(0);
    page.runFrames();
    page.setHidden(true);
    expect(page.pendingFrames()).toBe(0);
    page.inputs[0]!.box = { ...AT.rect, y: 120 };
    page.scroll();
    page.resize();
    page.observerFires();
    page.setHidden(true);
    expect(page.pendingFrames()).toBe(0);
    page.setHidden(false);
    page.setHidden(false);
    expect(page.pendingFrames()).toBe(1);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }, AT, movedTo({ ...AT.rect, y: 120 })]);
    // A focus that comes while the document is hidden looks once it shows.
    page.blur(0);
    page.setHidden(true);
    page.focus(1);
    expect(page.pendingFrames()).toBe(0);
    page.setHidden(false);
    page.runFrames();
    expect(page.reports().at(-1)).toEqual(PASSWORD_AT);
  });

  it('makes the first report wait for the answer of whether the field is in view, and one out of view starts with no box', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames(false);
    page.runFrames(false);
    expect(page.reports()).toEqual([]);
    page.runFrames();
    expect(page.reports()).toEqual([AT]);
    expect(page.watched()).toEqual([[page.inputs[0]]]);
    page.blur(0);
    expect(page.watched()).toEqual([[]]);
    page.intersect(false);
    page.focus(1);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }, { ...PASSWORD_AT, rect: null }]);
  });

  it('shows no box at once while the field is out of the page view through the frames that hold this one, and again once it is back', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    // The outer page scrolls this frame away: no scroll reaches it and its animation frames may stop, only the answer comes.
    page.intersect(false);
    expect(page.reports()).toEqual([AT, movedTo(null)]);
    page.inputs[0]!.box = { ...AT.rect, y: 120 };
    page.scroll();
    page.runFrames();
    expect(page.reports()).toHaveLength(2);
    page.intersect(true);
    expect(page.reports()).toEqual([AT, movedTo(null), movedTo({ ...AT.rect, y: 120 })]);
    page.intersect(true);
    page.runFrames();
    expect(page.reports()).toHaveLength(3);
  });

  it('drops an answer about a focus that ended, one that ended before it was told too', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    page.blur(0);
    expect(page.reports()).toEqual([AT, { role: null }]);
    // The browser may run a callback it queued before the disconnect.
    page.staleAnswer(0, true);
    page.staleAnswer(0, false);
    expect(page.reports()).toEqual([AT, { role: null }]);
    page.focus(1);
    page.runFrames();
    page.staleAnswer(0, false);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }, PASSWORD_AT]);
    page.blur(1);
    page.focus(0);
    page.blur(0);
    page.staleAnswer(2, true);
    page.runFrames();
    expect(page.reports()).toEqual([AT, { role: null }, PASSWORD_AT, { role: null }]);
  });

  it('tells the field a code fill writes the one-time code into, a code field or a split box, as a login field', () => {
    const page = fieldPage([GITHUB_OTP]);
    page.focus(0);
    page.runFrames();
    page.inputs[0]!.box = { ...AT.rect, y: 120 };
    page.scroll();
    page.runFrames();
    page.blur(0);
    const code = { ...AT, role: 'code' };
    expect(page.reports()).toEqual([code, { ...code, start: false, rect: { ...AT.rect, y: 120 } }, { role: null }]);
    for (const report of page.reports()) expect(readFrameField(structuredClone(report))).toEqual(report);
    const split = fieldPage(boxes(6));
    split.focus(3);
    split.runFrames();
    expect(split.reports()).toEqual([code]);
  });

  describe('a page change', () => {
    beforeEach(() => {
      vi.useFakeTimers();
    });
    afterEach(() => {
      vi.useRealTimers();
    });

    it('tells a focused field from the scan that made it one a fill writes, and that it is gone from the one that made it none', () => {
      // The page focuses the username, then shows the password field.
      const page = fieldPage([email(), password({ visible: false })]);
      const shown = page.inputs[1]!.info;
      page.focus(0);
      page.runFrames();
      expect(page.reports()).toEqual([]);
      shown.visible = true;
      page.changed();
      expect(page.channels()).toEqual([FRAME_FORMS_CHANNEL, FRAME_FORMS_CHANNEL]);
      page.runFrames();
      expect(page.reports()).toEqual([AT]);
      shown.visible = false;
      page.changed();
      expect(page.reports()).toEqual([AT, { role: null }]);
      shown.visible = true;
      page.changed();
      page.runFrames();
      expect(page.reports()).toEqual([AT, { role: null }, AT]);
      // A scan that changes nothing for the field tells nothing.
      page.changed();
      page.runFrames();
      expect(page.reports()).toHaveLength(3);
    });

    it('starts no field the person ended, left or never focused', () => {
      const page = fieldPage([email(), password({ visible: false })]);
      const shown = page.inputs[1]!.info;
      shown.visible = true;
      page.focus(0);
      page.runFrames();
      page.key(0, 'Escape');
      shown.visible = false;
      page.changed();
      shown.visible = true;
      page.changed();
      page.runFrames();
      expect(page.reports()).toEqual([AT, { role: null }]);
      // Focused before the password showed, then left.
      shown.visible = false;
      page.changed();
      page.blur(0);
      page.focus(0);
      page.document.activeElement = page.inputs[1];
      shown.visible = true;
      page.changed();
      page.runFrames();
      expect(page.reports()).toHaveLength(2);
      // The page's own focus event at the username.
      const faked = fieldPage([email(), password({ visible: false })]);
      faked.document.activeElement = faked.inputs[0];
      faked.focusEvent(0);
      faked.inputs[1]!.info.visible = true;
      faked.changed();
      faked.runFrames();
      expect(faked.reports()).toEqual([]);
    });

    it('starts no field the page made one while the app holds the focus, nor once the frame gets it back', () => {
      const page = fieldPage([email(), password({ visible: false })]);
      page.focus(0);
      // The key menu or a sheet takes the focus; the field stays the document's active element.
      page.frameBlur(0);
      page.inputs[1]!.info.visible = true;
      page.changed();
      page.runFrames();
      expect(page.reports()).toEqual([]);
      page.frameFocus(0);
      page.changed();
      page.runFrames();
      expect(page.reports()).toEqual([]);
    });

    it('starts a code field the page made one, as a login field', () => {
      const page = fieldPage([field({ name: 'otp', visible: false }), field({ name: 'otp', id: 'second' })]);
      page.focus(1);
      page.runFrames();
      expect(page.reports()).toEqual([{ ...AT, role: 'code' }]);
      // The first code field shows: the fill now writes that one, not the focused one.
      page.inputs[0]!.info.visible = true;
      page.changed();
      expect(page.reports()).toEqual([{ ...AT, role: 'code' }, { role: null }]);
    });
  });

  it(`looks no more once the box held still for ${LOOK_IDLE_MS} ms, until a scroll, a resize, a size change, a transition or an animation wakes it`, () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    expect(page.reports()).toEqual([AT]);
    const input = page.inputs[0]!;
    page.idle(LOOK_IDLE_MS - 32);
    expect(page.pendingFrames()).toBe(1);
    page.idle(64);
    expect(page.pendingFrames()).toBe(0);
    const wakers: Array<[string, () => void]> = [
      ['scroll', () => page.scroll()],
      ['resize', () => page.resize()],
      ['size change', () => page.observerFires()],
      ...['transitionstart', 'transitionend', 'animationstart', 'animationend'].map((type): [string, () => void] => [
        type,
        () => page.moves(type),
      ]),
    ];
    let y = AT.rect.y;
    for (const [name, wake] of wakers) {
      y -= 10;
      input.box = { ...AT.rect, y };
      const reads = input.boxReads;
      page.runFrames();
      expect(input.boxReads, name).toBe(reads);
      wake();
      expect(page.pendingFrames(), name).toBe(1);
      page.runFrames();
      expect(page.reports().at(-1), name).toEqual(movedTo({ ...AT.rect, y }));
      page.idle(LOOK_IDLE_MS + 32);
      expect(page.pendingFrames(), name).toBe(0);
    }
    // A field that keeps moving keeps the looks awake.
    for (let at = 0; at < 120; at += 1) {
      input.box = { ...AT.rect, y: at };
      if (at === 0) page.scroll();
      page.runFrames();
      expect(page.pendingFrames()).toBe(1);
    }
    expect(page.reports().at(-1)).toEqual(movedTo({ ...AT.rect, y: 119 }));
  });

  it('looks at no box while the field is out of the page view, and from its answer that it is back', () => {
    const page = fieldPage([email(), password()]);
    page.focus(0);
    page.runFrames();
    page.intersect(false);
    expect(page.pendingFrames()).toBe(0);
    const input = page.inputs[0]!;
    const reads = input.boxReads;
    input.box = { ...AT.rect, y: 120 };
    page.scroll();
    page.resize();
    page.observerFires();
    page.moves('transitionstart');
    page.setHidden(true);
    page.setHidden(false);
    expect(page.pendingFrames()).toBe(0);
    page.runFrames();
    expect(input.boxReads).toBe(reads);
    page.intersect(true);
    expect(page.reports().at(-1)).toEqual(movedTo({ ...AT.rect, y: 120 }));
    expect(page.pendingFrames()).toBe(1);
  });
});
