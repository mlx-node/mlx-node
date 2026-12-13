/**
 * Pure rules of Sign in with 1Password in Peek (`ui/src/lib/peek-signin-view.ts`): when the key button shows and what
 * it is called, the picker and its search, which frame a login fills, every sheet text, the line under the toolbar in
 * every phase, and how a fill's answer moves the sheet. Also the pane's key for the key menu, and the sheet for a page
 * that asks for a passkey on each system.
 */

import { readFileSync } from 'node:fs';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { PASSWORD_UPDATE_ENABLED as HOST_PASSWORD_UPDATE_ENABLED } from '../src/onepassword/peek-types.js';
import { INTEGRATIONS } from '../ui/src/lib/integrations-strings.js';
import { BOOK_USERNAMES_MAX } from '../ui/src/lib/onepassword-types.js';
import {
  cancelOutFills,
  chooseCodeFrame,
  chooseFrame,
  chosenVault,
  clearsCancelledFill,
  codeFillText,
  codeForm,
  codeRideAfter,
  codeText,
  flowKey,
  formGone,
  HINT_ROWS_MAX,
  hintModel,
  foundKey,
  foundLogin,
  keyButtonModel,
  makeHeld,
  makeRowStep,
  makeTarget,
  matchOrigins,
  menuCodeForm,
  menuFocusesRow,
  neverHold,
  type NoticeKnown,
  noticeModel,
  offerTakesLine,
  type OutFill,
  passkeyAsked,
  passkeyKey,
  passkeySheetModel,
  PEEK_FILL_CALL_MS,
  PEEK_SAVE_CALL_MS,
  pickerModel,
  retryForm,
  ridesGrant,
  sameForm,
  sameSignUpMenu,
  saveAfter,
  type SaveLine,
  saveNoticeModel,
  saveVaultChoices,
  searchModel,
  searchOrigin,
  searchUsernameAsks,
  searchWithUsernames,
  sendOutFill,
  settleOutFill,
  sheetAfter,
  sheetModel,
  sheetTab,
  signUpForm,
  signUpMenuModel,
} from '../ui/src/lib/peek-signin-view.js';
import {
  isPeekCode,
  PASSWORD_UPDATE_ENABLED,
  PEEK_MATCH_ORIGINS_MAX,
  type PeekCode,
  type PeekFieldAt,
  type PeekFlow,
  type PeekForm,
  type PeekLogin,
  type PeekMatch,
  type PeekOffer,
  type PeekPasskey,
  type PeekSaveVault,
  type PeekSearchResult,
  type PeekSnapshot,
  type PeekTyped,
} from '../ui/src/lib/peek-types.js';
import { keyCommand, type KeyPress } from '../ui/src/lib/web-commands.js';
import { WEB, withKeys } from '../ui/src/lib/web-strings.js';

const MAIN = 'https://console.example.com';

function form(over: Partial<PeekForm> = {}): PeekForm {
  return { frame: 'f1', origin: MAIN, host: 'console.example.com', kind: 'login', top: true, getForm: false, ...over };
}

function snap(over: Partial<PeekSnapshot> = {}): PeekSnapshot {
  return {
    guest: 7,
    mainOrigin: MAIN,
    fillable: true,
    forms: [form()],
    flow: null,
    passkey: null,
    typed: null,
    ...over,
  };
}

function login(over: Partial<PeekLogin> = {}): PeekLogin {
  return {
    id: 'b1',
    title: 'Example Cloud',
    username: 'alex@example.com',
    vault: 'Personal',
    methods: { password: true, otp: true, passkey: false },
    origins: [MAIN],
    missing: false,
    ...over,
  };
}

function match(logins: PeekLogin[], enabled = true): PeekMatch {
  return { enabled, logins };
}

const ALL_CODES: PeekCode[] = [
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
  'off',
  'no-guest',
  'no-frame',
  'frame-moved',
  'no-form',
  'get-form',
  'no-grant',
  'cancelled',
];

afterEach(() => {
  vi.useRealTimers();
});

describe('the origins a page asks to match', () => {
  it('names the main origin, then each form origin once', () => {
    const s = snap({
      forms: [form(), form({ frame: 'f2', origin: 'https://id.example.com', host: 'id.example.com', top: false })],
    });
    expect(matchOrigins(s)).toEqual([MAIN, 'https://id.example.com']);
  });

  it('asks nothing for a page that may not be filled, and skips a missing main origin', () => {
    expect(matchOrigins(snap({ fillable: false }))).toEqual([]);
    expect(matchOrigins(snap({ mainOrigin: null }))).toEqual([MAIN]);
    expect(matchOrigins(snap({ mainOrigin: null, forms: [] }))).toEqual([]);
  });

  it('asks about at most as many origins as the route takes', () => {
    const forms = Array.from({ length: 40 }, (_, i) =>
      form({ frame: `f${i}`, origin: `https://s${i}.example.com`, host: `s${i}.example.com`, top: false }),
    );
    const origins = matchOrigins(snap({ forms }));
    expect(origins).toHaveLength(PEEK_MATCH_ORIGINS_MAX);
    expect(origins[0]).toBe(MAIN);
  });
});

describe('the key button', () => {
  it('shows only when Peek may fill, the page may be filled, and it has a login form or a book login matches', () => {
    const one = [login()];
    expect(keyButtonModel(null, match(one)).visible).toBe(false);
    expect(keyButtonModel(snap(), null).visible).toBe(false);
    expect(keyButtonModel(snap(), match(one, false)).visible).toBe(false);
    // FillStates cell 7: a page that is not https has no key button.
    expect(keyButtonModel(snap({ fillable: false }), match(one)).visible).toBe(false);
    expect(keyButtonModel(snap(), match([]))).toEqual({ visible: true, dot: false, label: 'Sign in with 1Password' });
    expect(keyButtonModel(snap({ forms: [] }), match(one))).toEqual({
      visible: true,
      dot: true,
      label: 'Sign in with 1Password, 1 login for this site',
    });
    expect(keyButtonModel(snap({ forms: [] }), match([])).visible).toBe(false);
    expect(keyButtonModel(snap({ forms: [form({ kind: 'code' })] }), match([])).visible).toBe(false);
  });

  it('counts the logins for the site in its name, and dots only a match it shows', () => {
    const three = [login(), login({ id: 'b2' }), login({ id: 'b3' })];
    expect(keyButtonModel(snap(), match(three))).toEqual({
      visible: true,
      dot: true,
      label: 'Sign in with 1Password, 3 logins for this site',
    });
    expect(keyButtonModel(snap({ fillable: false }), match(three)).dot).toBe(false);
  });
});

describe('the picker', () => {
  it('lists each book login with its tile, username and vault, and methods', () => {
    const model = pickerModel(
      snap(),
      match([
        login(),
        login({ id: 'b2', title: 'ops', username: null, methods: { password: true, otp: false, passkey: false } }),
        login({ id: 'b3', title: '  ', username: 'root', methods: { password: false, otp: true, passkey: false } }),
        login({ id: 'b4', title: 'Keys', methods: { password: false, otp: false, passkey: true } }),
      ]),
    );
    expect(model.header).toBe('Sign in to console.example.com');
    expect(model.empty).toBeNull();
    expect(model.rows).toEqual([
      {
        id: 'b1',
        letter: 'E',
        title: 'Example Cloud',
        line: 'alex@example.com · Personal',
        methods: 'Password, code',
        missing: false,
      },
      { id: 'b2', letter: 'O', title: 'ops', line: 'Personal', methods: 'Password', missing: false },
      { id: 'b3', letter: '?', title: '  ', line: 'root · Personal', methods: 'Code', missing: false },
      { id: 'b4', letter: 'K', title: 'Keys', line: 'alex@example.com · Personal', methods: '', missing: false },
    ]);
    expect(model.searchAll).toBe('Search all of 1Password');
  });

  it('dims a login 1Password no longer has, with no methods (FillStates cell 6)', () => {
    expect(pickerModel(snap(), match([login({ missing: true })])).rows).toEqual([
      { id: 'b1', letter: 'E', title: 'Example Cloud', line: 'Not found in 1Password', methods: '', missing: true },
    ]);
  });

  it('says so when no book login fits (FillStates cell 1)', () => {
    expect(pickerModel(snap(), match([])).empty).toEqual({
      text: 'No login for console.example.com in your Password book.',
      hint: 'After you sign in by hand, Portato offers to save the login.',
    });
  });

  it('names the page by its host, or by its first form when the main origin is unreadable', () => {
    expect(pickerModel(snap({ mainOrigin: 'https://localhost:3000' }), match([])).header).toBe('Sign in to localhost');
    expect(pickerModel(snap({ mainOrigin: 'not an origin' }), match([])).header).toBe('Sign in to console.example.com');
    expect(pickerModel(snap({ mainOrigin: null, forms: [] }), match([])).header).toBe('Sign in to ');
  });
});

describe('the frame a login fills', () => {
  const frame = form({ frame: 'f2', origin: 'https://id.example.com', host: 'id.example.com', top: false });

  it('takes a login form at an origin the login matches, the top frame first', () => {
    const s = snap({ forms: [frame, form()] });
    expect(chooseFrame(s, login({ origins: [MAIN, frame.origin] }))).toEqual(form());
    expect(chooseFrame(s, login({ origins: [frame.origin] }))).toEqual(frame);
    expect(chooseFrame(s, login({ origins: ['https://other.example'] }))).toBeNull();
  });

  it('never picks a code or sign-up form', () => {
    const s = snap({ forms: [form({ kind: 'code' }), form({ kind: 'signup' })] });
    expect(chooseFrame(s, login())).toBeNull();
  });

  it('tells the same form, a form gone from the page, and the frame Try again fills', () => {
    expect(sameForm(form(), form())).toBe(true);
    expect(sameForm(form(), form({ origin: 'https://evil.example' }))).toBe(false);
    expect(sameForm(form(), form({ frame: 'f9' }))).toBe(false);
    expect(sameForm(null, form())).toBe(false);
    expect(formGone(snap(), form())).toBe(false);
    expect(formGone(snap({ forms: [] }), form())).toBe(true);
    expect(formGone(null, form())).toBe(true);

    expect(retryForm(snap(), login(), form())).toEqual({ form: form(), send: true });
    // The frame now shows another origin: back to asking about the new one.
    const moved = form({ origin: 'https://login.example.com', host: 'login.example.com' });
    expect(retryForm(snap({ forms: [moved] }), login({ origins: [moved.origin] }), form())).toEqual({
      form: moved,
      send: false,
    });
    expect(retryForm(snap({ forms: [] }), login(), form())).toEqual({ form: null, send: false });
    expect(retryForm(null, login(), form())).toEqual({ form: null, send: false });
    expect(retryForm(snap(), login(), null)).toEqual({ form: form(), send: false });
  });
});

describe('the sheet', () => {
  it('asks to fill the email, password and code on the form host (PeekSignIn board)', () => {
    expect(sheetModel(snap(), login(), form(), 'asking', null, 'mac')).toEqual({
      title: 'Fill this sign-in?',
      item: { letter: 'E', title: 'Example Cloud', line: 'alex@example.com', dimmed: false },
      body: [
        'Portato fills the email and password on ',
        { strong: 'console.example.com' },
        ', and the one-time code if the next page asks within 2 minutes.',
      ],
      note: '1Password may ask for Touch ID.',
      waiting: null,
      error: null,
      primary: 'Fill',
      cancel: 'Cancel',
    });
    expect(sheetModel(snap(), login(), form(), 'asking', null, 'windows').note).toBe(
      '1Password may ask for Windows Hello.',
    );
    expect(sheetModel(snap(), login(), form(), 'asking', null, 'linux').note).toBe(
      '1Password may ask for system authentication.',
    );
  });

  it('says username for a username with no @, password alone with none, and drops the code with no code', () => {
    const body = (one: PeekLogin) => sheetModel(snap(), one, form(), 'asking', null, 'mac').body;
    expect(body(login({ username: 'alex' }))[0]).toBe('Portato fills the username and password on ');
    expect(body(login({ username: null }))[0]).toBe('Portato fills the password on ');
    expect(body(login({ methods: { password: true, otp: false, passkey: false } }))).toEqual([
      'Portato fills the email and password on ',
      { strong: 'console.example.com' },
      '.',
    ]);
  });

  it('names the frame of another site that holds the form (FillStates cell 3)', () => {
    const frame = form({ frame: 'f2', origin: 'https://id.example.com', host: 'id.example.com', top: false });
    expect(sheetModel(snap({ forms: [frame] }), login(), frame, 'asking', null, 'mac').body).toEqual([
      'The sign-in form comes from ',
      { strong: 'id.example.com' },
      ', inside a page of console.example.com. Portato fills only that form.',
    ]);
    // A frame of the page's own origin is no other site.
    const same = form({ frame: 'f3', top: false });
    expect(sheetModel(snap(), login(), same, 'asking', null, 'mac').body).toEqual([
      'Portato fills the email and password on ',
      { strong: 'console.example.com' },
      ', and the one-time code if the next page asks within 2 minutes.',
    ]);
  });

  it('names the frame and the page by their whole origin when they share a host on two ports or schemes', () => {
    const page = 'http://localhost:3000';
    const frame = form({ frame: 'f-sub', origin: 'http://localhost:4000', host: 'localhost', top: false });
    const one = login({ origins: ['http://localhost:4000'] });
    expect(sheetModel(snap({ mainOrigin: page, forms: [frame] }), one, frame, 'asking', null, 'mac').body).toEqual([
      'The sign-in form comes from ',
      { strong: 'http://localhost:4000' },
      ', inside a page of http://localhost:3000. Portato fills only that form.',
    ]);
    const secure = form({ frame: 'f-tls', origin: 'https://localhost', host: 'localhost', top: false });
    expect(
      sheetModel(snap({ mainOrigin: 'http://localhost', forms: [secure] }), one, secure, 'asking', null, 'mac').body,
    ).toEqual([
      'The sign-in form comes from ',
      { strong: 'https://localhost' },
      ', inside a page of http://localhost. Portato fills only that form.',
    ]);
  });

  it('waits with a live label and only Cancel', () => {
    const model = sheetModel(snap(), login(), form(), 'waiting', null, 'mac');
    expect(model).toMatchObject({ waiting: 'Waiting for 1Password', note: null, error: null, primary: null });
    expect(model.item?.title).toBe('Example Cloud');
  });

  it('says why nothing was filled, per code (FillStates cells 2, 4 and 6)', () => {
    const error = (code: PeekCode | null) => sheetModel(snap(), login(), form(), 'error', code, 'mac');
    const noPassword = '1Password did not give the password. Nothing was filled.';
    for (const code of ['refused', 'failed', 'expired', 'channel', 'rate-limited', 'timed-out'] as const) {
      expect(error(code)).toMatchObject({ item: null, body: [], error: noPassword, primary: 'Try again' });
    }
    expect(error(null).error).toBe(noPassword);
    expect(error('link-off')).toMatchObject({ error: INTEGRATIONS.onePassword.linkOff, primary: 'Try again' });
    expect(error('not-for-site')).toMatchObject({
      error:
        'Portato fills a login only on a site that the login lists. To use it here, add this site to the login in 1Password.',
      primary: null,
    });
    expect(error('not-found')).toEqual({
      title: 'Fill this sign-in?',
      item: { letter: 'E', title: 'Example Cloud', line: 'Not found in 1Password', dimmed: true },
      body: [],
      note: null,
      waiting: null,
      error: 'It was deleted or moved to a vault Portato cannot use.',
      primary: 'Remove from book',
      cancel: 'Cancel',
    });
    expect(error('not-https')).toMatchObject({
      error: 'Portato fills only on https pages and on servers on this Mac.',
      primary: null,
    });
    expect(sheetModel(snap(), login(), form(), 'error', 'not-https', 'windows').error).toBe(
      'Portato fills only on https pages and on servers on this PC.',
    );
    expect(error('off')).toMatchObject({ error: 'Sign in from Peek is off. Nothing was filled.', primary: null });
    for (const code of ['no-guest', 'no-frame', 'frame-moved', 'no-form'] as const) {
      expect(error(code)).toMatchObject({
        error: 'Portato could not find the sign-in form on the page. Nothing was filled.',
        primary: 'Try again',
      });
    }
    expect(error('busy').error).toBe('Portato is still filling this page. Try again in a moment.');
    // Trying again fills the same form, which still submits with GET.
    expect(error('get-form')).toMatchObject({
      error: 'This form would put the password in the page address, so Portato did not fill it.',
      primary: null,
    });
  });

  it('shows no body when there is no form to name', () => {
    expect(sheetModel(snap({ forms: [] }), login(), null, 'error', 'no-form', 'mac').body).toEqual([]);
    expect(sheetModel(snap({ forms: [] }), login(), null, 'asking', null, 'mac').body).toEqual([]);
  });

  it('has a line for every code, with no placeholder left', () => {
    for (const code of ALL_CODES) {
      expect(isPeekCode(code)).toBe(true);
      for (const os of ['mac', 'windows', 'linux'] as const) {
        const text = codeText(code, os);
        expect(text.length).toBeGreaterThan(0);
        expect(text).not.toContain('{');
      }
    }
  });

  it('keeps Tab and Shift+Tab on its own controls, wrapping at either end', () => {
    // Cancel (0) and Fill (1).
    expect(sheetTab(1, 2, false)).toBe(0);
    expect(sheetTab(0, 2, true)).toBe(1);
    expect(sheetTab(0, 2, false)).toBe(1);
    expect(sheetTab(1, 2, true)).toBe(0);
    // Waiting for 1Password: Cancel alone keeps the focus.
    expect(sheetTab(0, 1, false)).toBe(0);
    expect(sheetTab(0, 1, true)).toBe(0);
    // The focus on the sheet itself, not a control: the first, or the last going back.
    expect(sheetTab(-1, 2, false)).toBe(0);
    expect(sheetTab(-1, 2, true)).toBe(1);
    expect(sheetTab(0, 0, false)).toBeNull();
  });
});

describe('the line under the toolbar', () => {
  const HOST = 'console.example.com';
  const KNOWN: NoticeKnown = { otp: false, codeRefused: null, os: 'mac' };
  const flow = (value: PeekFlow | null, known: Partial<NoticeKnown> = {}) =>
    noticeModel(snap({ flow: value }), { ...KNOWN, ...known });

  it('says what filled and offers Clear fields', () => {
    expect(flow({ phase: 'filled', title: 'Example Cloud', host: HOST, until: 1 })).toEqual({
      tone: 'neutral',
      text: 'Filled from Example Cloud. Press Sign in on the page.',
      live: false,
      actions: [{ label: 'Clear fields', kind: 'clear', primary: false }],
      close: null,
    });
  });

  it('is empty with no fill, while the sheet shows the fill, and after a code fill', () => {
    expect(noticeModel(null)).toBeNull();
    expect(flow(null)).toBeNull();
    expect(flow({ phase: 'waiting', title: 'E', host: HOST, step: 'login' })).toBeNull();
    expect(flow({ phase: 'refused', title: 'E', host: HOST, code: 'refused' })).toBeNull();
    expect(flow({ phase: 'code-filled', title: 'E', host: HOST, until: 1 })).toBeNull();
  });

  it('offers Fill code when the next page asks for the code and the login has one (PeekSignIn otp)', () => {
    const code: PeekFlow = { phase: 'code', title: 'Example Cloud', host: HOST, frame: 'f2' };
    expect(flow(code, { otp: true })).toEqual({
      tone: 'neutral',
      text: 'This page asks for a one-time code. Example Cloud has one.',
      live: false,
      actions: [{ label: 'Fill code', kind: 'fill-code', primary: true }],
      close: null,
    });
    // A login with no code known: the line would promise a code the login may not have.
    expect(flow(code)).toBeNull();
  });

  it('waits for 1Password while the code fill runs, and says why a code fill filled nothing', () => {
    expect(flow({ phase: 'waiting', title: 'E', host: HOST, step: 'code' })).toEqual({
      tone: 'neutral',
      text: 'Waiting for 1Password',
      live: true,
      actions: [],
      close: null,
    });
    const noCode = '1Password did not give the one-time code. Nothing was filled.';
    const refused: PeekFlow = { phase: 'refused', title: 'E', host: HOST, code: 'refused' };
    expect(flow(refused, { codeRefused: 'refused' })).toEqual({
      tone: 'danger',
      text: noCode,
      live: false,
      actions: [],
      close: 'Close',
    });
    // Refused before MAIN was asked: the flow still says the page asks for the code.
    expect(
      flow({ phase: 'code', title: 'E', host: HOST, frame: 'f2' }, { otp: true, codeRefused: 'no-form' }),
    ).toMatchObject({
      tone: 'danger',
      text: 'Portato could not find the sign-in form on the page. Nothing was filled.',
      actions: [],
    });
  });

  it('says the page signed in, with a check and a close button (PeekSignIn done)', () => {
    expect(flow({ phase: 'signed-in', title: 'Example Cloud', host: HOST })).toEqual({
      tone: 'success',
      text: 'Signed in to console.example.com',
      live: false,
      actions: [],
      close: 'Close',
    });
  });

  it('says the sign-in did not work, with Try another login and Open in 1Password (FillStates cell 5)', () => {
    expect(flow({ phase: 'failed', title: 'Example Cloud', host: HOST })).toEqual({
      tone: 'danger',
      text: 'The sign-in did not work. Portato cleared what it filled.',
      live: false,
      actions: [
        { label: 'Try another login', kind: 'try-another', primary: false },
        { label: 'Open in 1Password', kind: 'open-1password', primary: false },
      ],
      close: null,
    });
  });

  it('says the code stays behind when the page goes to another site (FillStates cell 8)', () => {
    expect(flow({ phase: 'left', title: 'Example Cloud', host: HOST })).toEqual({
      tone: 'neutral',
      text: 'Portato does not carry the one-time code to another site. Pick the login again there.',
      live: false,
      actions: [],
      close: 'Close',
    });
  });

  it('has a model for every phase, and a line the person closed stays closed for that flow only', () => {
    const flows: PeekFlow[] = [
      { phase: 'waiting', title: 'E', host: HOST, step: 'code' },
      { phase: 'filled', title: 'E', host: HOST, until: 1 },
      { phase: 'code-filled', title: 'E', host: HOST, until: 1 },
      { phase: 'refused', title: 'E', host: HOST, code: 'refused' },
      { phase: 'code', title: 'E', host: HOST, frame: 'f2' },
      { phase: 'signed-in', title: 'E', host: HOST },
      { phase: 'failed', title: 'E', host: HOST },
      { phase: 'left', title: 'E', host: HOST },
    ];
    const shown = flows.map((one) => flow(one, { otp: true })?.tone ?? null);
    expect(shown).toEqual(['neutral', 'neutral', null, null, 'neutral', 'success', 'danger', 'neutral']);
    const keys = flows.map((one) => flowKey(snap({ flow: one })));
    expect(new Set(keys).size).toBe(flows.length);
    expect(flowKey(snap())).toBeNull();
    expect(flowKey(null)).toBeNull();
    expect(flowKey(snap({ guest: 8, flow: flows[5]! }))).not.toBe(keys[5]);
  });

  it('names the code lines by the code, and keeps the lines that are not about 1Password', () => {
    expect(codeFillText('refused', 'mac')).toBe('1Password did not give the one-time code. Nothing was filled.');
    expect(codeFillText('busy', 'mac')).toBe(codeText('busy', 'mac'));
    expect(codeFillText('link-off', 'mac')).toBe(INTEGRATIONS.onePassword.linkOff);
    expect(codeFillText('get-form', 'mac')).toBe(
      'This form would put the one-time code in the page address, so Portato did not fill it.',
    );
    for (const code of ALL_CODES) expect(codeFillText(code, 'linux')).not.toContain('password');
  });

  it("fills the code into the frame MAIN's code prompt names, never another site's code form", () => {
    // The login went into a frame of the bank inside the shop's page; the shop's top page has a code-like field too.
    const shop = form({ frame: 'top', origin: 'https://shop.example', host: 'shop.example', kind: 'code' });
    const bank = form({
      frame: 'bank',
      origin: 'https://bank.example',
      host: 'bank.example',
      kind: 'code',
      top: false,
    });
    const asks = (frame: string): PeekFlow => ({ phase: 'code', title: 'Bank', host: 'bank.example', frame });
    expect(codeForm(snap({ forms: [shop, bank], flow: asks('bank') }))).toEqual(bank);
    expect(codeForm(snap({ forms: [form({ frame: 'bank', top: false }), shop], flow: asks('bank') }))).toBeNull();
    expect(codeForm(snap({ forms: [shop], flow: asks('bank') }))).toBeNull();
    expect(codeForm(snap({ forms: [shop, bank], flow: { phase: 'signed-in', title: 'B', host: HOST } }))).toBeNull();
    expect(codeForm(snap({ forms: [shop, bank] }))).toBeNull();
    expect(codeForm(null)).toBeNull();
  });
});

describe('search all of 1Password', () => {
  function result(over: Partial<PeekSearchResult> = {}): PeekSearchResult {
    return {
      account: 'acct',
      vaultId: 'v1',
      itemId: 'i1',
      title: 'Example Cloud',
      username: null,
      vault: 'Personal',
      savedFor: 'console.example.com',
      matches: true,
      ...over,
    };
  }

  it('asks about the login form a found login would fill, the top frame first, else the page', () => {
    const inner = form({ frame: 'f2', origin: 'https://id.example.com', host: 'id.example.com', top: false });
    expect(searchOrigin(snap({ forms: [inner, form()] }))).toBe(MAIN);
    expect(searchOrigin(snap({ forms: [inner] }))).toBe('https://id.example.com');
    expect(searchOrigin(snap({ forms: [form({ kind: 'code' })] }))).toBe(MAIN);
    expect(searchOrigin(snap({ fillable: false }))).toBeNull();
  });

  it('lists nothing before a query, then searching, then what it found or why not', () => {
    expect(searchModel('  ', null)).toEqual({
      label: 'Search 1Password',
      rows: [],
      otherSites: null,
      status: null,
      found: null,
    });
    expect(searchModel('ex', null).status).toEqual({ text: 'Searching 1Password', live: true });
    expect(searchModel('ex', { results: [] }).status).toEqual({
      text: 'No login in 1Password has that name or site.',
      live: false,
    });
    expect(searchModel('ex', 'failed').status).toEqual({
      text: 'Portato could not search 1Password. Try again in a moment.',
      live: false,
    });
  });

  it('dims a login saved for another site and says how to use it here (FillStates cell 2)', () => {
    const here = result();
    const eu = result({ itemId: 'i2', title: 'Example Cloud EU', savedFor: 'eu.example.org', matches: false });
    const bare = result({ itemId: 'i3', title: 'notes', savedFor: null, matches: false });
    const model = searchModel('example cloud', { results: [here, eu, bare] });
    expect(model.rows).toEqual([
      {
        key: foundKey(here),
        letter: 'E',
        title: 'Example Cloud',
        user: null,
        line: 'Saved for console.example.com',
        pickable: true,
      },
      {
        key: foundKey(eu),
        letter: 'E',
        title: 'Example Cloud EU',
        user: null,
        line: 'Saved for eu.example.org',
        pickable: false,
      },
      { key: foundKey(bare), letter: 'N', title: 'notes', user: null, line: 'Saved for no site', pickable: false },
    ]);
    expect(model.otherSites).toBe(
      'Portato fills a login only on a site that the login lists. To use it here, add this site to the login in 1Password.',
    );
    expect(searchModel('example', { results: [here] }).otherSites).toBeNull();
    expect(new Set(model.rows.map((row) => row.key)).size).toBe(3);
  });

  // Mutation: the row drops the username, or writes it otherwise than the Add list → two Microsoft logins look alike.
  it("shows each found login's username after its title, as the Password book's Add list does", () => {
    const work = result({ itemId: 'i1', title: 'Microsoft', username: 'ada@work.example' });
    const home = result({ itemId: 'i2', title: 'Microsoft', username: 'ada@home.example' });
    const none = result({ itemId: 'i3', title: 'Microsoft', username: null });
    const blank = result({ itemId: 'i4', title: 'Microsoft', username: '' });
    const rows = searchModel('microsoft', { results: [work, home, none, blank] }).rows;
    expect(rows.map((row) => [row.title, row.user])).toEqual([
      ['Microsoft', ' · ada@work.example'],
      ['Microsoft', ' · ada@home.example'],
      ['Microsoft', null],
      ['Microsoft', null],
    ]);
    // The same words as the Add list's title line.
    expect(rows[0]!.user).toBe(INTEGRATIONS.book.titleLine.replace('{username}', 'ada@work.example'));
    // Read by a screen reader with the row: the title line holds the username, never aria-hidden.
    const key = readFileSync(new URL('../ui/src/shell/peek-key.tsx', import.meta.url), 'utf8');
    expect(key).toContain(
      '{user === null || user === undefined ? null : <span className={styles.pickUser}>{user}</span>}',
    );
    expect(key).toContain('user={row.user}');
    const css = readFileSync(new URL('../ui/src/shell/peek-signin.module.css', import.meta.url), 'utf8');
    expect(css).toContain('.pickUser {');
  });

  it('asks, once the rows show, the usernames of the rows that have none: one call per account, in result order', () => {
    const asks = searchUsernameAsks({
      results: [
        result({ itemId: 'a1' }),
        result({ account: 'work', vaultId: 'w1', itemId: 'b1' }),
        result({ itemId: 'a2', username: 'known' }),
        result({ itemId: 'a3', username: '' }),
        result({ vaultId: 'v2', itemId: 'a4' }),
      ],
    });
    expect(asks).toEqual([
      {
        account: 'acct',
        items: [
          { vaultId: 'v1', itemId: 'a1' },
          { vaultId: 'v2', itemId: 'a4' },
        ],
      },
      { account: 'work', items: [{ vaultId: 'w1', itemId: 'b1' }] },
    ]);
    expect(searchUsernameAsks({ results: [result({ username: 'known' })] })).toEqual([]);
    const many = Array.from({ length: BOOK_USERNAMES_MAX + 3 }, (_, i) => result({ itemId: `i${i}` }));
    expect(searchUsernameAsks({ results: many })[0]!.items).toHaveLength(BOOK_USERNAMES_MAX);
  });

  it("puts each username given on its account's row, and the row then shows it", () => {
    const search = {
      results: [
        result({ itemId: 'i1', title: 'Microsoft' }),
        result({ itemId: 'i2', title: 'Microsoft' }),
        result({ account: 'work', itemId: 'i1', title: 'Microsoft' }),
      ],
    };
    const merged = searchWithUsernames(search, 'acct', {
      usernames: [
        { vaultId: 'v1', itemId: 'i1', username: 'ada@work.example' },
        { vaultId: 'v1', itemId: 'i2', username: null },
        { vaultId: 'v9', itemId: 'i2', username: 'other vault' },
      ],
    });
    expect(merged.results.map((one) => [one.account, one.itemId, one.username])).toEqual([
      ['acct', 'i1', 'ada@work.example'],
      ['acct', 'i2', null],
      ['work', 'i1', null],
    ]);
    expect(searchModel('microsoft', merged).rows.map((row) => row.user)).toEqual([' · ada@work.example', null, null]);
    expect(searchWithUsernames(search, 'acct', { usernames: [] })).toBe(search);
  });

  it('tells a screen reader how many logins it found, and nothing while it searches or found none', () => {
    const here = result();
    expect(searchModel('example', { results: [here] }).found).toBe('1 login found');
    const three = [here, result({ itemId: 'i2' }), result({ itemId: 'i3', matches: false })];
    expect(searchModel('example', { results: three }).found).toBe('3 logins found');
    expect(searchModel('example', null).found).toBeNull();
    expect(searchModel('example', { results: [] }).found).toBeNull();
    expect(searchModel('example', 'failed').found).toBeNull();
    expect(searchModel('', { results: [here] }).found).toBeNull();
  });

  it('fills a found login once on the asked origin, and says it joins no book', () => {
    const found = foundLogin(result(), MAIN);
    expect(found).toMatchObject({ title: 'Example Cloud', username: null, origins: [MAIN], missing: false });
    expect(foundLogin(result({ matches: false }), MAIN).origins).toEqual([]);
    expect(chooseFrame(snap(), found)).toEqual(form());
    const asking = sheetModel(snap(), found, form(), 'asking', null, 'mac', true);
    expect(asking.item).toEqual({ letter: 'E', title: 'Example Cloud', line: 'Personal', dimmed: false });
    expect(asking.body).toEqual([
      'Portato fills this login on ',
      { strong: 'console.example.com' },
      '. It is not added to your Password book.',
    ]);
    // Gone from 1Password: no book to remove it from.
    expect(sheetModel(snap(), found, form(), 'error', 'not-found', 'mac', true).primary).toBeNull();
  });
});

describe("a fill's answer", () => {
  it('closes the sheet when it filled or was cancelled, and shows why otherwise', () => {
    expect(sheetAfter({ ok: true, filled: ['username', 'password'] })).toBeNull();
    expect(sheetAfter({ ok: false, code: 'cancelled' })).toBeNull();
    expect(sheetAfter({ ok: false, code: 'refused' })).toEqual({ phase: 'error', code: 'refused' });
    expect(sheetAfter({ ok: false, code: 'not-found' })).toEqual({ phase: 'error', code: 'not-found' });
  });

  it('keeps a fill whose sheet closed out, so Cancel still stops it and clears it once MAIN filled it', () => {
    const out: OutFill[] = [];
    const first = sendOutFill(out, 7);
    // The sheet closed; a new sheet's Fill goes while MAIN still runs the first, and MAIN answers it busy.
    const retry = sendOutFill(out, 7);
    settleOutFill(out, retry);
    expect(out).toEqual([first]);
    expect(cancelOutFills(out)).toEqual([7]);
    expect(first.cancelled).toBe(true);
    // The first fill then ends filled: the page clears it.
    expect(clearsCancelledFill(first, { ok: true, filled: ['username', 'password'] })).toBe(true);
    settleOutFill(out, first);
    expect(out).toEqual([]);
    expect(cancelOutFills(out)).toEqual([]);
  });

  it('cancels each guest once, and an answer takes out only its own fill', () => {
    const out: OutFill[] = [];
    const a = sendOutFill(out, 7);
    const b = sendOutFill(out, 8);
    const c = sendOutFill(out, 7);
    settleOutFill(out, b);
    settleOutFill(out, b);
    expect(out).toEqual([a, c]);
    expect(cancelOutFills(out)).toEqual([7]);
    expect(out.every((one) => one.cancelled)).toBe(true);
    expect(cancelOutFills([a, b, c])).toEqual([7, 8]);
  });

  it('waits for the fill route 135 s, and for a save route longer', () => {
    expect(PEEK_FILL_CALL_MS).toBe(135_000);
    expect(PEEK_SAVE_CALL_MS).toBeGreaterThan(PEEK_FILL_CALL_MS);
  });

  // Mutation: the sheet's own 2-minute wait back in `send` → this fails.
  it('is wired so: a waiting sheet moves only on the route’s answer, with no wait of its own', () => {
    const tab = readFileSync(new URL('../ui/src/shell/web-page.tsx', import.meta.url), 'utf8');
    const from = tab.indexOf('const send = (current: SheetState, form: PeekForm): void => {');
    expect(from).toBeGreaterThanOrEqual(0);
    const send = tab.slice(from, tab.indexOf('/** The passkey request', from));
    expect(send).toContain("setSheet({ ...current, form, stage: { phase: 'waiting' } });");
    expect(send).toContain('answer(mine, sheetAfter(result));');
    expect(send).toContain("answer(mine, { phase: 'error', code: 'failed' });");
    for (const timer of ['setTimeout', 'giveUp', "'timed-out'"]) expect(send).not.toContain(timer);
    expect(tab).not.toContain("code: 'timed-out'");
  });
});

describe('the key menu key in the pane', () => {
  const press = (key: string, code: string, mods: Partial<KeyPress> = {}): KeyPress => ({
    key,
    code,
    metaKey: false,
    ctrlKey: false,
    altKey: false,
    shiftKey: false,
    ...mods,
  });

  it('is ⌥⌘L on macOS and Ctrl+Alt+L elsewhere', () => {
    expect(keyCommand(press('¬', 'KeyL', { metaKey: true, altKey: true }), true)).toBe('key-menu');
    expect(keyCommand(press('l', 'KeyL', { ctrlKey: true, altKey: true }), false)).toBe('key-menu');
    expect(keyCommand(press('¬', 'KeyL', { metaKey: true, altKey: true, shiftKey: true }), true)).toBeNull();
    expect(keyCommand(press('l', 'KeyL', { ctrlKey: true, altKey: true }), true)).toBeNull();
    expect(keyCommand(press('l', 'KeyL', { metaKey: true }), true)).toBe('address');
  });
});

describe('the sign-up menu', () => {
  const signup = (over: Partial<PeekForm> = {}): PeekForm => form({ kind: 'signup', frame: 'f2', ...over });

  it('opens from the key on a sign-up page, named for sign-up, with no count and no dot', () => {
    const page = snap({ forms: [signup()] });
    expect(keyButtonModel(page, match([]))).toEqual({ visible: true, dot: false, label: 'Sign up with 1Password' });
    expect(keyButtonModel(page, match([login()]))).toEqual({
      visible: true,
      dot: false,
      label: 'Sign up with 1Password',
    });
    expect(keyButtonModel(page, match([], false)).visible).toBe(false);
    expect(keyButtonModel(snap({ forms: [signup()], fillable: false }), match([])).visible).toBe(false);
    expect(keyButtonModel(page, null).visible).toBe(false);
  });

  it('says what the board says, for the sign-up form of the top frame first (SavePrompt sign-up)', () => {
    const inner = signup({ frame: 'f3', top: false, origin: 'https://id.example.com', host: 'id.example.com' });
    const page = snap({ forms: [inner, signup()] });
    expect(signUpMenuModel(page, match([]))).toEqual({
      label: 'Sign up on console.example.com',
      header: 'New account on console.example.com',
      frame: null,
      make: 'Make a strong password',
      makeNote: '1Password makes it and saves it before Portato fills it',
      foot: '20 characters, letters, digits and symbols',
      blocked: null,
      guest: 7,
      form: signup(),
    });
    expect(signUpForm(snap({ forms: [inner] }))).toEqual(inner);
    expect(signUpMenuModel(snap({ forms: [inner] }), match([]))).toMatchObject({
      header: 'New account on id.example.com',
      frame: 'The sign-up form comes from id.example.com, inside a page of console.example.com.',
    });
  });

  it('names the form and the page by their whole origin when the form is in a frame of the same host on another port', () => {
    const port = signup({ frame: 'f4', top: false, origin: 'https://console.example.com:8443' });
    expect(signUpMenuModel(snap({ forms: [port] }), match([]))).toMatchObject({
      label: 'Sign up on https://console.example.com:8443',
      header: 'New account on https://console.example.com:8443',
      frame:
        'The sign-up form comes from https://console.example.com:8443, inside a page of https://console.example.com.',
      form: port,
    });
    // A frame of the page's own origin is the page's form.
    const own = signup({ frame: 'f5', top: false });
    expect(signUpMenuModel(snap({ forms: [own] }), match([]))).toMatchObject({
      header: 'New account on console.example.com',
      frame: null,
    });
  });

  // Mutation: sameSignUpMenu ignores the form, or the menu is not pinned at open → the Make goes to the other port.
  it('holds the menu only while the page still shows what it named when it opened', () => {
    const port = signup({ frame: 'f4', top: false, origin: 'https://console.example.com:8443' });
    const opened = signUpMenuModel(snap({ forms: [signup(), port] }), match([]));
    expect(opened?.form).toEqual(signup());
    expect(sameSignUpMenu(opened, signUpMenuModel(snap({ forms: [signup(), port] }), match([])))).toBe(true);
    // The top form went and the frame on another port stayed: the menu closes, it never Makes there.
    const drifted = signUpMenuModel(snap({ forms: [port] }), match([]));
    expect(drifted?.form).toEqual(port);
    expect(sameSignUpMenu(opened, drifted)).toBe(false);
    expect(sameSignUpMenu(opened, signUpMenuModel(snap({ forms: [signup({ frame: 'f9' })] }), match([])))).toBe(false);
    expect(sameSignUpMenu(opened, signUpMenuModel(snap({ guest: 8, forms: [signup()] }), match([])))).toBe(false);
    // The frame stayed and the page around it went to another origin: the line naming the page changed.
    const inner = signup({ frame: 'f3', top: false, origin: 'https://id.example.com', host: 'id.example.com' });
    const framed = signUpMenuModel(snap({ forms: [inner] }), match([]));
    const moved = signUpMenuModel(snap({ mainOrigin: 'https://shop.example.net', forms: [inner] }), match([]));
    expect(sameSignUpMenu(framed, moved)).toBe(false);
    // Opened as the picker: a sign-up menu showing up closes it, and the picker stays one while it is one.
    expect(sameSignUpMenu(null, opened)).toBe(false);
    expect(sameSignUpMenu(opened, null)).toBe(false);
    expect(sameSignUpMenu(null, null)).toBe(true);
  });

  it('is wired so: the key menu pins the sign-up menu as it opens, closes when it changes, and Make sends the pinned one', () => {
    const tab = readFileSync(new URL('../ui/src/shell/web-page.tsx', import.meta.url), 'utf8');
    const open = tab.slice(tab.indexOf('const openMenu = useCallback('), tab.indexOf('/** The picker closed'));
    expect(open).toContain('setMenuFor(signUpNow.current);');
    expect(open.indexOf('setMenuFor(signUpNow.current);')).toBeLessThan(open.indexOf('setPickerOpen(true);'));
    expect(tab).toContain('const menuHolds = sameSignUpMenu(menuFor, signUp);');
    expect(tab).toContain('if (!menuHolds) setPickerOpen(false);');
    expect(tab).toContain('const pickerShown = pickerOpen && keyShown && menuHolds;');
    expect(tab).toContain('pickerOpen: pickerShown,');
    expect(tab).toContain('signUp: pickerOpen ? menuFor : signUp,');
    expect(tab).toContain('if (menuFor !== null && menuHolds) save.make(menuFor);');
    expect(tab).not.toContain('save.make(signUp');
    const make = tab.slice(
      tab.indexOf('const make = (menu: SignUpMenuModel): void => {'),
      tab.indexOf('const shown ='),
    );
    expect(make).toContain('if (guest === null || menu.guest !== guest) return;');
    expect(make).toContain('return peekMake({ guest, frame: form.frame, origin: form.origin, ...target });');
    const key = readFileSync(new URL('../ui/src/shell/peek-key.tsx', import.meta.url), 'utf8');
    expect(key).toContain('{signUp.frame === null ? null : <p className={styles.pickHead}>{signUp.frame}</p>}');
  });

  // Mutation: the sign-up menu focuses its first row as it opens → a held Enter reaches Make.
  it('opens the sign-up menu with the focus on itself, never on Make; the picker on its first row', () => {
    const menu = signUpMenuModel(snap({ forms: [signup()] }), match([]));
    expect(menu).not.toBeNull();
    expect(menuFocusesRow(menu)).toBe(false);
    expect(menuFocusesRow(null)).toBe(true);
  });

  // Mutation: a repeated keydown is not stopped, or a click makes with no press begun on the row → a held Enter makes.
  it('makes only on a trusted press begun on the Make row, never on the repeats of a held key', () => {
    const run = (events: Parameters<typeof makeRowStep>[1][]) => {
      let pressed = false;
      const out: Array<{ prevent: boolean; make: boolean }> = [];
      for (const event of events) {
        const next = makeRowStep(pressed, event);
        pressed = next.pressed;
        out.push({ prevent: next.prevent, make: next.make });
      }
      return out;
    };
    const enter = (repeat: boolean) => ({ type: 'keydown', trusted: true, key: 'Enter', repeat }) as const;
    const click = { type: 'click', trusted: true } as const;
    // Enter held on the key button: the menu opened, and each repeat lands on the row; Chromium clicks on each.
    expect(run([enter(true), click, enter(true), click])).toEqual([
      { prevent: true, make: false },
      { prevent: false, make: false },
      { prevent: true, make: false },
      { prevent: false, make: false },
    ]);
    // A fresh Enter on the row, or Space held then let go, makes once.
    expect(run([enter(false), click]).at(-1)).toEqual({ prevent: false, make: true });
    const space = (repeat: boolean) => ({ type: 'keydown', trusted: true, key: ' ', repeat }) as const;
    expect(run([space(false), space(true), space(true), click]).map((one) => one.make)).toEqual([
      false,
      false,
      false,
      true,
    ]);
    // A pointer press, a screen reader's press too (Chromium sends it a pointer down).
    expect(run([{ type: 'pointerdown', trusted: true }, click]).at(-1)?.make).toBe(true);
    // A click with no press begun on the row, an untrusted one, or a second click of one press.
    expect(run([click])[0]?.make).toBe(false);
    expect(run([{ type: 'pointerdown', trusted: false }, click]).at(-1)?.make).toBe(false);
    expect(run([enter(false), { type: 'click', trusted: false }]).at(-1)?.make).toBe(false);
    expect(run([enter(false), click, click]).map((one) => one.make)).toEqual([false, true, false]);
    // Other keys move between rows as before: never stopped, never a press.
    expect(run([{ type: 'keydown', trusted: true, key: 'ArrowDown', repeat: true }, click])).toEqual([
      { prevent: false, make: false },
      { prevent: false, make: false },
    ]);
  });

  it('is wired so: the sign-up menu takes the focus itself, and the Make row runs makeRowStep on its events', () => {
    const key = readFileSync(new URL('../ui/src/shell/peek-key.tsx', import.meta.url), 'utf8');
    const open = key.slice(key.indexOf('onOpenAutoFocus={'), key.indexOf('onCloseAutoFocus={'));
    expect(open).toContain('const first = menuFocusesRow(signUp) ? rowsOf(panel.current)[0] : undefined;');
    expect(open).toContain('(first ?? panel.current)?.focus();');
    const row = key.slice(key.indexOf('function MakeRow('), key.indexOf('export function PeekKey('));
    expect(row).toContain('const next = makeRowStep(pressed.current, event);');
    expect(row).toContain(
      "onPointerDown={(event) => void step({ type: 'pointerdown', trusted: event.nativeEvent.isTrusted })}",
    );
    expect(row).toContain(
      "if (step({ type: 'keydown', trusted: nativeEvent.isTrusted, key, repeat }).prevent) event.preventDefault();",
    );
    expect(row).toContain("if (step({ type: 'click', trusted: event.nativeEvent.isTrusted }).make) onMake();");
    expect(key).toContain('<MakeRow menu={signUp} onMake={onMake} />');
    // Make runs from nowhere else.
    expect(key.split('onMake()')).toHaveLength(2);
    expect(key).not.toContain('onClick={onMake}');
  });

  // Mutation: the menu ignores getForm, or sameSignUpMenu ignores blocked → Make saves a login a GET form puts in the URL.
  it('offers no Make for a sign-up form that declares GET: the get-form line in its place, and a turn to GET closes it', () => {
    const page = snap({ forms: [signup({ getForm: true })] });
    expect(keyButtonModel(page, match([]))).toEqual({ visible: true, dot: false, label: 'Sign up with 1Password' });
    const blocked = signUpMenuModel(page, match([]));
    expect(blocked).toMatchObject({
      header: 'New account on console.example.com',
      blocked: 'This form would put the password in the page address, so Portato did not fill it.',
    });
    expect(signUpMenuModel(snap({ forms: [signup()] }), match([]))?.blocked).toBeNull();
    // A menu opened with Make closes when the page makes the form GET, and the other way round.
    const opened = signUpMenuModel(snap({ forms: [signup()] }), match([]));
    expect(sameSignUpMenu(opened, blocked)).toBe(false);
    expect(sameSignUpMenu(blocked, opened)).toBe(false);
    expect(sameSignUpMenu(blocked, signUpMenuModel(page, match([])))).toBe(true);
    const key = readFileSync(new URL('../ui/src/shell/peek-key.tsx', import.meta.url), 'utf8');
    const menu = key.slice(key.indexOf('{signUp !== null ? ('), key.indexOf(') : search === null ? ('));
    expect(menu).toContain('{signUp.blocked === null ? (');
    expect(menu.indexOf('<MakeRow menu={signUp} onMake={onMake} />')).toBeLessThan(menu.indexOf(') : ('));
    expect(menu).toContain('<p className={styles.pickHint}>{signUp.blocked}</p>');
  });

  it('shows only on a page that may be filled, with a sign-up form, no login form, and Peek on', () => {
    expect(signUpMenuModel(snap({ forms: [signup()] }), match([], false))).toBeNull();
    expect(signUpMenuModel(snap({ forms: [signup()] }), null)).toBeNull();
    expect(signUpMenuModel(null, match([]))).toBeNull();
    expect(signUpMenuModel(snap({ forms: [signup()], fillable: false }), match([]))).toBeNull();
    // A change of password has both: the key opens the picker, so Make never adds a second login there.
    const both = snap({ forms: [form(), signup()] });
    expect(signUpMenuModel(both, match([]))).toBeNull();
    expect(keyButtonModel(both, match([])).label).toBe('Sign in with 1Password');
    expect(signUpMenuModel(snap(), match([]))).toBeNull();
    expect(signUpMenuModel(snap({ forms: [form({ kind: 'code' })] }), match([]))).toBeNull();
    // The picker never fills a sign-up form.
    expect(chooseFrame(snap({ forms: [signup()] }), login())).toBeNull();
  });

  it('saves to the first saved account, in its personal vault', () => {
    expect(makeTarget([{ id: 'Personal' }, { id: 'Work' }])).toEqual({ account: 'Personal', vaultId: null });
    expect(makeTarget([])).toBeNull();
  });
});

describe('the save line', () => {
  const UNTIL = 1_000_000;
  const TYPED: PeekTyped = { host: 'console.example.com', username: 'alex@example.com', until: UNTIL };
  const PERSONAL: PeekSaveVault = { account: 'acc-1', vaultId: null, label: 'Personal' };
  const SHARED: PeekSaveVault = { account: 'acc-1', vaultId: 'v-shared', label: 'Shared' };
  const SAVE: PeekOffer = { kind: 'save', username: 'alex@example.com', vaults: [PERSONAL, SHARED] };
  const UPDATE: PeekOffer = { kind: 'update', book: 'b1', title: 'Example Cloud' };
  const ACCOUNTS = [
    { id: 'acc-1', label: 'my.1password.com' },
    { id: 'acc-2', label: 'team.1password.com' },
  ];
  const line = (over: Partial<SaveLine> = {}): SaveLine => ({
    typed: TYPED,
    offer: SAVE,
    stage: { phase: 'asking' },
    vault: null,
    accounts: ACCOUNTS,
    now: UNTIL - 1,
    ...over,
  });
  const key = (vault: PeekSaveVault): string => JSON.stringify([vault.account, vault.vaultId]);

  it('asks to save with the username in mono, the vault select, Not now, Save and Never for this site', () => {
    expect(saveNoticeModel(line())).toEqual({
      tone: 'neutral',
      text: 'Save this login to 1Password?',
      username: 'alex@example.com',
      live: false,
      vault: {
        name: 'Vault: Personal',
        label: 'Personal',
        choices: [
          { key: key(PERSONAL), label: 'Personal', checked: true },
          { key: key(SHARED), label: 'Shared', checked: false },
        ],
      },
      actions: [
        { label: 'Not now', kind: 'not-now', primary: false },
        { label: 'Save', kind: 'save', primary: true },
      ],
      never: { menu: 'More for this login', label: 'Never for this site', until: UNTIL },
      close: null,
    });
    const chosen = saveNoticeModel(line({ vault: key(SHARED) }))?.vault;
    expect(chosen?.name).toBe('Vault: Shared');
    expect(chosen?.choices.map((choice) => choice.checked)).toEqual([false, true]);
    // A choice that is no longer offered falls back to the first.
    expect(saveNoticeModel(line({ vault: '["gone",null]' }))?.vault?.label).toBe('Personal');
    const noName = saveNoticeModel(line({ offer: { ...SAVE, username: null } }));
    expect(noName?.username).toBeNull();
    expect(noName?.text).toBe('Save this login to 1Password?');
  });

  // Mutation: `neverHold` ignores `until` → a menu shown for one held login drops the next one and blacklists its site.
  it('sends Never for this site only for the held login its menu was shown for, while the line asks about it', () => {
    const asking = { guest: 7, until: UNTIL, stage: { phase: 'asking' } as const };
    expect(neverHold(asking, 7, UNTIL)).toEqual({ guest: 7, until: UNTIL });
    // A second submit in the tab: the line now asks about another held login, whose offer may still load.
    expect(neverHold({ ...asking, until: UNTIL + 5_000 }, 7, UNTIL)).toBeNull();
    expect(neverHold(asking, 8, UNTIL)).toBeNull();
    expect(neverHold({ ...asking, guest: 8 }, 7, UNTIL)).toBeNull();
    expect(neverHold(asking, null, UNTIL)).toBeNull();
    expect(neverHold(null, 7, UNTIL)).toBeNull();
    expect(neverHold({ ...asking, until: null, stage: { phase: 'waiting', kind: 'make' } }, 7, UNTIL)).toBeNull();
    for (const stage of [{ phase: 'waiting', kind: 'save' }, { phase: 'closed' }] as const) {
      expect(neverHold({ ...asking, stage }, 7, UNTIL)).toBeNull();
    }
  });

  // Mutations: the menu not keyed by its login, left open while the line folds, or its row not naming the login, or
  // the hook back on the line's own `until` → a line below fails.
  it('is wired so: the "…" menu acts on the login it was shown for, and closes when that login goes', () => {
    const notice = readFileSync(new URL('../ui/src/shell/peek-notice.tsx', import.meta.url), 'utf8');
    expect(notice).toContain('<NeverMenu key={last.never.until} never={last.never} shown={open} onNever={onNever} />');
    expect(notice).toContain('if (open && !shown) setOpen(false);');
    expect(notice).toContain('open={open && shown}');
    expect(notice).toContain('<MenuItem label={never.label} onSelect={() => onNever(never.until)} />');
    const tab = readFileSync(new URL('../ui/src/shell/web-page.tsx', import.meta.url), 'utf8');
    expect(tab).toContain('const held = neverHold(line, guest, until);');
    expect(tab).toContain('void peekNever(held).catch(() => {});');
    expect(tab.split('peekNever(')).toHaveLength(2);
  });

  it('stays while MAIN holds the login, and goes once the hold ends at 2 minutes', () => {
    expect(saveNoticeModel(line({ now: 0 }))).not.toBeNull();
    expect(saveNoticeModel(line({ now: UNTIL - 1 }))).not.toBeNull();
    expect(saveNoticeModel(line({ now: UNTIL }))).toBeNull();
    expect(saveNoticeModel(line({ now: UNTIL + 60_000 }))).toBeNull();
    // MAIN dropped it: Not now, the page left the site, or the page went.
    expect(saveNoticeModel(line({ typed: null }))).toBeNull();
    // Nothing shows before the offer answers, or when it offers nothing.
    expect(saveNoticeModel(line({ offer: null }))).toBeNull();
    expect(saveNoticeModel(line({ offer: { kind: 'none' } }))).toBeNull();
    expect(saveNoticeModel(line({ offer: { ...SAVE, vaults: [] } }))).toBeNull();
    expect(saveNoticeModel(line({ stage: { phase: 'closed' } }))).toBeNull();
  });

  it('offers Update only while updates are on, and they are off in this build', () => {
    expect(PASSWORD_UPDATE_ENABLED).toBe(false);
    expect(PASSWORD_UPDATE_ENABLED).toBe(HOST_PASSWORD_UPDATE_ENABLED);
    expect(saveNoticeModel(line({ offer: UPDATE }))).toBeNull();
    expect(saveNoticeModel(line({ offer: UPDATE, updates: false }))).toBeNull();
    expect(saveNoticeModel(line({ offer: UPDATE, updates: true }))).toEqual({
      tone: 'neutral',
      text: 'Update the password of Example Cloud in 1Password?',
      username: null,
      live: false,
      vault: null,
      actions: [
        { label: 'Not now', kind: 'not-now', primary: false },
        { label: 'Update', kind: 'update', primary: true },
      ],
      never: null,
      close: null,
    });
    expect(saveNoticeModel(line({ offer: UPDATE, updates: true, now: UNTIL }))).toBeNull();
  });

  it('waits for 1Password with a live label, whatever MAIN holds by then', () => {
    for (const kind of ['save', 'update', 'make'] as const) {
      expect(
        saveNoticeModel(line({ typed: null, offer: null, stage: { phase: 'waiting', kind }, now: UNTIL })),
      ).toEqual({
        tone: 'neutral',
        text: 'Waiting for 1Password',
        username: null,
        live: true,
        vault: null,
        actions: [],
        never: null,
        close: null,
      });
    }
  });

  it('says where the login was saved, and why nothing was (SavePrompt result)', () => {
    const answered = (stage: SaveLine['stage']) => saveNoticeModel(line({ typed: null, stage }));
    expect(answered({ phase: 'saved', kind: 'save', vault: 'Personal', inBook: true, filled: true })).toEqual({
      tone: 'success',
      text: 'Saved to 1Password, Personal vault. Added to the Password book.',
      username: null,
      live: false,
      vault: null,
      actions: [],
      never: null,
      close: 'Close',
    });
    expect(answered({ phase: 'saved', kind: 'make', vault: 'Work', inBook: true, filled: true })?.text).toBe(
      'Saved to 1Password, Work vault. Added to the Password book.',
    );
    const notFilled = answered({ phase: 'saved', kind: 'make', vault: 'Work', inBook: true, filled: false });
    expect(notFilled?.tone).toBe('neutral');
    expect(notFilled?.text).toBe(
      'Saved to 1Password, Work vault. Added to the Password book. Portato could not fill the form.',
    );
    // The book could not take it: the line says so, and never that it was added.
    for (const kind of ['save', 'make'] as const) {
      expect(answered({ phase: 'saved', kind, vault: 'Work', inBook: false, filled: true })).toMatchObject({
        tone: 'neutral',
        text: 'Saved to 1Password, Work vault. The Password book could not add it.',
      });
    }
    expect(answered({ phase: 'saved', kind: 'make', vault: 'Work', inBook: false, filled: false })?.text).toBe(
      'Saved to 1Password, Work vault. Portato could not fill the form or add the login to the Password book.',
    );
    expect(answered({ phase: 'updated', title: 'Example Cloud' })).toMatchObject({
      tone: 'success',
      text: 'Updated the password of Example Cloud in 1Password.',
      close: 'Close',
    });
    const failed = (kind: 'save' | 'update' | 'make', code: PeekCode) => answered({ phase: 'failed', kind, code });
    for (const code of ALL_CODES) {
      expect(failed('save', code)).toMatchObject({
        tone: 'danger',
        text: '1Password did not save the login. Nothing was kept.',
        close: 'Close',
      });
      expect(failed('update', code)?.text).toBe('1Password did not update the password. Nothing was kept.');
    }
    for (const code of ['no-guest', 'no-frame', 'frame-moved', 'no-form'] as const) {
      expect(failed('make', code)?.text).toBe(
        'Portato could not find the sign-up form on the page. Nothing was saved.',
      );
    }
    expect(failed('make', 'busy')?.text).toBe('Portato is still filling this page. Try again in a moment.');
    expect(failed('make', 'get-form')?.text).toBe(
      'This form would put the password in the page address, so Portato did not fill it.',
    );
    for (const code of ['refused', 'timed-out', 'failed', 'link-off', 'off'] as const) {
      expect(failed('make', code)?.text).toBe('1Password did not save the login. Nothing was kept.');
    }
  });

  it('never says nothing was kept when the answer was lost', () => {
    const lost = (kind: 'save' | 'update' | 'make') =>
      saveNoticeModel(line({ typed: null, stage: { phase: 'unknown', kind } }));
    for (const kind of ['save', 'make'] as const) {
      expect(lost(kind)).toMatchObject({
        tone: 'neutral',
        text: "Portato lost 1Password's answer. 1Password may have saved the login. Look for it in 1Password before you try again.",
        live: false,
        actions: [],
        close: 'Close',
      });
    }
    expect(lost('update')?.text).toBe(
      "Portato lost 1Password's answer. Open the login in 1Password to see whether the password changed.",
    );
    for (const kind of ['save', 'update', 'make'] as const) {
      expect(lost(kind)?.text).not.toContain('Nothing');
      expect(lost(kind)?.tone).not.toBe('danger');
      // A login the helper lost the answer for reaches no Password book row: never send the person there.
      expect(lost(kind)?.text).not.toContain('Password book');
    }
  });

  it("keeps a new held login's offer back while a save or a Make waits, so its answer is shown and Make stays held", () => {
    const at = (stage: SaveLine['stage'], guest = 7, origin: string | null = MAIN) => ({ guest, origin, stage });
    const make = { phase: 'waiting', kind: 'make' } as const;
    // The person submits a typed password while Make waits: the offer does not take the line.
    expect(offerTakesLine(at(make), 7, MAIN, false)).toBe(false);
    expect(offerTakesLine(at({ phase: 'waiting', kind: 'save' }, 7, 'https://other.example.com'), 7, MAIN, false)).toBe(
      false,
    );
    expect(makeHeld(at(make), 7, MAIN)).toBe(true);
    // Make's answer comes: the line shows it, and the offer still waits for the person to close it.
    for (const answered of [
      { phase: 'saved', kind: 'make', vault: 'W', inBook: true, filled: false },
      { phase: 'failed', kind: 'make', code: 'failed' },
      { phase: 'unknown', kind: 'make' },
    ] as const) {
      expect(offerTakesLine(at(answered), 7, MAIN, true)).toBe(false);
    }
    expect(makeHeld(at({ phase: 'unknown', kind: 'make' }), 7, MAIN)).toBe(true);
    expect(offerTakesLine(at({ phase: 'closed' }), 7, MAIN, true)).toBe(true);
    // The page shows another origin, where the answer is not shown.
    expect(offerTakesLine(at({ phase: 'unknown', kind: 'make' }), 7, 'https://other.example.com', true)).toBe(true);
    expect(offerTakesLine(at(make), 7, 'https://other.example.com', true)).toBe(false);
    // A lost-answer line shown on the page holds a new offer back too; an answered one does not.
    expect(offerTakesLine(at({ phase: 'unknown', kind: 'save' }), 7, MAIN, false)).toBe(false);
    expect(offerTakesLine(at({ phase: 'unknown', kind: 'save' }), 7, 'https://other.example.com', false)).toBe(true);
    expect(
      offerTakesLine(at({ phase: 'saved', kind: 'save', vault: 'W', inBook: true, filled: true }), 7, MAIN, false),
    ).toBe(true);
    expect(offerTakesLine(at({ phase: 'asking' }), 7, MAIN, false)).toBe(true);
    expect(offerTakesLine(null, 7, MAIN, false)).toBe(true);
    expect(offerTakesLine(at(make, 8), 7, MAIN, false)).toBe(true);
  });

  it('holds Make while a save runs, and while the shown line says the answer was lost', () => {
    const at = (stage: SaveLine['stage'], guest = 7, origin: string | null = MAIN) => ({ guest, origin, stage });
    expect(makeHeld(at({ phase: 'waiting', kind: 'save' }), 7, MAIN)).toBe(true);
    expect(makeHeld(at({ phase: 'waiting', kind: 'make' }, 7, 'https://other.example.com'), 7, MAIN)).toBe(true);
    for (const kind of ['save', 'update', 'make'] as const) {
      expect(makeHeld(at({ phase: 'unknown', kind }), 7, MAIN)).toBe(true);
    }
    // The page went to another site: the line is not shown there, and a Make there is a new login.
    expect(makeHeld(at({ phase: 'unknown', kind: 'make' }, 7, 'https://other.example.com'), 7, MAIN)).toBe(false);
    expect(makeHeld(at({ phase: 'unknown', kind: 'make' }, 8), 7, MAIN)).toBe(false);
    expect(makeHeld(at({ phase: 'failed', kind: 'make', code: 'failed' }), 7, MAIN)).toBe(false);
    expect(makeHeld(at({ phase: 'closed' }), 7, MAIN)).toBe(false);
    expect(makeHeld(at({ phase: 'saved', kind: 'make', vault: 'W', inBook: true, filled: true }), 7, MAIN)).toBe(false);
  });

  it('is wired so: a call with no answer is lost, Make asks makeHeld, and every fill out is kept and cancelled', () => {
    const tab = readFileSync(new URL('../ui/src/shell/web-page.tsx', import.meta.url), 'utf8');
    expect(tab).toContain("() => answer({ phase: 'unknown', kind }),");
    expect(tab).not.toContain("({ phase: 'failed', kind, code: 'failed' })");
    expect(tab).toContain('if (line !== null && makeHeld(line, guest, mainOrigin)) return;');
    // A new held login asks offerTakesLine, and one held back waits until the line lets it in.
    expect(tab).toContain(
      'if (carried === null && offerTakesLine(line, guest, mainOrigin, false)) offer(hold, guest, until);',
    );
    expect(tab).toContain('else waitingOffer.current = { key: hold, guest, until };');
    expect(tab).toContain('if (waiting === null || waiting.guest !== guest || carried !== null) return;');
    expect(tab).toContain(
      'if (offerTakesLine(line, waiting.guest, mainOrigin, true)) offer(waiting.key, waiting.guest, waiting.until);',
    );
    expect(tab).toContain('}, [line, guest, mainOrigin, carried]);');
    // Only an offer that takes the line moves the serial that guards a save's or a Make's answer.
    const hook = tab.slice(tab.indexOf('function usePeekSave('), tab.indexOf('const close = (): void =>'));
    expect(hook.split('serial.current += 1;')).toHaveLength(2);
    expect(tab).toContain('const out = useRef<OutFill[]>([]);');
    expect(tab).toContain('const sent = sendOutFill(out.current, current.guest);');
    expect(tab).toContain('const settled = (): void => settleOutFill(out.current, sent);');
    expect(tab).toContain('for (const guest of cancelOutFills(out.current)) void peekCancel(guest).catch(() => {});');
  });

  it('moves to the answer of each call', () => {
    expect(saveAfter('save', { ok: true, vault: 'Personal', inBook: true }, '')).toEqual({
      phase: 'saved',
      kind: 'save',
      vault: 'Personal',
      inBook: true,
      filled: true,
    });
    expect(saveAfter('save', { ok: true, vault: 'Personal', inBook: false }, '')).toMatchObject({ inBook: false });
    expect(saveAfter('make', { ok: true, vault: 'Work', inBook: true, filled: false }, '')).toEqual({
      phase: 'saved',
      kind: 'make',
      vault: 'Work',
      inBook: true,
      filled: false,
    });
    expect(saveAfter('update', { ok: true, vault: 'Personal', inBook: true }, 'Example Cloud')).toEqual({
      phase: 'updated',
      title: 'Example Cloud',
    });
    for (const kind of ['save', 'update', 'make'] as const) {
      expect(saveAfter(kind, { ok: false, code: 'refused' }, 'E')).toEqual({ phase: 'failed', kind, code: 'refused' });
    }
  });

  it('names each vault by its vault, and by its account too when the offer spans several', () => {
    expect(saveVaultChoices([PERSONAL, SHARED], ACCOUNTS).map((choice) => choice.label)).toEqual([
      'Personal',
      'Shared',
    ]);
    const two = saveVaultChoices(
      [PERSONAL, SHARED, { account: 'acc-2', vaultId: null, label: 'Personal' }, { ...PERSONAL, account: 'gone' }],
      ACCOUNTS,
    );
    expect(two.map((choice) => choice.label)).toEqual([
      'Personal · my.1password.com',
      'Shared · my.1password.com',
      'Personal · team.1password.com',
      'Personal · gone',
    ]);
    expect(new Set(two.map((choice) => choice.key)).size).toBe(4);
    expect(two[2]).toMatchObject({ account: 'acc-2', vaultId: null });
    expect(chosenVault(two, two[2]?.key ?? null)).toBe(two[2]);
    expect(chosenVault(two, null)).toBe(two[0]);
    expect(chosenVault([], null)).toBeNull();
  });
});

describe('the words', () => {
  it('use no em dash and start each line with a capital or a placeholder', () => {
    const texts: string[] = [];
    const walk = (value: unknown): void => {
      if (typeof value === 'string') texts.push(value);
      else if (typeof value === 'object' && value !== null) for (const one of Object.values(value)) walk(one);
    };
    walk(WEB.signIn);
    walk(WEB.keys.keyMenu);
    for (const text of texts) expect(text).not.toContain('—');
    for (const key of ['key', 'keyOne', 'keyMenu', 'sheetTitle', 'noLogin', 'filled', 'clearFields'] as const) {
      const first = WEB.signIn[key].charAt(0);
      expect(first).toBe(first.toUpperCase());
    }
    for (const text of [
      ...Object.values(WEB.signIn.save),
      ...Object.values(WEB.signIn.signUp),
      ...Object.values(WEB.signIn.passkey),
    ]) {
      const first = text.charAt(0);
      expect(first === '{' || first === first.toUpperCase()).toBe(true);
    }
  });
});

describe('the passkey sheet', () => {
  const ASK: PeekPasskey = { origin: MAIN, host: 'console.example.com', op: 'get', phase: 'start', at: 1_000 };
  const asked = (over: Partial<PeekPasskey> = {}, page: Partial<PeekSnapshot> = {}): PeekSnapshot =>
    snap({ passkey: { ...ASK, ...over }, ...page });

  it('on macOS says Portato cannot yet, and offers the page in the default browser', () => {
    const sheet = passkeySheetModel(asked(), match([]), 'mac', 'Safari');
    expect(sheet).toEqual({
      model: {
        label: 'This site asks for a passkey',
        title: 'console.example.com asks for a passkey',
        item: null,
        body: ['Portato cannot use passkeys on macOS yet. Apple must first approve Portato as a web browser.'],
        note: null,
        waiting: null,
        error: null,
        primary: 'Open in Safari',
        cancel: 'Close',
        focusCancel: true,
      },
      action: { kind: 'open-browser' },
      key: passkeyKey(asked()),
      live: false,
    });
    expect(passkeySheetModel(asked(), null, 'mac', 'your browser')?.model.primary).toBe('Open in your browser');
    // It stays after the request ends, until the person answers it.
    expect(passkeySheetModel(asked({ phase: 'end' }), null, 'mac', 'Safari')?.model.title).toBe(
      'console.example.com asks for a passkey',
    );
  });

  it('on macOS offers Use the password when a book login with a password fills a form of the page', () => {
    const octo = login({ id: 'b2', methods: { password: true, otp: false, passkey: true } });
    const sheet = passkeySheetModel(asked(), match([octo]), 'mac', 'Safari');
    expect(sheet?.model.primary).toBe('Use the password');
    expect(sheet?.model.cancel).toBe('Close');
    expect(sheet?.action).toEqual({ kind: 'use-password', login: octo });
    // The first that qualifies: not a passkey-only login, a missing one, or one for no form of the page.
    const passkeyOnly = login({ id: 'p', methods: { password: false, otp: false, passkey: true } });
    const missing = login({ id: 'm', missing: true });
    const elsewhere = login({ id: 'e', origins: ['https://other.example.com'] });
    expect(passkeySheetModel(asked(), match([passkeyOnly, missing, elsewhere, octo]), 'mac', 'Safari')?.action).toEqual(
      {
        kind: 'use-password',
        login: octo,
      },
    );
    for (const none of [match([passkeyOnly, missing, elsewhere]), match([octo], false), null]) {
      expect(passkeySheetModel(asked(), none, 'mac', 'Safari')?.action).toEqual({ kind: 'open-browser' });
    }
    // A form the page no longer has, or a page making a new passkey, cannot sign in with a password.
    expect(passkeySheetModel(asked({}, { forms: [] }), match([octo]), 'mac', 'Safari')?.model.primary).toBe(
      'Open in Safari',
    );
    expect(passkeySheetModel(asked({ op: 'create' }), match([octo]), 'mac', 'Safari')?.model.primary).toBe(
      'Open in Safari',
    );
  });

  it('offers only a login for the origin that asked, whose fill goes to a form at that origin', () => {
    const ID = 'https://id.example.com';
    const idForm = form({ frame: 'f2', origin: ID, host: 'id.example.com', top: false });
    const both = login({ id: 'both', origins: [MAIN, ID] });
    const idOnly = login({ id: 'id', origins: [ID] });
    const fromId = (forms: PeekForm[]) => asked({ origin: ID, host: 'id.example.com' }, { forms });
    // A frame at another origin asks: the top page's login is not offered for it.
    expect(passkeySheetModel(fromId([form()]), match([login()]), 'mac', 'Safari')?.action).toEqual({
      kind: 'open-browser',
    });
    // Its own login is, when it fills a form at that origin.
    expect(passkeySheetModel(fromId([form(), idForm]), match([login(), idOnly]), 'mac', 'Safari')?.action).toEqual({
      kind: 'use-password',
      login: idOnly,
    });
    // A login of both origins would fill the top form first: not the origin that asked.
    expect(passkeySheetModel(fromId([form(), idForm]), match([both]), 'mac', 'Safari')?.action).toEqual({
      kind: 'open-browser',
    });
    expect(passkeySheetModel(fromId([idForm]), match([both]), 'mac', 'Safari')?.action).toEqual({
      kind: 'use-password',
      login: both,
    });
    // The top page asks: its login fills the top form, not the frame's.
    expect(passkeySheetModel(asked({}, { forms: [idForm] }), match([both]), 'mac', 'Safari')?.action).toEqual({
      kind: 'open-browser',
    });
  });

  it('takes the focus on Cancel, as the page opened it, and waits while the person edits the address', () => {
    const octo = login({ id: 'b2', methods: { password: true, otp: false, passkey: true } });
    for (const os of ['mac', 'windows'] as const) {
      expect(passkeySheetModel(asked(), match([octo]), os, 'Safari')?.model.focusCancel).toBe(true);
      expect(passkeySheetModel(asked(), match([octo]), os, 'Safari', null, true)).toBeNull();
      expect(passkeySheetModel(asked(), match([octo]), os, 'Safari', null, false)).not.toBeNull();
    }
    // A sheet the person opened takes the focus on its primary.
    expect(sheetModel(snap(), octo, form(), 'asking', null, 'mac', false).focusCancel).toBeUndefined();
  });

  it('on Windows waits beside Windows Security while the request is open, with Cancel only', () => {
    const sheet = passkeySheetModel(asked(), match([login()]), 'windows', 'Edge');
    expect(sheet).toEqual({
      model: {
        label: 'Sign in with a passkey',
        title: 'Sign in to console.example.com with a passkey',
        item: null,
        body: [],
        note: null,
        waiting: 'Waiting for Windows Security',
        error: null,
        primary: null,
        cancel: 'Cancel',
        focusCancel: true,
      },
      action: null,
      key: passkeyKey(asked()),
      live: true,
    });
    const create = passkeySheetModel(asked({ op: 'create' }), null, 'windows', 'Edge');
    expect(create?.model.label).toBe('Make a passkey');
    expect(create?.model.title).toBe('Make a passkey for console.example.com');
    // It closes itself when the request ends.
    expect(passkeySheetModel(asked({ phase: 'end' }), null, 'windows', 'Edge')).toBeNull();
  });

  it('shows nothing on Linux, with no request, or once the person closed that request', () => {
    expect(passkeySheetModel(asked(), match([login()]), 'linux', 'Firefox')).toBeNull();
    expect(passkeySheetModel(snap(), null, 'mac', 'Safari')).toBeNull();
    expect(passkeySheetModel(null, null, 'windows', 'Edge')).toBeNull();
    const closed = passkeyKey(asked());
    for (const os of ['mac', 'windows'] as const) {
      expect(passkeySheetModel(asked(), null, os, 'Safari', closed)).toBeNull();
      // A new request (a new start) shows again.
      expect(passkeySheetModel(asked({ at: 7_000 }), null, os, 'Safari', closed)).not.toBeNull();
      expect(passkeySheetModel(asked({}, { guest: 8 }), null, os, 'Safari', closed)).not.toBeNull();
    }
    // The end of the request it closed stays closed.
    expect(passkeySheetModel(asked({ phase: 'end' }), null, 'mac', 'Safari', closed)).toBeNull();
  });

  it('tells the Password book once per request, even one MAIN shows only as ended', () => {
    expect(passkeyAsked(asked())).toEqual({ key: passkeyKey(asked()), origin: MAIN });
    // A request that settled within MAIN's push delay reaches the page only as ended.
    expect(passkeyAsked(asked({ phase: 'end' }))).toEqual({ key: passkeyKey(asked()), origin: MAIN });
    expect(passkeyAsked(snap())).toBeNull();
    expect(passkeyAsked(null)).toBeNull();
    expect(passkeyKey(asked())).toBe(passkeyKey(asked({ phase: 'end' })));
    expect(passkeyKey(asked())).not.toBe(passkeyKey(asked({ op: 'create' })));
    expect(passkeyKey(snap())).toBeNull();
  });

  it('is wired so: the tab hides it while editing, a fill sheet closes it, and the sheet focuses as it says', () => {
    const tab = readFileSync(new URL('../ui/src/shell/web-page.tsx', import.meta.url), 'utf8');
    const between = (text: string, from: string, to: string): string => {
      const at = text.indexOf(from);
      expect(at, from).toBeGreaterThanOrEqual(0);
      return text.slice(at, text.indexOf(to, at));
    };
    expect(tab).toContain(
      'const passkey = sheet === null ? passkeySheetModel(signin, match, os, outside.name, passkeyClosed, hidden) : null;',
    );
    const open = between(tab, 'const open = (login: PeekLogin', 'const form = at ?? chooseFrame(signin, login);');
    expect(open).toContain('const request = passkeyKey(signin);');
    expect(open).toContain('if (request !== null) setPasskeyClosed(request);');
    expect(tab).toContain('const asked = passkeyAsked(signin);');
    const sheet = readFileSync(new URL('../ui/src/shell/peek-sheet.tsx', import.meta.url), 'utf8');
    expect(sheet).toContain('const focusCancel = model?.focusCancel === true;');
    expect(sheet).toContain(
      '(focusCancel ? cancel.current : (primary.current ?? cancel.current))?.focus({ preventScroll: true });',
    );
  });
});

describe('the hint under a focused field', () => {
  const at = (over: Partial<PeekFieldAt> = {}): PeekFieldAt =>
    ({
      guest: 7,
      frame: 'f1',
      role: 'username',
      rect: { x: 10, y: 100, width: 300, height: 32 },
      viewport: { width: 1280, height: 800 },
      ...over,
    }) as PeekFieldAt;
  const ids = (model: ReturnType<typeof hintModel>) => model?.rows.map((row) => [row.id, row.missing]) ?? null;
  const S = WEB.signIn;
  const codeOnly = { password: false, otp: true, passkey: false };

  it('lists the logins that can fill the field, those 1Password still has first, and counts only the rest of those', () => {
    const gone = (id: string) => login({ id, title: `Gone ${id}`, missing: true });
    const logins = [
      gone('m1'),
      gone('m2'),
      gone('m3'),
      login({ id: 'o1', title: 'Code only', methods: codeOnly }),
      login({ id: 'g1', title: 'Good' }),
    ];
    const model = hintModel(snap(), match(logins), at(), false, true);
    expect(ids(model)).toEqual([
      ['g1', false],
      ['m1', true],
      ['m2', true],
    ]);
    expect(model?.rows[0]?.line).toBe(S.hint.fill);
    expect(model?.more).toBe(withKeys(S.hint.more.replace('{n}', '1'), WEB.keys.keyMenu, true));
    expect(model?.live).toBe(
      `${S.hint.liveOne.replace('{title}', 'Good')} ${S.hint.liveKeys.replace('{keys}', WEB.keys.keyMenu.mac)}`,
    );
    expect(hintModel(snap(), match(logins.slice(0, 4)), at(), false, true)).toBeNull();
  });

  it('under a code field, lists the logins with a one-time code for its code form, while a code is what comes next', () => {
    const code = form({ frame: 'c1', kind: 'code' });
    const logins = [
      login({ id: 'p1', title: 'Password only', methods: { password: true, otp: false, passkey: false } }),
    ];
    logins.push(login({ id: 'g1', title: 'Good' }), login({ id: 'o1', title: 'Code only', methods: codeOnly }));
    const field = at({ frame: 'c1', role: 'code' });
    const page = (flow: PeekFlow | null) => snap({ forms: [form(), code], flow });
    const prompt: PeekFlow = { phase: 'code', title: 'Good', host: code.host, frame: 'c1' };
    for (const flow of [null, prompt, { phase: 'filled', title: 'Good', host: code.host, until: 1 } as const]) {
      const model = hintModel(page(flow), match(logins), field, false, false);
      expect(ids(model), JSON.stringify(flow)).toEqual([
        ['g1', false],
        ['o1', false],
      ]);
      expect(model?.form).toEqual(code);
      expect(model?.rows.map((row) => row.line)).toEqual([S.hint.code, S.hint.code]);
      expect(model?.live).toBe(
        `${S.hint.liveCodeMany.replace('{n}', '2')} ${S.hint.liveKeys.replace('{keys}', WEB.keys.keyMenu.other)}`,
      );
    }
    const quiet: PeekFlow[] = [
      { phase: 'waiting', title: 'Good', host: code.host, step: 'code-only' },
      { phase: 'code-filled', title: 'Good', host: code.host, until: 1 },
    ];
    for (const flow of quiet) expect(hintModel(page(flow), match(logins), field, false, false)).toBeNull();
    // The login field of the same page stays quiet while the code prompt asks, and a code field needs a code form.
    expect(hintModel(page(prompt), match(logins), at(), false, false)).toBeNull();
    expect(hintModel(page(null), match(logins), at({ role: 'code' }), false, false)).toBeNull();
  });

  it('under a code field of a page that also makes a new password, shows while a login can fill its code; the key stays the sign-up one', () => {
    const code = form({ frame: 'c1', kind: 'code' });
    const reset = snap({ forms: [form({ frame: 'n1', kind: 'signup' }), code] });
    const field = at({ frame: 'c1', role: 'code' });
    const logins = [login({ id: 'g1', title: 'Good' })];
    expect(keyButtonModel(reset, match(logins))).toMatchObject({ visible: true, dot: false });
    expect(signUpMenuModel(reset, match(logins))).not.toBeNull();
    expect(ids(hintModel(reset, match(logins), field, false, true))).toEqual([['g1', false]]);
    expect(menuCodeForm(reset, logins[0] as PeekLogin, hintModel(reset, match(logins), field, false, true))).toEqual(
      code,
    );
    // Peek off, a page it may not fill, or no login that can fill the code: no hint.
    expect(hintModel(reset, match(logins, false), field, false, true)).toBeNull();
    expect(hintModel({ ...reset, fillable: false }, match(logins), field, false, true)).toBeNull();
    expect(hintModel(reset, match([login({ missing: true })]), field, false, true)).toBeNull();
    expect(hintModel(reset, match([login({ methods: { ...codeOnly, otp: false } })]), field, false, true)).toBeNull();
    expect(hintModel(reset, match([login({ origins: ['https://other.example'] })]), field, false, true)).toBeNull();
    // A login field there still needs the key's dot.
    const both = snap({ forms: [form({ frame: 'n1', kind: 'signup' }), form({ frame: 'l1' })] });
    expect(hintModel(both, match(logins), at({ frame: 'l1' }), false, true)).not.toBeNull();
    expect(hintModel(reset, match(logins), at({ frame: 'n1', role: 'password' }), false, true)).toBeNull();
    // The key menu lists no login there: every one shows, and no line points to it for more.
    const many = ['a', 'b', 'c', 'd'].map((id) => login({ id, title: id }));
    const all = hintModel(reset, match(many), field, false, true);
    expect(all?.rows.map((row) => row.id)).toEqual(['a', 'b', 'c', 'd']);
    expect(all?.more).toBeNull();
    // Nor does the hint name the key menu's keys there: that menu cannot pick a code.
    expect(all?.foot).toBeNull();
    expect(all?.live).toBe(S.hint.liveCodeMany.replace('{n}', '4'));
    expect(hintModel(reset, match(logins), field, false, true)?.live).toBe(
      S.hint.liveCodeOne.replace('{title}', 'Good'),
    );
    expect(hintModel(snap({ forms: [code] }), match(many), field, false, true)?.rows).toHaveLength(HINT_ROWS_MAX);
  });

  it("rides the approval of the person's own fill of the same login on the page, whatever the line names", () => {
    const code = form({ frame: 'c1', kind: 'code', top: false });
    const filled = { guest: 7, pick: { book: 'b1' }, otp: true };
    // Password and code on one page (the line says filled), a code prompt that names another code form, or none.
    const flows: Array<PeekFlow | null> = [
      { phase: 'filled', title: 'Example Cloud', host: code.host, until: 1 },
      { phase: 'code', title: 'Example Cloud', host: code.host, frame: 'c2' },
      { phase: 'code', title: 'Example Cloud', host: code.host, frame: 'c1' },
      { phase: 'signed-in', title: 'Example Cloud', host: code.host },
      null,
    ];
    for (const flow of flows) {
      expect(ridesGrant(snap({ forms: [form(), code], flow }), filled, login()), JSON.stringify(flow)).toBe(true);
    }
    // No fill of the person's on this page, of another login, one with no code, or one search found: its own sheet.
    const page = snap({ forms: [code] });
    expect(ridesGrant(page, null, login())).toBe(false);
    expect(ridesGrant(page, { ...filled, guest: 8 }, login())).toBe(false);
    expect(ridesGrant(page, filled, login({ id: 'b2' }))).toBe(false);
    expect(ridesGrant(page, { ...filled, otp: false }, login())).toBe(false);
    expect(ridesGrant(page, { guest: 7, pick: { account: 'a', vaultId: 'v', itemId: 'b1' }, otp: true }, login())).toBe(
      false,
    );
  });

  it('after a ride, asks on the sheet with no line when MAIN holds no approval for the code, and tells any other refusal', () => {
    expect(codeRideAfter({ ok: true, filled: ['one-time code'] })).toBeNull();
    expect(codeRideAfter({ ok: false, code: 'cancelled' })).toBeNull();
    expect(codeRideAfter({ ok: false, code: 'no-grant' })).toBe('sheet');
    for (const code of ALL_CODES.filter((one) => one !== 'cancelled' && one !== 'no-grant')) {
      expect(codeRideAfter({ ok: false, code }), code).toBe(code);
    }
  });

  it("is wired so: a code pick rides the person's fill first, and only no-grant opens the code's own sheet", () => {
    const tab = readFileSync(new URL('../ui/src/shell/web-page.tsx', import.meta.url), 'utf8');
    const from = tab.indexOf('const pickCode = (login: PeekLogin, form: PeekForm): void => {');
    expect(from).toBeGreaterThanOrEqual(0);
    const pickCode = tab.slice(from, tab.indexOf('const pick = (', from));
    expect(pickCode).toContain('if (!ridesGrant(signin, filled, login)) return ask();');
    expect(pickCode).toContain(
      "peekFill({ guest, frame: form.frame, origin: form.origin, pick: filled.pick, step: 'code' })",
    );
    expect(pickCode).toContain('if (serial.current === mine) ask();');
    expect(pickCode).toContain('} else if (after !== null) setCodeRefused({ guest, code: after });');
    expect(pickCode).not.toContain('flow');
    expect(tab).toContain("if (phase !== 'refused' && phase !== 'waiting') setCodeRefused(null);");
  });

  it("finds the code form a login's code alone fills only where the login has a code and no login form of its own", () => {
    const code = form({ frame: 'c1', kind: 'code', top: false });
    const top = form({ frame: 'c2', kind: 'code' });
    expect(chooseCodeFrame(snap({ forms: [code, top] }), login())).toEqual(top);
    expect(chooseCodeFrame(snap({ forms: [code] }), login())).toEqual(code);
    expect(chooseCodeFrame(snap({ forms: [code] }), login({ methods: { ...codeOnly, otp: false } }))).toBeNull();
    expect(chooseCodeFrame(snap({ forms: [form(), code] }), login())).toBeNull();
    expect(chooseCodeFrame(snap({ forms: [code] }), login({ origins: ['https://other.example'] }))).toBeNull();
    expect(retryForm(snap({ forms: [code] }), login(), code, 'code-only')).toEqual({ form: code, send: true });
    expect(retryForm(snap({ forms: [code] }), login(), code)).toEqual({ form: null, send: false });
  });

  it('on a page with a login form too, sends a key menu pick under a code hint to its code form, and Try again keeps it', () => {
    const code = form({ frame: 'c1', kind: 'code', top: false });
    const page = snap({ forms: [form(), code] });
    const codeHint = hintModel(page, match([login()]), at({ frame: 'c1', role: 'code' }), false, true);
    expect(codeHint?.form).toEqual(code);
    expect(menuCodeForm(page, login(), codeHint)).toEqual(code);
    // A login hint or none, a login with no code or not for the code form's origin, the code form gone, or another
    // page: the rule with no hint, so the login's own sheet here.
    expect(menuCodeForm(page, login(), hintModel(page, match([login()]), at(), false, true))).toBeNull();
    expect(menuCodeForm(page, login(), null)).toBeNull();
    expect(menuCodeForm(page, login({ methods: { ...codeOnly, otp: false } }), codeHint)).toBeNull();
    expect(menuCodeForm(page, login({ origins: ['https://other.example'] }), codeHint)).toBeNull();
    expect(menuCodeForm(snap(), login(), codeHint)).toBeNull();
    expect(menuCodeForm({ ...page, guest: 8 }, login(), codeHint)).toBeNull();
    const moved = form({ frame: 'c1', kind: 'code', top: false, origin: 'https://login.example.com' });
    expect(
      menuCodeForm(snap({ forms: [form(), moved] }), login({ origins: [MAIN, moved.origin] }), codeHint),
    ).toBeNull();
    // With no login form of its own, the code form it fills alone, as before.
    expect(menuCodeForm(snap({ forms: [code] }), login(), null)).toEqual(code);

    expect(retryForm(page, login(), code, 'code-only')).toEqual({ form: code, send: true });
    // Gone, or now at another origin: the rule with no hint, asked again, never sent unseen.
    const other = form({ frame: 'c2', kind: 'code' });
    expect(retryForm(snap({ forms: [other] }), login(), code, 'code-only')).toEqual({ form: other, send: false });
    expect(retryForm(snap({ forms: [form(), other] }), login(), code, 'code-only')).toEqual({
      form: null,
      send: false,
    });
    expect(retryForm(snap({ forms: [form(), moved] }), login(), code, 'code-only')).toEqual({
      form: null,
      send: false,
    });
    // A login sheet keeps the rule it had.
    expect(retryForm(page, login(), form())).toEqual({ form: form(), send: true });
  });

  it('is wired so: the key menu keeps the hint it opened over, from its key press too, and its pick asks menuCodeForm', () => {
    const tab = readFileSync(new URL('../ui/src/shell/web-page.tsx', import.meta.url), 'utf8');
    expect(tab).toContain('hintNow.current = hint;');
    expect(tab).toContain('const openPicker = useCallback((): void => openMenu(hintNow.current), [openMenu]);');
    expect(tab).toContain('if (next) openMenu(pressHint.current ?? hintNow.current);');
    expect(tab).toContain('const code = signin === null ? null : menuCodeForm(signin, login, menuHint.current);');
    expect(tab).toContain('const next = retryForm(signin, sheet.login, sheet.form, sheet.step);');
    expect(tab).toContain('onPress={signIn.onKeyPress}');
    const key = readFileSync(new URL('../ui/src/shell/peek-key.tsx', import.meta.url), 'utf8');
    expect(key).toContain('onPointerDown={onPress}');
  });

  it('asks for a code alone on its own sheet, which names the site and says only the code is filled', () => {
    const code = form({ frame: 'c1', kind: 'code' });
    const sheet = (phase: 'asking' | 'error', why: PeekCode | null) =>
      sheetModel(snap({ forms: [code] }), login(), code, phase, why, 'mac', false, 'code-only');
    expect(sheet('asking', null)).toMatchObject({
      title: S.codeSheetTitle,
      body: ['Portato fills only the one-time code on ', { strong: code.host }, '.'],
      primary: S.fill,
    });
    expect(sheet('error', 'no-field').error).toBe(S.noCode);
    expect(sheet('error', 'get-form').error).toBe(S.getFormCode);
    expect(sheet('error', 'not-for-site').error).toBe(S.notForSite);
  });
});
