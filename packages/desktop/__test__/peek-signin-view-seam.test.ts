/**
 * The page's Sign in with 1Password rules (`ui/src/lib/peek-signin-view.ts`) over what the real chain gives them: the
 * snapshots MAIN's real coordinator pushes through the real Electron glue during a real fill (real helper, fake SDK,
 * the real frame preload, its forms and submit reports), and the `PeekMatch` and fill answers of the dashboard's real
 * `PeekService`. Each crosses a `structuredClone` before a view function reads it. The real `@1password/sdk` is never
 * loaded here.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  cancelOutFills,
  chooseFrame,
  chosenVault,
  clearsCancelledFill,
  codeForm,
  keyButtonModel,
  makeTarget,
  matchOrigins,
  type NoticeKnown,
  noticeModel,
  type OutFill,
  PEEK_FILL_CALL_MS,
  PEEK_SAVE_CALL_MS,
  pickerModel,
  saveAfter,
  type SaveLine,
  saveNoticeModel,
  saveVaultChoices,
  sendOutFill,
  sheetAfter,
  sheetModel,
  signUpMenuModel,
} from '../../dashboard/ui/src/lib/peek-signin-view.js';
import {
  type PeekFillResult,
  type PeekLogin,
  type PeekSnapshot,
  readPeekSnapshot,
} from '../../dashboard/ui/src/lib/peek-types.js';
import { PEEK_CALL_CAP_MS } from '../src/control-panel/liveness.js';
import { HELPER_OP_MS, HELPER_STUCK_MS } from '../src/main/onepassword-host.js';
import { PUSH_DEBOUNCE_MS } from '../src/main/peek-signin.js';
import { SETTLE_MS } from '../src/main/signin-verdict.js';
import {
  FILL_WAIT_MS,
  FRAME_ANSWER_MS,
  FRAME_CLEAR_CHANNEL,
  FRAME_FILL_CHANNEL,
  type FrameFill,
  SAVE_WAIT_MS,
  TYPED_HOLD_MS,
  USERNAME_ASK_MS,
} from '../src/onepassword/peek-protocol.js';
import type { FieldInfo } from '../src/preload/frame.cjs';
import { cleanSeams, GITHUB_FIELDS, MADE_PASSWORD, PASSWORD, seam, turn, until } from './peek-seam-fixture.js';

beforeEach(() => {
  // Timers are fake; `setImmediate` stays real, as the IPC turn and the book file's I/O need it.
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
});

afterEach(() => {
  vi.useRealTimers();
  cleanSeams();
});

describe('the page view over the real chain', () => {
  it('waits for a fill on the route past MAIN’s whole wait', () => {
    expect(PEEK_FILL_CALL_MS).toBeGreaterThan(FILL_WAIT_MS + FRAME_ANSWER_MS);
  });

  it('shows the key, the picker, the sheet and the filled line, and none of them carries the value', async () => {
    const s = seam();
    await s.book.add({
      account: 'Personal',
      picks: [
        { vaultId: 'v1', itemId: 'github' },
        { vaultId: 'v1', itemId: 'github-work' },
        { vaultId: 'v1', itemId: 'linear' },
      ],
    });
    const linear = (await s.book.state()).logins.find((one) => one.title === 'Linear');
    if (linear === undefined) throw new Error('the book did not add Linear');
    const models: unknown[] = [];
    const latest = (): PeekSnapshot => {
      vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
      const snapshot = s.snapshots.at(-1);
      if (snapshot === undefined) throw new Error('the window got no snapshot');
      return structuredClone(snapshot);
    };

    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    const page = latest();
    expect(matchOrigins(page)).toEqual(['https://github.com']);
    const match = structuredClone(await s.peek.matchLogins(matchOrigins(page)));

    const key = keyButtonModel(page, match);
    expect(key).toEqual({ visible: true, dot: true, label: 'Sign in with 1Password, 2 logins for this site' });
    const picker = pickerModel(page, match);
    expect(picker).toMatchObject({
      header: 'Sign in to github.com',
      empty: null,
      rows: [
        { letter: 'G', title: 'GitHub', line: 'octo · Personal', methods: 'Password' },
        { letter: 'G', title: 'GitHub work', line: 'octo@example.com · Personal', methods: 'Password, code' },
      ],
    });
    models.push(key, picker);

    const github = match.logins.find((one) => one.title === 'GitHub');
    const work = match.logins.find((one) => one.title === 'GitHub work');
    if (github === undefined || work === undefined) throw new Error('the match lacks a login');
    const form = chooseFrame(page, github);
    expect(form).toMatchObject({ origin: 'https://github.com', host: 'github.com', kind: 'login', top: true });
    if (form === null) throw new Error('no frame to fill');
    expect(chooseFrame(page, work)).toEqual(form);

    const asking = (one: PeekLogin) => sheetModel(page, one, form, 'asking', null, 'mac');
    expect(asking(github)).toMatchObject({
      item: { letter: 'G', title: 'GitHub', line: 'octo', dimmed: false },
      body: ['Portato fills the username and password on ', { strong: 'github.com' }, '.'],
      note: '1Password may ask for Touch ID.',
      primary: 'Fill',
    });
    expect(asking(work).body).toEqual([
      'Portato fills the email and password on ',
      { strong: 'github.com' },
      ', and the one-time code if the next page asks within 2 minutes.',
    ]);
    models.push(asking(github), asking(work));

    // A login that lists another site: MAIN refuses, the sheet says why, and no line shows under the toolbar.
    const refused = structuredClone(
      await s.peek.fill({ guest: 7, frame: form.frame, origin: form.origin, pick: { book: linear.id }, step: 'login' }),
    );
    const stage = sheetAfter(refused);
    expect(stage).toEqual({ phase: 'error', code: 'not-for-site' });
    if (stage?.phase !== 'error') throw new Error('the refusal did not reach the sheet');
    const said = sheetModel(page, github, form, 'error', stage.code, 'mac');
    expect(said).toMatchObject({
      item: null,
      error:
        'Portato fills a login only on a site that the login lists. To use it here, add this site to the login in 1Password.',
      primary: null,
    });
    const afterRefusal = latest();
    expect(afterRefusal.flow).toMatchObject({ phase: 'refused', code: 'not-for-site' });
    expect(noticeModel(afterRefusal)).toBeNull();
    models.push(said);

    // The person's fill: while the frame has not answered, the page's snapshot says it is running.
    const deliver = s.frameDocument.deliver;
    s.frameDocument.deliver = () => {};
    let result: unknown = null;
    void s.peek
      .fill({ guest: 7, frame: form.frame, origin: form.origin, pick: { book: github.id }, step: 'login' })
      .then((value) => (result = value));
    await until(() => s.toFrame.length === 1);
    const waiting = latest();
    expect(waiting.flow).toMatchObject({ phase: 'waiting', title: 'GitHub', host: 'github.com', step: 'login' });
    expect(noticeModel(waiting)).toBeNull();
    const waitSheet = sheetModel(waiting, github, form, 'waiting', null, 'mac');
    expect(waitSheet).toMatchObject({ waiting: 'Waiting for 1Password', primary: null, error: null });
    models.push(waitSheet, keyButtonModel(waiting, match));

    s.frameDocument.deliver = deliver;
    deliver(FRAME_FILL_CHANNEL, s.toFrame[0]?.payload);
    await until(() => result !== null);
    expect(sheetAfter(structuredClone(result) as Parameters<typeof sheetAfter>[0])).toBeNull();
    const filled = latest();
    const notice = noticeModel(filled);
    expect(notice).toEqual({
      tone: 'neutral',
      text: 'Filled from GitHub. Press Sign in on the page.',
      live: false,
      actions: [{ label: 'Clear fields', kind: 'clear', primary: false }],
      close: null,
    });
    models.push(notice, keyButtonModel(filled, match), pickerModel(filled, match));

    // Clear fields: the line goes.
    await s.peek.clear(7);
    await until(() => s.signin.snapshot(7)?.flow === null);
    expect(noticeModel(latest())).toBeNull();

    expect(s.signin.heldValues()).toBe(0);
    const text = JSON.stringify(models);
    expect(text).not.toContain(PASSWORD);
    expect(text).not.toContain('S3CRET');
    s.guest.emit('destroyed');
    s.host.dispose();
  });
});

describe('Cancel on the sheet, over the real chain', () => {
  /** A seam whose book holds GitHub work, on github.com/login; `send` is the sheet's Fill of it. */
  async function sheetSeam() {
    const s = seam();
    await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github-work' }] });
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const page = readPeekSnapshot(structuredClone(s.snapshots.at(-1)));
    const match = structuredClone(await s.peek.matchLogins(['https://github.com']));
    const work = match.logins[0];
    const form = page === null || work === undefined ? null : chooseFrame(page, work);
    if (work === undefined || form === null) throw new Error('the page has no form for GitHub work');
    const send = (): Promise<PeekFillResult> =>
      s.peek.fill({ guest: 7, frame: form.frame, origin: form.origin, pick: { book: work.id }, step: 'login' });
    const sent = (channel: string) => s.toFrame.filter((one) => one.channel === channel);
    return { s, send, sent };
  }

  it('clears a fill MAIN finished just before the Cancel reached it, and drops its code grant', async () => {
    const { s, send, sent } = await sheetSeam();
    const outs: OutFill[] = [];
    const out = sendOutFill(outs, 7);
    // MAIN filled and answered; the person presses Cancel before that answer reaches the page.
    const result = structuredClone(await send());
    expect(result).toEqual({ ok: true, filled: ['username', 'password'] });
    const fill = sent(FRAME_FILL_CHANNEL)[0]?.payload as FrameFill;
    expect(cancelOutFills(outs)).toEqual([7]);
    await s.peek.cancel(7);
    // MAIN had no fill running, so its cancel stopped nothing.
    expect(sent(FRAME_CLEAR_CHANNEL)).toEqual([]);
    expect((await s.peek.targets())[0]?.grant).not.toBeNull();

    expect(clearsCancelledFill(out, result)).toBe(true);
    await s.peek.clear(out.guest);
    expect(sent(FRAME_CLEAR_CHANNEL)).toEqual([{ channel: FRAME_CLEAR_CHANNEL, payload: { fillId: fill.fillId } }]);
    await until(() => s.frameDocument.inputs.every((input) => input.log.at(-3) === 'value='));
    expect((await s.peek.targets())[0]?.grant).toBeNull();
    await until(() => s.signin.snapshot(7)?.flow === null);
    expect(s.signin.heldValues()).toBe(0);
    s.host.dispose();
  });

  it('keeps no clear for a fill that answered before any Cancel, or that the Cancel stopped', () => {
    const filled: PeekFillResult = { ok: true, filled: ['username', 'password'] };
    expect(clearsCancelledFill({ guest: 7, cancelled: false }, filled)).toBe(false);
    expect(clearsCancelledFill({ guest: 7, cancelled: true }, { ok: false, code: 'cancelled' })).toBe(false);
    expect(cancelOutFills([])).toEqual([]);
  });

  it('fills past 2 minutes from the sheet’s Fill, as MAIN’s wait starts when the call reaches it', async () => {
    const { s, send, sent } = await sheetSeam();
    const release = s.holdHelper();
    // The call reaches MAIN a moment after the person pressed Fill.
    vi.advanceTimersByTime(50);
    let result: PeekFillResult | null = null;
    void send().then((value) => (result = value));
    await until(() => s.signin.snapshot(7)?.flow?.phase === 'waiting');
    vi.advanceTimersByTime(FILL_WAIT_MS - 50);
    expect(s.signin.snapshot(7)?.flow?.phase).toBe('waiting');
    release();
    await until(() => result !== null);
    expect(result).toEqual({ ok: true, filled: ['username', 'password'] });
    expect(sent(FRAME_FILL_CHANNEL)).toHaveLength(1);
    s.host.dispose();
  });

  it('stops in MAIN a fill still asking 1Password 2 minutes after Fill, so a later answer fills nothing', async () => {
    const { s, send, sent } = await sheetSeam();
    const release = s.holdHelper();
    const outs: OutFill[] = [];
    sendOutFill(outs, 7);
    vi.advanceTimersByTime(50);
    let result: PeekFillResult | null = null;
    void send().then((value) => (result = value));
    await until(() => s.signin.snapshot(7)?.flow?.phase === 'waiting');
    vi.advanceTimersByTime(FILL_WAIT_MS - 50);
    expect(s.signin.snapshot(7)?.flow?.phase).toBe('waiting');

    for (const guest of cancelOutFills(outs)) await s.peek.cancel(guest);
    await until(() => result !== null);
    expect(result).toEqual({ ok: false, code: 'cancelled' });
    release();
    for (let i = 0; i < 20; i += 1) await turn();
    expect(sent(FRAME_FILL_CHANNEL)).toEqual([]);
    expect((await s.peek.targets())[0]?.grant).toBeNull();
    expect(s.signin.heldValues()).toBe(0);
    s.host.dispose();
  });
});

/** GitHub's two-factor page: one code field. */
const CODE_FIELDS: FieldInfo[] = [
  {
    type: 'text',
    secret: false,
    autocomplete: 'one-time-code',
    name: 'app_otp',
    id: 'app_totp',
    label: '',
    placeholder: '',
    maxLength: 6,
    visible: true,
    readOnly: false,
    disabled: false,
    form: 0,
    getForm: false,
  },
];

describe('the line after the sign-in, over the real chain', () => {
  /** A seam whose book holds GitHub work (a password and a code), filled into github.com/login by the person. */
  async function filledSeam() {
    const s = seam();
    await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github-work' }] });
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const match = structuredClone(await s.peek.matchLogins(['https://github.com']));
    const work = match.logins[0];
    if (work === undefined) throw new Error('the book did not match GitHub work');
    const result = await s.peek.fill({
      guest: 7,
      frame: s.snapshots.at(-1)?.forms[0]?.frame ?? '',
      origin: 'https://github.com',
      pick: { book: work.id },
      step: 'login',
    });
    expect(result).toEqual({ ok: true, filled: ['username', 'password'] });
    const fill = s.toFrame.find((one) => one.channel === FRAME_FILL_CHANNEL)?.payload as FrameFill;
    /** The page's own read of MAIN's latest snapshot. */
    const latest = (): PeekSnapshot => {
      vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
      const read = readPeekSnapshot(structuredClone(s.snapshots.at(-1)));
      if (read === null) throw new Error('the page cannot read the snapshot');
      return read;
    };
    const known: NoticeKnown = { otp: work.methods.otp, codeRefused: null, os: 'mac' };
    const clears = () => s.toFrame.filter((one) => one.channel === FRAME_CLEAR_CHANNEL);
    return { s, work, fill, latest, known, clears };
  }

  it('a new page with no sign-in form for a moment is signed in', async () => {
    const { s, latest, known, clears } = await filledSeam();
    s.frameDocument.submit();
    await turn();
    s.navigate('https://github.com/', []).show();
    await turn();
    await turn();
    // The new page took the filled line away; the verdict waits for the page to settle.
    vi.advanceTimersByTime(SETTLE_MS - 1 - PUSH_DEBOUNCE_MS);
    expect(noticeModel(latest(), known)).toBeNull();
    vi.advanceTimersByTime(1);
    expect(noticeModel(latest(), known)).toEqual({
      tone: 'success',
      text: 'Signed in to github.com',
      live: false,
      actions: [],
      close: 'Close',
    });
    expect(clears()).toEqual([]);
    s.host.dispose();
  });

  it('the sign-in form again failed: the line says so, and MAIN sent exactly one clear to the filled frame', async () => {
    const { s, fill, latest, known, clears } = await filledSeam();
    s.frameDocument.submit();
    await turn();
    s.navigate('https://github.com/login', GITHUB_FIELDS).show();
    await until(() => s.signin.snapshot(7)?.flow?.phase === 'failed');
    expect(noticeModel(latest(), known)).toMatchObject({
      tone: 'danger',
      text: 'The sign-in did not work. Portato cleared what it filled.',
      actions: [{ kind: 'try-another' }, { kind: 'open-1password' }],
    });
    expect(clears()).toEqual([{ channel: FRAME_CLEAR_CHANNEL, payload: { fillId: fill.fillId } }]);
    vi.advanceTimersByTime(FILL_WAIT_MS);
    expect(clears()).toHaveLength(1);
    // Open in 1Password: MAIN opens the app.
    await s.peek.openOnePassword();
    expect(s.opened()).toBe(1);
    s.host.dispose();
  });

  it('a code form next offers Fill code, and the code fill goes to that form', async () => {
    const { s, work, latest, known } = await filledSeam();
    s.frameDocument.submit();
    await turn();
    const twoFactor = s.navigate('https://github.com/sessions/two-factor', CODE_FIELDS);
    twoFactor.show();
    await until(() => s.signin.snapshot(7)?.flow?.phase === 'code');
    const asking = latest();
    expect(noticeModel(asking, known)).toEqual({
      tone: 'neutral',
      text: 'This page asks for a one-time code. GitHub work has one.',
      live: false,
      actions: [{ label: 'Fill code', kind: 'fill-code', primary: true }],
      close: null,
    });
    const form = codeForm(asking);
    if (form === null) throw new Error('the page shows no code form');
    const result = await s.peek.fill({
      guest: 7,
      frame: form.frame,
      origin: form.origin,
      pick: { book: work.id },
      step: 'code',
    });
    expect(result).toEqual({ ok: true, filled: ['one-time code'] });
    expect(twoFactor.inputs[0]?.log).toContain('value=S3CRET-482913');
    expect(noticeModel(latest(), known)).toBeNull();
    expect(s.signin.heldValues()).toBe(0);
    expect(JSON.stringify(s.snapshots)).not.toContain('S3CRET');
    s.host.dispose();
  });

  it('a page that goes to another site before the code says the code stays behind', async () => {
    const { s, latest, known } = await filledSeam();
    s.navigate('https://evil.test/verify', CODE_FIELDS).show();
    await until(() => s.signin.snapshot(7)?.flow?.phase === 'left');
    expect(noticeModel(latest(), known)).toEqual({
      tone: 'neutral',
      text: 'Portato does not carry the one-time code to another site. Pick the login again there.',
      live: false,
      actions: [],
      close: 'Close',
    });
    s.host.dispose();
  });
});

describe('the save line and the sign-up menu, over the real chain', () => {
  const TYPED = 'S3CRET-typed-51ab';
  /** The one account the fixture's book has, as `GET /api/onepassword` names it. */
  const ACCOUNTS = [{ id: 'Personal', label: 'Personal' }];
  const SIGNUP_FIELDS: FieldInfo[] = [
    { ...(GITHUB_FIELDS[0] as FieldInfo), type: 'email', autocomplete: 'email', name: 'email', id: 'email' },
    { ...(GITHUB_FIELDS[1] as FieldInfo), autocomplete: 'new-password', name: 'password', id: 'password' },
    { ...(GITHUB_FIELDS[1] as FieldInfo), autocomplete: 'new-password', name: 'confirm', id: 'confirm' },
  ];

  const latestOf = (s: ReturnType<typeof seam>): PeekSnapshot => {
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const snapshot = s.snapshots.at(-1);
    if (snapshot === undefined) throw new Error('the window got no snapshot');
    const read = readPeekSnapshot(structuredClone(snapshot));
    if (read === null) throw new Error('the page cannot read the snapshot');
    return read;
  };

  async function signInByHand(s: ReturnType<typeof seam>, username: string): Promise<void> {
    s.frameDocument.type(0, username);
    s.frameDocument.type(1, TYPED);
    s.frameDocument.submit();
    await until(() => s.signin.heldValues() === 1);
  }

  it("waits for a save or a make until 1Password answers: MAIN past the helper host's longest, the panel and the route past MAIN", () => {
    // The host answers a call that never started by its deadline, and one that started within its silence watchdog.
    expect(SAVE_WAIT_MS).toBeGreaterThan(HELPER_OP_MS + HELPER_STUCK_MS);
    // The longest is a Make: the username ask, the save, then the frame's answer.
    expect(PEEK_CALL_CAP_MS).toBeGreaterThan(USERNAME_ASK_MS + SAVE_WAIT_MS + FRAME_ANSWER_MS);
    expect(PEEK_SAVE_CALL_MS).toBeGreaterThan(PEEK_CALL_CAP_MS);
  });

  it('offers Save for what the person typed, says where it went, and no line holds the password', async () => {
    const s = seam();
    s.peek.start();
    await s.peek.syncCapture();
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    await signInByHand(s, 'octo-new');
    const heldAt = Date.now();

    const page = latestOf(s);
    expect(page.typed).toEqual({ host: 'github.com', username: 'octo-new', until: heldAt + TYPED_HOLD_MS });
    const offer = structuredClone(await s.peek.offer(7));
    const asking: SaveLine = {
      typed: page.typed,
      offer,
      stage: { phase: 'asking' },
      vault: null,
      accounts: ACCOUNTS,
      now: Date.now(),
    };
    const ask = saveNoticeModel(asking);
    expect(ask).toEqual({
      tone: 'neutral',
      text: 'Save this login to 1Password?',
      username: 'octo-new',
      live: false,
      vault: {
        name: 'Vault: Personal',
        label: 'Personal',
        choices: [{ key: JSON.stringify(['Personal', null]), label: 'Personal', checked: true }],
      },
      actions: [
        { label: 'Not now', kind: 'not-now', primary: false },
        { label: 'Save', kind: 'save', primary: true },
      ],
      never: { menu: 'More for this login', label: 'Never for this site', until: heldAt + TYPED_HOLD_MS },
      close: null,
    });
    // At MAIN's own end of the hold the offer goes.
    expect(saveNoticeModel({ ...asking, now: page.typed?.until ?? 0 })).toBeNull();

    if (offer.kind !== 'save') throw new Error('the offer is not Save');
    const chosen = chosenVault(saveVaultChoices(offer.vaults, ACCOUNTS), null);
    if (chosen === null) throw new Error('no vault to save to');
    const waiting = saveNoticeModel({ ...asking, stage: { phase: 'waiting', kind: 'save' } });
    const holdUntil = page.typed?.until ?? 0;
    const result = structuredClone(
      await s.peek.save({ guest: 7, account: chosen.account, vaultId: chosen.vaultId, until: holdUntil }),
    );
    const saved = saveNoticeModel({ ...asking, typed: null, stage: saveAfter('save', result, '') });
    expect(saved).toMatchObject({
      tone: 'success',
      text: 'Saved to 1Password, Personal vault. Added to the Password book.',
      close: 'Close',
    });
    const after = latestOf(s);
    expect(after.typed).toBeNull();
    expect(saveNoticeModel({ ...asking, typed: after.typed })).toBeNull();
    expect(s.creates).toHaveLength(1);
    for (const model of [page, offer, ask, waiting, result, saved, after]) {
      expect(JSON.stringify(model)).not.toContain(TYPED);
    }
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('goes when the 2-minute hold ends, and offers no Update for a book login while updates are off', async () => {
    const s = seam();
    s.peek.start();
    await s.peek.syncCapture();
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    await signInByHand(s, 'octo-new');
    const held = latestOf(s);
    const offer = structuredClone(await s.peek.offer(7));
    const line: SaveLine = {
      typed: held.typed,
      offer,
      stage: { phase: 'asking' },
      vault: null,
      accounts: ACCOUNTS,
      now: Date.now(),
    };
    expect(saveNoticeModel(line)?.text).toBe('Save this login to 1Password?');
    vi.advanceTimersByTime(TYPED_HOLD_MS);
    expect(s.signin.heldValues()).toBe(0);
    const dropped = latestOf(s);
    expect(dropped.typed).toBeNull();
    expect(saveNoticeModel({ ...line, typed: dropped.typed, now: Date.now() })).toBeNull();
    expect(saveNoticeModel({ ...line, now: Date.now() })).toBeNull();

    // The login is in the book now: the same username again is an update, which stays off.
    await signInByHand(s, 'octo-new');
    const holdUntil = latestOf(s).typed?.until ?? 0;
    expect((await s.peek.save({ guest: 7, account: 'Personal', vaultId: null, until: holdUntil })).ok).toBe(true);
    await signInByHand(s, 'octo-new');
    const again = latestOf(s);
    const none = structuredClone(await s.peek.offer(7));
    expect(none).toEqual({ kind: 'none' });
    expect(saveNoticeModel({ ...line, typed: again.typed, offer: none, now: Date.now() })).toBeNull();
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('opens the sign-up menu on a sign-up page, and Make says where it saved, with no password in any model', async () => {
    const s = seam();
    s.peek.start();
    await s.peek.syncCapture();
    const signup = s.navigate('https://github.com/signup', SIGNUP_FIELDS);
    signup.show();
    await until(() => s.signin.snapshot(7)?.forms.some((form) => form.kind === 'signup') === true);
    const page = latestOf(s);
    const match = structuredClone(await s.peek.matchLogins(matchOrigins(page)));
    expect(keyButtonModel(page, match)).toEqual({ visible: true, dot: false, label: 'Sign up with 1Password' });
    const menu = signUpMenuModel(page, match);
    expect(menu).toMatchObject({
      label: 'Sign up on github.com',
      header: 'New account on github.com',
      make: 'Make a strong password',
      makeNote: '1Password makes it and saves it before Portato fills it',
      foot: '20 characters, letters, digits and symbols',
      form: { origin: 'https://github.com', kind: 'signup', top: true },
    });
    if (menu === null) throw new Error('no sign-up menu');
    const target = makeTarget(ACCOUNTS);
    if (target === null) throw new Error('no account to make in');
    signup.type(0, 'me@example.com');

    const { frame, origin } = menu.form;
    const made = structuredClone(await s.peek.make({ guest: 7, frame, origin, ...target }));
    expect(made).toEqual({ ok: true, vault: 'Personal', inBook: true, filled: true });
    const line = saveNoticeModel({
      typed: null,
      offer: null,
      stage: saveAfter('make', made, ''),
      vault: null,
      accounts: ACCOUNTS,
      now: Date.now(),
    });
    expect(line).toMatchObject({
      tone: 'success',
      text: 'Saved to 1Password, Personal vault. Added to the Password book.',
    });
    expect((await s.book.state()).logins).toMatchObject([{ username: 'me@example.com', title: 'github.com' }]);
    for (const model of [page, match, menu, made, line, latestOf(s)]) {
      expect(JSON.stringify(model)).not.toContain(MADE_PASSWORD);
    }
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('offers no Make on a sign-up form that declares GET, and MAIN asks 1Password nothing for it', async () => {
    const s = seam();
    s.peek.start();
    await s.peek.syncCapture();
    const signup = s.navigate('https://github.com/signup', SIGNUP_FIELDS);
    signup.form.setAttribute('method', 'GET');
    signup.show();
    await until(() => s.signin.snapshot(7)?.forms.some((form) => form.kind === 'signup') === true);
    const page = latestOf(s);
    expect(page.forms).toEqual([expect.objectContaining({ kind: 'signup', getForm: true })]);
    const match = structuredClone(await s.peek.matchLogins(matchOrigins(page)));
    expect(keyButtonModel(page, match)).toEqual({ visible: true, dot: false, label: 'Sign up with 1Password' });
    const menu = signUpMenuModel(page, match);
    expect(menu?.blocked).toBe('This form would put the password in the page address, so Portato did not fill it.');
    if (menu === null) throw new Error('no sign-up menu');
    const target = makeTarget(ACCOUNTS);
    if (target === null) throw new Error('no account to make in');
    // A Make the menu did not offer, sent all the same.
    const { frame, origin } = menu.form;
    const made = structuredClone(await s.peek.make({ guest: 7, frame, origin, ...target }));
    expect(made).toEqual({ ok: false, code: 'get-form' });
    expect(s.creates).toEqual([]);
    expect(s.hostLogs).toEqual([]);
    expect(s.toFrame).toEqual([]);
    expect(
      saveNoticeModel({
        typed: null,
        offer: null,
        stage: saveAfter('make', made, ''),
        vault: null,
        accounts: ACCOUNTS,
        now: Date.now(),
      }),
    ).toMatchObject({
      tone: 'danger',
      text: 'This form would put the password in the page address, so Portato did not fill it.',
    });
    expect((await s.book.state()).logins).toEqual([]);
    s.guest.emit('destroyed');
    s.host.dispose();
  });
});
