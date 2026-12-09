/**
 * The whole fill, end to end in one process: the dashboard's real `PeekService` and `PasswordBookService` (a temp book
 * file) post their calls as the Control Panel does; MAIN's real readers and broker route them, the `mlx-onepassword`
 * ones to the real host over the real helper (fake SDK) and the `mlx-peek` ones to the real coordinator; the real
 * Electron glue (`peek-signin-electron.ts`, over fake `WebContents` and `WebFrameMain`) carries the frame's reports and
 * answers in and the snapshots out; and the real `frame.cts` plays the page, over fake inputs. Every hop between
 * processes crosses a `structuredClone`, and a frame's message an IPC turn. It holds I1 (the value is only in the
 * helper, MAIN's one step and the frame), I2 (nothing the Control Panel gets carries it) and I6 (a login fills only a
 * site it lists). The real `@1password/sdk` is never loaded here.
 */

import { readFileSync } from 'node:fs';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { PEEK_REPLY_MESSAGE } from '../src/control-panel/liveness.js';
import { PEEK_LOG, PUSH_DEBOUNCE_MS } from '../src/main/peek-signin.js';
import {
  FRAME_ANSWER_MS,
  FRAME_CLEAR_CHANNEL,
  FRAME_FILL_CHANNEL,
  FRAME_FILLED_CHANNEL,
  FRAME_FORMS_CHANNEL,
} from '../src/onepassword/peek-protocol.js';
import { cleanSeams, PASSWORD, seam, turn, until } from './peek-seam-fixture.js';

beforeEach(() => {
  // Timers are fake; `setImmediate` stays real, as the IPC turn and the book file's I/O need it.
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
});

afterEach(() => {
  vi.useRealTimers();
  cleanSeams();
});

describe('the seam: Control Panel, broker, coordinator, helper and frame', () => {
  it('fills the one frame once, and no reply, snapshot, log or the book file carries the value', async () => {
    const s = seam();
    await s.book.add({
      account: 'Personal',
      picks: [
        { vaultId: 'v1', itemId: 'github' },
        { vaultId: 'v1', itemId: 'linear' },
      ],
    });
    const [github, linear] = (await s.book.state()).logins;
    if (github === undefined || linear === undefined) throw new Error('the book did not add both logins');

    // The frame reports its form; within the debounce the window gets the page's snapshot.
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const snapshot = s.snapshots.at(-1);
    const form = snapshot?.forms[0];
    if (snapshot === undefined || form === undefined) throw new Error('the window got no form');
    expect(form).toMatchObject({ origin: 'https://github.com', host: 'github.com', kind: 'login', top: true });

    const origins = [...snapshot.forms.map((one) => one.origin), snapshot.mainOrigin ?? ''];
    const match = await s.peek.matchLogins(origins);
    expect(match).toMatchObject({ enabled: true, logins: [{ id: github.id, origins: ['https://github.com'] }] });

    // A login that lists another site: 1Password gives nothing, and the frame gets nothing.
    expect(
      await s.peek.fill({ guest: 7, frame: form.frame, origin: form.origin, pick: { book: linear.id }, step: 'login' }),
    ).toEqual({ ok: false, code: 'not-for-site' });
    expect(s.toFrame).toEqual([]);

    const filling = s.peek.fill({
      guest: 7,
      frame: form.frame,
      origin: form.origin,
      pick: { book: github.id },
      step: 'login',
    });
    let result: unknown = null;
    void filling.then((value) => (result = value));
    await until(() => result !== null);
    expect(result).toEqual({ ok: true, filled: ['username', 'password'] });

    // The frame got the value once, on the fill channel, and wrote it as a person would.
    expect(s.toFrame.map((one) => one.channel)).toEqual([FRAME_FILL_CHANNEL]);
    expect(JSON.stringify(s.toFrame)).toContain(PASSWORD);
    expect(s.frameDocument.inputs.map((input) => input.log.filter((line) => line.startsWith('value=')))).toEqual([
      ['value=octo'],
      [`value=${PASSWORD}`],
    ]);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.snapshots.at(-1)?.flow).toMatchObject({ phase: 'filled', title: 'GitHub', host: 'github.com' });

    // Clear reaches the same frame, which empties what it wrote.
    await s.peek.clear(7);
    await until(() => s.toFrame.length === 2);
    expect(s.toFrame[1]?.channel).toBe(FRAME_CLEAR_CHANNEL);
    await until(() => s.frameDocument.inputs.every((input) => input.log.at(-3) === 'value='));

    expect(s.signin.heldValues()).toBe(0);
    for (const text of [s.toPanel, s.snapshots, s.logs, s.hostLogs, s.events, readFileSync(s.bookPath, 'utf8')].map(
      (one) => (typeof one === 'string' ? one : JSON.stringify(one)),
    )) {
      expect(text).not.toContain(PASSWORD);
      expect(text).not.toContain('S3CRET');
    }
    for (const line of s.logs) expect(Object.values(PEEK_LOG)).toContain(line);
    expect(s.toPanel.filter((one) => (one as { type: string }).type === PEEK_REPLY_MESSAGE)).toHaveLength(3);
    expect(s.events.filter((event) => event.type !== 'brokered')).toEqual([]);
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('fills nothing into a form that would submit with GET, and the sheet gets get-form', async () => {
    const s = seam();
    await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] });
    const github = (await s.book.state()).logins[0];
    if (github === undefined) throw new Error('the book did not add the login');
    s.frameDocument.form.setAttribute('method', 'get');
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    const form = s.signin.snapshot(7)?.forms[0];
    if (form === undefined) throw new Error('no form');
    const filling = s.peek.fill({
      guest: 7,
      frame: form.frame,
      origin: form.origin,
      pick: { book: github.id },
      step: 'login',
    });
    let result: unknown = null;
    void filling.then((value) => (result = value));
    await until(() => result !== null);
    expect(result).toEqual({ ok: false, code: 'get-form' });
    expect(s.frameDocument.inputs.flatMap((input) => input.log.filter((line) => line.startsWith('value=')))).toEqual(
      [],
    );
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.snapshots.at(-1)?.flow).toMatchObject({ phase: 'refused', code: 'get-form', host: 'github.com' });
    expect(s.signin.heldValues()).toBe(0);
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it("drops a frame's answer from another frame of the page, or for another fill", async () => {
    const s = seam();
    await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] });
    const github = (await s.book.state()).logins[0];
    if (github === undefined) throw new Error('the book did not add the login');
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    const form = s.signin.snapshot(7)?.forms[0];
    if (form === undefined) throw new Error('no form');

    // Hold the frame's own answer back; send others in its place.
    const deliver = s.frameDocument.deliver;
    s.frameDocument.deliver = () => {};
    const filling = s.peek.fill({
      guest: 7,
      frame: form.frame,
      origin: form.origin,
      pick: { book: github.id },
      step: 'login',
    });
    await until(() => s.toFrame.length === 1);
    const fill = s.toFrame[0]?.payload as { fillId: string };
    const other = { processId: 4, frameToken: 'token-2', origin: 'https://github.com', detached: false, parent: {} };
    s.guest.ipc.emit(FRAME_FILLED_CHANNEL, { senderFrame: other }, { fillId: fill.fillId, filled: ['password'] });
    s.guest.ipc.emit(FRAME_FILLED_CHANNEL, { senderFrame: null }, { fillId: fill.fillId, filled: ['password'] });
    s.guest.ipc.emit(
      FRAME_FILLED_CHANNEL,
      { senderFrame: s.guest.mainFrame },
      { fillId: 'p999', filled: ['password'] },
    );
    s.guest.ipc.emit(FRAME_FILLED_CHANNEL, { senderFrame: s.guest.mainFrame }, { fillId: fill.fillId, filled: 'x' });
    // A forms report from a frame that never reported is no answer either.
    s.guest.ipc.emit(FRAME_FORMS_CHANNEL, { senderFrame: null }, { v: 1 });
    let result: unknown = null;
    void filling.then((value) => (result = value));
    await turn();
    expect(result).toBeNull();

    // The frame's own answer settles it.
    s.frameDocument.deliver = deliver;
    deliver(FRAME_FILL_CHANNEL, s.toFrame[0]?.payload);
    await until(() => result !== null);
    expect(result).toEqual({ ok: true, filled: ['username', 'password'] });
    expect(s.signin.heldValues()).toBe(0);
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it("writes nothing when the page is busy past MAIN's wait and runs the fill only after MAIN said it did not land", async () => {
    const s = seam();
    await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] });
    const github = (await s.book.state()).logins[0];
    if (github === undefined) throw new Error('the book did not add the login');
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    const form = s.signin.snapshot(7)?.forms[0];
    if (form === undefined) throw new Error('no form');

    // The page's own script holds its thread: MAIN's messages wait, in order, until it is free.
    const deliver = s.frameDocument.deliver;
    const queued: Array<[string, unknown]> = [];
    s.frameDocument.deliver = (channel, payload) => queued.push([channel, payload]);
    let result: unknown = null;
    void s.peek
      .fill({ guest: 7, frame: form.frame, origin: form.origin, pick: { book: github.id }, step: 'login' })
      .then((value) => (result = value));
    await until(() => queued.length === 1);
    vi.advanceTimersByTime(FRAME_ANSWER_MS);
    await until(() => result !== null);
    expect(result).toEqual({ ok: false, code: 'no-frame' });
    await until(() => queued.length === 2);
    expect(queued.map(([channel]) => channel)).toEqual([FRAME_FILL_CHANNEL, FRAME_CLEAR_CHANNEL]);

    s.frameDocument.deliver = deliver;
    for (const [channel, payload] of queued) deliver(channel, payload);
    await turn();
    expect(s.frameDocument.inputs.map((input) => input.log)).toEqual([[], []]);
    expect(s.signin.heldValues()).toBe(0);
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it("writes no password when the page's click handler on it runs past MAIN's wait, and empties the username", async () => {
    const s = seam();
    await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] });
    const github = (await s.book.state()).logins[0];
    if (github === undefined) throw new Error('the book did not add the login');
    s.frameDocument.show();
    await until(() => s.signin.snapshot(7)?.forms.length === 1);
    const form = s.signin.snapshot(7)?.forms[0];
    if (form === undefined) throw new Error('no form');

    // The username is written; the page's own click handler on the password then holds the thread past MAIN's wait.
    const field = s.frameDocument.inputs[1];
    if (field === undefined) throw new Error('no password field');
    const click = field.click as () => void;
    field.click = (): void => {
      click();
      vi.advanceTimersByTime(FRAME_ANSWER_MS);
    };
    const answers: unknown[] = [];
    s.guest.ipc.on(FRAME_FILLED_CHANNEL, (_event: unknown, answer: unknown) => answers.push(answer));
    let result: unknown = null;
    void s.peek
      .fill({ guest: 7, frame: form.frame, origin: form.origin, pick: { book: github.id }, step: 'login' })
      .then((value) => (result = value));
    await until(() => result !== null);
    expect(result).toEqual({ ok: false, code: 'no-frame' });
    await until(() => s.toFrame.length === 2);
    expect(s.toFrame.map((one) => one.channel)).toEqual([FRAME_FILL_CHANNEL, FRAME_CLEAR_CHANNEL]);
    await turn();

    expect(s.frameDocument.inputs.map((input) => input.log)).toEqual([
      ['click', 'focus', 'value=octo', 'input bubbles', 'change bubbles', 'value=', 'input bubbles', 'change bubbles'],
      ['click', 'focus'],
    ]);
    expect(answers).toEqual([]);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(s.snapshots.at(-1)?.flow).toMatchObject({ phase: 'refused', code: 'no-frame' });
    expect(s.signin.heldValues()).toBe(0);
    s.guest.emit('destroyed');
    s.host.dispose();
  });
});
