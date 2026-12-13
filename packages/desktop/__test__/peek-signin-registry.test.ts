/**
 * MAIN's Peek sign-in registry (`src/main/peek-signin.ts`) with fake frames and guests, then the seam: the real
 * `frame.cts` report crosses to MAIN's reader, the registry's pushed snapshot goes through the real app preload
 * (`index.cts`), and the page's own reader (`ui/src/lib/peek-types.ts`) takes it. Each hop is a `structuredClone`, as IPC
 * and `postMessage` carry it.
 */

import { EventEmitter } from 'node:events';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import type { WebContents } from 'electron';
import { afterEach, beforeEach, describe, expect, expectTypeOf, it, vi } from 'vite-plus/test';

import * as PageTypes from '../../dashboard/ui/src/lib/peek-types.js';
import {
  attachGuest,
  ONEPASSWORD_APP_URL,
  openOnePasswordApp,
  pathOf,
  pushField,
} from '../src/main/peek-signin-electron.js';
import {
  createPeekSignin,
  FIELD_PUSH_MS,
  type FrameHandle,
  type GuestHandle,
  PASSKEY_REPORT_MS,
  PEEK_FRAMES_MAX,
  type PeekSignin,
  PUSH_DEBOUNCE_MS,
} from '../src/main/peek-signin.js';
import {
  FIELD_PX_MAX,
  type FieldRect,
  type FieldRole,
  type FieldViewport,
  FRAME_FIELD_CHANNEL,
  FRAME_FORMS_CHANNEL,
  FRAME_PASSKEY_CHANNEL,
  type FrameField,
  type FrameForms,
  PEEK_FORMS_MAX,
  PEEK_FRAME_KEY_MAX,
  PEEK_TITLE_MAX,
  type PeekCode,
  type PeekField,
  type PeekFlow,
  type PeekForm,
  type PeekFormKind,
  type PeekPasskey,
  type PeekSnapshot,
  type PeekStep,
  type PeekTyped,
  PEEK_USERNAME_MAX,
  readFrameField,
  readFrameForms,
  readPeekField,
  readPeekSnapshot,
  WEB_SIGNIN_CHANNEL,
  WEB_SIGNIN_FIELD_CHANNEL,
  WEB_SIGNIN_FIELD_MESSAGE,
  WEB_SIGNIN_MESSAGE,
} from '../src/onepassword/peek-protocol.js';
import { HELPER_ORIGIN_MAX } from '../src/onepassword/protocol.js';
import type { FieldInfo } from '../src/preload/frame.cjs';
import { fakeElectron, loadFramePreload, loadPreload } from './frame-preload-load.js';

const LOGIN: FrameForms = { v: 1, login: true, code: false, signup: false, signupGet: false, codeLength: null };
const CODE: FrameForms = { v: 1, login: false, code: true, signup: false, signupGet: false, codeLength: 6 };
const NONE: FrameForms = { v: 1, login: false, code: false, signup: false, signupGet: false, codeLength: null };

interface FakeFrame extends FrameHandle {
  at: string | null;
}

function fakeFrame(key: string, at: string | null, top = false): FakeFrame {
  const frame: FakeFrame = {
    key,
    top,
    at,
    origin: () => frame.at,
    send: () => frame.at !== null,
  };
  return frame;
}

interface FakeGuest extends GuestHandle {
  main: string | null;
  live: boolean;
}

function fakeGuest(id: number, main: string | null = 'https://github.com'): FakeGuest {
  const guest: FakeGuest = {
    id,
    main,
    live: true,
    title: () => 'GitHub',
    mainOrigin: () => guest.main,
    mainPath: () => (guest.main === null ? null : `${guest.main}/login`),
    alive: () => guest.live,
  };
  return guest;
}

let pushed: PeekSnapshot[];
let fields: PeekField[];
let signin: PeekSignin;

function make(): PeekSignin {
  return createPeekSignin({
    helper: () => Promise.reject(new Error('no helper call in this part')),
    now: () => Date.now(),
    delay: (fn, ms) => {
      const timer = setTimeout(fn, ms);
      return () => clearTimeout(timer);
    },
    push: (snapshot) => {
      pushed.push(structuredClone(snapshot));
    },
    pushField: (field) => {
      fields.push(structuredClone(field));
    },
    log: () => {
      throw new Error('the registry logs nothing');
    },
    openApp: () => {
      throw new Error('the registry opens nothing');
    },
  });
}

beforeEach(() => {
  vi.useFakeTimers();
  pushed = [];
  fields = [];
  signin = make();
});
afterEach(() => {
  vi.useRealTimers();
});

const form = (frame: string, origin: string, kind: PeekFormKind, top: boolean, host = new URL(origin).host) => ({
  frame,
  origin,
  host,
  kind,
  top,
  getForm: false,
});

describe('the registry', () => {
  it('lists a reported form in the snapshot, top frame first', () => {
    const guest = fakeGuest(7);
    signin.report(guest, fakeFrame('f2', 'https://accounts.example.com'), CODE);
    signin.report(guest, fakeFrame('f1', 'https://github.com', true), LOGIN);
    expect(signin.snapshot(7)).toEqual({
      guest: 7,
      mainOrigin: 'https://github.com',
      fillable: true,
      forms: [
        form('f1', 'https://github.com', 'login', true),
        form('f2', 'https://accounts.example.com', 'code', false),
      ],
      flow: null,
      passkey: null,
      typed: null,
    });
    expect(signin.snapshot(8)).toBeNull();
  });

  it('gives one form per kind a frame holds', () => {
    const guest = fakeGuest(1);
    signin.report(guest, fakeFrame('f1', 'https://github.com', true), { ...LOGIN, signup: true, code: true });
    expect(signin.snapshot(1)?.forms.map((one) => one.kind)).toEqual(['login', 'signup', 'code']);
  });

  it('names a loopback host without its port, and an IPv6 host in brackets', () => {
    const guest = fakeGuest(1, 'http://localhost:5173');
    signin.report(guest, fakeFrame('f1', 'http://localhost:5173', true), LOGIN);
    signin.report(guest, fakeFrame('f2', 'http://[::1]:8080'), LOGIN);
    expect(signin.snapshot(1)?.forms.map((one) => one.host)).toEqual(['localhost', '[::1]']);
    expect(signin.snapshot(1)?.fillable).toBe(true);
  });

  it('never lists a frame where no login may be filled', () => {
    const guest = fakeGuest(1, 'http://example.com');
    for (const [key, origin] of [
      ['a', 'http://example.com'],
      ['b', 'null'],
      ['c', 'http://192.168.1.5:8080'],
      ['d', 'file://'],
      ['e', ''],
    ] as const) {
      signin.report(guest, fakeFrame(key, origin), LOGIN);
    }
    signin.report(guest, fakeFrame('f', null), LOGIN);
    expect(signin.snapshot(1)?.forms).toEqual([]);
    expect(signin.snapshot(1)?.fillable).toBe(false);
  });

  it('reads the main origin live, and an odd one as null', () => {
    const guest = fakeGuest(1, 'null');
    signin.report(guest, fakeFrame('f1', 'https://github.com', true), NONE);
    expect(signin.snapshot(1)).toMatchObject({ mainOrigin: 'null', fillable: false, forms: [] });
    guest.main = '';
    expect(signin.snapshot(1)).toMatchObject({ mainOrigin: null, fillable: false });
    guest.main = 'x'.repeat(HELPER_ORIGIN_MAX + 1);
    expect(signin.snapshot(1)?.mainOrigin).toBeNull();
  });

  it('drops a frame that reports no form any more', () => {
    const guest = fakeGuest(1);
    const frame = fakeFrame('f1', 'https://github.com', true);
    signin.report(guest, frame, LOGIN);
    signin.report(guest, frame, NONE);
    expect(signin.snapshot(1)?.forms).toEqual([]);
  });

  it('clears the forms on a new main document', () => {
    const guest = fakeGuest(1);
    signin.report(guest, fakeFrame('f1', 'https://github.com', true), LOGIN);
    signin.navigated(1);
    expect(signin.snapshot(1)?.forms).toEqual([]);
    signin.navigated(99);
  });

  it('prunes a frame that is gone, or now at another origin, when it reads', () => {
    const guest = fakeGuest(1);
    const gone = fakeFrame('f1', 'https://a.example.com');
    const moved = fakeFrame('f2', 'https://b.example.com');
    const kept = fakeFrame('f3', 'https://github.com', true);
    for (const frame of [gone, moved, kept]) signin.report(guest, frame, LOGIN);
    gone.at = null;
    moved.at = 'https://evil.example';
    expect(signin.snapshot(1)?.forms.map((one) => one.frame)).toEqual(['f3']);
    // Pruned, not hidden: the same origin coming back does not bring the old report back.
    moved.at = 'https://b.example.com';
    expect(signin.snapshot(1)?.forms.map((one) => one.frame)).toEqual(['f3']);
  });

  it('keeps at most PEEK_FRAMES_MAX frames, and room comes back when a frame is gone', () => {
    const guest = fakeGuest(1);
    const frames = Array.from({ length: PEEK_FRAMES_MAX }, (_, at) => fakeFrame(`f${at}`, 'https://github.com'));
    for (const frame of frames) signin.report(guest, frame, LOGIN);
    signin.report(guest, fakeFrame('late', 'https://github.com'), LOGIN);
    expect(signin.snapshot(1)?.forms).toHaveLength(PEEK_FRAMES_MAX);
    expect(signin.snapshot(1)?.forms.map((one) => one.frame)).not.toContain('late');
    // A known frame still updates when the registry is full.
    signin.report(guest, frames[0]!, { ...LOGIN, code: true });
    expect(signin.snapshot(1)?.forms).toHaveLength(PEEK_FRAMES_MAX + 1);
    frames[1]!.at = null;
    signin.report(guest, fakeFrame('late', 'https://github.com'), LOGIN);
    expect(signin.snapshot(1)?.forms.map((one) => one.frame)).toContain('late');
  });

  it('sends at most PEEK_FORMS_MAX forms', () => {
    const guest = fakeGuest(1);
    const all = { ...LOGIN, signup: true, code: true };
    for (let at = 0; at < PEEK_FRAMES_MAX; at += 1)
      signin.report(guest, fakeFrame(`f${at}`, 'https://github.com'), all);
    expect(PEEK_FRAMES_MAX * 3).toBeGreaterThan(PEEK_FORMS_MAX);
    expect(signin.snapshot(1)?.forms).toHaveLength(PEEK_FORMS_MAX);
  });

  it('ignores a report from a guest that is gone', () => {
    const guest = fakeGuest(1);
    guest.live = false;
    signin.report(guest, fakeFrame('f1', 'https://github.com', true), LOGIN);
    expect(signin.snapshot(1)).toBeNull();
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed).toEqual([]);
  });

  it('pushes one snapshot per guest after PUSH_DEBOUNCE_MS of changes, and none that repeats the last', () => {
    const guest = fakeGuest(1);
    const frame = fakeFrame('f1', 'https://github.com', true);
    signin.report(guest, frame, LOGIN);
    signin.report(guest, fakeFrame('f2', 'https://github.com'), CODE);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS - 1);
    expect(pushed).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(pushed).toEqual([signin.snapshot(1)]);
    signin.report(guest, frame, LOGIN);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed).toHaveLength(1);
    signin.navigated(1);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed).toHaveLength(2);
    expect(pushed[1]?.forms).toEqual([]);
  });

  it('pushes a page with no form, so the window learns its main origin', () => {
    signin.report(fakeGuest(3, 'https://linear.app'), fakeFrame('f1', 'https://linear.app', true), NONE);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed).toEqual([
      { guest: 3, mainOrigin: 'https://linear.app', fillable: true, forms: [], flow: null, passkey: null, typed: null },
    ]);
  });

  it('drops a gone guest and its pending push', () => {
    const guest = fakeGuest(1);
    signin.report(guest, fakeFrame('f1', 'https://github.com', true), LOGIN);
    signin.focused(1);
    signin.gone(1);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed).toEqual([]);
    expect(signin.snapshot(1)).toBeNull();
    signin.gone(1);
  });

  it('pushes nothing for a guest that died before its push', () => {
    const guest = fakeGuest(1);
    signin.report(guest, fakeFrame('f1', 'https://github.com', true), LOGIN);
    guest.live = false;
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed).toEqual([]);
    expect(signin.snapshot(1)).toBeNull();
  });

  it('holds no value', () => {
    signin.report(fakeGuest(1), fakeFrame('f1', 'https://github.com', true), LOGIN);
    expect(signin.heldValues()).toBe(0);
  });
});

describe('the page copy of the snapshot', () => {
  it('has the same types and limits as MAIN', () => {
    expectTypeOf<PageTypes.PeekSnapshot>().toEqualTypeOf<PeekSnapshot>();
    expectTypeOf<PageTypes.PeekForm>().toEqualTypeOf<PeekForm>();
    expectTypeOf<PageTypes.PeekFormKind>().toEqualTypeOf<PeekFormKind>();
    expectTypeOf<PageTypes.PeekFlow>().toEqualTypeOf<PeekFlow>();
    expectTypeOf<PageTypes.PeekCode>().toEqualTypeOf<PeekCode>();
    expectTypeOf<PageTypes.PeekStep>().toEqualTypeOf<PeekStep>();
    expect(PageTypes.WEB_SIGNIN_MESSAGE).toBe(WEB_SIGNIN_MESSAGE);
    expect(PageTypes.PEEK_FORMS_MAX).toBe(PEEK_FORMS_MAX);
    expect(PageTypes.PEEK_FRAME_KEY_MAX).toBe(PEEK_FRAME_KEY_MAX);
    expect(PageTypes.PEEK_ORIGIN_MAX).toBe(HELPER_ORIGIN_MAX);
    expect(PageTypes.PEEK_TITLE_MAX).toBe(PEEK_TITLE_MAX);
    expect(PageTypes.PEEK_USERNAME_MAX).toBe(PEEK_USERNAME_MAX);
    expectTypeOf<PageTypes.PeekTyped>().toEqualTypeOf<PeekTyped>();
    expectTypeOf<PageTypes.PeekPasskey>().toEqualTypeOf<PeekPasskey>();
  });

  it('reads every shape as MAIN reads it', () => {
    for (const value of snapshotCases()) {
      expect(PageTypes.readPeekSnapshot(value), JSON.stringify(value)).toEqual(readPeekSnapshot(value));
    }
  });

  it('takes a flow in each phase and with each code, and drops what a flow should not carry', () => {
    const accepted = FLOW_CODES.filter(
      (code) =>
        readPeekSnapshot({ ...GOOD, flow: { phase: 'refused', title: 'GitHub', host: 'github.com', code } }) !== null,
    );
    expect(accepted).toEqual(FLOW_CODES.slice(0, -2));
    for (const flow of Object.values(EVERY_PHASE)) expect(readPeekSnapshot({ ...GOOD, flow })?.flow).toEqual(flow);
    const waiting = { phase: 'waiting', title: 'GitHub', host: 'github.com', step: 'code' } as const;
    expect(readPeekSnapshot({ ...GOOD, flow: { ...waiting, password: 'S3CRET' } })?.flow).toEqual(waiting);
    for (const phase of ['filled', 'code-filled'] as const) {
      const flow = { phase, title: '', host: 'github.com', until: 5 };
      expect(readPeekSnapshot({ ...GOOD, flow })?.flow).toEqual(flow);
    }
    for (const phase of ['signed-in', 'failed', 'left'] as const) {
      const flow = { phase, title: 'GitHub', host: 'github.com' };
      expect(readPeekSnapshot({ ...GOOD, flow: { ...flow, until: 5, code: 'failed', frame: 'f1' } })?.flow).toEqual(
        flow,
      );
    }
    const code = { phase: 'code', title: 'GitHub', host: 'github.com', frame: 'f1' } as const;
    expect(readPeekSnapshot({ ...GOOD, flow: { ...code, until: 5, code: 'failed' } })?.flow).toEqual(code);
    expect(readPeekSnapshot({ ...GOOD, flow: { phase: 'code', title: 'GitHub', host: 'github.com' } })).toBeNull();
  });
});

const GOOD: PeekSnapshot = {
  guest: 4,
  mainOrigin: 'https://github.com',
  fillable: true,
  forms: [form('f1', 'https://github.com', 'login', true)],
  flow: null,
  passkey: null,
  typed: null,
};

const TYPED = { host: 'github.com', username: 'octo', until: 1_800_000_000_000 };

const PASSKEY: PeekPasskey = {
  origin: 'https://github.com',
  host: 'github.com',
  op: 'get',
  phase: 'start',
  at: 1_800_000_000_000,
};

/** Every code a refused flow may carry; `tsc` fails while a `PeekCode` has no row, so the preload's copy is checked for it. */
const EVERY_CODE: Record<PeekCode, true> = {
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

/** Every code a refused flow may carry, and words that are none. */
const FLOW_CODES: Array<PeekCode | 'nope' | 'toString'> = [
  ...(Object.keys(EVERY_CODE) as PeekCode[]),
  'nope',
  'toString',
];

/** One flow of each phase; `tsc` fails while a phase has no row, so the preload's copy is checked for it. */
const EVERY_PHASE: { [P in PeekFlow['phase']]: PeekFlow & { phase: P } } = {
  waiting: { phase: 'waiting', title: 'GitHub', host: 'github.com', step: 'login' },
  filled: { phase: 'filled', title: 'GitHub', host: 'github.com', until: 1_800_000_000_000 },
  'code-filled': { phase: 'code-filled', title: 'GitHub', host: 'github.com', until: 1_800_000_000_000 },
  refused: { phase: 'refused', title: 'GitHub', host: 'github.com', code: 'failed' },
  code: { phase: 'code', title: 'GitHub', host: 'github.com', frame: 'f1' },
  'signed-in': { phase: 'signed-in', title: 'GitHub', host: 'github.com' },
  failed: { phase: 'failed', title: 'GitHub', host: 'github.com' },
  left: { phase: 'left', title: 'GitHub', host: 'github.com' },
};

/** Good and bad snapshots; each reader and the app preload must agree on every one. */
function snapshotCases(): unknown[] {
  const good = GOOD;
  const one = good.forms[0]!;
  const waiting = { phase: 'waiting', title: 'GitHub', host: 'github.com', step: 'login' };
  const filled = { phase: 'filled', title: 'GitHub', host: 'github.com', until: 1_800_000_000_000 };
  return [
    ...Object.values(EVERY_PHASE).map((flow) => ({ ...good, flow })),
    { ...good, flow: waiting },
    { ...good, flow: { ...waiting, step: 'code', title: '' } },
    { ...good, flow: { ...waiting, step: 'code-only' } },
    { ...good, flow: filled },
    { ...good, flow: { ...filled, phase: 'code-filled', until: 0 } },
    ...FLOW_CODES.map((code) => ({ ...good, flow: { phase: 'refused', title: 'GitHub', host: 'github.com', code } })),
    ...['code', 'signed-in', 'failed', 'left'].flatMap((phase) => [
      { ...good, flow: { phase, title: 'GitHub', host: 'github.com' } },
      { ...good, flow: { phase, title: '', host: 'github.com', value: 'S3CRET' } },
      { ...good, flow: { phase, title: 'GitHub', host: '' } },
      { ...good, flow: { phase, title: 'GitHub' } },
    ]),
    ...['', 'f'.repeat(PEEK_FRAME_KEY_MAX + 1), 7, null].map((frame) => ({
      ...good,
      flow: { phase: 'code', title: 'GitHub', host: 'github.com', frame },
    })),
    { ...good, flow: { phase: 'code', title: 'GitHub', host: 'github.com', frame: 'f'.repeat(PEEK_FRAME_KEY_MAX) } },
    { ...good, flow: { ...waiting, password: 'S3CRET' } },
    { ...good, flow: { ...waiting, step: 'new-password' } },
    { ...good, flow: { ...waiting, title: 't'.repeat(PEEK_TITLE_MAX + 1) } },
    { ...good, flow: { ...waiting, title: 7 } },
    { ...good, flow: { ...waiting, host: '' } },
    { ...good, flow: { ...waiting, host: 'h'.repeat(HELPER_ORIGIN_MAX + 1) } },
    { ...good, flow: { ...filled, until: -1 } },
    { ...good, flow: { ...filled, until: 1.5 } },
    { ...good, flow: { ...filled, until: '5' } },
    { ...good, flow: { ...filled, phase: 'done' } },
    { ...good, flow: { phase: 'refused', title: 'GitHub', host: 'github.com' } },
    { ...good, flow: [] },
    { ...good, flow: 'waiting' },
    good,
    { ...good, mainOrigin: null, fillable: false, forms: [] },
    { ...good, forms: Array.from({ length: PEEK_FORMS_MAX }, () => one) },
    { ...good, extra: 'S3CRET' },
    { ...good, forms: [{ ...one, value: 'S3CRET' }] },
    null,
    [],
    'snapshot',
    { ...good, guest: 0 },
    { ...good, guest: 1.5 },
    { ...good, guest: '4' },
    { ...good, mainOrigin: '' },
    { ...good, mainOrigin: 'x'.repeat(HELPER_ORIGIN_MAX + 1) },
    { ...good, fillable: 'yes' },
    { ...good, forms: {} },
    { ...good, forms: Array.from({ length: PEEK_FORMS_MAX + 1 }, () => one) },
    { ...good, flow: { phase: 'waiting' } },
    { ...good, passkey: {} },
    { ...good, passkey: PASSKEY },
    { ...good, passkey: { ...PASSKEY, op: 'create', phase: 'end', at: 0 } },
    { ...good, passkey: { ...PASSKEY, op: 'store' } },
    { ...good, passkey: { ...PASSKEY, phase: 'waiting' } },
    { ...good, passkey: { ...PASSKEY, at: -1 } },
    { ...good, passkey: { ...PASSKEY, at: 1.5 } },
    { ...good, passkey: { ...PASSKEY, origin: '' } },
    { ...good, passkey: { ...PASSKEY, host: '' } },
    { ...good, passkey: { ...PASSKEY, host: 'h'.repeat(HELPER_ORIGIN_MAX + 1) } },
    { ...good, passkey: { ...PASSKEY, ok: true } },
    { ...good, passkey: { ...PASSKEY, credential: 'S3CRET' } },
    { ...good, passkey: { origin: PASSKEY.origin, host: PASSKEY.host, op: 'get', phase: 'start' } },
    { ...good, passkey: [] },
    { ...good, passkey: 'start' },
    { ...good, typed: {} },
    { ...good, typed: TYPED },
    { ...good, typed: { ...TYPED, username: null } },
    { ...good, typed: { ...TYPED, until: 0, username: 'u'.repeat(PEEK_USERNAME_MAX) } },
    { ...good, typed: { ...TYPED, password: 'S3CRET' } },
    { ...good, typed: { ...TYPED, origin: 'https://github.com' } },
    { ...good, typed: { host: 'github.com', username: 'octo' } },
    { ...good, typed: { ...TYPED, host: '' } },
    { ...good, typed: { ...TYPED, host: 'h'.repeat(HELPER_ORIGIN_MAX + 1) } },
    { ...good, typed: { ...TYPED, username: '' } },
    { ...good, typed: { ...TYPED, username: 'u'.repeat(PEEK_USERNAME_MAX + 1) } },
    { ...good, typed: { ...TYPED, until: -1 } },
    { ...good, typed: { ...TYPED, until: 1.5 } },
    { ...good, typed: [] },
    { ...good, typed: 'github.com' },
    { ...good, flow: undefined },
    { ...good, forms: [{ ...one, frame: '' }] },
    { ...good, forms: [{ ...one, frame: 'f'.repeat(PEEK_FRAME_KEY_MAX + 1) }] },
    { ...good, forms: [{ ...one, origin: '' }] },
    { ...good, forms: [{ ...one, host: '' }] },
    { ...good, forms: [{ ...one, kind: 'passkey' }] },
    { ...good, forms: [{ ...one, top: 1 }] },
    { ...good, forms: [{ ...one, kind: 'signup', getForm: true }] },
    { ...good, forms: [{ ...one, getForm: true }] },
    { ...good, forms: [{ ...one, kind: 'code', getForm: true }] },
    { ...good, forms: [{ ...one, getForm: 'get' }] },
    { ...good, forms: [{ frame: one.frame, origin: one.origin, host: one.host, kind: one.kind, top: one.top }] },
    { ...good, forms: [null] },
  ];
}

/** The real app preload, run with a page that records what it is posted. */
function appPreload(): { relay(snapshot: unknown): void; relayField(field: unknown): void; posted: unknown[] } {
  const { electron, listeners } = fakeElectron();
  const posted: unknown[] = [];
  const window = {
    addEventListener: () => undefined,
    postMessage: (message: unknown) => {
      posted.push(structuredClone(message));
    },
  };
  const document = { readyState: 'complete', addEventListener: () => undefined };
  loadPreload('index', { electron, document, window });
  const relay = listeners.get(WEB_SIGNIN_CHANNEL);
  const relayField = listeners.get(WEB_SIGNIN_FIELD_CHANNEL);
  if (relay === undefined) throw new Error('the app preload does not listen for snapshots');
  if (relayField === undefined) throw new Error('the app preload does not listen for fields');
  return {
    relay: (snapshot) => relay({}, structuredClone(snapshot)),
    relayField: (field) => relayField({}, structuredClone(field)),
    posted,
  };
}

describe('the app preload relays snapshots', () => {
  it('posts exactly the snapshots the page reader takes', () => {
    const preload = appPreload();
    for (const value of snapshotCases()) {
      const before = preload.posted.length;
      preload.relay(value);
      const read = readPeekSnapshot(value);
      if (read === null) {
        expect(preload.posted.length, JSON.stringify(value)).toBe(before);
      } else {
        expect(preload.posted.at(-1), JSON.stringify(value)).toEqual({ type: WEB_SIGNIN_MESSAGE, snapshot: value });
      }
    }
  });
});

const PAGE_FIELDS: FieldInfo[] = [
  {
    type: 'email',
    secret: false,
    autocomplete: 'username',
    name: 'login',
    id: 'login_field',
    label: 'Username or email address',
    placeholder: '',
    maxLength: -1,
    visible: true,
    readOnly: false,
    disabled: false,
    form: 0,
    getForm: false,
  },
  {
    type: 'password',
    secret: true,
    autocomplete: 'current-password',
    name: 'password',
    id: 'password',
    label: 'Password',
    placeholder: '',
    maxLength: -1,
    visible: true,
    readOnly: false,
    disabled: false,
    form: 0,
    getForm: false,
  },
];

describe('the seam: a real frame report reaches the page', () => {
  it('goes from frame.cts through MAIN and the app preload to the page reader', () => {
    const frameCode = loadFramePreload();
    const raw = structuredClone(frameCode.formsReport(PAGE_FIELDS));
    const forms = readFrameForms(raw);
    expect(forms).toEqual(LOGIN);

    const guest = fakeGuest(12);
    signin.report(guest, fakeFrame('f1', 'https://github.com', true), forms!);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed).toHaveLength(1);

    const preload = appPreload();
    preload.relay(pushed[0]);
    expect(preload.posted).toHaveLength(1);
    const message = preload.posted[0] as { type: unknown; snapshot: unknown };
    expect(message.type).toBe(PageTypes.WEB_SIGNIN_MESSAGE);
    const page = PageTypes.readPeekSnapshot(message.snapshot);
    expect(page).toEqual({
      guest: 12,
      mainOrigin: 'https://github.com',
      fillable: true,
      forms: [
        { frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'login', top: true, getForm: false },
      ],
      flow: null,
      passkey: null,
      typed: null,
    });
  });

  it('a frame with no form reaches the page as a page with none', () => {
    const frameCode = loadFramePreload();
    const forms = readFrameForms(structuredClone(frameCode.formsReport([])));
    signin.report(fakeGuest(13), fakeFrame('f1', 'https://github.com', true), forms!);
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    const preload = appPreload();
    preload.relay(pushed[0]);
    const message = preload.posted[0] as { snapshot: unknown };
    expect(PageTypes.readPeekSnapshot(message.snapshot)?.forms).toEqual([]);
  });
});

describe('the Electron glue', () => {
  const read = (relative: string): string => readFileSync(fileURLToPath(new URL(relative, import.meta.url)), 'utf8');
  const glue = read('../src/main/peek-signin-electron.ts');

  it("reads frame reports on the guest's own ipc, never on ipcMain", () => {
    expect(glue).toContain('guest.ipc.on(FRAME_FORMS_CHANNEL, (event, raw: unknown) => {');
    expect(glue).toContain('guest.ipc.on(FRAME_SUBMITTED_CHANNEL, (event, raw: unknown) => {');
    expect(glue).toContain('if (readFrameSubmitted(raw) === null || key === undefined) return;');
    expect(glue).toContain('const frame = event.senderFrame;');
    expect(glue).toContain('if (frame === null) return;');
    expect(glue).toContain('const forms = readFrameForms(raw);');
    expect(glue).not.toContain('ipcMain.');
    expect(glue).toContain("import type { WebContents, WebFrameMain } from 'electron';");
  });

  it('forgets the key of a frame that is gone at the next report, and keeps the key of a frame that lives', () => {
    const keys: string[] = [];
    const recorder = { report: (_guest: unknown, frame: FrameHandle) => keys.push(frame.key), gone: () => undefined };
    const ipc = new EventEmitter();
    const guest = Object.assign(new EventEmitter(), {
      id: 41,
      ipc,
      isDestroyed: () => false,
      getTitle: () => '',
      getURL: () => 'https://news.test/',
      mainFrame: null,
    });
    attachGuest(guest as unknown as WebContents, {} as WebContents, recorder as unknown as PeekSignin);
    const frame = (frameToken: string) => {
      const one = { processId: 3, frameToken, origin: 'https://ads.test', detached: false, parent: {}, gone: false };
      return Object.assign(one, { isDestroyed: () => one.gone });
    };
    const send = (from: ReturnType<typeof frame>): void => {
      ipc.emit(FRAME_FORMS_CHANNEL, { senderFrame: from }, structuredClone(NONE));
    };
    const [ad, other, kept] = [frame('ad'), frame('other'), frame('kept')];
    send(ad);
    send(kept);
    ad.gone = true;
    send(other);
    send(kept);
    // A pair is never reused in Electron; one that is lets the test see the first key went.
    ad.gone = false;
    send(ad);
    other.detached = true;
    send(kept);
    other.detached = false;
    send(other);
    expect(keys[1]).toBe(keys[3]);
    expect(keys[4]).not.toBe(keys[0]);
    expect(keys[5]).toBe(keys[1]);
    expect(keys[6]).not.toBe(keys[2]);
    expect(new Set(keys).size).toBe(5);
    guest.emit('destroyed');
  });

  it('mints frame keys that name no process or frame token', () => {
    expect(glue).toContain('key = `f${framesMinted}`;');
    expect(`f${Number.MAX_SAFE_INTEGER}`.length).toBeLessThanOrEqual(PEEK_FRAME_KEY_MAX);
  });

  it('clears on a committed main document, remembers focus, and drops a destroyed guest', () => {
    expect(glue).toContain("guest.on('did-navigate', () => {");
    expect(glue).toContain('signin.navigated(id);');
    expect(glue).toContain("guest.on('did-navigate-in-page', (_event, _url, isMainFrame) => {");
    expect(glue).toContain('if (isMainFrame) signin.movedInPage(id);');
    expect(glue).toContain("guest.on('focus', () => signin.focused(id));");
    expect(glue).toContain("guest.once('destroyed', () => {");
    expect(glue).toContain('signin.gone(id);');
  });

  it('pushes only to the window that holds the guest, while it lives', () => {
    expect(glue).toContain('if (embedder === undefined || embedder.isDestroyed()) return;');
    expect(glue).toContain('embedder.send(WEB_SIGNIN_CHANNEL, snapshot);');
  });

  it('attaches web and local guests, never a preview', () => {
    const window = read('../src/main/window.ts');
    expect(window).toContain("if (kind !== 'preview') attachGuest(guest, embedder, signin);");
    expect(window).toContain('guardGuest(guest, created.webContents, created, options.peekSignin)');
    const index = read('../src/main/index.ts');
    expect(index).toContain('push: pushSnapshot,');
    expect(index).toContain('peekSignin,');
    expect(index).toContain('openApp: () => openOnePasswordApp((url) => shell.openExternal(url)),');
  });

  it('opens the 1Password app and no item, and a missing app is no error', async () => {
    const opened: string[] = [];
    openOnePasswordApp(async (url) => {
      opened.push(url);
    });
    openOnePasswordApp(async () => {
      throw new Error('no application knows onepassword://');
    });
    await Promise.resolve();
    expect(opened).toEqual([ONEPASSWORD_APP_URL]);
    expect(ONEPASSWORD_APP_URL).toBe('onepassword://');
  });

  it('keeps the origin and path of an address, never its query or fragment', () => {
    expect(pathOf('https://github.com/session?return_to=%2Fsettings#top')).toBe('https://github.com/session');
    expect(pathOf('http://localhost:3000/login')).toBe('http://localhost:3000/login');
    expect(pathOf('not a url')).toBeNull();
  });
});

describe('passkey requests', () => {
  const start = (op: 'get' | 'create' = 'get') => ({ op, phase: 'start' }) as const;
  const end = (op: 'get' | 'create' = 'get', ok = false) => ({ op, phase: 'end', ok }) as const;

  it('shows where the page asked, from the frame that asked, and when it ended', () => {
    const guest = fakeGuest(3, 'https://linear.app');
    const at = Date.now();
    signin.passkey(guest, 'https://linear.app', start());
    expect(signin.snapshot(3)?.passkey).toEqual({
      origin: 'https://linear.app',
      host: 'linear.app',
      op: 'get',
      phase: 'start',
      at,
    });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed.at(-1)?.passkey?.phase).toBe('start');
    vi.advanceTimersByTime(1_000);
    signin.passkey(guest, 'https://linear.app', end('get', true));
    expect(signin.snapshot(3)?.passkey).toEqual({
      origin: 'https://linear.app',
      host: 'linear.app',
      op: 'get',
      phase: 'end',
      at,
    });
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed.at(-1)?.passkey?.phase).toBe('end');
    expect(signin.heldValues()).toBe(0);
  });

  it("names an embedded frame of the page's site by its own origin, on loopback too", () => {
    const guest = fakeGuest(3, 'https://linear.app');
    signin.passkey(guest, 'https://auth.linear.app:8443', start('create'));
    expect(signin.snapshot(3)?.passkey).toMatchObject({
      origin: 'https://auth.linear.app:8443',
      host: 'auth.linear.app',
      op: 'create',
    });
    signin.passkey(fakeGuest(4, 'http://localhost:5173'), 'http://localhost:5173', start());
    expect(signin.snapshot(4)?.passkey).toMatchObject({ origin: 'http://localhost:5173', host: 'localhost' });
  });

  it("drops a frame of another site, which uses up none of the page's window", () => {
    const guest = fakeGuest(3, 'https://news.example');
    for (const other of ['https://ads.test', 'https://auth.example.com:8443', 'http://localhost:5173']) {
      signin.passkey(guest, other, start());
    }
    expect(signin.snapshot(3)).toBeNull();
    signin.passkey(guest, 'https://news.example', start());
    expect(signin.snapshot(3)?.passkey).toMatchObject({ origin: 'https://news.example', phase: 'start' });
    signin.passkey(guest, 'https://ads.test', end());
    signin.passkey(guest, 'https://ads.test', start());
    expect(signin.snapshot(3)?.passkey).toMatchObject({ origin: 'https://news.example', phase: 'start' });
    // A page whose own site no login may fill hears no frame.
    const plain = fakeGuest(4, 'http://news.test');
    signin.passkey(plain, 'https://github.com', start());
    expect(signin.snapshot(4)).toBeNull();
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed.map((one) => one.passkey?.origin)).toEqual(['https://news.example']);
  });

  it('drops a report from an origin no login may fill, a gone frame, or a dead page', () => {
    const guest = fakeGuest(3, 'http://news.test');
    signin.passkey(guest, 'http://news.test', start());
    signin.passkey(guest, null, start());
    signin.passkey(guest, 'null', start());
    signin.passkey(guest, 'file://', start());
    expect(signin.snapshot(3)).toBeNull();
    const dead = fakeGuest(5);
    dead.live = false;
    signin.passkey(dead, 'https://github.com', start());
    expect(signin.snapshot(5)).toBeNull();
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed).toEqual([]);
  });

  it(`counts one start per page in ${PASSKEY_REPORT_MS} ms`, () => {
    const guest = fakeGuest(3, 'https://linear.app');
    const first = Date.now();
    signin.passkey(guest, 'https://linear.app', start());
    signin.passkey(guest, 'https://linear.app', end());
    vi.advanceTimersByTime(PASSKEY_REPORT_MS - 1);
    signin.passkey(guest, 'https://linear.app', start('create'));
    expect(signin.snapshot(3)?.passkey).toMatchObject({ op: 'get', phase: 'end', at: first });
    // Another page has its own count.
    signin.passkey(fakeGuest(4, 'https://linear.app'), 'https://linear.app', start());
    expect(signin.snapshot(4)?.passkey?.phase).toBe('start');
    vi.advanceTimersByTime(1);
    signin.passkey(guest, 'https://linear.app', start('create'));
    expect(signin.snapshot(3)?.passkey).toMatchObject({ op: 'create', phase: 'start', at: first + PASSKEY_REPORT_MS });
    // A flood within the window pushes nothing more.
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    pushed = [];
    for (let i = 0; i < 50; i += 1) signin.passkey(guest, 'https://linear.app', start());
    vi.advanceTimersByTime(PUSH_DEBOUNCE_MS);
    expect(pushed).toEqual([]);
  });

  it('ends only the start it names: same origin, same call, still waiting', () => {
    const guest = fakeGuest(3, 'https://linear.app');
    signin.passkey(guest, 'https://linear.app', end());
    expect(signin.snapshot(3)?.passkey ?? null).toBeNull();
    signin.passkey(guest, 'https://linear.app', start('get'));
    signin.passkey(guest, 'https://linear.app', end('create'));
    signin.passkey(guest, 'https://auth.linear.app', end('get'));
    expect(signin.snapshot(3)?.passkey?.phase).toBe('start');
    signin.passkey(guest, 'https://linear.app', end('get'));
    signin.passkey(guest, 'https://linear.app', end('get', true));
    expect(signin.snapshot(3)?.passkey?.phase).toBe('end');
  });

  it('forgets the request when the main frame commits a new document, and with the page', () => {
    const guest = fakeGuest(3, 'https://linear.app');
    signin.passkey(guest, 'https://linear.app', start());
    signin.movedInPage(3);
    expect(signin.snapshot(3)?.passkey?.phase).toBe('start');
    signin.navigated(3);
    expect(signin.snapshot(3)?.passkey).toBeNull();
    signin.passkey(guest, 'https://linear.app', start());
    signin.gone(3);
    expect(signin.snapshot(3)).toBeNull();
  });

  it("reads a frame's report on the guest's own ipc, with the frame's live origin", () => {
    const glue = readFileSync(fileURLToPath(new URL('../src/main/peek-signin-electron.ts', import.meta.url)), 'utf8');
    expect(glue).toContain('guest.ipc.on(FRAME_PASSKEY_CHANNEL, (event, raw: unknown) => {');
    expect(glue).toContain('const report = readFramePasskey(raw);');
    expect(glue).toContain('signin.passkey(handle, originOf(frame), report);');
    const seen: Array<{ origin: string | null; report: unknown }> = [];
    const recorder = {
      passkey: (_guest: unknown, origin: string | null, report: unknown) => seen.push({ origin, report }),
      gone: () => undefined,
    };
    const ipc = new EventEmitter();
    const guest = Object.assign(new EventEmitter(), {
      id: 42,
      ipc,
      isDestroyed: () => false,
      getTitle: () => '',
      getURL: () => 'https://linear.app/login',
      mainFrame: null,
    });
    attachGuest(guest as unknown as WebContents, {} as WebContents, recorder as unknown as PeekSignin);
    const frame = { origin: 'https://linear.app', detached: false, isDestroyed: () => false };
    const send = (from: unknown, raw: unknown): void => {
      ipc.emit(FRAME_PASSKEY_CHANNEL, { senderFrame: from }, structuredClone(raw));
    };
    send(frame, { op: 'get', phase: 'start' });
    send(frame, { op: 'get', phase: 'start', origin: 'https://github.com' });
    send(null, { op: 'get', phase: 'start' });
    send({ ...frame, detached: true }, { op: 'get', phase: 'end', ok: true });
    expect(seen).toEqual([
      { origin: 'https://linear.app', report: { op: 'get', phase: 'start' } },
      { origin: null, report: { op: 'get', phase: 'end', ok: true } },
    ]);
    guest.emit('destroyed');
  });
});

const RECT: FieldRect = { x: 24, y: 300, width: 320, height: 36 };
/** Where a field is, as MAIN pushes it. */
const WHERE = { role: 'username', rect: RECT, viewport: { width: 1280, height: 800 } } as const;
const where = (y: number): typeof WHERE => ({ ...WHERE, rect: { ...RECT, y } });
/** A focus's first report. */
const AT: Extract<FrameField, { role: FieldRole }> = { ...WHERE, start: true };
/** A later report of the same focus. */
const moved = (y: number): typeof AT => ({ ...where(y), start: false });
const GONE: FrameField = { role: null };

function fieldCases(): unknown[] {
  const good = { guest: 7, frame: 'f1', ...WHERE };
  return [
    good,
    { ...good, rect: null },
    { ...good, role: 'password' },
    { ...good, role: 'code' },
    { guest: 7, frame: null },
    null,
    [],
    'f1',
    { guest: 0, frame: null },
    { guest: 1.5, frame: null },
    { guest: '7', frame: null },
    { guest: 7, frame: null, role: 'username' },
    { guest: 7 },
    { ...good, frame: '' },
    { ...good, frame: 'f'.repeat(PEEK_FRAME_KEY_MAX + 1) },
    { ...good, frame: 7 },
    { ...good, role: null },
    { ...good, role: 'email' },
    { ...good, value: 'S3CRET' },
    { guest: 7, frame: 'f1', role: 'username', rect: null },
    { ...good, rect: { ...RECT, x: 1.5 } },
    { ...good, rect: { ...RECT, height: 0 } },
    { ...good, rect: { ...RECT, x: FIELD_PX_MAX + 1 } },
    { ...good, rect: { ...RECT, text: 'octocat' } },
    { ...good, viewport: { width: 0, height: 800 } },
    { ...good, viewport: { width: 1280, height: Number.POSITIVE_INFINITY } },
    { ...good, viewport: { width: 1280 } },
  ];
}

describe('the focused login field', () => {
  it("forwards a frame's field while its last report shows a login form at its live origin", () => {
    const guest = fakeGuest(7);
    const top = fakeFrame('f1', 'https://github.com', true);
    signin.field(guest, top, AT);
    expect(fields).toEqual([]);
    signin.report(guest, top, LOGIN);
    expect(fields).toEqual([{ guest: 7, frame: 'f1', ...WHERE }]);
    signin.report(guest, top, NONE);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: null });
    signin.report(guest, top, LOGIN);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: 'f1', ...WHERE });
    // The frame holds another document now: its field is not this login's.
    top.at = 'https://evil.test';
    signin.field(guest, top, moved(10));
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: null });
    expect(pushed).toEqual([]);
  });

  it("forwards a code field only while the frame's last report shows a code form, and a login field only with a login form", () => {
    const guest = fakeGuest(7);
    const frame = fakeFrame('f2', 'https://github.com');
    const code = { ...AT, role: 'code' } as const;
    signin.report(guest, frame, CODE);
    signin.field(guest, frame, code);
    expect(fields).toEqual([{ guest: 7, frame: 'f2', ...WHERE, role: 'code' }]);
    signin.report(guest, frame, LOGIN);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: null });
    signin.field(guest, frame, AT);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: 'f2', ...WHERE });
    signin.field(guest, frame, code);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: null });
    expect(pushed).toEqual([]);
  });

  it('forwards no field of a frame that shows no login form, has no origin, or of a dead page', () => {
    const guest = fakeGuest(7);
    const code = fakeFrame('f2', 'https://accounts.example.com');
    signin.report(guest, code, CODE);
    signin.field(guest, code, AT);
    const gone = fakeFrame('f3', null);
    signin.report(guest, gone, LOGIN);
    signin.field(guest, gone, AT);
    const dead = fakeGuest(8);
    const frame = fakeFrame('f1', 'https://github.com', true);
    signin.report(dead, frame, LOGIN);
    dead.live = false;
    signin.field(dead, frame, AT);
    vi.advanceTimersByTime(FIELD_PUSH_MS * 4);
    expect(fields).toEqual([]);
  });

  it("ends only on the gone of the frame whose field has the focus: another frame's late blur ends nothing", () => {
    const guest = fakeGuest(7);
    const top = fakeFrame('f1', 'https://github.com', true);
    const inner = fakeFrame('f2', 'https://github.com');
    signin.report(guest, top, LOGIN);
    signin.report(guest, inner, LOGIN);
    signin.field(guest, inner, AT);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    signin.field(guest, top, { ...AT, role: 'password' });
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    signin.field(guest, inner, GONE);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields).toEqual([
      { guest: 7, frame: 'f2', ...WHERE },
      { guest: 7, frame: 'f1', ...WHERE, role: 'password' },
    ]);
    signin.field(guest, top, GONE);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: null });
  });

  it("keeps the focus a frame started when another frame's last move and blur reach MAIN after that start", () => {
    const guest = fakeGuest(7);
    const top = fakeFrame('f1', 'https://github.com', true);
    const inner = fakeFrame('f2', 'https://github.com');
    signin.report(guest, top, LOGIN);
    signin.report(guest, inner, LOGIN);
    signin.field(guest, top, AT);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    // The person went to the inner frame's field; the top frame's move and blur, sent first, come after its start.
    signin.field(guest, inner, { ...AT, role: 'password' });
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    signin.field(guest, top, moved(250));
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    signin.field(guest, top, GONE);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields).toEqual([
      { guest: 7, frame: 'f1', ...WHERE },
      { guest: 7, frame: 'f2', ...WHERE, role: 'password' },
    ]);
    // The frame that holds the focus still moves it, and only a new start takes it.
    signin.field(guest, inner, { ...moved(120), role: 'password' });
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: 'f2', ...where(120), role: 'password' });
    signin.field(guest, top, AT);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: 'f1', ...WHERE });
    signin.field(guest, top, GONE);
    signin.field(guest, top, moved(400));
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: null });
    expect(fields).toHaveLength(5);
  });

  it(`pushes at most once per ${FIELD_PUSH_MS} ms, the last state always, and nothing it pushed already`, () => {
    const guest = fakeGuest(7);
    const top = fakeFrame('f1', 'https://github.com', true);
    signin.report(guest, top, LOGIN);
    signin.field(guest, top, AT);
    for (let y = 0; y < 50; y += 1) signin.field(guest, top, moved(y));
    expect(fields).toHaveLength(1);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields).toEqual([
      { guest: 7, frame: 'f1', ...WHERE },
      { guest: 7, frame: 'f1', ...where(49) },
    ]);
    for (let at = 0; at < 160; at += 1) {
      signin.field(guest, top, moved(at % 2 === 0 ? 100 : 200));
      vi.advanceTimersByTime(1);
    }
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields.length).toBeLessThanOrEqual(2 + 160 / FIELD_PUSH_MS + 1);
    expect(fields.at(-1)).toEqual({ guest: 7, frame: 'f1', ...where(200) });
    const before = fields.length;
    vi.advanceTimersByTime(FIELD_PUSH_MS * 4);
    signin.field(guest, top, moved(200));
    expect(fields).toHaveLength(before);
  });

  it('ends at a new main document, and pushes nothing after the page is gone', () => {
    const guest = fakeGuest(7);
    const top = fakeFrame('f1', 'https://github.com', true);
    signin.report(guest, top, LOGIN);
    signin.field(guest, top, AT);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    signin.movedInPage(7);
    vi.advanceTimersByTime(FIELD_PUSH_MS);
    expect(fields).toHaveLength(1);
    signin.navigated(7);
    expect(fields).toEqual([
      { guest: 7, frame: 'f1', ...WHERE },
      { guest: 7, frame: null },
    ]);
    // A move the old document sent before it went is no focus of the new one.
    signin.report(guest, top, LOGIN);
    signin.field(guest, top, moved(5));
    vi.advanceTimersByTime(FIELD_PUSH_MS * 4);
    expect(fields).toHaveLength(2);
    // Within the wait: what changed goes only when it ends, and a gone page ends it with nothing sent.
    signin.field(guest, top, AT);
    expect(fields).toHaveLength(3);
    signin.field(guest, top, moved(5));
    signin.gone(7);
    vi.advanceTimersByTime(FIELD_PUSH_MS * 4);
    expect(fields).toHaveLength(3);
    expect(signin.heldValues()).toBe(0);
  });

  it('goes from a real frame report through MAIN and the app preload to the page reader', () => {
    const frameCode = loadFramePreload();
    const raw = structuredClone(
      frameCode.fieldReport('password', true, { x: 8.2, y: 120, width: 280, height: 40 }, 900, 700, []),
    );
    const report = readFrameField(raw);
    expect(report).not.toBeNull();
    const guest = fakeGuest(12);
    const top = fakeFrame('f1', 'https://github.com', true);
    signin.report(guest, top, LOGIN);
    signin.field(guest, top, report!);
    const preload = appPreload();
    preload.relayField(fields[0]);
    const message = preload.posted[0] as { type: unknown; field: unknown };
    expect(message.type).toBe(PageTypes.WEB_SIGNIN_FIELD_MESSAGE);
    expect(PageTypes.readPeekField(message.field)).toEqual({
      guest: 12,
      frame: 'f1',
      role: 'password',
      rect: { x: 8, y: 120, width: 280, height: 40 },
      viewport: { width: 900, height: 700 },
    });
  });

  it('has a page copy with the same types, limits and reader as MAIN', () => {
    expectTypeOf<PageTypes.PeekField>().toEqualTypeOf<PeekField>();
    expectTypeOf<PageTypes.FieldRole>().toEqualTypeOf<FieldRole>();
    expectTypeOf<PageTypes.FieldRect>().toEqualTypeOf<FieldRect>();
    expectTypeOf<PageTypes.FieldViewport>().toEqualTypeOf<FieldViewport>();
    expect(PageTypes.WEB_SIGNIN_FIELD_MESSAGE).toBe(WEB_SIGNIN_FIELD_MESSAGE);
    expect(PageTypes.PEEK_FIELD_PX_MAX).toBe(FIELD_PX_MAX);
    for (const value of fieldCases()) {
      expect(PageTypes.readPeekField(value), JSON.stringify(value)).toEqual(readPeekField(value));
    }
    expect(fieldCases().filter((value) => readPeekField(value) !== null)).toHaveLength(5);
  });

  it('is relayed by the app preload exactly as the page reader takes it', () => {
    const preload = appPreload();
    for (const value of fieldCases()) {
      const before = preload.posted.length;
      preload.relayField(value);
      if (readPeekField(value) === null) {
        expect(preload.posted.length, JSON.stringify(value)).toBe(before);
      } else {
        expect(preload.posted.at(-1), JSON.stringify(value)).toEqual({ type: WEB_SIGNIN_FIELD_MESSAGE, field: value });
      }
    }
  });

  it("reads a frame's field on the guest's own ipc, only from a frame with a key, and pushes to its own window", () => {
    const seen: Array<{ key: string; report: unknown }> = [];
    const recorder = {
      report: () => undefined,
      field: (_guest: unknown, frame: FrameHandle, report: unknown) => seen.push({ key: frame.key, report }),
      gone: () => undefined,
    };
    const ipc = new EventEmitter();
    const guest = Object.assign(new EventEmitter(), {
      id: 43,
      ipc,
      isDestroyed: () => false,
      getTitle: () => '',
      getURL: () => 'https://github.com/login',
      mainFrame: null,
    });
    const sent: Array<{ channel: string; payload: unknown }> = [];
    const embedder = {
      isDestroyed: () => false,
      send: (channel: string, payload: unknown) => sent.push({ channel, payload }),
    };
    attachGuest(guest as unknown as WebContents, embedder as unknown as WebContents, recorder as unknown as PeekSignin);
    const frame = { processId: 3, frameToken: 'top', origin: 'https://github.com', detached: false, parent: null };
    const top = Object.assign(frame, { isDestroyed: () => false });
    const field = (from: unknown, raw: unknown): void => {
      ipc.emit(FRAME_FIELD_CHANNEL, { senderFrame: from }, structuredClone(raw));
    };
    field(top, AT);
    ipc.emit(FRAME_FORMS_CHANNEL, { senderFrame: top }, structuredClone(LOGIN));
    field(top, AT);
    field(top, { ...AT, value: 'S3CRET' });
    field(null, AT);
    field({ ...top, frameToken: 'other' }, AT);
    field(top, GONE);
    expect(seen.map((one) => one.report)).toEqual([AT, GONE]);
    expect(new Set(seen.map((one) => one.key)).size).toBe(1);
    pushField({ guest: 43, frame: null });
    pushField({ guest: 44, frame: null });
    expect(sent).toEqual([{ channel: WEB_SIGNIN_FIELD_CHANNEL, payload: { guest: 43, frame: null } }]);
    guest.emit('destroyed');
    const glue = readFileSync(fileURLToPath(new URL('../src/main/peek-signin-electron.ts', import.meta.url)), 'utf8');
    expect(glue).toContain('guest.ipc.on(FRAME_FIELD_CHANNEL, (event, raw: unknown) => {');
    const index = readFileSync(fileURLToPath(new URL('../src/main/index.ts', import.meta.url)), 'utf8');
    expect(index).toContain('    pushField,\n');
  });
});
