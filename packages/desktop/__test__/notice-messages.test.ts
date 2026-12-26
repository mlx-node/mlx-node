/**
 * The notice envelope: what the dashboard can emit passes, at its own limits, and any other shape is `invalid`. The
 * reader holds its own copy of the kinds and the limits, so each is held to the dashboard's here by what it lets pass.
 */

import { describe, expect, it } from 'vite-plus/test';

import {
  NOTICE_BODY_MAX,
  NOTICE_TITLE_MAX,
  NOTICE_VIEWERS_MAX,
  type Notice,
  type NoticeKind,
} from '../../dashboard/src/notices/types.js';
import { readNoticeMessage } from '../src/control-panel/notice-messages.js';

const ID = '01a1d519-7b3c-4d4e-8f50-61728394a5b6';
const NOTICE: Notice = {
  id: ID,
  subject: ID,
  kind: 'done',
  needsPerson: false,
  mode: 'work',
  title: 'Fix the build',
  body: 'The work is finished.',
  at: 1_800_000_000_000,
  tookMs: 1200,
  fromPeer: false,
};

/** Every kind of the dashboard: one more or one less there is a type error here. */
const KINDS = Object.keys({
  permission: true,
  question: true,
  plan: true,
  form: true,
  web: true,
  browser: true,
  login: true,
  stuck: true,
  done: true,
  mail: true,
  imessage: true,
  goal: true,
  failed: true,
  picture: true,
  download: true,
  tell: true,
} satisfies Record<NoticeKind, true>);

/** A message of Personal, with the words for a device that shows none of the message. */
const TELL: Notice = {
  ...NOTICE,
  subject: 'tell:m1',
  kind: 'tell',
  mode: null,
  tookMs: null,
  fixed: 'Something for you',
};

const envelope = (event: unknown): unknown => ({ type: 'mlx-notice', event });
const show = (fields: Record<string, unknown> = {}): unknown =>
  envelope({ op: 'show', notice: { ...NOTICE, ...fields } });
const viewers = (local: unknown, peer: unknown = []): unknown => envelope({ op: 'viewers', viewers: { local, peer } });

describe('readNoticeMessage', () => {
  it('takes each event, as a copy', () => {
    for (const message of [
      show(),
      show({ mode: null, tookMs: null, subject: 'images' }),
      envelope({ op: 'withdraw', subject: ID, id: ID }),
      viewers([ID], ['images']),
      viewers([]),
    ]) {
      const read = readNoticeMessage(message);
      expect(read).toEqual(message);
      expect(read).not.toBe(message);
    }
  });

  it('takes every kind of the dashboard, and no other', () => {
    for (const kind of KINDS) {
      const message = kind === 'tell' ? show({ ...TELL }) : show({ kind });
      expect(readNoticeMessage(message), kind).toEqual(message);
    }
    for (const kind of ['', 'Done', 'ended', null]) expect(readNoticeMessage(show({ kind }))).toBe('invalid');
  });

  it('takes a message of Personal only with its fixed words, and no other notice with them', () => {
    const { fixed: _gone, ...bare } = TELL;
    expect(readNoticeMessage(envelope({ op: 'show', notice: bare }))).toBe('invalid');
    for (const fixed of ['', 7, null, 'f'.repeat(NOTICE_BODY_MAX + 1)]) {
      expect(readNoticeMessage(show({ ...TELL, fixed })), String(fixed)).toBe('invalid');
    }
    expect(readNoticeMessage(show({ fixed: 'Something for you' }))).toBe('invalid');
  });

  it('has the limits of the dashboard', () => {
    const subjects = (count: number): string[] => Array.from({ length: count }, (_, i) => `s${i}`);
    expect(readNoticeMessage(show({ title: 't'.repeat(NOTICE_TITLE_MAX) }))).not.toBe('invalid');
    expect(readNoticeMessage(show({ title: 't'.repeat(NOTICE_TITLE_MAX + 1) }))).toBe('invalid');
    expect(readNoticeMessage(show({ body: 'b'.repeat(NOTICE_BODY_MAX) }))).not.toBe('invalid');
    expect(readNoticeMessage(show({ body: 'b'.repeat(NOTICE_BODY_MAX + 1) }))).toBe('invalid');
    for (const read of [
      (list: string[]) => readNoticeMessage(viewers(list)),
      (list: string[]) => readNoticeMessage(viewers([], list)),
    ]) {
      expect(read(subjects(NOTICE_VIEWERS_MAX))).not.toBe('invalid');
      expect(read(subjects(NOTICE_VIEWERS_MAX + 1))).toBe('invalid');
    }
  });

  it('turns down a notice with a missing, an extra or a wrong field', () => {
    for (const key of Object.keys(NOTICE)) {
      const { [key as keyof Notice]: _gone, ...rest } = NOTICE;
      expect(readNoticeMessage(envelope({ op: 'show', notice: rest })), key).toBe('invalid');
    }
    for (const fields of [
      { command: 'ls' },
      { id: 'n1' },
      { subject: '' },
      { subject: 's'.repeat(201) },
      { needsPerson: 1 },
      { mode: 'images' },
      { title: '' },
      { title: 1 },
      { body: '' },
      { at: -1 },
      { at: Number.NaN },
      { at: '1' },
      { tookMs: Number.POSITIVE_INFINITY },
      { tookMs: undefined },
      { fromPeer: null },
    ]) {
      expect(readNoticeMessage(show(fields)), JSON.stringify(fields)).toBe('invalid');
    }
  });

  it('turns down an event of another shape', () => {
    for (const event of [
      undefined,
      null,
      [],
      'show',
      {},
      { op: 'clear' },
      { op: 'show' },
      { op: 'show', notice: [] },
      { op: 'show', notice: NOTICE, sound: true },
      { op: 'withdraw', subject: ID },
      { op: 'withdraw', subject: '', id: ID },
      { op: 'withdraw', subject: ID, id: 'n1' },
      { op: 'withdraw', subject: ID, id: ID, why: 'x' },
      { op: 'viewers' },
      { op: 'viewers', viewers: { local: [] } },
      { op: 'viewers', viewers: { local: [], peer: [], other: [] } },
    ]) {
      expect(readNoticeMessage(envelope(event)), JSON.stringify(event)).toBe('invalid');
    }
    for (const list of [null, 'x', [1], [''], ['s'.repeat(201)]]) {
      expect(readNoticeMessage(viewers(list))).toBe('invalid');
      expect(readNoticeMessage(viewers([], list))).toBe('invalid');
    }
    expect(readNoticeMessage({ ...(show() as object), extra: 1 })).toBe('invalid');
    expect(readNoticeMessage({ type: 'mlx-notice' })).toBe('invalid');
  });

  it('leaves another message to its own reader', () => {
    for (const value of [null, undefined, 'mlx-notice', 1, [], {}, { type: 'mlx-chat-busy', busy: true }]) {
      expect(readNoticeMessage(value)).toBeNull();
    }
  });
});
