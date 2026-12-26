/**
 * The notice envelope on the Control Panel's parent port: `{type: 'mlx-notice', event}`, one way. The reader takes
 * exactly its keys and copies each field. Electron-free and free of dashboard values: MAIN's broker imports it, and a
 * test pins its limits and kinds to `dashboard/src/notices/types.ts`.
 */

import type { Notice, NoticeEvent, NoticeKind } from '@mlx-node/dashboard';

export const NOTICE_MESSAGE = 'mlx-notice';

export interface NoticeMessage {
  type: typeof NOTICE_MESSAGE;
  event: NoticeEvent;
}

const TITLE_MAX = 120;
const BODY_MAX = 200;
const VIEWERS_MAX = 32;
/** A conversation id, `images`, `download:<job id>`, `personal` or `tell:<message id>`. */
const SUBJECT_MAX = 200;
const ID_LENGTH = 36;

const KINDS: ReadonlySet<unknown> = new Set<NoticeKind>([
  'permission',
  'question',
  'plan',
  'form',
  'web',
  'browser',
  'login',
  'stuck',
  'done',
  'mail',
  'imessage',
  'goal',
  'failed',
  'picture',
  'download',
  'tell',
]);

type Fields = Record<string, unknown>;

function exact(value: unknown, keys: readonly string[]): Fields | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const own = Object.keys(value);
  if (own.length !== keys.length || !keys.every((key) => Object.hasOwn(value, key))) return null;
  return value as Fields;
}

function isText(value: unknown, max: number): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= max;
}

function isTime(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function isId(value: unknown): value is string {
  return typeof value === 'string' && value.length === ID_LENGTH;
}

const NOTICE_KEYS = ['id', 'subject', 'kind', 'needsPerson', 'mode', 'title', 'body', 'at', 'tookMs', 'fromPeer'];

function readNotice(value: unknown): Notice | null {
  const isTell = typeof value === 'object' && value !== null && (value as Fields).kind === 'tell';
  const n = exact(value, isTell ? [...NOTICE_KEYS, 'fixed'] : NOTICE_KEYS);
  if (n === null || (isTell && !isText(n.fixed, BODY_MAX))) return null;
  if (!isId(n.id) || !isText(n.subject, SUBJECT_MAX) || !KINDS.has(n.kind)) return null;
  if (n.mode !== 'chat' && n.mode !== 'work' && n.mode !== null) return null;
  if (!isText(n.title, TITLE_MAX) || !isText(n.body, BODY_MAX) || !isTime(n.at)) return null;
  if (n.tookMs !== null && !isTime(n.tookMs)) return null;
  if (typeof n.needsPerson !== 'boolean' || typeof n.fromPeer !== 'boolean') return null;
  return {
    id: n.id,
    subject: n.subject,
    kind: n.kind as NoticeKind,
    needsPerson: n.needsPerson,
    mode: n.mode,
    title: n.title,
    body: n.body,
    at: n.at,
    tookMs: n.tookMs,
    fromPeer: n.fromPeer,
    ...(isTell ? { fixed: n.fixed as string } : {}),
  };
}

function readSubjects(value: unknown): string[] | null {
  if (!Array.isArray(value) || value.length > VIEWERS_MAX) return null;
  return value.every((item) => isText(item, SUBJECT_MAX)) ? [...(value as string[])] : null;
}

function readEvent(value: unknown): NoticeEvent | null {
  const op = typeof value === 'object' && value !== null ? (value as Fields).op : undefined;
  switch (op) {
    case 'show': {
      const notice = readNotice(exact(value, ['op', 'notice'])?.notice);
      return notice === null ? null : { op, notice };
    }
    case 'withdraw': {
      const v = exact(value, ['op', 'subject', 'id']);
      return v !== null && isText(v.subject, SUBJECT_MAX) && isId(v.id) ? { op, subject: v.subject, id: v.id } : null;
    }
    case 'viewers': {
      const viewers = exact(exact(value, ['op', 'viewers'])?.viewers, ['local', 'peer']);
      const local = readSubjects(viewers?.local);
      const peer = readSubjects(viewers?.peer);
      return local === null || peer === null ? null : { op, viewers: { local, peer } };
    }
    default:
      return null;
  }
}

/** The envelope with exactly its keys; `invalid` for any other message of that type; null for another type. */
export function readNoticeMessage(value: unknown): NoticeMessage | 'invalid' | null {
  if (typeof value !== 'object' || value === null || (value as Fields).type !== NOTICE_MESSAGE) return null;
  const event = readEvent(exact(value, ['type', 'event'])?.event);
  return event === null ? 'invalid' : { type: NOTICE_MESSAGE, event };
}
