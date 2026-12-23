/**
 * The sender of pushes to paired phones (docs/notifications.md, "The phone"). It seals the words of a notice for one
 * phone and hands them to the push service, which cannot read them.
 *
 * Electron-free: the registrations, the clock and `fetch` arrive through {@link PushSenderDeps}. No report has an
 * address, a key or the words of a notice.
 */

import { createCipheriv, createHmac, randomBytes } from 'node:crypto';

import type { Notice } from '@mlx-node/dashboard';

import { fixedWords, type PushSender, type PushTarget, wantsPush } from './push-types.js';
import { isBase64UrlChar } from './relay/address.js';

export const PUSH_ENDPOINT = 'https://portato.si/push/send';
/** Of one call, up to the answer's status. */
export const PUSH_CALL_LIMIT_MS = 10_000;
/** The waits before the second and the third try. */
export const PUSH_RETRY_MS: readonly number[] = [2_000, 10_000];
/** For all last calls when the app quits. */
export const PUSH_QUIT_LIMIT_MS = 3_000;
export const PUSH_WORDS_MAX_BYTES = 2_048;

/** A whole number of these, so that the length of the sealed words says little. */
const WORDS_BLOCK_BYTES = 1_024;
const NONCE_BYTES = 12;
const TAG_BYTES = 24;
/** 32 bytes as base64url without padding. */
const KEY_CHARS = 43;
const ADDRESS_PREFIX = 'p1.';
const MAX_ADDRESS_CHARS = 1_024;
/** Electron's own one would tell the service the versions of the app and of the system. */
const USER_AGENT = 'Portato';

/** What a phone registers at this computer. */
export interface PushRegistration {
  /** Where the service sends to; only the service can read it. */
  address: string;
  /** Seals the words: 32 bytes in base64url. */
  key: string;
  needsPerson: boolean;
  finished: boolean;
  /** Messages of Personal: with their words, with fixed ones, or none. Absent: an app from before Personal. */
  tells?: PushTarget['tells'];
}

export interface DevicePush extends PushRegistration {
  deviceId: string;
}

export interface PushSenderDeps {
  /** The phones with a registration, as the store has them now. */
  listDevicePushes: () => readonly DevicePush[];
  /** Ends the registration with this address; a newer one of the same phone stays. */
  clearDevicePush: (deviceId: string, address: string) => Promise<unknown>;
  /** The host shares in a mode that gives phones control. */
  isSharing: () => boolean;
  hostId: () => string;
  hostName: () => string;
  fetch: typeof fetch;
  /** `setTimeout`, returning its cancel. */
  delay: (fn: () => void, ms: number) => () => void;
  report: (line: string) => void;
  endpoint?: string;
  /** Tests: the nonce of each sealed text. */
  nonce?: () => Buffer;
}

export interface OwnedPushSender extends PushSender {
  /** Drops every push but what takes one back. Resolves when those left, within {@link PUSH_QUIT_LIMIT_MS}. */
  dispose(): Promise<void>;
}

type PushWords =
  | {
      v: 1;
      op: 'show';
      id: string;
      subject: string;
      kind: Notice['kind'];
      mode: Notice['mode'];
      needsPerson: boolean;
      title: string;
      body: string;
      host: string;
      at: number;
    }
  | { v: 1; op: 'clear'; id: string; subject: string; host: string };

type Job = { op: 'show'; subject: string; notice: Notice } | { op: 'clear'; subject: string };

interface Task {
  readonly job: Job;
  /** A later notice or a withdraw made it worthless: no further try. */
  stale: boolean;
  /** Ends the wait for the next try. */
  wake: (() => void) | null;
}

interface SubjectState {
  /** The last notice of the subject that was handed over for this phone. */
  lastId: string;
  /** The request or the message that the phone may show now. */
  shown: { id: string; tag: string } | null;
}

/** The pushes of one phone, one at a time. */
interface Lane {
  queue: Job[];
  task: Task | null;
  /** Until the queue is empty. */
  drained: Promise<void>;
  subjects: Map<string, SubjectState>;
}

function isBase64Url(value: unknown, minChars: number, maxChars: number): value is string {
  if (typeof value !== 'string' || value.length < minChars || value.length > maxChars) return false;
  for (let i = 0; i < value.length; i += 1) {
    if (!isBase64UrlChar(value.charCodeAt(i))) return false;
  }
  return true;
}

function isPushAddress(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    value.startsWith(ADDRESS_PREFIX) &&
    isBase64Url(value.slice(ADDRESS_PREFIX.length), 1, MAX_ADDRESS_CHARS)
  );
}

/** A request or a message leaves the phone once it is over. An end stays: what `clear` says there is wrong for it. */
function isTakenBack(notice: Notice): boolean {
  return notice.needsPerson || notice.kind === 'tell';
}

function isTells(value: unknown): value is PushTarget['tells'] {
  return value === undefined || value === 'words' || value === 'fixed' || value === 'off';
}

/**
 * `{v: 1, address, key, needsPerson, finished, tells}`, or null unless it is exactly that. An app from before Personal
 * sends no `tells`, and then the answer has none.
 */
export function parsePushRegistration(value: unknown): PushRegistration | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const { v, address, key, needsPerson, finished, tells } = value as Record<string, unknown>;
  if (
    v !== 1 ||
    Object.keys(value).length !== ('tells' in value ? 6 : 5) ||
    !isPushAddress(address) ||
    !isBase64Url(key, KEY_CHARS, KEY_CHARS) ||
    typeof needsPerson !== 'boolean' ||
    typeof finished !== 'boolean' ||
    !isTells(tells)
  ) {
    return null;
  }
  return { address, key, needsPerson, finished, ...(tells === undefined ? {} : { tells }) };
}

/** The words as JSON, with the title cut where the rest of it does not fit; null when even no title would fit. */
function wordsJson(words: PushWords): string | null {
  const json = JSON.stringify(words);
  if (Buffer.byteLength(json) <= PUSH_WORDS_MAX_BYTES) return json;
  if (words.op !== 'show') return null;
  let room = PUSH_WORDS_MAX_BYTES - Buffer.byteLength(JSON.stringify({ ...words, title: '' }));
  if (room < 0) return null;
  let title = '';
  for (const char of words.title) {
    // Without the two quotes.
    room -= Buffer.byteLength(JSON.stringify(char)) - 2;
    if (room < 0) break;
    title += char;
  }
  return JSON.stringify({ ...words, title });
}

function subjectTag(key: Buffer, subject: string): string {
  const digest = createHmac('sha256', key).update(`portato-push-subject:${subject}`, 'utf8').digest();
  return digest.subarray(0, TAG_BYTES).toString('base64url');
}

function sealWords(json: string, key: Buffer, hostId: string, nonce: Buffer): string {
  const bytes = Buffer.byteLength(json);
  const padding = Math.ceil(bytes / WORDS_BLOCK_BYTES) * WORDS_BLOCK_BYTES - bytes;
  const cipher = createCipheriv('aes-256-gcm', key, nonce);
  cipher.setAAD(Buffer.from(`portato-push-1:${hostId}`, 'utf8'));
  const sealed = [nonce, cipher.update(json + ' '.repeat(padding), 'utf8'), cipher.final(), cipher.getAuthTag()];
  return Buffer.concat(sealed).toString('base64url');
}

export function createPushSender(deps: PushSenderDeps): OwnedPushSender {
  const endpoint = deps.endpoint ?? PUSH_ENDPOINT;
  const newNonce = deps.nonce ?? ((): Buffer => randomBytes(NONCE_BYTES));
  const lanes = new Map<string, Lane>();
  const calls = new Set<AbortController>();
  /** From the end on: the phones of that moment. The host stops sharing while the last calls leave. */
  let last: readonly DevicePush[] | null = null;

  const reachable = (): readonly DevicePush[] => last ?? (deps.isSharing() ? deps.listDevicePushes() : []);

  const reach = (deviceId: string): DevicePush | null =>
    reachable().find((target) => target.deviceId === deviceId) ?? null;

  const laneOf = (deviceId: string): Lane => {
    const open = lanes.get(deviceId);
    if (open !== undefined) return open;
    for (const [id, lane] of lanes) {
      if (lane.task === null && reach(id) === null) lanes.delete(id);
    }
    const lane: Lane = { queue: [], task: null, drained: Promise.resolve(), subjects: new Map() };
    lanes.set(deviceId, lane);
    return lane;
  };

  const giveUp = (task: Task): void => {
    task.stale = true;
    task.wake?.();
  };

  const pause = (task: Task, ms: number): Promise<void> =>
    new Promise((resolve) => {
      const cancel = deps.delay(resolve, ms);
      task.wake = () => {
        cancel();
        resolve();
      };
    });

  /** The person can turn a switch off while a push waits. What already arrived is still taken back. */
  const wants = (target: DevicePush, job: Job): boolean => job.op === 'clear' || wantsPush(target, job.notice);

  /** What goes to the service, or null when the phone needs no push any more. */
  const compose = (job: Job, state: SubjectState, target: DevicePush): { body: string; tag: string } | null => {
    const key = Buffer.from(target.key, 'base64url');
    const { subject } = job;
    const tag = subjectTag(key, subject);
    const host = deps.hostName();
    let words: PushWords;
    if (job.op === 'show') {
      const { id, kind, mode, needsPerson, at } = job.notice;
      const { title, body } = kind === 'tell' && target.tells === 'fixed' ? fixedWords(job.notice) : job.notice;
      words = { v: 1, op: 'show', id, subject, kind, mode, needsPerson, title, body, host, at };
    } else {
      // With another tag, a new key of the phone, it would be one more notification and take nothing away.
      if (state.shown?.tag !== tag) return null;
      words = { v: 1, op: 'clear', id: state.shown.id, subject, host };
    }
    const json = wordsJson(words);
    if (json === null) {
      deps.report('The words of a push are too long.');
      return null;
    }
    const urgent = words.op === 'show' && words.needsPerson;
    const sealed = sealWords(json, key, deps.hostId(), newNonce());
    return { body: JSON.stringify({ v: 1, address: target.address, op: words.op, urgent, tag, sealed }), tag };
  };

  /** The status of the answer, or null when none came. */
  const post = async (body: string): Promise<number | null> => {
    const abort = new AbortController();
    const cancelLimit = deps.delay(() => abort.abort(), PUSH_CALL_LIMIT_MS);
    calls.add(abort);
    try {
      const response = await deps.fetch(endpoint, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'user-agent': USER_AGENT },
        body,
        credentials: 'omit',
        redirect: 'manual',
        signal: abort.signal,
      });
      response.body?.cancel().catch(() => {});
      return response.status;
    } catch {
      return null;
    } finally {
      calls.delete(abort);
      cancelLimit();
    }
  };

  /**
   * Sends one push, with its further tries. Answers the tag under which the phone may have it now, which an answer lost
   * on the way back leaves open, or null when it has nothing of it.
   */
  const deliver = async (deviceId: string, task: Task, state: SubjectState): Promise<string | null> => {
    let reached: string | null = null;
    for (let tries = 0; ; tries += 1) {
      const target = reach(deviceId);
      const push = target === null || !wants(target, task.job) ? null : compose(task.job, state, target);
      if (target === null || push === null) return reached;
      const status = await post(push.body);
      if (status !== null && status >= 200 && status < 300) return push.tag;
      if (status === 410) {
        await deps.clearDevicePush(deviceId, target.address);
        return reached;
      }
      // The service itself may have waited for Apple in vain.
      if (status === null || status === 502) reached = push.tag;
      if (task.stale) return reached;
      const wait = status === null || status === 502 || status === 503 ? PUSH_RETRY_MS[tries] : undefined;
      if (wait === undefined) {
        deps.report(
          status === null ? 'The push service gave no answer.' : `The push service answered ${String(status)}.`,
        );
        return reached;
      }
      await pause(task, wait);
      if (task.stale) return reached;
    }
  };

  const drain = async (deviceId: string, lane: Lane): Promise<void> => {
    for (let job = lane.queue.shift(); job !== undefined; job = lane.queue.shift()) {
      const state = lane.subjects.get(job.subject);
      if (state === undefined) continue;
      lane.task = { job, stale: last !== null, wake: null };
      try {
        const tag = await deliver(deviceId, lane.task, state);
        if (tag === null) continue;
        state.shown = job.op === 'show' && isTakenBack(job.notice) ? { id: job.notice.id, tag } : null;
      } catch {
        deps.report('A push failed on this computer.');
      }
    }
    lane.task = null;
  };

  /** `job` takes the place of every job of its subject that did not leave yet. */
  const enqueue = (deviceId: string, lane: Lane, job: Job): void => {
    lane.queue = lane.queue.filter((waiting) => waiting.subject !== job.subject);
    const { task } = lane;
    if (task?.job.subject === job.subject && (job.op === 'show' || task.job.op === 'show')) giveUp(task);
    lane.queue.push(job);
    if (task === null) lane.drained = drain(deviceId, lane);
  };

  return {
    targets: (): PushTarget[] =>
      last !== null
        ? []
        : reachable().map(({ deviceId, needsPerson, finished, tells }) => ({ deviceId, needsPerson, finished, tells })),

    send(deviceId, notice) {
      if (last !== null || reach(deviceId) === null) return;
      const lane = laneOf(deviceId);
      const state = lane.subjects.get(notice.subject);
      if (state?.lastId === notice.id) return;
      if (state === undefined) lane.subjects.set(notice.subject, { lastId: notice.id, shown: null });
      else state.lastId = notice.id;
      enqueue(deviceId, lane, { op: 'show', subject: notice.subject, notice });
    },

    withdraw(deviceId, { id, subject }) {
      const lane = lanes.get(deviceId);
      // A later notice of the subject took the place of this one, on the phone too.
      if (last !== null || lane?.subjects.get(subject)?.lastId !== id) return;
      enqueue(deviceId, lane, { op: 'clear', subject });
    },

    async dispose() {
      last = reachable();
      const busy = [...lanes.values()].filter(({ task }) => task !== null);
      if (busy.length === 0) return;
      for (const lane of busy) {
        lane.queue = lane.queue.filter(({ op }) => op === 'clear');
        giveUp(lane.task!);
      }
      let cancelLimit = (): void => {};
      const limit = new Promise<void>((resolve) => {
        cancelLimit = deps.delay(() => {
          for (const lane of busy) lane.queue = [];
          for (const call of calls) call.abort();
          resolve();
        }, PUSH_QUIT_LIMIT_MS);
      });
      await Promise.race([limit, Promise.all(busy.map(({ drained }) => drained))]);
      cancelLimit();
    },
  };
}
