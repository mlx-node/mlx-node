/**
 * The notices of Personal (docs/notifications.md): one for each message, one for the messages of a night, and one for a
 * turn of its thread. The core decides when a message is told; quiet hours and the limit of a day are its own.
 */

import { randomUUID } from 'node:crypto';

import type { PersonalNotices } from '../personal/ports.js';
import { type Notice, type NoticeEvent, PERSONAL_SUBJECT, TELL_PREFIX, TELLS_HELD_SUBJECT } from './types.js';
import { DONE_IN_CHAT, FAILED, heldWords, PERSONAL_TITLE, tellWords } from './words.js';

/** What the tracker lends to a source of notices that is no conversation. */
export interface NoticeDesk {
  show(notice: Omit<Notice, 'id' | 'at'>): void;
  /** False: this process told no notice of the subject, or took it back before. */
  withdraw(subject: string): boolean;
  emit(event: NoticeEvent): void;
  now(): number;
}

/** How a turn of the thread ended. `quiet`: the user stopped it. */
export interface ThreadEnd {
  end: 'completed' | 'failed' | 'quiet';
  startedAt: number;
  /** A paired device sent the message. */
  fromPeer: boolean;
}

export interface PersonalNoticeSource extends PersonalNotices {
  /** A turn of the thread runs: the notice of the one before is old. */
  threadWorks(): void;
  /** Call it once nothing waits in the queue any more. */
  threadEnded(end: ThreadEnd): void;
}

/** The `at` of a message is not the time of its notice: one that waited for the morning is as new as any other. */
export function createPersonalNotices(desk: NoticeDesk): PersonalNoticeSource {
  /**
   * The messages of the night's notice: empty when nobody named them, null once it is over. It starts empty, because a
   * process before this one may have told one.
   */
  let held: ReadonlySet<string> | null = new Set();

  /** MAIN can still show the notice of a process before this one. */
  const end = (subject: string): void => {
    if (!desk.withdraw(subject)) desk.emit({ op: 'withdraw', subject, id: randomUUID() });
  };

  return {
    tell(message) {
      desk.show({
        subject: `${TELL_PREFIX}${message.id}`,
        kind: 'tell',
        needsPerson: message.needsPerson,
        mode: null,
        ...tellWords(message),
        tookMs: null,
        fromPeer: false,
      });
    },
    tellMany(count, _at, messageIds = []) {
      held = new Set(messageIds);
      desk.show({
        subject: TELLS_HELD_SUBJECT,
        kind: 'tell',
        needsPerson: false,
        mode: null,
        ...heldWords(count),
        tookMs: null,
        fromPeer: false,
      });
    },
    over(messageIds) {
      for (const messageId of messageIds) end(`${TELL_PREFIX}${messageId}`);
      const inHeld = held;
      if (inHeld === null || !messageIds.some((id) => inHeld.size === 0 || inHeld.has(id))) return;
      // Its number is wrong as soon as one of them is read.
      held = null;
      end(TELLS_HELD_SUBJECT);
    },
    threadWorks() {
      desk.withdraw(PERSONAL_SUBJECT);
    },
    threadEnded({ end, startedAt, fromPeer }) {
      if (end === 'quiet') return;
      desk.show({
        subject: PERSONAL_SUBJECT,
        kind: end === 'failed' ? 'failed' : 'done',
        needsPerson: false,
        mode: null,
        title: PERSONAL_TITLE,
        body: end === 'failed' ? FAILED : DONE_IN_CHAT,
        tookMs: Math.max(0, desk.now() - startedAt),
        fromPeer,
      });
    },
  };
}
