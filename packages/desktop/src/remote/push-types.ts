/** The seam between the notice router (`main/notices.ts`) and the sender of pushes (`push.ts`). */

import type { Notice } from '@mlx-node/dashboard';

/** Kept equal to the name in `packages/dashboard/src/notices/types.ts`: MAIN imports no dashboard value. */
export const PERSONAL_SUBJECT = 'personal';

/** A paired phone that a push reaches, with the switches of its own Settings. */
export interface PushTarget {
  deviceId: string;
  needsPerson: boolean;
  finished: boolean;
  /**
   * Messages of Personal. The two switches above do not count for them. Absent: an app from before Personal, which
   * cannot open its page.
   */
  tells?: 'words' | 'fixed' | 'off';
}

export interface PushSender {
  /** Empty while sharing is off. */
  targets(): readonly PushTarget[];
  /** Never throws. The pushes of one device keep their order. A lost push is not sent again. */
  send(deviceId: string, notice: Notice): void;
  /** Takes a sent notice off the phone, as far as iOS allows it. Never throws. */
  withdraw(deviceId: string, notice: Pick<Notice, 'id' | 'subject'>): void;
}

export function wantsPush(target: Omit<PushTarget, 'deviceId'>, notice: Notice): boolean {
  const { tells } = target;
  if (notice.kind === 'tell') return tells !== undefined && tells !== 'off';
  if (notice.subject === PERSONAL_SUBJECT && tells === undefined) return false;
  return notice.needsPerson ? target.needsPerson : target.finished;
}

/** A message of Personal on a device that shows none of its words. Its title can name a job. */
export function fixedWords(notice: Notice): { title: string; body: string } {
  return { title: 'Personal', body: notice.fixed ?? 'Something for you' };
}
