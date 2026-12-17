/** The seam between the notice router (`main/notices.ts`) and the sender of pushes (`push.ts`). */

import type { Notice } from '@mlx-node/dashboard';

/** A paired phone that a push reaches, with the two switches of its own Settings. */
export interface PushTarget {
  deviceId: string;
  needsPerson: boolean;
  finished: boolean;
}

export interface PushSender {
  /** Empty while sharing is off. */
  targets(): readonly PushTarget[];
  /** Never throws. The pushes of one device keep their order. A lost push is not sent again. */
  send(deviceId: string, notice: Notice): void;
  /** Takes a sent notice off the phone, as far as iOS allows it. Never throws. */
  withdraw(deviceId: string, notice: Pick<Notice, 'id' | 'subject'>): void;
}
