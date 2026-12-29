/** What the agent hosts need from iMessage. Every member but `fresh` reads memory only. */

import type { KeyUse } from '../key-use.js';
import type { ChatMode } from '../types.js';

export interface IMessageSource {
  /** `mlx_imessage` goes into this mode's new and loaded sessions when iMessage is ready and enabled for the mode. */
  serves(mode: ChatMode): boolean;
  /** The host's socket path or pipe `mlx_imessage` asks for reads and draft previews; `''` until it is listening. */
  readonly endpoint: string;
  /**
   * A new key for one session of `mode` (its `mlx_imessage` env), or null while iMessage is off for it. A key of a
   * background run makes no draft.
   */
  issueKey(mode: ChatMode, use?: KeyUse): string | null;
  /** The session's `mlx_imessage` is gone: its key reads nothing more. */
  revokeKey(key: string | null): void;
  /** Before a session starts or loads: ensures the broker endpoint is up (bounded, never throws). */
  fresh(): Promise<void>;
  /** Redaction needles: the live broker session keys. */
  secretNeedles(): string[];
  /** Chat and Work: a web call of a conversation that read private iMessage data waits for the user. */
  asksBeforeWeb(): boolean;
  /** Whether the live `mlx_imessage` session key has read private iMessage data through the broker. */
  hasReadPrivate?(key: string | null): boolean;
  /** Clears broker private-read state for `key` (after a rewind removes earlier iMessage reads). */
  clearPrivateRead?(key: string | null): void;
}
