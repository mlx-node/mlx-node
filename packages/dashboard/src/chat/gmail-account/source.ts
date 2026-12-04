/** What the agent hosts need from Gmail. Every member but `fresh` reads memory only. */

import type { ChatMode } from '../types.js';

export interface GmailSource {
  /** `mlx_gmail` goes into this mode's new and loaded sessions: connected, can read, and on for the mode. */
  serves(mode: ChatMode): boolean;
  /** The access token file `mlx_gmail` reads. */
  readonly tokenFile: string;
  /** Before a session starts or loads: a token with less than 10 minutes left is replaced first (bounded, never throws). */
  fresh(): Promise<void>;
  /** Redaction needles: the refresh and access tokens, current and replaced, and the client secret. */
  secretNeedles(): string[];
}
