/** What the agent hosts need from Gmail. Every member but `fresh` reads memory only. */

import type { KeyUse } from '../key-use.js';
import type { ChatMode } from '../types.js';

export interface GmailSource {
  /** `mlx_gmail` goes into this mode's new and loaded sessions: at least one account is connected, can read, and is on for the mode. */
  serves(mode: ChatMode): boolean;
  /**
   * The accounts a session of `mode` reaches now, in add order. Each call of `mlx_gmail` is checked against this list
   * as it is then, so a session started with another list never reaches an account that is off.
   */
  accounts(mode: ChatMode): string[];
  /** The host's socket path or pipe `mlx_gmail` asks for reads; '' until it is listening. */
  readonly endpoint: string;
  /**
   * A new key for one session of `mode` (its `mlx_gmail` env), or null while Gmail is off for it. A key of a background
   * run makes no draft.
   */
  issueKey(mode: ChatMode, use?: KeyUse): string | null;
  /** The session's `mlx_gmail` is gone: its key reads nothing more. */
  revokeKey(key: string | null): void;
  /**
   * Before a session starts or loads: the endpoint is up, and a token with less than 10 minutes left is replaced
   * first (bounded, never throws).
   */
  fresh(): Promise<void>;
  /** Redaction needles: the refresh and access tokens, current and replaced, and the client secret. */
  secretNeedles(): string[];
  /**
   * Chat and Work: a web call of a conversation that read mail waits for the user (the setting "Ask before web search";
   * on by default, and again after the last account is disconnected).
   */
  asksBeforeWeb(): boolean;
  /** Whether the live `mlx_gmail` session key has answered a mail search or thread read through the broker. */
  hasReadMail?(key: string | null): boolean;
  /** Clears broker mail-read state for `key` (after a rewind removes earlier mail reads). */
  clearMailRead?(key: string | null): void;
}
