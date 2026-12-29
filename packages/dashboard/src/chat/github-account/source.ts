/** What the agent hosts need from GitHub. Every member but `fresh` reads memory only. */

import type { KeyUse } from '../key-use.js';
import type { SourceGap } from '../source-gap.js';
import type { ChatMode } from '../types.js';

export interface GithubHooks {
  /** The switch or the sign-in changed what these modes reach: their agent hosts restart when idle, and no other one. */
  servedChanged(modes: readonly ChatMode[]): void;
  stateChanged(): void;
  /** Before an answer with a private or unknown repository leaves the host. False: the text must not go out. */
  privateRead(key: string): boolean;
  /** Before any other answer leaves the host. False: the text must not go out. */
  textRead(key: string): boolean;
}

export interface GithubSource {
  /** `mlx_github` goes into this mode's new and loaded sessions: `gh` is signed in, and the switch of the mode is on. */
  serves(mode: ChatMode): boolean;
  /** Why {@link serves} says no. The answer counts only then. */
  gap(mode: ChatMode): SourceGap;
  /** The host's socket path or pipe `mlx_github` asks; '' until it is listening. */
  readonly endpoint: string;
  /** A new key for one session or run of `mode`, or null while GitHub is off for it. */
  issueKey(mode: ChatMode, use: KeyUse): string | null;
  /** The session's `mlx_github` is gone: its key reads nothing more. */
  revokeKey(key: string | null): void;
  /** Before a session starts or loads: the endpoint is up and the sign-in is known (bounded, never throws). */
  fresh(): Promise<void>;
  /** Redaction needles: the live keys and the token. */
  secretNeedles(): string[];
  attach(hooks: GithubHooks): void;
}
