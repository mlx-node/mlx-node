/**
 * What's new after an update: the Control Panel keeps the last app version the user has seen the notes of, in
 * `~/.mlx-node/desktop/whats-new.json` (`{"version":1,"seen":"X.Y.Z"}`, 0600), and decides from it what the window
 * shows. The notes themselves are `ui/src/lib/changelog.ts`; the host only knows versions.
 */

import { readFile } from 'node:fs/promises';
import { mkdir } from 'node:fs/promises';
import { dirname } from 'node:path';

import { compareAppVersions, parseAppVersion } from './app-version.js';
import { writeFileAtomic } from './chat/paths.js';

/** `GET /api/app/whats-new`. */
export interface WhatsNewState {
  /** The running app version. */
  current: string;
  /** The window opens by itself. */
  show: boolean;
  /** With `show`: the versions newer than this one, up to `current`; null: only `current`. */
  after: string | null;
}

/** What the start of the app decides, from the stored version and whether any app data was there before it. */
export type WhatsNewDecision =
  /** Nothing earlier: a fresh install. Record `current`, show nothing. */
  | { kind: 'fresh' }
  /** Show the notes of the versions in (`after`, `current`]; `after` null = only `current`. */
  | { kind: 'show'; after: string | null }
  /** Seen already, or a downgrade (the stored version stays), or a version that is not `X.Y.Z`. */
  | { kind: 'none' };

/**
 * The upgrade rule.
 *
 * | stored            | earlier data | result                      |
 * | ----------------- | ------------ | --------------------------- |
 * | none / unreadable | no           | fresh: record, show nothing |
 * | none / unreadable | yes          | show `current` only         |
 * | older             | any          | show (stored, current]      |
 * | same              | any          | nothing                     |
 * | newer (downgrade) | any          | nothing, stored kept        |
 *
 * A running version that is not `X.Y.Z` (a dev build) shows nothing.
 */
export function decideWhatsNew(input: {
  current: string;
  stored: string | null;
  earlierData: boolean;
}): WhatsNewDecision {
  if (parseAppVersion(input.current) === null) return { kind: 'none' };
  const stored = input.stored !== null && parseAppVersion(input.stored) !== null ? input.stored : null;
  if (stored === null) return input.earlierData ? { kind: 'show', after: null } : { kind: 'fresh' };
  const order = compareAppVersions(stored, input.current);
  if (order === null || order >= 0) return { kind: 'none' };
  return { kind: 'show', after: stored };
}

/** Only `version: 1` with a string `seen` is read; anything else reads as nothing stored. */
export function parseWhatsNewFile(text: string): string | null {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return null;
  const r = raw as Record<string, unknown>;
  if (r.version !== 1 || typeof r.seen !== 'string') return null;
  return r.seen;
}

export interface WhatsNewStoreOptions {
  /** The file; null keeps nothing (an in-memory database): the window never opens by itself. */
  path: string | null;
  /** The running app version. */
  current: string;
  /** Whether app data was there before this start (the dashboard database existed). */
  earlierData: boolean;
}

/** The last seen version, read and written on the transport thread. Writes run one at a time. */
export class WhatsNewStore {
  readonly #path: string | null;
  readonly #current: string;
  readonly #earlierData: boolean;
  #chain: Promise<unknown> = Promise.resolve();

  constructor(opts: WhatsNewStoreOptions) {
    this.#path = opts.path;
    this.#current = opts.current;
    this.#earlierData = opts.earlierData;
  }

  /**
   * Called once at start: a fresh install records the running version at once, so a restart before the window ever
   * asked (onboarding first) does not read as an upgrade.
   */
  start(): Promise<void> {
    return this.#serial(async () => {
      if (this.#path === null) return;
      const decision = decideWhatsNew({
        current: this.#current,
        stored: await this.#read(),
        earlierData: this.#earlierData,
      });
      if (decision.kind === 'fresh') await this.#write(this.#current);
    }).catch(() => undefined);
  }

  /** What the window shows by itself. A fresh install's first answer records the running version. */
  state(): Promise<WhatsNewState> {
    return this.#serial(async () => {
      const current = this.#current;
      if (this.#path === null) return { current, show: false, after: null };
      const decision = decideWhatsNew({ current, stored: await this.#read(), earlierData: this.#earlierData });
      if (decision.kind === 'fresh') {
        await this.#write(current);
        return { current, show: false, after: null };
      }
      if (decision.kind === 'none') return { current, show: false, after: null };
      return { current, show: true, after: decision.after };
    });
  }

  /** The window was closed: the running version is seen. A newer stored version (a downgrade) is kept. */
  markSeen(): Promise<WhatsNewState> {
    return this.#serial(async () => {
      const current = this.#current;
      if (this.#path === null || parseAppVersion(current) === null) return { current, show: false, after: null };
      const stored = await this.#read();
      const order = stored === null ? null : compareAppVersions(stored, current);
      if (order === null || order < 0) await this.#write(current);
      return { current, show: false, after: null };
    });
  }

  async #read(): Promise<string | null> {
    if (this.#path === null) return null;
    try {
      return parseWhatsNewFile(await readFile(this.#path, 'utf8'));
    } catch {
      return null;
    }
  }

  async #write(version: string): Promise<void> {
    if (this.#path === null) return;
    await mkdir(dirname(this.#path), { recursive: true });
    await writeFileAtomic(this.#path, `${JSON.stringify({ version: 1, seen: version })}\n`);
  }

  #serial<T>(run: () => Promise<T>): Promise<T> {
    const next = this.#chain.then(run, run);
    this.#chain = next.catch(() => undefined);
    return next;
  }
}
