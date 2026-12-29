/**
 * GitHub for the agents: the switch, the sign-in of `gh` as `GithubService` knows it, and the socket `mlx_github` asks.
 * While the switch is off this service asks neither `gh` nor GitHub.
 */

import { ApiError } from '../../api/errors.js';
import type { GithubService } from '../../github/service.js';
import type { GhAuthAnswer, GhAuthState } from '../../github/types.js';
import type { SourceGap } from '../source-gap.js';
import type { ChatMode } from '../types.js';
import { answerCall } from './answers.js';
import { GithubBroker } from './broker.js';
import { defaultGithubSettings, readGithubSettings, writeGithubSettings, type GithubSettings } from './settings.js';
import type { GithubHooks, GithubSource } from './source.js';

/** The most a session waits for the sign-in check. A cold one can take 15 seconds; it then goes on by itself. */
export const FRESH_WAIT_MS = 3_000;

export interface GithubAccountOptions {
  github: GithubService;
  paths: { settings: string; brokerDir: string };
  platform?: NodeJS.Platform;
  now?: () => number;
  /** The whole budget of one call of a tool. */
  budgetMs?: number;
}

export class GithubAccountService implements GithubSource {
  private readonly github: GithubService;
  private readonly settingsPath: string;
  private readonly broker: GithubBroker;
  private settings: GithubSettings = defaultGithubSettings();
  /** The account of the last sign-in `gh` was sure of; null when it was sure there is none, or before that. */
  private account: { login: string | null } | null = null;
  /** The switch is read. */
  private isRead = false;
  /** A check was sure of the sign-in, or that there is none. */
  private isSure = false;
  private started: Promise<void> | null = null;
  private chain: Promise<unknown> = Promise.resolve();
  private closed = false;
  /** Until a host is there to note what its sessions read, no text leaves. */
  private hooks: GithubHooks = {
    servedChanged: () => {},
    stateChanged: () => {},
    privateRead: () => false,
    textRead: () => false,
  };

  constructor(options: GithubAccountOptions) {
    this.github = options.github;
    this.settingsPath = options.paths.settings;
    const deps = {
      ask: options.github.request.bind(options.github),
      now: options.now ?? Date.now,
    };
    this.broker = new GithubBroker({
      dir: options.paths.brokerDir,
      platform: options.platform,
      budgetMs: options.budgetMs,
      answer: (ask, signal) => answerCall(deps, ask.tool, ask.args, signal),
      offCode: () => (this.settings.useInPersonal && this.account === null ? 'signed-out' : 'off'),
      gate: (key, reads) => (reads === 'private' ? this.hooks.privateRead(key) : this.hooks.textRead(key)),
    });
    options.github.watchAuth((state) => this.signInRead(state));
  }

  attach(hooks: GithubHooks): void {
    this.hooks = hooks;
  }

  /** Reads the switch. When it is on, the endpoint starts and the sign-in is checked in the background. */
  start(): Promise<void> {
    this.started ??= (async () => {
      this.settings = await readGithubSettings(this.settingsPath);
      this.isRead = true;
      if (this.settings.useInPersonal) void this.ready().catch(() => {});
    })();
    return this.started;
  }

  async close(): Promise<void> {
    this.closed = true;
    await this.broker.close();
    await this.chain.catch(() => {});
  }

  // ---- GithubSource ----------------------------------------------------------------------------------------------

  serves(mode: ChatMode): boolean {
    return !this.closed && mode === 'personal' && this.settings.useInPersonal && this.account !== null;
  }

  gap(): SourceGap {
    if (!this.isRead) return 'unknown';
    if (!this.settings.useInPersonal) return 'off';
    return this.isSure && this.account === null ? 'no-access' : 'unknown';
  }

  get endpoint(): string {
    return this.broker.endpoint;
  }

  /** A key of a run is as good as one of a session: every tool only reads. */
  issueKey(mode: ChatMode): string | null {
    return this.serves(mode) ? this.broker.issue(mode) : null;
  }

  revokeKey(key: string | null): void {
    this.broker.revoke(key);
  }

  async fresh(): Promise<void> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const over = new Promise<void>((resolve) => {
      timer = setTimeout(resolve, FRESH_WAIT_MS);
    });
    const ready = this.start()
      .then(() => this.ready())
      .catch(() => {});
    await Promise.race([ready, over]);
    clearTimeout(timer);
  }

  secretNeedles(): string[] {
    const token = this.github.heldToken();
    return token === null ? this.broker.liveKeys() : [...this.broker.liveKeys(), token];
  }

  // ---- The routes ------------------------------------------------------------------------------------------------

  async auth(): Promise<GhAuthAnswer> {
    await this.start();
    return this.answerOf(await this.github.auth());
  }

  async recheck(): Promise<GhAuthAnswer> {
    await this.start();
    return this.answerOf(await this.github.recheck());
  }

  async setSwitches(input: { useInPersonal: boolean }): Promise<GhAuthAnswer> {
    await this.start();
    await this.exclusive(async () => {
      if (this.closed || input.useInPersonal === this.settings.useInPersonal) return;
      const next: GithubSettings = { version: 1, useInPersonal: input.useInPersonal };
      try {
        await writeGithubSettings(this.settingsPath, next);
      } catch {
        throw new ApiError('E_INTERNAL', 'The GitHub setting could not be saved.');
      }
      if (next.useInPersonal) await this.broker.listen();
      this.change(() => {
        this.settings = next;
      });
      this.hooks.stateChanged();
    });
    return this.auth();
  }

  // ---- Inside ----------------------------------------------------------------------------------------------------

  private answerOf(state: GhAuthState): GhAuthAnswer {
    return { ...state, useInPersonal: this.settings.useInPersonal };
  }

  /** With the switch on: the endpoint is up and the sign-in is known. {@link signInRead} hears of a new check itself. */
  private async ready(): Promise<void> {
    if (this.closed || !this.settings.useInPersonal) return;
    const [state] = await Promise.all([this.github.auth(), this.broker.listen()]);
    this.signInRead(state);
  }

  /**
   * A check that could not ask GitHub (no network, a timeout) says nothing of the sign-in, so what was known stays: else
   * each short loss of the network would end the sessions that have GitHub.
   */
  private signInRead(state: GhAuthState): void {
    if (this.closed || state.kind === 'error') return;
    this.isSure = true;
    const next = state.kind === 'signed-in' ? { login: state.login } : null;
    if (next?.login === this.account?.login && (next === null) === (this.account === null)) return;
    const other = next !== null && this.account !== null;
    const told = this.change(() => {
      this.account = next;
    });
    // Another account: the same mode is served, but not from where its sessions read so far.
    if (other && !told && this.serves('personal')) this.hooks.servedChanged(['personal']);
    this.hooks.stateChanged();
  }

  /** Runs `set`; when it changed what is served, revokes the keys of what is not, and tells the host. */
  private change(set: () => void): boolean {
    const before = this.serves('personal');
    set();
    const now = this.serves('personal');
    if (!now) this.broker.revokeWhere((mode) => !this.serves(mode));
    if (before !== now) this.hooks.servedChanged(['personal']);
    return before !== now;
  }

  private exclusive<T>(run: () => Promise<T>): Promise<T> {
    const next = this.chain.then(run, run);
    this.chain = next.catch(() => {});
    return next;
  }
}
