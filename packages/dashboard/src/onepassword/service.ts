/**
 * 1Password on the transport thread: where the app is (no prompt), the saved accounts, the accounts 1Password CLI
 * lists, and Connect. Connect is the only call that reaches 1Password: it goes to the 1Password helper through MAIN
 * (`control`), which keeps one SDK client per account. A Connect returns at once with the attempt `waiting`; the page
 * reads the state again until it ends. Each account row asks MAIN `status`, which MAIN answers without the helper.
 * Nothing here logs an account, an address or an SDK message.
 */

import { homedir } from 'node:os';

import { ApiError } from '../api/errors.js';
import { findOnPath, type FindOnPathOptions } from '../chat/skills/cli-check.js';
import { runBin, type GitRun } from '../chat/work-git.js';
import { AccountStore, isAccountText, isSignInAddress, type StoredAccount } from './accounts.js';
import { ACCOUNT_LIST_ARGS, findOp, opEnv, parseAccountList } from './cli.js';
import { defaultDetectDeps, detectOnePassword } from './detect.js';
import { replyOutcome } from './outcome.js';
import {
  ONEPASSWORD_ACCOUNTS_MAX,
  ONEPASSWORD_IDLE_MS,
  readConnectReply,
  readStatusReply,
  readSwitchReply,
  type OnePasswordAccount,
  type OnePasswordApp,
  type OnePasswordAttempt,
  type OnePasswordCliAccounts,
  type OnePasswordConnectInput,
  type OnePasswordConnectReply,
  type OnePasswordHelperRequest,
  type OnePasswordState,
  type OnePasswordSwitch,
} from './types.js';

export interface OnePasswordDeps {
  platform: NodeJS.Platform;
  /** The app's own environment; `op`'s is built from a few of its variables (`opEnv`). */
  base: NodeJS.ProcessEnv;
  home: string;
  /** The login shell's `PATH`, which the first `op` run waits for. */
  loginPath: Promise<string | null> | undefined;
  /** The account list file (`ChatPaths.onePassword`). */
  storePath: string;
  /** The saved accounts; an {@link AccountStore} on {@link storePath} unless a test gives its own. */
  accounts: AccountList;
  /** The 1Password helper, through MAIN. Absent outside the desktop app: Connect answers 503. */
  control: ((request: OnePasswordHelperRequest) => Promise<unknown>) | undefined;
  detect: () => Promise<OnePasswordApp>;
  find: (name: string, path: string | undefined, options: FindOnPathOptions) => Promise<string | null>;
  run: (
    bin: string,
    args: readonly string[],
    env: Readonly<Record<string, string>>,
    options: { timeoutMs: number },
  ) => Promise<GitRun>;
  now: () => number;
  /** A Connect with no answer this long ends as `no-answer`; the helper's late answer still counts. */
  connectWaitMs: number;
  /** A detection this old is done again on the next read. */
  detectFreshMs: number;
  /** The CLI account list is kept this long. */
  cliFreshMs: number;
  opMs: number;
  /** Runs after an account is removed, before Remove answers: the Password book drops that account's logins. */
  onRemove?: (id: string) => Promise<void>;
}

export type AccountList = Pick<AccountStore, 'list' | 'put' | 'remove'>;

/** What the page shows when Connect waited {@link OnePasswordDeps.connectWaitMs} with no answer. */
export const NO_ANSWER_IN_TIME = '1Password did not answer in 2 minutes.';
const HELPER_FAILED = 'The 1Password helper did not answer.';
/** What the page shows when 1Password answered but the account file could not be written. */
const ACCOUNT_NOT_SAVED = 'Portato could not save the account. Press Retry to connect it again.';
const ACCOUNTS_FULL = `Portato keeps up to ${ONEPASSWORD_ACCOUNTS_MAX} 1Password accounts. Remove one, then press Retry.`;

interface Kept<T> {
  at: number;
  value: T;
}

export class OnePasswordService {
  readonly #deps: OnePasswordDeps;
  readonly #store: AccountList;
  #app: Kept<OnePasswordApp> | null = null;
  #detecting: Promise<Kept<OnePasswordApp>> | null = null;
  #cli: Kept<OnePasswordCliAccounts> | null = null;
  #cliFlight: Promise<OnePasswordCliAccounts> | null = null;
  #attempt: OnePasswordAttempt | null = null;
  /** The save of attempt `seq`'s answer, once it started: a Cancel then waits for it and answers its outcome. */
  #saving: { seq: number; done: Promise<unknown> } | null = null;
  #seq = 0;

  constructor(deps: Partial<OnePasswordDeps> & Pick<OnePasswordDeps, 'storePath'>) {
    const platform = deps.platform ?? process.platform;
    const home = deps.home ?? homedir();
    const detectDeps = defaultDetectDeps(platform, home);
    this.#deps = {
      platform,
      base: process.env,
      home,
      loginPath: undefined,
      control: undefined,
      detect: () => detectOnePassword(detectDeps),
      find: findOnPath,
      run: (bin, args, env, options) => runBin(bin, args, env, options, platform),
      now: Date.now,
      connectWaitMs: 120_000,
      detectFreshMs: 30_000,
      cliFreshMs: 5 * 60_000,
      opMs: 5_000,
      ...deps,
      accounts: deps.accounts ?? new AccountStore(deps.storePath),
    };
    this.#store = this.#deps.accounts;
  }

  /** The state, with a detection no older than {@link OnePasswordDeps.detectFreshMs}. */
  async state(): Promise<OnePasswordState> {
    return this.#view(await this.#detected(false));
  }

  /** Check again: looks for the app now, and asks 1Password CLI again on the next account list. */
  async check(): Promise<OnePasswordState> {
    this.#cli = null;
    return this.#view(await this.#detected(true));
  }

  /**
   * Whether 1Password runs and its "Integrate with 1Password SDKs" switch is on, as MAIN reads them with no prompt.
   * Read fresh every call: the page asks while the person flips the switch. Both `unknown` outside the desktop app.
   */
  async readSwitch(): Promise<OnePasswordSwitch> {
    const control = this.#deps.control;
    if (control === undefined) return { app: 'unknown', sdk: 'unknown' };
    try {
      return readSwitchReply(await control({ op: 'switch' }));
    } catch {
      return { app: 'unknown', sdk: 'unknown' };
    }
  }

  /** The accounts 1Password CLI lists; kept {@link OnePasswordDeps.cliFreshMs}. */
  async cliAccounts(): Promise<OnePasswordCliAccounts> {
    const kept = this.#cli;
    if (kept !== null && this.#deps.now() - kept.at < this.#deps.cliFreshMs) return kept.value;
    this.#cliFlight ??= this.#readCli().finally(() => {
      this.#cliFlight = null;
    });
    return this.#cliFlight;
  }

  /**
   * Starts a Connect and answers at once with it `waiting`. The same account while one waits joins it; another
   * account is refused until 1Password answers. With no 1Password library the state comes back with nothing started.
   */
  async connect(input: OnePasswordConnectInput): Promise<OnePasswordState> {
    const control = this.#deps.control;
    if (control === undefined) {
      throw new ApiError('E_UNAVAILABLE', '1Password is not available in this build.', 'onepassword-unavailable');
    }
    const before = this.#attempt;
    if (before !== null && before.phase === 'waiting') {
      if (before.account === input.account) return this.state();
      throw ApiError.conflict('1Password is still asking about another account.', 'onepassword-busy');
    }
    // Taken before the first await: a Connect that comes meanwhile joins it or is refused.
    this.#seq += 1;
    const reserved: OnePasswordAttempt = {
      seq: this.#seq,
      account: input.account,
      label: input.url ?? input.account,
      url: input.url ?? null,
      phase: 'waiting',
      message: null,
    };
    this.#attempt = reserved;
    const app = await this.#detected(true);
    if (app.value.state !== 'ready') {
      if (this.#attempt === reserved) this.#attempt = before;
      return this.#view(app);
    }
    const known = (await this.#store.list()).find((account) => account.id === input.account);
    // A Cancel or a Remove came first: nothing goes to 1Password.
    if (this.#attempt !== reserved) return this.#view(app);
    const url = input.url ?? known?.url ?? null;
    const attempt: OnePasswordAttempt = { ...reserved, label: url ?? known?.label ?? input.account, url };
    this.#attempt = attempt;
    void this.#run(attempt, control);
    return this.#view(app);
  }

  /**
   * Ends the wait in Portato only: 1Password's own window may stay open. When the answer is already being saved, it
   * waits for the save and answers that outcome.
   */
  async cancel(): Promise<OnePasswordState> {
    const attempt = this.#attempt;
    if (attempt !== null && attempt.phase === 'waiting') {
      const saving = this.#saving;
      if (saving !== null && saving.seq === attempt.seq) await saving.done;
      else this.#attempt = { ...attempt, phase: 'cancelled' };
    }
    return this.state();
  }

  /**
   * Forgets the account here and drops its SDK client in the helper; a Connect for it ends with it, and its late
   * answer adds nothing. Then {@link OnePasswordDeps.onRemove} runs. 404 when no account has that id.
   */
  async remove(id: string): Promise<OnePasswordState> {
    // Ended before the write: an answer landing while it runs would queue a save after it and bring the account back.
    if (this.#attempt?.account === id) this.#attempt = null;
    if (!(await this.#store.remove(id))) throw ApiError.notFound('No such 1Password account.');
    void this.#deps.control?.({ op: 'forget', account: id }).catch(() => {});
    await this.#deps.onRemove?.(id);
    return this.state();
  }

  async #run(
    attempt: OnePasswordAttempt,
    control: (request: OnePasswordHelperRequest) => Promise<unknown>,
  ): Promise<void> {
    const timer = setTimeout(() => {
      void this.#end(attempt.seq, { kind: 'stopped', message: NO_ANSWER_IN_TIME });
    }, this.#deps.connectWaitMs);
    timer.unref?.();
    let reply: OnePasswordConnectReply;
    try {
      reply = readConnectReply(await control({ op: 'connect', account: attempt.account })) ?? {
        kind: 'stopped',
        message: HELPER_FAILED,
      };
    } catch {
      reply = { kind: 'stopped', message: HELPER_FAILED };
    }
    clearTimeout(timer);
    await this.#end(attempt.seq, reply);
  }

  /**
   * Ends attempt `seq` with `reply` when it still waits; a cancelled or ended attempt saves nothing. A save that fails
   * ends as `no-answer`, not allowed: the book and Peek use only saved accounts.
   */
  async #end(seq: number, reply: OnePasswordConnectReply): Promise<void> {
    const attempt = this.#attempt;
    const outcome = replyOutcome(reply);
    // The SDK found no app, or a library without its call: the next read looks for the app again.
    if (outcome.state === 'app-not-found' || outcome.state === 'app-too-old') this.#app = null;
    if (attempt === null || attempt.seq !== seq || attempt.phase !== 'waiting') return;
    if (outcome.state === 'allowed' || outcome.state === 'expired') {
      // The one commit point: from here a Cancel waits for this save instead of ending the attempt.
      const done = this.#store
        .put({ id: attempt.account, label: attempt.label, url: attempt.url, addedAt: this.#deps.now() })
        .then(
          (saved) => (saved ? null : ACCOUNTS_FULL),
          () => ACCOUNT_NOT_SAVED,
        );
      this.#saving = { seq, done };
      const failed = await done;
      if (this.#saving?.seq === seq) this.#saving = null;
      if (this.#attempt !== attempt) return;
      if (failed !== null) {
        this.#attempt = { ...attempt, phase: 'no-answer', message: failed };
        return;
      }
    }
    const phase = outcome.state === 'app-not-found' || outcome.state === 'app-too-old' ? 'no-answer' : outcome.state;
    this.#attempt = { ...attempt, phase, message: phase === 'no-answer' ? outcome.message : null };
  }

  async #detected(fresh: boolean): Promise<Kept<OnePasswordApp>> {
    const kept = this.#app;
    if (!fresh && kept !== null && this.#deps.now() - kept.at < this.#deps.detectFreshMs) return kept;
    this.#detecting ??= this.#deps
      .detect()
      .catch((): OnePasswordApp => ({ state: 'not-found', version: null }))
      .then((value) => {
        const next = { at: this.#deps.now(), value };
        this.#app = next;
        return next;
      })
      .finally(() => {
        this.#detecting = null;
      });
    return this.#detecting;
  }

  async #view(app: Kept<OnePasswordApp>): Promise<OnePasswordState> {
    const stored = await this.#store.list();
    const attempt = this.#attempt;
    return {
      available: this.#deps.control !== undefined,
      app: app.value,
      accounts: await Promise.all(stored.map((account) => this.#account(account, attempt))),
      attempt,
      checkedAt: app.at,
    };
  }

  /**
   * `allowed` while MAIN says 1Password answered a call of the account, from any path, in the helper running now and
   * within {@link ONEPASSWORD_IDLE_MS}: the approval lives in that process, and a restarted helper asks again.
   */
  async #account(account: StoredAccount, attempt: OnePasswordAttempt | null): Promise<OnePasswordAccount> {
    const row = { id: account.id, label: account.label, url: account.url };
    if (attempt !== null && attempt.phase === 'waiting' && attempt.account === account.id) {
      return { ...row, status: 'waiting' };
    }
    const okAt = await this.#okAt(account.id);
    const allowed = okAt !== null && this.#deps.now() - okAt < ONEPASSWORD_IDLE_MS;
    return { ...row, status: allowed ? 'allowed' : 'asks' };
  }

  async #okAt(account: string): Promise<number | null> {
    const control = this.#deps.control;
    if (control === undefined) return null;
    try {
      return readStatusReply(await control({ op: 'status', account }));
    } catch {
      return null;
    }
  }

  async #readCli(): Promise<OnePasswordCliAccounts> {
    const none: OnePasswordCliAccounts = { installed: false, accounts: [] };
    let value = none;
    try {
      const env = opEnv(this.#deps.base, this.#deps.home, (await this.#deps.loginPath) ?? null, this.#deps.platform);
      const op = await findOp(env.PATH, this.#deps.platform, this.#deps.find);
      if (op !== null) {
        const run = await this.#deps.run(op, ACCOUNT_LIST_ARGS, env, { timeoutMs: this.#deps.opMs });
        const accounts = run.ended === 'exit' && run.code === 0 ? parseAccountList(run.stdout) : null;
        value = { installed: true, accounts: accounts ?? [] };
      }
    } catch {
      value = none;
    }
    this.#cli = { at: this.#deps.now(), value };
    return value;
  }
}

/** `POST /api/onepassword/connect`: `{account}` or `{account, url}`, nothing else. */
export function connectInput(body: unknown): OnePasswordConnectInput {
  if (typeof body !== 'object' || body === null || Array.isArray(body)) {
    throw ApiError.badRequest('The body must be an object.');
  }
  const record = body as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    if (key !== 'account' && key !== 'url') throw ApiError.badRequest('Unknown field.');
  }
  if (!isAccountText(record.account)) throw ApiError.badRequest('Type the account name.');
  if (record.url === undefined) return { account: record.account };
  if (!isSignInAddress(record.url)) throw ApiError.badRequest('That sign-in address is not valid.');
  return { account: record.account, url: record.url };
}

/** `DELETE /api/onepassword/accounts/:id`. */
export function accountParam(value: string | undefined): string {
  if (!isAccountText(value)) throw ApiError.notFound('No such 1Password account.');
  return value;
}
