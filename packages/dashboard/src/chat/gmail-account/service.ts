/**
 * Gmail in Portato: up to five accounts, each with its sign-in, tokens, two switches, Send and Disconnect. Mail and
 * tokens go only between this computer and Google. Each refresh token lives only in the OS secret store, called the
 * Keychain here on every platform (`secrets.ts`, one item per account), and in memory; the one-hour access tokens only
 * in memory. `mlx_gmail` holds no token: it asks this process for a search, a read or a draft's account over a local
 * socket with its session's key (`broker.ts`), and this process picks the accounts that are on for the session's mode
 * at that moment and makes the Google calls. The model never sends: Send is a route the user's button calls. Changes
 * run one at a time; every Google and Keychain failure ends in a state, never in a throw out of a timer. Every request
 * to Google ends at once when the app quits.
 */

import { ApiError, type ApiErrorCode } from '../../api/errors.js';
import type { BrokerRequest } from '../gmail/broker-wire.js';
import { GMAIL_ORIGIN, googleRequest, list, record, text, type GoogleReply } from '../gmail/http.js';
import { header } from '../gmail/message.js';
import { isGmailId } from '../gmail/result-text.js';
import { formatDraftText, formatErrorText, type GmailErrorCode } from '../gmail/result-text.js';
import type { KeyUse } from '../key-use.js';
import type { SourceGap } from '../source-gap.js';
import { CHAT_MODES, type ChatMode } from '../types.js';
import { withoutHidden } from '../web/normalize.js';
import { GmailBroker, type BrokerSession } from './broker.js';
import { DRAFTS_MAX, DraftsFullError, DraftsUnreadableError, type ForkLines, GmailDraftStore } from './drafts.js';
import { startLoopback, type CallbackAnswer, type Loopback } from './loopback.js';
import { isMessageId, parseMailboxes, rawMessage, type ReplyTo } from './mime.js';
import {
  authUrl,
  exchangeCode,
  grants,
  newPkce,
  refreshAccess,
  revokeToken,
  type CallbackQuery,
  type GoogleClient,
  type OAuthDeps,
  type Pkce,
  type TokenGrant,
} from './oauth.js';
import { readThreadText, searchAccount, searchText, type SearchHit } from './reader.js';
import { GMAIL_LEGACY_ACCOUNT, gmailKeychainAccount, secretStoreName, type GmailSecretStore } from './secrets.js';
import {
  accountId,
  defaultGmailSettings,
  isAccount,
  readGmailSettings,
  writeGmailSettings,
  type GmailAccountSettings,
  type GmailSettings,
} from './settings.js';
import type { GmailSource } from './source.js';
import {
  GMAIL_ACCOUNTS_MAX,
  type GmailAccount,
  type GmailAccountStatus,
  type GmailDraftRecord,
  type GmailDraftReopenReply,
  type GmailDraftReply,
  type GmailDraftsResponse,
  type GmailSendFailure,
  type GmailSendInput,
  type GmailSignInEnd,
  type GmailSignInOutcome,
  type GmailSignInPurpose,
  type GmailSignInReply,
  type GmailState,
  type GmailStatus,
  type GmailSwitchesInput,
} from './types.js';

export const KEYCHAIN_CALL_MS = 8_000;
export const SIGN_IN_MS = 5 * 60_000;
export const REFRESH_EVERY_MS = 50 * 60_000;
/** A session that starts with less than this left on the access token gets a new one first. */
export const FRESH_MARGIN_MS = 10 * 60_000;
/** How long a session start waits for that new token. */
export const FRESH_WAIT_MS = 10_000;
export const RETRY_MS = 60_000;
/** A read for `mlx_gmail` refreshes the token first when less than this is left. */
const READ_MARGIN_MS = 2 * 60_000;

export interface GmailPaths {
  /** `ROOT/gmail.json`. */
  settings: string;
  /** The 0700 folder of the local socket `mlx_gmail` asks (`broker.ts`); no token is ever written there. */
  brokerDir: string;
  /** `ROOT/gmail-drafts/`. */
  drafts: string;
}

export interface GmailServiceOptions {
  paths: GmailPaths;
  /** The Google client of this build; null: Gmail is unavailable. */
  client: GoogleClient | null;
  secrets: GmailSecretStore;
  fetch?: typeof fetch;
  /** Tests: loopback origins in place of `oauth2.googleapis.com` and `gmail.googleapis.com`. */
  oauthBase?: string;
  gmailBase?: string;
  /** Opens the system browser (MAIN). Absent outside the desktop app: the page opens the link itself. */
  openBrowser?: (url: string) => void;
  /** Brings the Portato window to the front (MAIN). */
  focusApp?: () => void;
  now?: () => number;
  /** The platform of the socket (tests: a named pipe path on win32). */
  platform?: NodeJS.Platform;
  keychainCallMs?: number;
  signInMs?: number;
  refreshEveryMs?: number;
  retryMs?: number;
}

/** What the Chat service hears. */
export interface GmailHooks {
  /** What `mlx_gmail` reaches changed for these modes: their agent hosts restart when idle, and no other one. */
  servedChanged(modes: readonly ChatMode[]): void;
  /** Anything in {@link GmailState} changed: the host state is pushed to the page. */
  stateChanged(): void;
  /** A live `mlx_gmail` session key just read mail (fires before the broker sends the reply; false refuses delivery). */
  mailRead?(key: string, mode: ChatMode): boolean | void;
  /** Which stored conversations are forks, and of which: a conversation and its forks share their draft records. */
  forks?(): ForkLines;
}

interface ActiveSignIn {
  purpose: GmailSignInPurpose;
  /** Allow sending or a sign-in again: the account it must come back with. Null: an Add, any account. */
  account: string | null;
  url: string;
  pkce: Pkce;
  loopback: Loopback;
  startedAt: number;
  expiresAt: number;
  timer: ReturnType<typeof setTimeout> | null;
  /** Aborted when the sign-in ends (Cancel, a timeout, quit): its token exchange and profile read stop at once. */
  abort: AbortController;
  /** The Keychain and settings writes began: a Cancel from here on waits for them and sees their result. */
  committing: boolean;
}

/** What holds a draft, and from which conversation: one Send, Discard or Mark as not sent at a time. */
type DraftHold = { kind: 'send' | 'discard' | 'reopen'; at: number; conversationId: string };

/** What Gmail's answer to `messages.send` says of the message. */
type SendVerdict =
  | { kind: 'sent'; messageId: string; threadId: string }
  /** Gmail answered that it did not take the message. */
  | { kind: 'refused'; reason: GmailSendFailure }
  /** The request may have reached Gmail, and nothing says it did not take it. */
  | { kind: 'unknown' };

type Raced<T> = { kind: 'value'; value: T } | { kind: 'timeout' } | { kind: 'error' };

/** What this run holds of one account besides its settings entry: tokens, the Keychain's answer, its refresh timer. */
interface AccountLive {
  refreshToken: string | null;
  access: { token: string; expiresAt: number } | null;
  keychain: 'unknown' | 'ok' | 'down';
  refreshTimer: ReturnType<typeof setTimeout> | null;
}

/** A refused Add: Portato holds the most accounts it connects. */
function accountsFullError(): ApiError {
  return ApiError.conflict(`Portato connects up to ${GMAIL_ACCOUNTS_MAX} Gmail accounts.`, 'accounts-full');
}

const SEND_FAILURES: Readonly<Record<GmailSendFailure, { code: ApiErrorCode; message: string }>> = {
  'gmail-unavailable': { code: 'E_UNAVAILABLE', message: 'Gmail is not available in this build.' },
  'not-connected': { code: 'E_CONFLICT', message: 'Gmail is not connected.' },
  'access-ended': { code: 'E_CONFLICT', message: 'Gmail access ended. Connect again to send.' },
  'read-only': { code: 'E_CONFLICT', message: 'Gmail lets Portato read only. Allow sending to send this draft.' },
  'already-sent': { code: 'E_CONFLICT', message: 'This draft was already sent.' },
  discarded: { code: 'E_CONFLICT', message: 'This draft was discarded.' },
  sending: { code: 'E_CONFLICT', message: 'This draft is being sent.' },
  discarding: { code: 'E_CONFLICT', message: 'This draft is being discarded.' },
  'delivery-unknown': {
    code: 'E_CONFLICT',
    message: 'Portato cannot tell whether Gmail sent this draft. Check in Gmail before you send it again.',
  },
  'bad-address': { code: 'E_BAD_REQUEST', message: 'One of the addresses is not an email address.' },
  refused: { code: 'E_UNAVAILABLE', message: 'Gmail did not accept the message.' },
  'rate-limited': { code: 'E_UNAVAILABLE', message: 'Gmail asked Portato to slow down. Try again in a minute.' },
  unreachable: { code: 'E_UNAVAILABLE', message: 'Gmail could not be reached.' },
  'keychain-unavailable': { code: 'E_UNAVAILABLE', message: `${secretStoreName()} cannot be reached.` },
  'drafts-full': {
    code: 'E_CONFLICT',
    message: `This conversation has ${DRAFTS_MAX} drafts, the most Portato keeps. Copy this draft into Gmail to send it.`,
  },
  'drafts-unreadable': {
    code: 'E_CONFLICT',
    message: 'Portato cannot read the sent-mail records of this conversation. Copy this draft into Gmail to send it.',
  },
};

/** A refused Send or Discard: its API code, its fixed sentence, and the failure as `reason`. */
export function sendError(reason: GmailSendFailure): ApiError {
  const { code, message } = SEND_FAILURES[reason];
  return new ApiError(code, message, reason);
}

/** A draft store failure as the route answers it: full and unreadable by their reason, else `otherwise`. */
function draftStoreError(error: unknown, otherwise: () => Error): Error {
  if (error instanceof DraftsFullError) return sendError('drafts-full');
  if (error instanceof DraftsUnreadableError) return sendError('drafts-unreadable');
  return otherwise();
}

function isSwitchedOn(entry: GmailAccountSettings, mode: ChatMode): boolean {
  if (mode === 'personal') return entry.useInPersonal;
  return mode === 'chat' ? entry.useInChat : entry.useInWork;
}

export class GmailService implements GmailSource {
  private readonly opts: GmailServiceOptions;
  private readonly now: () => number;
  private readonly drafts: GmailDraftStore;
  private readonly broker: GmailBroker;
  private settings: GmailSettings = defaultGmailSettings();
  /** By account id: the run's part of every account the settings hold (not of a pending cleanup). */
  private readonly live = new Map<string, AccountLive>();
  /** Replaced tokens: redaction needles until the Control Panel exits. */
  private readonly retired = new Set<string>();
  private signIn: ActiveSignIn | null = null;
  private lastSignIn: GmailSignInEnd | null = null;
  private keychainTimer: ReturnType<typeof setTimeout> | null = null;
  /**
   * By tool call id: the Send, Discard or Mark as not sent that holds the draft. The id is a UUID, so a draft has the
   * same one in a fork and no other draft has it.
   */
  private readonly drafting = new Map<string, DraftHold>();
  /** Sends of this run that ended: `GmailState.sendsEnded`. */
  private sendsEnded = 0;
  /** Send, Discard and Mark as not sent in flight: their draft records are written outside the lock. */
  private readonly routes = new Set<Promise<unknown>>();
  private chain: Promise<void> = Promise.resolve();
  private started: Promise<void> | null = null;
  /** The settings are read: before that nothing is known of the accounts. */
  private isRead = false;
  private closed = false;
  private closing: Promise<void> | null = null;
  /** Aborted at quit: every request to Google stops. */
  private readonly life = new AbortController();
  private hooks: GmailHooks = { servedChanged: () => {}, stateChanged: () => {} };

  constructor(options: GmailServiceOptions) {
    this.opts = options;
    this.now = options.now ?? Date.now;
    this.drafts = new GmailDraftStore(
      options.paths.drafts,
      () => this.hooks.forks?.() ?? { parents: new Map(), forking: [] },
    );
    this.broker = new GmailBroker({
      dir: options.paths.brokerDir,
      platform: options.platform,
      answer: async (session, request, signal) => withoutHidden(await this.answer(session, request, signal)),
      onMailRead: (key, mode) => this.hooks.mailRead?.(key, mode),
    });
  }

  attach(hooks: GmailHooks): void {
    this.hooks = hooks;
  }

  // ── what the hosts read (memory only, but `fresh`) ────────────────────────────────────────────────────────────

  /** The socket path or pipe `mlx_gmail` asks; '' until it is listening. */
  get endpoint(): string {
    return this.broker.endpoint ?? '';
  }

  /** A key for a session of `mode` that gets `mlx_gmail` now, or null (Gmail off for it, no endpoint). */
  issueKey(mode: ChatMode, use: KeyUse = 'session'): string | null {
    return this.serves(mode) ? this.broker.issue(mode, use) : null;
  }

  /** The session's `mlx_gmail` is gone (the session ended or loaded again, the agent exited). */
  revokeKey(key: string | null): void {
    this.broker.revoke(key);
  }

  asksBeforeWeb(): boolean {
    return this.settings.askBeforeWeb;
  }

  hasReadMail(key: string | null): boolean {
    return this.broker.hasReadMail(key);
  }

  clearMailRead(key: string | null): void {
    this.broker.clearMailRead(key);
  }

  /**
   * Always allow on a Chat web card: the setting turns off and is saved, connected or not (the first account added
   * sets it on again). Throws when it could not be saved; the setting then stays on.
   */
  async allowWebAlways(): Promise<GmailState> {
    await this.start();
    return this.exclusive(async () => {
      if (!this.settings.askBeforeWeb) return this.state();
      const next: GmailSettings = { ...this.settings, askBeforeWeb: false };
      try {
        await writeGmailSettings(this.opts.paths.settings, next);
      } catch {
        throw new ApiError('E_INTERNAL', 'The Gmail setting could not be saved.');
      }
      this.settings = next;
      this.hooks.stateChanged();
      return this.state();
    });
  }

  serves(mode: ChatMode): boolean {
    return this.accounts(mode).length > 0;
  }

  /** The accounts a session of `mode` reaches now: connected, a token in memory, can read, and on for the mode. */
  accounts(mode: ChatMode): string[] {
    if (this.closed) return [];
    return this.held()
      .filter((entry) => this.isOn(entry, mode))
      .map((entry) => entry.email);
  }

  /** Why {@link serves} says no. The answer counts only then. */
  gap(mode: ChatMode): SourceGap {
    if (!this.isRead) return 'unknown';
    if (this.opts.client === null) return 'no-access';
    const held = this.held();
    const on = held.filter((entry) => isSwitchedOn(entry, mode));
    if (on.length === 0) return held.some((entry) => !entry.ended) ? 'off' : 'no-access';
    const waits = on.some((entry) => !entry.ended && (this.live.get(entry.email)?.refreshToken ?? null) === null);
    return waits ? 'unknown' : 'no-access';
  }

  async fresh(): Promise<void> {
    await this.start().catch(() => {});
    if (!this.servesAny()) return;
    await this.broker.listen();
    if (this.dueAccounts(FRESH_MARGIN_MS).length === 0) return;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const budget = new Promise<void>((resolve) => {
      timer = setTimeout(resolve, FRESH_WAIT_MS);
    });
    const refresh = this.exclusive(async () => {
      for (const email of this.dueAccounts(FRESH_MARGIN_MS)) await this.refreshNow(email);
    }).catch(() => {});
    try {
      await Promise.race([refresh, budget]);
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }

  secretNeedles(): string[] {
    const needles = new Set([...this.retired, ...this.broker.liveKeys()]);
    for (const live of this.live.values()) {
      if (live.refreshToken !== null) needles.add(live.refreshToken);
      if (live.access !== null) needles.add(live.access.token);
    }
    if (this.opts.client !== null) needles.add(this.opts.client.secret);
    return [...needles];
  }

  state(): GmailState {
    const sign = this.signIn;
    const available = this.opts.client !== null;
    return {
      status: this.status(),
      accounts: available ? this.held().map((entry) => this.accountState(entry)) : [],
      askBeforeWeb: this.settings.askBeforeWeb,
      signIn:
        sign === null
          ? null
          : {
              purpose: sign.purpose,
              account: sign.account,
              authUrl: sign.url,
              startedAt: sign.startedAt,
              expiresAt: sign.expiresAt,
            },
      lastSignIn: this.lastSignIn === null ? null : { ...this.lastSignIn },
      cleanupPending: this.settings.accounts.some((entry) => entry.cleanup),
      sendsEnded: this.sendsEnded,
    };
  }

  // ── routes ────────────────────────────────────────────────────────────────────────────────────────────────────

  /** `GET /api/gmail`. While the Keychain is marked down for an account, it is read again first (bounded). */
  async read(): Promise<GmailState> {
    await this.start();
    if (this.keychainDown().length > 0) {
      await this.exclusive(async () => {
        for (const email of this.keychainDown()) await this.loadRefreshToken(email);
      });
    }
    return this.state();
  }

  /**
   * `POST /api/gmail/connect` (Add, or `account`: sign that account in again) and `POST /api/gmail/allow-send`
   * (`account`): opens a sign-in, or the one already open.
   */
  async connect(purpose: GmailSignInPurpose, account: string | null = null): Promise<GmailSignInReply> {
    await this.start();
    const client = this.opts.client;
    if (client === null) throw sendError('gmail-unavailable');
    return this.exclusive(async () => {
      if (purpose === 'allow-send') {
        const entry = account === null ? undefined : this.entry(account);
        if (entry === undefined || this.accountStatus(entry) !== 'connected') throw sendError('not-connected');
        if (grants(entry.scopes).canSend) throw ApiError.conflict('Gmail can send already.', 'send-allowed');
      } else if (account !== null) {
        if (this.entry(account) === undefined) throw sendError('not-connected');
      } else {
        if (this.held().length >= GMAIL_ACCOUNTS_MAX) throw accountsFullError();
        // An Add may come back with an account whose Disconnect is still pending: its revoke would end the new grant.
        if (!(await this.runCleanups())) {
          throw new ApiError(
            'E_UNAVAILABLE',
            'Portato could not finish disconnecting a Gmail account. Try again.',
            'cleanup-pending',
          );
        }
      }
      if (this.signIn?.purpose === purpose && this.signIn.account === account) return this.reply(this.signIn);
      // The store must take the token before Google is asked for one: with no store (Linux without a Secret
      // Service, a locked or missing default collection) the sign-in ends here, and the browser never opens.
      if ((await this.race(() => this.opts.secrets.probe())).kind !== 'value') {
        this.lastSignIn = { purpose, outcome: 'keychain', account, at: this.now() };
        this.hooks.stateChanged();
        throw sendError('keychain-unavailable');
      }
      if (this.signIn !== null) this.finish(this.signIn, 'cancelled', true);
      const pkce = newPkce();
      const holder: { sign: ActiveSignIn | null } = { sign: null };
      let loopback: Loopback;
      try {
        loopback = await startLoopback(pkce.state, (query) => this.onCallback(holder.sign, query));
      } catch {
        throw new ApiError('E_UNAVAILABLE', 'Portato could not start the sign-in.', 'sign-in-failed');
      }
      const startedAt = this.now();
      const signInMs = this.opts.signInMs ?? SIGN_IN_MS;
      const sign: ActiveSignIn = {
        purpose,
        account,
        url: authUrl({ clientId: client.id, redirectUri: loopback.redirectUri, pkce, purpose, loginHint: account }),
        pkce,
        loopback,
        startedAt,
        expiresAt: startedAt + signInMs,
        timer: null,
        abort: new AbortController(),
        committing: false,
      };
      sign.timer = setTimeout(() => {
        void this.exclusive(async () => this.finish(sign, 'timed-out', true)).catch(() => {});
      }, signInMs);
      sign.timer.unref?.();
      holder.sign = sign;
      this.signIn = sign;
      this.hooks.stateChanged();
      return this.reply(sign);
    });
  }

  /** `POST /api/gmail/connect/open`: the browser again, for the sign-in that is open. */
  async reopen(): Promise<GmailSignInReply> {
    await this.start();
    return this.exclusive(async () => {
      if (this.signIn === null) throw ApiError.conflict('No sign-in is open.', 'no-sign-in');
      return this.reply(this.signIn);
    });
  }

  /**
   * `POST /api/gmail/connect/cancel`: nothing changed. The sign-in ends now, not after the queue: its token exchange
   * or profile read is aborted, and the commit step finds it gone. Only once its Keychain and settings writes began
   * does a Cancel wait for them, and the reply then tells what they did.
   */
  async cancel(): Promise<GmailState> {
    await this.start();
    if (this.signIn !== null && !this.signIn.committing) this.finish(this.signIn, 'cancelled', true);
    return this.exclusive(async () => {
      if (this.signIn !== null && !this.signIn.committing) this.finish(this.signIn, 'cancelled', true);
      return this.state();
    });
  }

  /** `PUT /api/gmail/switches`: one account's switches, every account's (no `account`), and the web setting. */
  async setSwitches(input: GmailSwitchesInput): Promise<GmailState> {
    await this.start();
    return this.exclusive(async () => {
      if (this.held().length === 0) throw sendError('not-connected');
      let targetEmail: string | null = null;
      if (input.account !== undefined) {
        const entry = this.entry(input.account);
        if (entry === undefined) throw sendError('not-connected');
        targetEmail = entry.email;
      }
      const before = this.servedKeys();
      const next = this.snapshot();
      const targets =
        targetEmail === null
          ? next.accounts.filter((entry) => isAccount(entry) && !entry.ended)
          : next.accounts.filter((entry) => isAccount(entry) && !entry.ended && entry.email === targetEmail);
      for (const entry of targets) {
        if (input.useInChat !== undefined) entry.useInChat = input.useInChat;
        if (input.useInWork !== undefined) entry.useInWork = input.useInWork;
        if (input.useInPersonal !== undefined) entry.useInPersonal = input.useInPersonal;
      }
      if (input.askBeforeWeb !== undefined) next.askBeforeWeb = input.askBeforeWeb;
      try {
        await writeGmailSettings(this.opts.paths.settings, next);
      } catch {
        throw new ApiError('E_INTERNAL', 'The Gmail setting could not be saved.');
      }
      this.settings = next;
      if (input.askBeforeWeb !== undefined) this.hooks.stateChanged();
      for (const email of this.dueAccounts(FRESH_MARGIN_MS)) await this.refreshNow(email);
      for (const entry of this.held()) this.scheduleRefresh(entry.email, this.opts.refreshEveryMs ?? REFRESH_EVERY_MS);
      this.afterServed(before);
      this.hooks.stateChanged();
      return this.state();
    });
  }

  /**
   * `POST /api/gmail/disconnect`: the account turns off and that is saved first (as a pending cleanup), and its keys
   * stop reaching it; then Google is asked to end its grant and its Keychain item is deleted. What of that could not
   * finish stays pending (`cleanupPending`) and is tried again at start and on the next Disconnect or Add; the refresh
   * token stays in the Keychain until Google has ended the grant, and is never used again. Mail the conversations
   * show stays. Without `account` (Finish disconnecting), only the pending cleanups run: no account and no sign-in
   * is touched, and with none pending it changes nothing.
   */
  async disconnect(account: string | null): Promise<GmailState> {
    await this.start();
    return this.exclusive(async () => {
      const id = account === null ? null : accountId(account);
      if (account !== null && (id === null || !this.settings.accounts.some((a) => a.email === id))) {
        throw sendError('not-connected');
      }
      if (id !== null && this.signIn !== null) this.finish(this.signIn, 'cancelled', true);
      const entry = id === null ? undefined : this.entry(id);
      let token: string | null = null;
      if (entry !== undefined) {
        const before = this.servedKeys();
        token = this.live.get(entry.email)?.refreshToken ?? null;
        this.forget(entry.email);
        this.settings.accounts = this.settings.accounts.map((a) =>
          a.email === entry.email
            ? { ...a, cleanup: true, ended: false, useInChat: false, useInWork: false, useInPersonal: false }
            : a,
        );
        if (this.held().length === 0) this.settings.askBeforeWeb = true;
        await writeGmailSettings(this.opts.paths.settings, this.settings).catch(() => {});
        this.afterServed(before);
        this.hooks.stateChanged();
      }
      if (id !== null) await this.runCleanup(id, token);
      await this.runCleanups();
      this.hooks.stateChanged();
      return this.state();
    });
  }

  /**
   * `GET /api/gmail/conversations/:id/drafts`: of the conversation, the one it was forked from and their forks. A draft
   * a Send of this run holds reads `sending`. A records file that does not read is refused (`drafts-unreadable`), never
   * answered as no records.
   */
  async draftsOf(conversationId: string): Promise<GmailDraftsResponse> {
    const { drafts, line } = await this.records(conversationId);
    for (const [call, hold] of this.drafting) {
      if (hold.kind === 'send' && line.has(hold.conversationId)) drafts[call] = { state: 'sending', at: hold.at };
    }
    return { drafts };
  }

  /** `POST …/drafts/:call/discard`. */
  discard(conversationId: string, callId: string): Promise<GmailDraftReply> {
    return this.track(this.holding(conversationId, callId, 'discard', () => this.discardNow(conversationId, callId)));
  }

  /**
   * `POST …/drafts/:call/not-sent`: the person checked Gmail and says a draft of unknown delivery was not sent. Its
   * record goes, and the card is open to edit and send again. A draft with no record answers the same.
   */
  markNotSent(conversationId: string, callId: string): Promise<GmailDraftReopenReply> {
    return this.track(
      this.holding(conversationId, callId, 'reopen', async () => {
        const existing = await this.recordOf(conversationId, callId);
        if (existing?.state === 'sent') throw sendError('already-sent');
        if (existing?.state === 'discarded') throw sendError('discarded');
        if (existing !== null) {
          await this.drafts.delete(conversationId, callId).catch((error: unknown) => {
            throw draftStoreError(error, () => new ApiError('E_INTERNAL', 'The draft could not be opened again.'));
          });
        }
        return { gmail: this.state() };
      }),
    );
  }

  /**
   * `POST …/drafts/:call/send`, after the page's own Undo countdown: one `messages.send` from the draft's account, as
   * a reply when the draft names a thread that account can read. The result is recorded against the call, with the
   * account, for the conversation and every fork of its line.
   */
  send(conversationId: string, callId: string, input: GmailSendInput): Promise<GmailDraftReply> {
    return this.track(this.holding(conversationId, callId, 'send', () => this.sendNow(conversationId, callId, input)));
  }

  /**
   * Runs `work` while it alone holds the draft. The hold is taken before anything is awaited, so of a Send and a
   * Discard that race, one runs and the other is refused with the winner's reason, also from two forks.
   */
  private holding<T>(
    conversationId: string,
    callId: string,
    kind: DraftHold['kind'],
    work: () => Promise<T>,
  ): Promise<T> {
    if (this.closed) return Promise.reject(sendError('unreachable'));
    const held = this.drafting.get(callId);
    if (held !== undefined) {
      return Promise.reject(
        sendError(held.kind === 'send' ? 'sending' : held.kind === 'discard' ? 'discarding' : 'delivery-unknown'),
      );
    }
    const hold: DraftHold = { kind, at: this.now(), conversationId };
    this.drafting.set(callId, hold);
    const release = (): void => {
      if (this.drafting.get(callId) === hold) this.drafting.delete(callId);
      if (kind !== 'send') return;
      // A page that read this draft as `sending` reads the records again.
      this.sendsEnded += 1;
      this.hooks.stateChanged();
    };
    let running: Promise<T>;
    try {
      running = work();
    } catch (error) {
      release();
      return Promise.reject(error);
    }
    return running.finally(release);
  }

  /** The draft records of a conversation and its fork line; a file that does not read is `drafts-unreadable`. */
  private records(conversationId: string): ReturnType<GmailDraftStore['read']> {
    return this.drafts.read(conversationId).catch((error: unknown) => {
      throw draftStoreError(error, () => error as Error);
    });
  }

  /** The record of one draft, also where an earlier version lost the fork line of the conversation. */
  private async recordOf(conversationId: string, callId: string): Promise<GmailDraftRecord | null> {
    await this.records(conversationId);
    return this.drafts.find(callId).catch((error: unknown) => {
      throw draftStoreError(error, () => error as Error);
    });
  }

  private async discardNow(conversationId: string, callId: string): Promise<GmailDraftReply> {
    const existing = await this.recordOf(conversationId, callId);
    if (existing?.state === 'sent') throw sendError('already-sent');
    if (existing?.state === 'unknown') throw sendError('delivery-unknown');
    const draft = { state: 'discarded' as const, at: this.now() };
    await this.drafts.put(conversationId, callId, draft).catch((error: unknown) => {
      throw draftStoreError(error, () => new ApiError('E_INTERNAL', 'The draft could not be marked discarded.'));
    });
    return { draft, gmail: this.state() };
  }

  /**
   * Send, under the draft's hold. Before the request goes, an `unknown` record is saved (a failed save stops the
   * Send); only Gmail's own answer that it took the message makes it `sent`, and only its answer that it did not
   * opens the draft again. A lost answer, or a `sent` record that could not be saved, leaves it `unknown`: it is never
   * sent again until the person marks it as not sent.
   */
  private async sendNow(conversationId: string, callId: string, input: GmailSendInput): Promise<GmailDraftReply> {
    await this.start();
    const existing = await this.recordOf(conversationId, callId);
    if (existing?.state === 'sent') throw sendError('already-sent');
    if (existing?.state === 'discarded') throw sendError('discarded');
    if (existing?.state === 'unknown') throw sendError('delivery-unknown');
    const account = accountId(input.account);
    if (account === null) throw sendError('not-connected');
    this.assertCanSend(account);
    const to = parseMailboxes(input.to);
    const cc = parseMailboxes(input.cc ?? '');
    if (to === null || to.length === 0 || cc === null) throw sendError('bad-address');
    const token = await this.exclusive(() => this.accessNow(account));
    const threadId = input.threadId !== undefined && isGmailId(input.threadId) ? input.threadId : null;
    const canRead = grants(this.entry(account)?.scopes ?? []).canRead;
    const replyTo = threadId !== null && canRead ? await this.replyTo(token, threadId) : null;
    const raw = rawMessage({
      from: account,
      to,
      cc,
      subject: input.subject,
      body: input.body,
      replyTo: replyTo?.headers ?? null,
      date: new Date(this.now()),
    });
    const body = replyTo === null ? { raw } : { raw, threadId: replyTo.threadId };
    const fields = { account, to: input.to, cc: input.cc ?? '', subject: input.subject, body: input.body };
    if (this.closed) throw sendError('unreachable');
    await this.drafts
      .put(conversationId, callId, { state: 'unknown', ...fields, at: this.now() })
      .catch((error: unknown) => {
        throw draftStoreError(
          error,
          () => new ApiError('E_INTERNAL', 'The draft could not be saved, so it was not sent.'),
        );
      });
    const post = (bearer: string): Promise<GoogleReply> =>
      this.gmailCall(bearer, 'POST', '/gmail/v1/users/me/messages/send', [], body);
    let reply = await post(token);
    if (reply.kind === 'response' && reply.status === 401) {
      let again: string;
      try {
        again = await this.exclusive(async () => {
          const live = this.live.get(account);
          if (live !== undefined) this.setAccess(live, null, 0);
          return this.accessNow(account);
        });
      } catch (error) {
        await this.reopenRefused(conversationId, callId);
        throw error;
      }
      reply = await post(again);
    }
    const verdict = sendVerdict(reply);
    if (verdict.kind === 'refused') {
      await this.reopenRefused(conversationId, callId);
      throw sendError(verdict.reason);
    }
    if (verdict.kind === 'unknown') throw sendError('delivery-unknown');
    const draft: GmailDraftRecord = {
      state: 'sent',
      messageId: verdict.messageId,
      threadId: verdict.threadId,
      ...fields,
      at: this.now(),
    };
    // Tried twice; when both fail, the saved `unknown` record keeps the draft from being sent again.
    const save = (): Promise<void> => this.drafts.put(conversationId, callId, draft);
    await save()
      .catch(save)
      .catch(() => {});
    return { draft, gmail: this.state() };
  }

  /** Gmail said it did not take the message: the draft opens again. When that cannot be saved, it stays unknown. */
  private async reopenRefused(conversationId: string, callId: string): Promise<void> {
    await this.drafts.delete(conversationId, callId).catch(() => {
      throw sendError('delivery-unknown');
    });
  }

  /**
   * The app quits. First the endpoint closes and no session is handed a key again; then every request to Google is
   * aborted (a refresh, a token exchange, a revoke, a Send), so the queue ends at once, not after Google's 20 s; then
   * the queued steps, the routes and the draft writes end. Nothing of Gmail writes after this resolves.
   */
  close(): Promise<void> {
    this.closing ??= this.closeNow();
    return this.closing;
  }

  private async closeNow(): Promise<void> {
    this.closed = true;
    this.clearTimers();
    await this.broker.close();
    this.life.abort();
    if (this.signIn !== null && !this.signIn.committing) this.finish(this.signIn, 'cancelled', true);
    for (let chain = this.chain; ; chain = this.chain) {
      await chain;
      if (this.chain === chain) break;
    }
    this.clearTimers();
    await Promise.allSettled(this.routes);
    await this.drafts.settled();
  }

  /** A conversation is about to be deleted. Rejects when its forks would lose the draft records they share with it. */
  leaveConversation(conversationId: string): Promise<void> {
    return this.drafts.leave(conversationId);
  }

  /** A conversation was deleted: its draft records go too, unless a fork of its line still has the drafts. */
  forgetConversation(conversationId: string): Promise<void> {
    return this.drafts.remove(conversationId).catch(() => {});
  }

  /**
   * First use: settings, then each connected account's refresh token from the Keychain and a fresh access token. A
   * settings file of the single-account build ends that build's sign-in first (best effort) and starts empty.
   */
  start(): Promise<void> {
    this.started ??= this.exclusive(async () => {
      const read = await readGmailSettings(this.opts.paths.settings);
      this.settings = read.settings;
      if (read.legacy) await this.resetLegacy();
      for (const entry of this.held()) this.live.set(entry.email, newLive());
      this.isRead = true;
      if (this.settings.accounts.some((entry) => entry.cleanup)) {
        void this.exclusive(() => this.runCleanups()).catch(() => {});
      }
      if (this.opts.client === null) return;
      for (const entry of this.held()) if (!entry.ended) await this.loadRefreshToken(entry.email);
    });
    return this.started;
  }

  // ── internals ─────────────────────────────────────────────────────────────────────────────────────────────────

  /**
   * Under the lock: the single-account build's sign-in is asked to end at Google and its Keychain item is deleted, each
   * once and best effort, and the file starts over empty. Nothing of it is kept or tried again.
   */
  private async resetLegacy(): Promise<void> {
    const read = await this.race(() => this.opts.secrets.get(GMAIL_LEGACY_ACCOUNT));
    if (read.kind === 'value' && read.value !== null) {
      const token = read.value;
      this.retired.add(token);
      await revokeToken(token, this.oauthDeps()).catch(() => false);
    }
    await this.race(() => this.opts.secrets.delete(GMAIL_LEGACY_ACCOUNT));
    this.settings = defaultGmailSettings();
    await writeGmailSettings(this.opts.paths.settings, this.settings).catch(() => {});
  }

  /** Every entry that is an account (not only a pending cleanup), in add order. */
  private held(): GmailAccountSettings[] {
    return this.settings.accounts.filter(isAccount);
  }

  private entry(email: string): GmailAccountSettings | undefined {
    const id = accountId(email);
    return id === null ? undefined : this.held().find((entry) => entry.email === id);
  }

  private accountStatus(entry: GmailAccountSettings): GmailAccountStatus {
    if (entry.ended) return 'access-ended';
    const live = this.live.get(entry.email);
    return live !== undefined && live.keychain === 'down' && live.refreshToken === null
      ? 'keychain-error'
      : 'connected';
  }

  private accountState(entry: GmailAccountSettings): GmailAccount {
    const status = this.accountStatus(entry);
    const g = grants(entry.scopes);
    const held = status !== 'access-ended';
    return {
      email: entry.email,
      status,
      canRead: held && g.canRead,
      canSend: held && g.canSend,
      checkedAt: held ? entry.checkedAt : null,
      useInChat: held && entry.useInChat,
      useInWork: held && entry.useInWork,
      useInPersonal: held && entry.useInPersonal,
      addedAt: entry.addedAt,
    };
  }

  private isOn(entry: GmailAccountSettings, mode: ChatMode): boolean {
    if (this.opts.client === null || this.accountStatus(entry) !== 'connected') return false;
    if ((this.live.get(entry.email)?.refreshToken ?? null) === null || !grants(entry.scopes).canRead) return false;
    return isSwitchedOn(entry, mode);
  }

  private status(): GmailStatus {
    if (this.opts.client === null) return 'unavailable';
    const statuses = this.held().map((entry) => this.accountStatus(entry));
    if (statuses.includes('connected')) return 'connected';
    if (this.signIn?.purpose === 'connect') return 'connecting';
    if (statuses.includes('keychain-error')) return 'keychain-error';
    if (statuses.includes('access-ended')) return 'access-ended';
    return 'not-connected';
  }

  private servesAny(): boolean {
    return CHAT_MODES.some((mode) => this.serves(mode));
  }

  /** Which accounts each mode reaches, in the order of {@link CHAT_MODES}. */
  private servedKeys(): string[] {
    return CHAT_MODES.map((mode) => this.accounts(mode).join(','));
  }

  /** The keys follow at once, then the agent hosts of the modes with another list restart when idle. */
  private afterServed(before: readonly string[]): void {
    this.syncKeys();
    const now = this.servedKeys();
    const moved = CHAT_MODES.filter((_mode, i) => now[i] !== before[i]);
    if (moved.length > 0) this.hooks.servedChanged(moved);
  }

  /** The accounts on for a mode whose access token has `margin` or less left. */
  private dueAccounts(margin: number): string[] {
    const on = new Set(CHAT_MODES.flatMap((mode) => this.accounts(mode)));
    return [...on].filter((email) => this.accessLeft(email) <= margin);
  }

  private keychainDown(): string[] {
    return this.held()
      .filter((entry) => !entry.ended && this.live.get(entry.email)?.keychain === 'down')
      .map((entry) => entry.email);
  }

  private accessLeft(email: string): number {
    const access = this.live.get(email)?.access ?? null;
    return access === null ? 0 : access.expiresAt - this.now();
  }

  /** A deep copy of the settings, to put back when a write fails. */
  private snapshot(): GmailSettings {
    return {
      ...this.settings,
      accounts: this.settings.accounts.map((a) => ({ ...a, scopes: [...a.scopes] })),
    };
  }

  private reply(sign: ActiveSignIn): GmailSignInReply {
    let opened = false;
    if (this.opts.openBrowser !== undefined) {
      try {
        this.opts.openBrowser(sign.url);
        opened = true;
      } catch {
        opened = false;
      }
    }
    return { authUrl: sign.url, opened, gmail: this.state() };
  }

  private oauthDeps(signal: AbortSignal = this.life.signal): OAuthDeps {
    return { fetch: this.fetchFn(), oauthBase: this.opts.oauthBase, now: this.now, signal };
  }

  private fetchFn(): typeof fetch {
    return this.opts.fetch ?? ((input, init) => fetch(input, init));
  }

  /** Ends a sign-in with its outcome. `close`: the listener is dropped (a cancel, a timeout); else it ends itself. */
  private finish(
    sign: ActiveSignIn,
    outcome: GmailSignInOutcome,
    close: boolean,
    account: string | null = sign.account,
  ): void {
    if (this.signIn !== sign) return;
    this.signIn = null;
    if (sign.timer !== null) clearTimeout(sign.timer);
    sign.abort.abort();
    if (close) sign.loopback.close();
    this.lastSignIn = { purpose: sign.purpose, outcome, account, at: this.now() };
    this.hooks.stateChanged();
  }

  private onCallback(
    sign: ActiveSignIn | null,
    query: Exclude<CallbackQuery, { kind: 'other' }>,
  ): Promise<CallbackAnswer> {
    return this.exclusive(async (): Promise<CallbackAnswer> => {
      if (sign === null || this.signIn !== sign) return 'failed';
      if (sign.timer !== null) clearTimeout(sign.timer);
      const ended =
        query.kind === 'error'
          ? { outcome: query.outcome, account: sign.account }
          : await this.complete(sign, query.code);
      this.finish(sign, ended.outcome, false, ended.account);
      if (ended.outcome !== 'connected' && ended.outcome !== 'send-allowed') return 'failed';
      try {
        this.opts.focusApp?.();
      } catch {
        // MAIN is gone; the page shows the state when it comes back.
      }
      return ended.outcome;
    });
  }

  /**
   * A grant this sign-in got and does not keep is asked to end at Google, in the background. Revoking ends the whole
   * grant of this client and Google account, so a grant of an account Portato holds is never revoked: when the
   * account is not known yet, its profile is read first, and a grant whose account cannot be told is left alone
   * while any account is held.
   */
  private dropGrant(grant: TokenGrant, email: string | null): void {
    const token = grant.refreshToken ?? grant.accessToken;
    void (async () => {
      let who = email;
      if (who === null && this.held().length > 0) {
        const answered = await this.profile(grant.accessToken, this.life.signal);
        who = answered === null ? null : accountId(answered.email);
        if (who === null) return;
      }
      if (who !== null && this.entry(who) !== undefined) return;
      await revokeToken(token, this.oauthDeps());
    })().catch(() => {});
  }

  /**
   * The code for tokens, the account, the Keychain, the settings. Anything that fails changes nothing that was. The
   * granted scopes are the ones Google's answer names, never the ones asked for. Allow sending and a sign-in again
   * keep the new grant only when its profile is the account they were for; an Add of an account Portato holds
   * replaces that account's tokens and scopes. A sign-in that a Cancel, a timeout or quit ended while Google answered
   * writes nothing.
   */
  private async complete(
    sign: ActiveSignIn,
    code: string,
  ): Promise<{ outcome: GmailSignInOutcome; account: string | null }> {
    const target = sign.account;
    const end = (outcome: GmailSignInOutcome, account: string | null = target) => ({ outcome, account });
    const client = this.opts.client;
    if (client === null) return end('failed');
    const live = (): boolean => this.signIn === sign && !this.closed;
    const signal = AbortSignal.any([sign.abort.signal, this.life.signal]);
    const result = await exchangeCode(
      { client, code, verifier: sign.pkce.verifier, redirectUri: sign.loopback.redirectUri },
      this.oauthDeps(signal),
    );
    const connect = sign.purpose === 'connect';
    if (result.kind !== 'ok') return end(live() ? 'failed' : 'cancelled');
    const grant = result.grant;
    if (!live()) {
      this.dropGrant(grant, null);
      return end('cancelled');
    }
    if (grant.scopes === null) {
      this.dropGrant(grant, null);
      return end('failed');
    }
    const scopes = grant.scopes;
    const g = grants(scopes);
    if (connect && !g.canRead) {
      this.dropGrant(grant, null);
      return end('refused');
    }
    if (!connect && (!g.canSend || !g.canRead)) return end('refused');
    if (grant.refreshToken === null) return end('failed');
    const answered = await this.profile(grant.accessToken, signal);
    if (!live()) {
      this.dropGrant(grant, null);
      return end('cancelled');
    }
    const email = answered === null ? null : accountId(answered.email);
    if (email === null) {
      this.dropGrant(grant, null);
      return end('failed');
    }
    if (target !== null && email !== target) {
      this.dropGrant(grant, email);
      return end('wrong-account');
    }
    const existing = this.entry(email);
    if (existing === undefined && this.held().length >= GMAIL_ACCOUNTS_MAX) {
      this.dropGrant(grant, email);
      return end('failed', email);
    }
    // From here only local writes: a Cancel waits for them.
    sign.committing = true;
    const before = this.servedKeys();
    const item = gmailKeychainAccount(email);
    const newToken = grant.refreshToken;
    const write = await this.race(() => this.opts.secrets.set(item, newToken));
    if (write.kind !== 'value') {
      const known = this.live.get(email);
      if (known !== undefined) known.keychain = 'down';
      if (existing === undefined) this.dropGrant(grant, email);
      return end('keychain', email);
    }
    const previous = this.snapshot();
    const now = this.now();
    if (existing === undefined) {
      if (this.held().length === 0) this.settings.askBeforeWeb = true;
      this.settings.accounts.push({
        email,
        scopes,
        checkedAt: now,
        useInChat: true,
        useInWork: true,
        useInPersonal: true,
        ended: false,
        cleanup: false,
        addedAt: now,
      });
    } else {
      const wasEnded = existing.ended;
      existing.scopes = scopes;
      existing.checkedAt = now;
      existing.ended = false;
      if (wasEnded) {
        existing.useInChat = true;
        existing.useInWork = true;
      }
    }
    try {
      await writeGmailSettings(this.opts.paths.settings, this.settings);
    } catch {
      this.settings = previous;
      const old = this.live.get(email)?.refreshToken ?? null;
      if (existing === undefined) {
        await this.race(() => this.opts.secrets.delete(item));
        this.dropGrant(grant, email);
      } else if (old !== null) {
        await this.race(() => this.opts.secrets.set(item, old));
      }
      return end('failed', email);
    }
    const account = this.live.get(email) ?? newLive();
    this.live.set(email, account);
    account.keychain = 'ok';
    this.setRefresh(account, newToken);
    this.setAccess(account, grant.accessToken, grant.expiresAt);
    this.scheduleRefresh(email, this.opts.refreshEveryMs ?? REFRESH_EVERY_MS);
    this.afterServed(before);
    return end(connect ? 'connected' : 'send-allowed', email);
  }

  /**
   * Under the lock: the cleanup a Disconnect left for one address. Google is asked to end the grant of `known` or of
   * the token the Keychain still holds, then the item is deleted, then the settings drop the entry. True when nothing
   * is pending for it.
   */
  private async runCleanup(email: string, known: string | null): Promise<boolean> {
    const pending = this.settings.accounts.find((a) => a.email === email && a.cleanup);
    if (pending === undefined) return true;
    if (this.closed) return false;
    const item = gmailKeychainAccount(email);
    let token = known;
    if (token === null) {
      const read = await this.race(() => this.opts.secrets.get(item));
      if (read.kind !== 'value') return false;
      token = read.value;
    }
    if (token !== null) {
      if (!(await revokeToken(token, this.oauthDeps()).catch(() => false))) return false;
      if ((await this.race(() => this.opts.secrets.delete(item))).kind !== 'value') return false;
    }
    const next: GmailSettings = {
      ...this.settings,
      accounts: this.settings.accounts.filter((a) => a !== pending),
    };
    try {
      await writeGmailSettings(this.opts.paths.settings, next);
    } catch {
      return false;
    }
    this.settings = next;
    this.hooks.stateChanged();
    return true;
  }

  /** Under the lock: every pending cleanup. True when none is left. */
  private async runCleanups(): Promise<boolean> {
    let done = true;
    for (const entry of this.settings.accounts.filter((a) => a.cleanup)) {
      if (!(await this.runCleanup(entry.email, null))) done = false;
    }
    return done;
  }

  /** The account's address (null when Gmail refused it: no read scope), or null when Gmail did not answer. */
  private async profile(token: string, signal: AbortSignal): Promise<{ email: string | null } | null> {
    const reply = await this.gmailCall(token, 'GET', '/gmail/v1/users/me/profile', [], undefined, signal);
    if (reply.kind !== 'response') return null;
    if (reply.status === 403) return { email: null };
    if (reply.status !== 200) return null;
    const email = record(reply.json)?.emailAddress;
    return { email: typeof email === 'string' ? email : null };
  }

  /** Under the lock: the Keychain read of one connected account. */
  private async loadRefreshToken(email: string): Promise<void> {
    const account = this.live.get(email);
    if (account === undefined || this.entry(email) === undefined) return;
    const before = this.servedKeys();
    const read = await this.race(() => this.opts.secrets.get(gmailKeychainAccount(email)));
    if (read.kind !== 'value') {
      account.keychain = 'down';
      this.scheduleKeychainRetry();
      this.hooks.stateChanged();
      return;
    }
    account.keychain = 'ok';
    if (read.value === null) {
      await this.endAccess(email, false);
      return;
    }
    this.setRefresh(account, read.value);
    this.afterServed(before);
    this.hooks.stateChanged();
    this.scheduleRefresh(email, 0);
  }

  /** Under the lock: a new access token for one account, or the end of its access. */
  private async refreshNow(email: string): Promise<'ok' | 'ended' | 'failed'> {
    const client = this.opts.client;
    const account = this.live.get(email);
    const entry = this.entry(email);
    const refresh = account?.refreshToken ?? null;
    if (this.closed || client === null || account === undefined || entry === undefined || entry.ended) return 'failed';
    if (refresh === null) return 'failed';
    const result = await refreshAccess(client, refresh, this.oauthDeps());
    if (this.entry(email) !== entry || account.refreshToken !== refresh) return 'failed';
    if (result.kind === 'invalid-grant') {
      await this.endAccess(email, true);
      return 'ended';
    }
    if (result.kind === 'failed') {
      this.scheduleRefresh(email, this.opts.retryMs ?? RETRY_MS);
      return 'failed';
    }
    const before = this.servedKeys();
    this.setAccess(account, result.grant.accessToken, result.grant.expiresAt);
    if (result.grant.scopes !== null) entry.scopes = result.grant.scopes;
    entry.checkedAt = this.now();
    await writeGmailSettings(this.opts.paths.settings, this.settings).catch(() => {});
    this.scheduleRefresh(email, this.opts.refreshEveryMs ?? REFRESH_EVERY_MS);
    this.afterServed(before);
    this.hooks.stateChanged();
    return 'ok';
  }

  /** Under the lock: a token of `email` for Send, refreshed when less than two minutes are left. */
  private async accessNow(email: string): Promise<string> {
    this.assertCanSend(email);
    const account = this.live.get(email);
    if (account === undefined) throw sendError('not-connected');
    if (account.access === null || this.accessLeft(email) < 2 * 60_000) {
      const result = await this.refreshNow(email);
      if (result === 'ended') throw sendError('access-ended');
      if (result === 'failed' || account.access === null) throw sendError('unreachable');
    }
    return account.access.token;
  }

  private assertCanSend(email: string): void {
    if (this.opts.client === null) throw sendError('gmail-unavailable');
    const entry = this.entry(email);
    if (entry === undefined) throw sendError('not-connected');
    const status = this.accountStatus(entry);
    if (status === 'access-ended') throw sendError('access-ended');
    if (status === 'keychain-error') throw sendError('keychain-unavailable');
    const account = this.live.get(email);
    if (account === undefined || account.refreshToken === null) {
      throw sendError(account?.keychain === 'unknown' ? 'keychain-unavailable' : 'not-connected');
    }
    if (!grants(entry.scopes).canSend) throw sendError('read-only');
  }

  /**
   * The thread's last message headers for a reply (null headers when it has no usable `Message-ID`); null when the
   * thread is not there, and the mail goes out as a new one.
   */
  private async replyTo(
    token: string,
    threadId: string,
  ): Promise<{ threadId: string; headers: ReplyTo | null } | null> {
    const reply = await this.gmailCall(token, 'GET', `/gmail/v1/users/me/threads/${threadId}`, [
      ['format', 'metadata'],
      ['metadataHeaders', 'Message-ID'],
      ['metadataHeaders', 'References'],
    ]);
    if (reply.kind !== 'response') throw sendError('unreachable');
    if (reply.status === 404 || reply.status === 400) return null;
    if (reply.status === 429) throw sendError('rate-limited');
    if (reply.status !== 200) throw sendError('refused');
    const last = record(list(record(reply.json)?.messages).at(-1));
    const payload = record(last?.payload);
    const messageId = header(payload, 'Message-ID').trim();
    if (!isMessageId(messageId)) return { threadId, headers: null };
    return { threadId, headers: { messageId, references: header(payload, 'References') } };
  }

  private gmailCall(
    token: string,
    method: 'GET' | 'POST',
    path: string,
    query: ReadonlyArray<readonly [string, string]>,
    body?: unknown,
    signal: AbortSignal = this.life.signal,
  ): Promise<GoogleReply> {
    return googleRequest({
      fetch: this.fetchFn(),
      baseUrl: this.opts.gmailBase ?? GMAIL_ORIGIN,
      method,
      path,
      query,
      token,
      signal,
      ...(body === undefined ? {} : { body: { json: body } }),
    });
  }

  /**
   * Under the lock: Google ended one account's grant. That account turns off and stays listed as ended until it is
   * signed in again or disconnected; `dropKeychain` deletes its Keychain item. When no account is connected after it,
   * "Ask before web search" is on again.
   */
  private async endAccess(email: string, dropKeychain: boolean): Promise<void> {
    if (dropKeychain) await this.race(() => this.opts.secrets.delete(gmailKeychainAccount(email)));
    const entry = this.entry(email);
    if (entry === undefined) return;
    const before = this.servedKeys();
    this.forget(email);
    this.live.set(email, newLive());
    entry.ended = true;
    entry.useInChat = false;
    entry.useInWork = false;
    if (!this.held().some((a) => this.accountStatus(a) === 'connected')) this.settings.askBeforeWeb = true;
    await writeGmailSettings(this.opts.paths.settings, this.settings).catch(() => {});
    this.afterServed(before);
    this.hooks.stateChanged();
  }

  /** One account's tokens forgotten (kept as needles) and its timer stopped. */
  private forget(email: string): void {
    const account = this.live.get(email);
    if (account === undefined) return;
    if (account.refreshTimer !== null) clearTimeout(account.refreshTimer);
    account.refreshTimer = null;
    this.setRefresh(account, null);
    this.setAccess(account, null, 0);
    this.live.delete(email);
  }

  private setRefresh(account: AccountLive, token: string | null): void {
    if (account.refreshToken !== null && account.refreshToken !== token) this.retired.add(account.refreshToken);
    account.refreshToken = token;
  }

  private setAccess(account: AccountLive, token: string | null, expiresAt: number): void {
    if (account.access !== null && account.access.token !== token) this.retired.add(account.access.token);
    account.access = token === null ? null : { token, expiresAt };
  }

  /** The keys of a mode no account is on for any more are revoked: its sessions' `mlx_gmail` reads nothing more. */
  private syncKeys(): void {
    this.broker.revokeWhere((mode) => !this.serves(mode));
  }

  /**
   * One call of a live key. The accounts are the ones on for the session's mode now, never the ones its prompt
   * listed: an account turned off, ended or disconnected is not reached, also when the model names it, and every
   * answer that has to pick one lists the accounts that are on. `signal` ends its Google calls.
   */
  private async answer(session: BrokerSession, request: BrokerRequest, signal: AbortSignal): Promise<string> {
    await this.start().catch(() => {});
    const on = this.accounts(session.mode);
    if (on.length === 0) return formatErrorText('needs-token');
    const several = on.length > 1;
    if (request.tool === 'gmail_draft') {
      // A background run only reads, whatever its tool list says.
      return session.use === 'run' ? formatErrorText('bad-request') : this.draftAccount(session, request, on);
    }
    const deps = { fetch: this.fetchFn(), baseUrl: this.opts.gmailBase ?? GMAIL_ORIGIN };
    const callSignal = AbortSignal.any([signal, this.life.signal]);
    if (request.tool === 'gmail_read') {
      const account = request.account ?? (several ? null : on[0]!);
      if (account === null) return formatErrorText('needs-account', on);
      if (!on.includes(account)) return formatErrorText('unknown-account', on);
      const token = await this.readToken(account);
      if (typeof token !== 'string') return formatErrorText(token.error);
      const text = await readThreadText(token, request.threadId, several ? account : null, {
        ...deps,
        signal: callSignal,
      });
      if (!this.accounts(session.mode).includes(account)) return formatErrorText('needs-token');
      if (text.startsWith('GMAIL_THREAD ')) {
        session.remember(request.threadId, account);
        session.markMailRead();
      }
      return text;
    }
    if (request.account !== null && !on.includes(request.account)) return formatErrorText('unknown-account', on);
    const targets = request.account === null ? on : [request.account];
    const each = Math.ceil(request.max / targets.length);
    const answers = await Promise.all(
      targets.map(async (account): Promise<{ account: string; hits: SearchHit[] | { error: GmailErrorCode } }> => {
        const token = await this.readToken(account);
        if (typeof token !== 'string') return { account, hits: token };
        return { account, hits: await searchAccount(token, request.query, each, { ...deps, signal: callSignal }) };
      }),
    );
    const still = this.accounts(session.mode);
    const found: Array<{ account: string; hit: SearchHit }> = [];
    const unsearched: Array<{ account: string; code: GmailErrorCode }> = [];
    for (const answer of answers) {
      if (!still.includes(answer.account)) unsearched.push({ account: answer.account, code: 'needs-token' });
      else if (Array.isArray(answer.hits)) for (const hit of answer.hits) found.push({ account: answer.account, hit });
      else unsearched.push({ account: answer.account, code: answer.hits.error });
    }
    if (unsearched.length === answers.length) return formatErrorText(unsearched[0]!.code);
    // Newest first across accounts, by the full time; an unknown time last.
    if (targets.length > 1) {
      found.sort((a, b) => {
        if (a.hit.at === b.hit.at) return 0;
        if (a.hit.at === null) return 1;
        if (b.hit.at === null) return -1;
        return b.hit.at - a.hit.at;
      });
    }
    const kept = found.slice(0, request.max);
    for (const { account, hit } of kept) session.remember(hit.threadId, account);
    session.markMailRead();
    return searchText(
      request.query,
      kept.map(({ account, hit: { at: _at, ...hit } }) => ({ ...hit, account: several ? account : null })),
      several ? on : [],
      several ? unsearched : [],
    );
  }

  /**
   * The account a draft goes out from. A reply: the account its thread was found in by this session (a `from` that
   * names another is refused), else `from`, else the only account on; with several and none known, the model must
   * name one. A new email: `from`, else the only account on, else none: the card asks the user.
   */
  private draftAccount(
    session: BrokerSession,
    request: Extract<BrokerRequest, { tool: 'gmail_draft' }>,
    on: readonly string[],
  ): string {
    const from = request.from;
    if (from !== null && !on.includes(from)) return formatErrorText('unknown-account', on);
    if (request.threadId !== null) {
      const known = session.threadAccount(request.threadId);
      if (known !== null) {
        if (from !== null && from !== known) return formatErrorText('other-account', [known]);
        if (!on.includes(known)) return formatErrorText('unknown-account', on);
        return formatDraftText(known);
      }
    }
    if (from !== null) return formatDraftText(from);
    if (on.length === 1) return formatDraftText(on[0]!);
    return request.threadId === null ? formatDraftText(null) : formatErrorText('needs-account', on);
  }

  /** A read token of `email`, refreshed first when less than two minutes are left, or the tool's error code. */
  private async readToken(email: string): Promise<string | { error: GmailErrorCode }> {
    const due = (): boolean =>
      (this.live.get(email)?.access ?? null) === null || this.accessLeft(email) < READ_MARGIN_MS;
    if (due()) {
      const result = await this.exclusive(async () => (due() ? this.refreshNow(email) : 'ok')).catch(
        () => 'failed' as const,
      );
      if (result === 'ended') return { error: 'needs-token' };
      if (result === 'failed') return { error: 'offline' };
    }
    return this.live.get(email)?.access?.token ?? { error: 'needs-token' };
  }

  /** The next refresh of one account, while it is on for a mode. */
  private scheduleRefresh(email: string, ms: number): void {
    const account = this.live.get(email);
    if (account === undefined) return;
    if (account.refreshTimer !== null) clearTimeout(account.refreshTimer);
    account.refreshTimer = null;
    const isServed = (): boolean => CHAT_MODES.some((mode) => this.accounts(mode).includes(email));
    if (this.closed || !isServed()) return;
    account.refreshTimer = setTimeout(() => {
      account.refreshTimer = null;
      void this.exclusive(async () => {
        if (this.live.get(email) !== account || !isServed()) return;
        // A token another path just got is kept until it nears its end.
        const left = this.accessLeft(email) - FRESH_MARGIN_MS;
        if (left > 60_000) this.scheduleRefresh(email, left);
        else await this.refreshNow(email);
      }).catch(() => {});
    }, ms);
    account.refreshTimer.unref?.();
  }

  private scheduleKeychainRetry(): void {
    if (this.keychainTimer !== null || this.closed) return;
    this.keychainTimer = setTimeout(() => {
      this.keychainTimer = null;
      void this.exclusive(async () => {
        for (const email of this.keychainDown()) {
          if (this.live.get(email)?.refreshToken === null) await this.loadRefreshToken(email);
        }
      }).catch(() => {});
    }, this.opts.retryMs ?? RETRY_MS);
    this.keychainTimer.unref?.();
  }

  private clearTimers(): void {
    for (const account of this.live.values()) {
      if (account.refreshTimer !== null) clearTimeout(account.refreshTimer);
      account.refreshTimer = null;
    }
    if (this.keychainTimer !== null) clearTimeout(this.keychainTimer);
    this.keychainTimer = null;
  }

  private race<T>(call: () => Promise<T>): Promise<Raced<T>> {
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve({ kind: 'timeout' }), this.opts.keychainCallMs ?? KEYCHAIN_CALL_MS);
      let pending: Promise<T>;
      try {
        pending = call();
      } catch {
        clearTimeout(timer);
        resolve({ kind: 'error' });
        return;
      }
      pending.then(
        (value) => {
          clearTimeout(timer);
          resolve({ kind: 'value', value });
        },
        () => {
          clearTimeout(timer);
          resolve({ kind: 'error' });
        },
      );
    });
  }

  private track<T>(work: Promise<T>): Promise<T> {
    this.routes.add(work);
    const done = (): void => {
      this.routes.delete(work);
    };
    work.then(done, done);
    return work;
  }

  private exclusive<T>(run: () => Promise<T>): Promise<T> {
    const next = this.chain.then(run, run);
    this.chain = next.then(
      () => {},
      () => {},
    );
    return next;
  }
}

function newLive(): AccountLive {
  return { refreshToken: null, access: null, keychain: 'unknown', refreshTimer: null };
}

/** Gmail's statuses that mean it did not take the message; any other answer, or none, may hide a sent one. */
const REFUSED_SENDS: ReadonlyMap<number, GmailSendFailure> = new Map([
  [400, 'refused'],
  [401, 'access-ended'],
  [403, 'read-only'],
  [404, 'refused'],
  [413, 'refused'],
  [429, 'rate-limited'],
]);

export function sendVerdict(reply: GoogleReply): SendVerdict {
  if (reply.kind !== 'response') return { kind: 'unknown' };
  const refused = REFUSED_SENDS.get(reply.status);
  if (refused !== undefined) return { kind: 'refused', reason: refused };
  if (reply.status < 200 || reply.status > 299) return { kind: 'unknown' };
  const json = record(reply.json);
  const id = text(json?.id);
  const thread = text(json?.threadId);
  if (!isGmailId(id)) return { kind: 'unknown' };
  return { kind: 'sent', messageId: id, threadId: isGmailId(thread) ? thread : id };
}
