/**
 * Gmail in Portato: the sign-in, the tokens, the two switches, Send and Disconnect. Mail and tokens go only between
 * this computer and Google. The refresh token lives only in the OS secret store, called the Keychain here on every
 * platform (`secrets.ts`), and in memory; the one-hour access token only in memory. `mlx_gmail` holds no token: it
 * asks this process for a search or a read over a local socket with its session's key (`broker.ts`), and this process
 * makes the Google call. The model never sends: Send is a route the user's button calls. Changes run one at a time; every Google and Keychain failure ends in a state, never in a throw
 * out of a timer. Every request to Google ends at once when the app quits.
 */

import { ApiError, type ApiErrorCode } from '../../api/errors.js';
import type { BrokerRequest } from '../gmail/broker-wire.js';
import { GMAIL_ORIGIN, googleRequest, list, record, text, type GoogleReply } from '../gmail/http.js';
import { header } from '../gmail/message.js';
import { isGmailId } from '../gmail/result-text.js';
import { formatErrorText } from '../gmail/result-text.js';
import type { ChatMode } from '../types.js';
import { GmailBroker } from './broker.js';
import { DRAFTS_MAX, DraftsFullError, DraftsUnreadableError, GmailDraftStore } from './drafts.js';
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
} from './oauth.js';
import { readMail } from './reader.js';
import { secretStoreName, type GmailSecretStore } from './secrets.js';
import {
  defaultGmailSettings,
  isEmailText,
  readGmailSettings,
  writeGmailSettings,
  type GmailSettings,
} from './settings.js';
import type { GmailSource } from './source.js';
import type {
  GmailDraftRecord,
  GmailDraftReopenReply,
  GmailDraftReply,
  GmailDraftsResponse,
  GmailSendFailure,
  GmailSendInput,
  GmailSignInEnd,
  GmailSignInOutcome,
  GmailSignInPurpose,
  GmailSignInReply,
  GmailState,
  GmailStatus,
  GmailSwitchesInput,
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
  /** Which modes get `mlx_gmail` changed: both agent hosts restart when idle. */
  servedChanged(): void;
  /** Anything in {@link GmailState} changed: the host state is pushed to the page. */
  stateChanged(): void;
}

interface ActiveSignIn {
  purpose: GmailSignInPurpose;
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

/** What holds a draft: one Send, Discard or Mark as not sent at a time. */
type DraftHold = { kind: 'send' | 'discard' | 'reopen'; at: number };

/** What Gmail's answer to `messages.send` says of the message. */
type SendVerdict =
  | { kind: 'sent'; messageId: string; threadId: string }
  /** Gmail answered that it did not take the message. */
  | { kind: 'refused'; reason: GmailSendFailure }
  /** The request may have reached Gmail, and nothing says it did not take it. */
  | { kind: 'unknown' };

type Raced<T> = { kind: 'value'; value: T } | { kind: 'timeout' } | { kind: 'error' };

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

export class GmailService implements GmailSource {
  private readonly opts: GmailServiceOptions;
  private readonly now: () => number;
  private readonly drafts: GmailDraftStore;
  private readonly broker: GmailBroker;
  private settings: GmailSettings = defaultGmailSettings();
  private refreshToken: string | null = null;
  private access: { token: string; expiresAt: number } | null = null;
  /** Replaced tokens: redaction needles until the Control Panel exits. */
  private readonly retired = new Set<string>();
  private keychain: 'unknown' | 'ok' | 'down' = 'unknown';
  private signIn: ActiveSignIn | null = null;
  private lastSignIn: GmailSignInEnd | null = null;
  private refreshTimer: ReturnType<typeof setTimeout> | null = null;
  private keychainTimer: ReturnType<typeof setTimeout> | null = null;
  /** By `conversation\ncall`: the Send, Discard or Mark as not sent that holds the draft. */
  private readonly drafting = new Map<string, DraftHold>();
  /** Sends of this run that ended: `GmailState.sendsEnded`. */
  private sendsEnded = 0;
  /** Send, Discard and Mark as not sent in flight: their draft records are written outside the lock. */
  private readonly routes = new Set<Promise<unknown>>();
  private chain: Promise<void> = Promise.resolve();
  private started: Promise<void> | null = null;
  private closed = false;
  private closing: Promise<void> | null = null;
  /** Aborted at quit: every request to Google stops. */
  private readonly life = new AbortController();
  private hooks: GmailHooks = { servedChanged: () => {}, stateChanged: () => {} };

  constructor(options: GmailServiceOptions) {
    this.opts = options;
    this.now = options.now ?? Date.now;
    this.drafts = new GmailDraftStore(options.paths.drafts);
    this.broker = new GmailBroker({
      dir: options.paths.brokerDir,
      platform: options.platform,
      answer: (mode, request, signal) => this.answerRead(mode, request, signal),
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
  issueKey(mode: ChatMode): string | null {
    return this.serves(mode) ? this.broker.issue(mode) : null;
  }

  /** The session's `mlx_gmail` is gone (the session ended or loaded again, the agent exited). */
  revokeKey(key: string | null): void {
    this.broker.revoke(key);
  }

  asksBeforeWeb(): boolean {
    return this.settings.askBeforeWeb;
  }

  /**
   * Always allow on a Chat web card: the setting turns off and is saved, connected or not (Connect sets it on again).
   * Throws when it could not be saved; the setting then stays on.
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
    if (this.closed) return false;
    if (this.status() !== 'connected' || this.refreshToken === null || !grants(this.settings.scopes).canRead) {
      return false;
    }
    return mode === 'chat' ? this.settings.useInChat : this.settings.useInWork;
  }

  async fresh(): Promise<void> {
    await this.start().catch(() => {});
    if (!this.servesAny()) return;
    await this.broker.listen();
    if (this.accessLeft() > FRESH_MARGIN_MS) return;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const budget = new Promise<void>((resolve) => {
      timer = setTimeout(resolve, FRESH_WAIT_MS);
    });
    const refresh = this.exclusive(async () => {
      if (this.servesAny() && this.accessLeft() <= FRESH_MARGIN_MS) await this.refreshNow();
    }).catch(() => {});
    try {
      await Promise.race([refresh, budget]);
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }

  secretNeedles(): string[] {
    const needles = new Set([...this.retired, ...this.broker.liveKeys()]);
    if (this.refreshToken !== null) needles.add(this.refreshToken);
    if (this.access !== null) needles.add(this.access.token);
    if (this.opts.client !== null) needles.add(this.opts.client.secret);
    return [...needles];
  }

  state(): GmailState {
    const status = this.status();
    const s = this.settings;
    const held = status === 'connected' || status === 'keychain-error';
    const g = grants(s.scopes);
    const sign = this.signIn;
    return {
      status,
      email: held || status === 'access-ended' ? s.email : null,
      canRead: held && g.canRead,
      canSend: held && g.canSend,
      checkedAt: held ? s.checkedAt : null,
      useInChat: held && s.useInChat,
      useInWork: held && s.useInWork,
      askBeforeWeb: s.askBeforeWeb,
      signIn:
        sign === null
          ? null
          : { purpose: sign.purpose, authUrl: sign.url, startedAt: sign.startedAt, expiresAt: sign.expiresAt },
      lastSignIn: this.lastSignIn === null ? null : { ...this.lastSignIn },
      cleanupPending: s.cleanup,
      sendsEnded: this.sendsEnded,
    };
  }

  // ── routes ────────────────────────────────────────────────────────────────────────────────────────────────────

  /** `GET /api/gmail`. While the Keychain is marked down, it is read again first (bounded). */
  async read(): Promise<GmailState> {
    await this.start();
    if (this.keychain === 'down' && this.settings.connected) {
      await this.exclusive(() => this.loadRefreshToken());
    }
    return this.state();
  }

  /** `POST /api/gmail/connect` and `POST /api/gmail/allow-send`: opens a sign-in, or the one already open. */
  async connect(purpose: GmailSignInPurpose): Promise<GmailSignInReply> {
    await this.start();
    const client = this.opts.client;
    if (client === null) throw sendError('gmail-unavailable');
    return this.exclusive(async () => {
      if (purpose === 'allow-send') {
        if (this.status() !== 'connected') throw sendError('not-connected');
        if (grants(this.settings.scopes).canSend) throw ApiError.conflict('Gmail can send already.', 'send-allowed');
      } else if (this.settings.connected) {
        throw ApiError.conflict('Gmail is connected already.', 'connected');
      } else if (this.settings.cleanup && !(await this.runCleanup(null))) {
        // The new sign-in would take the Keychain item that still holds the last account's grant.
        throw new ApiError(
          'E_UNAVAILABLE',
          'Portato could not finish disconnecting the last Gmail account. Try again.',
          'cleanup-pending',
        );
      }
      if (this.signIn?.purpose === purpose) return this.reply(this.signIn);
      // The store must take the token before Google is asked for one: with no store (Linux without a Secret
      // Service, a locked or missing default collection) the sign-in ends here, and the browser never opens.
      if ((await this.race(() => this.opts.secrets.probe())).kind !== 'value') {
        this.lastSignIn = { purpose, outcome: 'keychain', at: this.now() };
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
        url: authUrl({
          clientId: client.id,
          redirectUri: loopback.redirectUri,
          pkce,
          purpose,
          loginHint: purpose === 'allow-send' ? this.settings.email : null,
        }),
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

  /** `PUT /api/gmail/switches`. */
  async setSwitches(input: GmailSwitchesInput): Promise<GmailState> {
    await this.start();
    return this.exclusive(async () => {
      if (!this.settings.connected) throw sendError('not-connected');
      const before = { chat: this.serves('chat'), work: this.serves('work') };
      const previous = { ...this.settings };
      if (input.useInChat !== undefined) this.settings.useInChat = input.useInChat;
      if (input.useInWork !== undefined) this.settings.useInWork = input.useInWork;
      if (input.askBeforeWeb !== undefined) this.settings.askBeforeWeb = input.askBeforeWeb;
      try {
        await writeGmailSettings(this.opts.paths.settings, this.settings);
      } catch {
        this.settings = previous;
        throw new ApiError('E_INTERNAL', 'The Gmail setting could not be saved.');
      }
      if (this.servesAny() && this.accessLeft() <= FRESH_MARGIN_MS) await this.refreshNow();
      else {
        this.syncKeys();
        this.scheduleRefresh(this.opts.refreshEveryMs ?? REFRESH_EVERY_MS);
      }
      if (before.chat !== this.serves('chat') || before.work !== this.serves('work')) this.servedChanged();
      this.hooks.stateChanged();
      return this.state();
    });
  }

  /**
   * `POST /api/gmail/disconnect`: Gmail turns off and that is saved first (with a pending cleanup), and the token
   * file goes; then Google is asked to end the grant and the Keychain item is deleted. What of that could not finish
   * stays pending (`cleanupPending`) and is tried again at start and on the next Disconnect or Connect; the refresh
   * token stays in the Keychain until Google has ended the grant, and is never used again. Mail the conversations
   * show stays.
   */
  async disconnect(): Promise<GmailState> {
    await this.start();
    return this.exclusive(async () => {
      if (this.signIn !== null) this.finish(this.signIn, 'cancelled', true);
      let token: string | null = null;
      if (this.settings.connected) {
        token = this.refreshToken;
        const wasServed = this.servesAny();
        this.clearTimers();
        this.setRefresh(null);
        this.setAccess(null, 0);
        this.settings = { ...defaultGmailSettings(), cleanup: true };
        await writeGmailSettings(this.opts.paths.settings, this.settings).catch(() => {});
        this.broker.revokeWhere(() => true);
        if (wasServed) this.servedChanged();
        this.hooks.stateChanged();
      } else if (this.settings.ended) {
        this.settings = { ...this.settings, ended: false, email: null };
        await writeGmailSettings(this.opts.paths.settings, this.settings).catch(() => {});
      }
      if (this.settings.cleanup) await this.runCleanup(token);
      this.hooks.stateChanged();
      return this.state();
    });
  }

  /**
   * `GET /api/gmail/conversations/:id/drafts`. A draft a Send of this run holds reads `sending`. A records file that
   * does not read is refused (`drafts-unreadable`), never answered as no records.
   */
  async draftsOf(conversationId: string): Promise<GmailDraftsResponse> {
    const drafts = await this.records(conversationId);
    const head = `${conversationId}\n`;
    for (const [key, hold] of this.drafting) {
      if (hold.kind === 'send' && key.startsWith(head))
        drafts[key.slice(head.length)] = { state: 'sending', at: hold.at };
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
        const existing = (await this.records(conversationId))[callId];
        if (existing?.state === 'sent') throw sendError('already-sent');
        if (existing?.state === 'discarded') throw sendError('discarded');
        if (existing !== undefined) {
          await this.drafts.delete(conversationId, callId).catch((error: unknown) => {
            throw draftStoreError(error, () => new ApiError('E_INTERNAL', 'The draft could not be opened again.'));
          });
        }
        return { gmail: this.state() };
      }),
    );
  }

  /**
   * `POST …/drafts/:call/send`, after the page's own Undo countdown: one `messages.send`, as a reply when the draft
   * names a thread Portato can read. The result is recorded against the conversation and the call.
   */
  send(conversationId: string, callId: string, input: GmailSendInput): Promise<GmailDraftReply> {
    return this.track(this.holding(conversationId, callId, 'send', () => this.sendNow(conversationId, callId, input)));
  }

  /**
   * Runs `work` while it alone holds the draft. The hold is taken before anything is awaited, so of a Send and a
   * Discard that race, one runs and the other is refused with the winner's reason.
   */
  private holding<T>(
    conversationId: string,
    callId: string,
    kind: DraftHold['kind'],
    work: () => Promise<T>,
  ): Promise<T> {
    if (this.closed) return Promise.reject(sendError('unreachable'));
    const key = `${conversationId}\n${callId}`;
    const held = this.drafting.get(key);
    if (held !== undefined) {
      return Promise.reject(
        sendError(held.kind === 'send' ? 'sending' : held.kind === 'discard' ? 'discarding' : 'delivery-unknown'),
      );
    }
    const hold: DraftHold = { kind, at: this.now() };
    this.drafting.set(key, hold);
    const release = (): void => {
      if (this.drafting.get(key) === hold) this.drafting.delete(key);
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

  /** The draft records of a conversation; a file that does not read is `drafts-unreadable`. */
  private records(conversationId: string): Promise<Record<string, GmailDraftRecord>> {
    return this.drafts.read(conversationId).catch((error: unknown) => {
      throw draftStoreError(error, () => error as Error);
    });
  }

  private async discardNow(conversationId: string, callId: string): Promise<GmailDraftReply> {
    const existing = (await this.records(conversationId))[callId];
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
    const existing = (await this.records(conversationId))[callId];
    if (existing?.state === 'sent') throw sendError('already-sent');
    if (existing?.state === 'discarded') throw sendError('discarded');
    if (existing?.state === 'unknown') throw sendError('delivery-unknown');
    this.assertCanSend();
    const to = parseMailboxes(input.to);
    const cc = parseMailboxes(input.cc ?? '');
    if (to === null || to.length === 0 || cc === null) throw sendError('bad-address');
    const token = await this.exclusive(() => this.accessNow());
    const threadId = input.threadId !== undefined && isGmailId(input.threadId) ? input.threadId : null;
    const replyTo =
      threadId !== null && grants(this.settings.scopes).canRead ? await this.replyTo(token, threadId) : null;
    const raw = rawMessage({
      from: this.settings.email,
      to,
      cc,
      subject: input.subject,
      body: input.body,
      replyTo: replyTo?.headers ?? null,
      date: new Date(this.now()),
    });
    const body = replyTo === null ? { raw } : { raw, threadId: replyTo.threadId };
    const fields = { to: input.to, cc: input.cc ?? '', subject: input.subject, body: input.body };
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
          this.setAccess(null, 0);
          return this.accessNow();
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
   * The app quits. First the token file goes and no session is handed it again; then every request to Google is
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

  /** A conversation was deleted: its draft records go too. */
  forgetConversation(conversationId: string): Promise<void> {
    return this.drafts.remove(conversationId).catch(() => {});
  }

  /** First use: settings, then (when connected) the refresh token from the Keychain and a fresh access token. */
  start(): Promise<void> {
    this.started ??= this.exclusive(async () => {
      this.settings = await readGmailSettings(this.opts.paths.settings);
      if (this.opts.client === null || !this.settings.connected) {
        if (this.settings.cleanup) void this.exclusive(() => this.runCleanup(null)).catch(() => {});
        return;
      }
      await this.loadRefreshToken();
    });
    return this.started;
  }

  // ── internals ─────────────────────────────────────────────────────────────────────────────────────────────────

  private status(): GmailStatus {
    if (this.opts.client === null) return 'unavailable';
    if (this.settings.connected)
      return this.keychain === 'down' && this.refreshToken === null ? 'keychain-error' : 'connected';
    if (this.signIn?.purpose === 'connect') return 'connecting';
    return this.settings.ended ? 'access-ended' : 'not-connected';
  }

  private servesAny(): boolean {
    return this.serves('chat') || this.serves('work');
  }

  private accessLeft(): number {
    return this.access === null ? 0 : this.access.expiresAt - this.now();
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
  private finish(sign: ActiveSignIn, outcome: GmailSignInOutcome, close: boolean): void {
    if (this.signIn !== sign) return;
    this.signIn = null;
    if (sign.timer !== null) clearTimeout(sign.timer);
    sign.abort.abort();
    if (close) sign.loopback.close();
    this.lastSignIn = { purpose: sign.purpose, outcome, at: this.now() };
    this.hooks.stateChanged();
  }

  private onCallback(
    sign: ActiveSignIn | null,
    query: Exclude<CallbackQuery, { kind: 'other' }>,
  ): Promise<CallbackAnswer> {
    return this.exclusive(async (): Promise<CallbackAnswer> => {
      if (sign === null || this.signIn !== sign) return 'failed';
      if (sign.timer !== null) clearTimeout(sign.timer);
      const outcome = query.kind === 'error' ? query.outcome : await this.complete(sign, query.code);
      this.finish(sign, outcome, false);
      if (outcome !== 'connected' && outcome !== 'send-allowed') return 'failed';
      try {
        this.opts.focusApp?.();
      } catch {
        // MAIN is gone; the page shows the state when it comes back.
      }
      return outcome;
    });
  }

  /**
   * The code for tokens, the account, the Keychain, the settings. Anything that fails changes nothing that was. The
   * granted scopes are the ones Google's answer names, never the ones asked for. Allow sending asks for both scopes
   * again (Google has no incremental authorization for desktop apps) and keeps the new grant only when its profile is
   * the connected account. A sign-in that a Cancel, a timeout or quit ended while Google answered writes nothing.
   */
  private async complete(sign: ActiveSignIn, code: string): Promise<GmailSignInOutcome> {
    const client = this.opts.client;
    if (client === null) return 'failed';
    const live = (): boolean => this.signIn === sign && !this.closed;
    const signal = AbortSignal.any([sign.abort.signal, this.life.signal]);
    const result = await exchangeCode(
      { client, code, verifier: sign.pkce.verifier, redirectUri: sign.loopback.redirectUri },
      this.oauthDeps(signal),
    );
    const connect = sign.purpose === 'connect';
    if (result.kind !== 'ok') return live() ? 'failed' : 'cancelled';
    const grant = result.grant;
    // Revoking ends the whole grant of this client and account: never done for Allow sending on the connected one.
    const revokeNew = (): void => {
      void revokeToken(grant.refreshToken ?? grant.accessToken, this.oauthDeps()).catch(() => false);
    };
    if (!live()) {
      if (connect) revokeNew();
      return 'cancelled';
    }
    if (grant.scopes === null) {
      if (connect) revokeNew();
      return 'failed';
    }
    const scopes = grant.scopes;
    const g = grants(scopes);
    if (connect && !g.canRead && !g.canSend) {
      revokeNew();
      return 'refused';
    }
    if (!connect && (!g.canSend || !g.canRead)) return 'refused';
    if (grant.refreshToken === null) return 'failed';
    const answered = await this.profile(grant.accessToken, signal);
    if (!live()) {
      if (connect) revokeNew();
      return 'cancelled';
    }
    if (answered === null) {
      if (connect) revokeNew();
      return 'failed';
    }
    const profile = answered.email;
    const known = this.settings.email;
    if (!connect) {
      if (profile === null || known === null) return 'failed';
      if (profile.toLowerCase() !== known.toLowerCase()) {
        revokeNew();
        return 'wrong-account';
      }
    }
    // From here only local writes: a Cancel waits for them.
    sign.committing = true;
    const newToken = grant.refreshToken;
    const write = await this.race(() => this.opts.secrets.set(newToken));
    if (write.kind !== 'value') {
      this.keychain = 'down';
      if (connect) revokeNew();
      return 'keychain';
    }
    this.keychain = 'ok';
    const previous = { ...this.settings };
    this.settings = connect
      ? {
          version: 1,
          connected: true,
          ended: false,
          email: profile,
          scopes,
          checkedAt: this.now(),
          useInChat: true,
          useInWork: true,
          askBeforeWeb: true,
          cleanup: false,
        }
      : { ...this.settings, scopes, checkedAt: this.now() };
    try {
      await writeGmailSettings(this.opts.paths.settings, this.settings);
    } catch {
      this.settings = previous;
      if (connect) {
        await this.race(() => this.opts.secrets.delete());
        revokeNew();
      } else if (this.refreshToken !== null) {
        const old = this.refreshToken;
        await this.race(() => this.opts.secrets.set(old));
      }
      return 'failed';
    }
    this.setRefresh(newToken);
    this.setAccess(grant.accessToken, grant.expiresAt);
    this.syncKeys();
    this.scheduleRefresh(this.opts.refreshEveryMs ?? REFRESH_EVERY_MS);
    this.servedChanged();
    return connect ? 'connected' : 'send-allowed';
  }

  /**
   * Under the lock: the cleanup a Disconnect left. Google is asked to end the grant of `known` or of the token the
   * Keychain still holds, then the item is deleted, then the settings say it is done. True when nothing is pending.
   */
  private async runCleanup(known: string | null): Promise<boolean> {
    if (!this.settings.cleanup) return true;
    if (this.closed) return false;
    let token = known;
    if (token === null) {
      const read = await this.race(() => this.opts.secrets.get());
      if (read.kind !== 'value') return false;
      token = read.value;
    }
    if (token !== null) {
      if (!(await revokeToken(token, this.oauthDeps()).catch(() => false))) return false;
      if ((await this.race(() => this.opts.secrets.delete())).kind !== 'value') return false;
    }
    const next: GmailSettings = { ...this.settings, cleanup: false };
    try {
      await writeGmailSettings(this.opts.paths.settings, next);
    } catch {
      return false;
    }
    this.settings = next;
    this.hooks.stateChanged();
    return true;
  }

  /** The account's address (null when Gmail refused it: no read scope), or null when Gmail did not answer. */
  private async profile(token: string, signal: AbortSignal): Promise<{ email: string | null } | null> {
    const reply = await this.gmailCall(token, 'GET', '/gmail/v1/users/me/profile', [], undefined, signal);
    if (reply.kind !== 'response') return null;
    if (reply.status === 403) return { email: null };
    if (reply.status !== 200) return null;
    const email = record(reply.json)?.emailAddress;
    return { email: isEmailText(email) ? email : null };
  }

  /** Under the lock: the Keychain read of a connected account. */
  private async loadRefreshToken(): Promise<void> {
    const read = await this.race(() => this.opts.secrets.get());
    if (read.kind !== 'value') {
      this.keychain = 'down';
      this.scheduleKeychainRetry();
      this.hooks.stateChanged();
      return;
    }
    this.keychain = 'ok';
    if (this.keychainTimer !== null) clearTimeout(this.keychainTimer);
    this.keychainTimer = null;
    if (read.value === null) {
      await this.endAccess(false);
      return;
    }
    this.setRefresh(read.value);
    this.servedChanged();
    this.hooks.stateChanged();
    this.scheduleRefresh(0);
  }

  /** Under the lock: a new access token, or the end of access. */
  private async refreshNow(): Promise<'ok' | 'ended' | 'failed'> {
    const client = this.opts.client;
    const refresh = this.refreshToken;
    if (this.closed || client === null || refresh === null || !this.settings.connected) return 'failed';
    const result = await refreshAccess(client, refresh, this.oauthDeps());
    if (result.kind === 'invalid-grant') {
      await this.endAccess(true);
      return 'ended';
    }
    if (result.kind === 'failed') {
      this.scheduleRefresh(this.opts.retryMs ?? RETRY_MS);
      return 'failed';
    }
    const before = { chat: this.serves('chat'), work: this.serves('work') };
    this.setAccess(result.grant.accessToken, result.grant.expiresAt);
    if (result.grant.scopes !== null) this.settings.scopes = result.grant.scopes;
    this.settings.checkedAt = this.now();
    await writeGmailSettings(this.opts.paths.settings, this.settings).catch(() => {});
    this.syncKeys();
    this.scheduleRefresh(this.opts.refreshEveryMs ?? REFRESH_EVERY_MS);
    if (before.chat !== this.serves('chat') || before.work !== this.serves('work')) this.servedChanged();
    this.hooks.stateChanged();
    return 'ok';
  }

  /** Under the lock: a token for Send, refreshed when less than two minutes are left. */
  private async accessNow(): Promise<string> {
    this.assertCanSend();
    if (this.access === null || this.accessLeft() < 2 * 60_000) {
      const result = await this.refreshNow();
      if (result === 'ended') throw sendError('access-ended');
      if (result === 'failed' || this.access === null) throw sendError('unreachable');
    }
    return this.access.token;
  }

  private assertCanSend(): void {
    if (this.opts.client === null) throw sendError('gmail-unavailable');
    const status = this.status();
    if (status === 'access-ended') throw sendError('access-ended');
    if (status === 'keychain-error') throw sendError('keychain-unavailable');
    if (status !== 'connected' || this.refreshToken === null) {
      throw sendError(
        this.keychain === 'unknown' && this.settings.connected ? 'keychain-unavailable' : 'not-connected',
      );
    }
    if (!grants(this.settings.scopes).canSend) throw sendError('read-only');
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

  /** Under the lock: Google ended the grant. Gmail turns off; `dropKeychain` deletes the Keychain item. */
  private async endAccess(dropKeychain: boolean): Promise<void> {
    if (dropKeychain) await this.race(() => this.opts.secrets.delete());
    const email = this.settings.email;
    await this.clearAccount(true);
    this.settings.email = email;
    await writeGmailSettings(this.opts.paths.settings, this.settings).catch(() => {});
    this.hooks.stateChanged();
  }

  /** Under the lock: tokens forgotten (kept as needles), every key revoked, the settings back to their defaults. */
  private async clearAccount(ended: boolean): Promise<void> {
    const wasServed = this.servesAny();
    this.clearTimers();
    this.setRefresh(null);
    this.setAccess(null, 0);
    this.broker.revokeWhere(() => true);
    this.settings = { ...defaultGmailSettings(), ended };
    await writeGmailSettings(this.opts.paths.settings, this.settings).catch(() => {});
    if (wasServed) this.servedChanged();
    this.hooks.stateChanged();
  }

  private setRefresh(token: string | null): void {
    if (this.refreshToken !== null && this.refreshToken !== token) this.retired.add(this.refreshToken);
    this.refreshToken = token;
  }

  private setAccess(token: string | null, expiresAt: number): void {
    if (this.access !== null && this.access.token !== token) this.retired.add(this.access.token);
    this.access = token === null ? null : { token, expiresAt };
  }

  /** The keys of a mode Gmail is no longer on for are revoked: its sessions' `mlx_gmail` reads nothing more. */
  private syncKeys(): void {
    this.broker.revokeWhere((mode) => !this.serves(mode));
  }

  /** Which modes get `mlx_gmail` changed: keys follow at once, then both agent hosts restart when idle. */
  private servedChanged(): void {
    this.syncKeys();
    this.hooks.servedChanged();
  }

  /**
   * One read for a live key of `mode`, with the token in memory (refreshed first when less than two minutes are
   * left). `signal` ends its Google calls: the client went, the budget ended, or the app quits.
   */
  private async answerRead(mode: ChatMode, request: BrokerRequest, signal: AbortSignal): Promise<string> {
    await this.start().catch(() => {});
    if (!this.serves(mode)) return formatErrorText('needs-token');
    if (this.access === null || this.accessLeft() < READ_MARGIN_MS) {
      const result = await this.exclusive(async () =>
        this.servesAny() && (this.access === null || this.accessLeft() < READ_MARGIN_MS) ? this.refreshNow() : 'ok',
      ).catch(() => 'failed' as const);
      if (result === 'ended') return formatErrorText('needs-token');
      if (result === 'failed') return formatErrorText('offline');
    }
    const token = this.access?.token ?? null;
    if (token === null || !this.serves(mode)) return formatErrorText('needs-token');
    return readMail(request, token, {
      fetch: this.fetchFn(),
      baseUrl: this.opts.gmailBase ?? GMAIL_ORIGIN,
      signal: AbortSignal.any([signal, this.life.signal]),
    });
  }

  /** The next refresh, while Gmail is connected and on for a mode. */
  private scheduleRefresh(ms: number): void {
    if (this.refreshTimer !== null) clearTimeout(this.refreshTimer);
    this.refreshTimer = null;
    if (this.closed || !this.servesAny()) return;
    this.refreshTimer = setTimeout(() => {
      this.refreshTimer = null;
      void this.exclusive(async () => {
        if (!this.servesAny()) return;
        // A token another path just got is kept until it nears its end.
        const left = this.accessLeft() - FRESH_MARGIN_MS;
        if (left > 60_000) this.scheduleRefresh(left);
        else await this.refreshNow();
      }).catch(() => {});
    }, ms);
    this.refreshTimer.unref?.();
  }

  private scheduleKeychainRetry(): void {
    if (this.keychainTimer !== null || this.closed) return;
    this.keychainTimer = setTimeout(() => {
      this.keychainTimer = null;
      void this.exclusive(async () => {
        if (this.settings.connected && this.refreshToken === null) await this.loadRefreshToken();
      }).catch(() => {});
    }, this.opts.retryMs ?? RETRY_MS);
    this.keychainTimer.unref?.();
  }

  private clearTimers(): void {
    if (this.refreshTimer !== null) clearTimeout(this.refreshTimer);
    if (this.keychainTimer !== null) clearTimeout(this.keychainTimer);
    this.refreshTimer = null;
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
