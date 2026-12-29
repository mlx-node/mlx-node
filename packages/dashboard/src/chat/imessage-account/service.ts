/**
 * macOS iMessage service for Portato: owns TCC permission probes, strictly read-only `chat.db` -> local FTS5 mirror
 * sync, debounced WAL watching, the scoped `IMessageBroker` Unix socket for `mlx_imessage`, confirmation-gated
 * outbound drafts (with disk-first `'unknown'` ledger and `DraftHold` race protection), and the Self-chat / allowlist
 * remote-control engine.
 *
 * Security & reliability invariants:
 * - Zero regular expressions; zero `@mlx-node/core` imports.
 * - `send_message` over the broker NEVER invokes AppleScript — it only returns a draft preview card.
 * - Outbound sends write `{ state: 'unknown' }` to disk and record echo fingerprints BEFORE running `osascript`.
 * - Process timeouts / kills (`uncertain: true`) keep `'unknown'` on disk so retries are blocked (`needs-check`)
 *   until the user verifies in Messages.app and explicitly calls `markNotSent`.
 * - Remote control arms strictly at `mirror.lastRowId()` so historical trigger messages are never replayed.
 */

import { existsSync, statSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

import { ApiError, type ApiErrorCode } from '../../api/errors.js';
import type { IMessageBrokerRequest } from '../imessage/broker-wire.js';
import {
  formatChatsText,
  formatDraftText,
  formatErrorText,
  formatHistoryHead,
  formatHistoryMessage,
  formatSearchHitsText,
  isSha256Hex,
  oneLine,
  type IMessageErrorCode,
  type IMessageHistoryItem,
  type IMessageToolAttachment,
} from '../imessage/result-text.js';
import type { KeyUse } from '../key-use.js';
import type { SourceGap } from '../source-gap.js';
import { CHAT_MODES, type ChatMode } from '../types.js';
import { withoutHidden } from '../web/normalize.js';
import { IMessageBroker, type IMessageBrokerSession } from './broker.js';
import { hashCanonicalParticipants, readChatParticipantsByGuid, readLiveMessageByRowId } from './chatdb.js';
import { buildContactDirectory, type ContactDirectory, loadContactDirectory } from './contacts.js';
import {
  DRAFTS_MAX,
  type ForkLines,
  IMessageDraftsFullError,
  IMessageDraftStore,
  IMessageDraftsUnreadableError,
  isCallId,
} from './drafts.js';
import { sweepOutbox, validateAttachmentForSend } from './media.js';
import { IMessageMirror, type ResolvedIMessageTarget } from './mirror.js';
import { canonicalHandlesEqual, formatLocalDateTime, parseChatGuid, parseDateFilter } from './normalize.js';
import {
  AutomationPermission,
  defaultExecFile,
  type ExecFileFn,
  openPrivacyPane,
  PRIVACY_URLS,
  probeAllPermissions,
  probeFullDiskAccess,
  promptContactsPermission,
} from './permissions.js';
import { IMessageRemoteControl, isChatAuthorizedByPolicy } from './remote-control.js';
import {
  cleanOutboundText,
  DEFAULT_MAX_SENDS_PER_HOUR,
  DEFAULT_MAX_SENDS_PER_MINUTE,
  OutboundRateLimiter,
  sendIMessage,
} from './sender.js';
import {
  defaultIMessageSettings,
  type IMessageSettings,
  readIMessageSettings,
  sanitizeRemoteControlConfig,
  writeIMessageSettings,
} from './settings.js';
import type { IMessageSource } from './source.js';
import type {
  IMessageChatSummary,
  IMessageDetectedSelfChat,
  IMessageDraftRecord,
  IMessageDraftReopenReply,
  IMessageDraftReply,
  IMessageDraftsResponse,
  IMessageMirroredMessage,
  IMessagePermissionPane,
  IMessagePermissions,
  IMessagePermissionStatus,
  IMessageRemoteControlConfig,
  IMessageRemoteControlInput,
  IMessageRemoteControlTarget,
  IMessageSendFailure,
  IMessageSendInput,
  IMessageState,
  IMessageStatus,
  IMessageSwitchesInput,
  IMessageSyncStats,
  IMessageUnavailableReason,
} from './types.js';
import { DEFAULT_WATCH_DEBOUNCE_MS, DEFAULT_WATCH_FALLBACK_MS, IMessageWalWatcher } from './watcher.js';

/** Maximum formatted history text returned to `mlx_imessage` for one `get_messages` call. */
export const HISTORY_MAX_CHARS = 24_000;
/** Maximum formatted list/search text returned to `mlx_imessage`. */
export const SEARCH_MAX_CHARS = 100_000;
/** Re-probe FDA and sync during `fresh()` when the last probe is older than this. */
export const FRESH_STALE_MS = 30_000;
/** Maximum wait in `fresh()` before returning so slow macOS TCC checks never blow session creation budgets. */
export const FRESH_WAIT_MS = 5_000;

export interface IMessagePaths {
  settings: string;
  mirrorDb: string;
  outboxManifest?: string;
  brokerDir: string;
  drafts: string;
  chatDb: string;
  homeDir: string;
}

export interface VerifiedIMessageDraft {
  target: string;
  chatGuid: string | null;
  handle: string | null;
  attachmentPath: string | null;
  attachmentSha256: string | null;
  participantsSha256?: string | null;
}

export interface IMessageHooks {
  /** `mlx_imessage` came or went for these modes: their agent hosts restart when idle, and no other one. */
  servedChanged(modes: readonly ChatMode[]): void;
  stateChanged(): void;
  privateRead?(key: string, mode: ChatMode): boolean | void;
  forks?(): ForkLines;
  verifyDraft?(
    conversationId: string,
    callId: string,
  ): Promise<VerifiedIMessageDraft | null> | VerifiedIMessageDraft | null;
  runRemotePrompt?(input: {
    chatGuid: string;
    prompt: string;
    targetAgent: IMessageRemoteControlTarget;
    isSelfChat: boolean;
    signal: AbortSignal;
  }): Promise<string | null>;
}

export interface IMessageServiceOptions {
  paths: IMessagePaths;
  platform?: NodeJS.Platform;
  execFile?: ExecFileFn;
  openSystemSettings?: (url: string) => void;
  focusApp?: () => void;
  now?: () => number;
  syncDebounceMs?: number;
  fallbackSweepMs?: number;
  rateLimitPerMinute?: number;
  rateLimitPerHour?: number;
}

/** What holds a draft, and from which conversation: one Send, Discard, or Mark as not sent at a time. */
type DraftHold = { kind: 'send' | 'discard' | 'reopen'; at: number; conversationId: string };

const SWITCH_OF = {
  chat: 'useInChat',
  work: 'useInWork',
  personal: 'useInPersonal',
} as const satisfies Record<ChatMode, keyof IMessageSwitchesInput>;

const SEND_FAILURES: Readonly<Record<IMessageSendFailure, { code: ApiErrorCode; message: string }>> = {
  unavailable: { code: 'E_UNAVAILABLE', message: 'iMessage is not available on this device.' },
  'no-automation': {
    code: 'E_CONFLICT',
    message:
      'Portato does not have Automation permission for Messages.app. Allow Automation in Settings -> Integrations -> iMessage.',
  },
  'not-found': { code: 'E_NOT_FOUND', message: 'Messages.app could not find that conversation or recipient.' },
  'bad-target': { code: 'E_BAD_REQUEST', message: 'The recipient or chat id is not valid.' },
  'empty-message': { code: 'E_BAD_REQUEST', message: 'Enter a message or choose an attachment to send.' },
  'bad-attachment': {
    code: 'E_BAD_REQUEST',
    message: 'The attachment file could not be read or exceeds the 100 MB limit.',
  },
  'rate-limited': { code: 'E_UNAVAILABLE', message: 'Too many iMessages were sent recently. Try again in a minute.' },
  'send-failed': { code: 'E_UNAVAILABLE', message: 'Messages.app could not send the message.' },
  'already-sent': { code: 'E_CONFLICT', message: 'This draft was already sent.' },
  'already-discarded': { code: 'E_CONFLICT', message: 'This draft was discarded.' },
  'in-flight': { code: 'E_CONFLICT', message: 'This draft is already being updated.' },
  'needs-check': {
    code: 'E_CONFLICT',
    message: 'Portato cannot tell whether Messages.app sent this draft. Check Messages before sending it again.',
  },
  'drafts-full': {
    code: 'E_CONFLICT',
    message: `This conversation has ${DRAFTS_MAX} drafts, the most Portato keeps. Send this message in Messages.app instead.`,
  },
  'drafts-unreadable': {
    code: 'E_CONFLICT',
    message:
      'Portato cannot read the sent-message records of this conversation. Send this message in Messages.app instead.',
  },
};

/** Maps an iMessage draft send/discard failure reason to a typed {@link ApiError}. */
export function imessageSendError(reason: IMessageSendFailure): ApiError {
  const { code, message } = SEND_FAILURES[reason];
  return new ApiError(code, message, reason);
}

function draftStoreError(error: unknown, otherwise: () => Error): Error {
  if (error instanceof IMessageDraftsFullError) return imessageSendError('drafts-full');
  if (error instanceof IMessageDraftsUnreadableError) return imessageSendError('drafts-unreadable');
  return otherwise();
}

function initialPermissions(platform: NodeJS.Platform): IMessagePermissions {
  const base: IMessagePermissionStatus = platform === 'darwin' ? 'not-determined' : 'unavailable';
  return {
    fullDiskAccess: base,
    automation: base,
    contacts: base,
    messagesAppRunning: false,
    contactsViaAddressBook: false,
    checkedAt: 0,
  };
}

/** Fast stat fingerprint over `chat.db` and `chat.db-wal` (ignoring missing `-wal`) to skip redundant read syncs. */
export function sourceFilesFingerprint(chatDbPath: string): string | null {
  let db: ReturnType<typeof statSync>;
  try {
    db = statSync(chatDbPath);
  } catch {
    return null;
  }
  let wal: ReturnType<typeof statSync> | null = null;
  try {
    wal = statSync(`${chatDbPath}-wal`);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') return null;
  }
  return `${db.dev}:${db.ino}:${db.size}:${db.mtimeMs}|${wal ? `${wal.ino}:${wal.size}:${wal.mtimeMs}` : 'none'}`;
}

/** True when `db` stat is unchanged and `-wal` only transitioned from absent (`none`) to an empty 0-byte WAL created on read-only open. */
function isEmptyWalInitOnly(beforeFp: string, afterFp: string): boolean {
  if (!beforeFp.endsWith('|none')) return false;
  const bar = afterFp.indexOf('|');
  if (bar === -1) return false;
  const beforeDb = beforeFp.slice(0, beforeFp.length - '|none'.length);
  if (afterFp.slice(0, bar) !== beforeDb) return false;
  const walParts = afterFp.slice(bar + 1).split(':');
  return walParts.length === 3 && walParts[1] === '0';
}

function emptySyncStats(lastError: string | null): IMessageSyncStats {
  return {
    chatCount: 0,
    messageCount: 0,
    contactCount: 0,
    lastRowId: 0,
    lastSyncAt: null,
    watching: false,
    lastError,
  };
}

/** Cuts at most `max` UTF-16 code units without splitting a surrogate pair. */
function cutSafe(value: string, max: number): string {
  if (value.length <= max) return value;
  let end = Math.max(0, max);
  if (end > 0) {
    const c = value.charCodeAt(end - 1);
    if (c >= 0xd800 && c <= 0xdbff) end -= 1;
  }
  return value.slice(0, end);
}

/** Ensures a single-token identifier (no whitespace) so result-text parsers split cleanly. */
function singleToken(value: string, fallback: string): string {
  const cleaned = oneLine(value).trim();
  if (cleaned === '') return fallback;
  return cleaned.split(' ').join('_');
}

function formatSender(msg: IMessageMirroredMessage): string {
  if (msg.isFromMe) return 'Me';
  if (msg.senderName !== null && msg.senderName !== '') {
    return msg.senderHandle !== '' ? `${msg.senderName} (${msg.senderHandle})` : msg.senderName;
  }
  return msg.senderHandle || 'Unknown';
}

function mapToolAttachments(msg: IMessageMirroredMessage): IMessageToolAttachment[] {
  return msg.attachments.map((a) => ({
    name: a.transferName ?? (a.filename !== null && a.filename !== '' ? basename(a.filename) : a.guid || 'attachment'),
    kind: a.kind,
    size: a.totalBytes,
    path: a.resolvedPath ?? '',
  }));
}

function formatHistoryResult(
  chatGuid: string,
  chatName: string,
  total: number,
  messages: readonly IMessageHistoryItem[],
  maxChars = HISTORY_MAX_CHARS,
): string {
  if (messages.length === 0 || total === 0) {
    return formatHistoryHead(chatGuid, chatName, 0, 0, false);
  }
  const effectiveTotal = Math.max(total, messages.length);
  const offset = effectiveTotal - messages.length;
  const blocks = messages.map((m, i) => formatHistoryMessage(m, offset + i + 1, effectiveTotal));
  const headReserve =
    Math.max(
      formatHistoryHead(chatGuid, chatName, effectiveTotal, effectiveTotal, true).length,
      formatHistoryHead(chatGuid, chatName, effectiveTotal, Math.max(1, effectiveTotal - 1), true).length,
    ) + 2;
  const bodyBudget = Math.max(256, maxChars - headReserve);

  let used = 0;
  let first = blocks.length;
  while (first > 0) {
    const nextLen = blocks[first - 1]!.length + (first < blocks.length ? 2 : 0);
    if (used + nextLen > bodyBudget) break;
    used += nextLen;
    first -= 1;
  }

  if (first === blocks.length) {
    const last = messages[messages.length - 1]!;
    const shell = formatHistoryMessage({ ...last, text: '' }, effectiveTotal, effectiveTotal).length;
    const kept: IMessageHistoryItem = {
      ...last,
      text: cutSafe(last.text, Math.max(0, bodyBudget - shell)),
    };
    const head = formatHistoryHead(chatGuid, chatName, effectiveTotal, 1, true);
    return `${head}\n\n${formatHistoryMessage(kept, effectiveTotal, effectiveTotal)}`;
  }

  const shown = blocks.slice(first);
  const cut = shown.length < effectiveTotal;
  const head = formatHistoryHead(chatGuid, chatName, effectiveTotal, shown.length, cut);
  return `${head}\n\n${shown.join('\n\n')}`;
}

export class IMessageService implements IMessageSource {
  private readonly opts: IMessageServiceOptions;
  private readonly platform: NodeJS.Platform;
  private readonly now: () => number;
  /** For `osascript` calls that only read: `close()` kills them, as Messages can leave a probe without an answer. */
  private readonly execRead: ExecFileFn;
  private readonly readsEnd = new AbortController();
  private readonly automation: AutomationPermission;
  private readonly drafts: IMessageDraftStore;
  private readonly broker: IMessageBroker;
  private readonly mirror: IMessageMirror;
  private readonly rateLimiter: OutboundRateLimiter;
  private readonly remoteControl: IMessageRemoteControl;
  private watcher: IMessageWalWatcher | null = null;
  private watcherSyncQueued = false;
  private settings: IMessageSettings = defaultIMessageSettings();
  private permissions: IMessagePermissions;
  private contacts: ContactDirectory = buildContactDirectory([], 'none');
  private lastSyncError: string | null = null;
  private lastRawMaxRowId = 0;
  private lastSyncedFingerprint: string | null = null;
  private mirrorOpenFailed = false;
  private pendingRemoteArm = false;
  private readonly drafting = new Map<string, DraftHold>();
  private sendsEnded = 0;
  private readonly routes = new Set<Promise<unknown>>();
  private chain: Promise<void> = Promise.resolve();
  private started: Promise<void> | null = null;
  /** The settings and the permissions are read: before that nothing is known of the messages. */
  private isRead = false;
  private closed = false;
  private closing: Promise<void> | null = null;
  private hooks: IMessageHooks = { servedChanged: () => {}, stateChanged: () => {} };

  constructor(options: IMessageServiceOptions) {
    this.opts = options;
    this.platform = options.platform ?? process.platform;
    this.now = options.now ?? Date.now;
    const exec = options.execFile ?? defaultExecFile;
    this.execRead = (file, args, opts) => exec(file, args, { ...opts, signal: this.readsEnd.signal });
    this.automation = new AutomationPermission({
      execFileFn: exec,
      platform: this.platform,
      signal: this.readsEnd.signal,
    });
    this.permissions = initialPermissions(this.platform);

    this.drafts = new IMessageDraftStore(
      options.paths.drafts,
      () => this.hooks.forks?.() ?? { parents: new Map(), forking: [] },
    );
    this.mirror = new IMessageMirror(options.paths.mirrorDb);
    this.rateLimiter = new OutboundRateLimiter({
      maxPerMinute: options.rateLimitPerMinute ?? DEFAULT_MAX_SENDS_PER_MINUTE,
      maxPerHour: options.rateLimitPerHour ?? DEFAULT_MAX_SENDS_PER_HOUR,
      now: this.now,
    });
    this.broker = new IMessageBroker({
      dir: options.paths.brokerDir,
      platform: this.platform,
      answer: async (session, request, signal) =>
        withoutHidden(await this.answerBrokerRequest(session, request, signal)),
      onPrivateRead: (key, mode) => this.hooks.privateRead?.(key, mode),
    });
    this.remoteControl = new IMessageRemoteControl(
      {
        run: async (input) => {
          if (this.closed || this.hooks.runRemotePrompt === undefined) return null;
          if (input.signal.aborted || !this.checkLiveRemoteAuthorization(input.chatGuid)) return null;
          return this.hooks.runRemotePrompt(input);
        },
        sendReply: async (chatGuid, text, opts) => {
          if (opts?.signal?.aborted) return false;
          if (!this.checkLiveRemoteAuthorization(chatGuid)) return false;
          const resolved = this.mirror.resolveTarget(chatGuid);
          const canFallback = (): boolean => {
            if (opts?.signal?.aborted) return false;
            if (opts?.canFallback !== undefined && !opts.canFallback()) return false;
            return this.checkLiveRemoteAuthorization(chatGuid);
          };
          const res = await sendIMessage(
            {
              chatGuid,
              handle: resolved?.handle ?? null,
              service: resolved?.service === 'SMS' ? 'SMS' : 'iMessage',
              text,
            },
            {
              homeDir: this.opts.paths.homeDir,
              outboxManifestPath: this.outboxManifestPath,
              platform: this.platform,
              execFileFn: this.opts.execFile,
              rateLimiter: this.rateLimiter,
              now: this.now(),
              signal: opts?.signal,
              canFallback,
            },
          );
          if (!res.ok && res.reason === 'no-automation') {
            await this.refreshAutomationPermission();
          }
          return res.ok;
        },
      },
      {
        now: this.now,
        canStillReply: (chatGuid) => this.checkLiveRemoteAuthorization(chatGuid),
        revalidateMessage: (rowid) => {
          if (this.closed || this.permissions.fullDiskAccess !== 'granted' || !this.mirror.isOpen()) {
            return null;
          }
          const live = readLiveMessageByRowId(this.opts.paths.chatDb, rowid, this.opts.paths.homeDir);
          if (live === null || !live.exists || live.isRetracted || live.isNonMessage || live.chatGuid === null) {
            return null;
          }
          return {
            rowid,
            guid: live.guid,
            chatGuid: live.chatGuid,
            senderHandle: live.senderHandle,
            isFromMe: live.isFromMe,
            text: live.text,
            isRetracted: live.isRetracted,
          };
        },
      },
    );
  }

  attach(hooks: IMessageHooks): void {
    this.hooks = hooks;
  }

  // ── Lifecycle ───────────────────────────────────────────────────────────────────────────────────────────────

  start(): Promise<void> {
    this.started ??= this.exclusive(async () => {
      if (this.closed) return;
      const beforeServed = this.servedModes();
      this.settings = await readIMessageSettings(this.opts.paths.settings);
      if (this.platform !== 'darwin') return;

      if (this.isOptedIn()) {
        this.permissions = await this.probePermissions();
      } else {
        // iMessage is off: ask neither Messages nor Contacts until the user turns it on or opens its settings.
        this.permissions = {
          ...this.permissions,
          fullDiskAccess: probeFullDiskAccess(this.opts.paths.chatDb),
        };
      }

      this.isRead = true;
      if (this.permissions.fullDiskAccess === 'granted') {
        if (this.isOptedIn()) {
          this.ensureMirrorOpen();
          await this.refreshContactsLocked();
          if (this.mirror.isOpen()) {
            // Initial startup sync never replays pre-existing messages into remote control.
            const ok = this.syncMirrorLocked(false);
            if (this.settings.remoteControl.enabled) {
              if (ok) {
                this.pendingRemoteArm = false;
                this.armRemoteControl();
              } else {
                this.remoteControl.disarm();
                this.pendingRemoteArm = true;
              }
            }
          } else if (this.settings.remoteControl.enabled) {
            this.remoteControl.disarm();
            this.pendingRemoteArm = true;
          }
          this.ensureWatcherStarted();
        }
        if (existsSync(this.outboxManifestPath)) {
          try {
            sweepOutbox(this.opts.paths.homeDir, this.now(), undefined, this.outboxManifestPath);
          } catch {
            // Best-effort cleanup of stale outbox attachments.
          }
        }
      } else {
        this.revokeFdaAccessLocked();
      }

      if (!this.closed && this.servesAny()) {
        await this.broker.listen();
      }
      if (!this.closed) {
        this.tellServed(beforeServed);
        this.hooks.stateChanged();
      }
    });
    return this.started;
  }

  close(): Promise<void> {
    this.closing ??= this.closeNow();
    return this.closing;
  }

  private async closeNow(): Promise<void> {
    this.closed = true;
    this.readsEnd.abort();
    this.stopWatcher();
    await this.broker.close();
    await this.remoteControl.close();
    for (let chain = this.chain; ; chain = this.chain) {
      await chain;
      if (this.chain === chain) break;
    }
    await Promise.allSettled(this.routes);
    await this.drafts.settled();
    this.stopWatcher();
    this.mirror.close();
  }

  // ── IMessageSource (memory-only except `fresh`) ─────────────────────────────────────────────────────────────

  serves(mode: ChatMode): boolean {
    if (this.closed || this.platform !== 'darwin') return false;
    if (this.permissions.fullDiskAccess !== 'granted') return false;
    if (this.computeStatus().status !== 'ready') return false;
    return this.settings[SWITCH_OF[mode]];
  }

  /** Why {@link serves} says no. The answer counts only then. */
  gap(mode: ChatMode): SourceGap {
    if (this.platform !== 'darwin') return 'no-access';
    if (!this.isRead) return 'unknown';
    if (!this.settings[SWITCH_OF[mode]]) return 'off';
    const { status } = this.computeStatus();
    return status === 'unavailable' || status === 'needs-permissions' ? 'no-access' : 'unknown';
  }

  get endpoint(): string {
    return this.broker.endpoint ?? '';
  }

  issueKey(mode: ChatMode, use: KeyUse = 'session'): string | null {
    return this.serves(mode) ? this.broker.issue(mode, use) : null;
  }

  revokeKey(key: string | null): void {
    this.broker.revoke(key);
  }

  async fresh(): Promise<void> {
    if (this.closed || this.platform !== 'darwin') return;
    const raceWithBudget = async (work: Promise<unknown>): Promise<boolean> => {
      let timer: ReturnType<typeof setTimeout> | null = null;
      let timedOut = false;
      const budget = new Promise<void>((resolve) => {
        timer = setTimeout(() => {
          timedOut = true;
          resolve();
        }, FRESH_WAIT_MS);
      });
      try {
        await Promise.race([
          work.then(
            () => {},
            () => {},
          ),
          budget,
        ]);
        return !timedOut;
      } finally {
        if (timer !== null) clearTimeout(timer);
      }
    };
    try {
      const startedInTime = await raceWithBudget(this.start());
      if (!startedInTime || this.closed || this.platform !== 'darwin') return;
      if (!this.isOnForAny()) return;
      const stale = this.permissions.checkedAt === 0 || this.now() - this.permissions.checkedAt > FRESH_STALE_MS;
      if (stale) {
        const refresh = this.exclusive(async () => {
          if (this.closed) return;
          const beforeServed = this.servedModes();
          const beforeState = this.stateFingerprint();
          await this.refreshPermissionsAndSyncLocked();
          if (!this.closed && this.servesAny()) await this.broker.listen();
          this.afterServed(beforeServed);
          if (this.stateFingerprint() !== beforeState) this.hooks.stateChanged();
        });
        const refreshedInTime = await raceWithBudget(refresh);
        if (!refreshedInTime) return;
      }
      if (!this.closed && this.servesAny()) {
        await this.broker.listen();
      }
    } catch {
      // Bounded, never throws.
    }
  }

  secretNeedles(): string[] {
    return this.broker.liveKeys();
  }

  asksBeforeWeb(): boolean {
    return this.settings.askBeforeWeb;
  }

  hasReadPrivate(key: string | null): boolean {
    return this.broker.hasReadPrivate(key);
  }

  clearPrivateRead(key: string | null): void {
    this.broker.clearPrivateRead(key);
  }

  // ── State & Control ─────────────────────────────────────────────────────────────────────────────────────────

  state(): IMessageState {
    const { status, unavailableReason } = this.computeStatus();
    return {
      status,
      unavailableReason,
      permissions: { ...this.permissions },
      useInChat: this.settings.useInChat,
      useInWork: this.settings.useInWork,
      useInPersonal: this.settings.useInPersonal,
      askBeforeWeb: this.settings.askBeforeWeb,
      sync: this.currentSyncStats(),
      remoteControl: {
        ...this.settings.remoteControl,
        allowedHandles: [...this.settings.remoteControl.allowedHandles],
      },
      detectedSelfChats: this.currentDetectedSelfChats(),
      sendsEnded: this.sendsEnded,
    };
  }

  async read(): Promise<IMessageState> {
    await this.start();
    if (this.platform !== 'darwin' || this.closed) return this.state();
    await this.exclusive(async () => {
      if (this.closed) return;
      const beforeServed = this.servedModes();
      const beforeState = this.stateFingerprint();
      await this.refreshPermissionsAndSyncLocked();
      if (!this.closed && this.servesAny()) await this.broker.listen();
      this.afterServed(beforeServed);
      if (this.stateFingerprint() !== beforeState) this.hooks.stateChanged();
    });
    return this.state();
  }

  openPermissionPane(pane: IMessagePermissionPane): IMessageState {
    if (this.platform === 'darwin') {
      const url = PRIVACY_URLS[pane];
      if (this.opts.openSystemSettings !== undefined) {
        try {
          this.opts.openSystemSettings(url);
        } catch {
          // Ignore UI shell errors.
        }
      } else {
        void openPrivacyPane(pane, this.opts.execFile, this.platform).catch(() => {});
      }
    }
    return this.state();
  }

  async promptPermission(permission: 'automation' | 'contacts'): Promise<IMessageState> {
    await this.start();
    if (this.platform !== 'darwin' || this.closed) return this.state();
    // Run the interactive macOS OS prompt OUTSIDE `this.chain` so waiting up to 30s for the user dialog
    // never blocks `fresh()`, `state()`, `setSwitches()`, or Chat/Work session creation.
    if (permission === 'automation') {
      const res = await this.automation.prompt();
      if (this.closed) return this.state();
      return this.exclusive(async () => {
        if (this.closed) return this.state();
        this.permissions = {
          ...this.permissions,
          automation: res.status,
          messagesAppRunning: res.messagesAppRunning,
          checkedAt: this.now(),
        };
        this.hooks.stateChanged();
        return this.state();
      });
    }
    const status = await promptContactsPermission(this.opts.execFile, this.platform);
    if (this.closed) return this.state();
    return this.exclusive(async () => {
      if (this.closed) return this.state();
      this.permissions = {
        ...this.permissions,
        contacts: status,
      };
      if (status === 'granted' && this.permissions.fullDiskAccess === 'granted' && this.isOptedIn()) {
        this.ensureMirrorOpen();
        await this.refreshContactsLocked();
        if (!this.closed && this.mirror.isOpen()) {
          try {
            this.mirror.upsertContacts(this.contacts);
          } catch {
            // Ignore mirror update failure on prompt refresh.
          }
        }
      }
      this.hooks.stateChanged();
      return this.state();
    });
  }

  async syncNow(): Promise<IMessageState> {
    await this.start();
    if (this.platform !== 'darwin' || this.closed) return this.state();
    return this.exclusive(async () => {
      if (this.closed) return this.state();
      const beforeServed = this.servedModes();
      const prevFda = this.permissions.fullDiskAccess;
      const fda = probeFullDiskAccess(this.opts.paths.chatDb);
      this.permissions = {
        ...this.permissions,
        fullDiskAccess: fda,
      };
      if (fda !== 'granted') {
        this.revokeFdaAccessLocked();
        this.afterServed(beforeServed);
        this.hooks.stateChanged();
        return this.state();
      }
      const wasOpen = this.mirror.isOpen();
      this.ensureMirrorOpen();
      await this.refreshContactsLocked();
      if (this.mirror.isOpen()) {
        if (prevFda !== 'granted' || !wasOpen) {
          const ok = this.syncMirrorLocked(false);
          if (this.settings.remoteControl.enabled) {
            if (ok) {
              this.pendingRemoteArm = false;
              this.armRemoteControl();
            } else {
              this.remoteControl.disarm();
              this.pendingRemoteArm = true;
            }
          }
        } else {
          this.syncMirrorLocked(true);
        }
      }
      if (this.isOptedIn()) {
        this.ensureWatcherStarted();
      } else {
        this.stopWatcher();
      }
      if (!this.closed && this.servesAny()) await this.broker.listen();
      this.afterServed(beforeServed);
      this.hooks.stateChanged();
      return this.state();
    });
  }

  async setSwitches(input: IMessageSwitchesInput): Promise<IMessageState> {
    await this.start();
    return this.exclusive(async () => {
      if (this.closed) return this.state();
      const beforeServed = this.servedModes();
      const next: IMessageSettings = {
        ...this.settings,
        useInChat: input.useInChat !== undefined ? input.useInChat === true : this.settings.useInChat,
        useInWork: input.useInWork !== undefined ? input.useInWork === true : this.settings.useInWork,
        useInPersonal: input.useInPersonal !== undefined ? input.useInPersonal === true : this.settings.useInPersonal,
        askBeforeWeb: input.askBeforeWeb !== undefined ? input.askBeforeWeb === true : this.settings.askBeforeWeb,
      };
      try {
        await writeIMessageSettings(this.opts.paths.settings, next);
      } catch {
        throw new ApiError('E_INTERNAL', 'The iMessage setting could not be saved.');
      }
      this.settings = next;
      await this.probeFirstTimeLocked();
      if (this.platform === 'darwin' && this.permissions.fullDiskAccess === 'granted') {
        if (this.isOptedIn()) {
          if (!this.mirror.isOpen()) {
            const liveFda = probeFullDiskAccess(this.opts.paths.chatDb);
            if (liveFda !== 'granted') {
              this.permissions = { ...this.permissions, fullDiskAccess: liveFda };
              this.revokeFdaAccessLocked();
            } else {
              this.ensureMirrorOpen();
              await this.refreshContactsLocked();
              if (this.mirror.isOpen()) {
                this.syncMirrorLocked(false);
              }
            }
          }
          if (this.permissions.fullDiskAccess === 'granted') {
            this.ensureWatcherStarted();
          }
        } else {
          this.stopWatcher();
          this.mirror.close();
          this.lastSyncedFingerprint = null;
        }
      }
      if (!this.closed && this.servesAny()) await this.broker.listen();
      this.afterServed(beforeServed);
      this.hooks.stateChanged();
      return this.state();
    });
  }

  async allowWebAlways(): Promise<void> {
    await this.start();
    await this.exclusive(async () => {
      if (this.closed || !this.settings.askBeforeWeb) return;
      const next: IMessageSettings = { ...this.settings, askBeforeWeb: false };
      try {
        await writeIMessageSettings(this.opts.paths.settings, next);
      } catch {
        throw new ApiError('E_INTERNAL', 'The iMessage setting could not be saved.');
      }
      this.settings = next;
      this.hooks.stateChanged();
    });
  }

  async setRemoteControl(input: IMessageRemoteControlInput): Promise<IMessageState> {
    await this.start();
    return this.exclusive(async () => {
      if (this.closed) return this.state();
      const prev = this.settings.remoteControl;
      const merged: IMessageRemoteControlConfig = sanitizeRemoteControlConfig({
        enabled: input.enabled !== undefined ? input.enabled : prev.enabled,
        mode: input.mode !== undefined ? input.mode : prev.mode,
        selfChatGuid: input.selfChatGuid !== undefined ? input.selfChatGuid : prev.selfChatGuid,
        allowedHandles: input.allowedHandles !== undefined ? input.allowedHandles : prev.allowedHandles,
        triggerPrefix: input.triggerPrefix !== undefined ? input.triggerPrefix : prev.triggerPrefix,
        debounceMs: input.debounceMs !== undefined ? input.debounceMs : prev.debounceMs,
        targetAgent: input.targetAgent !== undefined ? input.targetAgent : prev.targetAgent,
      });

      if (merged.enabled && merged.mode === 'self-only' && merged.selfChatGuid === null && this.mirror.isOpen()) {
        const firstSelf = this.mirror.detectedSelfChats()[0];
        if (firstSelf !== undefined) {
          merged.selfChatGuid = firstSelf.guid;
        }
      }

      const policyExpanded =
        merged.enabled &&
        (!prev.enabled ||
          prev.mode !== merged.mode ||
          prev.selfChatGuid !== merged.selfChatGuid ||
          prev.triggerPrefix !== merged.triggerPrefix ||
          merged.allowedHandles.some((h) => !prev.allowedHandles.includes(h)));
      const needsCatchUpArm = merged.enabled && (policyExpanded || this.pendingRemoteArm || !this.remoteControl.armed);
      let catchUpOk = false;

      if (needsCatchUpArm && this.platform === 'darwin' && this.permissions.fullDiskAccess === 'granted') {
        const wasOpen = this.mirror.isOpen();
        this.ensureMirrorOpen();
        if (!wasOpen) {
          await this.refreshContactsLocked();
        }
        if (this.mirror.isOpen()) {
          // Catch up mirror before arming watermark so pre-change trigger messages are never replayed.
          catchUpOk = this.syncMirrorLocked(false);
        }
      }

      if (merged.enabled && merged.mode === 'self-only' && merged.selfChatGuid === null && this.mirror.isOpen()) {
        const firstSelf = this.mirror.detectedSelfChats()[0];
        if (firstSelf !== undefined) {
          merged.selfChatGuid = firstSelf.guid;
        }
      }

      const next: IMessageSettings = { ...this.settings, remoteControl: merged };
      try {
        await writeIMessageSettings(this.opts.paths.settings, next);
      } catch {
        throw new ApiError('E_INTERNAL', 'The iMessage remote-control setting could not be saved.');
      }
      this.settings = next;
      await this.probeFirstTimeLocked();

      if (!merged.enabled) {
        this.pendingRemoteArm = false;
        this.remoteControl.disarm();
        if (!this.isOptedIn()) {
          this.stopWatcher();
          this.mirror.close();
          this.lastSyncedFingerprint = null;
        }
      } else {
        if (this.platform === 'darwin' && this.permissions.fullDiskAccess === 'granted') {
          this.ensureWatcherStarted();
        }
        if (needsCatchUpArm) {
          if (catchUpOk && this.mirror.isOpen()) {
            this.pendingRemoteArm = false;
            this.armRemoteControl();
          } else {
            this.remoteControl.disarm();
            this.pendingRemoteArm = this.platform === 'darwin';
          }
        }
      }

      this.remoteControl.reconcilePolicy(
        (guid) => (this.mirror.isOpen() ? this.mirror.getChatByGuid(guid) : null),
        this.settings.remoteControl,
      );

      this.hooks.stateChanged();
      return this.state();
    });
  }

  /** Re-probes Full Disk Access and immediately closes/clears the mirror if revoked. */
  async checkFullDiskAccess(): Promise<IMessagePermissionStatus> {
    await this.start();
    if (this.closed || this.platform !== 'darwin') return this.permissions.fullDiskAccess;
    return this.exclusive(async () => {
      if (this.closed) return this.permissions.fullDiskAccess;
      const beforeServed = this.servedModes();
      const fda = probeFullDiskAccess(this.opts.paths.chatDb);
      if (fda !== this.permissions.fullDiskAccess) {
        this.permissions = { ...this.permissions, fullDiskAccess: fda };
        if (fda !== 'granted') {
          this.revokeFdaAccessLocked();
        }
        this.afterServed(beforeServed);
        this.hooks.stateChanged();
      } else if (fda !== 'granted' && (this.mirror.isOpen() || existsSync(this.opts.paths.mirrorDb))) {
        this.revokeFdaAccessLocked();
        this.afterServed(beforeServed);
        this.hooks.stateChanged();
      }
      return fda;
    });
  }

  listChats(opts?: { limit?: number; query?: string }): IMessageChatSummary[] {
    if (
      this.closed ||
      this.platform !== 'darwin' ||
      this.permissions.fullDiskAccess !== 'granted' ||
      !this.mirror.isOpen()
    ) {
      return [];
    }
    try {
      return this.mirror.listChats(opts);
    } catch {
      return [];
    }
  }

  // ── Draft Confirmation Lifecycle ────────────────────────────────────────────────────────────────────────────

  async draftsOf(conversationId: string): Promise<IMessageDraftsResponse> {
    const { drafts, line } = await this.records(conversationId);
    for (const [call, hold] of this.drafting) {
      if (hold.kind === 'send' && line.has(hold.conversationId)) drafts[call] = { state: 'sending', at: hold.at };
    }
    return { drafts };
  }

  send(conversationId: string, callId: string, input: IMessageSendInput): Promise<IMessageDraftReply> {
    if (!isCallId(callId)) return Promise.reject(ApiError.badRequest('Invalid draft call id.'));
    return this.track(
      this.holding(conversationId, callId, 'send', async (finishHold) => {
        const draft = await this.sendNow(conversationId, callId, input);
        finishHold();
        return { draft, imessage: this.state() };
      }),
    );
  }

  discard(conversationId: string, callId: string): Promise<IMessageDraftReply> {
    if (!isCallId(callId)) return Promise.reject(ApiError.badRequest('Invalid draft call id.'));
    return this.track(
      this.holding(conversationId, callId, 'discard', async () => {
        if (this.hooks.verifyDraft !== undefined) {
          const verified = await this.hooks.verifyDraft(conversationId, callId);
          if (verified === null) throw imessageSendError('not-found');
        }
        const existing = await this.recordOf(conversationId, callId);
        if (existing?.state === 'sent') throw imessageSendError('already-sent');
        if (existing?.state === 'unknown') throw imessageSendError('needs-check');
        const draft: IMessageDraftRecord = { state: 'discarded', at: this.now() };
        await this.drafts.put(conversationId, callId, draft).catch((error: unknown) => {
          throw draftStoreError(error, () => new ApiError('E_INTERNAL', 'The draft could not be marked discarded.'));
        });
        return { draft, imessage: this.state() };
      }),
    );
  }

  markNotSent(conversationId: string, callId: string): Promise<IMessageDraftReopenReply> {
    if (!isCallId(callId)) return Promise.reject(ApiError.badRequest('Invalid draft call id.'));
    return this.track(
      this.holding(conversationId, callId, 'reopen', async () => {
        if (this.hooks.verifyDraft !== undefined) {
          const verified = await this.hooks.verifyDraft(conversationId, callId);
          if (verified === null) throw imessageSendError('not-found');
        }
        const existing = await this.recordOf(conversationId, callId);
        if (existing?.state === 'sent') throw imessageSendError('already-sent');
        if (existing?.state === 'discarded') throw imessageSendError('already-discarded');
        if (existing !== null) {
          await this.drafts.delete(conversationId, callId).catch((error: unknown) => {
            throw draftStoreError(error, () => new ApiError('E_INTERNAL', 'The draft could not be opened again.'));
          });
        }
        return { imessage: this.state() };
      }),
    );
  }

  leaveConversation(id: string): Promise<void> {
    return this.drafts.leave(id);
  }

  forgetConversation(id: string): Promise<void> {
    return this.drafts.remove(id).catch(() => {});
  }

  private holding<T>(
    conversationId: string,
    callId: string,
    kind: DraftHold['kind'],
    work: (finishHold: () => void) => Promise<T>,
  ): Promise<T> {
    if (this.closed) return Promise.reject(imessageSendError('unavailable'));
    const held = this.drafting.get(callId);
    if (held !== undefined) return Promise.reject(imessageSendError('in-flight'));

    const hold: DraftHold = { kind, at: this.now(), conversationId };
    this.drafting.set(callId, hold);
    let released = false;
    const release = (): void => {
      if (released) return;
      released = true;
      if (this.drafting.get(callId) === hold) this.drafting.delete(callId);
      if (kind !== 'send') return;
      this.sendsEnded += 1;
      this.hooks.stateChanged();
    };
    let running: Promise<T>;
    try {
      running = work(release);
    } catch (error) {
      release();
      return Promise.reject(error);
    }
    return running.finally(release);
  }

  private records(conversationId: string): ReturnType<IMessageDraftStore['read']> {
    return this.drafts.read(conversationId).catch((error: unknown) => {
      throw draftStoreError(error, () => error as Error);
    });
  }

  private recordOf(conversationId: string, callId: string): Promise<IMessageDraftRecord | null> {
    return this.drafts.find(conversationId, callId).catch((error: unknown) => {
      throw draftStoreError(error, () => error as Error);
    });
  }

  private async sendNow(
    conversationId: string,
    callId: string,
    input: IMessageSendInput,
  ): Promise<IMessageDraftRecord> {
    await this.start();
    if (this.closed || this.platform !== 'darwin' || this.computeStatus().status !== 'ready') {
      throw imessageSendError('unavailable');
    }

    const existing = await this.recordOf(conversationId, callId);
    if (existing?.state === 'sent') throw imessageSendError('already-sent');
    if (existing?.state === 'discarded') throw imessageSendError('already-discarded');
    if (existing?.state === 'unknown') throw imessageSendError('needs-check');

    const verified = this.hooks.verifyDraft !== undefined ? await this.hooks.verifyDraft(conversationId, callId) : null;
    if (this.hooks.verifyDraft !== undefined && verified === null) {
      throw imessageSendError('not-found');
    }

    const text = typeof input.text === 'string' ? input.text : '';
    const requestedAttachment =
      typeof input.attachmentPath === 'string' && input.attachmentPath.trim() !== ''
        ? input.attachmentPath.trim()
        : null;

    if (verified !== null) {
      const verifiedAttachment = verified.attachmentPath?.trim() || null;
      if (requestedAttachment !== null && requestedAttachment !== verifiedAttachment) {
        throw imessageSendError('bad-attachment');
      }
      const callerChatGuid =
        typeof input.chatGuid === 'string' && input.chatGuid.trim() !== '' ? input.chatGuid.trim() : null;
      const callerHandle = typeof input.handle === 'string' && input.handle.trim() !== '' ? input.handle.trim() : null;
      const verifiedChatGuid = verified.chatGuid?.trim() || null;
      const verifiedHandle = verified.handle?.trim() || null;
      if (callerChatGuid !== null && callerChatGuid !== verifiedChatGuid) {
        throw imessageSendError('bad-target');
      }
      if (callerHandle !== null && callerHandle !== verifiedHandle) {
        throw imessageSendError('bad-target');
      }
    }

    const attachmentPath = requestedAttachment;
    if (text.trim() === '' && attachmentPath === null) {
      throw imessageSendError('empty-message');
    }

    const target =
      verified !== null ? verified.target.trim() : typeof input.target === 'string' ? input.target.trim() : '';

    let expectedAttachmentSha256: string | undefined;
    if (attachmentPath !== null) {
      if (verified !== null) {
        const verifiedSha = verified.attachmentSha256?.trim() ?? '';
        if (!isSha256Hex(verifiedSha)) {
          throw imessageSendError('bad-attachment');
        }
        expectedAttachmentSha256 = verifiedSha;
      }
      const validated = validateAttachmentForSend(attachmentPath);
      if (!validated.ok) throw imessageSendError('bad-attachment');
      if (expectedAttachmentSha256 !== undefined && validated.sha256 !== expectedAttachmentSha256) {
        throw imessageSendError('bad-attachment');
      }
    }
    let chatGuid =
      verified !== null
        ? verified.chatGuid?.trim() || null
        : typeof input.chatGuid === 'string' && input.chatGuid.trim() !== ''
          ? input.chatGuid.trim()
          : null;
    let handle =
      verified !== null
        ? verified.handle?.trim() || null
        : typeof input.handle === 'string' && input.handle.trim() !== ''
          ? input.handle.trim()
          : null;
    let displayName =
      typeof input.displayName === 'string' && input.displayName.trim() !== '' ? input.displayName.trim() : null;
    let service: 'iMessage' | 'SMS' | undefined;

    if (this.mirror.isOpen()) {
      if (verified !== null) {
        const resolved = chatGuid !== null ? this.mirror.getChatByGuid(chatGuid) : null;
        if (resolved !== null) {
          displayName ??= resolved.displayName || null;
          if (resolved.service === 'SMS' || resolved.service === 'iMessage') {
            service = resolved.service;
          }
        } else if (handle !== null) {
          const byHandle = this.mirror.resolveTarget(handle);
          if (
            byHandle !== null &&
            !byHandle.isGroup &&
            byHandle.handle !== null &&
            canonicalHandlesEqual(byHandle.handle, handle)
          ) {
            displayName ??= byHandle.displayName;
            if (byHandle.service === 'SMS' || byHandle.service === 'iMessage') {
              service = byHandle.service;
            }
          }
        }
      } else {
        const lookupKey = chatGuid ?? handle ?? target;
        const resolved = lookupKey !== '' ? this.mirror.resolveTarget(lookupKey) : null;
        if (resolved !== null) {
          chatGuid ??= resolved.chatGuid;
          if (!resolved.isGroup) handle ??= resolved.handle;
          displayName ??= resolved.displayName;
          if (resolved.service === 'SMS' || resolved.service === 'iMessage') {
            service = resolved.service;
          }
        }
      }
    }

    if (chatGuid === null && handle === null) {
      throw imessageSendError('bad-target');
    }
    if ((chatGuid !== null && chatGuid.includes('\0')) || (handle !== null && handle.includes('\0'))) {
      throw imessageSendError('bad-target');
    }
    if (chatGuid !== null && parseChatGuid(chatGuid) === null) {
      const known = this.mirror.isOpen() ? this.mirror.getChatByGuid(chatGuid) : null;
      if (known === null) throw imessageSendError('bad-target');
    }

    let verifyLiveGroupMembership: (() => boolean) | undefined;
    if (verified !== null) {
      const verifiedParticipantsSha = verified.participantsSha256 ?? null;
      const mirrorChatForGuid = chatGuid !== null && this.mirror.isOpen() ? this.mirror.getChatByGuid(chatGuid) : null;
      const isGroupTarget =
        verifiedParticipantsSha !== null ||
        (chatGuid !== null && (parseChatGuid(chatGuid)?.isGroup === true || mirrorChatForGuid?.isGroup === true));
      if (isGroupTarget) {
        if (chatGuid === null || verifiedParticipantsSha === null || !isSha256Hex(verifiedParticipantsSha)) {
          throw imessageSendError('bad-target');
        }
        const targetGuid = chatGuid;
        const verifiedGroupHash = verifiedParticipantsSha;
        verifyLiveGroupMembership = (): boolean => {
          const live = readChatParticipantsByGuid(this.opts.paths.chatDb, targetGuid);
          return (
            live !== null &&
            live.exists &&
            live.isGroup &&
            hashCanonicalParticipants(live.participants) === verifiedGroupHash
          );
        };
        if (!verifyLiveGroupMembership()) {
          throw imessageSendError('bad-target');
        }
      }
    }

    if (this.closed) {
      throw imessageSendError('unavailable');
    }

    const releaseRateLimit = this.rateLimiter.tryReserve();
    if (releaseRateLimit === null) {
      throw imessageSendError('rate-limited');
    }

    let keepReservation = false;
    try {
      const fields = {
        target: target || chatGuid || handle || '',
        chatGuid,
        handle,
        displayName,
        text,
        attachmentPath,
      };
      const unknownRecord: IMessageDraftRecord = {
        state: 'unknown',
        ...fields,
        at: this.now(),
      };

      // Persist `unknown` BEFORE AppleScript executes so timeouts/crashes never allow double-sends.
      await this.drafts.put(conversationId, callId, unknownRecord).catch((error: unknown) => {
        throw draftStoreError(
          error,
          () => new ApiError('E_INTERNAL', 'The draft could not be saved, so it was not sent.'),
        );
      });

      // Record echo fingerprint BEFORE sending so manual sends in Self-chat cannot trigger remote-control loops.
      const cleanedEcho = cleanOutboundText(text);
      if (chatGuid !== null && cleanedEcho.trim() !== '') {
        this.remoteControl.echoLedger.recordSent(chatGuid, cleanedEcho, this.now());
      }

      const result = await sendIMessage(
        {
          chatGuid,
          handle,
          service,
          text,
          attachmentPath,
        },
        {
          homeDir: this.opts.paths.homeDir,
          outboxManifestPath: this.outboxManifestPath,
          expectedAttachmentSha256,
          platform: this.platform,
          execFileFn: this.opts.execFile,
          now: this.now(),
          beforePhase: verifyLiveGroupMembership,
        },
      );

      if (result.ok) {
        keepReservation = true;
        const sentRecord: IMessageDraftRecord = {
          state: 'sent',
          ...fields,
          at: this.now(),
        };
        const save = (): Promise<void> => this.drafts.put(conversationId, callId, sentRecord);
        await save()
          .catch(save)
          .catch(() => {});
        return sentRecord;
      }

      if (result.uncertain) {
        keepReservation = true;
        // Keep `'unknown'` record on disk; UI shows "Not confirmed" until the user marks it not sent.
        return unknownRecord;
      }

      releaseRateLimit();
      await this.reopenRefused(conversationId, callId);
      if (result.reason === 'no-automation') {
        await this.refreshAutomationPermission();
      }
      throw imessageSendError(result.reason);
    } finally {
      if (!keepReservation) releaseRateLimit();
    }
  }

  private async reopenRefused(conversationId: string, callId: string): Promise<void> {
    await this.drafts.delete(conversationId, callId).catch(() => {
      throw imessageSendError('needs-check');
    });
  }

  // ── Broker Answer Implementation ────────────────────────────────────────────────────────────────────────────

  private async answerBrokerRequest(
    session: IMessageBrokerSession,
    request: IMessageBrokerRequest,
    signal: AbortSignal,
  ): Promise<string> {
    await this.start().catch(() => {});
    if (this.closed || this.platform !== 'darwin' || this.permissions.fullDiskAccess === 'unavailable') {
      return formatErrorText('unavailable');
    }
    if (this.permissions.fullDiskAccess !== 'granted') {
      return formatErrorText('needs-permissions');
    }
    if (!this.serves(session.mode)) {
      return formatErrorText('unavailable');
    }
    if (signal.aborted) {
      return formatErrorText('imessage-error');
    }

    if (request.tool === 'send_message') {
      return this.answerSendMessageDraft(session, request, signal);
    }

    if (request.tool === 'list_chats') {
      const syncErr = await this.ensureSyncedForRead();
      if (syncErr !== null) return formatErrorText(syncErr);
      if (signal.aborted) return formatErrorText('imessage-error');
      if (!this.serves(session.mode)) return formatErrorText('unavailable');

      const chats = this.mirror.listChats({ limit: request.limit, query: request.query ?? undefined });
      const items = chats.map((chat) => ({
        guid: singleToken(chat.guid, 'chat'),
        name: chat.displayName || chat.identifier,
        handle: chat.isGroup
          ? chat.participants.map((p) => p.displayName ?? p.handle).join(', ') || chat.identifier
          : (chat.participants[0]?.handle ?? chat.identifier),
        service: singleToken(chat.service || 'iMessage', 'iMessage'),
        isGroup: chat.isGroup,
        date: formatLocalDateTime(chat.lastMessageAt),
        messages: Math.max(0, Math.trunc(chat.messageCount)),
        preview: chat.lastMessagePreview,
      }));
      const out = formatChatsText(items, request.query, this.mirror.owner());
      if (out.length > SEARCH_MAX_CHARS) return formatErrorText('imessage-error');
      session.markPrivateRead();
      return out;
    }

    if (request.tool === 'get_messages') {
      let sinceMs: number | null = null;
      if (request.since !== null) {
        sinceMs = parseDateFilter(request.since, this.now());
        if (sinceMs === null) return formatErrorText('bad-request');
      }
      const syncErr = await this.ensureSyncedForRead();
      if (syncErr !== null) return formatErrorText(syncErr);
      if (signal.aborted) return formatErrorText('imessage-error');
      if (!this.serves(session.mode)) return formatErrorText('unavailable');

      let chat = this.mirror.getChatByGuid(request.chatId);
      if (chat === null) {
        const resolved = this.mirror.resolveTarget(request.chatId);
        if (resolved?.chatGuid !== null && resolved?.chatGuid !== undefined) {
          chat = this.mirror.getChatByGuid(resolved.chatGuid);
        }
      }
      if (chat === null) return formatErrorText('not-found');

      const { total, messages } = this.mirror.getMessages({
        chatGuid: chat.guid,
        sinceMs,
        limit: request.limit,
      });
      const items: IMessageHistoryItem[] = messages.map((m) => ({
        id: singleToken(m.guid || String(m.rowid), String(m.rowid)),
        from: formatSender(m),
        me: m.isFromMe,
        date: formatLocalDateTime(m.dateMs),
        edited: m.isEdited,
        retracted: m.isRetracted,
        attachments: mapToolAttachments(m),
        text: m.isRetracted && m.text.trim() === '' ? '[Message unsent]' : m.text,
      }));
      session.markPrivateRead();
      return formatHistoryResult(
        singleToken(chat.guid, 'chat'),
        chat.displayName || chat.identifier,
        total,
        items,
        HISTORY_MAX_CHARS,
      );
    }

    // search_messages
    let sinceMs: number | null = null;
    if (request.since !== null) {
      sinceMs = parseDateFilter(request.since, this.now());
      if (sinceMs === null) return formatErrorText('bad-request');
    }
    let untilMs: number | null = null;
    if (request.until !== null) {
      untilMs = parseDateFilter(request.until, this.now());
      if (untilMs === null) return formatErrorText('bad-request');
    }
    const syncErr = await this.ensureSyncedForRead();
    if (syncErr !== null) return formatErrorText(syncErr);
    if (signal.aborted) return formatErrorText('imessage-error');
    if (!this.serves(session.mode)) return formatErrorText('unavailable');

    const hits = this.mirror.searchMessages({
      query: request.query,
      contact: request.contact,
      sinceMs,
      untilMs,
      limit: request.limit,
    });
    const items = hits.map((hit) => ({
      id: singleToken(hit.message.guid || String(hit.message.rowid), String(hit.message.rowid)),
      chatGuid: singleToken(hit.message.chatGuid, 'chat'),
      chatName: hit.chatName || hit.message.chatGuid,
      from: formatSender(hit.message),
      me: hit.message.isFromMe,
      date: formatLocalDateTime(hit.message.dateMs),
      snippet: hit.snippet,
    }));
    const out = formatSearchHitsText(request.query, items);
    if (out.length > SEARCH_MAX_CHARS) return formatErrorText('imessage-error');
    session.markPrivateRead();
    return out;
  }

  private async answerSendMessageDraft(
    session: IMessageBrokerSession,
    request: Extract<IMessageBrokerRequest, { tool: 'send_message' }>,
    signal: AbortSignal,
  ): Promise<string> {
    // A background run only reads, whatever its tool list says.
    if (session.use === 'run' || (request.text.trim() === '' && request.attachmentPath === null)) {
      return formatErrorText('bad-request');
    }
    // Personal opens no file that the user did not put into a message, so the path is not even looked at.
    if (session.mode === 'personal' && request.attachmentPath !== null) return formatErrorText('bad-attachment');
    let approvedSha256: string | null = null;
    if (request.attachmentPath !== null) {
      const validated = validateAttachmentForSend(request.attachmentPath);
      if (!validated.ok) return formatErrorText('bad-attachment');
      approvedSha256 = validated.sha256;
    }

    const syncErr = await this.ensureSyncedForRead();
    if (syncErr !== null) return formatErrorText(syncErr);
    if (signal.aborted) return formatErrorText('imessage-error');
    if (!this.serves(session.mode)) return formatErrorText('unavailable');

    const resolved: ResolvedIMessageTarget | null = this.mirror.isOpen()
      ? this.mirror.resolveTarget(request.target)
      : null;
    if (resolved === null) return formatErrorText('not-found');

    let participantsSha256: string | null = null;
    if (resolved.isGroup && resolved.chatGuid !== null) {
      const groupChat = this.mirror.getChatByGuid(resolved.chatGuid);
      if (groupChat === null || !groupChat.isGroup) {
        return formatErrorText('not-found');
      }
      participantsSha256 = hashCanonicalParticipants(groupChat.participants.map((p) => p.handle));
    }

    // Whenever recipient metadata (chat GUID or contact display name) came from the local mirror/Contacts,
    // mark the session as having read private iMessage data so the fail-closed web-consent gate arms.
    if (resolved.chatGuid !== null || resolved.displayName !== null) {
      session.markPrivateRead();
    }

    return formatDraftText({
      target: request.target,
      chatGuid: resolved.chatGuid,
      handle: resolved.handle,
      recipient: resolved.displayName,
      attachment: request.attachmentPath,
      attachmentSha256: approvedSha256,
      participantsSha256,
    });
  }

  // ── Internal Sync, Permissions & Watcher Helpers ────────────────────────────────────────────────────────────

  private computeStatus(): { status: IMessageStatus; unavailableReason: IMessageUnavailableReason } {
    if (this.platform !== 'darwin') {
      return { status: 'unavailable', unavailableReason: 'not-macos' };
    }
    if (this.permissions.fullDiskAccess === 'unavailable') {
      return { status: 'unavailable', unavailableReason: 'no-messages-db' };
    }
    if (this.permissions.fullDiskAccess !== 'granted') {
      return { status: 'needs-permissions', unavailableReason: null };
    }
    if (this.mirrorOpenFailed) {
      return { status: 'error', unavailableReason: null };
    }
    return { status: 'ready', unavailableReason: null };
  }

  private currentSyncStats(): IMessageSyncStats {
    if (this.permissions.fullDiskAccess !== 'granted' || !this.mirror.isOpen()) {
      return emptySyncStats(this.lastSyncError);
    }
    try {
      return this.mirror.stats(this.watcher?.isWatching() ?? false, this.lastSyncError);
    } catch {
      return emptySyncStats(this.lastSyncError);
    }
  }

  private currentDetectedSelfChats(): IMessageDetectedSelfChat[] {
    if (this.permissions.fullDiskAccess !== 'granted' || !this.mirror.isOpen()) return [];
    try {
      return this.mirror.detectedSelfChats();
    } catch {
      return [];
    }
  }

  private stateFingerprint(): string {
    const s = this.state();
    return JSON.stringify({
      status: s.status,
      unavailableReason: s.unavailableReason,
      fda: s.permissions.fullDiskAccess,
      auto: s.permissions.automation,
      contacts: s.permissions.contacts,
      running: s.permissions.messagesAppRunning,
      ab: s.permissions.contactsViaAddressBook,
      chats: s.sync.chatCount,
      msgs: s.sync.messageCount,
      contactCount: s.sync.contactCount,
      lastRowId: s.sync.lastRowId,
      watching: s.sync.watching,
      lastError: s.sync.lastError,
      selfChats: s.detectedSelfChats.map((c) => c.guid),
    });
  }

  private isOnForAny(): boolean {
    return CHAT_MODES.some((mode) => this.settings[SWITCH_OF[mode]]);
  }

  private isOptedIn(): boolean {
    return this.isOnForAny() || this.settings.remoteControl.enabled;
  }

  private servesAny(): boolean {
    return CHAT_MODES.some((mode) => this.serves(mode));
  }

  private servedModes(): ChatMode[] {
    return CHAT_MODES.filter((mode) => this.serves(mode));
  }

  private tellServed(before: readonly ChatMode[]): void {
    const moved = CHAT_MODES.filter((mode) => this.serves(mode) !== before.includes(mode));
    if (moved.length > 0) this.hooks.servedChanged(moved);
  }

  private syncKeys(): void {
    this.broker.revokeWhere((mode) => !this.serves(mode));
  }

  private afterServed(before: readonly ChatMode[]): void {
    this.syncKeys();
    this.tellServed(before);
  }

  private ensureMirrorOpen(): void {
    if (this.closed || this.mirror.isOpen()) return;
    try {
      this.mirror.open();
      this.mirrorOpenFailed = false;
    } catch (error) {
      this.mirrorOpenFailed = true;
      this.lastSyncError = error instanceof Error ? error.message : String(error);
    }
  }

  private async refreshContactsLocked(): Promise<void> {
    if (this.closed) return;
    try {
      const loaded = await loadContactDirectory({
        homeDir: this.opts.paths.homeDir,
        platform: this.platform,
        execFileFn: this.execRead,
      });
      this.contacts = loaded.directory;
      this.permissions = {
        ...this.permissions,
        contactsViaAddressBook: loaded.viaAddressBook,
      };
    } catch {
      // Keep previously loaded directory on transient failures.
    }
  }

  private revokeFdaAccessLocked(): void {
    this.stopWatcher();
    this.mirror.destroyFiles();
    this.remoteControl.disarm();
    this.pendingRemoteArm = false;
    this.lastRawMaxRowId = 0;
    this.lastSyncedFingerprint = null;
    this.contacts = buildContactDirectory([], 'none');
    this.mirrorOpenFailed = false;
    this.lastSyncError = null;
    this.permissions = {
      ...this.permissions,
      contactsViaAddressBook: false,
    };
  }

  private armRemoteControl(): void {
    this.remoteControl.arm(Math.max(this.mirror.lastRowId(), this.lastRawMaxRowId), this.now());
  }

  private probePermissions(): Promise<IMessagePermissions> {
    return probeAllPermissions({
      chatDbPath: this.opts.paths.chatDb,
      automation: this.automation,
      platform: this.platform,
      execFileFn: this.execRead,
      contactsViaAddressBook: this.permissions.contactsViaAddressBook,
      now: this.now(),
    });
  }

  /** Turning iMessage on is the first question when it was off at the start and its settings were not opened. */
  private async probeFirstTimeLocked(): Promise<void> {
    if (this.platform !== 'darwin' || this.permissions.checkedAt !== 0 || !this.isOptedIn()) return;
    this.permissions = await this.probePermissions();
    if (this.permissions.fullDiskAccess !== 'granted') this.revokeFdaAccessLocked();
  }

  private async refreshPermissionsAndSyncLocked(): Promise<void> {
    const prevFda = this.permissions.fullDiskAccess;
    this.permissions = await this.probePermissions();

    if (this.permissions.fullDiskAccess !== 'granted') {
      this.revokeFdaAccessLocked();
      return;
    }

    if (!this.isOptedIn()) {
      this.stopWatcher();
      return;
    }

    const wasOpen = this.mirror.isOpen();
    this.ensureMirrorOpen();
    await this.refreshContactsLocked();
    if (this.mirror.isOpen()) {
      if (prevFda !== 'granted' || !wasOpen) {
        const ok = this.syncMirrorLocked(false);
        if (this.settings.remoteControl.enabled) {
          if (ok) {
            this.pendingRemoteArm = false;
            this.armRemoteControl();
          } else {
            this.remoteControl.disarm();
            this.pendingRemoteArm = true;
          }
        }
      } else {
        this.syncMirrorLocked(true);
      }
    }
    this.ensureWatcherStarted();
  }

  private syncMirrorLocked(ingestRemote: boolean): boolean {
    // `close()` can have ended the contacts read before: that directory must not replace the stored one.
    if (this.closed || !this.mirror.isOpen()) return false;
    try {
      const beforeFp = sourceFilesFingerprint(this.opts.paths.chatDb);
      const result = this.mirror.syncFromChatDb(this.opts.paths.chatDb, this.contacts, this.opts.paths.homeDir);
      const afterFp = sourceFilesFingerprint(this.opts.paths.chatDb);
      this.lastSyncError = null;
      this.lastRawMaxRowId = result.rawMaxRowId;
      this.lastSyncedFingerprint =
        beforeFp !== null && afterFp !== null && (beforeFp === afterFp || isEmptyWalInitOnly(beforeFp, afterFp))
          ? afterFp
          : null;
      if (this.settings.remoteControl.enabled && (this.pendingRemoteArm || result.sourceReplaced)) {
        // Catch-up sync after an earlier failure or replaced `chat.db`: arm watermark strictly after synced rows and do NOT execute catch-up messages.
        this.pendingRemoteArm = false;
        this.armRemoteControl();
        return true;
      }
      if (ingestRemote && result.newMessages.length > 0 && this.settings.remoteControl.enabled) {
        this.remoteControl.ingest(
          result.newMessages,
          (guid) => (this.mirror.isOpen() ? this.mirror.getChatByGuid(guid) : null),
          this.settings.remoteControl,
        );
      }
      return true;
    } catch (error) {
      this.lastSyncedFingerprint = null;
      this.lastSyncError = error instanceof Error ? error.message : String(error);
      return false;
    }
  }

  private probeLiveFullDiskAccess(openMirror = false): IMessageErrorCode | null {
    if (this.closed || this.platform !== 'darwin') return 'unavailable';
    const prevFda = this.permissions.fullDiskAccess;
    const wasMirrorOpen = this.mirror.isOpen();
    const fda = probeFullDiskAccess(this.opts.paths.chatDb);
    if (fda === 'granted') {
      if (prevFda !== 'granted') {
        const beforeServed = this.servedModes();
        this.permissions = { ...this.permissions, fullDiskAccess: fda };
        if (openMirror) this.ensureMirrorOpen();
        this.afterServed(beforeServed);
        this.hooks.stateChanged();
        return openMirror && !this.mirror.isOpen() ? 'imessage-error' : null;
      }
      if (openMirror && !wasMirrorOpen) {
        this.ensureMirrorOpen();
        if (!this.mirror.isOpen()) return 'imessage-error';
        this.hooks.stateChanged();
      }
      return null;
    }
    const beforeServed = this.servedModes();
    this.permissions = { ...this.permissions, fullDiskAccess: fda };
    this.revokeFdaAccessLocked();
    this.afterServed(beforeServed);
    this.hooks.stateChanged();
    return fda === 'unavailable' ? 'unavailable' : 'needs-permissions';
  }

  /** Re-probes Full Disk Access live via `O_RDONLY` on `chat.db` and checks current remote-control policy. */
  private checkLiveRemoteAuthorization(chatGuid: string): boolean {
    if (
      this.closed ||
      this.platform !== 'darwin' ||
      this.permissions.fullDiskAccess !== 'granted' ||
      !this.mirror.isOpen()
    ) {
      return false;
    }
    if (this.probeLiveFullDiskAccess(false) !== null) return false;
    if (!this.mirror.isOpen()) return false;
    try {
      return isChatAuthorizedByPolicy(chatGuid, this.mirror.getChatByGuid(chatGuid), this.settings.remoteControl)
        .authorized;
    } catch {
      return false;
    }
  }

  private ensureSyncedForRead(): Promise<IMessageErrorCode | null> {
    return this.exclusive(async (): Promise<IMessageErrorCode | null> => {
      if (this.closed || this.platform !== 'darwin') return 'unavailable';
      const beforeServed = this.servedModes();
      const fda = probeFullDiskAccess(this.opts.paths.chatDb);
      const fdaChanged = fda !== this.permissions.fullDiskAccess;
      if (fdaChanged) {
        this.permissions = { ...this.permissions, fullDiskAccess: fda };
      }
      if (fda === 'unavailable') {
        this.revokeFdaAccessLocked();
        this.afterServed(beforeServed);
        this.hooks.stateChanged();
        return 'unavailable';
      }
      if (fda !== 'granted') {
        this.revokeFdaAccessLocked();
        this.afterServed(beforeServed);
        this.hooks.stateChanged();
        return 'needs-permissions';
      }
      const wasOpen = this.mirror.isOpen();
      if (wasOpen && !fdaChanged && this.lastSyncedFingerprint !== null) {
        const currentFp = sourceFilesFingerprint(this.opts.paths.chatDb);
        if (currentFp !== null && currentFp === this.lastSyncedFingerprint) {
          return null;
        }
      }
      const beforeState = this.stateFingerprint();
      this.ensureMirrorOpen();
      if (!this.mirror.isOpen()) {
        if (fdaChanged || this.stateFingerprint() !== beforeState) this.hooks.stateChanged();
        return 'imessage-error';
      }
      const synced = this.syncMirrorLocked(true);
      if (!synced) {
        const postFda = probeFullDiskAccess(this.opts.paths.chatDb);
        if (postFda !== this.permissions.fullDiskAccess) {
          this.permissions = { ...this.permissions, fullDiskAccess: postFda };
        }
        if (postFda === 'unavailable') {
          this.revokeFdaAccessLocked();
          this.afterServed(beforeServed);
          this.hooks.stateChanged();
          return 'unavailable';
        }
        if (postFda !== 'granted') {
          this.revokeFdaAccessLocked();
          this.afterServed(beforeServed);
          this.hooks.stateChanged();
          return 'needs-permissions';
        }
        if (fdaChanged || this.stateFingerprint() !== beforeState) this.hooks.stateChanged();
        return 'imessage-error';
      }
      if (fdaChanged || this.stateFingerprint() !== beforeState) this.hooks.stateChanged();
      return null;
    });
  }

  private ensureWatcherStarted(): void {
    if (this.closed || this.platform !== 'darwin') return;
    if (this.watcher !== null && this.watcher.isWatching()) return;
    this.stopWatcher();
    const watcher = new IMessageWalWatcher({
      chatDbPath: this.opts.paths.chatDb,
      debounceMs: this.opts.syncDebounceMs ?? DEFAULT_WATCH_DEBOUNCE_MS,
      fallbackIntervalMs: this.opts.fallbackSweepMs ?? DEFAULT_WATCH_FALLBACK_MS,
      onChange: () => this.onWatcherChange(),
      onError: (error) => {
        this.lastSyncError = error.message;
        this.hooks.stateChanged();
      },
    });
    watcher.start();
    this.watcher = watcher;
  }

  private stopWatcher(): void {
    if (this.watcher !== null) {
      this.watcher.stop();
      this.watcher = null;
    }
  }

  private onWatcherChange(): void {
    if (this.closed || this.watcherSyncQueued) return;
    this.watcherSyncQueued = true;
    void this.exclusive(async () => {
      this.watcherSyncQueued = false;
      if (this.closed || this.platform !== 'darwin' || !this.mirror.isOpen()) return;
      const beforeServed = this.servedModes();
      const beforeState = this.stateFingerprint();
      const fda = probeFullDiskAccess(this.opts.paths.chatDb);
      if (fda !== 'granted') {
        this.permissions = { ...this.permissions, fullDiskAccess: fda };
        this.revokeFdaAccessLocked();
        this.afterServed(beforeServed);
        this.hooks.stateChanged();
        return;
      }
      this.syncMirrorLocked(true);
      if (this.stateFingerprint() !== beforeState) this.hooks.stateChanged();
    }).catch(() => {});
  }

  private async refreshAutomationPermission(): Promise<void> {
    if (this.closed || this.platform !== 'darwin') return;
    try {
      const res = await this.automation.probe();
      this.permissions = {
        ...this.permissions,
        automation: res.status === 'unavailable' ? 'denied' : res.status,
        messagesAppRunning: res.messagesAppRunning,
        checkedAt: this.now(),
      };
      this.hooks.stateChanged();
    } catch {
      // Best-effort refresh; never mask the caller's send error.
    }
  }

  private get outboxManifestPath(): string {
    return this.opts.paths.outboxManifest ?? join(dirname(this.opts.paths.mirrorDb), 'outbox-manifest.json');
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
