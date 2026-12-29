/**
 * Local SQLite FTS5 mirror (`~/.mlx-node/chat/imessage/mirror.sqlite`) of macOS `chat.db` + resolved Contacts.
 *
 * Keeps an incrementally synced copy of chats, messages, attachments, and contact names so Portato's search,
 * history, target resolution, and UI queries never hold locks on `~/Library/Messages/chat.db`.
 *
 * Zero regular expressions.
 */

import { chmodSync, closeSync, existsSync, mkdirSync, openSync, unlinkSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { DatabaseSync, type SQLInputValue } from 'node:sqlite';

import { type ChatDbMessageRow, type ChatDbSyncSnapshot, readSyncSnapshot } from './chatdb.js';
import { buildContactDirectory, type ContactDirectory, type ContactEntry } from './contacts.js';
import {
  buildFtsQuery,
  canonicalHandlesEqual,
  handlesMatch,
  isChatGuid,
  isSelfChatCandidate,
  normalizeHandle,
  normalizePhone,
  stripAccountLoginPrefix,
} from './normalize.js';
import type {
  IMessageAttachmentInfo,
  IMessageChatParticipant,
  IMessageChatSummary,
  IMessageDetectedSelfChat,
  IMessageMirroredMessage,
  IMessageSyncStats,
} from './types.js';

export const SCHEMA_VERSION = 2;
const SYNC_BATCH_SIZE = 500;
const PREVIEW_MAX_CHARS = 160;
const SNIPPET_MAX_CHARS = 180;
const GROUP_MEMBER_PREVIEW_MAX = 4;

export interface ResolvedIMessageTarget {
  chatGuid: string | null;
  handle: string | null;
  displayName: string | null;
  service: string | null;
  isGroup: boolean;
}

export interface IMessageOwner {
  name: string | null;
  handles: string[];
}

/** The words that name the Mac owner as a recipient. */
function isOwnerWord(target: string): boolean {
  const lower = target.toLowerCase();
  return lower === 'me' || lower === 'myself';
}

export interface IMessageSearchResult {
  message: IMessageMirroredMessage;
  chatName: string;
  snippet: string;
}

export interface IMessageSyncResult {
  newMessages: IMessageMirroredMessage[];
  updatedMessages: IMessageMirroredMessage[];
  stats: IMessageSyncStats;
  sourceReplaced: boolean;
  rawMaxRowId: number;
}

/** Default path for the local mirror SQLite database (`~/.mlx-node/chat/imessage/mirror.sqlite`). */
export function defaultMirrorPath(chatRoot?: string): string {
  if (chatRoot !== undefined && chatRoot !== '') {
    return join(chatRoot, 'imessage', 'mirror.sqlite');
  }
  return join(homedir(), '.mlx-node', 'chat', 'imessage', 'mirror.sqlite');
}

function clampLimit(value: number | undefined, fallback: number, max: number): number {
  if (value === undefined || !Number.isFinite(value)) return fallback;
  return Math.max(1, Math.min(max, Math.trunc(value)));
}

function singleLine(text: string): string {
  let out = '';
  let inSpace = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    const c = ch.charCodeAt(0);
    if (c === 10 || c === 13 || c === 9 || c === 32 || c === 0x2028 || c === 0x2029) {
      if (out !== '') inSpace = true;
    } else {
      if (inSpace) {
        out += ' ';
        inSpace = false;
      }
      out += ch;
    }
  }
  return out;
}

function truncateText(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, Math.max(1, maxChars - 1))}…`;
}

function previewForMessage(text: string, isRetracted: boolean, hasAttachments: boolean): string {
  if (isRetracted) return '[Message unsent]';
  const clean = singleLine(text);
  if (clean !== '') return truncateText(clean, PREVIEW_MAX_CHARS);
  if (hasAttachments) return '[Attachment]';
  return '';
}

function extractQueryTerms(raw: string): string[] {
  const terms: string[] = [];
  let current = '';
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i]!;
    const c = ch.charCodeAt(0);
    if (c === 32 || c === 9 || c === 10 || c === 13 || ch === '"') {
      if (current !== '') {
        terms.push(current.toLowerCase());
        current = '';
      }
    } else {
      current += ch;
    }
  }
  if (current !== '') terms.push(current.toLowerCase());
  return terms;
}

function buildSnippet(text: string, isRetracted: boolean, hasAttachments: boolean, rawQuery: string): string {
  const clean = singleLine(text);
  if (clean === '') {
    if (isRetracted) return '[Message unsent]';
    if (hasAttachments) return '[Attachment]';
    return '';
  }
  if (clean.length <= SNIPPET_MAX_CHARS) return clean;

  const lower = clean.toLowerCase();
  const terms = extractQueryTerms(rawQuery);
  let matchPos = -1;
  for (const term of terms) {
    const pos = lower.indexOf(term);
    if (pos !== -1 && (matchPos === -1 || pos < matchPos)) {
      matchPos = pos;
    }
  }

  if (matchPos === -1 || matchPos < Math.trunc(SNIPPET_MAX_CHARS / 3)) {
    return `${clean.slice(0, SNIPPET_MAX_CHARS - 1)}…`;
  }

  const start = Math.max(0, matchPos - 48);
  const end = Math.min(clean.length, start + SNIPPET_MAX_CHARS - 2);
  const prefix = start > 0 ? '…' : '';
  const suffix = end < clean.length ? '…' : '';
  return `${prefix}${clean.slice(start, end)}${suffix}`;
}

function computeChatDisplay(
  rawDisplayName: string,
  isGroup: boolean,
  identifier: string,
  rawParticipants: readonly string[],
  directory: ContactDirectory,
): { displayName: string; participants: IMessageChatParticipant[] } {
  const participants: IMessageChatParticipant[] = rawParticipants.map((handle) => ({
    handle,
    displayName: directory.resolveHandle(handle),
  }));

  const explicit = rawDisplayName.trim();
  if (explicit !== '') {
    return { displayName: explicit, participants };
  }

  if (!isGroup) {
    const resolved =
      directory.resolveHandle(identifier) ??
      participants.find((p) => p.displayName !== null)?.displayName ??
      identifier;
    return { displayName: resolved, participants };
  }

  if (participants.length > 0) {
    const labels = participants.map((p) => p.displayName ?? p.handle);
    if (labels.length <= 4) {
      return { displayName: labels.join(', '), participants };
    }
    return { displayName: `${labels.slice(0, 4).join(', ')} +${labels.length - 4}`, participants };
  }

  return { displayName: identifier, participants };
}

function contactsEqual(a: readonly ContactEntry[], b: readonly ContactEntry[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const ea = a[i]!;
    const eb = b[i]!;
    if (ea.displayName !== eb.displayName) return false;
    if (ea.phones.length !== eb.phones.length || ea.emails.length !== eb.emails.length) return false;
    for (let j = 0; j < ea.phones.length; j++) {
      if (ea.phones[j] !== eb.phones[j]) return false;
    }
    for (let j = 0; j < ea.emails.length; j++) {
      if (ea.emails[j] !== eb.emails[j]) return false;
    }
  }
  return true;
}

function parseJsonArray<T>(raw: unknown): T[] {
  if (typeof raw !== 'string' || raw === '') return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as T[]) : [];
  } catch {
    return [];
  }
}

function looksLikeEmail(value: string): boolean {
  const at = value.indexOf('@');
  if (at <= 0 || at === value.length - 1) return false;
  if (value.indexOf('@', at + 1) !== -1) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 32) return false;
  }
  return value.slice(at + 1).includes('.');
}

function toStr(val: unknown, fallback = ''): string {
  return typeof val === 'string' ? val : fallback;
}

function parseStoredBigInt(val: unknown): bigint {
  if (typeof val === 'bigint') return val;
  if (typeof val === 'number' && Number.isFinite(val)) return BigInt(Math.trunc(val));
  if (typeof val === 'string') {
    const trimmed = val.trim();
    if (trimmed === '' || trimmed === '0') return 0n;
    try {
      return BigInt(trimmed);
    } catch {
      return 0n;
    }
  }
  return 0n;
}

function formatGroupTargetDisplayName(group: IMessageChatSummary): string | null {
  const base = group.displayName.trim();
  const memberLabels: string[] = [];
  for (const participant of group.participants) {
    const label =
      participant.displayName !== null && participant.displayName.trim() !== ''
        ? participant.displayName.trim()
        : participant.handle.trim();
    if (label !== '') memberLabels.push(label);
  }
  if (memberLabels.length === 0) {
    return base || null;
  }
  const preview =
    memberLabels.length <= GROUP_MEMBER_PREVIEW_MAX
      ? memberLabels.join(', ')
      : `${memberLabels.slice(0, GROUP_MEMBER_PREVIEW_MAX).join(', ')} +${memberLabels.length - GROUP_MEMBER_PREVIEW_MAX} more`;
  return base !== '' ? `${base} (group: ${preview})` : `(group: ${preview})`;
}

function mapChatRow(row: Record<string, unknown>): IMessageChatSummary {
  return {
    guid: toStr(row.guid),
    identifier: toStr(row.identifier),
    displayName: toStr(row.display_name),
    service: toStr(row.service, 'iMessage'),
    isGroup: Number(row.is_group ?? 0) !== 0,
    isSelfChat: Number(row.is_self_chat ?? 0) !== 0,
    participants: parseJsonArray<IMessageChatParticipant>(row.participants_json),
    lastMessageAt: Number(row.last_message_at ?? 0),
    lastMessagePreview: toStr(row.last_message_preview),
    messageCount: Number(row.message_count ?? 0),
  };
}

function mapMessageRow(row: Record<string, unknown>): IMessageMirroredMessage {
  return {
    rowid: Number(row.rowid ?? 0),
    guid: toStr(row.guid),
    chatGuid: toStr(row.chat_guid),
    senderHandle: toStr(row.sender_handle),
    senderName: typeof row.sender_name === 'string' && row.sender_name !== '' ? row.sender_name : null,
    isFromMe: Number(row.is_from_me ?? 0) !== 0,
    dateMs: Number(row.date_ms ?? 0),
    text: toStr(row.text),
    isEdited: Number(row.is_edited ?? 0) !== 0,
    isRetracted: Number(row.is_retracted ?? 0) !== 0,
    threadOriginatorGuid:
      typeof row.thread_originator_guid === 'string' && row.thread_originator_guid !== ''
        ? row.thread_originator_guid
        : null,
    service: toStr(row.service, 'iMessage'),
    attachments: parseJsonArray<IMessageAttachmentInfo>(row.attachments_json),
  };
}

function stripAttachmentRowId(attachments: ChatDbMessageRow['attachments']): IMessageAttachmentInfo[] {
  return attachments.map((a) => ({
    guid: a.guid,
    filename: a.filename,
    resolvedPath: a.resolvedPath,
    transferName: a.transferName,
    mimeType: a.mimeType,
    uti: a.uti,
    totalBytes: a.totalBytes,
    isSticker: a.isSticker,
    kind: a.kind,
  }));
}

function shouldPreferSyncRow(prev: ChatDbMessageRow, candidate: ChatDbMessageRow): boolean {
  if (candidate.isRetracted && !prev.isRetracted) return true;
  if (prev.isRetracted && !candidate.isRetracted) return false;
  if (candidate.dateRetractedRaw > prev.dateRetractedRaw) return true;
  if (candidate.dateEditedRaw > prev.dateEditedRaw) return true;
  return false;
}

/**
 * Merges `newRows` and `updatedRows` from a sync snapshot by `rowid`, keeping the newer or retracted state whenever
 * the same row appears in both lists so a retraction or edit can never be dropped while advancing watermarks.
 */
export function mergeSyncMessageRows(
  newRows: readonly ChatDbMessageRow[],
  updatedRows: readonly ChatDbMessageRow[],
): { mergedNew: ChatDbMessageRow[]; mergedUpdated: ChatDbMessageRow[] } {
  const newByRowId = new Map<number, ChatDbMessageRow>();
  const newOrder: number[] = [];
  for (const row of newRows) {
    const prev = newByRowId.get(row.rowid);
    if (prev === undefined) {
      newByRowId.set(row.rowid, row);
      newOrder.push(row.rowid);
    } else if (shouldPreferSyncRow(prev, row)) {
      newByRowId.set(row.rowid, row);
    }
  }

  const updatedByRowId = new Map<number, ChatDbMessageRow>();
  const updatedOrder: number[] = [];
  for (const row of updatedRows) {
    const existingNew = newByRowId.get(row.rowid);
    if (existingNew !== undefined) {
      if (shouldPreferSyncRow(existingNew, row)) {
        newByRowId.set(row.rowid, row);
      }
      continue;
    }
    const prevUpdated = updatedByRowId.get(row.rowid);
    if (prevUpdated === undefined) {
      updatedByRowId.set(row.rowid, row);
      updatedOrder.push(row.rowid);
    } else if (shouldPreferSyncRow(prevUpdated, row)) {
      updatedByRowId.set(row.rowid, row);
    }
  }

  return {
    mergedNew: newOrder.map((id) => newByRowId.get(id)!),
    mergedUpdated: updatedOrder.map((id) => updatedByRowId.get(id)!),
  };
}

export class IMessageMirror {
  readonly #dbPath: string;
  #db: DatabaseSync | null = null;
  #directory: ContactDirectory = buildContactDirectory([], 'none');

  constructor(dbPath: string = defaultMirrorPath()) {
    this.#dbPath = dbPath;
  }

  open(): void {
    if (this.#db !== null) return;

    if (this.#dbPath !== ':memory:') {
      const dir = dirname(this.#dbPath);
      mkdirSync(dir, { recursive: true, mode: 0o700 });
      chmodSync(dir, 0o700);
      if (!existsSync(this.#dbPath)) {
        try {
          closeSync(openSync(this.#dbPath, 'wx', 0o600));
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
        }
      }
      chmodSync(this.#dbPath, 0o600);
    }

    const db = new DatabaseSync(this.#dbPath, { timeout: 5000 });
    try {
      db.exec('PRAGMA journal_mode = WAL;');
      db.exec('PRAGMA busy_timeout = 5000;');
      db.exec('PRAGMA secure_delete = ON;');
      db.exec('PRAGMA synchronous = NORMAL;');
      db.exec('PRAGMA trusted_schema = OFF;');

      this.#ensureSchema(db);
      this.#db = db;
      this.#loadStoredContacts();
    } catch (error) {
      try {
        db.close();
      } catch {
        // Ignore close failures on startup error.
      }
      throw error;
    }
  }

  close(): void {
    if (this.#db === null) return;
    try {
      this.#db.close();
    } finally {
      this.#db = null;
    }
  }

  /** Closes the mirror database and deletes `mirror.sqlite`, `-wal`, and `-shm` from disk. */
  destroyFiles(): void {
    this.close();
    this.#directory = buildContactDirectory([], 'none');
    if (this.#dbPath === ':memory:') return;
    for (const filePath of [this.#dbPath, `${this.#dbPath}-wal`, `${this.#dbPath}-shm`]) {
      try {
        unlinkSync(filePath);
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
          // Best-effort cleanup; ignore non-ENOENT unlink failures while revoking access.
        }
      }
    }
  }

  isOpen(): boolean {
    return this.#db !== null;
  }

  /** Returns the set of all mirrored message `rowid` values currently stored in `messages`. */
  mirroredRowIds(): Set<number> {
    const db = this.#requireDb();
    return this.#readMirroredSyncState(db).rowIds;
  }

  /** Returns the per-message `(edited, retracted)` raw Apple timestamps stored in `messages`. */
  mirroredEditState(): Map<number, { edited: bigint; retracted: bigint }> {
    const db = this.#requireDb();
    return this.#readMirroredSyncState(db).editState;
  }

  /** Refreshes the persisted `contacts` table and re-indexes `messages_fts` whenever any display name changed. */
  upsertContacts(directory: ContactDirectory): void {
    const db = this.#requireDb();
    const incoming = directory.entries();
    const unchanged = contactsEqual(this.#directory.entries(), incoming);
    this.#directory = directory;
    if (unchanged && this.#storedContactCount(db) === incoming.length) {
      return;
    }

    this.#inTransaction(db, () => {
      db.exec('DELETE FROM contacts');
      const insertContact = db.prepare(
        'INSERT INTO contacts (display_name, phones_json, emails_json) VALUES (?, ?, ?)',
      );
      for (const entry of incoming) {
        insertContact.run(entry.displayName, JSON.stringify(entry.phones), JSON.stringify(entry.emails));
      }

      const chatNameByGuid = new Map<string, string>();
      let namesChanged = false;

      const chatRows = db
        .prepare('SELECT guid, identifier, raw_display_name, display_name, is_group, participants_json FROM chats')
        .all() as Array<Record<string, unknown>>;
      const updateChat = db.prepare('UPDATE chats SET display_name = ?, participants_json = ? WHERE guid = ?');

      for (const row of chatRows) {
        const guid = toStr(row.guid);
        const identifier = toStr(row.identifier);
        const rawDisplayName = toStr(row.raw_display_name);
        const oldDisplayName = toStr(row.display_name);
        const isGroup = Number(row.is_group ?? 0) !== 0;
        const oldParticipants = parseJsonArray<IMessageChatParticipant>(row.participants_json);
        const rawHandles = oldParticipants.map((p) => p.handle);
        const computed = computeChatDisplay(rawDisplayName, isGroup, identifier, rawHandles, directory);
        const nextJson = JSON.stringify(computed.participants);

        chatNameByGuid.set(guid, computed.displayName);
        if (computed.displayName !== oldDisplayName || nextJson !== toStr(row.participants_json)) {
          updateChat.run(computed.displayName, nextJson, guid);
          if (computed.displayName !== oldDisplayName) namesChanged = true;
        }
      }

      const msgRows = db
        .prepare(
          'SELECT rowid, chat_guid, sender_handle, sender_name, fts_sender_name, fts_chat_name, is_from_me FROM messages',
        )
        .all() as Array<Record<string, unknown>>;
      const updateMsg = db.prepare(
        'UPDATE messages SET sender_name = ?, fts_sender_name = ?, fts_chat_name = ? WHERE rowid = ?',
      );

      for (const row of msgRows) {
        const rowid = Number(row.rowid ?? 0);
        const chatGuid = toStr(row.chat_guid);
        const senderHandle = toStr(row.sender_handle);
        const isFromMe = Number(row.is_from_me ?? 0) !== 0;
        const nextSenderName = isFromMe ? null : directory.resolveHandle(senderHandle);
        const nextFtsSender = nextSenderName ?? '';
        const nextFtsChat = chatNameByGuid.get(chatGuid) ?? '';
        const oldSenderName = typeof row.sender_name === 'string' && row.sender_name !== '' ? row.sender_name : null;
        const oldFtsSender = toStr(row.fts_sender_name);
        const oldFtsChat = toStr(row.fts_chat_name);

        if (nextSenderName !== oldSenderName || nextFtsSender !== oldFtsSender || nextFtsChat !== oldFtsChat) {
          updateMsg.run(nextSenderName, nextFtsSender, nextFtsChat, rowid);
          if (nextFtsSender !== oldFtsSender || nextFtsChat !== oldFtsChat) namesChanged = true;
        }
      }

      if (namesChanged) {
        this.#rebuildFts(db);
      }
    });
  }

  /**
   * Incrementally syncs chats, missing linked messages (including late `chat_message_join` linkages), and
   * per-message edited/retracted state changes from a single consistent read-only `chat.db` WAL snapshot into the
   * local FTS5 mirror.
   */
  syncFromChatDb(chatDbPath: string, directory: ContactDirectory, homeDir?: string): IMessageSyncResult {
    const db = this.#requireDb();
    this.upsertContacts(directory);

    const cursorRowId = this.lastRowId();
    const initialEditedRaw = this.#getMetaBigInt(db, 'last_edited_raw');
    const initialRetractedRaw = this.#getMetaBigInt(db, 'last_retracted_raw');
    const previousSourceKey = this.#getMeta(db, 'source_key');
    const previousAnchorGuid = this.#getMeta(db, 'anchor_guid');
    const { rowIds: mirroredRowIds, editState: mirroredEditState } = this.#readMirroredSyncState(db);

    const snapshot = readSyncSnapshot(chatDbPath, {
      afterRowId: cursorRowId,
      afterEditedRaw: initialEditedRaw,
      afterRetractedRaw: initialRetractedRaw,
      mirroredRowIds,
      mirroredEditState,
      previousSourceKey,
      anchorRowId: cursorRowId,
      anchorGuid: previousAnchorGuid,
      batchLimit: SYNC_BATCH_SIZE,
      homeDir,
    });

    return this.applySyncSnapshot(snapshot, directory);
  }

  /**
   * Applies a pre-read `chat.db` sync snapshot into the local FTS5 mirror in a single transaction,
   * reconciling deleted chats/messages or replaced source databases, merging any overlapping rows by keeping
   * the newer/retracted state, and advancing watermarks strictly from applied rows.
   */
  applySyncSnapshot(snapshot: ChatDbSyncSnapshot, directory: ContactDirectory): IMessageSyncResult {
    const db = this.#requireDb();
    this.upsertContacts(directory);

    const initialRowId = this.lastRowId();
    const initialEditedRaw = this.#getMetaBigInt(db, 'last_edited_raw');
    const initialRetractedRaw = this.#getMetaBigInt(db, 'last_retracted_raw');
    const storedSourceKey = this.#getMeta(db, 'source_key');
    const isSourceReplaced =
      snapshot.sourceReplaced ||
      snapshot.maxRowId < initialRowId ||
      (storedSourceKey !== null &&
        storedSourceKey !== '' &&
        snapshot.sourceKey !== '' &&
        storedSourceKey !== snapshot.sourceKey);
    const { mergedNew, mergedUpdated } = mergeSyncMessageRows(snapshot.newRows, snapshot.updatedRows);

    const newMessages: IMessageMirroredMessage[] = [];
    const updatedMessages: IMessageMirroredMessage[] = [];

    this.#inTransaction(db, () => {
      const deleteFtsRow = db.prepare(
        "INSERT INTO messages_fts(messages_fts, rowid, text, sender_name, chat_name) VALUES('delete', ?, ?, ?, ?)",
      );

      let effectiveInitialRowId = initialRowId;
      let effectiveInitialEditedRaw = initialEditedRaw;
      let effectiveInitialRetractedRaw = initialRetractedRaw;

      if (isSourceReplaced) {
        db.exec('DELETE FROM chats;');
        db.exec('DELETE FROM messages;');
        db.exec("INSERT INTO messages_fts(messages_fts) VALUES('delete-all');");
        effectiveInitialRowId = 0;
        effectiveInitialEditedRaw = 0n;
        effectiveInitialRetractedRaw = 0n;
      } else {
        // Reconcile messages deleted from source `chat.db` (purging contentless FTS5 entries cleanly).
        const existingMsgRows = db
          .prepare('SELECT rowid, text, fts_sender_name, fts_chat_name FROM messages')
          .all() as Array<Record<string, unknown>>;
        const deleteMsgStmt = db.prepare('DELETE FROM messages WHERE rowid = ?');
        for (const row of existingMsgRows) {
          const rowid = Number(row.rowid ?? 0);
          if (!snapshot.presentMessageRowIds.has(rowid)) {
            deleteFtsRow.run(rowid, toStr(row.text), toStr(row.fts_sender_name), toStr(row.fts_chat_name));
            deleteMsgStmt.run(rowid);
          }
        }
      }

      const existingChatNames = new Map<string, string>();
      const existingChatRows = db.prepare('SELECT guid, display_name FROM chats').all() as Array<
        Record<string, unknown>
      >;
      const deleteChatStmt = db.prepare('DELETE FROM chats WHERE guid = ?');
      for (const row of existingChatRows) {
        const guid = toStr(row.guid);
        if (!isSourceReplaced && !snapshot.presentChatGuids.has(guid)) {
          deleteChatStmt.run(guid);
        } else {
          existingChatNames.set(guid, toStr(row.display_name));
        }
      }

      const upsertChatStmt = db.prepare(`
        INSERT INTO chats (
          guid, identifier, raw_display_name, display_name, service, account_login, is_group, is_self_chat, participants_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(guid) DO UPDATE SET
          identifier = excluded.identifier,
          raw_display_name = excluded.raw_display_name,
          display_name = excluded.display_name,
          service = excluded.service,
          account_login = excluded.account_login,
          is_group = excluded.is_group,
          is_self_chat = excluded.is_self_chat,
          participants_json = excluded.participants_json
      `);

      const chatNameByGuid = new Map<string, string>(existingChatNames);
      const renamedChats: Array<{ guid: string; nextName: string }> = [];

      // Collect every verified owner alias from chat.account_login across the Mac's chats so cross-alias
      // Self-chats (e.g. identifier = phone number while that row's account_login = Apple ID email) are detected.
      const ownerHandles: string[] = [];
      const seenOwners = new Set<string>();
      for (const chat of snapshot.chats) {
        const owner = stripAccountLoginPrefix(chat.accountLogin);
        if (owner === null) continue;
        const norm = normalizeHandle(owner);
        if (norm !== '' && !seenOwners.has(norm)) {
          seenOwners.add(norm);
          ownerHandles.push(owner);
        }
      }

      for (const chat of snapshot.chats) {
        const computed = computeChatDisplay(
          chat.displayName,
          chat.isGroup,
          chat.identifier,
          chat.participants,
          directory,
        );
        const selfChat = isSelfChatCandidate({
          isGroup: chat.isGroup,
          identifier: chat.identifier,
          accountLogin: chat.accountLogin,
          participants: chat.participants,
          ownerHandles,
        });
        upsertChatStmt.run(
          chat.guid,
          chat.identifier,
          chat.displayName,
          computed.displayName,
          chat.service,
          chat.accountLogin,
          chat.isGroup ? 1 : 0,
          selfChat ? 1 : 0,
          JSON.stringify(computed.participants),
        );
        const prevName = existingChatNames.get(chat.guid);
        chatNameByGuid.set(chat.guid, computed.displayName);
        if (prevName !== undefined && prevName !== computed.displayName) {
          renamedChats.push({ guid: chat.guid, nextName: computed.displayName });
        }
      }

      const selectOldMsg = db.prepare('SELECT text, fts_sender_name, fts_chat_name FROM messages WHERE rowid = ?');
      const insertFtsRow = db.prepare(
        'INSERT INTO messages_fts(rowid, text, sender_name, chat_name) VALUES (?, ?, ?, ?)',
      );
      const upsertMsgStmt = db.prepare(`
        INSERT INTO messages (
          rowid, guid, chat_guid, sender_handle, sender_name, fts_sender_name, fts_chat_name,
          is_from_me, date_ms, text, is_edited, is_retracted, date_edited_raw, date_retracted_raw,
          thread_originator_guid, service, attachments_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(rowid) DO UPDATE SET
          guid = excluded.guid,
          chat_guid = excluded.chat_guid,
          sender_handle = excluded.sender_handle,
          sender_name = excluded.sender_name,
          fts_sender_name = excluded.fts_sender_name,
          fts_chat_name = excluded.fts_chat_name,
          is_from_me = excluded.is_from_me,
          date_ms = excluded.date_ms,
          text = excluded.text,
          is_edited = excluded.is_edited,
          is_retracted = excluded.is_retracted,
          date_edited_raw = excluded.date_edited_raw,
          date_retracted_raw = excluded.date_retracted_raw,
          thread_originator_guid = excluded.thread_originator_guid,
          service = excluded.service,
          attachments_json = excluded.attachments_json
      `);

      let maxAppliedRowId = isSourceReplaced ? snapshot.maxRowId : Math.max(effectiveInitialRowId, snapshot.maxRowId);
      let maxAppliedEditedRaw = effectiveInitialEditedRaw;
      let maxAppliedRetractedRaw = effectiveInitialRetractedRaw;

      const applyMessage = (raw: ChatDbMessageRow): IMessageMirroredMessage => {
        const senderName = raw.isFromMe ? null : directory.resolveHandle(raw.senderHandle);
        const ftsSenderName = senderName ?? '';
        const ftsChatName = chatNameByGuid.get(raw.chatGuid) ?? '';
        const attachments = stripAttachmentRowId(raw.attachments);
        const effectiveText = raw.isRetracted ? '' : raw.text;

        const existing = selectOldMsg.get(raw.rowid) as Record<string, unknown> | undefined;
        if (existing !== undefined) {
          deleteFtsRow.run(
            raw.rowid,
            toStr(existing.text),
            toStr(existing.fts_sender_name),
            toStr(existing.fts_chat_name),
          );
        }

        upsertMsgStmt.run(
          raw.rowid,
          raw.guid,
          raw.chatGuid,
          raw.senderHandle,
          senderName,
          ftsSenderName,
          ftsChatName,
          raw.isFromMe ? 1 : 0,
          raw.dateMs,
          effectiveText,
          raw.isEdited ? 1 : 0,
          raw.isRetracted ? 1 : 0,
          raw.dateEditedRaw.toString(),
          raw.dateRetractedRaw.toString(),
          raw.threadOriginatorGuid,
          raw.service,
          JSON.stringify(attachments),
        );
        insertFtsRow.run(raw.rowid, effectiveText, ftsSenderName, ftsChatName);

        if (raw.rowid > maxAppliedRowId) maxAppliedRowId = raw.rowid;
        if (raw.dateEditedRaw > maxAppliedEditedRaw) maxAppliedEditedRaw = raw.dateEditedRaw;
        if (raw.dateRetractedRaw > maxAppliedRetractedRaw) maxAppliedRetractedRaw = raw.dateRetractedRaw;

        return {
          rowid: raw.rowid,
          guid: raw.guid,
          chatGuid: raw.chatGuid,
          senderHandle: raw.senderHandle,
          senderName,
          isFromMe: raw.isFromMe,
          dateMs: raw.dateMs,
          text: effectiveText,
          isEdited: raw.isEdited,
          isRetracted: raw.isRetracted,
          threadOriginatorGuid: raw.threadOriginatorGuid,
          service: raw.service,
          attachments,
        };
      };

      for (const raw of mergedNew) {
        newMessages.push(applyMessage(raw));
      }
      for (const raw of mergedUpdated) {
        updatedMessages.push(applyMessage(raw));
      }

      if (renamedChats.length > 0) {
        const updateChatNameOnMsgs = db.prepare('UPDATE messages SET fts_chat_name = ? WHERE chat_guid = ?');
        for (const item of renamedChats) {
          updateChatNameOnMsgs.run(item.nextName, item.guid);
        }
        this.#rebuildFts(db);
      }

      this.#refreshChatSummaries(db);

      this.#setMeta(db, 'last_rowid', String(maxAppliedRowId));
      this.#setMeta(db, 'last_edited_raw', maxAppliedEditedRaw.toString());
      this.#setMeta(db, 'last_retracted_raw', maxAppliedRetractedRaw.toString());
      this.#setMeta(db, 'source_key', snapshot.sourceKey);
      let nextAnchorGuid: string | null = null;
      if (maxAppliedRowId === snapshot.maxRowId && snapshot.maxRowGuid !== undefined) {
        nextAnchorGuid = snapshot.maxRowGuid !== null && snapshot.maxRowGuid !== '' ? snapshot.maxRowGuid : null;
      } else if (maxAppliedRowId > 0) {
        const anchorRow = db.prepare('SELECT guid FROM messages WHERE rowid = ?').get(maxAppliedRowId) as
          | Record<string, unknown>
          | undefined;
        const g = toStr(anchorRow?.guid);
        nextAnchorGuid = g !== '' ? g : null;
      }
      if (nextAnchorGuid !== null) {
        this.#setMeta(db, 'anchor_guid', nextAnchorGuid);
      } else {
        db.prepare('DELETE FROM meta WHERE key = ?').run('anchor_guid');
      }
      this.#setMeta(db, 'last_sync_at', String(Date.now()));
    });

    return {
      newMessages,
      updatedMessages,
      stats: this.stats(),
      sourceReplaced: isSourceReplaced,
      rawMaxRowId: Math.max(snapshot.maxRowId, snapshot.rawMaxRowId),
    };
  }

  /** Lists mirrored chats sorted by `lastMessageAt DESC`, optionally filtered by a case-insensitive query. */
  listChats(opts?: { limit?: number; query?: string }): IMessageChatSummary[] {
    const db = this.#requireDb();
    const limit = clampLimit(opts?.limit, 50, 500);
    const query = (opts?.query ?? '').trim();
    const lowerQuery = query.toLowerCase();

    const rows = db.prepare('SELECT * FROM chats ORDER BY last_message_at DESC, guid ASC').all() as Array<
      Record<string, unknown>
    >;

    const out: IMessageChatSummary[] = [];
    for (const row of rows) {
      const chat = mapChatRow(row);
      if (lowerQuery !== '') {
        const matchesText =
          chat.displayName.toLowerCase().includes(lowerQuery) ||
          chat.identifier.toLowerCase().includes(lowerQuery) ||
          chat.guid.toLowerCase().includes(lowerQuery) ||
          chat.lastMessagePreview.toLowerCase().includes(lowerQuery) ||
          handlesMatch(chat.identifier, query) ||
          chat.participants.some(
            (p) =>
              p.handle.toLowerCase().includes(lowerQuery) ||
              (p.displayName !== null && p.displayName.toLowerCase().includes(lowerQuery)) ||
              handlesMatch(p.handle, query),
          );
        if (!matchesText) continue;
      }
      out.push(chat);
      if (out.length >= limit) break;
    }

    return out;
  }

  getChatByGuid(guid: string): IMessageChatSummary | null {
    const db = this.#requireDb();
    const row = db.prepare('SELECT * FROM chats WHERE guid = ?').get(guid) as Record<string, unknown> | undefined;
    return row === undefined ? null : mapChatRow(row);
  }

  /**
   * Resolves a `chat.guid`, phone/email handle, group chat name, or exact Contact display name into a send target.
   * Uses strict canonical handle equality (never fuzzy `last10:` matching) so outbound messages never cross country
   * codes or bind to the wrong recipient.
   */
  resolveTarget(chatIdOrHandle: string): ResolvedIMessageTarget | null {
    const db = this.#requireDb();
    const trimmed = chatIdOrHandle.trim();
    if (trimmed === '') return null;

    // 1. Explicit chat.guid: strictly exact `WHERE guid = ?` only — never fall through to fuzzy matching.
    if (isChatGuid(trimmed)) {
      const exactChat = this.getChatByGuid(trimmed);
      if (exactChat === null) return null;
      return {
        chatGuid: exactChat.guid,
        handle: exactChat.isGroup ? null : (exactChat.participants[0]?.handle ?? exactChat.identifier ?? null),
        displayName: exactChat.isGroup ? formatGroupTargetDisplayName(exactChat) : exactChat.displayName || null,
        service: exactChat.service || null,
        isGroup: exactChat.isGroup,
      };
    }

    if (isOwnerWord(trimmed)) {
      // Only the newest login is the owner for sure: the Mac can have been signed in as somebody else before, and a chat
      // with that person looks like one with the owner. Its own chat is found by the address, like any other one.
      const own = this.owner().handles[0];
      if (own !== undefined) return this.resolveTarget(own);
    }

    const allChats = (
      db.prepare('SELECT * FROM chats ORDER BY last_message_at DESC, guid ASC').all() as Array<Record<string, unknown>>
    ).map(mapChatRow);

    const findDirectChatByCanonicalHandle = (handle: string): IMessageChatSummary | null => {
      for (const chat of allChats) {
        if (chat.isGroup) continue;
        if (canonicalHandlesEqual(chat.identifier, handle)) return chat;
        if (chat.participants.length === 1 && canonicalHandlesEqual(chat.participants[0]!.handle, handle)) {
          return chat;
        }
      }
      return null;
    };

    // 2. Explicit handle (email or E.164/NANP phone): match strictly by canonical handle equality only.
    if (looksLikeEmail(trimmed) || normalizePhone(trimmed).e164 !== null) {
      const directMatch = findDirectChatByCanonicalHandle(trimmed);
      if (directMatch !== null) {
        return {
          chatGuid: directMatch.guid,
          handle: directMatch.participants[0]?.handle ?? directMatch.identifier,
          displayName: directMatch.displayName || null,
          service: directMatch.service || null,
          isGroup: false,
        };
      }
      const normalized = normalizeHandle(trimmed);
      return {
        chatGuid: null,
        handle: normalized,
        displayName: this.#resolveExactContactName(normalized),
        service: null,
        isGroup: false,
      };
    }

    // 3. Plain name (neither chat GUID nor email/phone handle):
    //    Collect BOTH exact group chats (`is_group = 1`) AND exact contact handles (`contacts` table).
    //    Reject any collision between a contact and a group chat, or multiple matches of either kind,
    //    and ALWAYS disclose group membership in `displayName`.
    const lower = trimmed.toLowerCase();
    const exactGroups = allChats.filter((chat) => chat.isGroup && chat.displayName.trim().toLowerCase() === lower);

    let matchedDisplayName: string | null = null;
    const exactContactHandles: string[] = [];
    const seenHandles = new Set<string>();
    const contactRows = db
      .prepare('SELECT display_name, phones_json, emails_json FROM contacts ORDER BY id ASC')
      .all() as Array<Record<string, unknown>>;
    for (const row of contactRows) {
      const displayName = toStr(row.display_name).trim();
      if (displayName.toLowerCase() !== lower) continue;
      matchedDisplayName ??= displayName;
      const phones = parseJsonArray<string>(row.phones_json);
      const emails = parseJsonArray<string>(row.emails_json);
      for (const rawHandle of [...phones, ...emails]) {
        const norm = normalizeHandle(rawHandle);
        if (norm === '' || seenHandles.has(norm)) continue;
        seenHandles.add(norm);
        exactContactHandles.push(norm);
      }
    }

    if (exactGroups.length > 0 && exactContactHandles.length > 0) {
      return null;
    }

    if (exactGroups.length === 1 && exactContactHandles.length === 0) {
      const group = exactGroups[0]!;
      return {
        chatGuid: group.guid,
        handle: null,
        displayName: formatGroupTargetDisplayName(group),
        service: group.service || null,
        isGroup: true,
      };
    }

    if (exactGroups.length > 1 || exactContactHandles.length > 1) {
      return null;
    }

    if (exactContactHandles.length === 1) {
      const canonicalHandle = exactContactHandles[0]!;
      const chat = findDirectChatByCanonicalHandle(canonicalHandle);
      if (chat !== null) {
        return {
          chatGuid: chat.guid,
          handle: chat.participants[0]?.handle ?? chat.identifier,
          displayName: matchedDisplayName ?? (chat.displayName || null),
          service: chat.service || null,
          isGroup: false,
        };
      }
      return {
        chatGuid: null,
        handle: canonicalHandle,
        displayName: matchedDisplayName ?? this.#resolveExactContactName(canonicalHandle),
        service: null,
        isGroup: false,
      };
    }

    return null;
  }

  /** Returns the current mirrored message row for `rowid`, or `null` if deleted/absent. */
  getMessageByRowId(rowid: number): IMessageMirroredMessage | null {
    const db = this.#requireDb();
    const row = db.prepare('SELECT * FROM messages WHERE rowid = ?').get(rowid) as Record<string, unknown> | undefined;
    return row === undefined ? null : mapMessageRow(row);
  }

  /**
   * Returns the newest `limit` messages for a chat within `[sinceMs, untilMs]`, ordered oldest-first for natural reading.
   */
  getMessages(opts: { chatGuid: string; sinceMs?: number | null; untilMs?: number | null; limit?: number }): {
    chat: IMessageChatSummary | null;
    total: number;
    messages: IMessageMirroredMessage[];
  } {
    const db = this.#requireDb();
    const chat = this.getChatByGuid(opts.chatGuid);
    const limit = clampLimit(opts.limit, 50, 500);

    const conditions = ['chat_guid = ?'];
    const params: SQLInputValue[] = [opts.chatGuid];

    if (opts.sinceMs !== undefined && opts.sinceMs !== null && Number.isFinite(opts.sinceMs)) {
      conditions.push('date_ms >= ?');
      params.push(Math.trunc(opts.sinceMs));
    }
    if (opts.untilMs !== undefined && opts.untilMs !== null && Number.isFinite(opts.untilMs)) {
      conditions.push('date_ms <= ?');
      params.push(Math.trunc(opts.untilMs));
    }

    const whereClause = conditions.join(' AND ');
    const countRow = db.prepare(`SELECT COUNT(*) AS cnt FROM messages WHERE ${whereClause}`).get(...params) as
      | Record<string, unknown>
      | undefined;
    const total = Number(countRow?.cnt ?? 0);

    const rows = db
      .prepare(`SELECT * FROM messages WHERE ${whereClause} ORDER BY date_ms DESC, rowid DESC LIMIT ?`)
      .all(...params, limit) as Array<Record<string, unknown>>;

    const messages = rows.map(mapMessageRow).reverse();
    return { chat, total, messages };
  }

  /**
   * Full-text searches mirrored messages via FTS5 `bm25(messages_fts)` + recency,
   * with optional contact name/handle, chat GUID, and date-range filters.
   */
  searchMessages(opts: {
    query: string;
    contact?: string | null;
    chatGuid?: string | null;
    sinceMs?: number | null;
    untilMs?: number | null;
    limit?: number;
  }): IMessageSearchResult[] {
    const db = this.#requireDb();
    const ftsQuery = buildFtsQuery(opts.query);
    if (ftsQuery === null) return [];

    const limit = clampLimit(opts.limit, 20, 200);
    const conditions = ['messages_fts MATCH ?'];
    const params: SQLInputValue[] = [ftsQuery];

    if (opts.chatGuid !== undefined && opts.chatGuid !== null && opts.chatGuid.trim() !== '') {
      conditions.push('m.chat_guid = ?');
      params.push(opts.chatGuid.trim());
    }
    if (opts.sinceMs !== undefined && opts.sinceMs !== null && Number.isFinite(opts.sinceMs)) {
      conditions.push('m.date_ms >= ?');
      params.push(Math.trunc(opts.sinceMs));
    }
    if (opts.untilMs !== undefined && opts.untilMs !== null && Number.isFinite(opts.untilMs)) {
      conditions.push('m.date_ms <= ?');
      params.push(Math.trunc(opts.untilMs));
    }

    const contactFilter = opts.contact?.trim() ?? '';
    if (contactFilter !== '') {
      const { chatGuids, senderHandles } = this.#resolveContactSearchScope(db, contactFilter);
      if (chatGuids.length === 0 && senderHandles.length === 0) return [];
      const subClauses: string[] = [];
      if (chatGuids.length > 0) {
        subClauses.push(`m.chat_guid IN (${chatGuids.map(() => '?').join(', ')})`);
        params.push(...chatGuids);
      }
      if (senderHandles.length > 0) {
        subClauses.push(`m.sender_handle IN (${senderHandles.map(() => '?').join(', ')})`);
        params.push(...senderHandles);
      }
      conditions.push(`(${subClauses.join(' OR ')})`);
    }

    const sql = `
      SELECT m.*, COALESCE(c.display_name, m.chat_guid) AS resolved_chat_name
      FROM messages_fts
      JOIN messages m ON m.rowid = messages_fts.rowid
      LEFT JOIN chats c ON c.guid = m.chat_guid
      WHERE ${conditions.join(' AND ')}
      ORDER BY bm25(messages_fts) ASC, m.date_ms DESC, m.rowid DESC
      LIMIT ?
    `;
    const rows = db.prepare(sql).all(...params, limit) as Array<Record<string, unknown>>;

    return rows.map((row) => {
      const message = mapMessageRow(row);
      const chatName = toStr(row.resolved_chat_name, message.chatGuid);
      const snippet = buildSnippet(message.text, message.isRetracted, message.attachments.length > 0, opts.query);
      return { message, chatName, snippet };
    });
  }

  stats(watching = false, lastError: string | null = null): IMessageSyncStats {
    const db = this.#requireDb();
    const chatCount = Number(
      (db.prepare('SELECT COUNT(*) AS cnt FROM chats').get() as Record<string, unknown> | undefined)?.cnt ?? 0,
    );
    const messageCount = Number(
      (db.prepare('SELECT COUNT(*) AS cnt FROM messages').get() as Record<string, unknown> | undefined)?.cnt ?? 0,
    );
    const contactCount = this.#storedContactCount(db);
    const lastRowId = this.lastRowId();
    const lastSyncRaw = this.#getMeta(db, 'last_sync_at');
    const lastSyncParsed = lastSyncRaw !== null ? Number(lastSyncRaw) : Number.NaN;
    const lastSyncAt = Number.isFinite(lastSyncParsed) && lastSyncParsed > 0 ? lastSyncParsed : null;

    return {
      chatCount,
      messageCount,
      contactCount,
      lastRowId,
      lastSyncAt,
      watching,
      lastError,
    };
  }

  /** The Mac owner's own iMessage addresses, the one of the newest chat first, and their name when Contacts has it. */
  owner(): IMessageOwner {
    const db = this.#requireDb();
    const rows = db
      .prepare(
        "SELECT account_login FROM chats WHERE account_login <> '' GROUP BY account_login ORDER BY MAX(last_message_at) DESC, account_login ASC",
      )
      .all() as Array<Record<string, unknown>>;
    const handles: string[] = [];
    for (const row of rows) {
      const own = stripAccountLoginPrefix(toStr(row.account_login));
      if (own === null || (!looksLikeEmail(own) && normalizePhone(own).e164 === null)) continue;
      const handle = normalizeHandle(own);
      if (!handles.includes(handle)) handles.push(handle);
    }
    let name: string | null = null;
    for (const handle of handles) {
      name ??= this.#resolveExactContactName(handle);
    }
    return { name, handles };
  }

  detectedSelfChats(): IMessageDetectedSelfChat[] {
    const db = this.#requireDb();
    const rows = db
      .prepare(
        'SELECT guid, display_name, identifier FROM chats WHERE is_self_chat = 1 ORDER BY last_message_at DESC, guid ASC',
      )
      .all() as Array<Record<string, unknown>>;
    return rows.map((row) => ({
      guid: toStr(row.guid),
      displayName: toStr(row.display_name),
      handle: toStr(row.identifier),
    }));
  }

  lastRowId(): number {
    const db = this.#requireDb();
    const raw = this.#getMeta(db, 'last_rowid');
    if (raw === null) return 0;
    const n = Number(raw);
    return Number.isSafeInteger(n) && n >= 0 ? n : 0;
  }

  /** Clears all mirrored chats, messages, contacts, FTS5 entries, and sync watermarks. */
  reset(): void {
    const db = this.#requireDb();
    this.#inTransaction(db, () => {
      db.exec('DELETE FROM chats;');
      db.exec('DELETE FROM messages;');
      db.exec('DELETE FROM contacts;');
      db.exec("INSERT INTO messages_fts(messages_fts) VALUES('delete-all');");
      this.#setMeta(db, 'last_rowid', '0');
      this.#setMeta(db, 'last_edited_raw', '0');
      this.#setMeta(db, 'last_retracted_raw', '0');
      db.prepare('DELETE FROM meta WHERE key = ?').run('source_key');
      db.prepare('DELETE FROM meta WHERE key = ?').run('anchor_guid');
      db.prepare('DELETE FROM meta WHERE key = ?').run('last_sync_at');
    });
    this.#directory = buildContactDirectory([], 'none');
  }

  // ---- Internal helpers --------------------------------------------------------------------------------------------

  #requireDb(): DatabaseSync {
    if (this.#db === null) {
      throw new Error('IMessageMirror is not open. Call open() first.');
    }
    return this.#db;
  }

  #ensureSchema(db: DatabaseSync): void {
    const versionRow = db.prepare('PRAGMA user_version').get() as Record<string, unknown> | undefined;
    const currentVersion = Number(versionRow?.user_version ?? 0);
    if (currentVersion === SCHEMA_VERSION) return;

    if (currentVersion === 1) {
      this.#inTransaction(db, () => {
        const colRows = db.prepare('PRAGMA table_info(messages)').all() as Array<{ name?: unknown }>;
        const cols = new Set<string>();
        for (const row of colRows) {
          if (typeof row.name === 'string') cols.add(row.name.toLowerCase());
        }
        if (!cols.has('date_edited_raw')) {
          db.exec("ALTER TABLE messages ADD COLUMN date_edited_raw TEXT NOT NULL DEFAULT '0';");
        }
        if (!cols.has('date_retracted_raw')) {
          db.exec("ALTER TABLE messages ADD COLUMN date_retracted_raw TEXT NOT NULL DEFAULT '0';");
        }
        this.#setMeta(db, 'schema_version', String(SCHEMA_VERSION));
        db.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`);
      });
      return;
    }

    this.#inTransaction(db, () => {
      db.exec(`
        DROP TABLE IF EXISTS messages_fts;
        DROP TABLE IF EXISTS messages;
        DROP TABLE IF EXISTS chats;
        DROP TABLE IF EXISTS contacts;
        DROP TABLE IF EXISTS meta;

        CREATE TABLE meta (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );

        CREATE TABLE chats (
          guid TEXT PRIMARY KEY,
          identifier TEXT NOT NULL,
          raw_display_name TEXT NOT NULL DEFAULT '',
          display_name TEXT NOT NULL DEFAULT '',
          service TEXT NOT NULL DEFAULT 'iMessage',
          account_login TEXT NOT NULL DEFAULT '',
          is_group INTEGER NOT NULL DEFAULT 0,
          is_self_chat INTEGER NOT NULL DEFAULT 0,
          participants_json TEXT NOT NULL DEFAULT '[]',
          last_message_at INTEGER NOT NULL DEFAULT 0,
          last_message_preview TEXT NOT NULL DEFAULT '',
          message_count INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX idx_chats_last_message_at ON chats(last_message_at DESC);

        CREATE TABLE messages (
          rowid INTEGER PRIMARY KEY,
          guid TEXT NOT NULL,
          chat_guid TEXT NOT NULL,
          sender_handle TEXT NOT NULL DEFAULT '',
          sender_name TEXT,
          fts_sender_name TEXT NOT NULL DEFAULT '',
          fts_chat_name TEXT NOT NULL DEFAULT '',
          is_from_me INTEGER NOT NULL DEFAULT 0,
          date_ms INTEGER NOT NULL DEFAULT 0,
          text TEXT NOT NULL DEFAULT '',
          is_edited INTEGER NOT NULL DEFAULT 0,
          is_retracted INTEGER NOT NULL DEFAULT 0,
          date_edited_raw TEXT NOT NULL DEFAULT '0',
          date_retracted_raw TEXT NOT NULL DEFAULT '0',
          thread_originator_guid TEXT,
          service TEXT NOT NULL DEFAULT 'iMessage',
          attachments_json TEXT NOT NULL DEFAULT '[]'
        );
        CREATE INDEX idx_messages_chat_date ON messages(chat_guid, date_ms DESC, rowid DESC);
        CREATE INDEX idx_messages_date ON messages(date_ms DESC, rowid DESC);
        CREATE INDEX idx_messages_sender ON messages(sender_handle);

        CREATE TABLE contacts (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          display_name TEXT NOT NULL,
          phones_json TEXT NOT NULL DEFAULT '[]',
          emails_json TEXT NOT NULL DEFAULT '[]'
        );

        CREATE VIRTUAL TABLE messages_fts USING fts5(
          text,
          sender_name,
          chat_name,
          content='',
          tokenize='unicode61'
        );
      `);
      this.#setMeta(db, 'schema_version', String(SCHEMA_VERSION));
      this.#setMeta(db, 'last_rowid', '0');
      this.#setMeta(db, 'last_edited_raw', '0');
      this.#setMeta(db, 'last_retracted_raw', '0');
      db.exec(`PRAGMA user_version = ${SCHEMA_VERSION};`);
    });
  }

  #readMirroredSyncState(db: DatabaseSync): {
    rowIds: Set<number>;
    editState: Map<number, { edited: bigint; retracted: bigint }>;
  } {
    const rowIds = new Set<number>();
    const editState = new Map<number, { edited: bigint; retracted: bigint }>();
    const rows = db.prepare('SELECT rowid, date_edited_raw, date_retracted_raw FROM messages').all() as Array<
      Record<string, unknown>
    >;
    for (const row of rows) {
      const rowid = Number(row.rowid ?? 0);
      rowIds.add(rowid);
      const edited = parseStoredBigInt(row.date_edited_raw);
      const retracted = parseStoredBigInt(row.date_retracted_raw);
      if (edited !== 0n || retracted !== 0n) {
        editState.set(rowid, { edited, retracted });
      }
    }
    return { rowIds, editState };
  }

  #loadStoredContacts(): void {
    const db = this.#requireDb();
    const rows = db
      .prepare('SELECT display_name, phones_json, emails_json FROM contacts ORDER BY id ASC')
      .all() as Array<Record<string, unknown>>;
    if (rows.length === 0) {
      this.#directory = buildContactDirectory([], 'none');
      return;
    }
    const entries: ContactEntry[] = rows.map((row) => ({
      displayName: toStr(row.display_name),
      phones: parseJsonArray<string>(row.phones_json),
      emails: parseJsonArray<string>(row.emails_json),
    }));
    this.#directory = buildContactDirectory(entries, 'addressbook-db');
  }

  #storedContactCount(db: DatabaseSync): number {
    const row = db.prepare('SELECT COUNT(*) AS cnt FROM contacts').get() as Record<string, unknown> | undefined;
    return Number(row?.cnt ?? 0);
  }

  #getMeta(db: DatabaseSync, key: string): string | null {
    const row = db.prepare('SELECT value FROM meta WHERE key = ?').get(key) as Record<string, unknown> | undefined;
    return typeof row?.value === 'string' ? row.value : null;
  }

  #getMetaBigInt(db: DatabaseSync, key: string): bigint {
    const raw = this.#getMeta(db, key);
    if (raw === null || raw === '') return 0n;
    try {
      return BigInt(raw);
    } catch {
      return 0n;
    }
  }

  #setMeta(db: DatabaseSync, key: string, value: string): void {
    db.prepare('INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value').run(
      key,
      value,
    );
  }

  #inTransaction(db: DatabaseSync, fn: () => void): void {
    db.exec('BEGIN IMMEDIATE');
    try {
      fn();
      db.exec('COMMIT');
    } catch (error) {
      try {
        db.exec('ROLLBACK');
      } catch {
        // Ignore rollback failure.
      }
      throw error;
    }
  }

  #rebuildFts(db: DatabaseSync): void {
    db.exec("INSERT INTO messages_fts(messages_fts) VALUES('delete-all');");
    const rows = db.prepare('SELECT rowid, text, fts_sender_name, fts_chat_name FROM messages').all() as Array<
      Record<string, unknown>
    >;
    const insertFts = db.prepare('INSERT INTO messages_fts(rowid, text, sender_name, chat_name) VALUES (?, ?, ?, ?)');
    for (const row of rows) {
      insertFts.run(Number(row.rowid ?? 0), toStr(row.text), toStr(row.fts_sender_name), toStr(row.fts_chat_name));
    }
  }

  #refreshChatSummaries(db: DatabaseSync): void {
    const chats = db.prepare('SELECT guid FROM chats').all() as Array<Record<string, unknown>>;
    const countStmt = db.prepare('SELECT COUNT(*) AS cnt FROM messages WHERE chat_guid = ?');
    const latestStmt = db.prepare(
      'SELECT date_ms, text, is_retracted, attachments_json FROM messages WHERE chat_guid = ? ORDER BY date_ms DESC, rowid DESC LIMIT 1',
    );
    const updateStmt = db.prepare(
      'UPDATE chats SET message_count = ?, last_message_at = ?, last_message_preview = ? WHERE guid = ?',
    );

    for (const row of chats) {
      const guid = toStr(row.guid);
      const cntRow = countStmt.get(guid) as Record<string, unknown> | undefined;
      const messageCount = Number(cntRow?.cnt ?? 0);
      const latest = latestStmt.get(guid) as Record<string, unknown> | undefined;
      if (latest === undefined) {
        updateStmt.run(messageCount, 0, '', guid);
      } else {
        const lastMessageAt = Number(latest.date_ms ?? 0);
        const isRetracted = Number(latest.is_retracted ?? 0) !== 0;
        const hasAttachments = toStr(latest.attachments_json, '[]') !== '[]';
        const preview = previewForMessage(toStr(latest.text), isRetracted, hasAttachments);
        updateStmt.run(messageCount, lastMessageAt, preview, guid);
      }
    }
  }

  #resolveExactContactName(handle: string): string | null {
    for (const entry of this.#directory.entries()) {
      for (const phone of entry.phones) {
        if (canonicalHandlesEqual(phone, handle)) return entry.displayName;
      }
      for (const email of entry.emails) {
        if (canonicalHandlesEqual(email, handle)) return entry.displayName;
      }
    }
    return null;
  }

  #resolveContactSearchScope(db: DatabaseSync, contactQuery: string): { chatGuids: string[]; senderHandles: string[] } {
    const lower = contactQuery.toLowerCase();
    const candidateHandles = new Set<string>(this.#directory.findHandlesByName(contactQuery));
    if (looksLikeEmail(contactQuery) || normalizePhone(contactQuery).e164 !== null) {
      candidateHandles.add(normalizeHandle(contactQuery));
    }
    const candidateList = [...candidateHandles];

    const matchesAnyCandidate = (rawHandle: string): boolean => {
      if (handlesMatch(rawHandle, contactQuery)) return true;
      for (const candidate of candidateList) {
        if (handlesMatch(rawHandle, candidate)) return true;
      }
      return false;
    };

    const chatGuids: string[] = [];
    const chatRows = db.prepare('SELECT guid, identifier, display_name, participants_json FROM chats').all() as Array<
      Record<string, unknown>
    >;
    for (const row of chatRows) {
      const guid = toStr(row.guid);
      const identifier = toStr(row.identifier);
      const displayName = toStr(row.display_name);
      const participants = parseJsonArray<IMessageChatParticipant>(row.participants_json);
      const matches =
        displayName.toLowerCase().includes(lower) ||
        matchesAnyCandidate(identifier) ||
        participants.some(
          (p) =>
            (p.displayName !== null && p.displayName.toLowerCase().includes(lower)) || matchesAnyCandidate(p.handle),
        );
      if (matches) chatGuids.push(guid);
    }

    const senderHandles: string[] = [];
    const senderRows = db
      .prepare("SELECT DISTINCT sender_handle, sender_name FROM messages WHERE sender_handle != ''")
      .all() as Array<Record<string, unknown>>;
    const seenSenders = new Set<string>();
    for (const row of senderRows) {
      const handle = toStr(row.sender_handle);
      if (seenSenders.has(handle)) continue;
      const name = typeof row.sender_name === 'string' ? row.sender_name : '';
      if ((name !== '' && name.toLowerCase().includes(lower)) || matchesAnyCandidate(handle)) {
        seenSenders.add(handle);
        senderHandles.push(handle);
      }
    }

    return { chatGuids, senderHandles };
  }
}
