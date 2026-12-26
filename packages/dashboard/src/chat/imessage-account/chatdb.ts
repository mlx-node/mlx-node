/**
 * Strictly read-only SQLite reader for macOS `~/Library/Messages/chat.db`.
 *
 * Every read opens `DatabaseSync` with `readOnly: true`, executes `PRAGMA query_only = ON`, and closes in `finally`
 * so `Messages.app` WAL checkpointing is never blocked. Column presence is probed via `PRAGMA table_info(...)`
 * so optional columns introduced or renamed across macOS 13-27 degrade cleanly to NULL/0.
 *
 * Zero regular expressions.
 */

import { createHash } from 'node:crypto';
import { statSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync, type SQLInputValue } from 'node:sqlite';

import { type AttachmentKind, classifyAttachment, resolveAttachmentPath } from './media.js';
import {
  appleDateToUnixMs,
  isNonMessageEvent,
  normalizeHandle,
  parseChatGuid,
  stripAccountLoginPrefix,
} from './normalize.js';
import { decodeAttributedBody, stripAttachmentPlaceholders } from './typedstream.js';

export interface ChatDbChatRow {
  rowid: number;
  guid: string;
  identifier: string;
  displayName: string;
  service: string;
  accountLogin: string;
  isGroup: boolean;
  participants: string[];
}

export interface ChatDbAttachmentRow {
  rowid: number;
  guid: string;
  filename: string | null;
  resolvedPath: string | null;
  transferName: string | null;
  mimeType: string | null;
  uti: string | null;
  totalBytes: number;
  isSticker: boolean;
  kind: AttachmentKind;
}

export interface ChatDbMessageRow {
  rowid: number;
  guid: string;
  chatGuid: string;
  senderHandle: string;
  isFromMe: boolean;
  dateMs: number;
  dateEditedMs: number;
  dateRetractedMs: number;
  dateEditedRaw: bigint;
  dateRetractedRaw: bigint;
  isEdited: boolean;
  isRetracted: boolean;
  text: string;
  threadOriginatorGuid: string | null;
  service: string;
  itemType: number;
  associatedMessageType: number;
  associatedMessageEmoji: string | null;
  attachments: ChatDbAttachmentRow[];
}

const ATTACHMENT_CHUNK_SIZE = 400;

/** Default path to the macOS Messages SQLite database (`~/Library/Messages/chat.db`). */
export function defaultChatDbPath(homeDir?: string): string {
  return join(homeDir ?? homedir(), 'Library', 'Messages', 'chat.db');
}

function withChatDb<T>(dbPath: string, fn: (db: DatabaseSync) => T): T {
  const db = new DatabaseSync(dbPath, { readOnly: true, timeout: 3000, readBigInts: true });
  try {
    db.exec('PRAGMA query_only = ON; PRAGMA busy_timeout = 3000;');
    return fn(db);
  } finally {
    try {
      db.close();
    } catch {
      // Ignore close failures when unwinding an earlier error.
    }
  }
}

function tableColumns(
  db: DatabaseSync,
  table:
    | 'message'
    | 'chat'
    | 'attachment'
    | 'chat_handle_join'
    | 'chat_message_join'
    | 'handle'
    | 'message_attachment_join',
): Set<string> {
  const rows = db.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name?: unknown }>;
  const cols = new Set<string>();
  for (const row of rows) {
    if (typeof row.name === 'string') cols.add(row.name.toLowerCase());
  }
  return cols;
}

function toNum(val: unknown): number {
  if (typeof val === 'number') return Number.isFinite(val) ? val : 0;
  if (typeof val === 'bigint') return Number(val);
  return 0;
}

function toBigInt(val: unknown): bigint {
  if (typeof val === 'bigint') return val;
  if (typeof val === 'number' && Number.isFinite(val)) return BigInt(Math.trunc(val));
  return 0n;
}

function toStr(val: unknown): string {
  return typeof val === 'string' ? val : '';
}

function toNullableStr(val: unknown): string | null {
  return typeof val === 'string' && val !== '' ? val : null;
}

function toBytes(val: unknown): Uint8Array | null {
  if (val instanceof Uint8Array) return val;
  if (ArrayBuffer.isView(val)) return new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
  return null;
}

function extractMessageText(rawTextVal: unknown, rawAttributedBody: unknown): string {
  const rawText = toStr(rawTextVal);
  const hasPlaceholder = rawText.includes('\uFFFC');
  let cleaned = stripAttachmentPlaceholders(rawText);
  const blob = toBytes(rawAttributedBody);

  if ((cleaned.trim() === '' || hasPlaceholder) && blob !== null) {
    let decoded: string | null = null;
    try {
      decoded = decodeAttributedBody(blob);
    } catch {
      decoded = null;
    }
    if (decoded !== null) {
      const strippedDecoded = stripAttachmentPlaceholders(decoded);
      if (cleaned.trim() === '' || strippedDecoded.trim().length > cleaned.trim().length) {
        cleaned = strippedDecoded;
      }
    }
  }

  return cleaned;
}

function loadAttachmentsForMessages(
  db: DatabaseSync,
  messageRowIds: readonly number[],
  homeDir: string,
): Map<number, ChatDbAttachmentRow[]> {
  const byMessage = new Map<number, ChatDbAttachmentRow[]>();
  if (messageRowIds.length === 0) return byMessage;

  const attachCols = tableColumns(db, 'attachment');
  const joinCols = tableColumns(db, 'message_attachment_join');
  if (attachCols.size === 0 || joinCols.size === 0) return byMessage;

  const col = (name: string, fallback: string): string => (attachCols.has(name) ? `a.${name}` : fallback);
  const selectList = [
    'maj.message_id AS message_id',
    'a.ROWID AS rowid',
    `${col('guid', "''")} AS guid`,
    `${col('filename', 'NULL')} AS filename`,
    `${col('transfer_name', 'NULL')} AS transfer_name`,
    `${col('mime_type', 'NULL')} AS mime_type`,
    `${col('uti', 'NULL')} AS uti`,
    `${col('total_bytes', '0')} AS total_bytes`,
    `${col('is_sticker', '0')} AS is_sticker`,
  ].join(', ');

  for (let start = 0; start < messageRowIds.length; start += ATTACHMENT_CHUNK_SIZE) {
    const chunk = messageRowIds.slice(start, start + ATTACHMENT_CHUNK_SIZE);
    const placeholders = chunk.map(() => '?').join(', ');
    const sql = `
      SELECT ${selectList}
      FROM message_attachment_join maj
      JOIN attachment a ON a.ROWID = maj.attachment_id
      WHERE maj.message_id IN (${placeholders})
      ORDER BY a.ROWID ASC
    `;
    const rows = db.prepare(sql).all(...chunk.map((id) => BigInt(id))) as Array<Record<string, unknown>>;
    for (const row of rows) {
      const messageId = toNum(row.message_id);
      const filename = toNullableStr(row.filename);
      const transferName = toNullableStr(row.transfer_name);
      const mimeType = toNullableStr(row.mime_type);
      const uti = toNullableStr(row.uti);
      const classified = classifyAttachment(mimeType, uti, filename ?? transferName);
      const item: ChatDbAttachmentRow = {
        rowid: toNum(row.rowid),
        guid: toStr(row.guid),
        filename,
        resolvedPath: resolveAttachmentPath(filename, homeDir),
        transferName,
        mimeType,
        uti,
        totalBytes: Math.max(0, toNum(row.total_bytes)),
        isSticker: toNum(row.is_sticker) !== 0,
        kind: classified.kind,
      };
      const existing = byMessage.get(messageId);
      if (existing !== undefined) {
        existing.push(item);
      } else {
        byMessage.set(messageId, [item]);
      }
    }
  }

  return byMessage;
}

function buildMessageSelect(msgCols: ReadonlySet<string>, chatCols: ReadonlySet<string>): string {
  const mCol = (name: string, fallback: string): string => (msgCols.has(name) ? `m.${name}` : fallback);
  const cCol = (name: string, fallback: string): string => (chatCols.has(name) ? `c.${name}` : fallback);
  return [
    'm.ROWID AS rowid',
    `${mCol('guid', "''")} AS guid`,
    'c.guid AS chat_guid',
    `${cCol('chat_identifier', "''")} AS chat_identifier`,
    `${cCol('account_login', "''")} AS account_login`,
    `${cCol('service_name', "''")} AS chat_service`,
    'h.id AS handle_id_str',
    `${mCol('is_from_me', '0')} AS is_from_me`,
    `${mCol('date', '0')} AS date_raw`,
    `${mCol('date_edited', '0')} AS date_edited_raw`,
    `${mCol('date_retracted', '0')} AS date_retracted_raw`,
    `${mCol('text', 'NULL')} AS text`,
    `${mCol('attributedbody', 'NULL')} AS attributed_body`,
    `${mCol('thread_originator_guid', 'NULL')} AS thread_originator_guid`,
    `${mCol('service', "''")} AS msg_service`,
    `${mCol('item_type', '0')} AS item_type`,
    `${mCol('associated_message_type', '0')} AS associated_message_type`,
    `${mCol('associated_message_emoji', 'NULL')} AS associated_message_emoji`,
  ].join(', ');
}

function buildEventFilterSql(msgCols: ReadonlySet<string>): string {
  const clauses: string[] = [];
  if (msgCols.has('item_type')) {
    clauses.push('COALESCE(m.item_type, 0) = 0');
  }
  if (msgCols.has('associated_message_type')) {
    clauses.push('(COALESCE(m.associated_message_type, 0) < 2000 OR COALESCE(m.associated_message_type, 0) > 3999)');
  }
  return clauses.length === 0 ? '' : ` AND ${clauses.join(' AND ')}`;
}

function mapRawMessages(
  db: DatabaseSync,
  rawRows: readonly Record<string, unknown>[],
  homeDir: string,
): ChatDbMessageRow[] {
  const out: ChatDbMessageRow[] = [];
  const rowIds: number[] = [];

  for (const row of rawRows) {
    const itemType = toNum(row.item_type);
    const associatedMessageType = toNum(row.associated_message_type);
    if (isNonMessageEvent({ itemType, associatedMessageType })) continue;

    const rowid = toNum(row.rowid);
    const chatGuid = toStr(row.chat_guid);
    const parsedGuid = parseChatGuid(chatGuid);
    const isGroup = parsedGuid?.isGroup ?? false;
    const isFromMe = toNum(row.is_from_me) !== 0;
    const accountLogin = toStr(row.account_login);
    const chatIdentifier = toStr(row.chat_identifier) || parsedGuid?.identifier || '';
    const handleStr = toStr(row.handle_id_str);
    const senderHandle = isFromMe
      ? (stripAccountLoginPrefix(accountLogin) ?? 'me')
      : handleStr || (!isGroup ? chatIdentifier : '');

    const dateEditedRaw = toBigInt(row.date_edited_raw);
    const dateRetractedRaw = toBigInt(row.date_retracted_raw);
    const service = toStr(row.msg_service) || toStr(row.chat_service) || parsedGuid?.service || 'iMessage';

    rowIds.push(rowid);
    out.push({
      rowid,
      guid: toStr(row.guid),
      chatGuid,
      senderHandle,
      isFromMe,
      dateMs: appleDateToUnixMs(toBigInt(row.date_raw)),
      dateEditedMs: appleDateToUnixMs(dateEditedRaw),
      dateRetractedMs: appleDateToUnixMs(dateRetractedRaw),
      dateEditedRaw,
      dateRetractedRaw,
      isEdited: dateEditedRaw > 0n,
      isRetracted: dateRetractedRaw > 0n,
      text: extractMessageText(row.text, row.attributed_body),
      threadOriginatorGuid: toNullableStr(row.thread_originator_guid),
      service,
      itemType,
      associatedMessageType,
      associatedMessageEmoji: toNullableStr(row.associated_message_emoji),
      attachments: [],
    });
  }

  const attachmentsByMessage = loadAttachmentsForMessages(db, rowIds, homeDir);
  for (const msg of out) {
    const list = attachmentsByMessage.get(msg.rowid);
    if (list !== undefined) msg.attachments = list;
  }

  return out;
}

function readChatsOnDb(db: DatabaseSync): ChatDbChatRow[] {
  const chatCols = tableColumns(db, 'chat');
  if (chatCols.size === 0) return [];

  const cCol = (name: string, fallback: string): string => (chatCols.has(name) ? name : fallback);
  const chatRows = db
    .prepare(
      `
      SELECT
        ROWID AS rowid,
        ${cCol('guid', "''")} AS guid,
        ${cCol('chat_identifier', "''")} AS chat_identifier,
        ${cCol('display_name', "''")} AS display_name,
        ${cCol('service_name', "''")} AS service_name,
        ${cCol('account_login', "''")} AS account_login,
        ${cCol('style', '0')} AS style
      FROM chat
      ORDER BY ROWID ASC
    `,
    )
    .all() as Array<Record<string, unknown>>;

  const participantsByChat = new Map<number, string[]>();
  const hasJoin = tableColumns(db, 'chat_handle_join').size > 0 && tableColumns(db, 'handle').size > 0;
  if (hasJoin) {
    const joinRows = db
      .prepare(
        `
        SELECT chj.chat_id AS chat_id, h.id AS handle
        FROM chat_handle_join chj
        JOIN handle h ON h.ROWID = chj.handle_id
        ORDER BY chj.chat_id ASC, h.ROWID ASC
      `,
      )
      .all() as Array<Record<string, unknown>>;

    for (const row of joinRows) {
      const chatId = toNum(row.chat_id);
      const handle = toStr(row.handle).trim();
      if (handle === '') continue;
      let list = participantsByChat.get(chatId);
      if (list === undefined) {
        list = [];
        participantsByChat.set(chatId, list);
      }
      if (!list.includes(handle)) list.push(handle);
    }
  }

  const out: ChatDbChatRow[] = [];
  for (const row of chatRows) {
    const rowid = toNum(row.rowid);
    const guid = toStr(row.guid);
    if (guid === '') continue;
    const parsed = parseChatGuid(guid);
    const rawIdentifier = toStr(row.chat_identifier);
    const identifier = rawIdentifier || parsed?.identifier || guid;
    const participants = participantsByChat.get(rowid) ?? [];
    const style = toNum(row.style);
    const isGroup = parsed !== null ? parsed.isGroup : style === 43 || participants.length > 1;
    const finalParticipants =
      participants.length > 0 ? participants : !isGroup && identifier !== '' ? [identifier] : [];

    out.push({
      rowid,
      guid,
      identifier,
      displayName: toStr(row.display_name),
      service: toStr(row.service_name) || parsed?.service || 'iMessage',
      accountLogin: toStr(row.account_login),
      isGroup,
      participants: finalParticipants,
    });
  }

  return out;
}

function readMessagesSinceOnDb(
  db: DatabaseSync,
  afterRowId: number,
  safeLimit: number,
  resolvedHome: string,
): ChatDbMessageRow[] {
  const msgCols = tableColumns(db, 'message');
  const chatCols = tableColumns(db, 'chat');
  if (msgCols.size === 0 || chatCols.size === 0) return [];

  const selectCols = buildMessageSelect(msgCols, chatCols);
  const eventFilter = buildEventFilterSql(msgCols);
  const sql = `
    SELECT ${selectCols}
    FROM message m
    JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
    JOIN chat c ON c.ROWID = cmj.chat_id
    LEFT JOIN handle h ON h.ROWID = m.handle_id
    WHERE m.ROWID > ?${eventFilter}
    ORDER BY m.ROWID ASC
    LIMIT ?
  `;

  const rawRows = db.prepare(sql).all(BigInt(Math.trunc(afterRowId)), BigInt(safeLimit)) as Array<
    Record<string, unknown>
  >;
  return mapRawMessages(db, rawRows, resolvedHome);
}

function readUpdatedMessagesOnDb(
  db: DatabaseSync,
  editedThreshold: bigint,
  retractedThreshold: bigint,
  safeLimit: number,
  resolvedHome: string,
): ChatDbMessageRow[] {
  const msgCols = tableColumns(db, 'message');
  const chatCols = tableColumns(db, 'chat');
  if (msgCols.size === 0 || chatCols.size === 0) return [];

  const hasEdited = msgCols.has('date_edited');
  const hasRetracted = msgCols.has('date_retracted');
  if (!hasEdited && !hasRetracted) return [];

  const conditions: string[] = [];
  const params: SQLInputValue[] = [];
  if (hasEdited) {
    conditions.push('COALESCE(m.date_edited, 0) > ?');
    params.push(editedThreshold);
  }
  if (hasRetracted) {
    conditions.push('COALESCE(m.date_retracted, 0) > ?');
    params.push(retractedThreshold);
  }

  const orderExpr =
    hasEdited && hasRetracted
      ? 'MAX(COALESCE(m.date_edited, 0), COALESCE(m.date_retracted, 0))'
      : hasEdited
        ? 'COALESCE(m.date_edited, 0)'
        : 'COALESCE(m.date_retracted, 0)';

  const selectCols = buildMessageSelect(msgCols, chatCols);
  const eventFilter = buildEventFilterSql(msgCols);
  const sql = `
    SELECT ${selectCols}
    FROM message m
    JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
    JOIN chat c ON c.ROWID = cmj.chat_id
    LEFT JOIN handle h ON h.ROWID = m.handle_id
    WHERE (${conditions.join(' OR ')})${eventFilter}
    ORDER BY ${orderExpr} ASC, m.ROWID ASC
    LIMIT ?
  `;
  params.push(BigInt(safeLimit));

  const rawRows = db.prepare(sql).all(...params) as Array<Record<string, unknown>>;
  return mapRawMessages(db, rawRows, resolvedHome);
}

function readMessagesByRowIdsOnDb(
  db: DatabaseSync,
  rowIds: readonly number[],
  batchLimit: number,
  resolvedHome: string,
): ChatDbMessageRow[] {
  if (rowIds.length === 0) return [];
  const msgCols = tableColumns(db, 'message');
  const chatCols = tableColumns(db, 'chat');
  const joinCols = tableColumns(db, 'chat_message_join');
  if (msgCols.size === 0 || chatCols.size === 0 || joinCols.size === 0) return [];

  const selectCols = buildMessageSelect(msgCols, chatCols);
  const eventFilter = buildEventFilterSql(msgCols);
  const chunkSize = Math.max(1, Math.min(batchLimit, 500));
  const out: ChatDbMessageRow[] = [];

  for (let start = 0; start < rowIds.length; start += chunkSize) {
    const chunk = rowIds.slice(start, start + chunkSize);
    const placeholders = chunk.map(() => '?').join(', ');
    const sql = `
      SELECT ${selectCols}
      FROM message m
      JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
      JOIN chat c ON c.ROWID = cmj.chat_id
      LEFT JOIN handle h ON h.ROWID = m.handle_id
      WHERE m.ROWID IN (${placeholders}) AND c.guid IS NOT NULL AND c.guid != ''${eventFilter}
      ORDER BY m.ROWID ASC
    `;
    const rawRows = db.prepare(sql).all(...chunk.map((id) => BigInt(Math.trunc(id)))) as Array<Record<string, unknown>>;
    const mapped = mapRawMessages(db, rawRows, resolvedHome);
    for (const msg of mapped) out.push(msg);
  }

  return out;
}

function readChangedMessageRowIdsOnDb(
  db: DatabaseSync,
  missingRowIds: ReadonlySet<number>,
  mirroredEditState: ReadonlyMap<number, MirroredEditState> | undefined,
  initialEditedRaw: bigint,
  initialRetractedRaw: bigint,
): number[] {
  const msgCols = tableColumns(db, 'message');
  const chatCols = tableColumns(db, 'chat');
  const joinCols = tableColumns(db, 'chat_message_join');
  if (msgCols.size === 0 || chatCols.size === 0 || joinCols.size === 0 || !chatCols.has('guid')) return [];

  const hasEdited = msgCols.has('date_edited');
  const hasRetracted = msgCols.has('date_retracted');
  if (!hasEdited && !hasRetracted) return [];

  const editedExpr = hasEdited ? 'COALESCE(m.date_edited, 0)' : '0';
  const retractedExpr = hasRetracted ? 'COALESCE(m.date_retracted, 0)' : '0';
  const conditions: string[] = [];
  if (hasEdited) conditions.push('COALESCE(m.date_edited, 0) > 0');
  if (hasRetracted) conditions.push('COALESCE(m.date_retracted, 0) > 0');

  const eventFilter = buildEventFilterSql(msgCols);
  const sql = `
    SELECT m.ROWID AS rowid, ${editedExpr} AS date_edited_raw, ${retractedExpr} AS date_retracted_raw
    FROM message m
    JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
    JOIN chat c ON c.ROWID = cmj.chat_id
    WHERE c.guid IS NOT NULL AND c.guid != '' AND (${conditions.join(' OR ')})${eventFilter}
    ORDER BY m.ROWID ASC
  `;
  const rows = db.prepare(sql).all() as Array<Record<string, unknown>>;

  const changed: number[] = [];
  const seen = new Set<number>();
  for (const row of rows) {
    const rowid = toNum(row.rowid);
    if (missingRowIds.has(rowid) || seen.has(rowid)) continue;
    const edited = toBigInt(row.date_edited_raw);
    const retracted = toBigInt(row.date_retracted_raw);

    let isChanged: boolean;
    if (mirroredEditState !== undefined) {
      const prev = mirroredEditState.get(rowid);
      const prevEdited = prev === undefined ? 0n : toBigInt(prev.edited);
      const prevRetracted = prev === undefined ? 0n : toBigInt(prev.retracted);
      isChanged = edited !== prevEdited || retracted !== prevRetracted;
    } else {
      isChanged = edited > initialEditedRaw || retracted > initialRetractedRaw;
    }

    if (isChanged) {
      seen.add(rowid);
      changed.push(rowid);
    }
  }

  return changed;
}

function readMaxRowIdOnDb(db: DatabaseSync): number {
  const msgCols = tableColumns(db, 'message');
  if (msgCols.size === 0) return 0;
  const row = db.prepare('SELECT COALESCE(MAX(ROWID), 0) AS max_rowid FROM message').get() as
    | Record<string, unknown>
    | undefined;
  return row === undefined ? 0 : toNum(row.max_rowid);
}

function readMessageGuidAtRowIdOnDb(db: DatabaseSync, rowId: number): string | null {
  if (rowId <= 0) return null;
  const msgCols = tableColumns(db, 'message');
  if (msgCols.size === 0 || !msgCols.has('guid')) return null;
  const row = db.prepare('SELECT guid FROM message WHERE ROWID = ?').get(BigInt(Math.trunc(rowId))) as
    | Record<string, unknown>
    | undefined;
  if (row === undefined) return null;
  return toStr(row.guid);
}

function readPresentMessageRowIdsOnDb(db: DatabaseSync): Set<number> {
  const msgCols = tableColumns(db, 'message');
  const chatCols = tableColumns(db, 'chat');
  const joinCols = tableColumns(db, 'chat_message_join');
  const out = new Set<number>();
  if (msgCols.size === 0 || chatCols.size === 0 || joinCols.size === 0 || !chatCols.has('guid')) return out;

  const eventFilter = buildEventFilterSql(msgCols);
  const sql = `
    SELECT m.ROWID AS rowid
    FROM message m
    JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
    JOIN chat c ON c.ROWID = cmj.chat_id
    WHERE c.guid IS NOT NULL AND c.guid != ''${eventFilter}
  `;
  const rows = db.prepare(sql).all() as Array<Record<string, unknown>>;
  for (const row of rows) {
    out.add(toNum(row.rowid));
  }
  return out;
}

/** Reads all chats and their participant handles from `chat.db` (strictly read-only). */
export function readChats(dbPath: string): ChatDbChatRow[] {
  return withChatDb(dbPath, (db) => readChatsOnDb(db));
}

/** Reads up to `limit` real messages with `ROWID > afterRowId`, filtering out Tapbacks and system events. */
export function readMessagesSince(
  dbPath: string,
  afterRowId: number,
  limit: number,
  homeDir?: string,
): ChatDbMessageRow[] {
  const safeLimit = Math.max(1, Math.trunc(limit));
  const resolvedHome = homeDir ?? homedir();
  return withChatDb(dbPath, (db) => readMessagesSinceOnDb(db, afterRowId, safeLimit, resolvedHome));
}

/**
 * Reads messages edited (`date_edited > afterEditedRaw`) or retracted (`date_retracted > afterRetractedRaw`)
 * since the last watermark. Returns `[]` on older macOS schemas lacking both columns.
 */
export function readUpdatedMessages(
  dbPath: string,
  afterEditedRaw: bigint | number,
  afterRetractedRaw: bigint | number,
  limit: number,
  homeDir?: string,
): ChatDbMessageRow[] {
  const safeLimit = Math.max(1, Math.trunc(limit));
  const resolvedHome = homeDir ?? homedir();
  const editedThreshold = typeof afterEditedRaw === 'bigint' ? afterEditedRaw : BigInt(Math.trunc(afterEditedRaw));
  const retractedThreshold =
    typeof afterRetractedRaw === 'bigint' ? afterRetractedRaw : BigInt(Math.trunc(afterRetractedRaw));

  return withChatDb(dbPath, (db) =>
    readUpdatedMessagesOnDb(db, editedThreshold, retractedThreshold, safeLimit, resolvedHome),
  );
}

/**
 * Computes a deterministic SHA-256 hex digest over the sorted, deduplicated canonical (`normalizeHandle`) handles of a
 * chat's participant set so group drafts bind strictly to the membership the user confirmed.
 */
export function hashCanonicalParticipants(handles: readonly string[]): string {
  const unique = new Set<string>();
  for (const h of handles) {
    const norm = normalizeHandle(h);
    if (norm !== '') unique.add(norm);
  }
  const sorted = [...unique].sort();
  return createHash('sha256').update(sorted.join('\n'), 'utf8').digest('hex');
}

export interface LiveChatParticipants {
  exists: boolean;
  isGroup: boolean;
  participants: string[];
}

/**
 * Fast read-only single-chat participant lookup against live `chat.db` by `chat.guid = ?`.
 * Returns `null` on any read/schema error so callers can fail closed.
 */
export function readChatParticipantsByGuid(dbPath: string, chatGuid: string): LiveChatParticipants | null {
  if (chatGuid === '') return { exists: false, isGroup: false, participants: [] };
  try {
    return withChatDb(dbPath, (db) => {
      db.exec('BEGIN DEFERRED');
      try {
        const chatCols = tableColumns(db, 'chat');
        if (chatCols.size === 0 || !chatCols.has('guid')) {
          db.exec('COMMIT');
          return null;
        }
        const cCol = (name: string, fallback: string): string => (chatCols.has(name) ? name : fallback);
        const chatRow = db
          .prepare(
            `
            SELECT
              ROWID AS rowid,
              guid,
              ${cCol('chat_identifier', "''")} AS chat_identifier,
              ${cCol('style', '0')} AS style
            FROM chat
            WHERE guid = ?
            ORDER BY ROWID ASC
            LIMIT 1
          `,
          )
          .get(chatGuid) as Record<string, unknown> | undefined;

        if (chatRow === undefined) {
          db.exec('COMMIT');
          return { exists: false, isGroup: false, participants: [] };
        }

        const chatRowId = toNum(chatRow.rowid);
        const guid = toStr(chatRow.guid);
        const participants: string[] = [];
        const hasJoin = tableColumns(db, 'chat_handle_join').size > 0 && tableColumns(db, 'handle').size > 0;
        if (hasJoin) {
          const joinRows = db
            .prepare(
              `
              SELECT h.id AS handle
              FROM chat_handle_join chj
              JOIN handle h ON h.ROWID = chj.handle_id
              WHERE chj.chat_id = ?
              ORDER BY h.ROWID ASC
            `,
            )
            .all(BigInt(chatRowId)) as Array<Record<string, unknown>>;
          for (const row of joinRows) {
            const handle = toStr(row.handle).trim();
            if (handle !== '' && !participants.includes(handle)) participants.push(handle);
          }
        }

        const parsed = parseChatGuid(guid);
        const rawIdentifier = toStr(chatRow.chat_identifier);
        const identifier = rawIdentifier || parsed?.identifier || guid;
        const style = toNum(chatRow.style);
        const isGroup = parsed !== null ? parsed.isGroup : style === 43 || participants.length > 1;
        const finalParticipants =
          participants.length > 0 ? participants : !isGroup && identifier !== '' ? [identifier] : [];

        db.exec('COMMIT');
        return { exists: true, isGroup, participants: finalParticipants };
      } catch (error) {
        try {
          db.exec('ROLLBACK');
        } catch {
          // Ignore rollback failure.
        }
        throw error;
      }
    });
  } catch {
    return null;
  }
}

export interface LiveChatDbMessage {
  exists: boolean;
  guid: string;
  chatGuid: string | null;
  senderHandle: string;
  isFromMe: boolean;
  text: string;
  isRetracted: boolean;
  isNonMessage: boolean;
}

/**
 * Fast read-only single-row primary-key lookup (`WHERE m.ROWID = ?`) against live `chat.db` for real-time trigger
 * revalidation (catching retractions, deletions, unlinks, and edits without waiting for WAL watcher debounce).
 * Returns `null` on any read/schema error so callers fail closed.
 */
export function readLiveMessageByRowId(dbPath: string, rowid: number, _homeDir?: string): LiveChatDbMessage | null {
  if (!Number.isSafeInteger(rowid) || rowid <= 0) {
    return {
      exists: false,
      guid: '',
      chatGuid: null,
      senderHandle: '',
      isFromMe: false,
      text: '',
      isRetracted: false,
      isNonMessage: false,
    };
  }
  try {
    return withChatDb(dbPath, (db) => {
      const msgCols = tableColumns(db, 'message');
      const chatCols = tableColumns(db, 'chat');
      const joinCols = tableColumns(db, 'chat_message_join');
      if (msgCols.size === 0 || chatCols.size === 0 || joinCols.size === 0) return null;

      const hasHandle = tableColumns(db, 'handle').size > 0;
      const mCol = (name: string, fallback: string): string => (msgCols.has(name) ? `m.${name}` : fallback);
      const cCol = (name: string, fallback: string): string => (chatCols.has(name) ? `c.${name}` : fallback);

      const sql = `
        SELECT
          m.ROWID AS rowid,
          ${mCol('guid', "''")} AS guid,
          ${cCol('guid', 'NULL')} AS chat_guid,
          ${cCol('chat_identifier', "''")} AS chat_identifier,
          ${cCol('account_login', "''")} AS account_login,
          ${hasHandle ? 'h.id' : "''"} AS handle_id_str,
          ${mCol('is_from_me', '0')} AS is_from_me,
          ${mCol('date_retracted', '0')} AS date_retracted_raw,
          ${mCol('text', 'NULL')} AS text,
          ${mCol('attributedbody', 'NULL')} AS attributed_body,
          ${mCol('item_type', '0')} AS item_type,
          ${mCol('associated_message_type', '0')} AS associated_message_type
        FROM message m
        LEFT JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
        LEFT JOIN chat c ON c.ROWID = cmj.chat_id
        ${hasHandle ? 'LEFT JOIN handle h ON h.ROWID = m.handle_id' : ''}
        WHERE m.ROWID = ?
        LIMIT 1
      `;
      const row = db.prepare(sql).get(BigInt(Math.trunc(rowid))) as Record<string, unknown> | undefined;
      if (row === undefined) {
        return {
          exists: false,
          guid: '',
          chatGuid: null,
          senderHandle: '',
          isFromMe: false,
          text: '',
          isRetracted: false,
          isNonMessage: false,
        };
      }

      const itemType = toNum(row.item_type);
      const associatedMessageType = toNum(row.associated_message_type);
      const isNonMessage = isNonMessageEvent({ itemType, associatedMessageType });
      const chatGuid = toNullableStr(row.chat_guid);
      const parsedGuid = chatGuid !== null ? parseChatGuid(chatGuid) : null;
      const isGroup = parsedGuid?.isGroup ?? false;
      const isFromMe = toNum(row.is_from_me) !== 0;
      const accountLogin = toStr(row.account_login);
      const chatIdentifier = toStr(row.chat_identifier) || parsedGuid?.identifier || '';
      const handleStr = toStr(row.handle_id_str);
      const senderHandle = isFromMe
        ? (stripAccountLoginPrefix(accountLogin) ?? 'me')
        : handleStr || (!isGroup ? chatIdentifier : '');
      const dateRetractedRaw = toBigInt(row.date_retracted_raw);
      const isRetracted = dateRetractedRaw > 0n;
      const text = isRetracted ? '' : extractMessageText(row.text, row.attributed_body);

      return {
        exists: true,
        guid: toStr(row.guid),
        chatGuid,
        senderHandle,
        isFromMe,
        text,
        isRetracted,
        isNonMessage,
      };
    });
  } catch {
    return null;
  }
}

/** Returns `MAX(ROWID)` from `message` (or `0` when empty). */
export function readMaxRowId(dbPath: string): number {
  return withChatDb(dbPath, (db) => readMaxRowIdOnDb(db));
}

export interface MirroredEditState {
  edited: bigint | number;
  retracted: bigint | number;
}

export interface ChatDbSyncSnapshotOptions {
  afterRowId: number;
  afterEditedRaw?: bigint | number;
  afterRetractedRaw?: bigint | number;
  mirroredRowIds?: ReadonlySet<number>;
  mirroredEditState?: ReadonlyMap<number, MirroredEditState>;
  previousSourceKey?: string | null;
  anchorRowId?: number;
  anchorGuid?: string | null;
  batchLimit?: number;
  homeDir?: string;
}

export interface ChatDbSyncSnapshot {
  maxRowId: number;
  rawMaxRowId: number;
  maxRowGuid?: string | null;
  sourceKey: string;
  sourceReplaced: boolean;
  chats: ChatDbChatRow[];
  presentChatGuids: Set<string>;
  presentMessageRowIds: Set<number>;
  newRows: ChatDbMessageRow[];
  updatedRows: ChatDbMessageRow[];
}

/**
 * Reads `maxRowId`, `sourceKey`, `chats`, active presence sets, `newRows`, and `updatedRows` from a single strictly
 * read-only SQLite transaction (`BEGIN DEFERRED`) so all sync tables observe one consistent WAL snapshot before
 * closing in `finally`. Automatically detects replaced `chat.db` files, late `chat_message_join` linkages, and
 * per-message edit/retraction state changes inside the same snapshot.
 */
export function readSyncSnapshot(dbPath: string, options: ChatDbSyncSnapshotOptions): ChatDbSyncSnapshot {
  const batchLimit = Math.max(1, Math.trunc(options.batchLimit ?? 500));
  const resolvedHome = options.homeDir ?? homedir();
  const requestedAfterRowId = Math.max(0, Math.trunc(options.afterRowId));
  const initialEditedRaw =
    options.afterEditedRaw === undefined
      ? 0n
      : typeof options.afterEditedRaw === 'bigint'
        ? options.afterEditedRaw
        : BigInt(Math.trunc(options.afterEditedRaw));
  const initialRetractedRaw =
    options.afterRetractedRaw === undefined
      ? 0n
      : typeof options.afterRetractedRaw === 'bigint'
        ? options.afterRetractedRaw
        : BigInt(Math.trunc(options.afterRetractedRaw));
  const prevSourceKey = options.previousSourceKey ?? null;
  const anchorRowId = Math.max(0, Math.trunc(options.anchorRowId ?? 0));
  const anchorGuid = typeof options.anchorGuid === 'string' && options.anchorGuid !== '' ? options.anchorGuid : null;

  return withChatDb(dbPath, (db) => {
    db.exec('BEGIN DEFERRED');
    try {
      const st = statSync(dbPath);
      const chats = readChatsOnDb(db);
      const presentChatGuids = new Set<string>();
      for (const chat of chats) presentChatGuids.add(chat.guid);
      const presentMessageRowIds = readPresentMessageRowIdsOnDb(db);

      // Advance `maxRowId` strictly to the max linked `ROWID` so unlinked rows never push the cursor past themselves,
      // while also capturing `rawMaxRowId` across ALL message rows (linked or unlinked) for remote-control arming.
      const rawMaxRowId = readMaxRowIdOnDb(db);
      let maxRowId = 0;
      for (const rowid of presentMessageRowIds) {
        if (rowid > maxRowId) maxRowId = rowid;
      }
      const maxRowGuid = readMessageGuidAtRowIdOnDb(db, maxRowId);
      const sourceKey = `${st.dev}:${st.ino}`;
      let anchorMismatch = false;
      if (anchorRowId > 0 && anchorGuid !== null) {
        const currentAnchorGuid = readMessageGuidAtRowIdOnDb(db, anchorRowId);
        if (currentAnchorGuid !== null && currentAnchorGuid !== anchorGuid) {
          anchorMismatch = true;
        }
      }
      const sourceReplaced =
        requestedAfterRowId > maxRowId ||
        (prevSourceKey !== null && prevSourceKey !== '' && prevSourceKey !== sourceKey) ||
        anchorMismatch;

      const missingRowIds: number[] = [];
      for (const rowid of presentMessageRowIds) {
        if (sourceReplaced) {
          missingRowIds.push(rowid);
        } else if (options.mirroredRowIds !== undefined) {
          if (!options.mirroredRowIds.has(rowid)) missingRowIds.push(rowid);
        } else if (rowid > requestedAfterRowId) {
          missingRowIds.push(rowid);
        }
      }
      missingRowIds.sort((a, b) => a - b);

      const newRows = readMessagesByRowIdsOnDb(db, missingRowIds, batchLimit, resolvedHome);

      let updatedRows: ChatDbMessageRow[] = [];
      if (!sourceReplaced) {
        const missingRowSet = new Set<number>(missingRowIds);
        const changedRowIds = readChangedMessageRowIdsOnDb(
          db,
          missingRowSet,
          options.mirroredEditState,
          initialEditedRaw,
          initialRetractedRaw,
        );
        updatedRows = readMessagesByRowIdsOnDb(db, changedRowIds, batchLimit, resolvedHome);
      }

      db.exec('COMMIT');
      return {
        maxRowId,
        rawMaxRowId,
        maxRowGuid,
        sourceKey,
        sourceReplaced,
        chats,
        presentChatGuids,
        presentMessageRowIds,
        newRows,
        updatedRows,
      };
    } catch (error) {
      try {
        db.exec('ROLLBACK');
      } catch {
        // Ignore rollback failure.
      }
      throw error;
    }
  });
}
