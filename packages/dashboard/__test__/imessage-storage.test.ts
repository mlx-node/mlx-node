import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  type ChatDbMessageRow,
  defaultChatDbPath,
  hashCanonicalParticipants,
  readChatParticipantsByGuid,
  readChats,
  readLiveMessageByRowId,
  readMaxRowId,
  readMessagesSince,
  readSyncSnapshot,
  readUpdatedMessages,
} from '../src/chat/imessage-account/chatdb.js';
import {
  buildContactDirectory,
  findAddressBookDbs,
  loadContactDirectory,
  loadContactsViaAddressBookDb,
  loadContactsViaCNContactStore,
} from '../src/chat/imessage-account/contacts.js';
import {
  assertRealDirectoryChain,
  classifyAttachment,
  OUTBOX_FILE_PREFIX,
  OUTBOX_TTL_MS,
  outboxDir,
  resolveAttachmentPath,
  stageOutboundAttachment,
  sweepOutbox,
  transcodeAudioToWav16k,
  transcodeHeicToJpeg,
  validateAttachmentForSend,
} from '../src/chat/imessage-account/media.js';
import { IMessageMirror, mergeSyncMessageRows } from '../src/chat/imessage-account/mirror.js';
import { unixMsToAppleNs } from '../src/chat/imessage-account/normalize.js';
import {
  AutomationPermission,
  defaultExecFile,
  type ExecFileError,
  type ExecFileFn,
  PRIVACY_URLS,
  probeAllPermissions,
  probeContactsPermission,
  probeFullDiskAccess,
  promptContactsPermission,
} from '../src/chat/imessage-account/permissions.js';
import {
  OutboundRateLimiter,
  SEND_ATTACH_BY_GUID_SCRIPT,
  SEND_ATTACH_BY_PARTICIPANT_SCRIPT,
  SEND_TEXT_BY_GUID_SCRIPT,
  SEND_TEXT_BY_PARTICIPANT_SCRIPT,
  sendIMessage,
} from '../src/chat/imessage-account/sender.js';
import { IMessageWalWatcher } from '../src/chat/imessage-account/watcher.js';

const encoder = new TextEncoder();
const tempDirs: string[] = [];

function makeTempDir(prefix = 'imessage-test-'): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    rmSync(dir, { recursive: true, force: true });
  }
});

function buildTypedStreamBlob(text: string): Uint8Array {
  const payload = encoder.encode(text);
  const lenBytes =
    payload.length < 0x80 ? [payload.length] : [0x81, payload.length & 0xff, (payload.length >> 8) & 0xff];
  const parts = [
    new Uint8Array([0x04, 0x0b]),
    encoder.encode('streamtyped'),
    new Uint8Array([0x81, 0xe8, 0x03, 0x84, 0x01, 0x40, 0x84, 0x84, 0x84, 0x12]),
    encoder.encode('NSAttributedString'),
    new Uint8Array([0x00, 0x84, 0x84, 0x08]),
    encoder.encode('NSObject'),
    new Uint8Array([0x00, 0x85, 0x92, 0x84, 0x84, 0x84, 0x08]),
    encoder.encode('NSString'),
    new Uint8Array([0x01, 0x94, 0x84, 0x01, 0x2b]),
    new Uint8Array(lenBytes),
    payload,
    new Uint8Array([0x86]),
  ];
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

function createSyntheticChatDb(dbPath: string): DatabaseSync {
  const db = new DatabaseSync(dbPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    CREATE TABLE handle (
      ROWID INTEGER PRIMARY KEY,
      id TEXT NOT NULL,
      service TEXT NOT NULL DEFAULT 'iMessage'
    );
    CREATE TABLE chat (
      ROWID INTEGER PRIMARY KEY,
      guid TEXT NOT NULL,
      chat_identifier TEXT NOT NULL,
      display_name TEXT DEFAULT '',
      service_name TEXT DEFAULT 'iMessage',
      account_login TEXT DEFAULT '',
      style INTEGER DEFAULT 45
    );
    CREATE TABLE chat_handle_join (
      chat_id INTEGER NOT NULL,
      handle_id INTEGER NOT NULL
    );
    CREATE TABLE message (
      ROWID INTEGER PRIMARY KEY,
      guid TEXT NOT NULL,
      text TEXT,
      attributedBody BLOB,
      handle_id INTEGER DEFAULT 0,
      date INTEGER DEFAULT 0,
      date_edited INTEGER DEFAULT 0,
      date_retracted INTEGER DEFAULT 0,
      is_from_me INTEGER DEFAULT 0,
      service TEXT DEFAULT 'iMessage',
      item_type INTEGER DEFAULT 0,
      associated_message_type INTEGER DEFAULT 0,
      associated_message_emoji TEXT,
      thread_originator_guid TEXT
    );
    CREATE TABLE chat_message_join (
      chat_id INTEGER NOT NULL,
      message_id INTEGER NOT NULL
    );
    CREATE TABLE attachment (
      ROWID INTEGER PRIMARY KEY,
      guid TEXT NOT NULL,
      filename TEXT,
      transfer_name TEXT,
      mime_type TEXT,
      uti TEXT,
      total_bytes INTEGER DEFAULT 0,
      is_sticker INTEGER DEFAULT 0
    );
    CREATE TABLE message_attachment_join (
      message_id INTEGER NOT NULL,
      attachment_id INTEGER NOT NULL
    );
  `);
  return db;
}

function createAddressBookDb(
  dbPath: string,
  records: ReadonlyArray<{
    pk: number;
    first?: string | null;
    last?: string | null;
    nick?: string | null;
    org?: string | null;
    phones?: string[];
    emails?: string[];
  }>,
): void {
  mkdirSync(join(dbPath, '..'), { recursive: true });
  const db = new DatabaseSync(dbPath);
  try {
    db.exec(`
      CREATE TABLE ZABCDRECORD (
        Z_PK INTEGER PRIMARY KEY,
        ZFIRSTNAME TEXT,
        ZLASTNAME TEXT,
        ZNICKNAME TEXT,
        ZORGANIZATION TEXT
      );
      CREATE TABLE ZABCDPHONENUMBER (
        Z_PK INTEGER PRIMARY KEY AUTOINCREMENT,
        ZOWNER INTEGER,
        ZFULLNUMBER TEXT
      );
      CREATE TABLE ZABCDEMAILADDRESS (
        Z_PK INTEGER PRIMARY KEY AUTOINCREMENT,
        ZOWNER INTEGER,
        ZADDRESS TEXT
      );
    `);
    const insRec = db.prepare(
      'INSERT INTO ZABCDRECORD (Z_PK, ZFIRSTNAME, ZLASTNAME, ZNICKNAME, ZORGANIZATION) VALUES (?, ?, ?, ?, ?)',
    );
    const insPhone = db.prepare('INSERT INTO ZABCDPHONENUMBER (ZOWNER, ZFULLNUMBER) VALUES (?, ?)');
    const insEmail = db.prepare('INSERT INTO ZABCDEMAILADDRESS (ZOWNER, ZADDRESS) VALUES (?, ?)');
    for (const r of records) {
      insRec.run(r.pk, r.first ?? null, r.last ?? null, r.nick ?? null, r.org ?? null);
      for (const phone of r.phones ?? []) insPhone.run(r.pk, phone);
      for (const email of r.emails ?? []) insEmail.run(r.pk, email);
    }
  } finally {
    db.close();
  }
}

describe('chatdb.ts strictly read-only reader', () => {
  it('reads chats, text & attributedBody messages, attachments, edits/retractions, and filters tapbacks', () => {
    const home = makeTempDir('imessage-home-');
    const chatDbPath = defaultChatDbPath(home);
    mkdirSync(join(home, 'Library', 'Messages'), { recursive: true });

    const t1 = Date.UTC(2026, 5, 10, 10, 0, 0);
    const t2 = Date.UTC(2026, 5, 10, 10, 5, 0);
    const t3 = Date.UTC(2026, 5, 10, 10, 10, 0);
    const t4 = Date.UTC(2026, 5, 10, 10, 15, 0);
    const tEdit = Date.UTC(2026, 5, 10, 10, 20, 0);

    const db = createSyntheticChatDb(chatDbPath);
    try {
      db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (?, ?, ?)').run(1, '+15551234567', 'iMessage');
      db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (?, ?, ?)').run(2, 'bob@example.com', 'iMessage');
      db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (?, ?, ?)').run(3, 'me@icloud.com', 'iMessage');

      // 1:1 chat, group chat, self chat
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
      ).run(1, 'iMessage;-;+15551234567', '+15551234567', '', 'iMessage', 'E:me@icloud.com', 45);
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
      ).run(2, 'iMessage;+;chat12345', 'chat12345', 'Launch Team', 'iMessage', 'E:me@icloud.com', 43);
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
      ).run(3, 'iMessage;-;me@icloud.com', 'me@icloud.com', '', 'iMessage', 'E:me@icloud.com', 45);

      db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(1, 1);
      db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(2, 1);
      db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(2, 2);
      db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(3, 3);

      const insMsg = db.prepare(`
        INSERT INTO message (
          ROWID, guid, text, attributedBody, handle_id, date, date_edited, date_retracted,
          is_from_me, service, item_type, associated_message_type, thread_originator_guid
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `);
      const insJoin = db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (?, ?)');

      // 1: plain text message
      insMsg.run(1, 'm-1', 'Plain hello', null, 1, unixMsToAppleNs(t1), 0n, 0n, 0, 'iMessage', 0, 0, null);
      insJoin.run(1, 1);

      // 2: NULL text with attributedBody (macOS 13+ style)
      insMsg.run(
        2,
        'm-2',
        null,
        buildTypedStreamBlob('Decoded from typedstream 🎉'),
        1,
        unixMsToAppleNs(t2),
        0n,
        0n,
        0,
        'iMessage',
        0,
        0,
        'm-1',
      );
      insJoin.run(1, 2);

      // 3: U+FFFC placeholder in text with richer attributedBody + attachment
      insMsg.run(
        3,
        'm-3',
        '\uFFFC',
        buildTypedStreamBlob('\uFFFCPhoto from lunch'),
        1,
        unixMsToAppleNs(t3),
        unixMsToAppleNs(tEdit),
        0n,
        1,
        'iMessage',
        0,
        0,
        null,
      );
      insJoin.run(1, 3);

      // 4: Tapback reaction (must be filtered out)
      insMsg.run(4, 'm-4', 'Loved "Plain hello"', null, 1, unixMsToAppleNs(t4), 0n, 0n, 0, 'iMessage', 0, 2000, null);
      insJoin.run(1, 4);

      // 5: Group rename system event (item_type != 0, must be filtered out)
      insMsg.run(5, 'm-5', null, null, 2, unixMsToAppleNs(t4), 0n, 0n, 0, 'iMessage', 2, 0, null);
      insJoin.run(2, 5);

      // 6: Group chat message
      insMsg.run(6, 'm-6', 'Ship it tomorrow!', null, 2, unixMsToAppleNs(t4), 0n, 0n, 0, 'iMessage', 0, 0, null);
      insJoin.run(2, 6);

      // Attachments on message 3 (one valid ~/, one rejected traversal)
      db.prepare(
        'INSERT INTO attachment (ROWID, guid, filename, transfer_name, mime_type, uti, total_bytes, is_sticker) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
      ).run(
        1,
        'att-1',
        '~/Library/Messages/Attachments/ab/photo.heic',
        'photo.heic',
        'image/heic',
        'public.heic',
        4096,
        0,
      );
      db.prepare(
        'INSERT INTO attachment (ROWID, guid, filename, transfer_name, mime_type, uti, total_bytes, is_sticker) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
      ).run(2, 'att-2', '~/../../etc/passwd', 'passwd', 'text/plain', 'public.plain-text', 128, 0);
      db.prepare('INSERT INTO message_attachment_join (message_id, attachment_id) VALUES (?, ?)').run(3, 1);
      db.prepare('INSERT INTO message_attachment_join (message_id, attachment_id) VALUES (?, ?)').run(3, 2);
    } finally {
      db.close();
    }

    expect(readMaxRowId(chatDbPath)).toBe(6);

    const chats = readChats(chatDbPath);
    expect(chats).toHaveLength(3);
    expect(chats[0]!.isGroup).toBe(false);
    expect(chats[1]!.isGroup).toBe(true);
    expect(chats[1]!.participants).toEqual(['+15551234567', 'bob@example.com']);

    const msgs = readMessagesSince(chatDbPath, 0, 50, home);
    expect(msgs.map((m) => m.rowid)).toEqual([1, 2, 3, 6]);
    expect(msgs[0]!.text).toBe('Plain hello');
    expect(msgs[0]!.dateMs).toBe(t1);
    expect(msgs[1]!.text).toBe('Decoded from typedstream 🎉');
    expect(msgs[1]!.threadOriginatorGuid).toBe('m-1');
    expect(msgs[2]!.text).toBe('Photo from lunch');
    expect(msgs[2]!.isFromMe).toBe(true);
    expect(msgs[2]!.senderHandle).toBe('me@icloud.com');
    expect(msgs[2]!.isEdited).toBe(true);
    expect(msgs[2]!.attachments).toHaveLength(2);
    expect(msgs[2]!.attachments[0]!.resolvedPath).toBe(
      join(home, 'Library', 'Messages', 'Attachments', 'ab', 'photo.heic'),
    );
    expect(msgs[2]!.attachments[0]!.kind).toBe('image');
    expect(msgs[2]!.attachments[1]!.resolvedPath).toBeNull();

    const updated = readUpdatedMessages(chatDbPath, 0n, 0n, 50, home);
    expect(updated.map((m) => m.rowid)).toEqual([3]);
  });

  it('survives corrupt attributedBody rows without aborting readMessagesSince or readUpdatedMessages', () => {
    const dir = makeTempDir('imessage-corrupt-blob-');
    const dbPath = join(dir, 'chat.db');
    const t1 = Date.UTC(2026, 5, 10, 10, 0, 0);
    const db = createSyntheticChatDb(dbPath);
    try {
      db.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15551234567');
      db.prepare('INSERT INTO chat (ROWID, guid, chat_identifier) VALUES (1, ?, ?)').run(
        'iMessage;-;+15551234567',
        '+15551234567',
      );
      db.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();
      const ins = db.prepare(
        'INSERT INTO message (ROWID, guid, text, attributedBody, handle_id, date, date_edited, is_from_me) VALUES (?, ?, ?, ?, 1, ?, ?, 0)',
      );
      const joinStmt = db.prepare('INSERT INTO chat_message_join VALUES (1, ?)');

      // Row 1: corrupt/garbage bplist00 blob with NULL text
      const bogus = new Uint8Array(64);
      bogus.set(encoder.encode('bplist00'), 0);
      bogus.fill(0xff, 8);
      ins.run(1, 'corrupt-1', null, bogus, unixMsToAppleNs(t1), unixMsToAppleNs(t1 + 1000));
      joinStmt.run(1);

      // Row 2: normal sibling row must still decode cleanly
      ins.run(2, 'good-2', 'Still readable', null, unixMsToAppleNs(t1 + 2000), unixMsToAppleNs(t1 + 3000));
      joinStmt.run(2);
    } finally {
      db.close();
    }

    const msgs = readMessagesSince(dbPath, 0, 50, dir);
    expect(msgs.map((m) => ({ rowid: m.rowid, text: m.text }))).toEqual([
      { rowid: 1, text: '' },
      { rowid: 2, text: 'Still readable' },
    ]);
    const updated = readUpdatedMessages(dbPath, 0n, 0n, 50, dir);
    expect(updated.map((m) => m.rowid)).toEqual([1, 2]);
  });

  it('gracefully degrades when optional macOS columns are missing', () => {
    const dir = makeTempDir('imessage-legacy-');
    const dbPath = join(dir, 'chat.db');
    const db = new DatabaseSync(dbPath);
    try {
      db.exec(`
        CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id TEXT);
        CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, guid TEXT, chat_identifier TEXT);
        CREATE TABLE chat_handle_join (chat_id INTEGER, handle_id INTEGER);
        CREATE TABLE message (ROWID INTEGER PRIMARY KEY, guid TEXT, text TEXT, handle_id INTEGER, date INTEGER, is_from_me INTEGER);
        CREATE TABLE chat_message_join (chat_id INTEGER, message_id INTEGER);
        INSERT INTO handle VALUES (1, '+15550001111');
        INSERT INTO chat VALUES (1, 'SMS;-;+15550001111', '+15550001111');
        INSERT INTO chat_handle_join VALUES (1, 1);
        INSERT INTO message VALUES (1, 'legacy-1', 'Legacy SMS', 1, 1000, 0);
        INSERT INTO chat_message_join VALUES (1, 1);
      `);
    } finally {
      db.close();
    }

    const chats = readChats(dbPath);
    expect(chats).toHaveLength(1);
    expect(chats[0]!.service).toBe('SMS');

    const msgs = readMessagesSince(dbPath, 0, 50, dir);
    expect(msgs).toHaveLength(1);
    expect(msgs[0]!.text).toBe('Legacy SMS');
    expect(msgs[0]!.attachments).toEqual([]);
    expect(readUpdatedMessages(dbPath, 0n, 0n, 50, dir)).toEqual([]);
  });
});

describe('contacts.ts CNContactStore + AddressBook fallback', () => {
  it('loads contacts from AddressBook-v22.abcddb root and Sources subdirs and resolves handles/names', async () => {
    const home = makeTempDir('imessage-ab-');
    const abRoot = join(home, 'Library', 'Application Support', 'AddressBook');
    createAddressBookDb(join(abRoot, 'AddressBook-v22.abcddb'), [
      { pk: 1, first: 'Alice', last: 'Smith', phones: ['(555) 123-4567'], emails: ['Alice@Example.com'] },
    ]);
    createAddressBookDb(join(abRoot, 'Sources', 'icloud-source-1', 'AddressBook-v22.abcddb'), [
      { pk: 1, first: 'Bob', last: 'Jones', emails: ['bob@example.com'] },
      { pk: 2, org: 'Acme Support', phones: ['+44 20 7946 0958'] },
    ]);

    const found = findAddressBookDbs(home);
    expect(found).toHaveLength(2);

    const abEntries = loadContactsViaAddressBookDb(home);
    expect(abEntries).toHaveLength(3);

    // Mock CNContactStore returning unauthorized -> falls back to AddressBook
    const unauthorizedExec: ExecFileFn = vi.fn(async () => ({
      stdout: JSON.stringify({ authorized: false, entries: [] }),
      stderr: '',
    }));

    const { directory, viaAddressBook } = await loadContactDirectory({
      homeDir: home,
      platform: 'darwin',
      execFileFn: unauthorizedExec,
    });
    expect(viaAddressBook).toBe(true);
    expect(directory.source()).toBe('addressbook-db');
    expect(directory.count()).toBe(3);
    expect(directory.resolveHandle('+15551234567')).toBe('Alice Smith');
    expect(directory.resolveHandle('555-123-4567')).toBe('Alice Smith');
    expect(directory.resolveHandle('alice@example.com')).toBe('Alice Smith');
    expect(directory.resolveHandle('+442079460958')).toBe('Acme Support');
    expect(directory.findHandlesByName('alice')).toEqual(['+15551234567', 'alice@example.com']);
    expect(directory.findHandlesByName('Jones')).toEqual(['bob@example.com']);
  });

  it('prefers CNContactStore when authorized', async () => {
    const authorizedExec: ExecFileFn = vi.fn(async () => ({
      stdout: JSON.stringify({
        authorized: true,
        entries: [{ displayName: 'Charlie Brown', phones: ['+15558887777'], emails: [] }],
      }),
      stderr: '',
    }));

    const entries = await loadContactsViaCNContactStore(authorizedExec, 'darwin');
    expect(entries).toHaveLength(1);

    const { directory, viaAddressBook } = await loadContactDirectory({
      homeDir: makeTempDir('imessage-empty-'),
      platform: 'darwin',
      execFileFn: authorizedExec,
    });
    expect(viaAddressBook).toBe(false);
    expect(directory.source()).toBe('cncontactstore');
    expect(directory.resolveHandle('555-888-7777')).toBe('Charlie Brown');
  });
});

describe('mirror.ts incremental SQLite FTS5 mirror', () => {
  it('syncs incrementally, updates edits/retractions, searches FTS5 with filters, resolves targets, and updates contacts', () => {
    const dir = makeTempDir('imessage-mirror-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror', 'mirror.sqlite');

    const t1 = Date.UTC(2026, 5, 1, 9, 0, 0);
    const t2 = Date.UTC(2026, 5, 2, 10, 0, 0);
    const t3 = Date.UTC(2026, 5, 3, 11, 0, 0);
    const t4 = Date.UTC(2026, 5, 4, 12, 0, 0);

    const chatDb = createSyntheticChatDb(chatDbPath);
    try {
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15551234567');
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (2, ?)').run('bob@example.com');
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (3, ?)').run('me@icloud.com');

      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(1, 'iMessage;-;+15551234567', '+15551234567', '', 'iMessage', 'E:me@icloud.com', 45);
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(2, 'iMessage;+;chat777', 'chat777', 'Trip Planning', 'iMessage', 'E:me@icloud.com', 43);
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(3, 'iMessage;-;me@icloud.com', 'me@icloud.com', '', 'iMessage', 'E:me@icloud.com', 45);

      chatDb.prepare('INSERT INTO chat_handle_join VALUES (1, 1), (2, 1), (2, 2), (3, 3)').run();

      const ins = chatDb.prepare(
        'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, ?, ?, ?, ?)',
      );
      const joinStmt = chatDb.prepare('INSERT INTO chat_message_join VALUES (?, ?)');
      ins.run(1, 'g1', 'Let us book flights to Kyoto next month', 1, unixMsToAppleNs(t1), 0, 'iMessage');
      joinStmt.run(1, 1);
      ins.run(2, 'g2', 'Sounds great! Checking Kyoto hotel options', 1, unixMsToAppleNs(t2), 1, 'iMessage');
      joinStmt.run(1, 2);
      ins.run(3, 'g3', 'Bob confirmed the cabin reservation for July', 2, unixMsToAppleNs(t3), 0, 'iMessage');
      joinStmt.run(2, 3);
      ins.run(4, 'g4', 'Self reminder: buy groceries', 3, unixMsToAppleNs(t4), 1, 'iMessage');
      joinStmt.run(3, 4);
    } finally {
      chatDb.close();
    }

    const contactsV1 = buildContactDirectory(
      [
        { displayName: 'Alice Smith', phones: ['+15551234567'], emails: [] },
        { displayName: 'Bob Jones', phones: [], emails: ['bob@example.com'] },
        { displayName: 'Diana New', phones: ['+15554443333'], emails: [] },
      ],
      'addressbook-db',
    );

    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    expect(mirror.isOpen()).toBe(true);
    // Verify file mode on POSIX
    if (process.platform !== 'win32') {
      expect(statSync(join(dir, 'mirror')).mode & 0o777).toBe(0o700);
      expect(statSync(mirrorPath).mode & 0o777).toBe(0o600);
    }

    const sync1 = mirror.syncFromChatDb(chatDbPath, contactsV1, dir);
    expect(sync1.newMessages).toHaveLength(4);
    expect(sync1.updatedMessages).toHaveLength(0);
    expect(sync1.stats.chatCount).toBe(3);
    expect(sync1.stats.messageCount).toBe(4);
    expect(sync1.stats.contactCount).toBe(3);
    expect(mirror.lastRowId()).toBe(4);

    // Self-chat detection
    const selfChats = mirror.detectedSelfChats();
    expect(selfChats).toHaveLength(1);
    expect(selfChats[0]!.guid).toBe('iMessage;-;me@icloud.com');

    // listChats sorted by lastMessageAt DESC + query filter
    const allChats = mirror.listChats();
    expect(allChats.map((c) => c.guid)).toEqual([
      'iMessage;-;me@icloud.com',
      'iMessage;+;chat777',
      'iMessage;-;+15551234567',
    ]);
    expect(allChats[2]!.displayName).toBe('Alice Smith');
    // Matches both Alice's 1:1 chat and the Trip Planning group chat she participates in
    expect(mirror.listChats({ query: 'alice' })).toHaveLength(2);
    expect(mirror.listChats({ query: 'Trip Planning' })).toHaveLength(1);

    // getMessages returns newest N ordered oldest-first
    const history = mirror.getMessages({ chatGuid: 'iMessage;-;+15551234567', limit: 1 });
    expect(history.total).toBe(2);
    expect(history.messages.map((m) => m.rowid)).toEqual([2]);
    const fullHistory = mirror.getMessages({ chatGuid: 'iMessage;-;+15551234567', limit: 10 });
    expect(fullHistory.messages.map((m) => m.rowid)).toEqual([1, 2]);

    // FTS5 search with contact filter, date range, and special operators
    const kyotoHits = mirror.searchMessages({ query: 'Kyoto', contact: 'Alice' });
    expect(kyotoHits).toHaveLength(2);
    expect(kyotoHits[0]!.chatName).toBe('Alice Smith');

    const dateFiltered = mirror.searchMessages({ query: 'Kyoto', sinceMs: t2, untilMs: t2 });
    expect(dateFiltered.map((h) => h.message.rowid)).toEqual([2]);

    const bobOnly = mirror.searchMessages({ query: 'Kyoto', contact: 'Bob' });
    expect(bobOnly).toHaveLength(0);

    // FTS5 operator safety (must not throw)
    expect(mirror.searchMessages({ query: 'NOT OR NEAR* foo-bar+baz' })).toEqual([]);

    // Target resolution
    expect(mirror.resolveTarget('iMessage;+;chat777')).toEqual({
      chatGuid: 'iMessage;+;chat777',
      handle: null,
      displayName: 'Trip Planning (group: Alice Smith, Bob Jones)',
      service: 'iMessage',
      isGroup: true,
    });
    expect(mirror.resolveTarget('(555) 123-4567')).toEqual({
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      displayName: 'Alice Smith',
      service: 'iMessage',
      isGroup: false,
    });
    expect(mirror.resolveTarget('Diana New')).toEqual({
      chatGuid: null,
      handle: '+15554443333',
      displayName: 'Diana New',
      service: null,
      isGroup: false,
    });
    expect(mirror.resolveTarget('newperson@example.com')).toEqual({
      chatGuid: null,
      handle: 'newperson@example.com',
      displayName: null,
      service: null,
      isGroup: false,
    });
    expect(mirror.resolveTarget('unknown gibberish name')).toBeNull();

    // Incremental sync: add a new message, edit message 1, retract message 3
    const t5 = Date.UTC(2026, 5, 5, 13, 0, 0);
    const tEdit = Date.UTC(2026, 5, 5, 13, 1, 0);
    const tRetract = Date.UTC(2026, 5, 5, 13, 2, 0);
    const chatDb2 = new DatabaseSync(chatDbPath);
    try {
      chatDb2
        .prepare(
          'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(5, 'g5', 'Booked Osaka train passes too', 1, unixMsToAppleNs(t5), 0, 'iMessage');
      chatDb2.prepare('INSERT INTO chat_message_join VALUES (1, 5)').run();
      chatDb2
        .prepare('UPDATE message SET text = ?, date_edited = ? WHERE ROWID = 1')
        .run('Let us book flights to Sapporo next month', unixMsToAppleNs(tEdit));
      chatDb2
        .prepare('UPDATE message SET text = NULL, date_retracted = ? WHERE ROWID = 3')
        .run(unixMsToAppleNs(tRetract));
    } finally {
      chatDb2.close();
    }

    const sync2 = mirror.syncFromChatDb(chatDbPath, contactsV1, dir);
    expect(sync2.newMessages.map((m) => m.rowid)).toEqual([5]);
    expect(sync2.updatedMessages.map((m) => m.rowid).sort((a, b) => a - b)).toEqual([1, 3]);

    // Edited word is now searchable; old retracted word is removed from FTS5!
    expect(mirror.searchMessages({ query: 'Sapporo' }).map((h) => h.message.rowid)).toEqual([1]);
    expect(mirror.searchMessages({ query: 'cabin' })).toEqual([]);
    expect(mirror.getChatByGuid('iMessage;+;chat777')?.lastMessagePreview).toBe('[Message unsent]');

    // Contact rename refreshes chat display name + FTS5 sender/chat columns
    const contactsV2 = buildContactDirectory(
      [{ displayName: 'Alicia Sterling', phones: ['+15551234567'], emails: [] }],
      'cncontactstore',
    );
    mirror.upsertContacts(contactsV2);
    expect(mirror.getChatByGuid('iMessage;-;+15551234567')?.displayName).toBe('Alicia Sterling');
    expect(mirror.searchMessages({ query: 'Sterling' }).length).toBeGreaterThan(0);

    // Re-open persists contacts, FTS5 index, and target resolution
    mirror.close();
    expect(mirror.isOpen()).toBe(false);

    const reopened = new IMessageMirror(mirrorPath);
    reopened.open();
    expect(reopened.lastRowId()).toBe(5);
    expect(reopened.resolveTarget('Alicia Sterling')?.chatGuid).toBe('iMessage;-;+15551234567');
    expect(
      reopened.searchMessages({ query: 'Osaka', chatGuid: 'iMessage;-;+15551234567' }).map((h) => h.message.rowid),
    ).toEqual([5]);

    // Reset clears everything cleanly
    reopened.reset();
    expect(reopened.stats().messageCount).toBe(0);
    expect(reopened.stats().chatCount).toBe(0);
    expect(reopened.lastRowId()).toBe(0);
    reopened.close();
    expect(reopened.isOpen()).toBe(false);
  });

  it('syncs more than 500 messages cleanly across multiple 500-row batches', () => {
    const dir = makeTempDir('imessage-batch-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const chatDb = createSyntheticChatDb(chatDbPath);
    try {
      chatDb.exec('BEGIN');
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15559998888');
      chatDb
        .prepare('INSERT INTO chat (ROWID, guid, chat_identifier, service_name) VALUES (1, ?, ?, ?)')
        .run('iMessage;-;+15559998888', '+15559998888', 'iMessage');
      chatDb.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();
      const ins = chatDb.prepare(
        'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me) VALUES (?, ?, ?, 1, ?, 0)',
      );
      const insJoin = chatDb.prepare('INSERT INTO chat_message_join VALUES (1, ?)');
      const baseMs = Date.UTC(2026, 5, 1, 0, 0, 0);
      for (let i = 1; i <= 525; i++) {
        ins.run(i, `batch-${i}`, `Batch message number ${i}`, unixMsToAppleNs(baseMs + i * 1000));
        insJoin.run(i);
      }
      chatDb.exec('COMMIT');
    } finally {
      chatDb.close();
    }

    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      const res = mirror.syncFromChatDb(chatDbPath, buildContactDirectory([], 'none'), dir);
      expect(res.newMessages).toHaveLength(525);
      expect(res.stats.messageCount).toBe(525);
      expect(mirror.lastRowId()).toBe(525);
      expect(mirror.searchMessages({ query: '525' }).map((h) => h.message.rowid)).toEqual([525]);
    } finally {
      mirror.close();
    }
  });

  it('resolves outbound targets strictly by exact chat GUID or canonical handle without cross-country last10 collisions', () => {
    const dir = makeTempDir('imessage-canonical-target-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const tOld = Date.UTC(2026, 5, 1, 10, 0, 0);
    const tNew = Date.UTC(2026, 5, 2, 10, 0, 0);

    const chatDb = createSyntheticChatDb(chatDbPath);
    try {
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15551234567');
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (2, ?)').run('+445551234567');

      // Older US chat (+15551234567) vs newer UK chat (+445551234567) sharing identical last 10 digits!
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(1, 'iMessage;-;+15551234567', '+15551234567', '', 'iMessage', 'E:me@icloud.com', 45);
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(2, 'iMessage;-;+445551234567', '+445551234567', '', 'iMessage', 'E:me@icloud.com', 45);
      chatDb.prepare('INSERT INTO chat_handle_join VALUES (1, 1), (2, 2)').run();

      const ins = chatDb.prepare(
        'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, ?, ?, 0, ?)',
      );
      const joinStmt = chatDb.prepare('INSERT INTO chat_message_join VALUES (?, ?)');
      ins.run(1, 'us-1', 'Old US message', 1, unixMsToAppleNs(tOld), 'iMessage');
      joinStmt.run(1, 1);
      ins.run(2, 'uk-1', 'Newer UK message', 2, unixMsToAppleNs(tNew), 'iMessage');
      joinStmt.run(2, 2);
    } finally {
      chatDb.close();
    }

    const contacts = buildContactDirectory(
      [{ displayName: 'US Alice', phones: ['+1 (555) 123-4567'], emails: [] }],
      'addressbook-db',
    );
    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      mirror.syncFromChatDb(chatDbPath, contacts, dir);

      // Explicit US handle binds strictly to the older US chat, NEVER the newer UK chat!
      expect(mirror.resolveTarget('+15551234567')).toEqual({
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        displayName: 'US Alice',
        service: 'iMessage',
        isGroup: false,
      });

      // Explicit UK handle binds strictly to the UK chat.
      expect(mirror.resolveTarget('+445551234567')).toMatchObject({
        chatGuid: 'iMessage;-;+445551234567',
        handle: '+445551234567',
        isGroup: false,
      });

      // Unknown country code sharing last 10 digits (+335551234567) MUST NOT bind to US/UK chat or US Alice's displayName!
      expect(mirror.resolveTarget('+335551234567')).toEqual({
        chatGuid: null,
        handle: '+335551234567',
        displayName: null,
        service: null,
        isGroup: false,
      });

      // Missing chat.guid returns null directly (never falls through to handle/name matching).
      expect(mirror.resolveTarget('SMS;-;+15551234567')).toBeNull();
    } finally {
      mirror.close();
    }
  });

  it('resolves "me" to the newest address of the Mac owner, and to the chat of that address when there is one', () => {
    const dir = makeTempDir('imessage-owner-target-');
    const chatDbPath = join(dir, 'chat.db');
    const chatDb = createSyntheticChatDb(chatDbPath);
    const addChat = (rowid: number, handle: string, login: string, dateMs: number): void => {
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (?, ?)').run(rowid, handle);
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(rowid, `iMessage;-;${handle}`, handle, '', 'iMessage', login, 45);
      chatDb.prepare('INSERT INTO chat_handle_join VALUES (?, ?)').run(rowid, rowid);
      chatDb
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, 'Hi', ?, ?, 0, 'iMessage')",
        )
        .run(rowid, `m-${rowid}`, rowid, unixMsToAppleNs(dateMs));
      chatDb.prepare('INSERT INTO chat_message_join VALUES (?, ?)').run(rowid, rowid);
    };
    const mirror = new IMessageMirror(join(dir, 'mirror.sqlite'));
    mirror.open();
    try {
      const contacts = buildContactDirectory(
        [{ displayName: 'Sam Doe', phones: ['+1 (555) 000-1111'], emails: [] }],
        'addressbook-db',
      );
      addChat(1, '+15551230001', 'me', Date.UTC(2026, 5, 9));
      addChat(2, '+15551230002', 'E:', Date.UTC(2026, 5, 8));
      mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(mirror.owner()).toEqual({ name: null, handles: [] });
      expect(mirror.resolveTarget('me')).toBeNull();

      addChat(3, '+15551230003', 'E:Sam@Example.com', Date.UTC(2026, 5, 1));
      addChat(4, '+15551230004', 'P:+15550001111', Date.UTC(2026, 5, 2));
      mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(mirror.owner()).toEqual({ name: 'Sam Doe', handles: ['+15550001111', 'sam@example.com'] });
      const own = { chatGuid: null, handle: '+15550001111', displayName: 'Sam Doe', service: null, isGroup: false };
      expect(mirror.resolveTarget('me')).toEqual(own);
      expect(mirror.resolveTarget(' Myself ')).toEqual(own);

      // The Mac was signed in with this address before. It can be the one of somebody else, who the owner writes with.
      addChat(5, 'sam@example.com', 'P:+15550001111', Date.UTC(2026, 5, 20));
      mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(mirror.detectedSelfChats().map((chat) => chat.guid)).toEqual(['iMessage;-;sam@example.com']);
      expect(mirror.resolveTarget('me')).toEqual(own);

      addChat(6, '+15550001111', 'P:+15550001111', Date.UTC(2026, 5, 4));
      mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(mirror.resolveTarget('me')).toMatchObject({
        chatGuid: 'iMessage;-;+15550001111',
        handle: '+15550001111',
        isGroup: false,
      });
    } finally {
      mirror.close();
      chatDb.close();
    }
  });

  it('resolves plain contact names strictly via exact canonical contact handles and rejects ambiguous names/groups', () => {
    const dir = makeTempDir('imessage-name-target-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const tOld = Date.UTC(2026, 5, 1, 10, 0, 0);
    const tNew = Date.UTC(2026, 5, 2, 10, 0, 0);

    const chatDb = createSyntheticChatDb(chatDbPath);
    try {
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+445551234567');
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (2, ?)').run('+15551234567');

      // Only the UK chat (+445551234567) exists initially; its mirrored display_name becomes "Alice" via last10!
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(1, 'iMessage;-;+445551234567', '+445551234567', '', 'iMessage', 'E:me@icloud.com', 45);
      // Two group chats with identical name "Duplicate Group" and one unique group chat "Unique Crew"
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(2, 'iMessage;+;chat-dup-1', 'chat-dup-1', 'Duplicate Group', 'iMessage', 'E:me@icloud.com', 43);
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(3, 'iMessage;+;chat-dup-2', 'chat-dup-2', 'Duplicate Group', 'iMessage', 'E:me@icloud.com', 43);
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(4, 'iMessage;+;chat-uniq', 'chat-uniq', 'Unique Crew', 'iMessage', 'E:me@icloud.com', 43);
      chatDb.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();

      chatDb
        .prepare(
          'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (1, ?, ?, 1, ?, 0, ?)',
        )
        .run('uk-only', 'Hello from UK', unixMsToAppleNs(tNew), 'iMessage');
      chatDb.prepare('INSERT INTO chat_message_join VALUES (1, 1)').run();
    } finally {
      chatDb.close();
    }

    const contacts = buildContactDirectory(
      [
        // Alice has only US +15551234567 (same formatted twice -> still 1 distinct canonical handle)
        { displayName: 'Alice', phones: ['+1 (555) 123-4567', '+15551234567'], emails: [] },
        // Duplicate contact name across two people -> ambiguous!
        { displayName: 'Bob', phones: ['+15550001111'], emails: [] },
        { displayName: 'Bob', phones: ['+15550002222'], emails: [] },
        // Single contact with multiple distinct handles (phone + email) -> ambiguous!
        { displayName: 'Carol', phones: ['+15553334444'], emails: ['carol@example.com'] },
      ],
      'addressbook-db',
    );

    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      mirror.syncFromChatDb(chatDbPath, contacts, dir);

      // Even though the mirrored UK chat's displayName was labeled "Alice" via last10, resolveTarget('Alice')
      // MUST NEVER bind to +445551234567 — it resolves strictly to Alice's canonical +15551234567!
      expect(mirror.getChatByGuid('iMessage;-;+445551234567')?.displayName).toBe('Alice');
      expect(mirror.resolveTarget('Alice')).toEqual({
        chatGuid: null,
        handle: '+15551234567',
        displayName: 'Alice',
        service: null,
        isGroup: false,
      });

      // Now add an older US chat (+15551234567) alongside the newer UK chat (+445551234567):
      // resolveTarget('Alice') MUST bind strictly to the US chat GUID, NEVER the newer UK chat!
      const chatDb2 = new DatabaseSync(chatDbPath);
      try {
        chatDb2
          .prepare(
            'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
          )
          .run(5, 'iMessage;-;+15551234567', '+15551234567', '', 'iMessage', 'E:me@icloud.com', 45);
        chatDb2.prepare('INSERT INTO chat_handle_join VALUES (5, 2)').run();
        chatDb2
          .prepare(
            'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (2, ?, ?, 2, ?, 0, ?)',
          )
          .run('us-old', 'Older US message', unixMsToAppleNs(tOld), 'iMessage');
        chatDb2.prepare('INSERT INTO chat_message_join VALUES (5, 2)').run();
      } finally {
        chatDb2.close();
      }
      mirror.syncFromChatDb(chatDbPath, contacts, dir);

      expect(mirror.resolveTarget('Alice')).toEqual({
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        displayName: 'Alice',
        service: 'iMessage',
        isGroup: false,
      });

      // Ambiguous contacts and duplicate group names MUST return null; unique group name resolves cleanly.
      expect(mirror.resolveTarget('Bob')).toBeNull();
      expect(mirror.resolveTarget('Carol')).toBeNull();
      expect(mirror.resolveTarget('Duplicate Group')).toBeNull();
      expect(mirror.resolveTarget('unique crew')).toEqual({
        chatGuid: 'iMessage;+;chat-uniq',
        handle: null,
        displayName: 'Unique Crew',
        service: 'iMessage',
        isGroup: true,
      });
    } finally {
      mirror.close();
    }
  });

  it('paginates 501+ messages sharing the exact same date_retracted timestamp in readSyncSnapshot without skipping any', () => {
    const dir = makeTempDir('imessage-retract-batch-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const baseMs = Date.UTC(2026, 5, 1, 0, 0, 0);
    const sameRetractNs = unixMsToAppleNs(Date.UTC(2026, 5, 2, 12, 0, 0));

    const chatDb = createSyntheticChatDb(chatDbPath);
    try {
      chatDb.exec('BEGIN');
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15557776666');
      chatDb
        .prepare('INSERT INTO chat (ROWID, guid, chat_identifier, service_name) VALUES (1, ?, ?, ?)')
        .run('iMessage;-;+15557776666', '+15557776666', 'iMessage');
      chatDb.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();
      const ins = chatDb.prepare(
        'INSERT INTO message (ROWID, guid, text, handle_id, date, date_retracted, is_from_me) VALUES (?, ?, ?, 1, ?, 0, 0)',
      );
      const insJoin = chatDb.prepare('INSERT INTO chat_message_join VALUES (1, ?)');
      for (let i = 1; i <= 501; i++) {
        ins.run(i, `ret-${i}`, `RetractableSecretToken item${i}`, unixMsToAppleNs(baseMs + i * 1000));
        insJoin.run(i);
      }
      chatDb.exec('COMMIT');
    } finally {
      chatDb.close();
    }

    const contacts = buildContactDirectory([], 'none');
    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      const initial = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(initial.newMessages).toHaveLength(501);
      expect(mirror.searchMessages({ query: 'item501' })).toHaveLength(1);

      // Retract ALL 501 messages with the EXACT same `date_retracted` timestamp!
      const chatDb2 = new DatabaseSync(chatDbPath);
      try {
        chatDb2.prepare('UPDATE message SET text = NULL, date_retracted = ?').run(sameRetractNs);
      } finally {
        chatDb2.close();
      }

      // Direct readSyncSnapshot (default batch size 500) MUST return all 501 rows across 2 ROWID-paginated batches.
      const snap = readSyncSnapshot(chatDbPath, {
        afterRowId: 501,
        afterEditedRaw: 0n,
        afterRetractedRaw: 0n,
        homeDir: dir,
      });
      expect(snap.updatedRows).toHaveLength(501);
      expect(snap.updatedRows[0]!.rowid).toBe(1);
      expect(snap.updatedRows[500]!.rowid).toBe(501);

      // Applying via mirror.syncFromChatDb retracts all 501 rows and purges item501 from FTS5!
      const res = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(res.updatedMessages).toHaveLength(501);
      expect(mirror.searchMessages({ query: 'RetractableSecretToken' })).toEqual([]);
      expect(mirror.searchMessages({ query: 'item501' })).toEqual([]);
      const hist = mirror.getMessages({ chatGuid: 'iMessage;-;+15557776666', limit: 5 });
      expect(hist.messages.every((m) => m.isRetracted && m.text === '')).toBe(true);
    } finally {
      mirror.close();
    }
  });

  it('merges overlapping new+retracted rows from a sync snapshot and removes original text from FTS5', () => {
    const dir = makeTempDir('imessage-overlap-sync-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');
    const t1 = Date.UTC(2026, 5, 1, 9, 0, 0);
    const tRetract = Date.UTC(2026, 5, 1, 9, 1, 0);

    const chatDb = createSyntheticChatDb(chatDbPath);
    try {
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15551234567');
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(1, 'iMessage;-;+15551234567', '+15551234567', 'Alice', 'iMessage', 'E:me@icloud.com', 45);
      chatDb.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();
      chatDb
        .prepare(
          'INSERT INTO message (ROWID, guid, text, handle_id, date, date_retracted, is_from_me, service) VALUES (1, ?, ?, 1, ?, 0, 0, ?)',
        )
        .run('m-1', 'TopSecretLaunchCode original body', unixMsToAppleNs(t1), 'iMessage');
      chatDb.prepare('INSERT INTO chat_message_join VALUES (1, 1)').run();
    } finally {
      chatDb.close();
    }

    const contacts = buildContactDirectory([], 'none');
    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      // Single-snapshot read from real WAL chat.db works end-to-end.
      const snap1 = readSyncSnapshot(chatDbPath, {
        afterRowId: 0,
        afterEditedRaw: 0n,
        afterRetractedRaw: 0n,
        homeDir: dir,
      });
      expect(snap1.newRows).toHaveLength(1);
      mirror.applySyncSnapshot(snap1, contacts);
      expect(mirror.searchMessages({ query: 'TopSecretLaunchCode' })).toHaveLength(1);

      // Now simulate an overlapping snapshot where rowid 2 appears in BOTH newRows (unretracted original text)
      // AND updatedRows (retracted state), and rowid 1 also overlaps with retracted state!
      const retractRaw = unixMsToAppleNs(tRetract);
      const baseRow = (overrides: Partial<ChatDbMessageRow>): ChatDbMessageRow => ({
        rowid: 2,
        guid: 'm-2',
        chatGuid: 'iMessage;-;+15551234567',
        senderHandle: '+15551234567',
        isFromMe: false,
        dateMs: t1 + 10_000,
        dateEditedMs: 0,
        dateRetractedMs: 0,
        dateEditedRaw: 0n,
        dateRetractedRaw: 0n,
        isEdited: false,
        isRetracted: false,
        text: 'ConfidentialOverlapSecret body',
        threadOriginatorGuid: null,
        service: 'iMessage',
        itemType: 0,
        associatedMessageType: 0,
        associatedMessageEmoji: null,
        attachments: [],
        ...overrides,
      });

      const merged = mergeSyncMessageRows(
        [baseRow({ rowid: 2, isRetracted: false })],
        [baseRow({ rowid: 2, text: '', isRetracted: true, dateRetractedMs: tRetract, dateRetractedRaw: retractRaw })],
      );
      expect(merged.mergedNew).toHaveLength(1);
      expect(merged.mergedNew[0]!.isRetracted).toBe(true);
      expect(merged.mergedUpdated).toEqual([]);

      mirror.applySyncSnapshot(
        {
          maxRowId: 2,
          rawMaxRowId: 2,
          sourceKey: snap1.sourceKey,
          sourceReplaced: false,
          chats: snap1.chats,
          presentChatGuids: snap1.presentChatGuids,
          presentMessageRowIds: new Set([1, 2]),
          newRows: [
            baseRow({ rowid: 1, guid: 'm-1', text: 'TopSecretLaunchCode original body', isRetracted: false }),
            baseRow({ rowid: 2, guid: 'm-2', text: 'ConfidentialOverlapSecret body', isRetracted: false }),
          ],
          updatedRows: [
            baseRow({
              rowid: 1,
              guid: 'm-1',
              text: '',
              isRetracted: true,
              dateRetractedMs: tRetract,
              dateRetractedRaw: retractRaw,
            }),
            baseRow({
              rowid: 2,
              guid: 'm-2',
              text: '',
              isRetracted: true,
              dateRetractedMs: tRetract,
              dateRetractedRaw: retractRaw,
            }),
          ],
        },
        contacts,
      );

      // Both retracted bodies MUST be absent from FTS5 and marked retracted!
      expect(mirror.searchMessages({ query: 'TopSecretLaunchCode' })).toEqual([]);
      expect(mirror.searchMessages({ query: 'ConfidentialOverlapSecret' })).toEqual([]);
      const hist = mirror.getMessages({ chatGuid: 'iMessage;-;+15551234567', limit: 10 });
      expect(hist.messages.every((m) => m.isRetracted && m.text === '')).toBe(true);
    } finally {
      mirror.close();
    }
  });

  it('reconciles deleted messages and deleted chats from source chat.db and purges their FTS5 index entries', () => {
    const dir = makeTempDir('imessage-delete-reconcile-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const t1 = Date.UTC(2026, 5, 1, 9, 0, 0);
    const t2 = Date.UTC(2026, 5, 1, 10, 0, 0);
    const t3 = Date.UTC(2026, 5, 1, 11, 0, 0);
    const t4 = Date.UTC(2026, 5, 1, 12, 0, 0);

    const chatDb = createSyntheticChatDb(chatDbPath);
    try {
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15551234567');
      chatDb.prepare('INSERT INTO handle (ROWID, id) VALUES (2, ?)').run('bob@example.com');

      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(1, 'iMessage;-;+15551234567', '+15551234567', 'Alice', 'iMessage', 'E:me@icloud.com', 45);
      chatDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
        )
        .run(2, 'iMessage;-;bob@example.com', 'bob@example.com', 'Bob', 'iMessage', 'E:me@icloud.com', 45);
      chatDb.prepare('INSERT INTO chat_handle_join VALUES (1, 1), (2, 2)').run();

      const ins = chatDb.prepare(
        'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, ?, ?, 0, ?)',
      );
      const joinStmt = chatDb.prepare('INSERT INTO chat_message_join VALUES (?, ?)');
      ins.run(1, 'keep-1', 'KeepFirstAliceMessage', 1, unixMsToAppleNs(t1), 'iMessage');
      joinStmt.run(1, 1);
      ins.run(2, 'del-msg-2', 'DeletedSecretAliceToken', 1, unixMsToAppleNs(t2), 'iMessage');
      joinStmt.run(1, 2);
      ins.run(3, 'del-chat-msg-3', 'DeletedBobChatSecret', 2, unixMsToAppleNs(t3), 'iMessage');
      joinStmt.run(2, 3);
      ins.run(4, 'keep-4', 'KeepLatestAliceMessage', 1, unixMsToAppleNs(t4), 'iMessage');
      joinStmt.run(1, 4);
    } finally {
      chatDb.close();
    }

    const contacts = buildContactDirectory([], 'none');
    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      const sync1 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync1.stats.chatCount).toBe(2);
      expect(sync1.stats.messageCount).toBe(4);
      expect(mirror.searchMessages({ query: 'DeletedSecretAliceToken' })).toHaveLength(1);
      expect(mirror.searchMessages({ query: 'DeletedBobChatSecret' })).toHaveLength(1);

      // Delete message 2 from chat 1, and delete chat 2 completely (along with its join & message 3).
      // Row 1 and row 4 remain so maxRowId and sourceKey stay identical -> exercises incremental reconciliation!
      const chatDb2 = new DatabaseSync(chatDbPath);
      try {
        chatDb2.prepare('DELETE FROM chat_message_join WHERE message_id = 2').run();
        chatDb2.prepare('DELETE FROM message WHERE ROWID = 2').run();
        chatDb2.prepare('DELETE FROM chat_message_join WHERE chat_id = 2').run();
        chatDb2.prepare('DELETE FROM chat_handle_join WHERE chat_id = 2').run();
        chatDb2.prepare('DELETE FROM chat WHERE ROWID = 2').run();
        chatDb2.prepare('DELETE FROM message WHERE ROWID = 3').run();
      } finally {
        chatDb2.close();
      }

      const sync2 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync2.sourceReplaced).toBe(false);
      expect(sync2.stats.chatCount).toBe(1);
      expect(sync2.stats.messageCount).toBe(2);
      expect(mirror.getChatByGuid('iMessage;-;bob@example.com')).toBeNull();
      expect(mirror.getChatByGuid('iMessage;-;+15551234567')?.messageCount).toBe(2);
      expect(
        mirror.getMessages({ chatGuid: 'iMessage;-;+15551234567', limit: 10 }).messages.map((m) => m.rowid),
      ).toEqual([1, 4]);
      // Both deleted messages MUST return 0 hits in FTS5 search, while surviving messages remain searchable!
      expect(mirror.searchMessages({ query: 'DeletedSecretAliceToken' })).toEqual([]);
      expect(mirror.searchMessages({ query: 'DeletedBobChatSecret' })).toEqual([]);
      expect(mirror.searchMessages({ query: 'KeepFirstAliceMessage' }).map((h) => h.message.rowid)).toEqual([1]);
      expect(mirror.searchMessages({ query: 'KeepLatestAliceMessage' }).map((h) => h.message.rowid)).toEqual([4]);
    } finally {
      mirror.close();
    }
  });

  it('detects a replaced chat.db whose ROWIDs restart at 1, resets watermarks, and imports the new history', () => {
    const dir = makeTempDir('imessage-replace-db-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const t1 = Date.UTC(2026, 5, 1, 9, 0, 0);
    const t2 = Date.UTC(2026, 5, 10, 9, 0, 0);

    // Original chat.db with ROWIDs 1..5
    const oldDb = createSyntheticChatDb(chatDbPath);
    try {
      oldDb.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15551234567');
      oldDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, style) VALUES (1, ?, ?, ?, ?, 45)',
        )
        .run('iMessage;-;+15551234567', '+15551234567', 'Old Alice', 'iMessage');
      oldDb.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();
      const ins = oldDb.prepare(
        'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, 1, ?, 0, ?)',
      );
      const joinStmt = oldDb.prepare('INSERT INTO chat_message_join VALUES (1, ?)');
      for (let i = 1; i <= 5; i++) {
        ins.run(i, `old-guid-${i}`, `OldDatabaseHistoryItem${i}`, unixMsToAppleNs(t1 + i * 1000), 'iMessage');
        joinStmt.run(i);
      }
    } finally {
      oldDb.close();
    }

    const contacts = buildContactDirectory([], 'none');
    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      const sync1 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync1.stats.messageCount).toBe(5);
      expect(mirror.lastRowId()).toBe(5);
      expect(mirror.searchMessages({ query: 'OldDatabaseHistoryItem3' })).toHaveLength(1);

      // Replace chat.db with a brand-new SQLite DB whose ROWIDs restart at 1..2 (lower than old lastRowId = 5!)
      rmSync(chatDbPath, { force: true });
      rmSync(`${chatDbPath}-wal`, { force: true });
      rmSync(`${chatDbPath}-shm`, { force: true });

      const newDb = createSyntheticChatDb(chatDbPath);
      try {
        newDb.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('carol@example.com');
        newDb
          .prepare(
            'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, style) VALUES (1, ?, ?, ?, ?, 45)',
          )
          .run('iMessage;-;carol@example.com', 'carol@example.com', 'Fresh Carol', 'iMessage');
        newDb.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();
        const ins = newDb.prepare(
          'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, 1, ?, 0, ?)',
        );
        const joinStmt = newDb.prepare('INSERT INTO chat_message_join VALUES (1, ?)');
        ins.run(1, 'new-guid-1', 'BrandNewMigrationWelcome', unixMsToAppleNs(t2), 'iMessage');
        joinStmt.run(1);
        ins.run(2, 'new-guid-2', 'BrandNewSecondMessage', unixMsToAppleNs(t2 + 1000), 'iMessage');
        joinStmt.run(2);
      } finally {
        newDb.close();
      }

      const sync2 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync2.sourceReplaced).toBe(true);
      expect(sync2.newMessages.map((m) => m.rowid)).toEqual([1, 2]);
      expect(sync2.stats.chatCount).toBe(1);
      expect(sync2.stats.messageCount).toBe(2);
      expect(mirror.lastRowId()).toBe(2);
      expect(mirror.getChatByGuid('iMessage;-;+15551234567')).toBeNull();
      expect(mirror.getChatByGuid('iMessage;-;carol@example.com')?.messageCount).toBe(2);
      expect(mirror.searchMessages({ query: 'OldDatabaseHistoryItem3' })).toEqual([]);
      expect(mirror.searchMessages({ query: 'BrandNewMigrationWelcome' }).map((h) => h.message.rowid)).toEqual([1]);
      expect(mirror.searchMessages({ query: 'BrandNewSecondMessage' }).map((h) => h.message.rowid)).toEqual([2]);
    } finally {
      mirror.close();
    }
  });

  it('keeps sourceReplaced=false when deleting the oldest message and inserting a new message, and detects in-place anchor guid overwrite', () => {
    const dir = makeTempDir('imessage-oldest-delete-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const t1 = Date.UTC(2026, 5, 1, 9, 0, 0);
    const t2 = Date.UTC(2026, 5, 1, 10, 0, 0);
    const t3 = Date.UTC(2026, 5, 1, 11, 0, 0);
    const t4 = Date.UTC(2026, 5, 1, 12, 0, 0);

    const db = createSyntheticChatDb(chatDbPath);
    try {
      db.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15551234567');
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, style) VALUES (1, ?, ?, ?, ?, 45)',
      ).run('iMessage;-;+15551234567', '+15551234567', 'Alice', 'iMessage');
      db.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();
      const ins = db.prepare(
        'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, 1, ?, 0, ?)',
      );
      const joinStmt = db.prepare('INSERT INTO chat_message_join VALUES (1, ?)');
      ins.run(1, 'oldest-guid-1', 'OldestDeletedSecretPhrase', unixMsToAppleNs(t1), 'iMessage');
      joinStmt.run(1);
      ins.run(2, 'mid-guid-2', 'MiddleSurvivingPhrase', unixMsToAppleNs(t2), 'iMessage');
      joinStmt.run(2);
      ins.run(3, 'anchor-guid-3', 'AnchorSurvivingPhrase', unixMsToAppleNs(t3), 'iMessage');
      joinStmt.run(3);
    } finally {
      db.close();
    }

    const contacts = buildContactDirectory([], 'none');
    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      const sync1 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync1.sourceReplaced).toBe(false);
      expect(sync1.stats.messageCount).toBe(3);
      expect(mirror.searchMessages({ query: 'OldestDeletedSecretPhrase' })).toHaveLength(1);

      // Delete the OLDEST message (ROWID 1) AND insert a new message (ROWID 4) in the same DB!
      const db2 = new DatabaseSync(chatDbPath);
      try {
        db2.prepare('DELETE FROM chat_message_join WHERE message_id = 1').run();
        db2.prepare('DELETE FROM message WHERE ROWID = 1').run();
        db2
          .prepare(
            'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (4, ?, ?, 1, ?, 0, ?)',
          )
          .run('new-guid-4', '/ai trigger after oldest delete', unixMsToAppleNs(t4), 'iMessage');
        db2.prepare('INSERT INTO chat_message_join VALUES (1, 4)').run();
      } finally {
        db2.close();
      }

      const sync2 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync2.sourceReplaced).toBe(false);
      expect(sync2.newMessages.map((m) => m.rowid)).toEqual([4]);
      expect(sync2.stats.messageCount).toBe(3);
      expect(mirror.searchMessages({ query: 'OldestDeletedSecretPhrase' })).toEqual([]);
      expect(mirror.searchMessages({ query: 'MiddleSurvivingPhrase' }).map((h) => h.message.rowid)).toEqual([2]);
      expect(mirror.searchMessages({ query: 'trigger' }).map((h) => h.message.rowid)).toEqual([4]);

      // In-place DB overwrite (same dev:ino, anchor ROWID 4 replaced with a different guid) -> sourceReplaced=true!
      const db3 = new DatabaseSync(chatDbPath);
      try {
        db3
          .prepare('UPDATE message SET guid = ?, text = ? WHERE ROWID = 4')
          .run('overwritten-other-db-guid-4', 'InPlaceReplacedDbMessage');
      } finally {
        db3.close();
      }

      const sync3 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync3.sourceReplaced).toBe(true);
      expect(mirror.searchMessages({ query: 'InPlaceReplacedDbMessage' }).map((h) => h.message.rowid)).toEqual([4]);
    } finally {
      mirror.close();
    }
  });

  it('detects late-arriving retractions whose timestamp is <= an earlier retracted row and removes them from FTS5', () => {
    const dir = makeTempDir('imessage-late-retract-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const t1 = Date.UTC(2026, 5, 1, 9, 0, 0);
    const t2 = Date.UTC(2026, 5, 1, 10, 0, 0);
    const tRetractEarlier = Date.UTC(2026, 5, 1, 11, 0, 0);
    const tRetractLater = Date.UTC(2026, 5, 1, 12, 0, 0);

    const db = createSyntheticChatDb(chatDbPath);
    try {
      db.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15551234567');
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, style) VALUES (1, ?, ?, ?, ?, 45)',
      ).run('iMessage;-;+15551234567', '+15551234567', 'Alice', 'iMessage');
      db.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();
      const ins = db.prepare(
        'INSERT INTO message (ROWID, guid, text, handle_id, date, date_edited, date_retracted, is_from_me, service) VALUES (?, ?, ?, 1, ?, 0, 0, 0, ?)',
      );
      const joinStmt = db.prepare('INSERT INTO chat_message_join VALUES (1, ?)');
      ins.run(1, 'late-ret-1', 'LateRetractedSecretAlpha', unixMsToAppleNs(t1), 'iMessage');
      joinStmt.run(1);
      ins.run(2, 'late-ret-2', 'FirstRetractedSecretBeta', unixMsToAppleNs(t2), 'iMessage');
      joinStmt.run(2);
    } finally {
      db.close();
    }

    const contacts = buildContactDirectory([], 'none');
    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(mirror.searchMessages({ query: 'LateRetractedSecretAlpha' })).toHaveLength(1);
      expect(mirror.searchMessages({ query: 'FirstRetractedSecretBeta' })).toHaveLength(1);

      // Sync 2: retract message 2 with the LATER timestamp `tRetractLater`.
      const db2 = new DatabaseSync(chatDbPath);
      try {
        db2
          .prepare('UPDATE message SET text = NULL, date_retracted = ? WHERE ROWID = 2')
          .run(unixMsToAppleNs(tRetractLater));
      } finally {
        db2.close();
      }
      const sync2 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync2.updatedMessages.map((m) => m.rowid)).toEqual([2]);
      expect(mirror.searchMessages({ query: 'FirstRetractedSecretBeta' })).toEqual([]);
      expect(mirror.searchMessages({ query: 'LateRetractedSecretAlpha' })).toHaveLength(1);

      // Sync 3: message 1 gets a late-arriving retraction with timestamp <= tRetractLater!
      const db3 = new DatabaseSync(chatDbPath);
      try {
        db3
          .prepare('UPDATE message SET text = NULL, date_retracted = ? WHERE ROWID = 1')
          .run(unixMsToAppleNs(tRetractEarlier));
      } finally {
        db3.close();
      }
      const sync3 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync3.updatedMessages.map((m) => m.rowid)).toEqual([1]);
      expect(mirror.searchMessages({ query: 'LateRetractedSecretAlpha' })).toEqual([]);
      expect(mirror.getMessageByRowId(1)?.isRetracted).toBe(true);
      expect(mirror.getMessageByRowId(1)?.text).toBe('');

      // Sync 4: no further changes -> zero redundant updates!
      const sync4 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync4.newMessages).toEqual([]);
      expect(sync4.updatedMessages).toEqual([]);
    } finally {
      mirror.close();
    }
  });

  it('picks up messages linked into chat_message_join after an earlier sync (even behind higher ROWIDs or at tip)', () => {
    const dir = makeTempDir('imessage-late-join-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const t1 = Date.UTC(2026, 5, 1, 9, 0, 0);
    const t2 = Date.UTC(2026, 5, 1, 10, 0, 0);
    const t3 = Date.UTC(2026, 5, 1, 11, 0, 0);
    const t4 = Date.UTC(2026, 5, 1, 12, 0, 0);

    const db = createSyntheticChatDb(chatDbPath);
    try {
      db.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15551234567');
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, style) VALUES (1, ?, ?, ?, ?, 45)',
      ).run('iMessage;-;+15551234567', '+15551234567', 'Alice', 'iMessage');
      db.prepare('INSERT INTO chat_handle_join VALUES (1, 1)').run();

      const ins = db.prepare(
        'INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, 1, ?, 0, ?)',
      );
      const joinStmt = db.prepare('INSERT INTO chat_message_join VALUES (1, ?)');

      // Row 1 linked; Row 2 UNLINKED (no chat_message_join yet!); Row 3 linked (higher ROWID!); Row 4 UNLINKED at tip!
      ins.run(1, 'lj-1', 'InitialLinkedOne', unixMsToAppleNs(t1), 'iMessage');
      joinStmt.run(1);
      ins.run(2, 'lj-2', 'LateLinkedMiddleMessage', unixMsToAppleNs(t2), 'iMessage');
      ins.run(3, 'lj-3', 'HigherRowIdAlreadySynced', unixMsToAppleNs(t3), 'iMessage');
      joinStmt.run(3);
      ins.run(4, 'lj-4', 'LateLinkedTipMessage', unixMsToAppleNs(t4), 'iMessage');
    } finally {
      db.close();
    }

    const contacts = buildContactDirectory([], 'none');
    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      // Sync 1: picks up linked rows 1 and 3; maxRowId advances strictly to 3 (not unlinked tip row 4)!
      const sync1 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync1.newMessages.map((m) => m.rowid)).toEqual([1, 3]);
      expect(mirror.lastRowId()).toBe(3);
      expect(mirror.mirroredRowIds()).toEqual(new Set([1, 3]));
      expect(mirror.searchMessages({ query: 'LateLinkedMiddleMessage' })).toEqual([]);
      expect(mirror.searchMessages({ query: 'LateLinkedTipMessage' })).toEqual([]);

      // Link BOTH row 2 (behind higher synced row 3) and row 4 (tip) into chat_message_join before Sync 2!
      const db2 = new DatabaseSync(chatDbPath);
      try {
        db2.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (1, 2), (1, 4)').run();
      } finally {
        db2.close();
      }

      const sync2 = mirror.syncFromChatDb(chatDbPath, contacts, dir);
      expect(sync2.sourceReplaced).toBe(false);
      expect(sync2.newMessages.map((m) => m.rowid)).toEqual([2, 4]);
      expect(mirror.lastRowId()).toBe(4);
      expect(mirror.stats().messageCount).toBe(4);
      expect(mirror.searchMessages({ query: 'LateLinkedMiddleMessage' }).map((h) => h.message.rowid)).toEqual([2]);
      expect(mirror.searchMessages({ query: 'LateLinkedTipMessage' }).map((h) => h.message.rowid)).toEqual([4]);
    } finally {
      mirror.close();
    }
  });

  it('rejects bare-name collisions between a contact and a group chat and discloses group members on resolution', () => {
    const dir = makeTempDir('imessage-group-collision-');
    const chatDbPath = join(dir, 'chat.db');
    const mirrorPath = join(dir, 'mirror.sqlite');

    const db = createSyntheticChatDb(chatDbPath);
    try {
      db.prepare('INSERT INTO handle (ROWID, id) VALUES (1, ?)').run('+15550001111');
      db.prepare('INSERT INTO handle (ROWID, id) VALUES (2, ?)').run('+15550002222');
      db.prepare('INSERT INTO handle (ROWID, id) VALUES (3, ?)').run('+15550003333');
      db.prepare('INSERT INTO handle (ROWID, id) VALUES (4, ?)').run('+15550004444');
      db.prepare('INSERT INTO handle (ROWID, id) VALUES (5, ?)').run('+15550005555');

      // Group chat named "Alex" (collides with contact named "Alex"!)
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, style) VALUES (1, ?, ?, ?, ?, 43)',
      ).run('iMessage;+;chat-alex-group', 'chat-alex-group', 'Alex', 'iMessage');
      db.prepare('INSERT INTO chat_handle_join VALUES (1, 1), (1, 2)').run();

      // Unique group chat named "Weekend Trip" (no contact with this name) with 2 members
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, style) VALUES (2, ?, ?, ?, ?, 43)',
      ).run('iMessage;+;chat-weekend', 'chat-weekend', 'Weekend Trip', 'iMessage');
      db.prepare('INSERT INTO chat_handle_join VALUES (2, 1), (2, 2)').run();

      // Unique group chat with 5 members to verify concise "+N more" truncation
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, style) VALUES (3, ?, ?, ?, ?, 43)',
      ).run('iMessage;+;chat-big', 'chat-big', 'Big Squad', 'iMessage');
      db.prepare('INSERT INTO chat_handle_join VALUES (3, 1), (3, 2), (3, 3), (3, 4), (3, 5)').run();
    } finally {
      db.close();
    }

    const contacts = buildContactDirectory(
      [
        { displayName: 'Alex', phones: ['+15550001111'], emails: [] },
        { displayName: 'Maya', phones: ['+15550002222'], emails: [] },
        { displayName: 'Sam', phones: ['+15550003333'], emails: [] },
        { displayName: 'Zoe', phones: ['+15550004444'], emails: [] },
        { displayName: 'Liam', phones: ['+15550005555'], emails: [] },
      ],
      'addressbook-db',
    );

    const mirror = new IMessageMirror(mirrorPath);
    mirror.open();
    try {
      mirror.syncFromChatDb(chatDbPath, contacts, dir);

      // Bare name "Alex" matches BOTH a contact and a group chat -> MUST return null!
      expect(mirror.resolveTarget('Alex')).toBeNull();
      expect(mirror.resolveTarget('alex')).toBeNull();

      // Explicit chat.guid for the group still resolves AND discloses group membership!
      expect(mirror.resolveTarget('iMessage;+;chat-alex-group')).toEqual({
        chatGuid: 'iMessage;+;chat-alex-group',
        handle: null,
        displayName: 'Alex (group: Alex, Maya)',
        service: 'iMessage',
        isGroup: true,
      });

      // Explicit handle for the contact still resolves to the person!
      expect(mirror.resolveTarget('+15550001111')).toEqual({
        chatGuid: null,
        handle: '+15550001111',
        displayName: 'Alex',
        service: null,
        isGroup: false,
      });

      // Unique group name "Weekend Trip" resolves and discloses member names!
      expect(mirror.resolveTarget('Weekend Trip')).toEqual({
        chatGuid: 'iMessage;+;chat-weekend',
        handle: null,
        displayName: 'Weekend Trip (group: Alex, Maya)',
        service: 'iMessage',
        isGroup: true,
      });

      // Large group (> 4 members) caps member list concisely with "+1 more"
      expect(mirror.resolveTarget('Big Squad')).toEqual({
        chatGuid: 'iMessage;+;chat-big',
        handle: null,
        displayName: 'Big Squad (group: Alex, Maya, Sam, Zoe +1 more)',
        service: 'iMessage',
        isGroup: true,
      });
      expect(mirror.resolveTarget('iMessage;+;chat-big')?.displayName).toBe(
        'Big Squad (group: Alex, Maya, Sam, Zoe +1 more)',
      );
    } finally {
      mirror.close();
    }
  });
});

describe('media.ts path validation, classification, transcoding, staging & sweep', () => {
  it('resolves attachment paths safely and rejects traversal/relative paths', () => {
    const home = '/Users/tester';
    expect(resolveAttachmentPath('~/Library/Messages/Attachments/a.jpg', home)).toBe(
      '/Users/tester/Library/Messages/Attachments/a.jpg',
    );
    expect(resolveAttachmentPath('/var/tmp/file.png', home)).toBe('/var/tmp/file.png');
    expect(resolveAttachmentPath('relative/file.png', home)).toBeNull();
    expect(resolveAttachmentPath('~/../secret.txt', home)).toBeNull();
    expect(resolveAttachmentPath('/Users/tester/../../etc/passwd', home)).toBeNull();
    expect(resolveAttachmentPath(null, home)).toBeNull();
  });

  it('classifies images, HEIC, audio, WAV, video, documents, and other', () => {
    expect(classifyAttachment('image/heic', 'public.heic', 'IMG_001.HEIC')).toEqual({
      kind: 'image',
      needsHeicTranscode: true,
      needsAudioTranscode: false,
    });
    expect(classifyAttachment('image/jpeg', null, 'photo.jpg')).toEqual({
      kind: 'image',
      needsHeicTranscode: false,
      needsAudioTranscode: false,
    });
    expect(classifyAttachment('audio/x-caf', 'com.apple.coreaudio-format', 'voice.caf')).toEqual({
      kind: 'audio',
      needsHeicTranscode: false,
      needsAudioTranscode: true,
    });
    expect(classifyAttachment('audio/wav', null, 'clip.wav')).toEqual({
      kind: 'audio',
      needsHeicTranscode: false,
      needsAudioTranscode: false,
    });
    expect(classifyAttachment('video/quicktime', null, 'clip.mov').kind).toBe('video');
    expect(classifyAttachment('application/pdf', null, 'report.pdf').kind).toBe('document');
    expect(classifyAttachment('application/octet-stream', null, 'blob.bin').kind).toBe('other');
  });

  it('invokes sips/afconvert with exact arguments and caches transcoded outputs', async () => {
    const dir = makeTempDir('imessage-transcode-');
    const heic = join(dir, 'pic.heic');
    const caf = join(dir, 'voice.caf');
    const cacheDir = join(dir, 'cache');
    writeFileSync(heic, 'fake-heic-bytes');
    writeFileSync(caf, 'fake-caf-bytes');

    const calls: Array<{ file: string; args: readonly string[] }> = [];
    const mockExec: ExecFileFn = async (file, args) => {
      calls.push({ file, args });
      const outPath = file === '/usr/bin/sips' ? args[args.length - 1]! : args[args.length - 1]!;
      writeFileSync(outPath, 'transcoded-output');
      return { stdout: '', stderr: '' };
    };

    const jpg1 = await transcodeHeicToJpeg(heic, cacheDir, mockExec);
    const jpg2 = await transcodeHeicToJpeg(heic, cacheDir, mockExec);
    expect(jpg1).toBe(jpg2);
    expect(calls).toHaveLength(1);
    expect(calls[0]!.file).toBe('/usr/bin/sips');
    expect(calls[0]!.args).toEqual(['-s', 'format', 'jpeg', '--resampleHeightWidthMax', '2000', heic, '--out', jpg1]);

    const wav1 = await transcodeAudioToWav16k(caf, cacheDir, mockExec);
    const wav2 = await transcodeAudioToWav16k(caf, cacheDir, mockExec);
    expect(wav1).toBe(wav2);
    expect(calls).toHaveLength(2);
    expect(calls[1]!.file).toBe('/usr/bin/afconvert');
    expect(calls[1]!.args).toEqual(['-f', 'WAVE', '-d', 'LEI16@16000', '-c', '1', caf, wav1]);
  });

  it('validates, stages into ~/Pictures/Portato/Outbox, and sweeps expired files', () => {
    const home = makeTempDir('imessage-outbox-');
    const src = join(home, 'my photo (1).png');
    const emptyFile = join(home, 'empty.txt');
    writeFileSync(src, 'png-bytes');
    writeFileSync(emptyFile, '');

    expect(validateAttachmentForSend(src).ok).toBe(true);
    expect(validateAttachmentForSend(emptyFile).ok).toBe(false);
    expect(validateAttachmentForSend(home).ok).toBe(false);
    expect(validateAttachmentForSend('relative.png').ok).toBe(false);

    const tOld = 1_700_000_000_000;
    const tFresh = tOld + OUTBOX_TTL_MS - 1_000;
    const stagedOld = stageOutboundAttachment(src, home, tOld);
    const stagedFresh = stageOutboundAttachment(src, home, tFresh);

    expect(stagedOld.stagedPath.startsWith(outboxDir(home))).toBe(true);
    expect(readFileSync(stagedOld.stagedPath, 'utf8')).toBe('png-bytes');
    if (process.platform !== 'win32') {
      expect(statSync(outboxDir(home)).mode & 0o777).toBe(0o700);
      expect(statSync(stagedOld.stagedPath).mode & 0o777).toBe(0o600);
    }

    const removed = sweepOutbox(home, tOld + OUTBOX_TTL_MS + 100);
    expect(removed).toBe(1);
    expect(existsSync(stagedOld.stagedPath)).toBe(false);
    expect(existsSync(stagedFresh.stagedPath)).toBe(true);

    stagedFresh.cleanup();
    expect(existsSync(stagedFresh.stagedPath)).toBe(false);
  });

  it('sweepOutbox tracks only manifest-recorded prefixed files, leaves unrelated files untouched, and refuses symlinked Outbox dirs', () => {
    const home = makeTempDir('imessage-outbox-safe-');
    const privateDir = makeTempDir('imessage-private-');
    const manifestPath = join(privateDir, 'outbox-manifest.json');
    const src = join(home, 'invoice.pdf');
    writeFileSync(src, 'pdf-bytes');

    const tOld = 1_700_000_000_000;
    const tFresh = tOld + OUTBOX_TTL_MS - 1_000;
    const tSweep = tOld + OUTBOX_TTL_MS + 500;

    // 1. Missing manifest -> sweepOutbox returns 0 without creating or touching ~/Pictures
    expect(sweepOutbox(home, tSweep, OUTBOX_TTL_MS, manifestPath)).toBe(0);
    expect(existsSync(join(home, 'Pictures'))).toBe(false);

    // 2. Stage two attachments tracked by the private manifest
    const stagedOld = stageOutboundAttachment(src, home, tOld, manifestPath);
    const stagedFresh = stageOutboundAttachment(src, home, tFresh, manifestPath);
    expect(basename(stagedOld.stagedPath).startsWith(OUTBOX_FILE_PREFIX)).toBe(true);
    expect(basename(stagedFresh.stagedPath).startsWith(OUTBOX_FILE_PREFIX)).toBe(true);
    if (process.platform !== 'win32') {
      expect(statSync(manifestPath).mode & 0o777).toBe(0o600);
    }

    // Place an unrelated user file AND an expired untracked prefixed file directly in ~/Pictures/Portato/Outbox
    const unrelatedUserFile = join(outboxDir(home), 'family-vacation.jpg');
    const untrackedPrefixed = join(outboxDir(home), `${OUTBOX_FILE_PREFIX}untracked-by-manifest.jpg`);
    writeFileSync(unrelatedUserFile, 'precious-user-photo');
    writeFileSync(untrackedPrefixed, 'not-in-manifest');
    utimesSync(unrelatedUserFile, tOld / 1000, tOld / 1000);
    utimesSync(untrackedPrefixed, tOld / 1000, tOld / 1000);

    // Sweep deletes ONLY the expired manifest-tracked file; fresh, unrelated, and untracked files remain untouched!
    expect(sweepOutbox(home, tSweep, OUTBOX_TTL_MS, manifestPath)).toBe(1);
    expect(existsSync(stagedOld.stagedPath)).toBe(false);
    expect(existsSync(stagedFresh.stagedPath)).toBe(true);
    expect(existsSync(unrelatedUserFile)).toBe(true);
    expect(existsSync(untrackedPrefixed)).toBe(true);

    // cleanup() deletes stagedFresh and removes it from the manifest
    stagedFresh.cleanup();
    expect(existsSync(stagedFresh.stagedPath)).toBe(false);
    const manifestAfterCleanup = JSON.parse(readFileSync(manifestPath, 'utf8')) as { entries: unknown[] };
    expect(manifestAfterCleanup.entries).toEqual([]);

    // 3. Symlinked Outbox directory MUST be refused by assertRealDirectoryChain, stageOutboundAttachment, and sweepOutbox!
    const symHome = makeTempDir('imessage-outbox-sym-');
    const victimDir = makeTempDir('imessage-outbox-victim-');
    const victimFile = join(victimDir, `${OUTBOX_FILE_PREFIX}victim.txt`);
    writeFileSync(victimFile, 'must-never-be-deleted');
    utimesSync(victimFile, tOld / 1000, tOld / 1000);

    mkdirSync(join(symHome, 'Pictures', 'Portato'), { recursive: true });
    symlinkSync(victimDir, join(symHome, 'Pictures', 'Portato', 'Outbox'));

    const symManifest = join(privateDir, 'sym-manifest.json');
    writeFileSync(
      symManifest,
      JSON.stringify({ version: 1, entries: [{ name: `${OUTBOX_FILE_PREFIX}victim.txt`, stagedAt: tOld }] }),
      { mode: 0o600 },
    );

    expect(() => assertRealDirectoryChain(symHome, ['Pictures', 'Portato', 'Outbox'])).toThrow();
    expect(() => stageOutboundAttachment(src, symHome, tOld, symManifest)).toThrow();
    expect(sweepOutbox(symHome, tSweep, OUTBOX_TTL_MS, symManifest)).toBe(0);
    expect(sweepOutbox(symHome, tSweep, OUTBOX_TTL_MS)).toBe(0);
    expect(existsSync(victimFile)).toBe(true);
  });

  it('rejects symlinked source attachments and fails staging without writing to Outbox when approved SHA-256 changes', async () => {
    const home = makeTempDir('imessage-media-bind-');
    const privateDir = makeTempDir('imessage-media-manifest-');
    const manifestPath = join(privateDir, 'outbox-manifest.json');
    const realFile = join(home, 'report.txt');
    const symFile = join(home, 'link-report.txt');
    writeFileSync(realFile, 'approved-v1-bytes');
    symlinkSync(realFile, symFile);

    // 1. Symlinked source attachment is rejected by validateAttachmentForSend, stageOutboundAttachment, and sendIMessage.
    const symValid = validateAttachmentForSend(symFile);
    expect(symValid.ok).toBe(false);
    expect(() => stageOutboundAttachment(symFile, home, 1_700_000_000_000, manifestPath)).toThrow();
    expect(existsSync(outboxDir(home))).toBe(false);

    const execSpy = vi.fn<ExecFileFn>(async () => ({ stdout: 'MLX_OK\n', stderr: '' }));
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+15551234567', handle: null, text: 'hi', attachmentPath: symFile },
        { homeDir: home, outboxManifestPath: manifestPath, platform: 'darwin', execFileFn: execSpy },
      ),
    ).toEqual({ ok: false, reason: 'bad-attachment', uncertain: false });
    expect(execSpy).not.toHaveBeenCalled();
    expect(existsSync(outboxDir(home))).toBe(false);

    // 2. Capture approved SHA-256, then tamper with source file bytes -> staging and sendIMessage MUST fail without writing to Outbox!
    const approved = validateAttachmentForSend(realFile);
    expect(approved.ok).toBe(true);
    if (!approved.ok) throw new Error('expected valid attachment');
    expect(approved.sha256).toHaveLength(64);

    writeFileSync(realFile, 'tampered-v2-bytes');
    expect(() => stageOutboundAttachment(realFile, home, 1_700_000_000_000, manifestPath, approved.sha256)).toThrow(
      'Attachment changed after draft approval.',
    );
    expect(existsSync(outboxDir(home))).toBe(false);

    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+15551234567', handle: null, text: 'hi', attachmentPath: realFile },
        {
          homeDir: home,
          outboxManifestPath: manifestPath,
          expectedAttachmentSha256: approved.sha256,
          platform: 'darwin',
          execFileFn: execSpy,
        },
      ),
    ).toEqual({ ok: false, reason: 'bad-attachment', uncertain: false });
    expect(execSpy).not.toHaveBeenCalled();
    expect(existsSync(outboxDir(home))).toBe(false);

    // 3. Matching bytes stage cleanly and carry the verified SHA-256.
    writeFileSync(realFile, 'approved-v1-bytes');
    const staged = stageOutboundAttachment(realFile, home, 1_700_000_000_000, manifestPath, approved.sha256);
    expect(staged.sha256).toBe(approved.sha256);
    expect(readFileSync(staged.stagedPath, 'utf8')).toBe('approved-v1-bytes');
    staged.cleanup();
  });

  it('writes manifest before creating Outbox files so unwritable manifestPath throws and leaves zero orphan files in Outbox', () => {
    const home = makeTempDir('imessage-manifest-first-');
    const unwritableManifestPath = makeTempDir('imessage-manifest-is-dir-');
    const src = join(home, 'notes.txt');
    writeFileSync(src, 'important-attachment-bytes');

    // manifestPath points to an existing directory -> renameSync throws EISDIR before anything is written to Outbox!
    expect(() => stageOutboundAttachment(src, home, 1_700_000_000_000, unwritableManifestPath)).toThrow();
    expect(existsSync(outboxDir(home))).toBe(false);

    // Even if Outbox already exists, a failing manifest write leaves ZERO files inside Outbox!
    const existingOutbox = outboxDir(home);
    mkdirSync(existingOutbox, { recursive: true, mode: 0o700 });
    expect(() => stageOutboundAttachment(src, home, 1_700_000_000_000, unwritableManifestPath)).toThrow();
    expect(readdirSync(existingOutbox)).toEqual([]);
  });
});

describe('permissions.ts TCC probes and prompts', () => {
  it('exposes System Settings privacy URLs and probes Full Disk Access', () => {
    expect(PRIVACY_URLS['full-disk-access']).toContain('Privacy_AllFiles');
    expect(PRIVACY_URLS.automation).toContain('Privacy_Automation');
    expect(PRIVACY_URLS.contacts).toContain('Privacy_Contacts');

    const dir = makeTempDir('imessage-perm-');
    const dbFile = join(dir, 'chat.db');
    expect(probeFullDiskAccess(dbFile)).toBe('unavailable');

    writeFileSync(dbFile, 'x');
    expect(probeFullDiskAccess(dbFile)).toBe('granted');

    if (process.platform !== 'win32' && typeof process.getuid === 'function' && process.getuid() !== 0) {
      chmodSync(dbFile, 0o000);
      try {
        expect(probeFullDiskAccess(dbFile)).toBe('denied');
      } finally {
        chmodSync(dbFile, 0o600);
      }
    }
  });

  it('defaultExecFile kills the child once its signal is aborted', async () => {
    const end = new AbortController();
    const run = defaultExecFile('/bin/sleep', ['60'], { signal: end.signal });
    end.abort();
    await expect(run).rejects.toMatchObject({ name: 'AbortError' });
  }, 5_000);

  it('probes and prompts Automation and Contacts via injectable execFileFn', async () => {
    const probe = (stdout: string) =>
      new AutomationPermission({ execFileFn: async () => ({ stdout, stderr: '' }), platform: 'darwin' }).probe();
    expect(await probe('0\n')).toEqual({
      status: 'granted',
      messagesAppRunning: true,
    });
    expect(await probe('-1743\n')).toEqual({
      status: 'denied',
      messagesAppRunning: true,
    });
    expect(await probe('-1744\n')).toEqual({
      status: 'not-determined',
      messagesAppRunning: true,
    });
    expect(await probe('-600\n')).toEqual({
      status: 'not-determined',
      messagesAppRunning: false,
    });

    // prompt() launches Messages.app when -600 then prompts
    const seqCalls: Array<{ file: string; args: readonly string[] }> = [];
    let step = 0;
    const promptExec: ExecFileFn = async (file, args) => {
      seqCalls.push({ file, args });
      step += 1;
      if (step === 1) return { stdout: '-600\n', stderr: '' };
      if (step === 2) return { stdout: '', stderr: '' }; // open -g -b com.apple.MobileSMS
      return { stdout: '0\n', stderr: '' };
    };
    const prompted = await new AutomationPermission({ execFileFn: promptExec, platform: 'darwin' }).prompt();
    expect(prompted).toEqual({ status: 'granted', messagesAppRunning: true });
    expect(seqCalls[1]).toEqual({ file: '/usr/bin/open', args: ['-g', '-b', 'com.apple.MobileSMS'] });

    expect(await probeContactsPermission(async () => ({ stdout: '3\n', stderr: '' }), 'darwin')).toBe('granted');
    expect(await probeContactsPermission(async () => ({ stdout: '2\n', stderr: '' }), 'darwin')).toBe('denied');
    expect(await probeContactsPermission(async () => ({ stdout: '0\n', stderr: '' }), 'darwin')).toBe('not-determined');
    expect(await promptContactsPermission(async () => ({ stdout: '3\n', stderr: '' }), 'darwin')).toBe('granted');

    const dir = makeTempDir('imessage-all-perm-');
    const dbFile = join(dir, 'chat.db');
    writeFileSync(dbFile, 'ok');
    const execFileFn = vi.fn<ExecFileFn>(async (_f, _a, opts) => ({
      stdout: opts?.input?.includes('AEDeterminePermissionToAutomateTarget') ? '0\n' : '2\n',
      stderr: '',
    }));
    const automation = new AutomationPermission({ execFileFn, platform: 'darwin' });
    const all = await probeAllPermissions({
      chatDbPath: dbFile,
      automation,
      platform: 'darwin',
      contactsViaAddressBook: true,
      now: 12345,
      execFileFn,
    });
    expect(all).toEqual({
      fullDiskAccess: 'granted',
      automation: 'granted',
      contacts: 'denied',
      messagesAppRunning: true,
      contactsViaAddressBook: true,
      checkedAt: 12345,
    });

    execFileFn.mockClear();
    const noDb = await probeAllPermissions({
      chatDbPath: join(dir, 'none.db'),
      automation,
      platform: 'darwin',
      execFileFn,
    });
    expect(noDb).toMatchObject({ fullDiskAccess: 'unavailable', automation: 'not-determined', checkedAt: 0 });
    expect(execFileFn).not.toHaveBeenCalled();

    const nonMac = await probeAllPermissions({ chatDbPath: dbFile, automation, platform: 'linux', now: 999 });
    expect(nonMac.fullDiskAccess).toBe('unavailable');
    expect(nonMac.automation).toBe('unavailable');
    expect(nonMac.contacts).toBe('unavailable');
  });

  // Mutations: a late question gets a second one beside it; its `osascript` gets a `timeout`; its end is not seen.
  it('sends Messages no second question while one has no answer, and asks again once it ends', async () => {
    vi.useFakeTimers();
    try {
      const questions: Array<{ input: string; timeout: number | undefined; end: (code: string) => void }> = [];
      const opened: string[] = [];
      const automation = new AutomationPermission({
        platform: 'darwin',
        execFileFn: (file, args, options) => {
          if (file === '/usr/bin/open') {
            opened.push(args.join(' '));
            return Promise.resolve({ stdout: '', stderr: '' });
          }
          return new Promise((resolve) => {
            questions.push({
              input: options?.input ?? '',
              timeout: options?.timeout,
              end: (stdout) => resolve({ stdout, stderr: '' }),
            });
          });
        },
      });
      const none = { status: 'unavailable', messagesAppRunning: false };

      const first = automation.probe();
      const joined = automation.probe();
      await vi.advanceTimersByTimeAsync(10_000);
      expect(await Promise.all([first, joined])).toEqual([none, none]);
      expect(await automation.probe()).toEqual(none);
      expect(await automation.prompt()).toEqual(none);
      expect(questions).toHaveLength(1);
      expect(questions[0]!.timeout).toBeUndefined();
      expect(opened).toEqual([]);

      // Messages quits: macOS ends the question with -600, and the next one goes to the new Messages.
      questions[0]!.end('-600\n');
      await vi.advanceTimersByTimeAsync(0);
      const again = automation.probe();
      expect(questions).toHaveLength(2);
      questions[1]!.end('-1744\n');
      expect(await again).toEqual({ status: 'not-determined', messagesAppRunning: true });

      // The macOS dialog is a question too: a probe beside it answers at once with what was last known.
      const prompted = automation.prompt();
      questions[2]!.end('-1744\n');
      await vi.advanceTimersByTimeAsync(0);
      expect(questions[3]!.input).toContain(', true)');
      expect(await automation.probe()).toEqual({ status: 'not-determined', messagesAppRunning: true });
      await vi.advanceTimersByTimeAsync(30_000);
      expect(await prompted).toEqual(none);
      expect(questions).toHaveLength(4);
      questions[3]!.end('0\n');
      await vi.advanceTimersByTimeAsync(0);
      const last = automation.probe();
      questions[4]!.end('0\n');
      expect(await last).toEqual({ status: 'granted', messagesAppRunning: true });
    } finally {
      vi.useRealTimers();
    }
  });

  it('asks nothing after its signal ended', async () => {
    const execFileFn = vi.fn<ExecFileFn>(async () => ({ stdout: '0\n', stderr: '' }));
    const end = new AbortController();
    const automation = new AutomationPermission({ execFileFn, platform: 'darwin', signal: end.signal });
    end.abort();
    expect((await automation.probe()).status).toBe('unavailable');
    expect((await automation.prompt()).status).toBe('unavailable');
    expect(execFileFn).not.toHaveBeenCalled();
  });
});

describe('sender.ts argv-only AppleScript sender & rate limiter', () => {
  it('passes untrusted text strictly via argv without interpolating into AppleScript, and stages attachments', async () => {
    const home = makeTempDir('imessage-send-');
    const file = join(home, 'note.txt');
    writeFileSync(file, 'hello attachment');

    const hostileText = 'Hi "Bob" & do shell script "whoami" \\ \n line2';
    const captured: Array<{ file: string; args: readonly string[]; input: string | undefined }> = [];
    const exec: ExecFileFn = async (f, args, opts) => {
      captured.push({ file: f, args, input: opts?.input });
      return { stdout: 'MLX_OK\n', stderr: '' };
    };

    const res = await sendIMessage(
      {
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        text: hostileText,
        attachmentPath: file,
      },
      { homeDir: home, platform: 'darwin', execFileFn: exec },
    );

    expect(res.ok).toBe(true);
    // Phased delivery: text first via SEND_TEXT_BY_GUID_SCRIPT, then staged attachment via SEND_ATTACH_BY_GUID_SCRIPT.
    expect(captured).toHaveLength(2);
    expect(captured[0]!.file).toBe('/usr/bin/osascript');
    expect(captured[0]!.input).toBe(SEND_TEXT_BY_GUID_SCRIPT);
    expect(captured[0]!.input?.includes('whoami')).toBe(false);
    expect(captured[0]!.args).toEqual(['-', 'iMessage;-;+15551234567', hostileText]);

    expect(captured[1]!.file).toBe('/usr/bin/osascript');
    expect(captured[1]!.input).toBe(SEND_ATTACH_BY_GUID_SCRIPT);
    if (res.ok) {
      expect(res.stagedPath).not.toBeNull();
      expect(res.stagedPath!.startsWith(outboxDir(home))).toBe(true);
      expect(captured[1]!.args).toEqual(['-', 'iMessage;-;+15551234567', res.stagedPath]);
    }
  });

  it('falls back from chatGuid MLX_ERR:lookup:-1728 to participant script automatically', async () => {
    const calls: Array<{ args: readonly string[]; input: string | undefined }> = [];
    const exec: ExecFileFn = async (_f, args, opts) => {
      calls.push({ args, input: opts?.input });
      if (calls.length === 1) {
        return { stdout: 'MLX_ERR:lookup:-1728\n', stderr: '' };
      }
      return { stdout: 'MLX_OK\n', stderr: '' };
    };

    const res = await sendIMessage(
      { chatGuid: 'iMessage;-;+15551234567', handle: '+15551234567', service: 'iMessage', text: 'Hello!' },
      { platform: 'darwin', execFileFn: exec },
    );
    expect(res).toEqual({ ok: true, stagedPath: null });
    expect(calls).toHaveLength(2);
    expect(calls[0]!.input).toBe(SEND_TEXT_BY_GUID_SCRIPT);
    expect(calls[1]!.input).toBe(SEND_TEXT_BY_PARTICIPANT_SCRIPT);
    expect(calls[1]!.args).toEqual(['-', '+15551234567', 'iMessage', 'Hello!']);
  });

  it('returns uncertain: true and never duplicates text via fallback when text succeeds and attachment fails', async () => {
    const home = makeTempDir('imessage-phased-');
    const file = join(home, 'photo.jpg');
    writeFileSync(file, 'jpeg-bytes');

    const calls: Array<{ args: readonly string[]; input: string | undefined }> = [];
    const exec: ExecFileFn = async (_f, args, opts) => {
      calls.push({ args, input: opts?.input });
      if (calls.length === 2) {
        // Attachment phase fails with lookup:-1728 after text already succeeded via chatGuid.
        return { stdout: 'MLX_ERR:lookup:-1728\n', stderr: '' };
      }
      return { stdout: 'MLX_OK\n', stderr: '' };
    };

    const res = await sendIMessage(
      {
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        text: 'Already sent text',
        attachmentPath: file,
      },
      { homeDir: home, platform: 'darwin', execFileFn: exec },
    );
    expect(res).toEqual({ ok: false, reason: 'send-failed', uncertain: true });
    // Strictly 2 calls: text by guid, then attach by guid — NO participant fallback that would resend text!
    expect(calls).toHaveLength(2);
    expect(calls[0]!.input).toBe(SEND_TEXT_BY_GUID_SCRIPT);
    expect(calls[1]!.input).toBe(SEND_ATTACH_BY_GUID_SCRIPT);

    // When text falls back to participant, attachment phase uses ONLY participant (same mode).
    const calls2: Array<{ args: readonly string[]; input: string | undefined }> = [];
    const exec2: ExecFileFn = async (_f, args, opts) => {
      calls2.push({ args, input: opts?.input });
      if (calls2.length === 1) {
        return { stdout: 'MLX_ERR:lookup:-1728\n', stderr: '' };
      }
      return { stdout: 'MLX_OK\n', stderr: '' };
    };
    const res2 = await sendIMessage(
      {
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        service: 'SMS',
        text: 'Fallback text',
        attachmentPath: file,
      },
      { homeDir: home, platform: 'darwin', execFileFn: exec2 },
    );
    expect(res2.ok).toBe(true);
    expect(calls2.map((c) => c.input)).toEqual([
      SEND_TEXT_BY_GUID_SCRIPT,
      SEND_TEXT_BY_PARTICIPANT_SCRIPT,
      SEND_ATTACH_BY_PARTICIPANT_SCRIPT,
    ]);

    // Bad attachment fails BEFORE any text osascript runs.
    const calls3: string[] = [];
    const res3 = await sendIMessage(
      {
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        text: 'Must not send if attachment invalid',
        attachmentPath: join(home, 'missing.jpg'),
      },
      {
        homeDir: home,
        platform: 'darwin',
        execFileFn: async (_f, _a, opts) => {
          calls3.push(opts?.input ?? '');
          return { stdout: 'MLX_OK\n', stderr: '' };
        },
      },
    );
    expect(res3).toEqual({ ok: false, reason: 'bad-attachment', uncertain: false });
    expect(calls3).toEqual([]);
  });

  it('never classifies message-body error codes in err.message and strictly distinguishes lookup vs deliver markers', async () => {
    // 1. Timeout (`killed: true`) with message body containing (-1728) and (-1743) in err.message (as Node embeds argv!):
    //    MUST return uncertain: true, NEVER trigger participant fallback or no-automation!
    const killedCalls: string[] = [];
    const killedWithSpoofedBody: ExecFileFn = async (_f, args, opts) => {
      killedCalls.push(opts?.input ?? '');
      const err = new Error(`Command failed: /usr/bin/osascript - ${args.join(' ')}`) as ExecFileError;
      err.killed = true;
      err.signal = 'SIGTERM';
      err.stderr = '';
      throw err;
    };
    expect(
      await sendIMessage(
        {
          chatGuid: 'iMessage;-;+15551234567',
          handle: '+15551234567',
          text: 'Check error (-1728) and (-1743) in logs',
        },
        { platform: 'darwin', execFileFn: killedWithSpoofedBody },
      ),
    ).toEqual({ ok: false, reason: 'send-failed', uncertain: true });
    expect(killedCalls).toHaveLength(1);

    // 2. Non-killed error where (-1728) / (-1743) appears ONLY in err.message (from argv), empty stderr:
    //    MUST NOT trigger not-found fallback or no-automation!
    const msgOnlyCalls: string[] = [];
    const msgOnlyErr: ExecFileFn = async (_f, args, opts) => {
      msgOnlyCalls.push(opts?.input ?? '');
      const err = new Error(`Command failed: /usr/bin/osascript - ${args.join(' ')}`) as ExecFileError;
      err.stderr = '';
      throw err;
    };
    expect(
      await sendIMessage(
        {
          chatGuid: 'iMessage;-;+15551234567',
          handle: '+15551234567',
          text: 'Body contains (-1728) and (-1743)',
        },
        { platform: 'darwin', execFileFn: msgOnlyErr },
      ),
    ).toEqual({ ok: false, reason: 'send-failed', uncertain: false });
    expect(msgOnlyCalls).toHaveLength(1);

    // 3. Structured `MLX_ERR:deliver:-1712` returns uncertain: true WITHOUT participant fallback!
    const deliverTimeoutCalls: string[] = [];
    const deliverTimeout: ExecFileFn = async (_f, _a, opts) => {
      deliverTimeoutCalls.push(opts?.input ?? '');
      return { stdout: 'MLX_ERR:deliver:-1712\n', stderr: '' };
    };
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+15551234567', handle: '+15551234567', text: 'hello' },
        { platform: 'darwin', execFileFn: deliverTimeout },
      ),
    ).toEqual({ ok: false, reason: 'send-failed', uncertain: true });
    expect(deliverTimeoutCalls).toHaveLength(1);

    // 4. Structured `MLX_ERR:deliver:-1728` also returns uncertain: true WITHOUT participant fallback!
    const deliverNotFoundCalls: string[] = [];
    const deliverNotFound: ExecFileFn = async (_f, _a, opts) => {
      deliverNotFoundCalls.push(opts?.input ?? '');
      return { stdout: 'MLX_ERR:deliver:-1728\n', stderr: '' };
    };
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+15551234567', handle: '+15551234567', text: 'hello' },
        { platform: 'darwin', execFileFn: deliverNotFound },
      ),
    ).toEqual({ ok: false, reason: 'send-failed', uncertain: true });
    expect(deliverNotFoundCalls).toHaveLength(1);

    // 5. Structured `MLX_ERR:deliver:-1743` returns no-automation with uncertain: false.
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+15551234567', handle: '+15551234567', text: 'hello' },
        { platform: 'darwin', execFileFn: async () => ({ stdout: 'MLX_ERR:deliver:-1743\n', stderr: '' }) },
      ),
    ).toEqual({ ok: false, reason: 'no-automation', uncertain: false });
  });

  it('classifies -1743, lookup:-1728, timeouts/kills (uncertain: true), validation errors, and rate limits', async () => {
    const noAuto: ExecFileFn = async () => {
      const err = new Error('Not authorized') as ExecFileError;
      err.stderr = 'Not authorized to send Apple events to Messages. (-1743)';
      throw err;
    };
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+1', handle: null, text: 'hi' },
        { platform: 'darwin', execFileFn: noAuto },
      ),
    ).toEqual({ ok: false, reason: 'no-automation', uncertain: false });

    const notFound: ExecFileFn = async () => ({ stdout: 'MLX_ERR:lookup:-1728\n', stderr: '' });
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;+;chat999', handle: null, text: 'hi' },
        { platform: 'darwin', execFileFn: notFound },
      ),
    ).toEqual({ ok: false, reason: 'not-found', uncertain: false });

    const timedOut: ExecFileFn = async () => {
      const err = new Error('Command timed out') as ExecFileError;
      err.killed = true;
      err.signal = 'SIGTERM';
      throw err;
    };
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+1', handle: null, text: 'hi' },
        { platform: 'darwin', execFileFn: timedOut },
      ),
    ).toEqual({ ok: false, reason: 'send-failed', uncertain: true });

    expect(
      await sendIMessage({ chatGuid: null, handle: null, text: 'hi' }, { platform: 'darwin', execFileFn: noAuto }),
    ).toEqual({ ok: false, reason: 'bad-target', uncertain: false });
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+1', handle: null, text: '   ' },
        { platform: 'darwin', execFileFn: noAuto },
      ),
    ).toEqual({ ok: false, reason: 'empty-message', uncertain: false });
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+1', handle: null, text: '', attachmentPath: '/does/not/exist.png' },
        { platform: 'darwin', execFileFn: noAuto },
      ),
    ).toEqual({ ok: false, reason: 'bad-attachment', uncertain: false });

    // Sliding window rate limiter
    let clock = 1_000_000;
    const limiter = new OutboundRateLimiter({ maxPerMinute: 2, maxPerHour: 3, now: () => clock });
    const okExec: ExecFileFn = async () => ({ stdout: 'MLX_OK\n', stderr: '' });

    expect(limiter.remainingInMinute()).toBe(2);
    expect(
      (
        await sendIMessage(
          { chatGuid: 'iMessage;-;+1', handle: null, text: '1' },
          { platform: 'darwin', execFileFn: okExec, rateLimiter: limiter },
        )
      ).ok,
    ).toBe(true);
    expect(
      (
        await sendIMessage(
          { chatGuid: 'iMessage;-;+1', handle: null, text: '2' },
          { platform: 'darwin', execFileFn: okExec, rateLimiter: limiter },
        )
      ).ok,
    ).toBe(true);
    expect(limiter.canSend()).toBe(false);
    expect(limiter.remainingInMinute()).toBe(0);
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+1', handle: null, text: '3' },
        { platform: 'darwin', execFileFn: okExec, rateLimiter: limiter },
      ),
    ).toEqual({ ok: false, reason: 'rate-limited', uncertain: false });

    // Advance > 1 minute: minute bucket resets, hourly budget has 1 left
    clock += 61_000;
    expect(limiter.remainingInMinute()).toBe(1);
    expect(
      (
        await sendIMessage(
          { chatGuid: 'iMessage;-;+1', handle: null, text: '3' },
          { platform: 'darwin', execFileFn: okExec, rateLimiter: limiter },
        )
      ).ok,
    ).toBe(true);
    expect(limiter.canSend()).toBe(false);

    // Advance > 1 hour: full budget restored
    clock += 3_600_001;
    expect(limiter.remainingInMinute()).toBe(2);
  });

  it('prevents participant fallback when aborted or canFallback returns false during lookup:-1728, and skips pre-aborted sends', async () => {
    const limiter = new OutboundRateLimiter({ maxPerMinute: 1, maxPerHour: 5 });

    // 1. Pre-aborted signal returns immediately without calling execFileFn or consuming rate limit!
    const preAbort = new AbortController();
    preAbort.abort();
    const preExec = vi.fn<ExecFileFn>(async () => ({ stdout: 'MLX_OK\n', stderr: '' }));
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+15551234567', handle: '+15551234567', text: 'skip me' },
        { platform: 'darwin', execFileFn: preExec, rateLimiter: limiter, signal: preAbort.signal },
      ),
    ).toEqual({ ok: false, reason: 'send-failed', uncertain: false });
    expect(preExec).not.toHaveBeenCalled();
    expect(limiter.remainingInMinute()).toBe(1);

    // 2. Aborting signal while chat.guid lookup returns MLX_ERR:lookup:-1728 skips participant fallback and releases slot!
    const midAbort = new AbortController();
    const abortCalls: string[] = [];
    const abortExec: ExecFileFn = async (_f, _a, opts) => {
      abortCalls.push(opts?.input ?? '');
      midAbort.abort();
      return { stdout: 'MLX_ERR:lookup:-1728\n', stderr: '' };
    };
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+15551234567', handle: '+15551234567', text: 'revoked mid-lookup' },
        { platform: 'darwin', execFileFn: abortExec, rateLimiter: limiter, signal: midAbort.signal },
      ),
    ).toEqual({ ok: false, reason: 'not-found', uncertain: false });
    expect(abortCalls).toEqual([SEND_TEXT_BY_GUID_SCRIPT]);
    expect(limiter.remainingInMinute()).toBe(1);

    // 3. canFallback() flipping to false during lookup:-1728 also prevents participant fallback and releases slot!
    let policyAllowed = true;
    const policyCalls: string[] = [];
    const policyExec: ExecFileFn = async (_f, _a, opts) => {
      policyCalls.push(opts?.input ?? '');
      policyAllowed = false;
      return { stdout: 'MLX_ERR:lookup:-1728\n', stderr: '' };
    };
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+15551234567', handle: '+15551234567', text: 'policy revoked mid-lookup' },
        { platform: 'darwin', execFileFn: policyExec, rateLimiter: limiter, canFallback: () => policyAllowed },
      ),
    ).toEqual({ ok: false, reason: 'not-found', uncertain: false });
    expect(policyCalls).toEqual([SEND_TEXT_BY_GUID_SCRIPT]);
    expect(limiter.remainingInMinute()).toBe(1);
  });

  it('reserves OutboundRateLimiter capacity synchronously across concurrent sends and releases only definite pre-delivery failures', async () => {
    const limiter = new OutboundRateLimiter({ maxPerMinute: 1, maxPerHour: 10 });

    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    let execCount = 0;
    let firstOutcome: 'ok' | 'not-found' | 'timeout' = 'not-found';
    const gatedExec: ExecFileFn = async () => {
      execCount += 1;
      await firstGate;
      if (firstOutcome === 'not-found') return { stdout: 'MLX_ERR:lookup:-1728\n', stderr: '' };
      if (firstOutcome === 'timeout') {
        const err = new Error('timed out') as ExecFileError;
        err.killed = true;
        err.signal = 'SIGTERM';
        throw err;
      }
      return { stdout: 'MLX_OK\n', stderr: '' };
    };

    // Launch two concurrent sends with maxPerMinute: 1!
    const p1 = sendIMessage(
      { chatGuid: 'iMessage;+;chat-group', handle: null, text: 'first' },
      { platform: 'darwin', execFileFn: gatedExec, rateLimiter: limiter },
    );
    const p2 = sendIMessage(
      { chatGuid: 'iMessage;+;chat-group', handle: null, text: 'second concurrent' },
      { platform: 'darwin', execFileFn: gatedExec, rateLimiter: limiter },
    );

    // Second send MUST be rejected immediately with rate-limited while first is still in flight; only 1 reached execFileFn!
    expect(await p2).toEqual({ ok: false, reason: 'rate-limited', uncertain: false });
    expect(execCount).toBe(1);
    expect(limiter.remainingInMinute()).toBe(0);

    // Release first with definite pre-delivery failure (lookup:-1728, no fallback) -> slot MUST be released!
    releaseFirst();
    expect(await p1).toEqual({ ok: false, reason: 'not-found', uncertain: false });
    expect(limiter.remainingInMinute()).toBe(1);

    // Because slot was released, a fresh send now succeeds (and an uncertain timeout retains the slot!).
    firstOutcome = 'timeout';
    const timeoutExec: ExecFileFn = async () => {
      const err = new Error('timed out') as ExecFileError;
      err.killed = true;
      err.signal = 'SIGTERM';
      throw err;
    };
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+1', handle: null, text: 'uncertain' },
        { platform: 'darwin', execFileFn: timeoutExec, rateLimiter: limiter },
      ),
    ).toEqual({ ok: false, reason: 'send-failed', uncertain: true });
    expect(limiter.remainingInMinute()).toBe(0);
    expect(
      await sendIMessage(
        { chatGuid: 'iMessage;-;+1', handle: null, text: 'after uncertain' },
        { platform: 'darwin', execFileFn: async () => ({ stdout: 'MLX_OK\n', stderr: '' }), rateLimiter: limiter },
      ),
    ).toEqual({ ok: false, reason: 'rate-limited', uncertain: false });
  });

  it('enforces beforePhase right before text and attachment phases, preserving partial delivery uncertainty on mid-send rejection', async () => {
    const home = makeTempDir('imessage-before-phase-');
    const file = join(home, 'deck.pdf');
    writeFileSync(file, 'pdf-bytes');

    // 1. Text succeeds, then beforePhase('attachment') returns false -> attachment script NEVER runs, returns uncertain: true, keeps rate-limit slot, cleans staged file.
    const limiter1 = new OutboundRateLimiter({ maxPerMinute: 1, maxPerHour: 10 });
    const scripts1: string[] = [];
    const phases1: Array<'text' | 'attachment'> = [];
    let allowAttachment = true;
    const exec1: ExecFileFn = async (_f, _a, opts) => {
      scripts1.push(opts?.input ?? '');
      // Flip gate after text AppleScript runs and before attachment phase starts.
      allowAttachment = false;
      return { stdout: 'MLX_OK\n', stderr: '' };
    };
    const res1 = await sendIMessage(
      { chatGuid: 'iMessage;+;chat999', handle: null, text: 'Team update', attachmentPath: file },
      {
        homeDir: home,
        platform: 'darwin',
        execFileFn: exec1,
        rateLimiter: limiter1,
        beforePhase: (phase) => {
          phases1.push(phase);
          return phase === 'text' ? true : allowAttachment;
        },
      },
    );
    expect(res1).toEqual({ ok: false, reason: 'bad-target', uncertain: true });
    expect(phases1).toEqual(['text', 'attachment']);
    expect(scripts1).toEqual([SEND_TEXT_BY_GUID_SCRIPT]);
    expect(limiter1.remainingInMinute()).toBe(0);
    expect(readdirSync(outboxDir(home))).toEqual([]);

    // 2. beforePhase('text') returns false -> zero scripts run, returns uncertain: false, releases rate-limit slot, cleans staged file.
    const limiter2 = new OutboundRateLimiter({ maxPerMinute: 1, maxPerHour: 10 });
    const exec2 = vi.fn<ExecFileFn>(async () => ({ stdout: 'MLX_OK\n', stderr: '' }));
    const res2 = await sendIMessage(
      { chatGuid: 'iMessage;+;chat999', handle: null, text: 'Blocked before text', attachmentPath: file },
      {
        homeDir: home,
        platform: 'darwin',
        execFileFn: exec2,
        rateLimiter: limiter2,
        beforePhase: () => false,
      },
    );
    expect(res2).toEqual({ ok: false, reason: 'bad-target', uncertain: false });
    expect(exec2).not.toHaveBeenCalled();
    expect(limiter2.remainingInMinute()).toBe(1);
    expect(readdirSync(outboxDir(home))).toEqual([]);

    // 3. Attachment-only send with beforePhase('attachment') returning false -> zero scripts run, returns uncertain: false, releases rate-limit slot.
    const limiter3 = new OutboundRateLimiter({ maxPerMinute: 1, maxPerHour: 10 });
    const exec3 = vi.fn<ExecFileFn>(async () => ({ stdout: 'MLX_OK\n', stderr: '' }));
    const res3 = await sendIMessage(
      { chatGuid: 'iMessage;+;chat999', handle: null, text: '', attachmentPath: file },
      {
        homeDir: home,
        platform: 'darwin',
        execFileFn: exec3,
        rateLimiter: limiter3,
        beforePhase: () => false,
      },
    );
    expect(res3).toEqual({ ok: false, reason: 'bad-target', uncertain: false });
    expect(exec3).not.toHaveBeenCalled();
    expect(limiter3.remainingInMinute()).toBe(1);
    expect(readdirSync(outboxDir(home))).toEqual([]);
  });
});

describe('watcher.ts debounced WAL watcher', () => {
  it('coalesces rapid WAL writes into a debounced callback and ignores unrelated files', async () => {
    const dir = makeTempDir('imessage-watch-');
    const chatDbPath = join(dir, 'chat.db');

    let triggers = 0;
    const watcher = new IMessageWalWatcher({
      chatDbPath,
      debounceMs: 60,
      fallbackIntervalMs: 0,
      onChange: () => {
        triggers += 1;
      },
    });

    watcher.start();
    expect(watcher.isWatching()).toBe(true);

    // Unrelated file should not trigger
    writeFileSync(join(dir, 'unrelated.txt'), 'ignore me');
    await new Promise((r) => setTimeout(r, 140));
    expect(triggers).toBe(0);

    // Burst of WAL + SHM writes should coalesce into 1 callback
    writeFileSync(join(dir, 'chat.db-wal'), 'wal-1');
    writeFileSync(join(dir, 'chat.db-shm'), 'shm-1');
    writeFileSync(join(dir, 'chat.db-wal'), 'wal-2');

    await new Promise((r) => setTimeout(r, 220));
    expect(triggers).toBe(1);

    watcher.stop();
    expect(watcher.isWatching()).toBe(false);

    // Writes after stop must not trigger
    writeFileSync(join(dir, 'chat.db-wal'), 'wal-after-stop');
    await new Promise((r) => setTimeout(r, 140));
    expect(triggers).toBe(1);
  });

  it('triggers via fallback interval when no FS event fires', async () => {
    const dir = makeTempDir('imessage-watch-fallback-');
    const chatDbPath = join(dir, 'chat.db');
    writeFileSync(chatDbPath, '');

    let triggers = 0;
    const watcher = new IMessageWalWatcher({
      chatDbPath,
      debounceMs: 50,
      fallbackIntervalMs: 60,
      onChange: () => {
        triggers += 1;
      },
    });

    watcher.start();
    await new Promise((r) => setTimeout(r, 160));
    watcher.stop();
    expect(triggers).toBeGreaterThanOrEqual(1);
  });

  it('provides hashCanonicalParticipants, readChatParticipantsByGuid, readLiveMessageByRowId, and rawMaxRowId', () => {
    const dir = makeTempDir('imessage-live-queries-');
    const dbPath = join(dir, 'chat.db');
    const t1 = Date.UTC(2026, 6, 1, 12, 0, 0);
    const db = createSyntheticChatDb(dbPath);
    try {
      db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (1, ?, ?)').run('+1 (555) 123-4567', 'iMessage');
      db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (2, ?, ?)').run('Bob@Example.COM', 'iMessage');
      db.prepare(
        'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (1, ?, ?, ?, ?, ?, 43)',
      ).run('iMessage;+;grp1', 'grp1', 'Team', 'iMessage', 'E:me@icloud.com');
      db.prepare('INSERT INTO chat_handle_join VALUES (1, 1), (1, 2)').run();
      db.prepare('INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me) VALUES (1, ?, ?, 1, ?, 0)').run(
        'm1',
        '/ai hello',
        unixMsToAppleNs(t1),
      );
      db.prepare('INSERT INTO chat_message_join VALUES (1, 1)').run();
      // Unlinked message row (ROWID 2) -> rawMaxRowId = 2 while linked maxRowId = 1
      db.prepare('INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me) VALUES (2, ?, ?, 1, ?, 0)').run(
        'm2',
        '/ai unlinked',
        unixMsToAppleNs(t1 + 1000),
      );
    } finally {
      db.close();
    }

    // Canonical hash is order-independent, deduplicates, and normalizes phone/email formatting.
    const h1 = hashCanonicalParticipants(['+1 (555) 123-4567', 'Bob@Example.COM', '+15551234567']);
    const h2 = hashCanonicalParticipants(['bob@example.com', '+15551234567']);
    expect(h1).toBe(h2);
    expect(h1).toHaveLength(64);

    // Live participant lookup
    expect(readChatParticipantsByGuid(dbPath, 'iMessage;+;grp1')).toEqual({
      exists: true,
      isGroup: true,
      participants: ['+1 (555) 123-4567', 'Bob@Example.COM'],
    });
    expect(readChatParticipantsByGuid(dbPath, 'iMessage;+;missing')).toEqual({
      exists: false,
      isGroup: false,
      participants: [],
    });
    expect(readChatParticipantsByGuid(join(dir, 'nope.db'), 'iMessage;+;grp1')).toBeNull();

    // Live single-row message lookup
    expect(readLiveMessageByRowId(dbPath, 1, dir)).toMatchObject({
      exists: true,
      guid: 'm1',
      chatGuid: 'iMessage;+;grp1',
      senderHandle: '+1 (555) 123-4567',
      isFromMe: false,
      text: '/ai hello',
      isRetracted: false,
      isNonMessage: false,
    });
    expect(readLiveMessageByRowId(dbPath, 2, dir)).toMatchObject({
      exists: true,
      guid: 'm2',
      chatGuid: null,
      text: '/ai unlinked',
    });
    expect(readLiveMessageByRowId(dbPath, 999, dir)).toMatchObject({ exists: false, chatGuid: null });
    expect(readLiveMessageByRowId(join(dir, 'nope.db'), 1, dir)).toBeNull();

    // Snapshot rawMaxRowId captures unlinked row 2 while linked maxRowId remains 1.
    const snap = readSyncSnapshot(dbPath, { afterRowId: 0, homeDir: dir });
    expect(snap.maxRowId).toBe(1);
    expect(snap.rawMaxRowId).toBe(2);
  });
});
