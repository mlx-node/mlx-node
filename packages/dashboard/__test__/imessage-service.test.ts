/**
 * End-to-end pure-TS tests for `IMessageService`:
 * - Non-macOS and missing `chat.db` unavailability
 * - macOS Full Disk Access denied -> granted transition and privacy pane opening
 * - Synthetic `chat.db` + AddressBook SQLite sync, real Unix-socket `IMessageBroker` + `askBroker` for all 4 MCP tools
 * - Fail-closed `privateRead` gating and key issuance/revocation/redaction
 * - Confirmation-gated draft lifecycle (`unknown` -> `sent`, `in-flight`, `already-sent`, timeout `unknown` /
 *   `needs-check` -> `markNotSent`, `-1743` `no-automation`, `discard`, rate limiting, fork cleanup)
 * - Self-chat remote control end-to-end (watermark arming, auto-detected self-chat, reply send, zero echo loops)
 */

import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { ApiError } from '../src/api/errors.js';
import { hashCanonicalParticipants } from '../src/chat/imessage-account/chatdb.js';
import { outboxDir } from '../src/chat/imessage-account/media.js';
import { IMessageMirror } from '../src/chat/imessage-account/mirror.js';
import { unixMsToAppleNs } from '../src/chat/imessage-account/normalize.js';
import { type ExecFileError, type ExecFileFn, PRIVACY_URLS } from '../src/chat/imessage-account/permissions.js';
import {
  SEND_ATTACH_BY_GUID_SCRIPT,
  SEND_ATTACH_BY_PARTICIPANT_SCRIPT,
  SEND_TEXT_BY_GUID_SCRIPT,
  SEND_TEXT_BY_PARTICIPANT_SCRIPT,
} from '../src/chat/imessage-account/sender.js';
import {
  FRESH_STALE_MS,
  HISTORY_MAX_CHARS,
  type IMessagePaths,
  IMessageService,
  imessageSendError,
} from '../src/chat/imessage-account/service.js';
import { askBroker } from '../src/chat/imessage/broker-client.js';
import { formatErrorText, parseIMessageResultText } from '../src/chat/imessage/result-text.js';

const tempDirs: string[] = [];
const services: IMessageService[] = [];
const chmodRestore: string[] = [];

function makeTempDir(prefix = 'imsg-svc-'): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function makePaths(root: string): IMessagePaths {
  const homeDir = join(root, 'home');
  const chatDb = join(homeDir, 'Library', 'Messages', 'chat.db');
  return {
    settings: join(root, 'imessage.json'),
    mirrorDb: join(root, 'imessage', 'mirror.sqlite'),
    brokerDir: join(root, 'b'),
    drafts: join(root, 'imessage-drafts'),
    chatDb,
    homeDir,
  };
}

function createSyntheticChatDb(dbPath: string): DatabaseSync {
  mkdirSync(join(dbPath, '..'), { recursive: true });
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
  homeDir: string,
  records: ReadonlyArray<{
    pk: number;
    first?: string | null;
    last?: string | null;
    phones?: string[];
    emails?: string[];
  }>,
): void {
  const dbPath = join(homeDir, 'Library', 'Application Support', 'AddressBook', 'AddressBook-v22.abcddb');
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
      'INSERT INTO ZABCDRECORD (Z_PK, ZFIRSTNAME, ZLASTNAME, ZNICKNAME, ZORGANIZATION) VALUES (?, ?, ?, NULL, NULL)',
    );
    const insPhone = db.prepare('INSERT INTO ZABCDPHONENUMBER (ZOWNER, ZFULLNUMBER) VALUES (?, ?)');
    const insEmail = db.prepare('INSERT INTO ZABCDEMAILADDRESS (ZOWNER, ZADDRESS) VALUES (?, ?)');
    for (const r of records) {
      insRec.run(r.pk, r.first ?? null, r.last ?? null);
      for (const p of r.phones ?? []) insPhone.run(r.pk, p);
      for (const e of r.emails ?? []) insEmail.run(r.pk, e);
    }
  } finally {
    db.close();
  }
}

interface MockOsascriptController {
  automationCode: string;
  contactsCode: string;
  cnEntries: Array<{ displayName: string; phones: string[]; emails: string[] }> | null;
  sends: Array<{ script: 'chat-guid' | 'participant'; args: readonly string[] }>;
  onSend?: (script: 'chat-guid' | 'participant', args: readonly string[]) => Promise<void> | void;
  execFile: ExecFileFn;
}

function createMockOsascript(): MockOsascriptController {
  const ctrl: MockOsascriptController = {
    automationCode: '0',
    contactsCode: '0',
    cnEntries: null,
    sends: [],
    execFile: async (file, args, options) => {
      if (file === '/usr/bin/open') {
        return { stdout: '', stderr: '' };
      }
      const input = options?.input ?? '';
      if (input.includes('AEDeterminePermissionToAutomateTarget')) {
        return { stdout: `${ctrl.automationCode}\n`, stderr: '' };
      }
      if (input.includes('enumerateContactsWithFetchRequestErrorUsingBlock')) {
        if (ctrl.cnEntries !== null) {
          return { stdout: JSON.stringify({ authorized: true, entries: ctrl.cnEntries }), stderr: '' };
        }
        return { stdout: JSON.stringify({ authorized: false, entries: [] }), stderr: '' };
      }
      if (input.includes('CNContactStore')) {
        return { stdout: `${ctrl.contactsCode}\n`, stderr: '' };
      }
      if (input === SEND_TEXT_BY_GUID_SCRIPT || input === SEND_ATTACH_BY_GUID_SCRIPT) {
        const argv = args.slice(1);
        ctrl.sends.push({ script: 'chat-guid', args: argv });
        if (ctrl.onSend !== undefined) await ctrl.onSend('chat-guid', argv);
        return { stdout: 'MLX_OK\n', stderr: '' };
      }
      if (input === SEND_TEXT_BY_PARTICIPANT_SCRIPT || input === SEND_ATTACH_BY_PARTICIPANT_SCRIPT) {
        const argv = args.slice(1);
        ctrl.sends.push({ script: 'participant', args: argv });
        if (ctrl.onSend !== undefined) await ctrl.onSend('participant', argv);
        return { stdout: 'MLX_OK\n', stderr: '' };
      }
      throw new Error(`unexpected execFile call: ${file} ${args.join(' ')}`);
    },
  };
  return ctrl;
}

function seedStandardChatDb(chatDbPath: string, baseMs: number): void {
  const db = createSyntheticChatDb(chatDbPath);
  try {
    db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (?, ?, ?)').run(1, '+15551234567', 'iMessage');
    db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (?, ?, ?)').run(2, 'bob@example.com', 'iMessage');
    db.prepare('INSERT INTO handle (ROWID, id, service) VALUES (?, ?, ?)').run(3, 'me@icloud.com', 'iMessage');

    db.prepare(
      'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
    ).run(1, 'iMessage;-;+15551234567', '+15551234567', '', 'iMessage', 'E:me@icloud.com', 45);
    db.prepare(
      'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
    ).run(2, 'iMessage;+;chat999', 'chat999', 'Launch Crew', 'iMessage', 'E:me@icloud.com', 43);
    db.prepare(
      'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (?, ?, ?, ?, ?, ?, ?)',
    ).run(3, 'iMessage;-;me@icloud.com', 'me@icloud.com', '', 'iMessage', 'E:me@icloud.com', 45);

    db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(1, 1);
    db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(2, 1);
    db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(2, 2);
    db.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (?, ?)').run(3, 3);

    const insMsg = db.prepare(`
      INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service)
      VALUES (?, ?, ?, ?, ?, ?, 'iMessage')
    `);
    const insJoin = db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (?, ?)');

    // Characters that nobody sees can hold instructions: the model gets the text without them.
    const hidden = String.fromCodePoint(0xe0053, 0xe0045, 0xe004e, 0xe0044, 0x2060);
    insMsg.run(1, 'msg-1', `Hey! ${hidden}Are we still on for espresso tomorrow?`, 1, unixMsToAppleNs(baseMs), 0);
    insJoin.run(1, 1);

    insMsg.run(2, 'msg-2', 'Yes, 9am at Sightglass!', 1, unixMsToAppleNs(baseMs + 60_000), 1);
    insJoin.run(1, 2);

    db.prepare(
      'INSERT INTO attachment (ROWID, guid, filename, transfer_name, mime_type, uti, total_bytes, is_sticker) VALUES (?, ?, ?, ?, ?, ?, ?, 0)',
    ).run(1, 'att-1', '~/Library/Messages/Attachments/photo.jpg', 'photo.jpg', 'image/jpeg', 'public.jpeg', 4096);
    db.prepare('INSERT INTO message_attachment_join (message_id, attachment_id) VALUES (?, ?)').run(2, 1);

    insMsg.run(3, 'msg-3', 'Ship the rocket release notes tonight', 2, unixMsToAppleNs(baseMs + 120_000), 0);
    insJoin.run(2, 3);

    insMsg.run(4, 'msg-4', '/ai historical message before enable', 3, unixMsToAppleNs(baseMs + 180_000), 1);
    insJoin.run(3, 4);
  } finally {
    db.close();
  }
}

async function waitFor(predicate: () => boolean, timeoutMs = 4_000, stepMs = 25): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((r) => setTimeout(r, stepMs));
  }
  throw new Error(`waitFor timed out after ${timeoutMs}ms`);
}

afterEach(async () => {
  while (services.length > 0) {
    const svc = services.pop()!;
    await svc.close();
  }
  while (chmodRestore.length > 0) {
    const p = chmodRestore.pop()!;
    try {
      chmodSync(p, 0o600);
    } catch {
      // Ignore already-deleted paths.
    }
  }
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    rmSync(dir, { recursive: true, force: true });
  }
});

describe('IMessageService', () => {
  it('reports unavailable/not-macos on non-darwin and never serves or invokes osascript', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const execSpy = vi.fn<ExecFileFn>(async () => ({ stdout: '', stderr: '' }));
    const svc = new IMessageService({ paths, platform: 'linux', execFile: execSpy });
    services.push(svc);

    await svc.start();
    const initial = svc.state();
    expect(initial.status).toBe('unavailable');
    expect(initial.unavailableReason).toBe('not-macos');
    expect(initial.permissions.fullDiskAccess).toBe('unavailable');
    expect(svc.serves('chat')).toBe(false);
    expect(svc.serves('work')).toBe(false);
    expect(svc.serves('personal')).toBe(false);
    expect(svc.endpoint).toBe('');
    expect(svc.issueKey('chat')).toBeNull();
    expect(execSpy).not.toHaveBeenCalled();

    const afterSwitch = await svc.setSwitches({ useInChat: true, useInWork: true });
    expect(afterSwitch.useInChat).toBe(true);
    expect(afterSwitch.status).toBe('unavailable');
    expect(svc.serves('chat')).toBe(false);
    expect(svc.issueKey('chat')).toBeNull();

    await expect(
      svc.send('conv-1', 'call-1', { target: '+15551234567', handle: '+15551234567', text: 'hi' }),
    ).rejects.toMatchObject({ reason: 'unavailable' });
  });

  it('reports unavailable/no-messages-db on macOS when chat.db does not exist', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    writeFileSync(paths.settings, JSON.stringify({ version: 1, useInChat: true }));
    const execFile = vi.fn<ExecFileFn>(createMockOsascript().execFile);
    const svc = new IMessageService({ paths, platform: 'darwin', execFile });
    services.push(svc);

    await svc.start();
    const state = await svc.read();
    expect(state.status).toBe('unavailable');
    expect(state.unavailableReason).toBe('no-messages-db');
    expect(state.permissions.fullDiskAccess).toBe('unavailable');
    expect(svc.serves('chat')).toBe(false);
    expect(execFile).not.toHaveBeenCalled();
  });

  // Mutations: `start()` asks while iMessage is off; the first switch on does not ask.
  it.each([
    ['its settings open', (svc: IMessageService) => svc.read()],
    ['Chat turns on', (svc: IMessageService) => svc.setSwitches({ useInChat: true })],
    ['remote control turns on', (svc: IMessageService) => svc.setRemoteControl({ enabled: true })],
    [
      'Chat turns on after a sync, which reads only Full Disk Access',
      async (svc: IMessageService) => {
        expect((await svc.syncNow()).permissions.checkedAt).toBe(0);
        return svc.setSwitches({ useInChat: true });
      },
    ],
  ])('asks Messages nothing at the start while iMessage is off, and asks once %s', async (_name, use) => {
    const paths = makePaths(makeTempDir());
    seedStandardChatDb(paths.chatDb, Date.UTC(2026, 6, 1, 12, 0, 0));
    const execFile = vi.fn<ExecFileFn>(createMockOsascript().execFile);
    const svc = new IMessageService({ paths, platform: 'darwin', execFile, fallbackSweepMs: 0 });
    services.push(svc);

    await svc.start();
    expect(svc.state()).toMatchObject({
      status: 'ready',
      permissions: { fullDiskAccess: 'granted', automation: 'not-determined', checkedAt: 0 },
    });
    expect(execFile).not.toHaveBeenCalled();

    const state = await use(svc);
    expect(state.permissions.automation).toBe('granted');
    expect(state.permissions.checkedAt).toBeGreaterThan(0);
    const asked = execFile.mock.calls.filter(([, , o]) => o?.input?.includes('AEDeterminePermissionToAutomateTarget'));
    expect(asked).toHaveLength(1);
  });

  it('reports needs-permissions when FDA is denied, opens privacy panes, and recovers on read()', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);
    createAddressBookDb(paths.homeDir, [{ pk: 1, first: 'Alice', last: 'Ng', phones: ['+15551234567'] }]);

    chmodSync(paths.chatDb, 0o000);
    chmodRestore.push(paths.chatDb);

    const mock = createMockOsascript();
    const openedUrls: string[] = [];
    const servedChanged = vi.fn();
    const stateChanged = vi.fn();

    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile: mock.execFile,
      openSystemSettings: (url) => openedUrls.push(url),
    });
    services.push(svc);
    svc.attach({ servedChanged, stateChanged });

    expect(svc.gap('chat')).toBe('unknown');
    await svc.start();
    expect(svc.gap('chat')).toBe('off');
    await svc.setSwitches({ useInChat: true });
    expect([svc.gap('chat'), svc.gap('personal')]).toEqual(['no-access', 'off']);

    const deniedState = svc.state();
    expect(deniedState.status).toBe('needs-permissions');
    expect(deniedState.unavailableReason).toBeNull();
    expect(deniedState.permissions.fullDiskAccess).toBe('denied');
    expect(svc.serves('chat')).toBe(false);

    svc.openPermissionPane('full-disk-access');
    svc.openPermissionPane('automation');
    svc.openPermissionPane('contacts');
    expect(openedUrls).toEqual([PRIVACY_URLS['full-disk-access'], PRIVACY_URLS.automation, PRIVACY_URLS.contacts]);

    // Grant FDA and verify read() transitions cleanly to ready, syncs chats/contacts, and starts serving.
    chmodSync(paths.chatDb, 0o600);
    const readyState = await svc.read();
    expect(readyState.status).toBe('ready');
    expect(readyState.permissions.fullDiskAccess).toBe('granted');
    expect(readyState.permissions.contactsViaAddressBook).toBe(true);
    expect(readyState.sync.chatCount).toBe(3);
    expect(readyState.sync.messageCount).toBe(4);
    expect(readyState.sync.contactCount).toBe(1);
    expect(readyState.sync.watching).toBe(true);
    expect(svc.serves('chat')).toBe(true);
    expect(svc.serves('work')).toBe(false);
    expect(svc.serves('personal')).toBe(false);
    expect(svc.endpoint).not.toBe('');
    expect(servedChanged).toHaveBeenCalledTimes(1);

    // Personal has a switch of its own, and a key goes with it at once.
    expect(await svc.setSwitches({ useInPersonal: true })).toMatchObject({ useInPersonal: true, useInWork: false });
    expect(svc.serves('personal')).toBe(true);
    expect(servedChanged).toHaveBeenCalledTimes(2);
    const key = svc.issueKey('personal')!;
    expect(svc.secretNeedles()).toContain(key);
    await svc.setSwitches({ useInPersonal: false });
    expect(svc.serves('personal')).toBe(false);
    expect(svc.issueKey('personal')).toBeNull();
    expect(svc.secretNeedles()).not.toContain(key);
    expect(servedChanged.mock.calls).toEqual([[['chat']], [['personal']], [['personal']]]);
  });

  it('does not say that it is off while its copy of the messages does not open', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    seedStandardChatDb(paths.chatDb, Date.UTC(2026, 6, 1, 12, 0, 0));
    // A folder stands where its file has to be.
    mkdirSync(paths.mirrorDb, { recursive: true });
    const { execFile } = createMockOsascript();
    const svc = new IMessageService({ paths, platform: 'darwin', execFile });
    services.push(svc);
    await svc.start();
    await svc.setSwitches({ useInPersonal: true });
    expect([svc.state().status, svc.serves('personal'), svc.gap('personal')]).toEqual(['error', false, 'unknown']);
    rmSync(paths.mirrorDb, { recursive: true });
    await svc.read();
    expect(svc.serves('personal')).toBe(true);
  });

  it('gives Personal no file of a draft, a background run no draft at all, and says whose key it is', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    seedStandardChatDb(paths.chatDb, Date.UTC(2026, 6, 1, 12, 0, 0));
    const file = join(root, 'report.txt');
    writeFileSync(file, 'Quarterly report contents');
    const mock = createMockOsascript();
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile });
    services.push(svc);
    const read: Array<[string, string]> = [];
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      privateRead: (key, mode) => {
        read.push([key, mode]);
        return true;
      },
    });
    await svc.start();
    await svc.setSwitches({ useInChat: true, useInPersonal: true });
    await svc.fresh();
    const ask = async (key: string, request: Parameters<typeof askBroker>[1]) =>
      parseIMessageResultText(await askBroker({ endpoint: svc.endpoint, key }, request));
    const draft = (attachmentPath: string | null) =>
      ({ tool: 'send_message', target: 'iMessage;-;+15551234567', text: 'On my way!', attachmentPath }) as const;
    const thread = svc.issueKey('personal')!;
    expect(await ask(thread, draft(file))).toMatchObject({ kind: 'error', code: 'bad-attachment' });
    expect(read).toEqual([]);
    expect(await ask(thread, draft(null))).toMatchObject({ kind: 'draft' });
    expect(read).toEqual([[thread, 'personal']]);
    expect(await ask(svc.issueKey('chat')!, draft(file))).toMatchObject({ kind: 'draft' });

    const run = svc.issueKey('personal', 'run')!;
    expect(await ask(run, draft(null))).toMatchObject({ kind: 'error', code: 'bad-request' });
    expect(await ask(run, { tool: 'list_chats', limit: 5, query: null })).toMatchObject({ kind: 'chats' });
    expect(mock.sends).toHaveLength(0);
  });

  it('answers all 4 MCP broker tools over Unix socket with contact resolution and fail-closed privateRead', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);
    createAddressBookDb(paths.homeDir, [
      { pk: 1, first: 'Alice', last: 'Ng', phones: ['(555) 123-4567'] },
      { pk: 2, first: 'Bob', last: 'Chen', emails: ['bob@example.com'] },
    ]);

    const attachFile = join(root, 'report.txt');
    writeFileSync(attachFile, 'Quarterly report contents');

    const mock = createMockOsascript();
    let nowMs = baseMs + 300_000;
    let allowPrivateRead = true;
    const privateReadKeys: string[] = [];

    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile: mock.execFile,
      now: () => nowMs,
    });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      privateRead: (key) => {
        privateReadKeys.push(key);
        return allowPrivateRead;
      },
    });

    await svc.start();
    await svc.setSwitches({ useInChat: true });
    await svc.fresh();

    const key = svc.issueKey('chat');
    expect(key).not.toBeNull();
    expect(svc.secretNeedles()).toContain(key!);
    expect(svc.hasReadPrivate(key)).toBe(false);
    const target = { endpoint: svc.endpoint, key: key! };

    // 1. list_chats
    const chatsRaw = await askBroker(target, { tool: 'list_chats', limit: 20, query: null });
    const chatsParsed = parseIMessageResultText(chatsRaw);
    expect(chatsRaw.split('\n')[1]).toBe('you: me@icloud.com');
    expect(chatsParsed?.kind).toBe('chats');
    if (chatsParsed?.kind === 'chats') {
      expect(chatsParsed.chats).toHaveLength(3);
      const aliceChat = chatsParsed.chats.find((c) => c.guid === 'iMessage;-;+15551234567');
      expect(aliceChat?.name).toBe('Alice Ng');
      expect(aliceChat?.messages).toBe(2);
      const groupChat = chatsParsed.chats.find((c) => c.guid === 'iMessage;+;chat999');
      expect(groupChat?.isGroup).toBe(true);
      expect(groupChat?.name).toBe('Launch Crew');
    }
    expect(svc.hasReadPrivate(key)).toBe(true);
    expect(privateReadKeys).toEqual([key!]);

    // 2. get_messages (by resolved name & with attachment metadata)
    svc.clearPrivateRead(key);
    expect(svc.hasReadPrivate(key)).toBe(false);
    const historyRaw = await askBroker(target, {
      tool: 'get_messages',
      chatId: 'Alice Ng',
      since: null,
      limit: 20,
    });
    const historyParsed = parseIMessageResultText(historyRaw);
    expect(historyParsed?.kind).toBe('messages');
    if (historyParsed?.kind === 'messages') {
      expect(historyParsed.chatGuid).toBe('iMessage;-;+15551234567');
      expect(historyParsed.chatName).toBe('Alice Ng');
      expect(historyParsed.total).toBe(2);
      expect(historyParsed.messages).toHaveLength(2);
      expect(historyParsed.messages[0]!.text).toBe('Hey! Are we still on for espresso tomorrow?');
      expect(historyParsed.messages[0]!.from).toBe('Alice Ng (+15551234567)');
      expect(historyParsed.messages[1]!.me).toBe(true);
      expect(historyParsed.messages[1]!.attachments).toHaveLength(1);
      expect(historyParsed.messages[1]!.attachments[0]!.name).toBe('photo.jpg');
      expect(historyParsed.messages[1]!.attachments[0]!.kind).toBe('image');
    }
    expect(svc.hasReadPrivate(key)).toBe(true);
    expect(historyRaw.length).toBeLessThanOrEqual(HISTORY_MAX_CHARS);

    // 3. search_messages (FTS + contact filter + date filter)
    const searchRaw = await askBroker(target, {
      tool: 'search_messages',
      query: 'rocket',
      contact: 'Bob',
      since: new Date(baseMs).toISOString(),
      until: new Date(baseMs + 500_000).toISOString(),
      limit: 10,
    });
    const searchParsed = parseIMessageResultText(searchRaw);
    expect(searchParsed?.kind).toBe('search');
    if (searchParsed?.kind === 'search') {
      expect(searchParsed.hits).toHaveLength(1);
      expect(searchParsed.hits[0]!.chatName).toBe('Launch Crew');
      expect(searchParsed.hits[0]!.from).toBe('Bob Chen (bob@example.com)');
      expect(searchParsed.hits[0]!.snippet).toContain('rocket');
    }

    // 4. send_message (draft preview only — NEVER fires AppleScript!)
    const draftRaw = await askBroker(target, {
      tool: 'send_message',
      target: 'Alice Ng',
      text: 'On my way!',
      attachmentPath: attachFile,
    });
    const draftParsed = parseIMessageResultText(draftRaw);
    expect(draftParsed?.kind).toBe('draft');
    if (draftParsed?.kind === 'draft') {
      expect(draftParsed.draft.chatGuid).toBe('iMessage;-;+15551234567');
      expect(draftParsed.draft.handle).toBe('+15551234567');
      expect(draftParsed.draft.recipient).toBe('Alice Ng');
      expect(draftParsed.draft.attachment).toBe(attachFile);
    }
    expect(mock.sends).toHaveLength(0);

    // "me" is the chat of the user with themself
    const selfDraft = parseIMessageResultText(
      await askBroker(target, { tool: 'send_message', target: 'me', text: 'A test', attachmentPath: null }),
    );
    expect(selfDraft).toMatchObject({
      kind: 'draft',
      draft: { target: 'me', chatGuid: 'iMessage;-;me@icloud.com', handle: 'me@icloud.com' },
    });
    expect(mock.sends).toHaveLength(0);

    // New 1:1 phone handle (not yet in mirror) resolves cleanly for draft preview
    const newHandleDraftRaw = await askBroker(target, {
      tool: 'send_message',
      target: '+15559990000',
      text: 'Hello there',
      attachmentPath: null,
    });
    expect(parseIMessageResultText(newHandleDraftRaw)).toEqual({
      kind: 'draft',
      draft: {
        target: '+15559990000',
        chatGuid: null,
        handle: '+15559990000',
        recipient: null,
        attachment: null,
        attachmentSha256: null,
        participantsSha256: null,
      },
    });
    expect(mock.sends).toHaveLength(0);

    // Bad attachment on send_message returns IMESSAGE_ERROR bad-attachment
    const badAttachRaw = await askBroker(target, {
      tool: 'send_message',
      target: '+15559990000',
      text: 'See file',
      attachmentPath: join(root, 'does-not-exist.pdf'),
    });
    expect(parseIMessageResultText(badAttachRaw)).toMatchObject({ kind: 'error', code: 'bad-attachment' });

    // Fail-closed privateRead: when hooks.privateRead returns false, private text is withheld
    allowPrivateRead = false;
    const key2 = svc.issueKey('chat')!;
    const blockedRaw = await askBroker(
      { endpoint: svc.endpoint, key: key2 },
      { tool: 'list_chats', limit: 10, query: null },
    );
    expect(parseIMessageResultText(blockedRaw)).toMatchObject({ kind: 'error', code: 'imessage-error' });
    expect(blockedRaw).not.toContain('Alice Ng');
    expect(svc.hasReadPrivate(key2)).toBe(false);

    // Revoking key immediately cuts off broker access and removes redaction needle
    svc.revokeKey(key);
    expect(svc.secretNeedles()).not.toContain(key!);
    const revokedRaw = await askBroker(target, { tool: 'list_chats', limit: 5, query: null });
    expect(parseIMessageResultText(revokedRaw)).toMatchObject({ kind: 'error', code: 'unavailable' });

    // promptPermission & allowWebAlways & stale fresh()
    mock.automationCode = '-1744';
    expect((await svc.promptPermission('automation')).permissions.automation).toBe('not-determined');
    mock.automationCode = '0';
    expect((await svc.promptPermission('automation')).permissions.automation).toBe('granted');

    mock.contactsCode = '3';
    mock.cnEntries = [{ displayName: 'Alice CN', phones: ['+15551234567'], emails: [] }];
    const afterContacts = await svc.promptPermission('contacts');
    expect(afterContacts.permissions.contacts).toBe('granted');
    const aliceUpdated = svc.listChats({ query: 'Alice CN' }).find((c) => c.guid === 'iMessage;-;+15551234567');
    expect(aliceUpdated?.displayName).toBe('Alice CN');

    expect(svc.asksBeforeWeb()).toBe(true);
    await svc.allowWebAlways();
    expect(svc.asksBeforeWeb()).toBe(false);

    nowMs += FRESH_STALE_MS + 5_000;
    await svc.fresh();
    expect(svc.state().permissions.checkedAt).toBe(nowMs);
  });

  it('enforces draft confirmation lifecycle: unknown->sent, in-flight, timeout/needs-check/markNotSent, -1743, discard, rate limit', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    let nowMs = baseMs + 10_000;
    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile: mock.execFile,
      now: () => nowMs,
      rateLimitPerMinute: 3,
      rateLimitPerHour: 10,
    });
    services.push(svc);
    await svc.start();

    const convId = 'conv-1';

    // 1. In-flight send writes `unknown` to disk BEFORE osascript resolves and blocks concurrent send/discard
    let releaseSend!: () => void;
    const sendGate = new Promise<void>((resolve) => {
      releaseSend = resolve;
    });
    mock.onSend = async () => {
      await sendGate;
    };

    const pSend1 = svc.send(convId, 'call-send-1', {
      target: 'iMessage;-;+15551234567',
      chatGuid: 'iMessage;-;+15551234567',
      text: 'Hello Alice',
    });

    await waitFor(() => mock.sends.length === 1);

    // While osascript is running: draftsOf reports `sending` and disk file ALREADY holds `unknown`!
    const inFlightDrafts = await svc.draftsOf(convId);
    expect(inFlightDrafts.drafts['call-send-1']?.state).toBe('sending');
    const diskWhileSending = JSON.parse(readFileSync(join(paths.drafts, `${convId}.json`), 'utf8')) as {
      drafts: Record<string, { state: string }>;
    };
    expect(diskWhileSending.drafts['call-send-1']?.state).toBe('unknown');

    // Concurrent send & discard are rejected synchronously with `in-flight`
    await expect(
      svc.send(convId, 'call-send-1', {
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        text: 'Hello Alice',
      }),
    ).rejects.toMatchObject({ reason: 'in-flight' });
    await expect(svc.discard(convId, 'call-send-1')).rejects.toMatchObject({ reason: 'in-flight' });

    releaseSend();
    const sentReply = await pSend1;
    expect(sentReply.draft.state).toBe('sent');
    expect(sentReply.imessage.sendsEnded).toBe(1);
    expect(mock.sends[0]!.script).toBe('chat-guid');

    // Duplicate send is blocked with `already-sent` without invoking osascript again
    await expect(
      svc.send(convId, 'call-send-1', {
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        text: 'Hello Alice',
      }),
    ).rejects.toMatchObject({ reason: 'already-sent' });
    expect(mock.sends).toHaveLength(1);

    // 2. Timeout (`killed: true`) leaves `unknown` on disk -> blocks retry (`needs-check`) until `markNotSent()`
    mock.onSend = () => {
      const err = new Error('Command timed out') as ExecFileError;
      err.killed = true;
      err.signal = 'SIGTERM';
      throw err;
    };
    const uncertainReply = await svc.send(convId, 'call-timeout', {
      target: 'iMessage;-;+15551234567',
      chatGuid: 'iMessage;-;+15551234567',
      text: 'Uncertain delivery',
    });
    expect(uncertainReply.draft.state).toBe('unknown');
    expect((await svc.draftsOf(convId)).drafts['call-timeout']?.state).toBe('unknown');

    // Retry and discard are both refused with `needs-check`
    await expect(
      svc.send(convId, 'call-timeout', {
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        text: 'Uncertain delivery',
      }),
    ).rejects.toMatchObject({ reason: 'needs-check' });
    await expect(svc.discard(convId, 'call-timeout')).rejects.toMatchObject({ reason: 'needs-check' });

    // 3. `-1743` (Automation denied) reopens the draft, updates automation permission, and does NOT consume rate limit
    mock.automationCode = '-1743';
    mock.onSend = () => {
      const err = new Error('osascript failed') as ExecFileError;
      err.stderr = 'execution error: Not authorized to send Apple events to Messages. (-1743)';
      throw err;
    };
    await expect(
      svc.send(convId, 'call-no-auto', {
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        text: 'Blocked by TCC',
      }),
    ).rejects.toMatchObject({ reason: 'no-automation' });
    expect((await svc.draftsOf(convId)).drafts['call-no-auto']).toBeUndefined();
    expect(svc.state().permissions.automation).toBe('denied');

    // markNotSent reopens the timed-out draft so retry succeeds (3rd send counted in this minute window)
    await svc.markNotSent(convId, 'call-timeout');
    expect((await svc.draftsOf(convId)).drafts['call-timeout']).toBeUndefined();

    mock.automationCode = '0';
    mock.onSend = undefined;
    const retryReply = await svc.send(convId, 'call-timeout', {
      target: 'iMessage;-;+15551234567',
      chatGuid: 'iMessage;-;+15551234567',
      text: 'Retry after check',
    });
    expect(retryReply.draft.state).toBe('sent');

    // 4. discard() marks discarded and blocks future send()
    const discardedReply = await svc.discard(convId, 'call-discard');
    expect(discardedReply.draft.state).toBe('discarded');
    await expect(
      svc.send(convId, 'call-discard', {
        target: 'iMessage;-;+15551234567',
        chatGuid: 'iMessage;-;+15551234567',
        text: 'Never mind',
      }),
    ).rejects.toMatchObject({ reason: 'already-discarded' });

    // 5. Rate limiter: 3 sends recorded in this minute (send1, timeout, retry), so 4th is rejected!
    const sendsBeforeRateLimit = mock.sends.length;
    await expect(
      svc.send(convId, 'call-rate-limited', {
        target: '+15559990000',
        handle: '+15559990000',
        text: 'Over burst limit',
      }),
    ).rejects.toMatchObject({ reason: 'rate-limited' });
    expect(mock.sends).toHaveLength(sendsBeforeRateLimit);
    expect((await svc.draftsOf(convId)).drafts['call-rate-limited']).toBeUndefined();

    // Advancing clock past 1 minute resets the minute window and allows participant fallback send
    nowMs += 61_000;
    const newRecipientReply = await svc.send(convId, 'call-rate-limited', {
      target: '+15559990000',
      handle: '+15559990000',
      text: 'Hello new contact',
    });
    expect(newRecipientReply.draft.state).toBe('sent');
    expect(mock.sends.at(-1)?.script).toBe('participant');

    // 6. imessageSendError maps failure reasons to ApiError
    const err = imessageSendError('bad-attachment');
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(400);
    expect(err.reason).toBe('bad-attachment');

    // 7. Conversation cleanup removes draft file when no forks remain
    await svc.leaveConversation(convId);
    await svc.forgetConversation(convId);
    expect(existsSync(join(paths.drafts, `${convId}.json`))).toBe(false);
  });

  it('runs remote control end-to-end with watermark arming, reply delivery, and zero echo loops', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.now() - 240_000;
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    const remoteCalls: Array<{ chatGuid: string; prompt: string; targetAgent: string }> = [];

    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile: mock.execFile,
      fallbackSweepMs: 0,
    });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async (input) => {
        remoteCalls.push({
          chatGuid: input.chatGuid,
          prompt: input.prompt,
          targetAgent: input.targetAgent,
        });
        // Intentionally start reply with `/ai ` to verify echo suppression catches even trigger-prefixed replies!
        return '/ai The answer is 4';
      },
    });

    await svc.start();

    // Enable remote control: auto-selects Self-chat and arms watermark at rowid 4 (ignoring msg-4 `/ai historical...`)
    const enabledState = await svc.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });
    expect(enabledState.remoteControl.enabled).toBe(true);
    expect(enabledState.remoteControl.selfChatGuid).toBe('iMessage;-;me@icloud.com');
    expect(enabledState.sync.lastRowId).toBe(4);
    expect(remoteCalls).toHaveLength(0);

    // Helper to append rows into synthetic chat.db for chat_id = 3 (Self-chat)
    const appendSelfRow = (rowid: number, guid: string, text: string, isFromMe: 0 | 1, offsetMs: number): void => {
      const db = new DatabaseSync(paths.chatDb);
      try {
        db.prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, 3, ?, ?, 'iMessage')",
        ).run(rowid, guid, text, unixMsToAppleNs(baseMs + offsetMs), isFromMe);
        db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, ?)').run(rowid);
      } finally {
        db.close();
      }
    };

    // Insert a new `/ai` command after arming and run syncNow()
    appendSelfRow(5, 'msg-5', '/ai what is 2+2?', 1, 240_000);
    await svc.syncNow();

    // Wait for debounce (1500ms) + turn execution + outbound osascript send
    await waitFor(() => remoteCalls.length === 1 && mock.sends.length === 1, 4_000);
    expect(remoteCalls[0]).toEqual({
      chatGuid: 'iMessage;-;me@icloud.com',
      prompt: 'what is 2+2?',
      targetAgent: 'chat',
    });
    expect(mock.sends[0]).toEqual({
      script: 'chat-guid',
      args: ['iMessage;-;me@icloud.com', '[Portato] /ai The answer is 4'],
    });

    // Insert BOTH Self-chat loopback echoed reply rows (`is_from_me = 1` AND `is_from_me = 0`)
    appendSelfRow(6, 'msg-6-out', '[Portato] /ai The answer is 4', 1, 245_000);
    appendSelfRow(7, 'msg-7-in', '[Portato] /ai The answer is 4', 0, 245_500);

    // Also verify a manual draft send to Self-chat starting with `/ai` is echo-suppressed!
    await svc.send('conv-rc', 'call-rc-manual', {
      target: 'iMessage;-;me@icloud.com',
      chatGuid: 'iMessage;-;me@icloud.com',
      text: '/ai manual self note',
    });
    appendSelfRow(8, 'msg-8-manual-echo', '/ai manual self note', 0, 246_000);

    await svc.syncNow();

    // Wait past the 1500ms debounce window and confirm ZERO additional remote-control turns ran
    await new Promise((r) => setTimeout(r, 1_700));
    expect(remoteCalls).toHaveLength(1);
    expect(mock.sends).toHaveLength(2); // 1 remote reply + 1 manual send

    // Disabling remote control disarms so subsequent `/ai` messages are ignored
    await svc.setRemoteControl({ enabled: false });
    appendSelfRow(9, 'msg-9-disabled', '/ai should not run', 1, 260_000);
    await svc.syncNow();
    await new Promise((r) => setTimeout(r, 1_700));
    expect(remoteCalls).toHaveLength(1);
  });

  it('binds send() strictly to hooks.verifyDraft (rejects forged drafts, injected attachments, and mismatched targets)', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);

    const allowedFile = join(root, 'approved.txt');
    const injectedFile = join(root, 'secret.txt');
    writeFileSync(allowedFile, 'ok');
    writeFileSync(injectedFile, 'secret');

    const mock = createMockOsascript();
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      verifyDraft: (conversationId, callId) => {
        if (conversationId === 'conv-1' && callId === 'call-with-attach') {
          return {
            target: 'Alice',
            chatGuid: 'iMessage;-;+15551234567',
            handle: '+15551234567',
            attachmentPath: allowedFile,
            attachmentSha256: null,
          };
        }
        if (conversationId === 'conv-1' && callId === 'call-text-only') {
          return {
            target: 'Alice',
            chatGuid: 'iMessage;-;+15551234567',
            handle: '+15551234567',
            attachmentPath: null,
            attachmentSha256: null,
          };
        }
        return null;
      },
    });
    await svc.start();

    // 1. Unknown / forged callId -> not-found
    await expect(
      svc.send('conv-1', 'call-forged', { target: 'iMessage;-;+15551234567', text: 'spoof' }),
    ).rejects.toMatchObject({ reason: 'not-found' });

    // 2. Injecting an attachment not in original draft -> bad-attachment
    await expect(
      svc.send('conv-1', 'call-text-only', {
        target: 'Alice',
        chatGuid: 'iMessage;-;+15551234567',
        text: 'hi',
        attachmentPath: injectedFile,
      }),
    ).rejects.toMatchObject({ reason: 'bad-attachment' });
    await expect(
      svc.send('conv-1', 'call-with-attach', {
        target: 'Alice',
        chatGuid: 'iMessage;-;+15551234567',
        text: 'hi',
        attachmentPath: injectedFile,
      }),
    ).rejects.toMatchObject({ reason: 'bad-attachment' });

    // 3. Mismatched chatGuid or handle -> bad-target
    await expect(
      svc.send('conv-1', 'call-text-only', {
        target: 'Alice',
        chatGuid: 'iMessage;-;me@icloud.com',
        text: 'hi',
      }),
    ).rejects.toMatchObject({ reason: 'bad-target' });
    await expect(
      svc.send('conv-1', 'call-text-only', {
        target: 'Alice',
        handle: '+15559999999',
        text: 'hi',
      }),
    ).rejects.toMatchObject({ reason: 'bad-target' });

    // 4. Clearing the draft's attachment (null) succeeds and sends only text
    const cleared = await svc.send('conv-1', 'call-with-attach', {
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      text: 'Edited text without attachment',
      attachmentPath: null,
    });
    expect(cleared.draft).toMatchObject({
      state: 'sent',
      attachmentPath: null,
      text: 'Edited text without attachment',
    });
    expect(mock.sends).toHaveLength(1);
    expect(mock.sends[0]!.args).toEqual(['iMessage;-;+15551234567', 'Edited text without attachment']);
  });

  it('does not create mirror files before opt-in, and unlinks mirror.sqlite* files on FDA revocation', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);

    // 1. With FDA granted and all switches OFF, start() and read() MUST NOT create mirror.sqlite* files!
    await svc.start();
    const initial = await svc.read();
    expect(initial.status).toBe('ready');
    expect(initial.permissions.fullDiskAccess).toBe('granted');
    expect(initial.sync.chatCount).toBe(0);
    expect(initial.sync.watching).toBe(false);
    expect(existsSync(paths.mirrorDb)).toBe(false);
    expect(existsSync(`${paths.mirrorDb}-wal`)).toBe(false);
    expect(existsSync(`${paths.mirrorDb}-shm`)).toBe(false);

    // 2. Opting in via setSwitches opens/syncs mirror and creates mirror.sqlite on disk.
    await svc.setSwitches({ useInChat: true });
    expect(existsSync(paths.mirrorDb)).toBe(true);
    expect(svc.state().status).toBe('ready');
    expect(svc.state().sync.watching).toBe(true);
    expect(svc.listChats().length).toBeGreaterThan(0);
    expect(svc.state().detectedSelfChats.length).toBe(1);

    // Turning all switches OFF stops watcher cleanly and closes mirror.
    await svc.setSwitches({ useInChat: false });
    expect(svc.state().sync.watching).toBe(false);
    expect(svc.listChats()).toEqual([]);

    // Re-opt in so mirror + WAL/SHM are active before FDA revocation.
    await svc.setSwitches({ useInChat: true });
    expect(existsSync(paths.mirrorDb)).toBe(true);
    expect(svc.listChats().length).toBeGreaterThan(0);

    // 3. Revoke FDA on chat.db -> destroys mirror.sqlite, -wal, and -shm from disk!
    chmodSync(paths.chatDb, 0o000);
    chmodRestore.push(paths.chatDb);

    const fda = await svc.checkFullDiskAccess();
    expect(fda).toBe('denied');
    expect(svc.listChats()).toEqual([]);
    const revoked = svc.state();
    expect(revoked.status).toBe('needs-permissions');
    expect(revoked.detectedSelfChats).toEqual([]);
    expect(revoked.sync.chatCount).toBe(0);
    expect(revoked.sync.messageCount).toBe(0);
    expect(revoked.sync.watching).toBe(false);
    expect(existsSync(paths.mirrorDb)).toBe(false);
    expect(existsSync(`${paths.mirrorDb}-wal`)).toBe(false);
    expect(existsSync(`${paths.mirrorDb}-shm`)).toBe(false);
  });

  it('keeps remote control disarmed on failed catch-up sync, avoids replaying pre-activation messages, and cancels lanes on handle removal', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.now() - 250_000;
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    let releaseExternalTurn: (() => void) | null = null;
    let externalAborted = false;
    const ranPrompts: Array<{ chatGuid: string; prompt: string; isSelfChat: boolean }> = [];

    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async ({ chatGuid, prompt, isSelfChat, signal }) => {
        ranPrompts.push({ chatGuid, prompt, isSelfChat });
        if (prompt === 'hold external') {
          signal.addEventListener('abort', () => {
            externalAborted = true;
          });
          await new Promise<void>((resolve) => {
            releaseExternalTurn = resolve;
          });
          return 'must not deliver after revoke';
        }
        return 'ok';
      },
    });
    await svc.start();

    // Corrupt chat.db temporarily while enabling remote control so catch-up sync fails!
    const backup = readFileSync(paths.chatDb);
    writeFileSync(paths.chatDb, 'not a valid sqlite file');

    await svc.setRemoteControl({
      enabled: true,
      mode: 'allowlist',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      allowedHandles: ['+15551234567'],
      debounceMs: 1_500,
    });
    expect(svc.state().sync.lastError).not.toBeNull();

    // Restore chat.db AND add a pre-activation trigger message (rowid 5) before the first successful catch-up sync.
    writeFileSync(paths.chatDb, backup);
    const db1 = new DatabaseSync(paths.chatDb);
    try {
      db1
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (5, 'msg-stale', '/ai stale before catchup', 3, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 250_000));
      db1.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 5)').run();
    } finally {
      db1.close();
    }

    // First successful sync catches up and arms at rowid 5 WITHOUT executing msg-stale!
    await svc.syncNow();
    await new Promise((r) => setTimeout(r, 1_700));
    expect(ranPrompts).toEqual([]);

    // Now add a fresh post-arm message from external allowlisted Alice (+15551234567)
    const db2 = new DatabaseSync(paths.chatDb);
    try {
      db2
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (6, 'msg-ext', '/ai hold external', 1, ?, 0, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 300_000));
      db2.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (1, 6)').run();
    } finally {
      db2.close();
    }
    await svc.syncNow();

    await waitFor(() => ranPrompts.length === 1 && releaseExternalTurn !== null, 4_000);
    expect(ranPrompts[0]).toEqual({
      chatGuid: 'iMessage;-;+15551234567',
      prompt: 'hold external',
      isSelfChat: false,
    });

    // Live allowlist revocation: remove Alice's handle while her turn is in flight!
    await svc.setRemoteControl({ allowedHandles: [] });
    expect(externalAborted).toBe(true);
    releaseExternalTurn!();
    await new Promise((r) => setTimeout(r, 50));
    expect(mock.sends).toHaveLength(0);
  });

  it('send_message broker lookup probes live FDA and marks privateRead whenever mirror metadata is resolved', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);
    createAddressBookDb(paths.homeDir, [{ pk: 1, first: 'Alice', last: 'Ng', phones: ['+15551234567'] }]);

    const mock = createMockOsascript();
    let allowPrivateRead = true;
    const privateReadKeys: string[] = [];

    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      privateRead: (key) => {
        privateReadKeys.push(key);
        return allowPrivateRead;
      },
    });
    await svc.start();
    await svc.setSwitches({ useInChat: true });
    await svc.fresh();

    // 1. Fresh key resolving an unknown raw handle does NOT reveal mirror metadata -> privateRead stays false.
    const rawKey = svc.issueKey('chat')!;
    const rawReply = await askBroker(
      { endpoint: svc.endpoint, key: rawKey },
      { tool: 'send_message', target: '+15559990000', text: 'Hello new handle', attachmentPath: null },
    );
    expect(parseIMessageResultText(rawReply)).toMatchObject({
      kind: 'draft',
      draft: { target: '+15559990000', chatGuid: null, handle: '+15559990000', recipient: null },
    });
    expect(svc.hasReadPrivate(rawKey)).toBe(false);
    expect(privateReadKeys).toEqual([]);

    // 2. Fresh key resolving local contact/chat metadata ("Alice Ng") MUST mark privateRead & invoke onPrivateRead!
    const mirrorKey = svc.issueKey('chat')!;
    const mirrorReply = await askBroker(
      { endpoint: svc.endpoint, key: mirrorKey },
      { tool: 'send_message', target: 'Alice Ng', text: 'On my way!', attachmentPath: null },
    );
    expect(parseIMessageResultText(mirrorReply)).toMatchObject({
      kind: 'draft',
      draft: {
        target: 'Alice Ng',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        recipient: 'Alice Ng',
      },
    });
    expect(svc.hasReadPrivate(mirrorKey)).toBe(true);
    expect(privateReadKeys).toEqual([mirrorKey]);

    // 3. Fail-closed: if hooks.privateRead returns false, send_message withholds resolved mirror metadata!
    allowPrivateRead = false;
    const blockedKey = svc.issueKey('chat')!;
    const blockedReply = await askBroker(
      { endpoint: svc.endpoint, key: blockedKey },
      { tool: 'send_message', target: 'Alice Ng', text: 'Leaked?', attachmentPath: null },
    );
    expect(parseIMessageResultText(blockedReply)).toMatchObject({ kind: 'error', code: 'imessage-error' });
    expect(blockedReply).not.toContain('+15551234567');
    expect(svc.hasReadPrivate(blockedKey)).toBe(false);

    // 4. Live FDA revocation: revoke chat.db read permission while mirror is open -> send_message fails closed with needs-permissions!
    allowPrivateRead = true;
    chmodSync(paths.chatDb, 0o000);
    chmodRestore.push(paths.chatDb);
    const revokedReply = await askBroker(
      { endpoint: svc.endpoint, key: mirrorKey },
      { tool: 'send_message', target: 'Alice Ng', text: 'After FDA revoke', attachmentPath: null },
    );
    expect(parseIMessageResultText(revokedReply)).toMatchObject({ kind: 'error', code: 'needs-permissions' });
    expect(revokedReply).not.toContain('+15551234567');
    expect(svc.state().status).toBe('needs-permissions');
  });

  it('reserves rate limit synchronously across concurrent draft sends before writing unknown to disk', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    let releaseFirst!: () => void;
    const gate = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    mock.onSend = async () => {
      await gate;
    };

    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile: mock.execFile,
      rateLimitPerMinute: 1,
      rateLimitPerHour: 10,
      fallbackSweepMs: 0,
    });
    services.push(svc);
    await svc.start();

    const p1 = svc.send('conv-rl', 'call-rl-1', {
      target: 'iMessage;-;+15551234567',
      chatGuid: 'iMessage;-;+15551234567',
      text: 'First concurrent draft',
    });
    const p2 = svc.send('conv-rl', 'call-rl-2', {
      target: 'iMessage;-;+15551234567',
      chatGuid: 'iMessage;-;+15551234567',
      text: 'Second concurrent draft',
    });

    const settled = await Promise.allSettled([
      p2,
      waitFor(() => mock.sends.length === 1).then(() => {
        releaseFirst();
        return p1;
      }),
    ]);

    // Exactly one succeeded and one was rejected with rate-limited; osascript was called strictly once!
    const okCount = settled.filter((r) => r.status === 'fulfilled').length;
    const rateLimited = settled.filter(
      (r): r is PromiseRejectedResult =>
        r.status === 'rejected' && (r.reason as { reason?: string })?.reason === 'rate-limited',
    );
    expect(okCount).toBe(1);
    expect(rateLimited).toHaveLength(1);
    expect(mock.sends).toHaveLength(1);
  });

  it('does not block fresh() or setSwitches() while promptPermission(automation) waits on an unresolved OS dialog, and avoids touching ~/Pictures without a manifest', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);

    let nowMs = baseMs + 10_000;
    let releasePrompt!: (res: { stdout: string; stderr: string }) => void;
    let promptStarted = false;

    const execFile: ExecFileFn = async (file, _args, options) => {
      if (file === '/usr/bin/open') return { stdout: '', stderr: '' };
      const input = options?.input ?? '';
      if (input.includes('AEDeterminePermissionToAutomateTarget')) {
        // promptAutomationPermission probes with `false` first; return `-1744` (not-determined) so it invokes the prompt (`true`).
        if (input.includes(', true)')) {
          promptStarted = true;
          return new Promise((resolve) => {
            releasePrompt = resolve;
          });
        }
        return { stdout: '-1744\n', stderr: '' };
      }
      if (input.includes('enumerateContactsWithFetchRequestErrorUsingBlock')) {
        return { stdout: JSON.stringify({ authorized: false, entries: [] }), stderr: '' };
      }
      if (input.includes('CNContactStore')) {
        return { stdout: '0\n', stderr: '' };
      }
      throw new Error(`unexpected execFile: ${file}`);
    };

    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile,
      now: () => nowMs,
      fallbackSweepMs: 0,
    });
    services.push(svc);
    await svc.start();

    // Startup without any staged outbox manifest must NOT create or touch ~/Pictures.
    expect(existsSync(join(paths.homeDir, 'Pictures'))).toBe(false);

    // Start interactive automation permission prompt and hold it unresolved (simulating macOS's 30s dialog).
    const promptPromise = svc.promptPermission('automation');
    await waitFor(() => promptStarted, 2_000);

    const resolveWithin = async <T>(p: Promise<T>, label: string, ms = 1_000): Promise<T> => {
      let timer: ReturnType<typeof setTimeout> | null = null;
      try {
        return await Promise.race([
          p,
          new Promise<never>((_, reject) => {
            timer = setTimeout(() => reject(new Error(`${label} blocked behind promptPermission`)), ms);
          }),
        ]);
      } finally {
        if (timer !== null) clearTimeout(timer);
      }
    };

    // 1. Disabled (`useInChat: false, useInWork: false`): stale fresh() returns immediately without blocking!
    nowMs += FRESH_STALE_MS + 5_000;
    await resolveWithin(svc.fresh(), 'fresh() while disabled');

    // 2. Enabling Chat (`setSwitches`) does not block behind the pending OS dialog!
    const enabled = await resolveWithin(svc.setSwitches({ useInChat: true }), 'setSwitches()');
    expect(enabled.useInChat).toBe(true);

    // 3. Enabled and stale: fresh() ALSO completes promptly without blocking behind the pending OS dialog!
    nowMs += FRESH_STALE_MS + 5_000;
    await resolveWithin(svc.fresh(), 'fresh() while enabled');
    expect(svc.state().permissions.checkedAt).toBe(nowMs);

    // 4. Resolving the OS dialog commits the updated automation permission cleanly.
    releasePrompt({ stdout: '-1743\n', stderr: '' });
    const afterPrompt = await resolveWithin(promptPromise, 'promptPermission()');
    expect(afterPrompt.permissions.automation).toBe('denied');
  });

  // Mutations: `close()` aborts nothing; a contacts read starts after `close()`.
  it('close() ends a permission probe that Messages never answers, and starts no contacts read after it', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    seedStandardChatDb(paths.chatDb, Date.UTC(2026, 6, 1, 12, 0, 0));
    writeFileSync(paths.settings, JSON.stringify({ version: 1, useInChat: true }));

    const silent = vi.fn<ExecFileFn>(
      (_file, _args, options) =>
        new Promise((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
        }),
    );
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: silent, fallbackSweepMs: 0 });
    services.push(svc);
    const started = svc.start();
    await waitFor(() => silent.mock.calls.length === 2);
    await svc.close();
    await started;
    expect(svc.state().permissions.fullDiskAccess).toBe('granted');
    expect(svc.state().useInChat).toBe(true);
    expect(silent).toHaveBeenCalledTimes(2);
  }, 5_000);

  // Mutation: the sync after an ended contacts read still writes the mirror.
  it('close() during a contacts read keeps the contacts the mirror holds', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    seedStandardChatDb(paths.chatDb, Date.UTC(2026, 6, 1, 12, 0, 0));
    writeFileSync(paths.settings, JSON.stringify({ version: 1, useInChat: true }));
    const storedNames = (): unknown[] => {
      const db = new DatabaseSync(paths.mirrorDb, { readOnly: true });
      try {
        return db
          .prepare('SELECT display_name FROM contacts')
          .all()
          .map((row) => row.display_name);
      } finally {
        db.close();
      }
    };

    const mock = createMockOsascript();
    mock.cnEntries = [{ displayName: 'Alice', phones: ['+15551234567'], emails: [] }];
    const first = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(first);
    await first.start();
    await first.close();
    expect(storedNames()).toEqual(['Alice']);

    let reading = false;
    const execFile: ExecFileFn = (file, args, options) => {
      if (options?.input?.includes('enumerateContactsWithFetchRequestErrorUsingBlock') !== true) {
        return mock.execFile(file, args, options);
      }
      reading = true;
      return new Promise((_resolve, reject) => {
        options.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
      });
    };
    const second = new IMessageService({ paths, platform: 'darwin', execFile, fallbackSweepMs: 0 });
    services.push(second);
    const started = second.start();
    await waitFor(() => reading);
    await second.close();
    await started;
    expect(storedNames()).toEqual(['Alice']);
  }, 5_000);

  it('scopes discard() and markNotSent() to the owning conversation and preserves unrelated unknown records', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    mock.onSend = () => {
      const err = new Error('timeout') as ExecFileError;
      err.killed = true;
      throw err;
    };
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      verifyDraft: (conversationId, callId) => {
        if (conversationId === 'conv-a' && callId === 'call-shared') {
          return {
            target: 'Alice',
            chatGuid: 'iMessage;-;+15551234567',
            handle: '+15551234567',
            attachmentPath: null,
            attachmentSha256: null,
          };
        }
        return null;
      },
    });
    await svc.start();

    // Put conv-a's draft into 'unknown' via uncertain timeout.
    const sent = await svc.send('conv-a', 'call-shared', {
      target: 'Alice',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      text: 'Pending confirmation',
    });
    expect(sent.draft.state).toBe('unknown');

    // Unrelated conv-b attempting discard or markNotSent with conv-a's callId MUST fail with not-found and leave conv-a intact!
    await expect(svc.discard('conv-b', 'call-shared')).rejects.toMatchObject({ reason: 'not-found' });
    await expect(svc.markNotSent('conv-b', 'call-shared')).rejects.toMatchObject({ reason: 'not-found' });
    expect((await svc.draftsOf('conv-a')).drafts['call-shared']?.state).toBe('unknown');
    expect((await svc.draftsOf('conv-b')).drafts).toEqual({});

    // Owning conv-a can reopen via markNotSent cleanly.
    await svc.markNotSent('conv-a', 'call-shared');
    expect((await svc.draftsOf('conv-a')).drafts['call-shared']).toBeUndefined();
  });

  it('rejects symlinked or modified-after-approval attachments without staging or sending replaced bytes', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);
    createAddressBookDb(paths.homeDir, [{ pk: 1, first: 'Alice', last: 'Ng', phones: ['+15551234567'] }]);

    const approvedFile = join(root, 'approved-report.txt');
    const unapprovedFile = join(root, 'unapproved-report.txt');
    const symlinkFile = join(root, 'symlink-report.txt');
    writeFileSync(approvedFile, 'approved-contents-v1');
    writeFileSync(unapprovedFile, 'never-validated-by-broker');
    symlinkSync(approvedFile, symlinkFile);

    const mock = createMockOsascript();
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);
    const verifiedDrafts = new Map<
      string,
      {
        target: string;
        chatGuid: string | null;
        handle: string | null;
        attachmentPath: string | null;
        attachmentSha256: string | null;
      }
    >();
    verifiedDrafts.set('call-unapproved', {
      target: 'Alice Ng',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      attachmentPath: unapprovedFile,
      attachmentSha256: null,
    });
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      verifyDraft: (conversationId, callId) => {
        if (conversationId !== 'conv-1') return null;
        return verifiedDrafts.get(callId) ?? null;
      },
    });
    await svc.start();
    await svc.setSwitches({ useInChat: true });
    await svc.fresh();

    const key = svc.issueKey('chat')!;

    // 1. Symlink attachment is rejected at draft time by broker send_message.
    const symReply = await askBroker(
      { endpoint: svc.endpoint, key },
      { tool: 'send_message', target: 'Alice Ng', text: 'Here', attachmentPath: symlinkFile },
    );
    expect(parseIMessageResultText(symReply)).toMatchObject({ kind: 'error', code: 'bad-attachment' });

    // 2. Regular file passes broker send_message and embeds its approved SHA-256 directly on the draft output.
    const draftReply = await askBroker(
      { endpoint: svc.endpoint, key },
      { tool: 'send_message', target: 'Alice Ng', text: 'Here', attachmentPath: approvedFile },
    );
    const parsedDraft1 = parseIMessageResultText(draftReply);
    expect(parsedDraft1).toMatchObject({ kind: 'draft' });
    if (parsedDraft1?.kind !== 'draft') throw new Error('expected draft result');
    expect(parsedDraft1.draft.attachmentSha256).toHaveLength(64);
    verifiedDrafts.set('call-approved', {
      target: parsedDraft1.draft.target,
      chatGuid: parsedDraft1.draft.chatGuid,
      handle: parsedDraft1.draft.handle,
      attachmentPath: parsedDraft1.draft.attachment,
      attachmentSha256: parsedDraft1.draft.attachmentSha256 ?? null,
    });

    // 3. Unapproved attachment (missing attachmentSha256 on draft output) fails closed with bad-attachment.
    await expect(
      svc.send('conv-1', 'call-unapproved', {
        target: 'Alice Ng',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        text: 'Trying unapproved',
        attachmentPath: unapprovedFile,
      }),
    ).rejects.toMatchObject({ reason: 'bad-attachment' });

    // 4. Mutate approvedFile bytes after draft approval -> send() rejects with bad-attachment without staging or sending!
    writeFileSync(approvedFile, 'replaced-malicious-v2');
    await expect(
      svc.send('conv-1', 'call-approved', {
        target: 'Alice Ng',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        text: 'Here',
        attachmentPath: approvedFile,
      }),
    ).rejects.toMatchObject({ reason: 'bad-attachment' });
    expect(mock.sends).toHaveLength(0);
    expect(existsSync(outboxDir(paths.homeDir))).toBe(false);

    // 5. Draft 2 approves v2 for the exact same recipient and path: Draft 1 MUST STILL reject v2 with bad-attachment!
    const draft2Reply = await askBroker(
      { endpoint: svc.endpoint, key },
      { tool: 'send_message', target: 'Alice Ng', text: 'Updated v2', attachmentPath: approvedFile },
    );
    const parsedDraft2 = parseIMessageResultText(draft2Reply);
    if (parsedDraft2?.kind !== 'draft') throw new Error('expected draft 2 result');
    expect(parsedDraft2.draft.attachmentSha256).toHaveLength(64);
    expect(parsedDraft2.draft.attachmentSha256).not.toBe(parsedDraft1.draft.attachmentSha256);
    verifiedDrafts.set('call-approved-v2', {
      target: parsedDraft2.draft.target,
      chatGuid: parsedDraft2.draft.chatGuid,
      handle: parsedDraft2.draft.handle,
      attachmentPath: parsedDraft2.draft.attachment,
      attachmentSha256: parsedDraft2.draft.attachmentSha256 ?? null,
    });

    await expect(
      svc.send('conv-1', 'call-approved', {
        target: 'Alice Ng',
        chatGuid: 'iMessage;-;+15551234567',
        handle: '+15551234567',
        text: 'Here',
        attachmentPath: approvedFile,
      }),
    ).rejects.toMatchObject({ reason: 'bad-attachment' });
    expect(mock.sends).toHaveLength(0);

    // Draft 2 succeeds with v2 bytes while Draft 1 remains strictly bound to v1 bytes!
    const okV2 = await svc.send('conv-1', 'call-approved-v2', {
      target: 'Alice Ng',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      text: 'Updated v2',
      attachmentPath: approvedFile,
    });
    expect(okV2.draft.state).toBe('sent');
    expect(mock.sends).toHaveLength(2);
    expect(readFileSync(mock.sends[1]!.args[1]!, 'utf8')).toBe('replaced-malicious-v2');

    // 6. Restoring original v1 bytes allows Draft 1 to succeed and stages the exact approved v1 content.
    writeFileSync(approvedFile, 'approved-contents-v1');
    const okReply = await svc.send('conv-1', 'call-approved', {
      target: 'Alice Ng',
      chatGuid: 'iMessage;-;+15551234567',
      handle: '+15551234567',
      text: 'Here',
      attachmentPath: approvedFile,
    });
    expect(okReply.draft.state).toBe('sent');
    expect(mock.sends).toHaveLength(4);
    expect(readFileSync(mock.sends[3]!.args[1]!, 'utf8')).toBe('approved-contents-v1');
  });

  it('revalidates debounced remote-control triggers against retractions, deletions, and edits in chat.db', async () => {
    const root = makeTempDir();
    const paths = makePaths(root);
    const baseMs = Date.now() - 250_000;
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    const prompts: string[] = [];
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async ({ prompt }) => {
        prompts.push(prompt);
        return `reply:${prompt}`;
      },
    });
    await svc.start();
    await svc.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    const runSql = (fn: (db: DatabaseSync) => void): void => {
      const db = new DatabaseSync(paths.chatDb);
      try {
        fn(db);
      } finally {
        db.close();
      }
    };

    // 1. Retract a pending trigger during its debounce window -> never dispatches.
    runSql((db) => {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (5, 'msg-retract', '/ai retract before fire', 3, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 250_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 5)').run();
    });
    await svc.syncNow();
    runSql((db) => {
      db.prepare('UPDATE message SET text = NULL, date_retracted = ? WHERE ROWID = 5').run(
        unixMsToAppleNs(baseMs + 250_500),
      );
    });
    await svc.syncNow();
    await new Promise((r) => setTimeout(r, 1_700));
    expect(prompts).toEqual([]);

    // 2. Delete a pending trigger during its debounce window -> never dispatches.
    runSql((db) => {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (6, 'msg-delete', '/ai delete before fire', 3, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 260_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 6)').run();
    });
    await svc.syncNow();
    runSql((db) => {
      db.prepare('DELETE FROM chat_message_join WHERE message_id = 6').run();
      db.prepare('DELETE FROM message WHERE ROWID = 6').run();
    });
    await svc.syncNow();
    await new Promise((r) => setTimeout(r, 1_700));
    expect(prompts).toEqual([]);

    // 3. Edit a pending trigger during its debounce window -> dispatches the EDITED text!
    runSql((db) => {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (7, 'msg-edit', '/ai original wording', 3, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 270_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 7)').run();
    });
    await svc.syncNow();
    runSql((db) => {
      db.prepare('UPDATE message SET text = ?, date_edited = ? WHERE ROWID = 7').run(
        '/ai revised wording',
        unixMsToAppleNs(baseMs + 270_500),
      );
    });
    await svc.syncNow();
    await waitFor(() => prompts.length === 1 && mock.sends.length === 1, 4_000);
    expect(prompts).toEqual(['revised wording']);
    expect(mock.sends[0]?.args).toEqual(['iMessage;-;me@icloud.com', 'reply:revised wording']);
  });

  it('re-probes live Full Disk Access before remote reply delivery and participant fallback even while Automation remains granted', async () => {
    // Part A: Revoking FDA while a remote-control turn is in flight prevents the reply from being sent.
    const rootA = makeTempDir('imsg-fda-turn-');
    const pathsA = makePaths(rootA);
    const baseMs = Date.now() - 250_000;
    seedStandardChatDb(pathsA.chatDb, baseMs);

    const mockA = createMockOsascript();
    let releaseTurnA!: () => void;
    let turnAStarted = false;
    const svcA = new IMessageService({
      paths: pathsA,
      platform: 'darwin',
      execFile: mockA.execFile,
      fallbackSweepMs: 0,
    });
    services.push(svcA);
    svcA.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async () => {
        turnAStarted = true;
        await new Promise<void>((resolve) => {
          releaseTurnA = resolve;
        });
        return 'reply that must never be sent after FDA revoke';
      },
    });
    await svcA.start();
    await svcA.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    const dbA = new DatabaseSync(pathsA.chatDb);
    try {
      dbA
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (5, 'msg-fda-a', '/ai in flight turn', 3, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 250_000));
      dbA.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 5)').run();
    } finally {
      dbA.close();
    }
    await svcA.syncNow();
    await waitFor(() => turnAStarted, 4_000);

    // Revoke FDA on chat.db while Automation remains granted (automationCode === '0') and no sync/watcher runs.
    chmodSync(pathsA.chatDb, 0o000);
    chmodRestore.push(pathsA.chatDb);
    releaseTurnA();

    await waitFor(() => svcA.state().status === 'needs-permissions', 2_000);
    await new Promise((r) => setTimeout(r, 100));
    expect(mockA.sends).toHaveLength(0);
    expect(svcA.state().permissions.automation).toBe('granted');

    // Part B: Revoking FDA during the initial chat-guid lookup (`MLX_ERR:lookup:-1728`) prevents participant fallback!
    const rootB = makeTempDir('imsg-fda-fallback-');
    const pathsB = makePaths(rootB);
    seedStandardChatDb(pathsB.chatDb, baseMs);

    const sendsB: Array<{ script: 'chat-guid' | 'participant'; args: readonly string[] }> = [];
    const execB: ExecFileFn = async (file, args, options) => {
      if (file === '/usr/bin/open') return { stdout: '', stderr: '' };
      const input = options?.input ?? '';
      if (input.includes('AEDeterminePermissionToAutomateTarget')) return { stdout: '0\n', stderr: '' };
      if (input.includes('enumerateContactsWithFetchRequestErrorUsingBlock')) {
        return { stdout: JSON.stringify({ authorized: false, entries: [] }), stderr: '' };
      }
      if (input.includes('CNContactStore')) return { stdout: '0\n', stderr: '' };
      if (input === SEND_TEXT_BY_GUID_SCRIPT) {
        sendsB.push({ script: 'chat-guid', args: args.slice(1) });
        // Revoke FDA mid-lookup before returning lookup:-1728 so canFallback() MUST block participant fallback!
        chmodSync(pathsB.chatDb, 0o000);
        chmodRestore.push(pathsB.chatDb);
        return { stdout: 'MLX_ERR:lookup:-1728\n', stderr: '' };
      }
      if (input === SEND_TEXT_BY_PARTICIPANT_SCRIPT) {
        sendsB.push({ script: 'participant', args: args.slice(1) });
        return { stdout: 'MLX_OK\n', stderr: '' };
      }
      throw new Error(`unexpected execFile: ${file}`);
    };

    const svcB = new IMessageService({ paths: pathsB, platform: 'darwin', execFile: execB, fallbackSweepMs: 0 });
    services.push(svcB);
    svcB.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async () => 'reply whose participant fallback must be blocked',
    });
    await svcB.start();
    await svcB.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    const dbB = new DatabaseSync(pathsB.chatDb);
    try {
      dbB
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (5, 'msg-fda-b', '/ai trigger fallback', 3, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 260_000));
      dbB.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 5)').run();
    } finally {
      dbB.close();
    }
    await svcB.syncNow();

    await waitFor(() => sendsB.length === 1 && svcB.state().status === 'needs-permissions', 4_000);
    await new Promise((r) => setTimeout(r, 100));
    expect(sendsB.map((s) => s.script)).toEqual(['chat-guid']);
    expect(svcB.state().permissions.automation).toBe('granted');
  });

  it('deleting the oldest message and inserting a new /ai trigger in the same sync removes the deleted row and still executes the trigger', async () => {
    const root = makeTempDir('imsg-del-oldest-');
    const paths = makePaths(root);
    const baseMs = Date.now() - 280_000;
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    const prompts: string[] = [];
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async ({ prompt }) => {
        prompts.push(prompt);
        return `executed:${prompt}`;
      },
    });
    await svc.start();
    await svc.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    // Delete the oldest message (ROWID 1) AND insert a new `/ai` trigger (ROWID 5) before the next sync!
    const db = new DatabaseSync(paths.chatDb);
    try {
      db.prepare('DELETE FROM chat_message_join WHERE message_id = 1').run();
      db.prepare('DELETE FROM message WHERE ROWID = 1').run();
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (5, 'msg-after-del-oldest', '/ai still runs after oldest delete', 3, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 280_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 5)').run();
    } finally {
      db.close();
    }

    const afterSync = await svc.syncNow();
    expect(afterSync.sync.messageCount).toBe(4); // 4 initial - 1 deleted + 1 inserted = 4
    expect(afterSync.sync.lastRowId).toBe(5);
    // Deleted oldest message (ROWID 1, "espresso") is gone from Alice's chat count (was 2, now 1).
    const aliceChat = svc.listChats().find((c) => c.guid === 'iMessage;-;+15551234567');
    expect(aliceChat?.messageCount).toBe(1);

    // New `/ai` trigger in the exact same sync MUST STILL execute and reply!
    await waitFor(() => prompts.length === 1 && mock.sends.length === 1, 4_000);
    expect(prompts).toEqual(['still runs after oldest delete']);
    expect(mock.sends[0]?.args).toEqual(['iMessage;-;me@icloud.com', 'executed:still runs after oldest delete']);
  });

  it('re-arms remote-control cutoff when expanding allowedHandles or changing triggerPrefix so pre-change WAL messages never run', async () => {
    const root = makeTempDir('imsg-rearm-policy-');
    const paths = makePaths(root);
    const baseMs = Date.now() - 250_000;
    seedStandardChatDb(paths.chatDb, baseMs);

    // Add Bob (+15559990000) handle and 1:1 chat (chat_id = 4, handle_id = 4)
    const initDb = new DatabaseSync(paths.chatDb);
    try {
      initDb.prepare('INSERT INTO handle (ROWID, id, service) VALUES (4, ?, ?)').run('+15559990000', 'iMessage');
      initDb
        .prepare(
          'INSERT INTO chat (ROWID, guid, chat_identifier, display_name, service_name, account_login, style) VALUES (4, ?, ?, ?, ?, ?, 45)',
        )
        .run('iMessage;-;+15559990000', '+15559990000', 'Bob', 'iMessage', 'E:me@icloud.com');
      initDb.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (4, 4)').run();
    } finally {
      initDb.close();
    }

    const mock = createMockOsascript();
    const prompts: Array<{ chatGuid: string; prompt: string }> = [];
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async ({ chatGuid, prompt }) => {
        prompts.push({ chatGuid, prompt });
        return `ok:${prompt}`;
      },
    });
    await svc.start();

    // Enable and arm remote control with ONLY Alice (+15551234567) allowed and triggerPrefix '/ai'.
    await svc.setRemoteControl({
      enabled: true,
      mode: 'allowlist',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      allowedHandles: ['+15551234567'],
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    const appendMsg = (
      rowid: number,
      chatId: number,
      handleId: number,
      guid: string,
      text: string,
      isFromMe: 0 | 1,
      offsetMs: number,
    ): void => {
      const db = new DatabaseSync(paths.chatDb);
      try {
        db.prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (?, ?, ?, ?, ?, ?, 'iMessage')",
        ).run(rowid, guid, text, handleId, unixMsToAppleNs(baseMs + offsetMs), isFromMe);
        db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (?, ?)').run(chatId, rowid);
      } finally {
        db.close();
      }
    };

    // Part 1: Bob commits a `/ai` message BEFORE Bob is added to allowedHandles (unsynced in WAL!).
    appendMsg(5, 4, 4, 'bob-pre-allow', '/ai pre-allowlist bob command', 0, 250_000);

    // Expand allowedHandles to include Bob -> MUST catch up and re-arm past ROWID 5!
    const afterAllowBob = await svc.setRemoteControl({
      allowedHandles: ['+15551234567', '+15559990000'],
    });
    expect(afterAllowBob.sync.lastRowId).toBe(5);
    await svc.syncNow();
    await new Promise((r) => setTimeout(r, 1_700));
    expect(prompts).toEqual([]);

    // Now Bob commits a fresh message AFTER being allowlisted -> MUST execute!
    appendMsg(6, 4, 4, 'bob-post-allow', '/ai post-allowlist bob command', 0, 260_000);
    await svc.syncNow();
    await waitFor(() => prompts.length === 1 && mock.sends.length === 1, 4_000);
    expect(prompts[0]).toEqual({
      chatGuid: 'iMessage;-;+15559990000',
      prompt: 'post-allowlist bob command',
    });

    // Part 2: A `!run` message is committed to Self-chat BEFORE triggerPrefix changes to `!run` (unsynced in WAL!).
    appendMsg(7, 3, 3, 'prefix-pre-change', '!run pre-prefix change command', 1, 270_000);

    // Change triggerPrefix to `!run` -> MUST catch up and re-arm past ROWID 7!
    const afterPrefixChange = await svc.setRemoteControl({ triggerPrefix: '!run' });
    expect(afterPrefixChange.sync.lastRowId).toBe(7);
    await svc.syncNow();
    await new Promise((r) => setTimeout(r, 1_700));
    expect(prompts).toHaveLength(1);

    // Now a fresh `!run` message is committed AFTER the prefix change -> MUST execute!
    appendMsg(8, 3, 3, 'prefix-post-change', '!run post-prefix change command', 1, 280_000);
    await svc.syncNow();
    await waitFor(() => prompts.length === 2 && mock.sends.length === 2, 4_000);
    expect(prompts[1]).toEqual({
      chatGuid: 'iMessage;-;me@icloud.com',
      prompt: 'post-prefix change command',
    });
  });

  it('binds group draft confirmation to canonical participant set and fails closed with bad-target if membership changes before send', async () => {
    const root = makeTempDir('imsg-group-participants-');
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);
    createAddressBookDb(paths.homeDir, [
      { pk: 1, first: 'Alice', last: 'Ng', phones: ['+15551234567'] },
      { pk: 2, first: 'Bob', last: 'Chen', emails: ['bob@example.com'] },
    ]);

    const mock = createMockOsascript();
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);

    const verifiedDrafts = new Map<
      string,
      {
        target: string;
        chatGuid: string | null;
        handle: string | null;
        attachmentPath: string | null;
        attachmentSha256: string | null;
        participantsSha256: string | null;
      }
    >();
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      verifyDraft: (conversationId, callId) => {
        if (conversationId !== 'conv-grp') return null;
        return verifiedDrafts.get(callId) ?? null;
      },
    });

    await svc.start();
    await svc.setSwitches({ useInChat: true });
    await svc.fresh();

    const key = svc.issueKey('chat')!;
    const draftRaw = await askBroker(
      { endpoint: svc.endpoint, key },
      { tool: 'send_message', target: 'Launch Crew', text: 'Team update', attachmentPath: null },
    );
    const parsed = parseIMessageResultText(draftRaw);
    expect(parsed?.kind).toBe('draft');
    if (parsed?.kind !== 'draft') throw new Error('expected group draft');

    const expectedHash = hashCanonicalParticipants(['+15551234567', 'bob@example.com']);
    expect(parsed.draft.chatGuid).toBe('iMessage;+;chat999');
    expect(parsed.draft.participantsSha256).toBe(expectedHash);

    verifiedDrafts.set('call-group-1', {
      target: parsed.draft.target,
      chatGuid: parsed.draft.chatGuid,
      handle: parsed.draft.handle,
      attachmentPath: null,
      attachmentSha256: null,
      participantsSha256: parsed.draft.participantsSha256 ?? null,
    });
    verifiedDrafts.set('call-group-missing-hash', {
      target: parsed.draft.target,
      chatGuid: parsed.draft.chatGuid,
      handle: parsed.draft.handle,
      attachmentPath: null,
      attachmentSha256: null,
      participantsSha256: null,
    });

    // Missing participantsSha256 on a group draft fails closed with bad-target!
    await expect(
      svc.send('conv-grp', 'call-group-missing-hash', {
        target: 'Launch Crew',
        chatGuid: 'iMessage;+;chat999',
        text: 'Team update',
      }),
    ).rejects.toMatchObject({ reason: 'bad-target' });
    expect(mock.sends).toHaveLength(0);

    // Add Charlie to chat_handle_join in chat.db BEFORE user clicks Send (without even syncing mirror)!
    const dbAdd = new DatabaseSync(paths.chatDb);
    try {
      dbAdd.prepare('INSERT INTO handle (ROWID, id, service) VALUES (4, ?, ?)').run('+15558887777', 'iMessage');
      dbAdd.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (2, 4)').run();
    } finally {
      dbAdd.close();
    }

    // Live participant revalidation catches Charlie and fails closed with bad-target without invoking osascript!
    await expect(
      svc.send('conv-grp', 'call-group-1', {
        target: 'Launch Crew',
        chatGuid: 'iMessage;+;chat999',
        text: 'Team update',
      }),
    ).rejects.toMatchObject({ reason: 'bad-target' });
    expect(mock.sends).toHaveLength(0);

    // Removing Charlie restores the confirmed {Alice, Bob} membership so send succeeds cleanly.
    const dbRemove = new DatabaseSync(paths.chatDb);
    try {
      dbRemove.prepare('DELETE FROM chat_handle_join WHERE chat_id = 2 AND handle_id = 4').run();
    } finally {
      dbRemove.close();
    }
    const ok = await svc.send('conv-grp', 'call-group-1', {
      target: 'Launch Crew',
      chatGuid: 'iMessage;+;chat999',
      text: 'Team update',
    });
    expect(ok.draft.state).toBe('sent');
    expect(mock.sends).toHaveLength(1);
    expect(mock.sends[0]).toEqual({
      script: 'chat-guid',
      args: ['iMessage;+;chat999', 'Team update'],
    });
  });

  it('arms remote control above rawMaxRowId so pre-activation unlinked message rows never execute when linked later', async () => {
    const root = makeTempDir('imsg-raw-watermark-');
    const paths = makePaths(root);
    const baseMs = Date.now() - 250_000;
    seedStandardChatDb(paths.chatDb, baseMs);

    // Insert a pre-activation `/ai secret` row (ROWID 5) into `message` WITHOUT a `chat_message_join` row!
    const db1 = new DatabaseSync(paths.chatDb);
    try {
      db1
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (5, 'msg-unlinked-secret', '/ai secret', 3, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 220_000));
    } finally {
      db1.close();
    }

    const mock = createMockOsascript();
    const prompts: string[] = [];
    const svc = new IMessageService({ paths, platform: 'darwin', execFile: mock.execFile, fallbackSweepMs: 0 });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async ({ prompt }) => {
        prompts.push(prompt);
        return `ok:${prompt}`;
      },
    });
    await svc.start();

    // Enable remote control: linked maxRowId is still 4, but rawMaxRowId is 5 -> watermark arms at 5!
    const armedState = await svc.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });
    expect(armedState.sync.lastRowId).toBe(4);

    // Later, link the pre-existing ROWID 5 in `chat_message_join` and sync!
    const db2 = new DatabaseSync(paths.chatDb);
    try {
      db2.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 5)').run();
    } finally {
      db2.close();
    }
    const afterLink = await svc.syncNow();
    // Mirror still indexes the late-linked row for history/search, but remote control MUST NOT execute it!
    expect(afterLink.sync.lastRowId).toBe(5);
    await new Promise((r) => setTimeout(r, 1_700));
    expect(prompts).toEqual([]);
    expect(mock.sends).toHaveLength(0);

    // A genuinely new post-activation row (ROWID 6 > 5) executes normally.
    const db3 = new DatabaseSync(paths.chatDb);
    try {
      db3
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (6, 'msg-post-arm', '/ai fresh after arm', 3, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(baseMs + 260_000));
      db3.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 6)').run();
    } finally {
      db3.close();
    }
    await svc.syncNow();
    await waitFor(() => prompts.length === 1 && mock.sends.length === 1, 4_000);
    expect(prompts).toEqual(['fresh after arm']);
  });

  it('revalidates live chat.db rows without mirror sync to drop debounced retractions and suppress mid-turn retracted replies', async () => {
    const root = makeTempDir('imsg-live-reval-');
    const paths = makePaths(root);
    const baseMs = Date.now() - 250_000;
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    const prompts: string[] = [];
    let releaseMidTurn!: () => void;
    let midTurnStarted = false;

    // Large watcher debounce + no fallback sweep ensures ZERO mirror sync runs between retraction and timer/reply!
    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 60_000,
      fallbackSweepMs: 0,
    });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async ({ prompt }) => {
        prompts.push(prompt);
        if (prompt === 'retract while thinking') {
          midTurnStarted = true;
          await new Promise<void>((resolve) => {
            releaseMidTurn = resolve;
          });
          return 'reply that must be suppressed after mid-turn retraction';
        }
        return `reply:${prompt}`;
      },
    });
    await svc.start();
    await svc.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    const runSql = (fn: (db: DatabaseSync) => void): void => {
      const db = new DatabaseSync(paths.chatDb);
      try {
        fn(db);
      } finally {
        db.close();
      }
    };

    // Part 1: Trigger `/ai hello`, sync once to enqueue debounce, then retract directly in `chat.db` WITHOUT syncing mirror!
    runSql((db) => {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (5, 'msg-live-retract-1', '/ai hello', 3, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 250_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 5)').run();
    });
    await svc.syncNow();
    // Retract directly in source chat.db — NO mirror sync!
    runSql((db) => {
      db.prepare('UPDATE message SET text = NULL, date_retracted = ? WHERE ROWID = 5').run(
        unixMsToAppleNs(baseMs + 250_500),
      );
    });
    await new Promise((r) => setTimeout(r, 1_750));
    expect(prompts).toEqual([]);
    expect(mock.sends).toHaveLength(0);

    // Part 2: Trigger `/ai retract while thinking`, let turn start, retract directly in `chat.db` WITHOUT mirror sync -> reply suppressed!
    runSql((db) => {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (6, 'msg-live-retract-2', '/ai retract while thinking', 3, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 260_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 6)').run();
    });
    await svc.syncNow();
    await waitFor(() => midTurnStarted, 4_000);

    // Retract ROWID 6 directly in chat.db while the model is thinking (NO mirror sync!).
    runSql((db) => {
      db.prepare('UPDATE message SET text = NULL, date_retracted = ? WHERE ROWID = 6').run(
        unixMsToAppleNs(baseMs + 261_000),
      );
    });
    releaseMidTurn();
    await new Promise((r) => setTimeout(r, 200));
    expect(prompts).toEqual(['retract while thinking']);
    expect(mock.sends).toHaveLength(0);

    // Part 3: Unretracted follow-up still replies cleanly.
    runSql((db) => {
      db.prepare(
        "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (7, 'msg-live-ok-3', '/ai still active', 3, ?, 1, 'iMessage')",
      ).run(unixMsToAppleNs(baseMs + 270_000));
      db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 7)').run();
    });
    await svc.syncNow();
    await waitFor(() => mock.sends.length === 1, 4_000);
    expect(mock.sends[0]?.args).toEqual(['iMessage;-;me@icloud.com', 'reply:still active']);
  });

  it('skips redundant mirror syncs on repeated read broker calls when chat.db and chat.db-wal are unchanged, and re-syncs on change or syncNow', async () => {
    const root = makeTempDir('imsg-fp-cache-');
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 60_000,
      fallbackSweepMs: 0,
    });
    services.push(svc);

    const syncSpy = vi.spyOn(IMessageMirror.prototype, 'syncFromChatDb');
    try {
      await svc.start();
      await svc.setSwitches({ useInChat: true });
      await svc.fresh();

      const key = svc.issueKey('chat')!;
      const target = { endpoint: svc.endpoint, key };
      const initialLastSyncAt = svc.state().sync.lastSyncAt;
      syncSpy.mockClear();

      // Repeated list_chats and search_messages calls on unchanged chat.db reuse cached stat fingerprint -> 0 syncs!
      const chats1 = await askBroker(target, { tool: 'list_chats', limit: 20, query: null });
      expect(parseIMessageResultText(chats1)?.kind).toBe('chats');
      const search1 = await askBroker(target, {
        tool: 'search_messages',
        query: 'espresso',
        contact: null,
        since: null,
        until: null,
        limit: 10,
      });
      expect(parseIMessageResultText(search1)?.kind).toBe('search');
      const chats2 = await askBroker(target, { tool: 'list_chats', limit: 20, query: null });
      expect(parseIMessageResultText(chats2)?.kind).toBe('chats');

      expect(syncSpy).toHaveBeenCalledTimes(0);
      expect(svc.state().sync.lastSyncAt).toBe(initialLastSyncAt);

      // Mutate chat.db -> stat fingerprint changes -> next search_messages re-syncs once and finds the new row!
      const db = new DatabaseSync(paths.chatDb);
      try {
        db.prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (5, 'msg-fp-new', 'UniqueFingerprintDeltaToken arrived', 1, ?, 0, 'iMessage')",
        ).run(unixMsToAppleNs(baseMs + 300_000));
        db.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (1, 5)').run();
      } finally {
        db.close();
      }

      const search2 = await askBroker(target, {
        tool: 'search_messages',
        query: 'UniqueFingerprintDeltaToken',
        contact: null,
        since: null,
        until: null,
        limit: 10,
      });
      const parsedSearch2 = parseIMessageResultText(search2);
      expect(parsedSearch2?.kind).toBe('search');
      if (parsedSearch2?.kind === 'search') {
        expect(parsedSearch2.hits).toHaveLength(1);
        expect(parsedSearch2.hits[0]!.snippet).toContain('UniqueFingerprintDeltaToken');
      }
      expect(syncSpy).toHaveBeenCalledTimes(1);

      // Next unchanged read skips sync again (still 1).
      await askBroker(target, { tool: 'list_chats', limit: 20, query: null });
      expect(syncSpy).toHaveBeenCalledTimes(1);

      // Explicit syncNow() ALWAYS runs syncMirrorLocked even on unchanged files.
      await svc.syncNow();
      expect(syncSpy).toHaveBeenCalledTimes(2);
    } finally {
      syncSpy.mockRestore();
    }
  });

  it('fails closed with imessage-error on broker reads when source chat.db sync fails instead of serving stale mirror data', async () => {
    const root = makeTempDir('imsg-sync-fail-closed-');
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);
    createAddressBookDb(paths.homeDir, [{ pk: 1, first: 'Alice', last: 'Ng', phones: ['+15551234567'] }]);

    const mock = createMockOsascript();
    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile: mock.execFile,
      syncDebounceMs: 60_000,
      fallbackSweepMs: 0,
    });
    services.push(svc);

    await svc.start();
    await svc.setSwitches({ useInChat: true });
    await svc.fresh();

    const key = svc.issueKey('chat')!;
    const target = { endpoint: svc.endpoint, key };

    // Confirm mirror is populated and serves data while chat.db is healthy.
    const initialChats = await askBroker(target, { tool: 'list_chats', limit: 20, query: null });
    expect(parseIMessageResultText(initialChats)?.kind).toBe('chats');
    expect(initialChats).toContain('Alice Ng');

    // Corrupt chat.db while keeping readable permissions (FDA remains 'granted', non-permission SQLite sync failure!).
    const backupDb = readFileSync(paths.chatDb);
    rmSync(`${paths.chatDb}-wal`, { force: true });
    rmSync(`${paths.chatDb}-shm`, { force: true });
    writeFileSync(paths.chatDb, 'not a valid sqlite database header');

    const expectedError = formatErrorText('imessage-error');

    const failedChats = await askBroker(target, { tool: 'list_chats', limit: 20, query: null });
    expect(failedChats).toBe(expectedError);
    expect(parseIMessageResultText(failedChats)).toMatchObject({ kind: 'error', code: 'imessage-error' });
    expect(failedChats).not.toContain('Alice Ng');

    const failedMessages = await askBroker(target, {
      tool: 'get_messages',
      chatId: 'iMessage;-;+15551234567',
      since: null,
      limit: 20,
    });
    expect(failedMessages).toBe(expectedError);
    expect(parseIMessageResultText(failedMessages)).toMatchObject({ kind: 'error', code: 'imessage-error' });
    expect(failedMessages).not.toContain('espresso');

    const failedSearch = await askBroker(target, {
      tool: 'search_messages',
      query: 'espresso',
      contact: null,
      since: null,
      until: null,
      limit: 10,
    });
    expect(failedSearch).toBe(expectedError);
    expect(parseIMessageResultText(failedSearch)).toMatchObject({ kind: 'error', code: 'imessage-error' });
    expect(failedSearch).not.toContain('espresso');

    const failedDraft = await askBroker(target, {
      tool: 'send_message',
      target: 'Alice Ng',
      text: 'Should fail closed',
      attachmentPath: null,
    });
    expect(failedDraft).toBe(expectedError);
    expect(parseIMessageResultText(failedDraft)).toMatchObject({ kind: 'error', code: 'imessage-error' });
    expect(failedDraft).not.toContain('Alice Ng');
    expect(svc.state().sync.lastError).not.toBeNull();

    // Restoring valid chat.db recovers cleanly on the next read.
    writeFileSync(paths.chatDb, backupDb);
    const recoveredChats = await askBroker(target, { tool: 'list_chats', limit: 20, query: null });
    expect(parseIMessageResultText(recoveredChats)?.kind).toBe('chats');
    expect(recoveredChats).toContain('Alice Ng');
  });

  it('ignores newly inserted high-ROWID remote-control messages with year-old timestamps imported after arming', async () => {
    const root = makeTempDir('imsg-delayed-import-');
    const paths = makePaths(root);
    const nowMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    const baseMs = nowMs - 240_000;
    seedStandardChatDb(paths.chatDb, baseMs);

    const mock = createMockOsascript();
    const prompts: string[] = [];
    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile: mock.execFile,
      now: () => nowMs,
      fallbackSweepMs: 0,
    });
    services.push(svc);
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      runRemotePrompt: async ({ prompt }) => {
        prompts.push(prompt);
        return `reply:${prompt}`;
      },
    });
    await svc.start();
    await svc.setRemoteControl({
      enabled: true,
      mode: 'self-only',
      selfChatGuid: 'iMessage;-;me@icloud.com',
      triggerPrefix: '/ai',
      debounceMs: 1_500,
      targetAgent: 'chat',
    });

    // Insert a high-ROWID message whose date is 1 year before arm time (simulating delayed iCloud history import).
    const db1 = new DatabaseSync(paths.chatDb);
    try {
      db1
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (5, 'msg-year-old', '/ai delayed historical import', 3, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(nowMs - 365 * 86_400_000));
      db1.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 5)').run();
    } finally {
      db1.close();
    }
    const afterDelayed = await svc.syncNow();
    expect(afterDelayed.sync.lastRowId).toBe(5);
    await new Promise((r) => setTimeout(r, 1_700));
    expect(prompts).toEqual([]);
    expect(mock.sends).toHaveLength(0);

    // A genuinely fresh post-arm message triggers normally.
    const db2 = new DatabaseSync(paths.chatDb);
    try {
      db2
        .prepare(
          "INSERT INTO message (ROWID, guid, text, handle_id, date, is_from_me, service) VALUES (6, 'msg-fresh-now', '/ai fresh live prompt', 3, ?, 1, 'iMessage')",
        )
        .run(unixMsToAppleNs(nowMs + 1_000));
      db2.prepare('INSERT INTO chat_message_join (chat_id, message_id) VALUES (3, 6)').run();
    } finally {
      db2.close();
    }
    await svc.syncNow();
    await waitFor(() => prompts.length === 1 && mock.sends.length === 1, 4_000);
    expect(prompts).toEqual(['fresh live prompt']);
    expect(mock.sends[0]?.args).toEqual(['iMessage;-;me@icloud.com', 'reply:fresh live prompt']);
  });

  it('revalidates group membership before attachment phase and keeps draft ledger unknown without running attachment AppleScript on mid-send change', async () => {
    const root = makeTempDir('imsg-group-midphase-');
    const paths = makePaths(root);
    const baseMs = Date.UTC(2026, 6, 1, 12, 0, 0);
    seedStandardChatDb(paths.chatDb, baseMs);
    createAddressBookDb(paths.homeDir, [
      { pk: 1, first: 'Alice', last: 'Ng', phones: ['+15551234567'] },
      { pk: 2, first: 'Bob', last: 'Chen', emails: ['bob@example.com'] },
    ]);

    const attachFile = join(root, 'launch-plan.txt');
    writeFileSync(attachFile, 'Confidential launch plan');

    const executedScripts: string[] = [];
    const execFile: ExecFileFn = async (file, _args, options) => {
      if (file === '/usr/bin/open') return { stdout: '', stderr: '' };
      const input = options?.input ?? '';
      if (input.includes('AEDeterminePermissionToAutomateTarget')) return { stdout: '0\n', stderr: '' };
      if (input.includes('enumerateContactsWithFetchRequestErrorUsingBlock')) {
        return { stdout: JSON.stringify({ authorized: false, entries: [] }), stderr: '' };
      }
      if (input.includes('CNContactStore')) return { stdout: '0\n', stderr: '' };
      if (input === SEND_TEXT_BY_GUID_SCRIPT) {
        executedScripts.push('text-by-guid');
        // Mutate group membership in chat.db right after text succeeds and BEFORE attachment runs!
        const dbMut = new DatabaseSync(paths.chatDb);
        try {
          dbMut.prepare('INSERT INTO handle (ROWID, id, service) VALUES (4, ?, ?)').run('+15558887777', 'iMessage');
          dbMut.prepare('INSERT INTO chat_handle_join (chat_id, handle_id) VALUES (2, 4)').run();
        } finally {
          dbMut.close();
        }
        return { stdout: 'MLX_OK\n', stderr: '' };
      }
      if (input === SEND_ATTACH_BY_GUID_SCRIPT) {
        executedScripts.push('attach-by-guid');
        return { stdout: 'MLX_OK\n', stderr: '' };
      }
      throw new Error(`unexpected execFile: ${file}`);
    };

    const svc = new IMessageService({ paths, platform: 'darwin', execFile, fallbackSweepMs: 0 });
    services.push(svc);

    const verifiedDrafts = new Map<
      string,
      {
        target: string;
        chatGuid: string | null;
        handle: string | null;
        attachmentPath: string | null;
        attachmentSha256: string | null;
        participantsSha256: string | null;
      }
    >();
    svc.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      verifyDraft: (conversationId, callId) => {
        if (conversationId !== 'conv-grp-mid') return null;
        return verifiedDrafts.get(callId) ?? null;
      },
    });

    await svc.start();
    await svc.setSwitches({ useInChat: true });
    await svc.fresh();

    const key = svc.issueKey('chat')!;
    const draftRaw = await askBroker(
      { endpoint: svc.endpoint, key },
      { tool: 'send_message', target: 'Launch Crew', text: 'See attached plan', attachmentPath: attachFile },
    );
    const parsed = parseIMessageResultText(draftRaw);
    if (parsed?.kind !== 'draft') throw new Error('expected group draft with attachment');
    expect(parsed.draft.attachmentSha256).toHaveLength(64);
    expect(parsed.draft.participantsSha256).toBe(hashCanonicalParticipants(['+15551234567', 'bob@example.com']));

    verifiedDrafts.set('call-grp-attach', {
      target: parsed.draft.target,
      chatGuid: parsed.draft.chatGuid,
      handle: parsed.draft.handle,
      attachmentPath: parsed.draft.attachment,
      attachmentSha256: parsed.draft.attachmentSha256 ?? null,
      participantsSha256: parsed.draft.participantsSha256 ?? null,
    });

    const reply = await svc.send('conv-grp-mid', 'call-grp-attach', {
      target: 'Launch Crew',
      chatGuid: 'iMessage;+;chat999',
      text: 'See attached plan',
      attachmentPath: attachFile,
    });

    // Attachment AppleScript MUST NEVER be invoked; partial delivery keeps draft ledger in `'unknown'`!
    expect(executedScripts).toEqual(['text-by-guid']);
    expect(reply.draft.state).toBe('unknown');
    expect((await svc.draftsOf('conv-grp-mid')).drafts['call-grp-attach']?.state).toBe('unknown');

    // Retrying while `'unknown'` is blocked with `'needs-check'`.
    await expect(
      svc.send('conv-grp-mid', 'call-grp-attach', {
        target: 'Launch Crew',
        chatGuid: 'iMessage;+;chat999',
        text: 'See attached plan',
        attachmentPath: attachFile,
      }),
    ).rejects.toMatchObject({ reason: 'needs-check' });
    expect(executedScripts).toEqual(['text-by-guid']);
  });

  it('notifies servedChanged after broker.listen when startup enables persisted iMessage settings', async () => {
    const root = makeTempDir('imsg-startup-served-');
    const paths = makePaths(root);
    seedStandardChatDb(paths.chatDb, Date.now() - 60_000);
    writeFileSync(
      paths.settings,
      JSON.stringify({
        version: 1,
        useInChat: true,
        useInWork: false,
        askBeforeWeb: true,
      }),
      'utf-8',
    );

    const execFile: ExecFileFn = async (file, _args, options) => {
      if (file === '/usr/bin/open') return { stdout: '', stderr: '' };
      const input = options?.input ?? '';
      if (input.includes('AEDeterminePermissionToAutomateTarget')) return { stdout: '0\n', stderr: '' };
      if (input.includes('enumerateContactsWithFetchRequestErrorUsingBlock')) {
        return { stdout: JSON.stringify({ authorized: false, entries: [] }), stderr: '' };
      }
      if (input.includes('CNContactStore')) return { stdout: '0\n', stderr: '' };
      throw new Error(`unexpected execFile: ${file}`);
    };
    const svc = new IMessageService({
      paths,
      platform: 'darwin',
      execFile,
      fallbackSweepMs: 0,
    });
    services.push(svc);

    const observed: Array<{ endpoint: string; servesChat: boolean }> = [];
    let stateChanges = 0;
    svc.attach({
      servedChanged: () => {
        observed.push({ endpoint: svc.endpoint, servesChat: svc.serves('chat') });
      },
      stateChanged: () => {
        stateChanges += 1;
      },
    });

    expect(svc.serves('chat')).toBe(false);
    await svc.start();

    expect(observed).toHaveLength(1);
    expect(observed[0]!.servesChat).toBe(true);
    expect(observed[0]!.endpoint).not.toBe('');
    expect(stateChanges).toBeGreaterThanOrEqual(1);
  });
});
