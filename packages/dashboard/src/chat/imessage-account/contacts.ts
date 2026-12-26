/**
 * Contact resolution directory for macOS iMessage:
 * 1. Primary: Apple `CNContactStore` via JXA (only when already authorized — never prompts).
 * 2. Fallback: Read-only SQLite inspection of `~/Library/Application Support/AddressBook/AddressBook-v22.abcddb`
 *    and `Sources/<uuid>/AddressBook-v22.abcddb` (leveraging Full Disk Access).
 *
 * Zero regular expressions.
 */

import { existsSync, readdirSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import { handleLookupKeys, normalizeHandle } from './normalize.js';
import { defaultExecFile, type ExecFileFn } from './permissions.js';

export type ContactSource = 'cncontactstore' | 'addressbook-db' | 'none';

export interface ContactEntry {
  displayName: string;
  phones: string[];
  emails: string[];
}

export interface ContactDirectory {
  resolveHandle(handle: string): string | null;
  findHandlesByName(query: string): string[];
  entries(): readonly ContactEntry[];
  count(): number;
  source(): ContactSource;
}

const CN_CONTACTS_JXA = [
  "ObjC.import('Contacts');",
  "ObjC.import('Foundation');",
  'function run() {',
  '  var status = Number($.CNContactStore.authorizationStatusForEntityType(0));',
  '  if (status !== 3) {',
  '    return JSON.stringify({ authorized: false, entries: [] });',
  '  }',
  '  var store = $.CNContactStore.alloc.init;',
  "  var keys = $(['givenName', 'familyName', 'nickname', 'organizationName', 'phoneNumbers', 'emailAddresses']);",
  '  var req = $.CNContactFetchRequest.alloc.initWithKeysToFetch(keys);',
  '  var out = [];',
  '  store.enumerateContactsWithFetchRequestErrorUsingBlock(req, null, function (contact) {',
  "    var given = ObjC.unwrap(contact.givenName) || '';",
  "    var family = ObjC.unwrap(contact.familyName) || '';",
  "    var nick = ObjC.unwrap(contact.nickname) || '';",
  "    var org = ObjC.unwrap(contact.organizationName) || '';",
  "    var full = (given + ' ' + family).trim();",
  '    var displayName = full || nick || org;',
  '    if (!displayName) return;',
  '    var phones = [];',
  '    var pArr = contact.phoneNumbers;',
  '    var pCount = pArr ? Number(pArr.count) : 0;',
  '    for (var i = 0; i < pCount; i++) {',
  '      var pv = ObjC.unwrap(pArr.objectAtIndex(i).value.stringValue);',
  '      if (pv) phones.push(String(pv));',
  '    }',
  '    var emails = [];',
  '    var eArr = contact.emailAddresses;',
  '    var eCount = eArr ? Number(eArr.count) : 0;',
  '    for (var j = 0; j < eCount; j++) {',
  '      var ev = ObjC.unwrap(eArr.objectAtIndex(j).value);',
  '      if (ev) emails.push(String(ev));',
  '    }',
  '    if (phones.length > 0 || emails.length > 0) {',
  '      out.push({ displayName: displayName, phones: phones, emails: emails });',
  '    }',
  '  });',
  '  return JSON.stringify({ authorized: true, entries: out });',
  '}',
].join('\n');

function isWordBreak(code: number): boolean {
  return (
    code === 32 ||
    code === 9 ||
    code === 10 ||
    code === 13 ||
    code === 45 || // -
    code === 46 || // .
    code === 44 || // ,
    code === 47 || // /
    code === 40 || // (
    code === 41 || // )
    code === 95 // _
  );
}

function splitLowerWords(text: string): string[] {
  const lower = text.toLowerCase();
  const words: string[] = [];
  let current = '';
  for (let i = 0; i < lower.length; i++) {
    if (isWordBreak(lower.charCodeAt(i))) {
      if (current !== '') {
        words.push(current);
        current = '';
      }
    } else {
      current += lower[i]!;
    }
  }
  if (current !== '') words.push(current);
  return words;
}

function formatContactName(
  first: string | null | undefined,
  last: string | null | undefined,
  nickname: string | null | undefined,
  organization: string | null | undefined,
): string {
  const f = (first ?? '').trim();
  const l = (last ?? '').trim();
  const combined = f !== '' && l !== '' ? `${f} ${l}` : f || l;
  if (combined !== '') return combined;
  const nick = (nickname ?? '').trim();
  if (nick !== '') return nick;
  return (organization ?? '').trim();
}

function cleanStringList(items: readonly string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of items) {
    const trimmed = raw.trim();
    if (trimmed === '' || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
  }
  return out;
}

interface IndexedEntry {
  entry: ContactEntry;
  lowerName: string;
  words: string[];
  handles: string[];
}

/** Builds an in-memory indexed `ContactDirectory` supporting forward handle lookup and reverse name search. */
export function buildContactDirectory(entries: readonly ContactEntry[], source: ContactSource): ContactDirectory {
  const exactMap = new Map<string, string>();
  const last10Map = new Map<string, string>();
  const normalizedEntries: ContactEntry[] = [];
  const indexed: IndexedEntry[] = [];

  for (const raw of entries) {
    const displayName = raw.displayName.trim();
    if (displayName === '') continue;
    const phones = cleanStringList(raw.phones);
    const emails = cleanStringList(raw.emails);
    const entry: ContactEntry = { displayName, phones, emails };
    normalizedEntries.push(entry);

    const canonicalHandles: string[] = [];
    const seenCanonical = new Set<string>();
    for (const handle of [...phones, ...emails]) {
      const norm = normalizeHandle(handle);
      if (norm !== '' && !seenCanonical.has(norm)) {
        seenCanonical.add(norm);
        canonicalHandles.push(norm);
      }
      for (const key of handleLookupKeys(handle)) {
        if (key.startsWith('last10:')) {
          if (!last10Map.has(key)) last10Map.set(key, displayName);
        } else if (!exactMap.has(key)) {
          exactMap.set(key, displayName);
        }
      }
    }

    indexed.push({
      entry,
      lowerName: displayName.toLowerCase(),
      words: splitLowerWords(displayName),
      handles: canonicalHandles,
    });
  }

  return {
    resolveHandle(handle: string): string | null {
      const keys = handleLookupKeys(handle);
      if (keys.length === 0) return null;
      for (const key of keys) {
        if (!key.startsWith('last10:')) {
          const hit = exactMap.get(key);
          if (hit !== undefined) return hit;
        }
      }
      for (const key of keys) {
        if (key.startsWith('last10:')) {
          const hit = last10Map.get(key);
          if (hit !== undefined) return hit;
        }
      }
      return null;
    },

    findHandlesByName(query: string): string[] {
      const lowerQuery = query.trim().toLowerCase();
      if (lowerQuery === '') return [];
      const queryWords = splitLowerWords(lowerQuery);
      if (queryWords.length === 0) return [];

      const exactHits: string[] = [];
      const wordPrefixHits: string[] = [];
      const substringHits: string[] = [];

      for (const item of indexed) {
        if (item.handles.length === 0) continue;
        if (item.lowerName === lowerQuery) {
          exactHits.push(...item.handles);
          continue;
        }
        const allWordsPrefix = queryWords.every((qw) => item.words.some((w) => w.startsWith(qw)));
        if (allWordsPrefix) {
          wordPrefixHits.push(...item.handles);
          continue;
        }
        if (item.lowerName.includes(lowerQuery)) {
          substringHits.push(...item.handles);
        }
      }

      const out: string[] = [];
      const seen = new Set<string>();
      for (const h of [...exactHits, ...wordPrefixHits, ...substringHits]) {
        if (seen.has(h)) continue;
        seen.add(h);
        out.push(h);
      }
      return out;
    },

    entries(): readonly ContactEntry[] {
      return normalizedEntries;
    },

    count(): number {
      return normalizedEntries.length;
    },

    source(): ContactSource {
      return source;
    },
  };
}

function shouldSkipNonDarwin(platform: NodeJS.Platform | undefined, execFileFn: ExecFileFn | undefined): boolean {
  if (platform !== undefined) return platform !== 'darwin';
  if (execFileFn !== undefined) return false;
  return process.platform !== 'darwin';
}

function parseCnContactsJson(stdout: string): ContactEntry[] | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(stdout);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  const rec = parsed as Record<string, unknown>;
  if (rec.authorized !== true || !Array.isArray(rec.entries)) return null;

  const out: ContactEntry[] = [];
  for (const item of rec.entries) {
    if (typeof item !== 'object' || item === null || Array.isArray(item)) continue;
    const entry = item as Record<string, unknown>;
    if (typeof entry.displayName !== 'string' || entry.displayName.trim() === '') continue;
    const phones = Array.isArray(entry.phones) ? entry.phones.filter((v): v is string => typeof v === 'string') : [];
    const emails = Array.isArray(entry.emails) ? entry.emails.filter((v): v is string => typeof v === 'string') : [];
    if (phones.length === 0 && emails.length === 0) continue;
    out.push({ displayName: entry.displayName.trim(), phones, emails });
  }
  return out;
}

/**
 * Loads contacts from Apple's `CNContactStore` via static JXA.
 * Checks authorization status first (`=== 3`) and returns `null` without prompting if not authorized or on error.
 */
export async function loadContactsViaCNContactStore(
  execFileFn?: ExecFileFn,
  platform?: NodeJS.Platform,
): Promise<ContactEntry[] | null> {
  if (shouldSkipNonDarwin(platform, execFileFn)) return null;
  const exec = execFileFn ?? defaultExecFile;
  try {
    const { stdout } = await exec('/usr/bin/osascript', ['-l', 'JavaScript', '-'], {
      input: CN_CONTACTS_JXA,
      timeout: 15_000,
      maxBuffer: 16 * 1024 * 1024,
    });
    return parseCnContactsJson(stdout);
  } catch {
    return null;
  }
}

/**
 * Finds macOS AddressBook SQLite databases at:
 * - `~/Library/Application Support/AddressBook/AddressBook-v22.abcddb`
 * - `~/Library/Application Support/AddressBook/Sources/<source>/AddressBook-v22.abcddb`
 */
export function findAddressBookDbs(homeDir?: string): string[] {
  const root = join(homeDir ?? homedir(), 'Library', 'Application Support', 'AddressBook');
  const found: string[] = [];

  const mainDb = join(root, 'AddressBook-v22.abcddb');
  try {
    if (existsSync(mainDb) && statSync(mainDb).isFile()) found.push(mainDb);
  } catch {
    // Ignore unreadable main DB.
  }

  const sourcesDir = join(root, 'Sources');
  try {
    const children = readdirSync(sourcesDir).sort();
    for (const child of children) {
      const candidate = join(sourcesDir, child, 'AddressBook-v22.abcddb');
      try {
        if (existsSync(candidate) && statSync(candidate).isFile()) found.push(candidate);
      } catch {
        // Ignore unreadable source DB.
      }
    }
  } catch {
    // Sources dir does not exist or is unreadable.
  }

  return found;
}

function addressBookColumns(
  db: DatabaseSync,
  table: 'ZABCDRECORD' | 'ZABCDPHONENUMBER' | 'ZABCDEMAILADDRESS',
): Set<string> {
  const rows = db.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name?: unknown }>;
  const cols = new Set<string>();
  for (const row of rows) {
    if (typeof row.name === 'string') cols.add(row.name.toUpperCase());
  }
  return cols;
}

function readSingleAddressBookDb(dbPath: string): ContactEntry[] | null {
  let db: DatabaseSync | null = null;
  try {
    db = new DatabaseSync(dbPath, { readOnly: true, timeout: 2000 });
    db.exec('PRAGMA query_only = ON; PRAGMA busy_timeout = 2000;');

    const recCols = addressBookColumns(db, 'ZABCDRECORD');
    if (recCols.size === 0 || !recCols.has('Z_PK')) return null;

    const rCol = (name: string): string => (recCols.has(name) ? name : 'NULL');
    const records = db
      .prepare(
        `
        SELECT
          Z_PK AS pk,
          ${rCol('ZFIRSTNAME')} AS first_name,
          ${rCol('ZLASTNAME')} AS last_name,
          ${rCol('ZNICKNAME')} AS nickname,
          ${rCol('ZORGANIZATION')} AS organization
        FROM ZABCDRECORD
      `,
      )
      .all() as Array<Record<string, unknown>>;

    const phonesByOwner = new Map<number, string[]>();
    const phoneCols = addressBookColumns(db, 'ZABCDPHONENUMBER');
    if (phoneCols.has('ZOWNER') && phoneCols.has('ZFULLNUMBER')) {
      const phoneRows = db
        .prepare('SELECT ZOWNER AS owner, ZFULLNUMBER AS val FROM ZABCDPHONENUMBER WHERE ZFULLNUMBER IS NOT NULL')
        .all() as Array<Record<string, unknown>>;
      for (const row of phoneRows) {
        if (typeof row.owner !== 'number' || typeof row.val !== 'string') continue;
        const val = row.val.trim();
        if (val === '') continue;
        const list = phonesByOwner.get(row.owner);
        if (list !== undefined) list.push(val);
        else phonesByOwner.set(row.owner, [val]);
      }
    }

    const emailsByOwner = new Map<number, string[]>();
    const emailCols = addressBookColumns(db, 'ZABCDEMAILADDRESS');
    if (emailCols.has('ZOWNER') && emailCols.has('ZADDRESS')) {
      const emailRows = db
        .prepare('SELECT ZOWNER AS owner, ZADDRESS AS val FROM ZABCDEMAILADDRESS WHERE ZADDRESS IS NOT NULL')
        .all() as Array<Record<string, unknown>>;
      for (const row of emailRows) {
        if (typeof row.owner !== 'number' || typeof row.val !== 'string') continue;
        const val = row.val.trim();
        if (val === '') continue;
        const list = emailsByOwner.get(row.owner);
        if (list !== undefined) list.push(val);
        else emailsByOwner.set(row.owner, [val]);
      }
    }

    const out: ContactEntry[] = [];
    for (const row of records) {
      if (typeof row.pk !== 'number') continue;
      const displayName = formatContactName(
        typeof row.first_name === 'string' ? row.first_name : null,
        typeof row.last_name === 'string' ? row.last_name : null,
        typeof row.nickname === 'string' ? row.nickname : null,
        typeof row.organization === 'string' ? row.organization : null,
      );
      if (displayName === '') continue;
      const phones = cleanStringList(phonesByOwner.get(row.pk) ?? []);
      const emails = cleanStringList(emailsByOwner.get(row.pk) ?? []);
      if (phones.length === 0 && emails.length === 0) continue;
      out.push({ displayName, phones, emails });
    }
    return out;
  } catch {
    return null;
  } finally {
    try {
      db?.close();
    } catch {
      // Ignore close errors.
    }
  }
}

function loadAddressBookInternal(homeDir?: string): { entries: ContactEntry[]; readableDbs: number } {
  const paths = findAddressBookDbs(homeDir);
  const all: ContactEntry[] = [];
  let readableDbs = 0;

  for (const dbPath of paths) {
    const entries = readSingleAddressBookDb(dbPath);
    if (entries !== null) {
      readableDbs += 1;
      all.push(...entries);
    }
  }
  return { entries: all, readableDbs };
}

/**
 * Loads contacts from all readable `AddressBook-v22.abcddb` databases under `homeDir` in strictly read-only mode.
 * Never throws on missing or unreadable databases.
 */
export function loadContactsViaAddressBookDb(homeDir?: string): ContactEntry[] {
  return loadAddressBookInternal(homeDir).entries;
}

export interface LoadContactDirectoryOptions {
  homeDir?: string;
  platform?: NodeJS.Platform;
  execFileFn?: ExecFileFn;
}

/**
 * Loads the best available contact directory: tries `CNContactStore` first (if authorized),
 * then falls back to reading `AddressBook-v22.abcddb` via Full Disk Access.
 */
export async function loadContactDirectory(
  options: LoadContactDirectoryOptions = {},
): Promise<{ directory: ContactDirectory; viaAddressBook: boolean }> {
  const cnEntries = await loadContactsViaCNContactStore(options.execFileFn, options.platform);
  if (cnEntries !== null) {
    return {
      directory: buildContactDirectory(cnEntries, 'cncontactstore'),
      viaAddressBook: false,
    };
  }

  const ab = loadAddressBookInternal(options.homeDir);
  if (ab.readableDbs > 0) {
    return {
      directory: buildContactDirectory(ab.entries, 'addressbook-db'),
      viaAddressBook: true,
    };
  }

  return {
    directory: buildContactDirectory([], 'none'),
    viaAddressBook: false,
  };
}
