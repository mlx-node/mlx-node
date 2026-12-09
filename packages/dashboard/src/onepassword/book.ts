/**
 * `ROOT/password-book.json` (0600): the Password book. Each login is a reference (account, vault id, item id) with its
 * title, username, vault title, websites and which ways of signing in it has; each API key is a reference to one field
 * (account, vault id, item id, section id, field id) with the item, field and vault titles and what it is for. The file
 * also holds the two switches and the sites never to offer a save for. It never holds a value or an `op://` path. A
 * missing or unreadable file reads as an empty book and is replaced whole on the next change.
 */

import { randomBytes } from 'node:crypto';
import { mkdir, readFile } from 'node:fs/promises';
import { dirname } from 'node:path';

import { writeFileAtomic } from '../chat/paths.js';
import { KEYED_PROVIDER_IDS } from '../chat/providers/settings.js';
import type { KeyedProviderId } from '../chat/providers/types.js';
import { isAccountText } from './accounts.js';
import { PEEK_NEVER_SAVE_MAX } from './peek-types.js';
import { siteOrigin } from './site-match.js';
import {
  BOOK_KEYS_MAX,
  BOOK_LOGINS_MAX,
  type BookAutofill,
  type BookKey,
  type BookKeyUse,
  type BookLogin,
  type BookSettings,
  type BookWebsite,
} from './types.js';

export interface BookFile {
  logins: BookLogin[];
  keys: BookKey[];
  settings: BookSettings;
  /** Sites never to offer a save for. */
  neverSave: string[];
}

export const BOOK_DEFAULT_SETTINGS: Readonly<BookSettings> = { peek: true, agents: false };

/** The helper's bounds: a vault or item id, a title, a website count and a website's length. */
const ITEM_ID_MAX = 128;
const TEXT_MAX = 256;
const WEBSITES_MAX = 20;
const URL_MAX = 2048;
/** MAIN refuses a capture call with more never-save sites. */
export const NEVER_SAVE_MAX = PEEK_NEVER_SAVE_MAX;

const BOOK_ID_PREFIX = 'pb_';
const BOOK_ID_HEX = 8;

const AUTOFILLS: ReadonlySet<string> = new Set<BookAutofill>(['anywhere', 'exact', 'never']);

type Fields = Record<string, unknown>;

function isRecord(value: unknown): value is Fields {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function hasControl(value: string): boolean {
  for (const ch of value) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

/** `pb_` and 8 lowercase hex digits. */
export function isBookId(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== BOOK_ID_PREFIX.length + BOOK_ID_HEX) return false;
  if (!value.startsWith(BOOK_ID_PREFIX)) return false;
  for (const ch of value.slice(BOOK_ID_PREFIX.length)) {
    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
  }
  return true;
}

/** A vault or item id as MAIN's reader takes it: 1 to 128 characters, no control character. */
export function isBookItemId(value: unknown): value is string {
  return typeof value === 'string' && value !== '' && value.length <= ITEM_ID_MAX && !hasControl(value);
}

/** A new id that is not in `taken`. */
export function mintBookId(taken: ReadonlySet<string>, random: (size: number) => Buffer = randomBytes): string {
  for (;;) {
    const id = `${BOOK_ID_PREFIX}${random(BOOK_ID_HEX / 2).toString('hex')}`;
    if (isBookId(id) && !taken.has(id)) return id;
  }
}

function isShortText(value: unknown): value is string {
  return typeof value === 'string' && value.length <= TEXT_MAX;
}

/**
 * Whether a website names a user or a password before its host, read as written or with `https://` in front (a website
 * with no scheme is https). The helper drops such a website; a login that still has one is not kept.
 */
function carriesSignIn(url: string): boolean {
  const text = url.trim();
  for (const read of [URL.parse(text), URL.parse(`https://${text}`)]) {
    if (read !== null && (read.username !== '' || read.password !== '')) return true;
  }
  return false;
}

/**
 * A website as its origin, so a path, query or fragment never stays in the book; `undefined` for one that is not
 * http(s), which the login leaves out. Null when the login is not kept.
 */
function readWebsite(value: unknown): BookWebsite | undefined | null {
  if (!isRecord(value) || typeof value.url !== 'string' || value.url === '' || value.url.length > URL_MAX) return null;
  if (carriesSignIn(value.url)) return null;
  if (typeof value.autofill !== 'string' || !AUTOFILLS.has(value.autofill)) return null;
  const origin = siteOrigin(value.url);
  return origin === null ? undefined : { url: origin, autofill: value.autofill as BookAutofill };
}

/** A login with exactly the book's fields, or null when one is missing or out of bounds. Other keys are dropped. */
export function readBookLogin(value: unknown): BookLogin | null {
  if (!isRecord(value) || !isBookId(value.id) || !isAccountText(value.account)) return null;
  if (!isBookItemId(value.vaultId) || !isBookItemId(value.itemId)) return null;
  if (!isShortText(value.title) || !isShortText(value.vault)) return null;
  if (value.username !== null && !isShortText(value.username)) return null;
  if (!Array.isArray(value.websites) || value.websites.length > WEBSITES_MAX) return null;
  const websites: BookWebsite[] = [];
  for (const site of value.websites) {
    const read = readWebsite(site);
    if (read === null) return null;
    if (read !== undefined) websites.push(read);
  }
  const methods = value.methods;
  if (!isRecord(methods)) return null;
  const { password, otp, passkey } = methods;
  if (typeof password !== 'boolean' || typeof otp !== 'boolean' || typeof passkey !== 'boolean') return null;
  if (typeof value.addedAt !== 'number' || !Number.isFinite(value.addedAt)) return null;
  return {
    id: value.id,
    account: value.account,
    vaultId: value.vaultId,
    itemId: value.itemId,
    title: value.title,
    username: value.username,
    vault: value.vault,
    websites,
    methods: { password, otp, passkey },
    addedAt: value.addedAt,
  };
}

export function isKeyedProvider(value: unknown): value is KeyedProviderId {
  return typeof value === 'string' && (KEYED_PROVIDER_IDS as readonly string[]).includes(value);
}

/** A web search provider, or a saved remote host by its id (the bearer token of an mlx serve server). */
function readKeyUse(value: unknown): BookKeyUse | null {
  if (!isRecord(value)) return null;
  if (value.kind === 'provider')
    return isKeyedProvider(value.provider) ? { kind: 'provider', provider: value.provider } : null;
  if (value.kind === 'remote') return isBookItemId(value.hostId) ? { kind: 'remote', hostId: value.hostId } : null;
  return null;
}

/** A key with exactly the book's fields, or null when one is missing or out of bounds. Other keys are dropped. */
export function readBookKey(value: unknown): BookKey | null {
  if (!isRecord(value) || !isBookId(value.id) || !isAccountText(value.account)) return null;
  if (!isBookItemId(value.vaultId) || !isBookItemId(value.itemId) || !isBookItemId(value.fieldId)) return null;
  if (value.sectionId !== null && !isBookItemId(value.sectionId)) return null;
  if (!isShortText(value.item) || !isShortText(value.field) || !isShortText(value.vault)) return null;
  const use = readKeyUse(value.use);
  if (use === null) return null;
  if (typeof value.addedAt !== 'number' || !Number.isFinite(value.addedAt)) return null;
  return {
    id: value.id,
    account: value.account,
    vaultId: value.vaultId,
    itemId: value.itemId,
    sectionId: value.sectionId,
    fieldId: value.fieldId,
    item: value.item,
    field: value.field,
    vault: value.vault,
    use,
    addedAt: value.addedAt,
  };
}

/** The same use: one key at most serves each provider, and each remote host. */
export function sameUse(a: BookKeyUse, b: BookKeyUse): boolean {
  if (a.kind === 'provider' && b.kind === 'provider') return a.provider === b.provider;
  return a.kind === 'remote' && b.kind === 'remote' && a.hostId === b.hostId;
}

/** The same item of the same account. */
export function sameItem(
  a: Pick<BookLogin, 'account' | 'vaultId' | 'itemId'>,
  b: Pick<BookLogin, 'account' | 'vaultId' | 'itemId'>,
): boolean {
  return a.account === b.account && a.vaultId === b.vaultId && a.itemId === b.itemId;
}

function readSettings(value: unknown): BookSettings {
  const fields = isRecord(value) ? value : {};
  return {
    peek: typeof fields.peek === 'boolean' ? fields.peek : BOOK_DEFAULT_SETTINGS.peek,
    agents: typeof fields.agents === 'boolean' ? fields.agents : BOOK_DEFAULT_SETTINGS.agents,
  };
}

function readNeverSave(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  for (const site of value) {
    if (typeof site !== 'string' || site === '' || site.length > URL_MAX || hasControl(site)) continue;
    if (out.includes(site)) continue;
    out.push(site);
    if (out.length === NEVER_SAVE_MAX) break;
  }
  return out;
}

export function emptyBook(): BookFile {
  return { logins: [], keys: [], settings: { ...BOOK_DEFAULT_SETTINGS }, neverSave: [] };
}

/** The keys of a read book: a bad key is dropped, and so is an id a login or a kept key has, or a second key for a use. */
function readKeys(value: unknown, logins: readonly BookLogin[]): BookKey[] {
  if (!Array.isArray(value)) return [];
  const keys: BookKey[] = [];
  for (const entry of value) {
    const key = readBookKey(entry);
    if (key === null || logins.some((login) => login.id === key.id)) continue;
    if (keys.some((kept) => kept.id === key.id || sameUse(kept.use, key.use))) continue;
    keys.push(key);
    if (keys.length === BOOK_KEYS_MAX) break;
  }
  return keys;
}

/**
 * Only `v: 1` is read. A bad login is dropped, and so is a repeated id or a second entry for the same item; a missing
 * or bad switch takes its default.
 */
export function parseBook(text: string): BookFile {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return emptyBook();
  }
  if (!isRecord(raw) || raw.v !== 1 || !Array.isArray(raw.logins)) return emptyBook();
  const logins: BookLogin[] = [];
  for (const entry of raw.logins) {
    const login = readBookLogin(entry);
    if (login === null || logins.some((kept) => kept.id === login.id || sameItem(kept, login))) continue;
    logins.push(login);
    if (logins.length === BOOK_LOGINS_MAX) break;
  }
  return {
    logins,
    keys: readKeys(raw.keys, logins),
    settings: readSettings(raw.settings),
    neverSave: readNeverSave(raw.neverSave),
  };
}

/** Writes each login and key field by field, so no other key a caller's object carries reaches the disk. */
export function serializeBook(book: BookFile): string {
  const logins = book.logins.map((login): BookLogin => ({
    id: login.id,
    account: login.account,
    vaultId: login.vaultId,
    itemId: login.itemId,
    title: login.title,
    username: login.username,
    vault: login.vault,
    websites: login.websites.map((site) => ({ url: site.url, autofill: site.autofill })),
    methods: { password: login.methods.password, otp: login.methods.otp, passkey: login.methods.passkey },
    addedAt: login.addedAt,
  }));
  const keys = book.keys.map((key): BookKey => ({
    id: key.id,
    account: key.account,
    vaultId: key.vaultId,
    itemId: key.itemId,
    sectionId: key.sectionId,
    fieldId: key.fieldId,
    item: key.item,
    field: key.field,
    vault: key.vault,
    use:
      key.use.kind === 'provider'
        ? { kind: 'provider', provider: key.use.provider }
        : { kind: 'remote', hostId: key.use.hostId },
    addedAt: key.addedAt,
  }));
  const settings: BookSettings = { peek: book.settings.peek, agents: book.settings.agents };
  return `${JSON.stringify({ v: 1, logins, keys, settings, neverSave: [...book.neverSave] })}\n`;
}

/** The file, read once and written whole; each change reads, edits and writes before the next starts. */
export class BookStore {
  readonly #path: string;
  #book: BookFile | null = null;
  #loading: Promise<BookFile> | null = null;
  #changes: Promise<unknown> = Promise.resolve();

  constructor(path: string) {
    this.#path = path;
  }

  /** A copy of the book. */
  async read(): Promise<BookFile> {
    if (this.#book === null) {
      this.#loading ??= readFile(this.#path, 'utf8').then(parseBook, () => emptyBook());
      const loaded = await this.#loading;
      this.#book ??= loaded;
    }
    return structuredClone(this.#book);
  }

  /**
   * Runs `edit` on a copy of the book after every earlier change and writes what it returns; null means no change
   * (false). A throw from `edit` or a failed write changes nothing and reaches the caller. `after` runs once the write
   * landed, before the next change starts; its throw puts the book written before back and reaches the caller, and when
   * that write fails too the change stays.
   */
  change(
    edit: (book: BookFile) => BookFile | null | Promise<BookFile | null>,
    after?: () => Promise<void>,
  ): Promise<boolean> {
    const run = this.#changes.then(async () => {
      const before = after === undefined ? null : await this.read();
      const next = await edit(await this.read());
      if (next === null) return false;
      await this.#write(next);
      if (after === undefined || before === null) return true;
      try {
        await after();
      } catch (error) {
        await this.#write(before).catch(() => {});
        throw error;
      }
      return true;
    });
    this.#changes = run.catch(() => {});
    return run;
  }

  async #write(book: BookFile): Promise<void> {
    const text = serializeBook(book);
    await mkdir(dirname(this.#path), { recursive: true, mode: 0o700 });
    await writeFileAtomic(this.#path, text);
    // What a later read of the file would give, so memory and disk agree.
    this.#book = parseBook(text);
  }
}
