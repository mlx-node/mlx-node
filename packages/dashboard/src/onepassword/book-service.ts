/**
 * The Password book on the transport thread: the 1Password logins and API keys Portato may ask for, kept by reference
 * in `password-book.json`, the two switches, and the sites never to offer a save for. Listing and adding reach
 * 1Password through the helper in MAIN (`control`), one call at a time. All the calls of one list or one Add share
 * {@link PasswordBookDeps.waitMs}, because 1Password may ask for Touch ID, and the page waits `BOOK_CALL_MS` for the
 * route, which is longer: past the wait the calls not yet answered count as `timed-out`. Every reply is read with
 * `readHelperReply`, which takes no kind that carries a value; a failure is a code, never 1Password's text. A list
 * carries no username; {@link PasswordBookService.usernames} reads those of the logins the page asks for and keeps them
 * in the account's kept list, so later lists and Peek search carry them while they are younger than
 * {@link BOOK_LIST_FRESH_MS}. Only
 * {@link PasswordBookService.resolveKey} reads a value, a linked key, with `readKeyReply`, and hands it to its caller
 * without keeping it. A key used for a saved mlx serve server's token is never read here: MAIN reads it on connect, from
 * the link this service sets there (`set-token-link`) and clears on Remove. Nothing here logs.
 */

import { ApiError, type ApiResponse } from '../api/errors.js';
import { NO_REMOTE_CONTROL, type RemoteControlHandler } from '../api/handlers/remote.js';
import type { KeyedProviderId } from '../chat/providers/types.js';
import type { RemoteTokenLink, SavedRemoteHost } from '../remote/types.js';
import { isAccountText } from './accounts.js';
import {
  BookStore,
  isBookId,
  isBookItemId,
  isKeyedProvider,
  mintBookId,
  NEVER_SAVE_MAX,
  readBookKey,
  readBookLogin,
  sameItem,
  sameUse,
  type BookFile,
} from './book.js';
import type { PeekSaved, PeekSaveVault } from './peek-types.js';
import { ruleHttps, shownHost, siteVerdict } from './site-match.js';
import {
  BOOK_KEYS_MAX,
  BOOK_LOGINS_MAX,
  BOOK_PICKS_MAX,
  BOOK_USERNAMES_MAX,
  BOOK_WAIT_MS,
  readHelperReply,
  readKeyReply,
  type BookAddInput,
  type BookCandidateAccount,
  type BookCandidates,
  type BookKey,
  type BookKeyAddInput,
  type BookKeyFields,
  type BookKeyUse,
  type BookLogin,
  type BookLoginView,
  type BookSettingsInput,
  type BookUsernames,
  type BookUsernamesInput,
  type BookWebsite,
  type OnePasswordHelperCode,
  type OnePasswordHelperItem,
  type OnePasswordHelperReply,
  type OnePasswordHelperRequest,
  type PasswordBookState,
} from './types.js';

export interface PasswordBookDeps {
  /** The book file (`ChatPaths.passwordBook`). */
  storePath: string;
  /**
   * The 1Password helper, through MAIN; `signal` aborting tells MAIN nobody waits. Absent outside the desktop app:
   * listing and adding answer 503.
   */
  control: ((request: OnePasswordHelperRequest, signal?: AbortSignal) => Promise<unknown>) | undefined;
  /** The saved 1Password accounts, in their order. */
  accounts: () => Promise<Array<{ id: string; label: string }>>;
  now: () => number;
  /** How long all the helper calls of one list or one Add may wait in all; past it they count as `timed-out`. */
  waitMs: number;
  /** After each change of the API keys: an Add (with the use it serves), a Remove, or Remove of their account. */
  onKeysChanged?: (added: BookKeyUse | null) => void;
  /**
   * MAIN's remote access actions: a key used for a saved server's token sets that server's link there, and its Remove
   * clears it. Absent outside the desktop app, where such a key answers 503.
   */
  remoteControl?: RemoteControlHandler;
}

/** An account's last item list is kept this long. */
export const BOOK_LIST_FRESH_MS = 10 * 60_000;

/** What a save offers for each account's personal vault, which 1Password finds by itself. */
export const PERSONAL_VAULT_LABEL = 'Personal';

type Control = (request: OnePasswordHelperRequest, signal?: AbortSignal) => Promise<unknown>;
type ReplyOf<K extends OnePasswordHelperReply['kind']> = Extract<OnePasswordHelperReply, { kind: K }>;
type Kind = BookCandidates['kind'];

/** An item of a kept list: as 1Password listed it, with the username `usernames` read for it since. */
export type BookListItem = Omit<OnePasswordHelperItem, 'username'> & { username: string | null };

interface KeptList {
  at: number;
  items: BookListItem[];
  /** When `usernames` read each item's username (epoch ms), by {@link placeKey}. */
  readAt: ReadonlyMap<string, number>;
}

/** One item's place as a map key. */
function placeKey(place: { vaultId: string; itemId: string }): string {
  return JSON.stringify([place.vaultId, place.itemId]);
}

/**
 * A list 1Password just gave at `now`, with each username the account's last kept list had read for the same item less
 * than {@link BOOK_LIST_FRESH_MS} ago; an older one is left out, so the next ask reads it again.
 */
function carryUsernames(items: readonly OnePasswordHelperItem[], before: KeptList | undefined, now: number): KeptList {
  const known = new Map<string, { username: string; at: number }>();
  for (const item of before?.items ?? []) {
    const key = placeKey(item);
    const at = before?.readAt.get(key);
    if (item.username !== null && at !== undefined && now - at < BOOK_LIST_FRESH_MS) {
      known.set(key, { username: item.username, at });
    }
  }
  const readAt = new Map<string, number>();
  const kept = items.map((item) => {
    const key = placeKey(item);
    const read = known.get(key);
    if (read === undefined) return { ...item, username: null };
    readAt.set(key, read.at);
    return { ...item, username: read.username };
  });
  return { at: now, items: kept, readAt };
}

/** The wait one list or one Add shares across its helper calls. */
interface Wait {
  /** Settles `timed-out` once the wait is over. */
  readonly over: Promise<'timed-out'>;
  ended(): boolean;
  stop(): void;
}

function startWait(ms: number): Wait {
  let ended = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const over = new Promise<'timed-out'>((resolve) => {
    timer = setTimeout(() => {
      ended = true;
      resolve('timed-out');
    }, ms);
    timer.unref?.();
  });
  return { over, ended: () => ended, stop: () => clearTimeout(timer) };
}

const UNAVAILABLE = '1Password is not available in this build.';
const NO_ACCOUNT = 'No such 1Password account.';
const NO_LOGIN = 'No such login in the Password book.';
const NO_KEY = 'No such API key in the Password book.';
const NO_REMOTE = 'Remote access is only available in the Portato desktop app.';

/** The reason of an Add whose server is no longer saved on this Mac. */
export const KEY_HOST_GONE = 'onepassword-host-gone';
/** The reason of an Add or a Remove that MAIN did not take for a server's token. */
export const KEY_LINK_FAILED = 'onepassword-link-failed';

function unavailable(): ApiError {
  return new ApiError('E_UNAVAILABLE', UNAVAILABLE, 'onepassword-unavailable');
}

function bookFull(): ApiError {
  return ApiError.conflict(`The Password book holds at most ${BOOK_LOGINS_MAX} logins.`, 'onepassword-book-full');
}

function keysFull(): ApiError {
  return ApiError.conflict(`The Password book holds at most ${BOOK_KEYS_MAX} API keys.`, 'onepassword-keys-full');
}

function useTaken(): ApiError {
  return ApiError.conflict('Another key from 1Password is already used for that.', 'onepassword-key-in-use');
}

/** Every id the book holds, logins and keys: a new id is none of them. */
function takenIds(book: BookFile): Set<string> {
  return new Set([...book.logins.map((login) => login.id), ...book.keys.map((key) => key.id)]);
}

/** A helper code as the route's failure: `reason` is the code itself. */
function codeError(code: OnePasswordHelperCode): ApiError {
  if (code === 'timed-out') return new ApiError('E_TIMEOUT', '1Password did not answer in 2 minutes.', code);
  if (code === 'not-found') return new ApiError('E_NOT_FOUND', 'That item is no longer in 1Password.', code);
  return new ApiError('E_UNAVAILABLE', '1Password did not give the item.', code);
}

/** Where a key's value lives, as MAIN's token link names it. */
function tokenLinkOf(key: BookKey): RemoteTokenLink {
  return {
    account: key.account,
    vaultId: key.vaultId,
    itemId: key.itemId,
    sectionId: key.sectionId,
    fieldId: key.fieldId,
  };
}

function sameLink(a: RemoteTokenLink | null, b: RemoteTokenLink): boolean {
  return (
    a !== null &&
    a.account === b.account &&
    a.vaultId === b.vaultId &&
    a.itemId === b.itemId &&
    a.sectionId === b.sectionId &&
    a.fieldId === b.fieldId
  );
}

/** Sets or clears a saved server's token link in MAIN; a refusal is the route's error. */
async function setTokenLink(remote: RemoteControlHandler, hostId: string, link: RemoteTokenLink | null): Promise<void> {
  let answer: ApiResponse;
  try {
    answer = await remote({ action: 'set-token-link', hostId, link });
  } catch {
    throw new ApiError('E_UNAVAILABLE', 'Portato could not reach the remote settings.', KEY_LINK_FAILED);
  }
  if (answer.ok) return;
  throw new ApiError(answer.code, answer.message, answer.code === 'E_NOT_FOUND' ? KEY_HOST_GONE : KEY_LINK_FAILED);
}

function firstHost(websites: readonly BookWebsite[]): string | null {
  const first = websites[0];
  return first === undefined ? null : shownHost(first.url);
}

export class PasswordBookService {
  readonly #deps: PasswordBookDeps;
  readonly #store: BookStore;
  readonly #lists = new Map<string, KeptList>();
  /** Each account's last API key list: vault titles for an Add of a key. */
  readonly #keyLists = new Map<string, KeptList>();
  readonly #missing = new Set<string>();
  /** The list every search waits on while one runs. */
  #listing: Promise<BookCandidates> | null = null;
  readonly #captureListeners: Array<() => void> = [];
  readonly #agentsListeners: Array<() => void> = [];

  constructor(deps: Partial<PasswordBookDeps> & Pick<PasswordBookDeps, 'storePath' | 'control' | 'accounts'>) {
    this.#deps = { now: Date.now, waitMs: BOOK_WAIT_MS, ...deps };
    this.#store = new BookStore(this.#deps.storePath);
  }

  async state(): Promise<PasswordBookState> {
    const [book, accounts] = await Promise.all([this.#store.read(), this.#deps.accounts()]);
    return {
      available: this.#deps.control !== undefined,
      connected: accounts.length > 0,
      settings: book.settings,
      logins: book.logins.map((login) => this.#view(login)),
      keys: book.keys,
    };
  }

  /**
   * Each saved account's items, one `items` call after another; an account that fails says why and lists nothing, and
   * once the shared wait is over the accounts not yet asked say `timed-out` without a call.
   */
  async candidates(kind: Kind): Promise<BookCandidates> {
    const control = this.#control();
    const listed: Array<{ account: string; label: string; answer: KeptList | OnePasswordHelperCode }> = [];
    const saved = await this.#deps.accounts();
    const wait = startWait(this.#deps.waitMs);
    try {
      for (const account of saved) {
        const answer = await this.#ask(control, { op: 'items', account: account.id, kind }, 'items', wait);
        // Removed before its turn, or while 1Password listed it: its list must not come back after Remove dropped it.
        if (answer === null || !(await this.#saved(account.id))) continue;
        if (typeof answer === 'string') {
          listed.push({ account: account.id, label: account.label, answer });
          continue;
        }
        const lists = kind === 'logins' ? this.#lists : this.#keyLists;
        const kept = carryUsernames(answer.items, lists.get(account.id), this.#deps.now());
        lists.set(account.id, kept);
        listed.push({ account: account.id, label: account.label, answer: kept });
      }
    } finally {
      wait.stop();
    }
    const book = await this.#store.read();
    const entries: ReadonlyArray<Pick<BookLogin, 'account' | 'vaultId' | 'itemId'>> =
      kind === 'logins' ? book.logins : book.keys;
    const accounts = listed.map(({ account, label, answer }): BookCandidateAccount => {
      if (typeof answer === 'string') return { account, label, items: [], error: answer };
      const items = answer.items.map((item) => ({
        vaultId: item.vaultId,
        itemId: item.itemId,
        title: item.title,
        username: item.username,
        host: firstHost(item.websites),
        vault: item.vault,
        inBook: entries.some((entry) => sameItem(entry, { account, vaultId: item.vaultId, itemId: item.itemId })),
      }));
      return { account, label, items, error: null };
    });
    return { kind, accounts };
  }

  /**
   * The usernames of logins of one account's kept list, read with one `usernames` call, and kept in that list. A pick
   * of an account not saved, or not in its kept list, is dropped; with none left 1Password is not asked. An answer for an
   * account removed meanwhile is dropped too. The call has the shared wait of a list.
   */
  async usernames(input: BookUsernamesInput): Promise<BookUsernames> {
    const control = this.#control();
    const { account } = input;
    const listed = this.#lists.get(account);
    if (listed === undefined || !(await this.#saved(account))) return { usernames: [] };
    const known = new Set(listed.items.map(placeKey));
    const asked = new Set<string>();
    const items: Array<{ vaultId: string; itemId: string }> = [];
    for (const { vaultId, itemId } of input.items) {
      const key = placeKey({ vaultId, itemId });
      if (!known.has(key) || asked.has(key)) continue;
      asked.add(key);
      items.push({ vaultId, itemId });
    }
    if (items.length === 0) return { usernames: [] };
    const wait = startWait(this.#deps.waitMs);
    let answer: ReplyOf<'usernames'> | OnePasswordHelperCode | null;
    try {
      answer = await this.#ask(control, { op: 'usernames', account, items }, 'usernames', wait);
    } finally {
      wait.stop();
    }
    if (answer === null) return { usernames: [] };
    if (typeof answer === 'string') throw codeError(answer);
    if (!(await this.#saved(account))) return { usernames: [] };
    const usernames = answer.usernames
      .filter((one) => asked.has(placeKey(one)))
      .map(({ vaultId, itemId, username }) => ({ vaultId, itemId, username }));
    const read = new Map(usernames.map((one) => [placeKey(one), one.username]));
    const kept = this.#lists.get(account);
    if (kept !== undefined && read.size > 0) {
      const now = this.#deps.now();
      const readAt = new Map(kept.readAt);
      const merged = kept.items.map((item) => {
        const key = placeKey(item);
        const username = read.get(key);
        if (username === undefined) return item;
        readAt.set(key, now);
        return { ...item, username };
      });
      this.#lists.set(account, { at: kept.at, items: merged, readAt });
    }
    return { usernames };
  }

  /**
   * Adds the picked logins of one account, reading each with one `describe`. All or nothing: a pick 1Password does not
   * describe, or one that is not a login, adds none. A pick already in the book is skipped.
   */
  async add(input: BookAddInput): Promise<PasswordBookState> {
    const control = this.#control();
    const { account } = input;
    if (!(await this.#saved(account))) throw ApiError.notFound(NO_ACCOUNT);
    const before = await this.#store.read();
    const picks: Array<{ vaultId: string; itemId: string }> = [];
    for (const pick of input.picks) {
      const key = { account, vaultId: pick.vaultId, itemId: pick.itemId };
      if (before.logins.some((login) => sameItem(login, key))) continue;
      if (picks.some((kept) => kept.vaultId === pick.vaultId && kept.itemId === pick.itemId)) continue;
      picks.push(pick);
    }
    if (picks.length === 0) return this.state();
    if (before.logins.length + picks.length > BOOK_LOGINS_MAX) throw bookFull();
    const drafts: BookLogin[] = [];
    const wait = startWait(this.#deps.waitMs);
    try {
      const vaults = await this.#vaultTitles(control, account, this.#lists, picks, wait);
      const taken = takenIds(before);
      for (const pick of picks) {
        const answer = await this.#ask(control, { op: 'describe', account, ...pick }, 'item', wait);
        if (answer === null) throw ApiError.notFound(NO_ACCOUNT);
        if (typeof answer === 'string') throw codeError(answer);
        const { item } = answer;
        if (item.vaultId !== pick.vaultId || item.itemId !== pick.itemId) throw codeError('failed');
        if (item.category !== 'login') throw ApiError.badRequest('Only logins can go in the Password book.');
        const id = mintBookId(taken);
        taken.add(id);
        const login = readBookLogin({
          id,
          account,
          vaultId: item.vaultId,
          itemId: item.itemId,
          title: item.title,
          username: item.username,
          vault: vaults.get(pick.vaultId),
          websites: item.websites,
          methods: { password: item.methods.password, otp: item.methods.otp, passkey: false },
          addedAt: this.#deps.now(),
        });
        if (login === null) throw codeError('failed');
        drafts.push(login);
      }
    } finally {
      wait.stop();
    }
    await this.#store.change(async (book) => {
      // A Remove of the account that landed meanwhile wins: its logins are not added back.
      if (!(await this.#saved(account))) throw ApiError.notFound(NO_ACCOUNT);
      const fresh = drafts.filter((draft) => !book.logins.some((login) => sameItem(login, draft)));
      if (fresh.length === 0) return null;
      if (book.logins.length + fresh.length > BOOK_LOGINS_MAX) throw bookFull();
      const ids = takenIds(book);
      for (const draft of fresh) {
        const id = ids.has(draft.id) ? mintBookId(ids) : draft.id;
        ids.add(id);
        book.logins.push({ ...draft, id });
      }
      return book;
    });
    return this.state();
  }

  /** 404 when no login has that id. */
  async remove(id: string): Promise<PasswordBookState> {
    const removed = await this.#store.change((book) => {
      const logins = book.logins.filter((login) => login.id !== id);
      return logins.length === book.logins.length ? null : { ...book, logins };
    });
    if (!removed) throw ApiError.notFound(NO_LOGIN);
    this.#missing.delete(id);
    return this.state();
  }

  /** The fields of one API key item, read with one `describe`: by place and kind, never a value. */
  async describeKey(account: string, vaultId: string, itemId: string): Promise<BookKeyFields> {
    const control = this.#control();
    if (!(await this.#saved(account))) throw ApiError.notFound(NO_ACCOUNT);
    const wait = startWait(this.#deps.waitMs);
    try {
      const item = await this.#keyItem(control, account, vaultId, itemId, wait);
      return { account, vaultId, itemId, title: item.title, fields: item.fields };
    } finally {
      wait.stop();
    }
  }

  /**
   * Links one field of an item that is not a login to a web search provider, or to a saved mlx serve server's bearer
   * token, reading the item with one `describe`. One key serves each use: a use another key has answers 409, and the
   * same link again adds nothing, though a server's link is sent to MAIN again. A server's link is set in MAIN once the
   * book file holds the key, and a server MAIN refuses (no longer saved, or not an mlx serve one) takes the key out
   * again, so MAIN never holds a link the book does not list. The value is not read here.
   */
  async addKey(input: BookKeyAddInput): Promise<PasswordBookState> {
    const { account, vaultId, itemId, sectionId, fieldId, use } = input;
    const remote = use.kind === 'remote' ? { call: this.#remoteControl(), hostId: use.hostId } : null;
    const control = this.#control();
    if (!(await this.#saved(account))) throw ApiError.notFound(NO_ACCOUNT);
    const sameField = (key: BookKey): boolean =>
      sameItem(key, input) && key.sectionId === sectionId && key.fieldId === fieldId;
    /** Null when the use is free; true when it already has this field; 409 when another key has it. */
    const holds = (book: BookFile): true | null => {
      const held = book.keys.find((key) => sameUse(key.use, use));
      if (held === undefined) return null;
      if (sameField(held)) return true;
      throw useTaken();
    };
    /** The book already lists this link: MAIN may have missed it (the Control Panel stopped between the two writes). */
    const relink = async (): Promise<null> => {
      if (remote !== null)
        await setTokenLink(remote.call, remote.hostId, { account, vaultId, itemId, sectionId, fieldId });
      return null;
    };
    const before = await this.#store.read();
    if (holds(before) === true) {
      if (remote !== null) await this.#store.change(async (book) => (holds(book) === true ? relink() : null));
      return this.state();
    }
    if (before.keys.length >= BOOK_KEYS_MAX) throw keysFull();
    let draft: BookKey;
    const wait = startWait(this.#deps.waitMs);
    try {
      const item = await this.#keyItem(control, account, vaultId, itemId, wait);
      const field = item.fields.find((one) => one.id === fieldId && one.sectionId === sectionId);
      if (field === undefined) throw codeError('no-field');
      const vaults = await this.#vaultTitles(control, account, this.#keyLists, [{ vaultId }], wait);
      const read = readBookKey({
        id: mintBookId(takenIds(before)),
        account,
        vaultId,
        itemId,
        sectionId,
        fieldId,
        item: item.title,
        field: field.title,
        vault: vaults.get(vaultId),
        use,
        addedAt: this.#deps.now(),
      });
      if (read === null) throw codeError('failed');
      draft = read;
    } finally {
      wait.stop();
    }
    let key: BookKey | null = null;
    const added = await this.#store.change(
      async (book) => {
        // A Remove of the account that landed meanwhile wins: its key is not added back.
        if (!(await this.#saved(account))) throw ApiError.notFound(NO_ACCOUNT);
        if (holds(book) === true) return relink();
        if (book.keys.length >= BOOK_KEYS_MAX) throw keysFull();
        const ids = takenIds(book);
        key = { ...draft, id: ids.has(draft.id) ? mintBookId(ids) : draft.id };
        return { ...book, keys: [...book.keys, key] };
      },
      async () => {
        if (remote !== null && key !== null) await setTokenLink(remote.call, remote.hostId, tokenLinkOf(key));
      },
    );
    if (added) this.#deps.onKeysChanged?.(use);
    return this.state();
  }

  /**
   * 404 when no API key has that id. 1Password keeps the item. A server's token link is cleared in MAIN first, so a
   * Remove MAIN does not take keeps the key; a server no longer saved has no link to clear.
   */
  async removeKey(id: string): Promise<PasswordBookState> {
    const removed = await this.#store.change(async (book) => {
      const gone = book.keys.find((key) => key.id === id);
      if (gone === undefined) return null;
      if (gone.use.kind === 'remote') await this.#unlink(gone.use.hostId);
      return { ...book, keys: book.keys.filter((key) => key !== gone) };
    });
    if (!removed) throw ApiError.notFound(NO_KEY);
    this.#deps.onKeysChanged?.(null);
    return this.state();
  }

  /**
   * MAIN's saved servers as it last told them. The book is the one record of a server's token link: the key of each
   * server no longer saved goes, as a forgotten server took its link with it, and each other server key whose link MAIN
   * does not hold is sent there again (MAIN missed the write: the Control Panel stopped between the two, or MAIN refused
   * and the book could not be put back). A link MAIN holds for a server no key names is cleared there (MAIN took an
   * Add whose answer was lost, and the book put the key back out). A call MAIN does not take waits for the next one.
   * The key of an account no longer saved (its Remove could not clear the link) is never linked again: its link is
   * cleared in MAIN, and the key goes once MAIN holds none. Runs in the book's order, after any Add or Remove before it,
   * and asks 1Password nothing.
   */
  async keepHosts(hosts: ReadonlyArray<Pick<SavedRemoteHost, 'hostId' | 'kind' | 'tokenLink'>>): Promise<void> {
    const remote = this.#deps.remoteControl;
    const listed = (hostId: string) => hosts.find((host) => host.hostId === hostId);
    const gone = (key: BookKey): boolean => key.use.kind === 'remote' && listed(key.use.hostId) === undefined;
    const savedNow = async (): Promise<Set<string>> =>
      new Set((await this.#deps.accounts()).map((account) => account.id));
    /** A server key whose account is no longer saved: a Remove that could not clear its link left it. */
    const orphan = (key: BookKey, saved: ReadonlySet<string>): boolean =>
      key.use.kind === 'remote' && !saved.has(key.account);
    /** The server whose link MAIN does not hold as this key names it. */
    const unlinked = (key: BookKey, saved: ReadonlySet<string>): string | null => {
      if (key.use.kind !== 'remote' || remote === undefined || orphan(key, saved)) return null;
      const host = listed(key.use.hostId);
      if (host === undefined || host.kind !== 'mlx-serve' || sameLink(host.tokenLink, tokenLinkOf(key))) return null;
      return host.hostId;
    };
    const keys = (await this.#store.read()).keys;
    const saved = await savedNow();
    // A held link is checked in the queue: an Add before it may still take its key back out.
    const linked = remote !== undefined && hosts.some((host) => host.tokenLink !== null);
    const idle = keys.every((key) => !gone(key) && !orphan(key, saved) && unlinked(key, saved) === null);
    if (!linked && idle) return;
    const removed = await this.#store.change(async (book) => {
      const current = await savedNow();
      const dropped = new Set(book.keys.filter(gone));
      for (const key of book.keys) {
        if (dropped.has(key) || key.use.kind !== 'remote' || !orphan(key, current)) continue;
        const held = listed(key.use.hostId)?.tokenLink !== null;
        if (
          !held ||
          (await this.#unlink(key.use.hostId).then(
            () => true,
            () => false,
          ))
        )
          dropped.add(key);
      }
      if (remote !== undefined) {
        for (const key of book.keys) {
          const hostId = unlinked(key, current);
          if (hostId !== null) await setTokenLink(remote, hostId, tokenLinkOf(key)).catch(() => {});
        }
        for (const host of hosts) {
          const named = book.keys.some((key) => key.use.kind === 'remote' && key.use.hostId === host.hostId);
          if (host.tokenLink !== null && !named) await setTokenLink(remote, host.hostId, null).catch(() => {});
        }
      }
      return dropped.size > 0 ? { ...book, keys: book.keys.filter((key) => !dropped.has(key)) } : null;
    });
    if (removed) this.#deps.onKeysChanged?.(null);
  }

  /** The book key linked to each web search provider: the book file only, no 1Password call. */
  async providerLinks(): Promise<Map<KeyedProviderId, string>> {
    const links = new Map<KeyedProviderId, string>();
    for (const key of (await this.#store.read()).keys) {
      if (key.use.kind === 'provider') links.set(key.use.provider, key.id);
    }
    return links;
  }

  /**
   * The value of book key `id`, read with one `resolve-key`, or the code it failed with: `not-found` for a key or an
   * account the book no longer has, `not-allowed` for a server's token, which only MAIN reads. The value goes to the
   * caller and is kept nowhere here. `signal` aborted (nobody waits any more) before MAIN is asked answers `timed-out`
   * with no call; after, it goes to MAIN, which drops the read if the helper has not started it.
   */
  async resolveKey(id: string, signal?: AbortSignal): Promise<{ value: string } | { code: OnePasswordHelperCode }> {
    const control = this.#deps.control;
    if (control === undefined) return { code: 'failed' };
    const key = (await this.#store.read()).keys.find((one) => one.id === id);
    if (key === undefined || !(await this.#saved(key.account))) return { code: 'not-found' };
    if (key.use.kind !== 'provider') return { code: 'not-allowed' };
    if (signal?.aborted === true) return { code: 'timed-out' };
    const { account, vaultId, itemId, sectionId, fieldId } = key;
    let reply: ReturnType<typeof readKeyReply>;
    try {
      reply = readKeyReply(await control({ op: 'resolve-key', account, vaultId, itemId, sectionId, fieldId }, signal));
    } catch {
      return { code: 'failed' };
    }
    if (reply === null || reply.kind === 'stopped') return { code: 'failed' };
    return reply.kind === 'code' ? { code: reply.code } : { value: reply.value };
  }

  async settings(input: BookSettingsInput): Promise<PasswordBookState> {
    let peekChanged = false;
    let agentsChanged = false;
    await this.#store.change((book) => {
      const peek = input.peek ?? book.settings.peek;
      const agents = input.agents ?? book.settings.agents;
      if (peek === book.settings.peek && agents === book.settings.agents) return null;
      peekChanged = peek !== book.settings.peek;
      agentsChanged = agents !== book.settings.agents;
      return { ...book, settings: { peek, agents } };
    });
    if (peekChanged) this.#captureChanged();
    if (agentsChanged) for (const listener of this.#agentsListeners) listener();
    return this.state();
  }

  /** Runs `listener` after each change of "Agents can ask to sign in". */
  onAgentsChange(listener: () => void): void {
    this.#agentsListeners.push(listener);
  }

  /**
   * Runs `listener` after each change of what capture in MAIN follows: "Sign in from Peek", the never-save sites, and
   * the saved accounts ({@link accountsChanged}).
   */
  onCaptureChange(listener: () => void): void {
    this.#captureListeners.push(listener);
  }

  /** A Connect saved an account, or a Remove dropped one. */
  accountsChanged(): void {
    this.#captureChanged();
  }

  /** The sites never to offer a save for: registrable domains, or origins where there is none. */
  async neverSave(): Promise<string[]> {
    return (await this.#store.read()).neverSave;
  }

  /** Never for this site. The list keeps the newest {@link NEVER_SAVE_MAX} sites: a full list lets its oldest go. */
  async addNever(site: string): Promise<void> {
    const added = await this.#store.change((book) =>
      book.neverSave.includes(site) ? null : { ...book, neverSave: [...book.neverSave, site].slice(-NEVER_SAVE_MAX) },
    );
    if (added) this.#captureChanged();
  }

  /**
   * A login Peek saved to 1Password goes in the book, or refreshes the entry of that item (`added`). `dropped`: the book
   * never takes it (the account was removed meanwhile, the book is full, a field it would not keep). `failed`: the file
   * could not be written or the accounts read, which a later try may get past.
   */
  async addSaved(account: string, saved: PeekSaved): Promise<'added' | 'dropped' | 'failed'> {
    try {
      const added = await this.#store.change(async (book) => {
        if (!(await this.#saved(account))) return null;
        const key = { account, vaultId: saved.vaultId, itemId: saved.itemId };
        const kept = book.logins.find((login) => sameItem(login, key));
        const login = readBookLogin({
          id: kept?.id ?? mintBookId(takenIds(book)),
          ...key,
          title: saved.title,
          username: saved.username,
          vault: saved.vault,
          websites: [{ url: saved.url, autofill: 'anywhere' }],
          methods: { password: true, otp: kept?.methods.otp ?? false, passkey: kept?.methods.passkey ?? false },
          addedAt: kept?.addedAt ?? this.#deps.now(),
        });
        if (login === null) return null;
        if (kept !== undefined) {
          this.#missing.delete(kept.id);
          return { ...book, logins: book.logins.map((one) => (one === kept ? login : one)) };
        }
        if (book.logins.length >= BOOK_LOGINS_MAX) return null;
        return { ...book, logins: [...book.logins, login] };
      });
      return added ? 'added' : 'dropped';
    } catch {
      return 'failed';
    }
  }

  /**
   * Where a save may go, with no 1Password call: each saved account's personal vault, then the other vaults its last
   * item list named.
   */
  async saveVaults(): Promise<PeekSaveVault[]> {
    const vaults: PeekSaveVault[] = [];
    for (const { id: account } of await this.#deps.accounts()) {
      vaults.push({ account, vaultId: null, label: PERSONAL_VAULT_LABEL });
      for (const item of this.#lists.get(account)?.items ?? []) {
        if (item.vault === PERSONAL_VAULT_LABEL) continue;
        if (vaults.some((vault) => vault.account === account && vault.vaultId === item.vaultId)) continue;
        vaults.push({ account, vaultId: item.vaultId, label: item.vault });
      }
    }
    return vaults;
  }

  /** Whether `account` is a saved 1Password account. */
  async hasAccount(account: string): Promise<boolean> {
    return this.#saved(account);
  }

  #captureChanged(): void {
    for (const listener of this.#captureListeners) listener();
  }

  /**
   * Drops the account's logins, its API keys and its kept item lists: Remove of a 1Password account. Each server token
   * link of its keys is cleared in MAIN first. A server key whose link MAIN did not clear stays in the book, so its row
   * still shows and its Remove can clear the link: MAIN would otherwise keep reading a token no row lists.
   */
  async forgetAccount(account: string): Promise<void> {
    this.#lists.delete(account);
    this.#keyLists.delete(account);
    const dropped: string[] = [];
    let keysDropped = false;
    await this.#store.change(async (book) => {
      const logins = book.logins.filter((login) => {
        if (login.account !== account) return true;
        dropped.push(login.id);
        return false;
      });
      const keys: BookKey[] = [];
      for (const key of book.keys) {
        if (key.account !== account) keys.push(key);
        else if (key.use.kind === 'remote') await this.#unlink(key.use.hostId).catch(() => keys.push(key));
      }
      keysDropped = keys.length !== book.keys.length;
      return dropped.length === 0 && !keysDropped ? null : { ...book, logins, keys };
    });
    for (const id of dropped) this.#missing.delete(id);
    if (keysDropped) this.#deps.onKeysChanged?.(null);
  }

  /** Null too for a row of an account no longer saved (its Remove may not have dropped the row yet). */
  async login(id: string): Promise<BookLogin | null> {
    return (await this.#savedLogins()).find((login) => login.id === id) ?? null;
  }

  /**
   * Each saved account's login items, from the kept lists while every one is fresh; else every account lists again
   * first, one list shared by every caller that waits on it. Throws the code when no account could list.
   */
  async loginItems(): Promise<Array<{ account: string; items: BookListItem[] }>> {
    const saved = await this.#deps.accounts();
    const now = this.#deps.now();
    const fresh = (account: string): boolean => {
      const kept = this.#lists.get(account);
      return kept !== undefined && now - kept.at < BOOK_LIST_FRESH_MS;
    };
    if (!saved.every((account) => fresh(account.id))) {
      this.#listing ??= this.candidates('logins').finally(() => {
        this.#listing = null;
      });
      const listed = await this.#listing;
      const failed = listed.accounts.find((account) => account.error !== null)?.error ?? null;
      if (failed !== null && listed.accounts.every((account) => account.error !== null)) throw codeError(failed);
    }
    const found: Array<{ account: string; items: BookListItem[] }> = [];
    for (const account of saved) {
      const kept = this.#lists.get(account.id);
      if (kept !== undefined) found.push({ account: account.id, items: kept.items });
    }
    return found;
  }

  /** An item of an account's kept list, as 1Password last listed it; null when no kept list has it. */
  keptItem(account: string, vaultId: string, itemId: string): BookListItem | null {
    const kept = this.#lists.get(account);
    return kept?.items.find((item) => item.vaultId === vaultId && item.itemId === itemId) ?? null;
  }

  /** The logins whose websites match the origin, by the Control Panel's copy of the site matcher (a hint only). */
  async loginsFor(origin: string): Promise<BookLogin[]> {
    return (await this.#savedLogins()).filter((login) => siteVerdict(login.websites, origin) === 'match');
  }

  async #savedLogins(): Promise<BookLogin[]> {
    const [book, accounts] = await Promise.all([this.#store.read(), this.#deps.accounts()]);
    return book.logins.filter((login) => accounts.some((account) => account.id === login.account));
  }

  /**
   * A page at `origin` asked for a passkey in Peek: each book login whose websites match it (by the Control Panel's
   * copy of the site matcher) gets the Passkey method. 1Password does not tell which logins have one. The count of
   * logins that gained it.
   */
  async markPasskey(origin: string): Promise<number> {
    let marked = 0;
    await this.#store.change((book) => {
      const logins = book.logins.map((login) => {
        if (login.methods.passkey || siteVerdict(login.websites, origin) !== 'match') return login;
        marked += 1;
        return { ...login, methods: { ...login.methods, passkey: true } };
      });
      return marked === 0 ? null : { ...book, logins };
    });
    return marked;
  }

  /** Memory only: 1Password answered that the item is gone, or that it is back. */
  markMissing(id: string, missing: boolean): void {
    if (missing) this.#missing.add(id);
    else this.#missing.delete(id);
  }

  #view(login: BookLogin): BookLoginView {
    const { websites } = login;
    return {
      ...login,
      host: firstHost(websites),
      https: websites.length === 0 || websites.some((site) => ruleHttps(site)),
      missing: this.#missing.has(login.id),
    };
  }

  #control(): Control {
    const control = this.#deps.control;
    if (control === undefined) throw unavailable();
    return control;
  }

  #remoteControl(): RemoteControlHandler {
    const remote = this.#deps.remoteControl;
    if (remote === undefined) throw new ApiError('E_UNAVAILABLE', NO_REMOTE, NO_REMOTE_CONTROL);
    return remote;
  }

  /** Clears a server's token link in MAIN; a server no longer saved, or no MAIN at all, has none. */
  async #unlink(hostId: string): Promise<void> {
    const remote = this.#deps.remoteControl;
    if (remote === undefined) return;
    try {
      await setTokenLink(remote, hostId, null);
    } catch (error) {
      if (error instanceof ApiError && error.reason === KEY_HOST_GONE) return;
      throw error;
    }
  }

  async #saved(account: string): Promise<boolean> {
    return (await this.#deps.accounts()).some((saved) => saved.id === account);
  }

  /** Each pick's vault title: from the account's kept list in `lists`, else from one `vaults` call. */
  async #vaultTitles(
    control: Control,
    account: string,
    lists: ReadonlyMap<string, KeptList>,
    picks: ReadonlyArray<{ vaultId: string }>,
    wait: Wait,
  ): Promise<Map<string, string>> {
    const titles = new Map<string, string>();
    const kept = lists.get(account);
    if (kept !== undefined && this.#deps.now() - kept.at < BOOK_LIST_FRESH_MS) {
      for (const item of kept.items) titles.set(item.vaultId, item.vault);
    }
    if (picks.every((pick) => titles.has(pick.vaultId))) return titles;
    const answer = await this.#ask(control, { op: 'vaults', account }, 'vaults', wait);
    if (answer === null) throw ApiError.notFound(NO_ACCOUNT);
    if (typeof answer === 'string') throw codeError(answer);
    for (const vault of answer.vaults) titles.set(vault.id, vault.title);
    if (!picks.every((pick) => titles.has(pick.vaultId))) throw codeError('not-found');
    return titles;
  }

  /** An item that is not a login, as one `describe` reads it; a login answers 400, a code its route error. */
  async #keyItem(
    control: Control,
    account: string,
    vaultId: string,
    itemId: string,
    wait: Wait,
  ): Promise<ReplyOf<'item'>['item']> {
    const answer = await this.#ask(control, { op: 'describe', account, vaultId, itemId }, 'item', wait);
    if (answer === null) throw ApiError.notFound(NO_ACCOUNT);
    if (typeof answer === 'string') throw codeError(answer);
    const { item } = answer;
    if (item.vaultId !== vaultId || item.itemId !== itemId) throw codeError('failed');
    if (item.category === 'login') throw ApiError.badRequest('A login holds no API key.');
    return item;
  }

  /**
   * The reply of kind `kind`, or the code it failed with; no answer before the wait is over is `timed-out`. Null, with
   * no call, for an account no longer saved: 1Password may ask to sign in to it again.
   */
  async #ask<K extends 'items' | 'usernames' | 'vaults' | 'item'>(
    control: Control,
    request: Extract<OnePasswordHelperRequest, { op: 'items' | 'usernames' | 'vaults' | 'describe' }>,
    kind: K,
    wait: Wait,
  ): Promise<ReplyOf<K> | OnePasswordHelperCode | null> {
    if (wait.ended()) return 'timed-out';
    if (!(await this.#saved(request.account))) return null;
    if (wait.ended()) return 'timed-out';
    const answered = control(request).then(
      (value): ReplyOf<K> | OnePasswordHelperCode => {
        const reply = readHelperReply(value);
        if (reply === null) return 'failed';
        if (reply.kind === 'code') return reply.code;
        return reply.kind === kind ? (reply as ReplyOf<K>) : 'failed';
      },
      (): OnePasswordHelperCode => 'failed',
    );
    return Promise.race([answered, wait.over]);
  }
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function onlyKeys(record: Record<string, unknown>, allowed: readonly string[]): void {
  for (const key of Object.keys(record)) {
    if (!allowed.includes(key)) throw ApiError.badRequest('Unknown field.');
  }
}

/** `POST /api/onepassword/book`: `{account, picks}`, each pick `{vaultId, itemId}`, nothing else. */
export function bookAddInput(body: unknown): BookAddInput {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  onlyKeys(body, ['account', 'picks']);
  if (!isAccountText(body.account)) throw ApiError.badRequest('Name the 1Password account.');
  const raw = body.picks;
  if (!Array.isArray(raw) || raw.length === 0) throw ApiError.badRequest('Pick at least one item.');
  if (raw.length > BOOK_PICKS_MAX) throw ApiError.badRequest(`Pick at most ${BOOK_PICKS_MAX} items at once.`);
  const picks = raw.map((pick: unknown) => {
    if (!isPlainObject(pick)) throw ApiError.badRequest('Each pick must be an object.');
    onlyKeys(pick, ['vaultId', 'itemId']);
    if (!isBookItemId(pick.vaultId) || !isBookItemId(pick.itemId)) throw ApiError.badRequest('That item is not valid.');
    return { vaultId: pick.vaultId, itemId: pick.itemId };
  });
  return { account: body.account, picks };
}

/**
 * `POST /api/onepassword/book/usernames`: `{account, items}`, 1 to {@link BOOK_USERNAMES_MAX} items, each `{vaultId,
 * itemId}`, nothing else.
 */
export function bookUsernamesInput(body: unknown): BookUsernamesInput {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  onlyKeys(body, ['account', 'items']);
  if (!isAccountText(body.account)) throw ApiError.badRequest('Name the 1Password account.');
  const raw = body.items;
  if (!Array.isArray(raw) || raw.length === 0) throw ApiError.badRequest('Name at least one item.');
  if (raw.length > BOOK_USERNAMES_MAX) throw ApiError.badRequest(`Name at most ${BOOK_USERNAMES_MAX} items at once.`);
  const items = raw.map((item: unknown) => {
    if (!isPlainObject(item)) throw ApiError.badRequest('Each item must be an object.');
    onlyKeys(item, ['vaultId', 'itemId']);
    if (!isBookItemId(item.vaultId) || !isBookItemId(item.itemId)) throw ApiError.badRequest('That item is not valid.');
    return { vaultId: item.vaultId, itemId: item.itemId };
  });
  return { account: body.account, items };
}

/** `PUT /api/onepassword/book/settings`: `peek` and `agents`, each optional, each a boolean. */
export function bookSettingsInput(body: unknown): BookSettingsInput {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  onlyKeys(body, ['peek', 'agents']);
  const input: BookSettingsInput = {};
  for (const key of ['peek', 'agents'] as const) {
    const value = body[key];
    if (value === undefined) continue;
    if (typeof value !== 'boolean') throw ApiError.badRequest('A switch is true or false.');
    input[key] = value;
  }
  return input;
}

/** `GET /api/onepassword/book/candidates`: exactly `?kind=logins` or `?kind=keys`. */
export function bookCandidatesKind(query: URLSearchParams): Kind {
  const keys = [...query.keys()];
  const kind = query.get('kind');
  if (keys.length !== 1 || keys[0] !== 'kind' || (kind !== 'logins' && kind !== 'keys')) {
    throw ApiError.badRequest('Ask for kind=logins or kind=keys.');
  }
  return kind;
}

/** `GET /api/onepassword/book/fields`: exactly `?account=&vaultId=&itemId=`, each once. */
export function bookFieldsQuery(query: URLSearchParams): { account: string; vaultId: string; itemId: string } {
  const keys = [...query.keys()];
  const names = ['account', 'vaultId', 'itemId'];
  if (keys.length !== names.length || !names.every((name) => keys.includes(name))) {
    throw ApiError.badRequest('Name the account, the vault and the item.');
  }
  const account = query.get('account');
  const vaultId = query.get('vaultId');
  const itemId = query.get('itemId');
  if (!isAccountText(account)) throw ApiError.badRequest('Name the 1Password account.');
  if (!isBookItemId(vaultId) || !isBookItemId(itemId)) throw ApiError.badRequest('That item is not valid.');
  return { account, vaultId, itemId };
}

function keyUseInput(value: unknown): BookKeyUse {
  if (!isPlainObject(value)) throw ApiError.badRequest('Say what the key is for.');
  if (value.kind === 'provider') {
    onlyKeys(value, ['kind', 'provider']);
    if (!isKeyedProvider(value.provider)) throw ApiError.badRequest('That provider does not take a key.');
    return { kind: 'provider', provider: value.provider };
  }
  if (value.kind === 'remote') {
    onlyKeys(value, ['kind', 'hostId']);
    if (!isBookItemId(value.hostId)) throw ApiError.badRequest('That host is not valid.');
    return { kind: 'remote', hostId: value.hostId };
  }
  throw ApiError.badRequest('Say what the key is for.');
}

/** `POST /api/onepassword/book/keys`: `{account, vaultId, itemId, sectionId, fieldId, use}`, nothing else. */
export function bookKeyAddInput(body: unknown): BookKeyAddInput {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  onlyKeys(body, ['account', 'vaultId', 'itemId', 'sectionId', 'fieldId', 'use']);
  const { account, vaultId, itemId, sectionId, fieldId } = body;
  if (!isAccountText(account)) throw ApiError.badRequest('Name the 1Password account.');
  if (!isBookItemId(vaultId) || !isBookItemId(itemId)) throw ApiError.badRequest('That item is not valid.');
  if ((sectionId !== null && !isBookItemId(sectionId)) || !isBookItemId(fieldId)) {
    throw ApiError.badRequest('That field is not valid.');
  }
  return { account, vaultId, itemId, sectionId, fieldId, use: keyUseInput(body.use) };
}

/** `DELETE /api/onepassword/book/:id`. */
export function bookIdParam(value: string | undefined): string {
  if (!isBookId(value)) throw ApiError.notFound(NO_LOGIN);
  return value;
}

/** `DELETE /api/onepassword/book/keys/:id`. */
export function bookKeyIdParam(value: string | undefined): string {
  if (!isBookId(value)) throw ApiError.notFound(NO_KEY);
  return value;
}
