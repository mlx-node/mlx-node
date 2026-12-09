/**
 * The 1Password helper's rules, apart from the process: one SDK client per account, kept for the life of the
 * process, because 1Password's approval holds per process and account. Every SDK call, `createClient` included, runs
 * in one queue across all accounts and ops, one at a time; a queued op whose deadline passed is answered `timed-out`
 * without reaching 1Password. A Connect while one waits or runs for the same account joins it, so presses in a row ask
 * 1Password once. Forget does not wait in the queue: an op of the account asked before it starts no SDK call after it,
 * and is answered `timed-out`. So is an op that writes nothing once MAIN cancels it; a Connect several calls joined,
 * once each of them was cancelled. A write never reads its cancel.
 *
 * Connect probes with one `vaults.list()` and may answer with the SDK's text. Every other op answers an error with a
 * code only. Only `reveal-login`, `reveal-code` and `make-login`, which MAIN alone may send, return a login value: the
 * reveals only for an origin one of the item's websites fills, checked here on the item just read, and `make-login` the
 * password 1Password made for the login it saved. `create-login` and `update-password` write a password MAIN sends and
 * answer without it; the item 1Password answers a write with is dropped unread past its ids. Once 1Password was asked
 * to save, a write answers `lost` unless its error shows nothing was saved, so MAIN never runs it again.
 * `resolve-key`, which the Control Panel may send, returns one field of an item that is not a login, never a one-time
 * code field. `items` lists with `vaults.list` and `items.list` only, so every username in it is null; `usernames`
 * reads the logins it names whole with `items.getAll` and keeps only their usernames, for at most
 * {@link USERNAMES_BUDGET_MS}. Nothing is logged.
 */

import { helperCode, sdkErrorName, type SdkErrorClasses } from './codes.js';
import {
  isHelperId,
  isHelperSecret,
  MAKE_RECIPE,
  PASSWORD_UPDATE_ENABLED,
  readHelperCall,
  readHelperCancel,
  type HelperAnswer,
  type HelperAutofill,
  type HelperCategory,
  type HelperCode,
  type HelperField,
  type HelperItem,
  type HelperItemInfo,
  type HelperItemPlace,
  type HelperReply,
  type HelperRequest,
  type HelperUsername,
  type HelperVault,
  type HelperWebsite,
} from './protocol.js';
import { siteOrigin, siteVerdict } from './site-match.js';

/** The SDK's `ItemListFilter`. */
export interface HelperItemListFilter {
  type: 'ByState';
  content: { active: boolean; archived: boolean };
}

/**
 * As much of the SDK's `Client` as the helper uses. Answers are read field by field, so they stay `unknown`; so do the
 * item `create` and `put` take, which {@link newLoginParams} and the item `get` read give.
 */
export interface HelperClient {
  vaults: { list(): Promise<unknown> };
  items: {
    list(vaultId: string, filter: HelperItemListFilter): Promise<unknown>;
    get(vaultId: string, itemId: string): Promise<unknown>;
    /** The SDK's `ItemsGetAllResponse`: `{individualResponses}`, each `{content}` (an item) or `{error}`. */
    getAll(vaultId: string, itemIds: string[]): Promise<unknown>;
    create(params: unknown): Promise<unknown>;
    put(item: unknown): Promise<unknown>;
  };
}

/** The SDK's `PasswordRecipe` of type `Random`. */
export interface HelperPasswordRecipe {
  type: 'Random';
  parameters: { length: number; includeDigits: boolean; includeSymbols: boolean };
}

/** As much of `@1password/sdk` as the helper uses; `Auth` is its `DesktopAuth`. */
export interface HelperSdk<Auth> extends SdkErrorClasses {
  createClient: (config: { auth: Auth; integrationName: string; integrationVersion: string }) => Promise<HelperClient>;
  DesktopAuth: new (accountName: string) => Auth;
  /** `generatePassword` is static and synchronous; it needs no client. */
  Secrets: { generatePassword(recipe: HelperPasswordRecipe): { password: string } };
}

export interface HelperDeps<Auth> {
  /** Loads the SDK on first use; its library loads only inside `createClient`. */
  loadSdk: () => Promise<HelperSdk<Auth>>;
  /** The app version, sent to 1Password as the integration's version. */
  integrationVersion: string;
  /** Epoch ms, compared with each call's deadline. */
  now(): number;
  /** Whether `update-password` writes; {@link PASSWORD_UPDATE_ENABLED} unless a test turns it on. */
  passwordUpdate?: boolean;
}

/** The name 1Password shows in its approval window. */
export const INTEGRATION_NAME = 'Portato';

/** An SDK message is cut here before it leaves the helper. */
export const MESSAGE_MAX = 300;

/** Ops queued or running at once; one more is answered `busy`. */
export const QUEUE_MAX = 16;
export const ITEMS_MAX = 5000;
/** One `items.getAll` reads at most this many items. */
export const GET_ALL_MAX = 100;
/**
 * A `usernames` op starts no SDK call once this long passed since its first, by {@link HelperDeps.now}; the items not
 * read by then are left out of its answer. A call already asked is waited for, never left running: the queue holds one
 * SDK call at a time.
 */
export const USERNAMES_BUDGET_MS = 15_000;
export const WEBSITES_MAX = 20;
export const TITLE_MAX = 256;
/** A longer website is dropped, not cut: a cut address would match another site. */
export const URL_MAX = 2048;

const ACTIVE: HelperItemListFilter = { type: 'ByState', content: { active: true, archived: false } };

const CATEGORIES: ReadonlyMap<string, HelperCategory> = new Map([
  ['Login', 'login'],
  ['Password', 'password'],
  ['ApiCredentials', 'api'],
  ['SecureNote', 'note'],
  ['Server', 'server'],
  ['Database', 'database'],
]);

/** An autofill rule this table does not know reads as `never`, so it can never widen a fill. */
const AUTOFILL: ReadonlyMap<string, HelperAutofill> = new Map([
  ['AnywhereOnWebsite', 'anywhere'],
  ['ExactDomain', 'exact'],
  ['Never', 'never'],
]);

const FIELD_TYPES: ReadonlyMap<string, HelperField['type']> = new Map([
  ['Text', 'text'],
  ['Concealed', 'concealed'],
  ['Email', 'email'],
  ['Url', 'url'],
]);

const USERNAME_TITLES: readonly string[] = ['username', 'email', 'e-mail', 'user name', 'login'];

/** One field of an SDK item, as the helper reads it. `sectionId` is null for a built-in field. */
export interface LoginField {
  id: string;
  title: string;
  sectionId: string | null;
  fieldType: string;
}

interface ItemFieldRead extends LoginField {
  value: string;
  /** The SDK's `ItemFieldDetails`; a one-time code field's current code is in it. */
  details: unknown;
}

export interface LoginParts<F extends LoginField> {
  username: F | null;
  password: F | null;
  totp: F | null;
}

const isPlainText = (field: LoginField): boolean => field.fieldType === 'Text' || field.fieldType === 'Email';

/**
 * Where a login keeps its username, password and one-time code. The built-in ids come first; an item made by hand
 * may hold them in unsectioned fields named for what they are. A username is a Text or Email field whatever its id,
 * because its text is sent on to the book and the page.
 */
export function loginParts<F extends LoginField>(item: { fields: readonly F[] }): LoginParts<F> {
  const { fields } = item;
  const username =
    fields.find((field) => field.id === 'username' && isPlainText(field)) ??
    fields.find(
      (field) => field.sectionId === null && isPlainText(field) && USERNAME_TITLES.includes(field.title.toLowerCase()),
    );
  const password =
    fields.find((field) => field.id === 'password' && field.fieldType === 'Concealed') ??
    fields.find(
      (field) =>
        field.sectionId === null && field.fieldType === 'Concealed' && field.title.toLowerCase() === 'password',
    );
  const totp = fields.find((field) => field.fieldType === 'Totp');
  return { username: username ?? null, password: password ?? null, totp: totp ?? null };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function listOf(value: unknown): unknown[] {
  if (!Array.isArray(value)) throw new TypeError('The SDK answered a list with something else.');
  return value;
}

function title(value: unknown): string {
  return typeof value === 'string' ? value.slice(0, TITLE_MAX) : '';
}

function readVaults(value: unknown): HelperVault[] {
  const vaults: HelperVault[] = [];
  for (const vault of listOf(value)) {
    if (!isRecord(vault) || !isHelperId(vault.id)) continue;
    vaults.push({ id: vault.id, title: title(vault.title), personal: vault.vaultType === 'personal' });
  }
  return vaults;
}

/**
 * Whether a website names a user or a password before its host, read as written or, as the site matcher reads one with
 * no scheme, with `https://` in front. Such a website never fills, and its password would reach the book and the page.
 */
function carriesSignIn(url: string): boolean {
  const text = url.trim();
  for (const read of [URL.parse(text), URL.parse(`https://${text}`)]) {
    if (read !== null && (read.username !== '' || read.password !== '')) return true;
  }
  return false;
}

/**
 * An item's websites, each as its origin: a path, query or fragment may hold a token, and no rule reads them. A website
 * that is not http(s) can never fill and is dropped.
 */
function readWebsites(value: unknown): HelperWebsite[] {
  const websites: HelperWebsite[] = [];
  if (!Array.isArray(value)) return websites;
  for (const site of value) {
    if (websites.length >= WEBSITES_MAX) break;
    if (!isRecord(site) || typeof site.url !== 'string' || site.url === '' || site.url.length > URL_MAX) continue;
    if (carriesSignIn(site.url)) continue;
    const origin = siteOrigin(site.url);
    if (origin === null) continue;
    const autofill = typeof site.autofillBehavior === 'string' ? AUTOFILL.get(site.autofillBehavior) : undefined;
    websites.push({ url: origin, autofill: autofill ?? 'never' });
  }
  return websites;
}

function categoryOf(value: unknown): HelperCategory | undefined {
  return typeof value === 'string' ? CATEGORIES.get(value) : undefined;
}

function readOverview(value: unknown, vault: HelperVault): HelperItem | null {
  if (!isRecord(value) || !isHelperId(value.id)) return null;
  const category = categoryOf(value.category);
  if (category === undefined) return null;
  return {
    vaultId: vault.id,
    vault: vault.title,
    itemId: value.id,
    title: title(value.title),
    category,
    websites: readWebsites(value.websites),
    username: null,
  };
}

function readFields(value: unknown): ItemFieldRead[] {
  const fields: ItemFieldRead[] = [];
  if (!Array.isArray(value)) return fields;
  for (const field of value) {
    if (!isRecord(field) || typeof field.id !== 'string' || typeof field.fieldType !== 'string') continue;
    fields.push({
      id: field.id,
      title: typeof field.title === 'string' ? field.title : '',
      sectionId: typeof field.sectionId === 'string' && field.sectionId !== '' ? field.sectionId : null,
      fieldType: field.fieldType,
      value: typeof field.value === 'string' ? field.value : '',
      details: field.details,
    });
  }
  return fields;
}

/**
 * A login's username as the book and the page get it, cut to {@link TITLE_MAX}; null for none, an empty one, or one
 * whose whole text is the value of a concealed field of the item (an import can put the password there).
 */
function usernameOf(fields: readonly ItemFieldRead[]): string | null {
  const { username } = loginParts({ fields });
  if (username === null || username.value === '') return null;
  const { value } = username;
  if (fields.some((field) => field.fieldType === 'Concealed' && field.value === value)) return null;
  return value.slice(0, TITLE_MAX);
}

function fieldInfo(field: ItemFieldRead): HelperField {
  return {
    id: field.id,
    sectionId: field.sectionId,
    title: title(field.title),
    type: FIELD_TYPES.get(field.fieldType) ?? 'other',
  };
}

const code = (value: HelperCode): HelperReply => ({ kind: 'code', code: value });

/** The answer to a write 1Password may have saved: MAIN never runs it again on its own. */
const lost = (): HelperReply => ({ kind: 'lost' });

/** Codes of an error that shows a write never ran: 1Password was not reachable, or turned the call away. */
const NOT_WRITTEN: ReadonlySet<HelperCode> = new Set<HelperCode>(['link-off', 'expired', 'rate-limited']);

/**
 * An item's notes, which the SDK keeps in `notes` apart from its fields (a Secure Note's text is there), as the one
 * unsectioned field `describe` lists and `resolve-key` reads. 1Password's own id for them; a field of the item with
 * that id and no section comes first.
 */
export const NOTES_FIELD = { id: 'notesPlain', title: 'notes' } as const;

/** The item's notes as a key field: null when they are empty or a field of the item has their place. */
function notesField(value: Record<string, unknown>, fields: readonly ItemFieldRead[]): ItemFieldRead | null {
  if (typeof value.notes !== 'string' || value.notes === '') return null;
  if (fields.some((field) => field.id === NOTES_FIELD.id && field.sectionId === null)) return null;
  return {
    id: NOTES_FIELD.id,
    title: NOTES_FIELD.title,
    sectionId: null,
    fieldType: 'Concealed',
    value: value.notes,
    details: null,
  };
}

/** What `describe` may say of an item: its parts and kinds, never a value. */
function describeItem(value: unknown, vaultId: string, itemId: string): HelperReply {
  if (!isRecord(value)) throw new TypeError('The SDK answered an item with something else.');
  const category = categoryOf(value.category);
  if (category === undefined) return code('not-allowed');
  const fields = readFields(value.fields);
  const parts = loginParts({ fields });
  const login = category === 'login';
  const notes = login ? null : notesField(value, fields);
  const item: HelperItemInfo = {
    vaultId,
    itemId,
    title: title(value.title),
    category,
    websites: readWebsites(value.websites),
    username: login ? usernameOf(fields) : null,
    methods: {
      password: parts.password !== null && parts.password.value !== '',
      otp: parts.totp !== null && parts.totp.value !== '',
    },
    fields: login
      ? []
      : [...fields, ...(notes === null ? [] : [notes])]
          .filter(
            (field) =>
              field.fieldType !== 'Totp' &&
              isHelperId(field.id) &&
              (field.sectionId === null || isHelperId(field.sectionId)),
          )
          .map(fieldInfo),
  };
  return { kind: 'item', item };
}

/**
 * The username of item `itemId` as 1Password answered it whole (`items.get`, or one of `items.getAll`): null for none
 * and for an item that is not a login; undefined when the answer is not that item. The rest of the item, its password
 * and one-time code included, is dropped here.
 */
function usernameIn(value: unknown, itemId: string): string | null | undefined {
  if (!isRecord(value) || value.id !== itemId) return undefined;
  return categoryOf(value.category) === 'login' ? usernameOf(readFields(value.fields)) : null;
}

/**
 * The usernames one `items.getAll` answer holds, by item id: one for each id of `asked`, null for an item it answered
 * with an error or left out. Null for an answer that is not a list of responses.
 */
function readUsernames(value: unknown, asked: readonly string[]): Map<string, string | null> | null {
  if (!isRecord(value) || !Array.isArray(value.individualResponses)) return null;
  const usernames = new Map<string, string | null>();
  for (const response of value.individualResponses) {
    if (!isRecord(response) || !isRecord(response.content)) continue;
    const { id } = response.content;
    if (typeof id !== 'string' || !asked.includes(id) || usernames.has(id)) continue;
    const username = usernameIn(response.content, id);
    if (username !== undefined) usernames.set(id, username);
  }
  for (const id of asked) if (!usernames.has(id)) usernames.set(id, null);
  return usernames;
}

/** Codes that show the session with 1Password ended: a `usernames` read that gets one answers it, with no usernames. */
const SESSION_CODES: ReadonlySet<HelperCode> = new Set<HelperCode>(['link-off', 'expired', 'channel']);

/** The items a `usernames` op names, each once: by vault, in the order each vault and item first comes. */
function placesByVault(places: readonly HelperItemPlace[]): Map<string, string[]> {
  const vaults = new Map<string, string[]>();
  for (const { vaultId, itemId } of places) {
    const ids = vaults.get(vaultId);
    if (ids === undefined) vaults.set(vaultId, [itemId]);
    else if (!ids.includes(itemId)) ids.push(itemId);
  }
  return vaults;
}

/**
 * A login's fields, read for a fill: only when the item is a login and one of its websites fills `origin`. Anything
 * else is the code the fill is refused with.
 */
function fillableLogin(value: unknown, origin: string): ItemFieldRead[] | HelperCode {
  if (!isRecord(value)) throw new TypeError('The SDK answered an item with something else.');
  if (categoryOf(value.category) !== 'login') return 'not-allowed';
  if (siteVerdict(readWebsites(value.websites), origin) !== 'match') return 'not-for-site';
  return readFields(value.fields);
}

function revealLogin(value: unknown, origin: string): HelperReply {
  const fields = fillableLogin(value, origin);
  if (typeof fields === 'string') return code(fields);
  const { username, password } = loginParts({ fields });
  if (password === null || password.value === '') return code('no-field');
  return {
    kind: 'login-secret',
    username: username === null || username.value === '' ? null : username.value,
    password: password.value,
  };
}

/** The one-time code field's code as 1Password computed it now (`details.content.code` of an `Otp` detail). */
function revealCode(value: unknown, origin: string): HelperReply {
  const fields = fillableLogin(value, origin);
  if (typeof fields === 'string') return code(fields);
  const { totp } = loginParts({ fields });
  const details = totp !== null && isRecord(totp.details) && totp.details.type === 'Otp' ? totp.details.content : null;
  if (!isRecord(details)) return code('no-field');
  if (typeof details.errorMessage === 'string' && details.errorMessage !== '') return code('failed');
  return typeof details.code === 'string' && details.code !== ''
    ? { kind: 'code-secret', code: details.code }
    : code('no-field');
}

/**
 * One field of an item that is not a login, by its section and id: an API key. A login, an item of a category Portato
 * does not use, and a one-time code field are refused; an empty field, or none at that place, is `no-field`.
 */
function resolveKey(value: unknown, sectionId: string | null, fieldId: string): HelperReply {
  if (!isRecord(value)) throw new TypeError('The SDK answered an item with something else.');
  const category = categoryOf(value.category);
  if (category === undefined || category === 'login') return code('not-allowed');
  const fields = readFields(value.fields);
  const notes = notesField(value, fields);
  const field = [...fields, ...(notes === null ? [] : [notes])].find(
    (one) => one.id === fieldId && one.sectionId === sectionId,
  );
  if (field === undefined) return code('no-field');
  if (field.fieldType === 'Totp') return code('not-allowed');
  if (field.value === '') return code('no-field');
  return isHelperSecret(field.value) ? { kind: 'key-secret', value: field.value } : code('not-allowed');
}

/** What `items.create` gets for a new login: its username and password, and `url` filling anywhere on that site. */
export function newLoginParams(login: {
  vaultId: string;
  title: string;
  username: string | null;
  password: string;
  url: string;
}): unknown {
  return {
    category: 'Login',
    vaultId: login.vaultId,
    title: login.title,
    fields: [
      { id: 'username', title: 'username', fieldType: 'Text', value: login.username ?? '' },
      { id: 'password', title: 'password', fieldType: 'Concealed', value: login.password },
    ],
    websites: [{ url: login.url, label: 'website', autofillBehavior: 'AnywhereOnWebsite' }],
  };
}

/** The vault a new login goes to: the one named, or the personal vault for null; null when 1Password lists neither. */
function vaultOf(listed: unknown, vaultId: string | null): HelperVault | null {
  const vaults = readVaults(listed);
  return vaults.find((vault) => (vaultId === null ? vault.personal : vault.id === vaultId)) ?? null;
}

/** The raw field of an item read that `field` was read from. */
function isFieldOf(raw: unknown, field: ItemFieldRead): raw is Record<string, unknown> {
  if (!isRecord(raw) || raw.id !== field.id || raw.fieldType !== field.fieldType) return false;
  const section = typeof raw.sectionId === 'string' && raw.sectionId !== '' ? raw.sectionId : null;
  return section === field.sectionId;
}

/**
 * The item `get` read, with its password field set to `password`, for `put`; every other part as read. A code when it
 * is not a login that fills `origin`, has no password field, or already holds `password`.
 */
function withPassword(value: unknown, origin: string, password: string): Record<string, unknown> | HelperCode {
  const fields = fillableLogin(value, origin);
  if (typeof fields === 'string') return fields;
  const field = loginParts({ fields }).password;
  if (field === null) return 'no-field';
  if (field.value === password) return 'unchanged';
  const item = value as Record<string, unknown>;
  const raw = Array.isArray(item.fields) ? item.fields : [];
  return { ...item, fields: raw.map((one: unknown) => (isFieldOf(one, field) ? { ...one, value: password } : one)) };
}

/**
 * Thrown in an op whose account was forgotten after it was asked, or whose caller cancelled it: it answers `timed-out`,
 * before its next SDK call.
 */
class Ended extends Error {}

function sdkError(sdk: SdkErrorClasses | null, error: unknown): HelperReply {
  // The Connect probe reads no value, and the owner must read these texts to fill the outcome table, so its text goes
  // to the page. Every other op answers a code.
  const message = error instanceof Error ? error.message : String(error);
  return { kind: 'sdk-error', name: sdkErrorName(sdk, error), message: message.slice(0, MESSAGE_MAX) };
}

/** A Connect and the calls waiting for it; a call with no cancel never leaves. */
interface Joined {
  run: Promise<HelperReply>;
  callers: number;
  stop: AbortController;
}

export interface OnePasswordHelper {
  /**
   * `deadline` is epoch ms: an op still queued then is answered `timed-out`. So is an op that writes nothing whose
   * `cancel` aborted before its next SDK call. Never rejects.
   */
  handle(request: HelperRequest, deadline: number, cancel?: AbortSignal): Promise<HelperReply>;
  /** The accounts with a client: for tests. */
  accounts(): string[];
}

export function createOnePasswordHelper<Auth>(deps: HelperDeps<Auth>): OnePasswordHelper {
  let sdk: HelperSdk<Auth> | null = null;
  let loading: Promise<HelperSdk<Auth>> | null = null;
  const clients = new Map<string, HelperClient>();
  /** The Connect queued or running for each account, which another Connect for it joins while one of its calls waits. */
  const connects = new Map<string, Joined>();
  /** Forgets per account, so an op asked before a Forget starts no SDK call after it and keeps no client. */
  const forgets = new Map<string, number>();
  let tail: Promise<unknown> = Promise.resolve();
  let queued = 0;

  const generation = (account: string): number => forgets.get(account) ?? 0;

  /** Whether an op asked at `asked` must start no SDK call more: `account` was forgotten since, or `cancel` aborted. */
  const ended = (account: string, asked: number, cancel?: AbortSignal): boolean =>
    generation(account) !== asked || cancel?.aborted === true;

  /** Throws {@link Ended} when {@link ended}. */
  const live = (account: string, asked: number, cancel?: AbortSignal): void => {
    if (ended(account, asked, cancel)) throw new Ended();
  };

  const load = (): Promise<HelperSdk<Auth>> => {
    loading ??= deps.loadSdk().then(
      (loaded) => {
        sdk = loaded;
        return loaded;
      },
      (error: unknown) => {
        loading = null;
        throw error;
      },
    );
    return loading;
  };

  const clientFor = async (account: string, asked: number, cancel?: AbortSignal): Promise<HelperClient> => {
    const kept = clients.get(account);
    if (kept !== undefined) return kept;
    const loaded = await load();
    live(account, asked, cancel);
    const made = await loaded.createClient({
      auth: new loaded.DesktopAuth(account),
      integrationName: INTEGRATION_NAME,
      integrationVersion: deps.integrationVersion,
    });
    // Not `cancel`: the client a cancelled call made is kept, so the next call asks for no second approval.
    live(account, asked);
    clients.set(account, made);
    return made;
  };

  const drop = (account: string, client: HelperClient | undefined): void => {
    if (client !== undefined && clients.get(account) === client) clients.delete(account);
  };

  /** A failed op's code; a broken channel also drops the client that saw it. */
  const failure = (account: string, client: HelperClient | undefined, error: unknown): HelperCode => {
    if (error instanceof Ended) return 'timed-out';
    const answer = helperCode(sdk, error);
    if (answer === 'channel') drop(account, client);
    return answer;
  };

  /**
   * Asks 1Password to save (`items.create`, `items.put`) and answers what `read` makes of its answer. Once it was
   * asked, every outcome that does not show it saved nothing is `lost`: an answer `read` cannot use (null), a broken
   * channel, an error the helper cannot name.
   */
  const write = async (
    account: string,
    client: HelperClient,
    save: () => Promise<unknown>,
    read: (saved: unknown) => HelperReply | null,
  ): Promise<HelperReply> => {
    let saved: unknown;
    try {
      saved = await save();
    } catch (error) {
      const answer = failure(account, client, error);
      return NOT_WRITTEN.has(answer) ? code(answer) : lost();
    }
    return read(saved) ?? lost();
  };

  const enqueue = (deadline: number, task: () => Promise<HelperReply>, cancel?: AbortSignal): Promise<HelperReply> => {
    if (queued >= QUEUE_MAX) return Promise.resolve(code('busy'));
    queued += 1;
    const run = tail.then(async (): Promise<HelperReply> => {
      try {
        return deadline < deps.now() || cancel?.aborted === true ? code('timed-out') : await task();
      } catch {
        return code('failed');
      } finally {
        queued -= 1;
      }
    });
    tail = run;
    return run;
  };

  /** One more call waits for `joined`; once every call that waits for it was cancelled, it stops and none joins it. */
  const join = (account: string, joined: Joined, cancel: AbortSignal | undefined): void => {
    joined.callers += 1;
    cancel?.addEventListener(
      'abort',
      () => {
        joined.callers -= 1;
        if (joined.callers > 0) return;
        joined.stop.abort();
        if (connects.get(account) === joined) connects.delete(account);
      },
      { once: true },
    );
  };

  const connect = async (account: string, asked: number, cancel: AbortSignal): Promise<HelperReply> => {
    let client: HelperClient | undefined;
    try {
      client = await clientFor(account, asked, cancel);
      live(account, asked, cancel);
      await client.vaults.list();
      return { kind: 'ok' };
    } catch (error) {
      if (error instanceof Ended) return code('timed-out');
      // A client that failed its probe is not trusted again: the next call makes a new one.
      drop(account, client);
      return sdkError(sdk, error);
    }
  };

  const vaults = async (account: string, asked: number, cancel?: AbortSignal): Promise<HelperReply> => {
    let client: HelperClient | undefined;
    try {
      client = await clientFor(account, asked, cancel);
      live(account, asked, cancel);
      return { kind: 'vaults', vaults: readVaults(await client.vaults.list()) };
    } catch (error) {
      return code(failure(account, client, error));
    }
  };

  const items = async (
    account: string,
    kind: 'logins' | 'keys',
    asked: number,
    cancel?: AbortSignal,
  ): Promise<HelperReply> => {
    let client: HelperClient | undefined;
    try {
      client = await clientFor(account, asked, cancel);
      live(account, asked, cancel);
      const found: HelperItem[] = [];
      for (const vault of readVaults(await client.vaults.list())) {
        if (found.length >= ITEMS_MAX) break;
        live(account, asked, cancel);
        for (const overview of listOf(await client.items.list(vault.id, ACTIVE))) {
          if (found.length >= ITEMS_MAX) break;
          const item = readOverview(overview, vault);
          if (item !== null && (item.category === 'login') === (kind === 'logins')) found.push(item);
        }
      }
      return { kind: 'items', items: found };
    } catch (error) {
      return code(failure(account, client, error));
    }
  };

  /**
   * The usernames of the items `places` names: read whole with `items.getAll`, by vault, {@link GET_ALL_MAX} a call,
   * and cut to the username. No SDK call starts once {@link USERNAMES_BUDGET_MS} passed since the first. A code in
   * {@link SESSION_CODES} is the answer; `rate-limited` ends the reads, and the answer holds what was read. Any other
   * `getAll` failure, or an answer that is not a list of responses, reads the items left one by one with `items.get`,
   * where one that fails has none.
   */
  const usernames = async (
    account: string,
    places: readonly HelperItemPlace[],
    asked: number,
    cancel?: AbortSignal,
  ): Promise<HelperReply> => {
    let client: HelperClient | undefined;
    try {
      client = await clientFor(account, asked, cancel);
    } catch (error) {
      return code(failure(account, client, error));
    }
    const reader = client;
    const started = deps.now();
    const inTime = (): boolean => deps.now() - started < USERNAMES_BUDGET_MS;
    const vaults = placesByVault(places);
    /** By vault, then by item id. */
    const read = new Map<string, Map<string, string | null>>();
    const keep = (vaultId: string, itemId: string, username: string | null): void => {
      const kept = read.get(vaultId);
      if (kept === undefined) read.set(vaultId, new Map([[itemId, username]]));
      else kept.set(itemId, username);
    };
    const answer = (): HelperReply => {
      const found: HelperUsername[] = [];
      for (const [vaultId, ids] of vaults) {
        for (const itemId of ids) {
          const username = read.get(vaultId)?.get(itemId);
          if (username !== undefined) found.push({ vaultId, itemId, username });
        }
      }
      return { kind: 'usernames', usernames: found };
    };
    let whole = true;
    for (const [vaultId, ids] of vaults) {
      for (let at = 0; at < ids.length && whole; at += GET_ALL_MAX) {
        if (ended(account, asked, cancel)) return code('timed-out');
        if (!inTime()) return answer();
        const chunk = ids.slice(at, at + GET_ALL_MAX);
        let got: unknown;
        try {
          got = await reader.items.getAll(vaultId, chunk);
        } catch (error) {
          const failed = failure(account, reader, error);
          if (SESSION_CODES.has(failed)) return code(failed);
          if (failed === 'rate-limited') return answer();
          whole = false;
          break;
        }
        const found = readUsernames(got, chunk);
        if (found === null) whole = false;
        else for (const [itemId, username] of found) keep(vaultId, itemId, username);
      }
      if (!whole) break;
    }
    if (whole) return answer();
    for (const [vaultId, ids] of vaults) {
      for (const itemId of ids) {
        if (read.get(vaultId)?.has(itemId) === true) continue;
        if (ended(account, asked, cancel)) return code('timed-out');
        if (!inTime()) return answer();
        let item: unknown;
        try {
          item = await reader.items.get(vaultId, itemId);
        } catch (error) {
          const failed = failure(account, reader, error);
          if (SESSION_CODES.has(failed)) return code(failed);
          if (failed === 'rate-limited') return answer();
          keep(vaultId, itemId, null);
          continue;
        }
        keep(vaultId, itemId, usernameIn(item, itemId) ?? null);
      }
    }
    return answer();
  };

  /** After a `failed` read: whether the vault or the item is gone, asked once each. */
  const gone = async (client: HelperClient, vaultId: string, itemId: string): Promise<boolean> => {
    try {
      if (!readVaults(await client.vaults.list()).some((vault) => vault.id === vaultId)) return true;
      const listed = listOf(await client.items.list(vaultId, ACTIVE));
      return !listed.some((overview) => isRecord(overview) && overview.id === itemId);
    } catch {
      return false;
    }
  };

  /**
   * Reads one item and answers what `read` makes of it; a failed read is told apart from a gone item. A `cancel` that
   * came while 1Password made the client answers `timed-out` with no read; one that came during the read asks nothing
   * more.
   */
  const withItem = async (
    account: string,
    vaultId: string,
    itemId: string,
    asked: number,
    read: (item: unknown, client: HelperClient) => HelperReply | Promise<HelperReply>,
    cancel?: AbortSignal,
  ): Promise<HelperReply> => {
    let client: HelperClient | undefined;
    try {
      client = await clientFor(account, asked, cancel);
      if (cancel?.aborted === true) return code('timed-out');
      return await read(await client.items.get(vaultId, itemId), client);
    } catch (error) {
      const answer = failure(account, client, error);
      if (answer !== 'failed' || client === undefined) return code(answer);
      if (ended(account, asked, cancel)) return code('timed-out');
      return code((await gone(client, vaultId, itemId)) ? 'not-found' : 'failed');
    }
  };

  /**
   * Saves a new login in `vaultId` (the personal vault for null) and answers its place. For `make-login` 1Password makes
   * the password, which only `made` carries back, to MAIN. The item `create` answers is read for its id and dropped.
   */
  const createLogin = async (
    request: Extract<HelperRequest, { op: 'create-login' | 'make-login' }>,
    asked: number,
  ): Promise<HelperReply> => {
    const { account, title, username, url } = request;
    let client: HelperClient | undefined;
    let vault: HelperVault | null;
    let password: string;
    try {
      client = await clientFor(account, asked);
      vault = vaultOf(await client.vaults.list(), request.vaultId);
      if (vault === null) return code('not-found');
      if (request.op === 'create-login') {
        password = request.password;
      } else {
        const made: unknown = (await load()).Secrets.generatePassword(MAKE_RECIPE);
        if (!isRecord(made) || !isHelperSecret(made.password)) return code('failed');
        password = made.password;
      }
      live(account, asked);
    } catch (error) {
      return code(failure(account, client, error));
    }
    const saving = client;
    const place = vault;
    const params = newLoginParams({ vaultId: place.id, title, username, password, url });
    return write(
      account,
      saving,
      () => saving.items.create(params),
      (created) => {
        if (!isRecord(created) || !isHelperId(created.id)) return null;
        const at = { vaultId: place.id, itemId: created.id, vault: place.title };
        return request.op === 'create-login' ? { kind: 'created', ...at } : { kind: 'made', ...at, password };
      },
    );
  };

  return {
    handle(request: HelperRequest, deadline: number, cancel?: AbortSignal): Promise<HelperReply> {
      // MAIN answers it from launchd.
      if (request.op === 'switch') return Promise.resolve(code('failed'));
      const { account } = request;
      const asked = generation(account);
      switch (request.op) {
        // MAIN answers it from its own record.
        case 'status':
          return Promise.resolve(code('failed'));
        case 'forget':
          forgets.set(account, asked + 1);
          clients.delete(account);
          // A Connect asked from now on must not join one asked before: that one answers `timed-out`.
          connects.delete(account);
          return Promise.resolve({ kind: 'ok' });
        case 'connect': {
          if (cancel?.aborted === true) return Promise.resolve(code('timed-out'));
          let joined = connects.get(account);
          if (joined === undefined) {
            const stop = new AbortController();
            const made: Joined = {
              run: enqueue(deadline, () => connect(account, asked, stop.signal), stop.signal),
              callers: 0,
              stop,
            };
            connects.set(account, made);
            void made.run.then(() => {
              if (connects.get(account) === made) connects.delete(account);
            });
            joined = made;
          }
          join(account, joined, cancel);
          return joined.run;
        }
        case 'vaults':
          return enqueue(deadline, () => vaults(account, asked, cancel), cancel);
        case 'items':
          return enqueue(deadline, () => items(account, request.kind, asked, cancel), cancel);
        case 'usernames': {
          const places = request.items;
          return enqueue(deadline, () => usernames(account, places, asked, cancel), cancel);
        }
        case 'describe': {
          const { vaultId, itemId } = request;
          return enqueue(
            deadline,
            () => withItem(account, vaultId, itemId, asked, (item) => describeItem(item, vaultId, itemId), cancel),
            cancel,
          );
        }
        case 'resolve-key': {
          const { vaultId, itemId, sectionId, fieldId } = request;
          return enqueue(
            deadline,
            () => withItem(account, vaultId, itemId, asked, (item) => resolveKey(item, sectionId, fieldId), cancel),
            cancel,
          );
        }
        case 'reveal-login':
        case 'reveal-code': {
          const { vaultId, itemId, origin } = request;
          const reveal = request.op === 'reveal-login' ? revealLogin : revealCode;
          return enqueue(
            deadline,
            () => withItem(account, vaultId, itemId, asked, (item) => reveal(item, origin), cancel),
            cancel,
          );
        }
        case 'create-login':
        case 'make-login':
          return enqueue(deadline, () => createLogin(request, asked));
        case 'update-password': {
          if (!(deps.passwordUpdate ?? PASSWORD_UPDATE_ENABLED)) return Promise.resolve(code('not-allowed'));
          const { vaultId, itemId, password, origin } = request;
          return enqueue(deadline, () =>
            withItem(account, vaultId, itemId, asked, async (item, client) => {
              const next = withPassword(item, origin, password);
              if (typeof next === 'string') return code(next);
              if (generation(account) !== asked) return code('timed-out');
              return write(
                account,
                client,
                () => client.items.put(next),
                () => ({ kind: 'ok' }),
              );
            }),
          );
        }
      }
    },
    accounts(): string[] {
      return [...clients.keys()];
    },
  };
}

/**
 * The helper's end of MAIN's channel: each call runs in `helper` and its answer goes to `send`; a cancel aborts the
 * call it names while that call has not answered. Anything else is dropped.
 */
export function helperPort(
  helper: OnePasswordHelper,
  send: (answer: HelperAnswer) => void,
): (message: unknown) => void {
  const running = new Map<number, AbortController>();
  return (message) => {
    const cancel = readHelperCancel(message);
    if (cancel !== null) {
      running.get(cancel)?.abort();
      return;
    }
    const call = readHelperCall(message);
    if (call === null) return;
    const controller = new AbortController();
    running.set(call.id, controller);
    void helper.handle(call.request, call.deadline, controller.signal).then((reply) => {
      running.delete(call.id);
      send({ id: call.id, reply });
    });
  };
}
