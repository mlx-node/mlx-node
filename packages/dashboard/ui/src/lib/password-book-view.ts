/** Pure rules of the Password book: the Integrations row's link line, the page's rows and the Add panel's list. */

import type { ActiveRemoteConnection, SavedRemoteHost } from '../../../src/remote/types.js';
import { fill } from './chat-strings';
import { INTEGRATIONS } from './integrations-strings';
import {
  BOOK_KEYS_MAX,
  BOOK_LOGINS_MAX,
  BOOK_PICKS_MAX,
  BOOK_USERNAMES_MAX,
  type BookAddInput,
  type BookCandidate,
  type BookCandidates,
  type BookKey,
  type BookKeyAddInput,
  type BookLoginView,
  type BookMethods,
  type BookUsernames,
  type BookUsernamesInput,
  type OnePasswordHelperCode,
  type OnePasswordHelperField,
  type PasswordBookState,
} from './onepassword-types';
import type { HostOs } from './platform';
import { PROVIDERS } from './providers-strings';
import type { KeyedProviderId } from './providers-types';
import { formatHostPort } from './remote';

const OP = INTEGRATIONS.onePassword;
const BOOK = INTEGRATIONS.book;

function countText(count: number, one: string, many: string): string | null {
  if (count === 0) return null;
  return count === 1 ? one : fill(many, { count });
}

/** What the row's link says after "Password book": "6 logins, 2 API keys", a part with no item left out, or Empty. */
export function bookLinkLine(state: PasswordBookState): string {
  const logins = countText(state.logins.length, BOOK.oneLogin, BOOK.manyLogins);
  const keys = countText(state.keys.length, BOOK.oneKey, BOOK.manyKeys);
  if (logins !== null && keys !== null) return fill(BOOK.countsJoin, { logins, keys });
  return logins ?? keys ?? BOOK.emptyLine;
}

/** The tile's letter: the title's first character in upper case, `?` for an empty title. */
export function titleLetter(title: string): string {
  for (const char of title.trim()) {
    for (const upper of char.toUpperCase()) return upper;
  }
  return '?';
}

/** The methods a login has, as chips in board order. */
export function methodChips(methods: BookMethods): string[] {
  const chips: string[] = [];
  if (methods.password) chips.push(BOOK.methods.password);
  if (methods.otp) chips.push(BOOK.methods.otp);
  if (methods.passkey) chips.push(BOOK.methods.passkey);
  return chips;
}

/** A method chip's tooltip: the Passkey chip says the system window signs in, and on macOS that it cannot yet. */
export function chipTooltip(chip: string, os: HostOs): string | null {
  if (chip !== BOOK.methods.passkey) return null;
  return os === 'mac' ? BOOK.passkeyTipMac : BOOK.passkeyTip;
}

export interface LoginRowModel {
  letter: string;
  title: string;
  username: string | null;
  /** "{host} · {vault}"; a login that cannot fill shows its host with `http://`; with no host, the vault alone. */
  line: string;
  /** The login has websites and none of them can fill: the "Not https: no fill" chip. */
  warn: boolean;
  chips: string[];
}

export function loginRowModel(login: BookLoginView): LoginRowModel {
  const warn = !login.https;
  // With `https` false every readable website is plain http on a host that is not loopback, the first one included.
  const host = login.host === null ? null : warn ? fill(BOOK.httpHost, { host: login.host }) : login.host;
  return {
    letter: titleLetter(login.title),
    title: login.title,
    username: login.username,
    line: host === null ? login.vault : fill(BOOK.hostLine, { host, vault: login.vault }),
    warn,
    chips: methodChips(login.methods),
  };
}

/** The Logins card's note: only while agents may ask. */
export function loginsNote(state: PasswordBookState): string | null {
  return state.settings.agents ? BOOK.loginsNote : null;
}

/** What Remove of a 1Password account says it does, with the book items it drops: its logins and its API keys. */
export function accountRemoveNote(state: PasswordBookState | undefined, account: string): string {
  const mine = (entry: { account: string }): boolean => entry.account === account;
  const count = state === undefined ? 0 : state.logins.filter(mine).length + state.keys.filter(mine).length;
  if (count === 0) return OP.removeNote;
  return `${OP.removeNote} ${count === 1 ? OP.removeBookOne : fill(OP.removeBookMany, { n: count })}`;
}

/** One pick's identity across accounts. */
export function pickKey(account: string, vaultId: string, itemId: string): string {
  return JSON.stringify([account, vaultId, itemId]);
}

export interface CandidateRow extends BookCandidate {
  account: string;
  key: string;
  /** The pick's name for a screen reader: "Add {title}", with the username when the login has one. */
  label: string;
  /** The vault's title, or "In the book". */
  note: string;
  /** A login in the book: shown checked and off. An API key item stays open, for another of its fields. */
  disabled: boolean;
}

export interface CandidateGroup {
  account: string;
  /** The account's label when the panel lists more than one account; null for one. */
  group: string | null;
  /** Why the account listed nothing; null when it answered. */
  error: OnePasswordHelperCode | null;
  rows: CandidateRow[];
  /** Under the rows: 1Password did not give the usernames the panel asked for. Null otherwise. */
  usernamesNote: string | null;
}

function matches(item: BookCandidate, query: string): boolean {
  if (query === '') return true;
  return [item.title, item.username ?? '', item.host ?? ''].some((text) => text.toLowerCase().includes(query));
}

function pickLabel(item: BookCandidate): string {
  return item.username === null
    ? fill(BOOK.addItem, { title: item.title })
    : fill(BOOK.addItemUser, { title: item.title, username: item.username });
}

/**
 * The panel's list: one group per account in order, the rows whose title, username or host holds the query,
 * case-blind. `unread` names the accounts whose usernames 1Password did not give.
 */
export function candidateRows(
  candidates: BookCandidates,
  query: string,
  unread: ReadonlySet<string> = new Set(),
): CandidateGroup[] {
  const wanted = query.trim().toLowerCase();
  const many = candidates.accounts.length > 1;
  return candidates.accounts.map((entry) => ({
    account: entry.account,
    group: many ? entry.label : null,
    error: entry.error,
    usernamesNote: entry.error === null && unread.has(entry.account) ? BOOK.usernamesNote : null,
    rows: entry.items
      .filter((item) => matches(item, wanted))
      .map((item) => ({
        ...item,
        account: entry.account,
        key: pickKey(entry.account, item.vaultId, item.itemId),
        label: pickLabel(item),
        note: item.inBook ? BOOK.inBook : item.vault,
        disabled: item.inBook && candidates.kind === 'logins',
      })),
  }));
}

/**
 * The rows of one account that two rows would show alike without a username: two or more of them share a title
 * (case-blind, trimmed) or the host of their first website.
 */
function lookAlikes(items: readonly BookCandidate[]): BookCandidate[] {
  const counts = new Map<string, number>();
  const keysOf = (item: BookCandidate): string[] => [
    `title:${item.title.trim().toLowerCase()}`,
    ...(item.host === null ? [] : [`host:${item.host}`]),
  ];
  for (const item of items) {
    for (const key of keysOf(item)) counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return items.filter((item) => keysOf(item).some((key) => (counts.get(key) ?? 0) > 1));
}

/**
 * The usernames the Add panel asks for once its logins list is shown: one call per account that listed, for its rows
 * that look alike, at most {@link BOOK_USERNAMES_MAX} in list order. None for the API keys list.
 */
export function usernameAsks(candidates: BookCandidates): BookUsernamesInput[] {
  if (candidates.kind !== 'logins') return [];
  const asks: BookUsernamesInput[] = [];
  for (const entry of candidates.accounts) {
    if (entry.error !== null) continue;
    const items = lookAlikes(entry.items)
      .slice(0, BOOK_USERNAMES_MAX)
      .map((item) => ({ vaultId: item.vaultId, itemId: item.itemId }));
    if (items.length > 0) asks.push({ account: entry.account, items });
  }
  return asks;
}

/** The list with the usernames 1Password gave for `account`'s rows; every other row as it was. */
export function withUsernames(candidates: BookCandidates, account: string, answer: BookUsernames): BookCandidates {
  const read = new Map(answer.usernames.map((one) => [pickKey(account, one.vaultId, one.itemId), one.username]));
  if (read.size === 0) return candidates;
  return {
    ...candidates,
    accounts: candidates.accounts.map((entry) =>
      entry.account !== account
        ? entry
        : {
            ...entry,
            items: entry.items.map((item) => {
              const username = read.get(pickKey(account, item.vaultId, item.itemId));
              return username === undefined ? item : { ...item, username };
            }),
          },
    ),
  };
}

/** The picks that are still offered and not in the book: a list read again keeps only those. */
export function keptPicks(candidates: BookCandidates, selected: ReadonlySet<string>): Set<string> {
  const kept = new Set<string>();
  for (const entry of candidates.accounts) {
    for (const item of entry.items) {
      const key = pickKey(entry.account, item.vaultId, item.itemId);
      if (!item.inBook && selected.has(key)) kept.add(key);
    }
  }
  return kept;
}

/** The primary button of the panel: "Add 2", or "Add" with nothing picked. */
export function addCount(selected: ReadonlySet<string>): string {
  return selected.size === 0 ? BOOK.addNone : fill(BOOK.addCount, { n: selected.size });
}

/** The Add calls for the picks: one per account in list order, at most {@link BOOK_PICKS_MAX} picks each. */
export function bookAddInputs(candidates: BookCandidates, selected: ReadonlySet<string>): BookAddInput[] {
  const inputs: BookAddInput[] = [];
  for (const entry of candidates.accounts) {
    const picks = entry.items
      .filter((item) => !item.inBook && selected.has(pickKey(entry.account, item.vaultId, item.itemId)))
      .map((item) => ({ vaultId: item.vaultId, itemId: item.itemId }));
    for (let at = 0; at < picks.length; at += BOOK_PICKS_MAX) {
      inputs.push({ account: entry.account, picks: picks.slice(at, at + BOOK_PICKS_MAX) });
    }
  }
  return inputs;
}

const LINES = BOOK.codeLines;

/** The line each code has of its own; null for one the caller says in its own words. */
const CODE_LINES: Readonly<Record<OnePasswordHelperCode, string | null>> = {
  'link-off': OP.linkOff,
  channel: LINES.lostLink,
  expired: LINES.lostLink,
  'rate-limited': LINES.rateLimited,
  refused: LINES.refused,
  'not-allowed': LINES.refused,
  busy: LINES.busy,
  'timed-out': LINES.timedOut,
  'not-found': null,
  'not-for-site': null,
  'not-https': null,
  'no-field': null,
  unchanged: null,
  failed: null,
};

/** Why an account listed nothing, by its code: never 1Password's own text. */
export function candidateErrorText(code: OnePasswordHelperCode): string {
  return CODE_LINES[code] ?? LINES.listFailed;
}

/** The secondary line under a code's text: "Code: timed-out". */
export function codeLine(code: OnePasswordHelperCode): string {
  return fill(BOOK.codeLine, { code });
}

const HELPER_CODES: Readonly<Record<OnePasswordHelperCode, true>> = {
  'link-off': true,
  channel: true,
  expired: true,
  'rate-limited': true,
  refused: true,
  'not-found': true,
  'not-for-site': true,
  'not-https': true,
  'no-field': true,
  'not-allowed': true,
  unchanged: true,
  busy: true,
  'timed-out': true,
  failed: true,
};
const HELPER_CODE_SET: ReadonlySet<string> = new Set(Object.keys(HELPER_CODES));

function isHelperCode(text: string): text is OnePasswordHelperCode {
  return HELPER_CODE_SET.has(text);
}

/** A route's reason as a helper code; null for any other reason. */
function reasonCode(reason: string | undefined): OnePasswordHelperCode | null {
  return reason !== undefined && isHelperCode(reason) ? reason : null;
}

/** A failed list or item read as the panel shows it: its line, and the code under it when the reason is one. */
export interface FailedRead {
  text: string;
  /** "Code: {code}"; null when the reason is not a helper code. */
  code: string | null;
}

/** Why the whole list failed, from the route's reason: its code's line, else that 1Password could not list. */
export function listFailure(reason: string | undefined): FailedRead {
  const code = reasonCode(reason);
  return code === null
    ? { text: LINES.listFailed, code: null }
    : { text: candidateErrorText(code), code: codeLine(code) };
}

/** Why an item's fields were not read, from the route's reason: its code's line, else that 1Password could not read. */
export function fieldsFailure(reason: string | undefined): FailedRead {
  const code = reasonCode(reason);
  return code === null
    ? { text: LINES.fieldsFailed, code: null }
    : { text: CODE_LINES[code] ?? LINES.fieldsFailed, code: codeLine(code) };
}

/** Why an Add failed, from the route's reason: the book is full, an item is gone, a code's own line, or the failure. */
export function addErrorText(reason: string | undefined): string {
  if (reason === 'onepassword-book-full') return fill(BOOK.full, { max: BOOK_LOGINS_MAX });
  if (reason === 'not-found') return BOOK.notFound;
  const code = reasonCode(reason);
  return (code === null ? null : CODE_LINES[code]) ?? BOOK.addFailed;
}

/** What the Add panel does once its Adds end. */
export interface AddEnd {
  /** The book to show: the last Add that landed. */
  show: PasswordBookState | null;
  /** Why an Add failed, for a toast. */
  toast: string | null;
  /** Read the list again, so what landed reads "In the book". */
  relist: boolean;
  /** Close the panel. */
  close: boolean;
}

/**
 * The end of the Add panel's Adds. `open`: the panel that sent them is still open; one closed meanwhile closes
 * nothing, since the panel open now is a later one. `sameHost`: no host switch meanwhile; an old host's answer is
 * dropped. `failed`: the route's reason, when an Add failed.
 */
export function addEnd(end: {
  open: boolean;
  sameHost: boolean;
  last: PasswordBookState | null;
  failed: { reason: string | undefined } | null;
}): AddEnd {
  if (!end.sameHost) return { show: null, toast: null, relist: false, close: false };
  if (end.failed !== null) {
    return {
      show: end.last,
      toast: addErrorText(end.failed.reason),
      relist: end.open && end.last !== null,
      close: false,
    };
  }
  return { show: end.last, toast: null, relist: false, close: end.open };
}

// ── API keys ─────────────────────────────────────────────────────────────────────────────────────────────────────

/** The web search providers a key may serve, in the Web Search page's order. */
export const KEY_PROVIDERS: readonly KeyedProviderId[] = ['exa', 'deepseek', 'brave', 'firecrawl'];

export interface KeyRowModel {
  /** "Exa search key", or "Remote bearer token". */
  label: string;
  /** A server key's server, " · {name}", shown after the label; null for a web search key or a server not listed. */
  server: string | null;
  /**
   * "{vault} › {item} › {field}"; a field with no title shows its id. A server key's line starts with where the server
   * is, so two servers of one name read apart.
   */
  line: string;
  /** "Web search", or "Remote". */
  group: string;
  /** The key in its More button and its Remove question: a server key's label with the server's name and endpoint. */
  name: string;
}

/** Where a linked key lives in 1Password: "Personal › Exa API › credential". */
export function keyPath(key: BookKey): string {
  return fill(BOOK.keyPath, { vault: key.vault, item: key.item, field: key.field === '' ? key.fieldId : key.field });
}

/** Where a saved mlx serve server is, the text Settings, Remote shows: its base URL, else its host and port. */
export function serverEndpoint(host: Pick<SavedRemoteHost, 'baseUrl' | 'host' | 'port'>): string {
  return host.baseUrl ?? formatHostPort(host.host, host.port);
}

/** `hosts` are the saved servers, to name the one a server key serves. */
export function keyRowModel(key: BookKey, hosts: readonly SavedRemoteHost[] = []): KeyRowModel {
  const path = keyPath(key);
  if (key.use.kind === 'provider') {
    const label = BOOK.keyLabels[key.use.provider];
    return { label, server: null, line: path, group: BOOK.keyGroupSearch, name: label };
  }
  const { hostId } = key.use;
  const host = tokenHosts(hosts).find((one) => one.hostId === hostId);
  const label = BOOK.keyLabelRemote;
  if (host === undefined) return { label, server: null, line: path, group: BOOK.keyGroupRemote, name: label };
  const endpoint = serverEndpoint(host);
  return {
    label,
    server: fill(BOOK.keyServer, { server: host.name }),
    line: fill(BOOK.keyServerLine, { endpoint, path }),
    group: BOOK.keyGroupRemote,
    name: fill(BOOK.keyServerName, { label, server: host.name, endpoint }),
  };
}

/**
 * What Remove of a key says Portato stops doing with it. `active` is the remote connection now: one up to the key's
 * server keeps the token it connected with until it disconnects.
 */
export function keyRemoveNote(key: BookKey, active: Pick<ActiveRemoteConnection, 'mode' | 'hostId'> | null): string {
  if (key.use.kind === 'provider') return BOOK.keyRemoveNote;
  const live = active !== null && active.mode === 'remote-engine' && active.hostId === key.use.hostId;
  return live ? BOOK.keyRemoveNoteRemoteLive : BOOK.keyRemoveNoteRemote;
}

/** The book key whose value is a saved server's bearer token, or null. */
export function remoteKey(state: PasswordBookState, hostId: string): BookKey | null {
  return state.keys.find((key) => key.use.kind === 'remote' && key.use.hostId === hostId) ?? null;
}

/** Settings, Remote: the part of a saved server's line that says its token comes from 1Password; null for none. */
export function hostTokenNote(host: Pick<SavedRemoteHost, 'tokenLink'>): string | null {
  return host.tokenLink === null ? null : BOOK.tokenFromOnePassword;
}

/** The book key a provider uses, or null. */
export function providerKey(state: PasswordBookState, provider: KeyedProviderId): BookKey | null {
  return state.keys.find((key) => key.use.kind === 'provider' && key.use.provider === provider) ?? null;
}

/** Where the key of each linked web search provider lives in 1Password, for the Web Search page. */
export function linkedPaths(state: PasswordBookState): Map<KeyedProviderId, string> {
  const paths = new Map<KeyedProviderId, string>();
  for (const provider of KEY_PROVIDERS) {
    const key = providerKey(state, provider);
    if (key !== null) paths.set(provider, keyPath(key));
  }
  return paths;
}

/** One field of a key item as an option: its value names the field's section and id. */
export function keyFieldValue(field: Pick<OnePasswordHelperField, 'sectionId' | 'id'>): string {
  return JSON.stringify([field.sectionId, field.id]);
}

export interface KeyOption {
  value: string;
  title: string;
  note: string;
  disabled: boolean;
}

/** The fields of a key item, as "Pick the field that holds the key" lists them: title (or id) and kind. */
export function keyFieldOptions(fields: readonly OnePasswordHelperField[]): KeyOption[] {
  return fields.map((field) => ({
    value: keyFieldValue(field),
    title: field.title === '' ? field.id : field.title,
    note: BOOK.fieldKinds[field.type],
    disabled: false,
  }));
}

/** The field picked at first: the first concealed one, else the first; '' with none. */
export function defaultKeyField(fields: readonly OnePasswordHelperField[]): string {
  const first = fields.find((field) => field.type === 'concealed') ?? fields[0];
  return first === undefined ? '' : keyFieldValue(first);
}

const HOST_USE_PREFIX = 'remote:';

/** A saved server as a "Use it for" value; a provider's value is its id, which never starts so. */
export function hostUseValue(hostId: string): string {
  return `${HOST_USE_PREFIX}${hostId}`;
}

/** The saved servers a key may serve: mlx serve ones, whose bearer token Portato sends. */
function tokenHosts(hosts: readonly SavedRemoteHost[]): SavedRemoteHost[] {
  return hosts.filter((host) => host.kind === 'mlx-serve');
}

/**
 * "Use it for": each web search provider, then each saved mlx serve server by name, with where it is; each off when
 * another key from 1Password already serves it.
 */
export function keyUseOptions(
  state: PasswordBookState | undefined,
  hosts: readonly SavedRemoteHost[] = [],
): KeyOption[] {
  const providers = KEY_PROVIDERS.map((provider) => {
    const taken = state !== undefined && providerKey(state, provider) !== null;
    return { value: provider, title: PROVIDERS.names[provider], note: taken ? BOOK.useTaken : '', disabled: taken };
  });
  const servers = tokenHosts(hosts).map((host) => {
    const taken = state !== undefined && remoteKey(state, host.hostId) !== null;
    return {
      value: hostUseValue(host.hostId),
      title: host.name,
      note: fill(BOOK.useServerNote, { endpoint: serverEndpoint(host), note: taken ? BOOK.useTaken : BOOK.useServer }),
      disabled: taken,
    };
  });
  return [...providers, ...servers];
}

/** The use a "Use it for" value names: a provider, or one of `hosts` that takes a token; null for anything else. */
function keyUse(use: string, hosts: readonly SavedRemoteHost[]): BookKeyAddInput['use'] | null {
  if (use.startsWith(HOST_USE_PREFIX)) {
    const hostId = use.slice(HOST_USE_PREFIX.length);
    return tokenHosts(hosts).some((host) => host.hostId === hostId) ? { kind: 'remote', hostId } : null;
  }
  const provider = KEY_PROVIDERS.find((one) => one === use);
  return provider === undefined ? null : { kind: 'provider', provider };
}

/** The Add of one key, or null until an item, one of its fields and a use are picked. */
export function keyAddInput(
  item: { account: string; vaultId: string; itemId: string } | null,
  fields: readonly OnePasswordHelperField[],
  field: string,
  use: string,
  hosts: readonly SavedRemoteHost[] = [],
): BookKeyAddInput | null {
  if (item === null) return null;
  const picked = fields.find((one) => keyFieldValue(one) === field);
  const keyFor = keyUse(use, hosts);
  if (picked === undefined || keyFor === null) return null;
  return {
    account: item.account,
    vaultId: item.vaultId,
    itemId: item.itemId,
    sectionId: picked.sectionId,
    fieldId: picked.id,
    use: keyFor,
  };
}

/** Why the Add of a key failed, from the route's reason. */
export function keyAddErrorText(reason: string | undefined): string {
  if (reason === 'onepassword-key-in-use') return BOOK.keyInUse;
  if (reason === 'onepassword-keys-full') return fill(BOOK.keysFull, { max: BOOK_KEYS_MAX });
  if (reason === 'not-found') return BOOK.keyNotFound;
  if (reason === 'no-field') return BOOK.keyNoField;
  if (reason === 'onepassword-host-gone') return BOOK.keyHostGone;
  const code = reasonCode(reason);
  return (code === null ? null : CODE_LINES[code]) ?? BOOK.keyAddFailed;
}

/**
 * Where the focus goes when the Remove dialog closes: on Keep, back to the More button of the row that opened it; after
 * a removal, to Add from 1Password; with Add off (no account connected), to the page, never to a disabled button.
 */
export function removeFocus(removed: boolean, openerShown: boolean, addEnabled: boolean): 'opener' | 'add' | 'page' {
  if (!removed && openerShown) return 'opener';
  return addEnabled ? 'add' : 'page';
}
