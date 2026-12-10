/**
 * The calls MAIN sends the 1Password helper. The relay ops and their replies are a structural copy of
 * `@mlx-node/dashboard`'s `OnePasswordHelperRequest` / `OnePasswordHelperReply` (pinned equal by type in
 * `__test__/onepassword-helper.test.ts`), so MAIN imports nothing from the dashboard. The ops only MAIN may send, and
 * the replies that carry a login value, have no dashboard copy. The one relay reply that carries a value is
 * `key-secret`, a linked API key, which MAIN lets back only for `resolve-key`. Electron-free.
 */

/** Set by MAIN in the helper's environment: the app version 1Password shows beside the integration's name. */
export const INTEGRATION_VERSION_ENV = 'MLX_ONEPASSWORD_INTEGRATION_VERSION';

/** An account id is 1 to 128 characters with no control character, as the dashboard checks it. */
export const HELPER_ACCOUNT_MAX = 128;
/** A vault, item, section or field id: 1 to 128 characters with no control character. */
export const HELPER_ID_MAX = 128;
export const HELPER_ORIGIN_MAX = 2048;

/** Every answer except Connect's says what went wrong with one of these, never with SDK text. */
export type HelperCode =
  | 'link-off'
  | 'channel'
  | 'expired'
  | 'rate-limited'
  | 'refused'
  | 'not-found'
  | 'not-for-site'
  | 'not-https'
  | 'no-field'
  | 'not-allowed'
  | 'unchanged'
  | 'busy'
  | 'timed-out'
  | 'failed';

const HELPER_CODES: Readonly<Record<HelperCode, true>> = {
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

export function isHelperCode(value: unknown): value is HelperCode {
  return typeof value === 'string' && Object.hasOwn(HELPER_CODES, value);
}

export type HelperAutofill = 'anywhere' | 'exact' | 'never';

export interface HelperWebsite {
  url: string;
  autofill: HelperAutofill;
}

export type HelperCategory = 'login' | 'password' | 'api' | 'note' | 'server' | 'database';

export interface HelperVault {
  id: string;
  title: string;
  personal: boolean;
}

export interface HelperItem {
  vaultId: string;
  /** The vault's title. */
  vault: string;
  itemId: string;
  title: string;
  category: HelperCategory;
  websites: HelperWebsite[];
  /** Always null: a list reads no item whole. A login's username comes from the `usernames` op. */
  username: null;
}

/** Where one item lives: what the `usernames` op asks for. */
export interface HelperItemPlace {
  vaultId: string;
  itemId: string;
}

/** A login's username as the `usernames` op read it; null for none, an item that is not a login, or a failed read. */
export interface HelperUsername {
  vaultId: string;
  itemId: string;
  username: string | null;
}

/** One `usernames` op asks for 1 to this many items. */
export const USERNAMES_MAX = 300;

/** A field's place and kind; never its value, and never a one-time code field. */
export interface HelperField {
  id: string;
  sectionId: string | null;
  title: string;
  type: 'text' | 'concealed' | 'email' | 'url' | 'other';
}

export interface HelperItemInfo {
  vaultId: string;
  itemId: string;
  title: string;
  category: HelperCategory;
  websites: HelperWebsite[];
  /** Logins only. */
  username: string | null;
  methods: { password: boolean; otp: boolean };
  /** Items other than logins only; `[]` for a login. */
  fields: HelperField[];
}

/**
 * The ops the Control Panel may send through MAIN. `usernames` reads the logins it names whole and answers only their
 * usernames. `resolve-key` reads one field of an item that is not a login, and never a one-time code field: an API key
 * the Password book links to a provider. A null section is a built-in field. MAIN answers `status` and `switch` itself
 * and never posts them to the helper; `switch` names no account.
 */
export type RelayRequest =
  | { op: 'switch' }
  | { op: 'status'; account: string }
  | { op: 'connect'; account: string }
  | { op: 'forget'; account: string }
  | { op: 'vaults'; account: string }
  | { op: 'items'; account: string; kind: 'logins' | 'keys' }
  | { op: 'usernames'; account: string; items: HelperItemPlace[] }
  | { op: 'describe'; account: string; vaultId: string; itemId: string }
  | { op: 'resolve-key'; account: string; vaultId: string; itemId: string; sectionId: string | null; fieldId: string };

/**
 * The ops only MAIN may send. `reveal-login` and `reveal-code` read a login's password or its current one-time code,
 * and only for an `origin` one of the item's websites may fill. `create-login` saves a password typed in Peek as a new
 * login, `update-password` writes it into a login that fills `origin`, and `make-login` has 1Password make a password
 * and saves it as a new login. A null vault is the account's personal vault.
 */
export type MainOnlyRequest =
  | { op: 'reveal-login'; account: string; vaultId: string; itemId: string; origin: string }
  | { op: 'reveal-code'; account: string; vaultId: string; itemId: string; origin: string }
  | {
      op: 'create-login';
      account: string;
      vaultId: string | null;
      title: string;
      username: string | null;
      password: string;
      url: string;
    }
  | { op: 'update-password'; account: string; vaultId: string; itemId: string; password: string; origin: string }
  | { op: 'make-login'; account: string; vaultId: string | null; title: string; username: string | null; url: string };

/** Every op the helper takes. */
export type HelperRequest = RelayRequest | MainOnlyRequest;

export type HelperSdkErrorName = 'DesktopSessionExpired' | 'RateLimitExceeded' | 'AuthExpired';

/**
 * Whether the 1Password app runs, and whether its "Integrate with 1Password SDKs" switch is on, as MAIN reads them from
 * launchd with no prompt. `unknown` when MAIN cannot tell: not macOS, the read failed, or 1Password is closed (its
 * switch then publishes nothing either way).
 */
export interface HelperSwitch {
  app: 'running' | 'closed' | 'unknown';
  sdk: 'on' | 'off' | 'unknown';
}

/** The replies that may cross the relay to the Control Panel. */
export type RelayReply =
  /** `switch` only: MAIN's own read of the switch. */
  | { kind: 'switch'; app: HelperSwitch['app']; sdk: HelperSwitch['sdk'] }
  /** `status` only: when 1Password last answered a call of the account in the helper running now; null for none. */
  | { kind: 'status'; okAt: number | null }
  | { kind: 'ok' }
  /** Connect only: the SDK's text is shown so the owner can fill the outcome table. */
  | { kind: 'sdk-error'; name: HelperSdkErrorName | null; message: string }
  /** MAIN's own fixed words: the helper stopped, never started, or the app quits. */
  | { kind: 'stopped'; message: string }
  | { kind: 'code'; code: HelperCode }
  | { kind: 'vaults'; vaults: HelperVault[] }
  | { kind: 'items'; items: HelperItem[] }
  /** `usernames` only: the items it read, each once, by vault; an item not read in time is left out. */
  | { kind: 'usernames'; usernames: HelperUsername[] }
  | { kind: 'item'; item: HelperItemInfo }
  /** `resolve-key` only: the field's value. */
  | { kind: 'key-secret'; value: string };

/**
 * The replies to the ops only MAIN may send: MAIN reads them and never passes them on. `created` names the login
 * `create-login` saved; `made` the one `make-login` saved, with the password 1Password made. `lost` answers a
 * `create-login`, `update-password` or `make-login` 1Password may have saved: the helper host's own answer to one it
 * posted to a helper that went before it answered (exited, retired, the app quits), or the helper's once 1Password was
 * asked to save and its outcome does not show nothing was saved.
 */
export type MainOnlyReply =
  | { kind: 'login-secret'; username: string | null; password: string }
  | { kind: 'code-secret'; code: string }
  | { kind: 'created'; vaultId: string; itemId: string; vault: string }
  | { kind: 'made'; vaultId: string; itemId: string; vault: string; password: string }
  | { kind: 'lost' };

export type HelperReply = RelayReply | MainOnlyReply;

/** The password "Make a strong password" asks 1Password for. */
export const MAKE_RECIPE = {
  type: 'Random',
  parameters: { length: 20, includeDigits: true, includeSymbols: true },
} as const;

/**
 * Whether `update-password` writes. Off until the owner checked on a throwaway item that `items.put` keeps a passkey
 * and the password history; the Control Panel keeps a copy (`PASSWORD_UPDATE_ENABLED` in its `peek-types.ts`).
 */
export const PASSWORD_UPDATE_ENABLED = false;

/** A password `create-login` or `update-password` takes, and a key `resolve-key` answers, is 1 to this many characters. */
export const HELPER_SECRET_MAX = 4096;
/** An item title or a username `create-login` and `make-login` take is 1 to this many characters. */
export const HELPER_TEXT_MAX = 256;

/**
 * The reply kinds MAIN passes back to the Control Panel for each relay op. Any other reply becomes
 * `{kind: 'code', code: 'failed'}` in MAIN, so a value-carrying reply can never cross the relay.
 */
export const RELAY_REPLY_KINDS: { readonly [Op in RelayRequest['op']]: readonly RelayReply['kind'][] } = {
  switch: ['switch', 'stopped'],
  status: ['status', 'stopped'],
  connect: ['ok', 'sdk-error', 'stopped', 'code'],
  forget: ['ok', 'stopped', 'code'],
  vaults: ['vaults', 'stopped', 'code'],
  items: ['items', 'stopped', 'code'],
  usernames: ['usernames', 'stopped', 'code'],
  describe: ['item', 'stopped', 'code'],
  'resolve-key': ['key-secret', 'stopped', 'code'],
};

/** Every op only MAIN may send, keyed so a new one cannot be left out; the relay refuses each. */
export const MAIN_ONLY_OPS: { readonly [Op in MainOnlyRequest['op']]: true } = {
  'reveal-login': true,
  'reveal-code': true,
  'create-login': true,
  'update-password': true,
  'make-login': true,
};

/** Every reply kind of the MAIN-only ops, keyed the same way; none may be in a {@link RELAY_REPLY_KINDS} list. */
export const MAIN_ONLY_REPLY_KINDS: { readonly [Kind in MainOnlyReply['kind']]: true } = {
  'login-secret': true,
  'code-secret': true,
  created: true,
  made: true,
  lost: true,
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** `reply` when its kind is one {@link RELAY_REPLY_KINDS} lists for `op`; `{kind: 'code', code: 'failed'}` otherwise. */
export function relayReply(op: RelayRequest['op'], reply: unknown): unknown {
  const kinds: readonly unknown[] = RELAY_REPLY_KINDS[op];
  return isRecord(reply) && kinds.includes(reply.kind)
    ? reply
    : ({ kind: 'code', code: 'failed' } satisfies HelperReply);
}

function isBoundedText(value: unknown, max: number): value is string {
  if (typeof value !== 'string' || value === '' || value.length > max) return false;
  for (const ch of value) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) return false;
  }
  return true;
}

export function isHelperId(value: unknown): value is string {
  return isBoundedText(value, HELPER_ID_MAX);
}

export function isHelperAccount(value: unknown): value is string {
  return isBoundedText(value, HELPER_ACCOUNT_MAX);
}

export function isHelperOrigin(value: unknown): value is string {
  return isBoundedText(value, HELPER_ORIGIN_MAX);
}

/** A typed or made password, or a linked key: 1 to {@link HELPER_SECRET_MAX} characters, any of them. */
export function isHelperSecret(value: unknown): value is string {
  return typeof value === 'string' && value !== '' && value.length <= HELPER_SECRET_MAX;
}

/** An item title or a username: 1 to {@link HELPER_TEXT_MAX} characters with no control character. */
export function isHelperText(value: unknown): value is string {
  return isBoundedText(value, HELPER_TEXT_MAX);
}

/** The places a `usernames` op names: 1 to {@link USERNAMES_MAX}, each with exactly its two ids; null otherwise. */
function readPlaces(value: unknown): HelperItemPlace[] | null {
  if (!Array.isArray(value) || value.length === 0 || value.length > USERNAMES_MAX) return null;
  const places: HelperItemPlace[] = [];
  for (const place of value) {
    if (!isRecord(place) || Object.keys(place).length !== 2) return null;
    if (!isHelperId(place.vaultId) || !isHelperId(place.itemId)) return null;
    places.push({ vaultId: place.vaultId, itemId: place.itemId });
  }
  return places;
}

/** `create-login` and `make-login`, read by {@link readHelperRequest}; `password` only for `create-login`. */
function readNewLogin(value: Record<string, unknown>, account: string, keys: number): HelperRequest | null {
  const { op, vaultId, title, username, password, url } = value;
  if (vaultId !== null && !isHelperId(vaultId)) return null;
  if (!isHelperText(title) || (username !== null && !isHelperText(username)) || !isHelperOrigin(url)) return null;
  if (op === 'make-login') return keys === 6 ? { op, account, vaultId, title, username, url } : null;
  if (op !== 'create-login' || keys !== 7 || !isHelperSecret(password)) return null;
  return { op, account, vaultId, title, username, password, url };
}

/** A request with exactly its op's keys; null for anything else. */
export function readHelperRequest(value: unknown): HelperRequest | null {
  if (!isRecord(value)) return null;
  const keys = Object.keys(value).length;
  if (value.op === 'switch') return keys === 1 ? { op: 'switch' } : null;
  if (!isHelperAccount(value.account)) return null;
  const account = value.account;
  switch (value.op) {
    case 'status':
    case 'connect':
    case 'forget':
    case 'vaults':
      return keys === 2 ? { op: value.op, account } : null;
    case 'items':
      return keys === 3 && (value.kind === 'logins' || value.kind === 'keys')
        ? { op: 'items', account, kind: value.kind }
        : null;
    case 'usernames': {
      const items = keys === 3 ? readPlaces(value.items) : null;
      return items === null ? null : { op: 'usernames', account, items };
    }
    case 'describe':
      return keys === 4 && isHelperId(value.vaultId) && isHelperId(value.itemId)
        ? { op: 'describe', account, vaultId: value.vaultId, itemId: value.itemId }
        : null;
    case 'resolve-key': {
      const { vaultId, itemId, sectionId, fieldId } = value;
      if (keys !== 6 || !isHelperId(vaultId) || !isHelperId(itemId) || !isHelperId(fieldId)) return null;
      return sectionId === null || isHelperId(sectionId)
        ? { op: 'resolve-key', account, vaultId, itemId, sectionId, fieldId }
        : null;
    }
    case 'reveal-login':
    case 'reveal-code':
      return keys === 5 && isHelperId(value.vaultId) && isHelperId(value.itemId) && isHelperOrigin(value.origin)
        ? { op: value.op, account, vaultId: value.vaultId, itemId: value.itemId, origin: value.origin }
        : null;
    case 'create-login':
    case 'make-login':
      return readNewLogin(value, account, keys);
    case 'update-password': {
      const { vaultId, itemId, password, origin } = value;
      if (keys !== 6 || !isHelperId(vaultId) || !isHelperId(itemId)) return null;
      return isHelperSecret(password) && isHelperOrigin(origin)
        ? { op: 'update-password', account, vaultId, itemId, password, origin }
        : null;
    }
    default:
      return null;
  }
}

export function isRelayRequest(request: HelperRequest): request is RelayRequest {
  return Object.hasOwn(RELAY_REPLY_KINDS, request.op);
}

/** {@link readHelperRequest}, for the relay ops only. */
export function readRelayRequest(value: unknown): RelayRequest | null {
  const request = readHelperRequest(value);
  return request !== null && isRelayRequest(request) ? request : null;
}

/** MAIN → helper: one request, the id its answer carries back, and when it stops being worth running. */
export interface HelperCall {
  id: number;
  request: HelperRequest;
  /** Epoch ms. A call still queued then is answered `timed-out` without reaching 1Password. */
  deadline: number;
}

/**
 * MAIN → helper: call `cancel` is no longer wanted. The helper answers it `timed-out` if it has not read the item yet;
 * MAIN sends it only for a reveal.
 */
export interface HelperCancel {
  cancel: number;
}

/** Helper → MAIN: the answer to call `id`. */
export interface HelperAnswer {
  id: number;
  reply: HelperReply;
}

export function readHelperCall(value: unknown): HelperCall | null {
  if (
    !isRecord(value) ||
    Object.keys(value).length !== 3 ||
    !Number.isSafeInteger(value.id) ||
    !Number.isSafeInteger(value.deadline)
  )
    return null;
  const request = readHelperRequest(value.request);
  return request === null ? null : { id: value.id as number, request, deadline: value.deadline as number };
}

/** The id of a {@link HelperCancel}: exactly its one key. */
export function readHelperCancel(value: unknown): number | null {
  if (!isRecord(value) || Object.keys(value).length !== 1 || !Number.isSafeInteger(value.cancel)) return null;
  return value.cancel as number;
}

/** `{id, reply}`: the reply is checked again where it is used, so here only its id is read. */
export function readHelperAnswer(value: unknown): { id: number; reply: unknown } | null {
  if (!isRecord(value) || Object.keys(value).length !== 2 || !Number.isSafeInteger(value.id) || !('reply' in value))
    return null;
  return { id: value.id as number, reply: value.reply };
}
