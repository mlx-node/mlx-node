/**
 * Peek sign-in on the transport thread: which Password book logins may fill a page's forms (a hint by the Control
 * Panel's copy of the site matcher), search over every login 1Password lists, and the fill, Cancel, Clear and Open in
 * 1Password, which go to MAIN's coordinator (`control`) as one `mlx-peek` call each. MAIN decides: it checks the page,
 * the frame and its origin, and the helper checks the item's websites before it gives a value, which goes from the
 * helper to the frame and never through here. Every reply is read with `readPeekReply`, which takes no kind that carries
 * a value. Nothing here logs.
 *
 * Save: this side tells MAIN when to keep a password the person typed into a page (`capture`: "Sign in from Peek" on
 * and an account saved, and never for a never-save site), offers Save or Update of what MAIN holds, and asks MAIN to
 * save, update or make a login. The password stays in MAIN and the helper; a save answers where the login went, which
 * the Password book keeps.
 *
 * Passkeys: a page that asked for one gives its book logins the Passkey method, so the book shows a chip.
 */

import { ApiError } from '../api/errors.js';
import { isAccountText } from './accounts.js';
import type { PasswordBookService } from './book-service.js';
import { isBookId, isBookItemId } from './book.js';
import {
  isPeekOwner,
  isPeekWireText,
  PASSWORD_UPDATE_ENABLED,
  PEEK_APPROVAL_MS,
  PEEK_FRAME_KEY_MAX,
  PEEK_MATCH_ORIGINS_MAX,
  PEEK_NEVER_SAVE_MAX,
  PEEK_ORIGIN_MAX,
  PEEK_SEARCH_QUERY_MAX,
  PEEK_SEARCH_RESULTS_MAX,
  readPeekReply,
  readSaved,
  type PeekCode,
  type PeekFillInput,
  type PeekFillResult,
  type PeekHeld,
  type PeekHoldInput,
  type PeekKept,
  type PeekLogin,
  type PeekMakeInput,
  type PeekMakeResult,
  type PeekMatch,
  type PeekOffer,
  type PeekOwner,
  type PeekPick,
  type PeekReply,
  type PeekRequest,
  type PeekSaved,
  type PeekSaveInput,
  type PeekSaveResult,
  type PeekSearch,
  type PeekSearchResult,
  type PeekTarget,
  type PeekUpdateInput,
} from './peek-types.js';
import { fillableOrigin, shownHost, siteVerdict } from './site-match.js';

export interface PeekServiceDeps {
  /** The Password book: its logins and its two switches. */
  book: PasswordBookService;
  /** MAIN's Peek sign-in coordinator. Absent outside the desktop app: `match` is never enabled, the rest answer 503. */
  control: ((request: PeekRequest) => Promise<unknown>) | undefined;
  /** Whether Update is offered; {@link PASSWORD_UPDATE_ENABLED} unless a test turns it on. */
  passwordUpdate?: boolean;
  /**
   * Tells MAIN the book is done with a login MAIN said 1Password saved (written, or one it never takes), so MAIN stops
   * keeping it for the next Control Panel. Never after a write that failed each of its {@link BOOK_WRITE_TRIES} tries.
   */
  kept?: (place: PeekKept) => void;
  /** The wait between tries of a failed book write; a timer unless a test passes one. */
  sleep?: (ms: number) => Promise<void>;
}

/** Tries of a book write that fails, {@link BOOK_WRITE_RETRY_MS} apart, before the login is left to MAIN. */
export const BOOK_WRITE_TRIES = 3;
export const BOOK_WRITE_RETRY_MS = 1_000;

const sleepFor = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

type Control = (request: PeekRequest) => Promise<unknown>;

const failed = (code: PeekCode): PeekFillResult => ({ ok: false, code });
const notSaved = (code: PeekCode): { ok: false; code: PeekCode } => ({ ok: false, code });
const NO_OFFER: PeekOffer = { kind: 'none' };

/** One of MAIN's late saves, `{account, saved}` with exactly those keys; null for anything else. */
function readLateSave(value: unknown): { account: string; saved: PeekSaved } | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || Object.keys(value).length !== 2) {
    return null;
  }
  const { account, saved } = value as { account?: unknown; saved?: unknown };
  const read = readSaved(saved);
  return isAccountText(account) && read !== null ? { account, saved: read } : null;
}

/** How the never-save list names an origin's site: its registrable domain, or the origin where there is none. */
export function neverSaveSite(origin: string): string | null {
  const target = fillableOrigin(origin);
  return target === null ? null : (target.site ?? target.origin);
}

export class PeekService {
  readonly #deps: PeekServiceDeps;
  /** Capture pushes run one after another, each reading the book when it runs, so the last one MAIN gets is current. */
  #capture: Promise<void> = Promise.resolve();
  /**
   * The fills running here, each marked by a Cancel of its page: one MAIN was not asked for yet ends `cancelled` before
   * it is, as MAIN's own Cancel ends a fill it has.
   */
  readonly #unsent = new Set<{ guest: number; cancelled: boolean }>();

  constructor(deps: PeekServiceDeps) {
    this.#deps = deps;
  }

  /** Tells MAIN whether to keep typed passwords now, and again after each change the book reports. */
  start(): void {
    if (this.#deps.control === undefined) return;
    this.#deps.book.onCaptureChange(() => void this.syncCapture());
    void this.syncCapture();
  }

  /** Sends MAIN `capture`: on while "Sign in from Peek" is on and an account is saved, with the never-save sites. */
  syncCapture(): Promise<void> {
    const run = this.#capture.then(async () => {
      const [state, neverSave] = await Promise.all([this.#deps.book.state(), this.#deps.book.neverSave()]);
      const on = state.connected && state.settings.peek;
      await this.#send({ op: 'capture', on, neverSave: neverSave.slice(0, PEEK_NEVER_SAVE_MAX) });
    });
    this.#capture = run.catch(() => {});
    return this.#capture;
  }

  /**
   * What to offer for the page's held login. Nothing while "Sign in from Peek" is off, when MAIN holds none, or for a
   * never-save site. A book login for the site with the same username is offered for Update, only while updates are on
   * and it has no passkey; else nothing. Otherwise Save, to the vaults the book already knows: no 1Password call, so no
   * Touch ID until the person presses Save.
   */
  async offer(guest: number): Promise<PeekOffer> {
    this.#control();
    const [state, neverSave] = await Promise.all([this.#deps.book.state(), this.#deps.book.neverSave()]);
    if (!state.settings.peek || !state.connected) return NO_OFFER;
    const typed = await this.#typed(guest);
    if (typed === null) return NO_OFFER;
    const site = neverSaveSite(typed.origin);
    if (site === null || neverSave.includes(site)) return NO_OFFER;
    const same = (await this.#deps.book.loginsFor(typed.origin)).find((login) => login.username === typed.username);
    if (same !== undefined) {
      return this.#updates() && !same.methods.passkey ? { kind: 'update', book: same.id, title: same.title } : NO_OFFER;
    }
    const vaults = await this.#deps.book.saveVaults();
    return vaults.length === 0 ? NO_OFFER : { kind: 'save', username: typed.username, vaults };
  }

  /**
   * Saves the page's held login (the one the line showed) to 1Password, and puts it in the Password book; `inBook`
   * false when the book could not take it (the account was removed meanwhile, the book is full, each write failed).
   */
  async save(input: PeekSaveInput): Promise<PeekSaveResult> {
    const control = this.#control();
    const { settings } = await this.#deps.book.state();
    if (!settings.peek) return notSaved('off');
    if (!(await this.#deps.book.hasAccount(input.account))) return notSaved('not-found');
    const { guest, account, vaultId, until } = input;
    const reply = await this.#write(control, { op: 'save', guest, account, vaultId, until });
    if (reply?.kind === 'saved') {
      const inBook = await this.#addSaved(input.account, reply.saved);
      return { ok: true, vault: reply.saved.vault, inBook };
    }
    return notSaved(reply?.kind === 'refused' ? reply.code : 'failed');
  }

  /**
   * Saves and Makes 1Password finished whose login no Control Panel's book took (the one that asked was gone, or went
   * before its book wrote it): MAIN keeps where each login went and hands them to this one, and each goes in the
   * Password book as its reply would have put it, in place of the same item the book may hold already. One it cannot
   * read is skipped.
   */
  async addLateSaves(saves: readonly unknown[]): Promise<void> {
    for (const value of saves) {
      const late = readLateSave(value);
      if (late !== null) await this.#addSaved(late.account, late.saved);
    }
  }

  /** Writes the page's held password into the book login the offer named; refused while updates are off. */
  async update(input: PeekUpdateInput): Promise<PeekSaveResult> {
    const control = this.#control();
    if (!this.#updates()) return notSaved('not-allowed');
    const { settings } = await this.#deps.book.state();
    if (!settings.peek) return notSaved('off');
    const login = await this.#deps.book.login(input.book);
    if (login === null) return notSaved('not-found');
    if (login.methods.passkey) return notSaved('not-allowed');
    const { account, vaultId, itemId } = login;
    const { guest, until } = input;
    const reply = await this.#write(control, { op: 'update', guest, account, vaultId, itemId, until });
    if (reply?.kind === 'ok') {
      this.#deps.book.markMissing(login.id, false);
      return { ok: true, vault: login.vault, inBook: true };
    }
    if (reply?.kind !== 'refused') return notSaved('failed');
    if (reply.code === 'not-found') this.#deps.book.markMissing(login.id, true);
    return notSaved(reply.code);
  }

  /**
   * Make a strong password for the frame's sign-up form: 1Password makes and saves it, MAIN fills it, and the Password
   * book keeps the login. `filled` is false when the login was saved but the form did not get the password; `inBook`
   * as for a save. `signal` aborting before MAIN is asked makes nothing; after, MAIN's `cancel-fill` for the person
   * keeps the password from the frame, and a login 1Password saved still goes in the book.
   */
  async make(input: PeekMakeInput, signal?: AbortSignal): Promise<PeekMakeResult> {
    const control = this.#control();
    const { settings } = await this.#deps.book.state();
    if (!settings.peek) return notSaved('off');
    if (!(await this.#deps.book.hasAccount(input.account))) return notSaved('not-found');
    if (signal?.aborted === true) return notSaved('cancelled');
    const { guest, frame, origin, account, vaultId } = input;
    const stop = (): void => void this.#call(control, { op: 'cancel-fill', guest, owner: 'person' });
    signal?.addEventListener('abort', stop, { once: true });
    let reply: PeekReply | null;
    try {
      reply = await this.#write(control, { op: 'make', guest, frame, origin, account, vaultId });
    } finally {
      signal?.removeEventListener('abort', stop);
    }
    if (reply?.kind === 'made') {
      const inBook = await this.#addSaved(input.account, reply.saved);
      return { ok: true, vault: reply.saved.vault, inBook, filled: reply.code === null };
    }
    return notSaved(reply?.kind === 'refused' ? reply.code : 'failed');
  }

  /** Not now: MAIN drops the page's held login, while it is the one the line showed. */
  async notNow({ guest, until }: PeekHoldInput): Promise<void> {
    await this.#send({ op: 'drop-typed', guest, until });
  }

  /**
   * Never for this site: the held login's site goes in the never-save list, and MAIN drops the login. Nothing when the
   * page holds no login or another one than the line showed.
   */
  async never({ guest, until }: PeekHoldInput): Promise<void> {
    this.#control();
    const typed = await this.#typed(guest);
    if (typed === null || typed.until !== until) return;
    const site = neverSaveSite(typed.origin);
    if (site !== null) await this.#deps.book.addNever(site);
    await this.#send({ op: 'drop-typed', guest, until });
  }

  /** The book logins that match any of the origins, each with the origins it matches; and whether Peek may fill. */
  async matchLogins(origins: readonly string[]): Promise<PeekMatch> {
    const book = await this.#deps.book.state();
    const enabled = book.available && this.#deps.control !== undefined && book.connected && book.settings.peek;
    const asked = [...new Set(origins)];
    const logins: PeekLogin[] = [];
    for (const login of book.logins) {
      const hits = asked.filter((origin) => siteVerdict(login.websites, origin) === 'match');
      if (hits.length === 0) continue;
      const { id, title, username, vault, methods, missing } = login;
      logins.push({
        id,
        title,
        username,
        vault,
        methods: { password: methods.password, otp: methods.otp, passkey: methods.passkey },
        origins: hits,
        missing,
      });
    }
    return { enabled, logins };
  }

  /**
   * The logins of every saved account whose title, username or a website's host holds `query` (any case), as
   * 1Password last listed them (it lists again when a list is older than the book keeps it); the ones that fill `origin`
   * first. None while "Sign in from Peek" is off.
   */
  async searchLogins(query: string, origin: string): Promise<PeekSearch> {
    const { settings } = await this.#deps.book.state();
    if (!settings.peek) return { results: [] };
    const needle = query.trim().toLowerCase();
    const lists = await this.#deps.book.loginItems();
    const found: PeekSearchResult[] = [];
    for (const { account, items } of lists) {
      for (const item of items) {
        if (item.category !== 'login') continue;
        const hosts = item.websites.map((site) => shownHost(site.url) ?? '');
        const named = [item.title, item.username ?? ''].some((text) => text.toLowerCase().includes(needle));
        if (!named && !hosts.some((host) => host.includes(needle))) continue;
        found.push({
          account,
          vaultId: item.vaultId,
          itemId: item.itemId,
          title: item.title,
          username: item.username,
          vault: item.vault,
          savedFor: hosts.find((host) => host !== '') ?? null,
          matches: siteVerdict(item.websites, origin) === 'match',
        });
      }
    }
    const ordered = [...found.filter((one) => one.matches), ...found.filter((one) => !one.matches)];
    return { results: ordered.slice(0, PEEK_SEARCH_RESULTS_MAX) };
  }

  /**
   * Asks MAIN to fill one frame. The person's fill needs "Sign in from Peek"; an agent's needs "Agents can ask to sign
   * in" (the person approved it on the agent's card); a code alone (`code-only`) is the person's only, `not-allowed`
   * for an agent. A book id not in the book is `not-found`, and a book login 1Password no longer has is marked
   * missing. An item that search found is the person's pick only: one no kept list has is `not-found`, and one whose
   * websites do not fill the origin is `not-for-site`, both before MAIN is asked.
   * `signal` aborting ends the fill as `cancelled`: before MAIN is asked, or by MAIN's `cancel-fill` for this owner,
   * which drops 1Password's late answer and empties what reached the page. A {@link cancel} of its page before MAIN is
   * asked ends it `cancelled` too. `until` (epoch ms) ends the approval's 2 minutes: the agent card's Fill once, else
   * the person's Fill, which is this call.
   */
  async fill(
    input: PeekFillInput,
    owner: PeekOwner = 'person',
    signal?: AbortSignal,
    until = Date.now() + PEEK_APPROVAL_MS,
  ): Promise<PeekFillResult> {
    const control = this.#control();
    const unsent = { guest: input.guest, cancelled: false };
    this.#unsent.add(unsent);
    try {
      return await this.#fill(control, input, owner, unsent, signal, until);
    } finally {
      this.#unsent.delete(unsent);
    }
  }

  async #fill(
    control: Control,
    input: PeekFillInput,
    owner: PeekOwner,
    unsent: { cancelled: boolean },
    signal: AbortSignal | undefined,
    until: number,
  ): Promise<PeekFillResult> {
    const { settings } = await this.#deps.book.state();
    if (!isPeekOwner(owner)) return failed('failed');
    // A code alone is the person's own sheet's: an agent's card approves a login.
    if (input.step === 'code-only' && owner !== 'person') return failed('not-allowed');
    if (owner === 'person' ? !settings.peek : !settings.agents) return failed('off');
    const target = await this.#target(input, owner);
    if (typeof target === 'string') return failed(target);
    if (signal?.aborted === true || unsent.cancelled) return failed('cancelled');
    const stop = (): void => void this.#call(control, { op: 'cancel-fill', guest: input.guest, owner });
    signal?.addEventListener('abort', stop, { once: true });
    let answer: unknown;
    try {
      answer = await control({
        op: 'fill',
        guest: input.guest,
        frame: input.frame,
        origin: input.origin,
        account: target.account,
        vaultId: target.vaultId,
        itemId: target.itemId,
        title: target.title,
        step: input.step,
        owner,
        until,
      });
    } catch {
      return failed('failed');
    } finally {
      signal?.removeEventListener('abort', stop);
    }
    const reply = readPeekReply(answer);
    if (reply?.kind === 'filled') {
      if (target.book !== null) this.#deps.book.markMissing(target.book, false);
      return { ok: true, filled: reply.filled };
    }
    if (reply?.kind !== 'refused') return failed('failed');
    if (reply.code === 'not-found' && target.book !== null) this.#deps.book.markMissing(target.book, true);
    return failed(reply.code);
  }

  /** A Peek page at `origin` asked for a passkey: the book logins for that site get the Passkey chip. */
  async passkeySeen(origin: string): Promise<void> {
    await this.#deps.book.markPasskey(origin);
  }

  /** Opens the 1Password app, through MAIN. */
  async openOnePassword(): Promise<void> {
    await this.#send({ op: 'open-1password' });
  }

  /** Ends the page's fill in flight, here or in MAIN; MAIN empties what it already filled. */
  async cancel(guest: number): Promise<void> {
    for (const unsent of this.#unsent) if (unsent.guest === guest) unsent.cancelled = true;
    await this.#send({ op: 'cancel', guest });
  }

  /**
   * Ends the page's fills, here and in MAIN, as {@link cancel} does, then empties the fields of its last fill and drops
   * its one-time code grant.
   */
  async clear(guest: number): Promise<void> {
    for (const unsent of this.#unsent) if (unsent.guest === guest) unsent.cancelled = true;
    await this.#send({ op: 'clear', guest });
  }

  /** The page's Clear of a fill MAIN filled before its Cancel came: MAIN empties that fill only, and ends no fill. */
  async clearCancelled(guest: number): Promise<void> {
    await this.#send({ op: 'clear-cancelled', guest });
  }

  /** MAIN drops every page's one-time code grant of `owner`; nothing on the pages changes. */
  async dropGrant(owner: PeekOwner): Promise<void> {
    await this.#send({ op: 'drop-grant', owner });
  }

  /** The Peek pages with a sign-in form, the most recently focused first; none when MAIN did not answer. */
  async targets(): Promise<PeekTarget[]> {
    const reply = readPeekReply(await this.#send({ op: 'targets' }));
    return reply?.kind === 'targets' ? reply.targets : [];
  }

  /** Where the pick lives in 1Password, with its book id for a book login; else the code the fill is refused with. */
  async #target(
    input: PeekFillInput,
    owner: PeekOwner,
  ): Promise<{ book: string | null; account: string; vaultId: string; itemId: string; title: string } | PeekCode> {
    const { pick } = input;
    if ('book' in pick) {
      const login = await this.#deps.book.login(pick.book);
      if (login === null) return 'not-found';
      const { account, vaultId, itemId, title } = login;
      return { book: login.id, account, vaultId, itemId, title };
    }
    if (owner !== 'person') return 'not-allowed';
    if (!(await this.#deps.book.hasAccount(pick.account))) return 'not-found';
    const item = this.#deps.book.keptItem(pick.account, pick.vaultId, pick.itemId);
    if (item === null || item.category !== 'login') return 'not-found';
    if (siteVerdict(item.websites, input.origin) !== 'match') return 'not-for-site';
    return { book: null, account: pick.account, vaultId: item.vaultId, itemId: item.itemId, title: item.title };
  }

  #updates(): boolean {
    return this.#deps.passwordUpdate ?? PASSWORD_UPDATE_ENABLED;
  }

  #control(): Control {
    const control = this.#deps.control;
    if (control === undefined) {
      throw new ApiError('E_UNAVAILABLE', '1Password is not available in this build.', 'onepassword-unavailable');
    }
    return control;
  }

  /** One call to MAIN; a throw answers null. */
  async #send(request: PeekRequest): Promise<unknown> {
    return this.#call(this.#control(), request);
  }

  async #call(control: Control, request: PeekRequest): Promise<unknown> {
    try {
      return await control(request);
    } catch {
      return null;
    }
  }

  /**
   * A save, update or make sent to MAIN, and its reply. No reply at all (the Control Panel lost it, as when it closes),
   * or MAIN's `lost` (the helper went after it took the call), is not a failure: 1Password may have saved the login, so
   * the route fails `E_UNAVAILABLE` and the page says so.
   */
  async #write(control: Control, request: PeekRequest): Promise<PeekReply | null> {
    const answer = await this.#call(control, request);
    const reply = answer === null ? null : readPeekReply(answer);
    if (answer === null || reply?.kind === 'lost') {
      throw new ApiError('E_UNAVAILABLE', "Portato lost 1Password's answer.", 'peek-answer-lost');
    }
    return reply;
  }

  /**
   * Puts a login 1Password saved in the book, then tells MAIN the book is done with it. A write that fails each try is
   * not told: MAIN keeps the login and gives it to the next Control Panel.
   */
  async #addSaved(account: string, saved: PeekSaved): Promise<boolean> {
    for (let tries = 1; ; tries += 1) {
      const added = await this.#deps.book.addSaved(account, saved);
      if (added !== 'failed') {
        this.#deps.kept?.({ account, vaultId: saved.vaultId, itemId: saved.itemId });
        return added === 'added';
      }
      if (tries === BOOK_WRITE_TRIES) return false;
      await (this.#deps.sleep ?? sleepFor)(BOOK_WRITE_RETRY_MS);
    }
  }

  /** The page's held login, as MAIN shows it: never its password. */
  async #typed(guest: number): Promise<PeekHeld | null> {
    const reply = readPeekReply(await this.#send({ op: 'typed', guest }));
    return reply?.kind === 'typed' ? reply.typed : null;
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

function guestOf(value: unknown): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) {
    throw ApiError.badRequest('Name the Peek page.');
  }
  return value;
}

function pickOf(value: unknown): PeekPick {
  if (!isPlainObject(value)) throw ApiError.badRequest('Pick a login.');
  if (Object.keys(value).length === 1 && isBookId(value.book)) return { book: value.book };
  onlyKeys(value, ['account', 'vaultId', 'itemId']);
  const { account, vaultId, itemId } = value;
  if (!isAccountText(account) || !isBookItemId(vaultId) || !isBookItemId(itemId)) {
    throw ApiError.badRequest('Pick a login.');
  }
  return { account, vaultId, itemId };
}

/** `POST /api/onepassword/peek/match`: `{origins}`, 1 to 16 origins of at most 2048 characters each. */
export function peekMatchInput(body: unknown): string[] {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  onlyKeys(body, ['origins']);
  const { origins } = body;
  if (!Array.isArray(origins) || origins.length === 0 || origins.length > PEEK_MATCH_ORIGINS_MAX) {
    throw ApiError.badRequest(`Ask for 1 to ${PEEK_MATCH_ORIGINS_MAX} origins.`);
  }
  return origins.map((origin: unknown) => {
    if (typeof origin !== 'string' || origin === '' || origin.length > PEEK_ORIGIN_MAX) {
      throw ApiError.badRequest('That origin is not valid.');
    }
    return origin;
  });
}

/**
 * `POST /api/onepassword/peek/fill`: `{guest, frame, origin, pick, step}`, each within MAIN's bounds; `step` is `login`,
 * `code` (the code the login's approval covers) or `code-only` (one code the person's sheet approved).
 */
export function peekFillInput(body: unknown): PeekFillInput {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  onlyKeys(body, ['guest', 'frame', 'origin', 'pick', 'step']);
  const guest = guestOf(body.guest);
  const { frame, origin, step } = body;
  if (typeof frame !== 'string' || frame === '' || frame.length > PEEK_FRAME_KEY_MAX) {
    throw ApiError.badRequest('Name the frame.');
  }
  if (!isPeekWireText(origin, PEEK_ORIGIN_MAX)) throw ApiError.badRequest('That origin is not valid.');
  if (step !== 'login' && step !== 'code' && step !== 'code-only')
    throw ApiError.badRequest('Fill the login or the code.');
  return { guest, frame, origin, pick: pickOf(body.pick), step };
}

/** `GET /api/onepassword/peek/search`: exactly `?q=&origin=`; the query has 1 to 128 characters past its spaces. */
export function peekSearchInput(query: URLSearchParams): { query: string; origin: string } {
  const keys = [...query.keys()];
  if (keys.length !== 2 || !keys.includes('q') || !keys.includes('origin')) {
    throw ApiError.badRequest('Ask with q and origin.');
  }
  const text = (query.get('q') ?? '').trim();
  const origin = query.get('origin');
  if (text === '' || text.length > PEEK_SEARCH_QUERY_MAX) {
    throw ApiError.badRequest(`Search for 1 to ${PEEK_SEARCH_QUERY_MAX} characters.`);
  }
  if (!isPeekWireText(origin, PEEK_ORIGIN_MAX)) throw ApiError.badRequest('That origin is not valid.');
  return { query: text, origin };
}

/** `POST /api/onepassword/peek/passkey-seen`: exactly `{origin}`, within MAIN's bounds. */
export function peekPasskeySeenInput(body: unknown): string {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  needKeys(body, ['origin']);
  if (!isPeekWireText(body.origin, PEEK_ORIGIN_MAX)) throw ApiError.badRequest('That origin is not valid.');
  return body.origin;
}

/** `POST /api/onepassword/peek/cancel` and `/offer`: `{guest}`. */
export function peekGuestInput(body: unknown): number {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  onlyKeys(body, ['guest']);
  return guestOf(body.guest);
}

/**
 * `POST /api/onepassword/peek/clear`: `{guest}`, the person's Clear, or `{guest, cancelled: true}`, the page's Clear of
 * a fill MAIN filled before the page's Cancel came.
 */
export function peekClearInput(body: unknown): { guest: number; cancelled: boolean } {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  onlyKeys(body, ['guest', 'cancelled']);
  if (Object.hasOwn(body, 'cancelled') && body.cancelled !== true) {
    throw ApiError.badRequest('That Clear is not valid.');
  }
  return { guest: guestOf(body.guest), cancelled: body.cancelled === true };
}

function needKeys(body: Record<string, unknown>, keys: readonly string[]): void {
  onlyKeys(body, keys);
  for (const key of keys) {
    if (!Object.hasOwn(body, key)) throw ApiError.badRequest('A field is missing.');
  }
}

function accountOf(value: unknown): string {
  if (!isAccountText(value)) throw ApiError.badRequest('Name the account.');
  return value;
}

/** A vault id, or null for the account's personal vault. */
function saveVaultOf(value: unknown): string | null {
  if (value === null) return null;
  if (!isBookItemId(value)) throw ApiError.badRequest('Name the vault.');
  return value;
}

/** The held login a line showed, by its `until` (epoch ms). */
function untilOf(value: unknown): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw ApiError.badRequest('Name the login to save.');
  }
  return value;
}

/** `POST /api/onepassword/peek/save`: `{guest, account, vaultId, until}`, a null vault being the personal vault. */
export function peekSaveInput(body: unknown): PeekSaveInput {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  needKeys(body, ['guest', 'account', 'vaultId', 'until']);
  return {
    guest: guestOf(body.guest),
    account: accountOf(body.account),
    vaultId: saveVaultOf(body.vaultId),
    until: untilOf(body.until),
  };
}

/** `POST /api/onepassword/peek/not-now` and `/never`: `{guest, until}`. */
export function peekHoldInput(body: unknown): PeekHoldInput {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  needKeys(body, ['guest', 'until']);
  return { guest: guestOf(body.guest), until: untilOf(body.until) };
}

/** `POST /api/onepassword/peek/update`: `{guest, book, until}`. */
export function peekUpdateInput(body: unknown): PeekUpdateInput {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  needKeys(body, ['guest', 'book', 'until']);
  if (!isBookId(body.book)) throw ApiError.badRequest('Pick a login.');
  return { guest: guestOf(body.guest), book: body.book, until: untilOf(body.until) };
}

/** `POST /api/onepassword/peek/make`: `{guest, frame, origin, account, vaultId}`. */
export function peekMakeInput(body: unknown): PeekMakeInput {
  if (!isPlainObject(body)) throw ApiError.badRequest('The body must be an object.');
  needKeys(body, ['guest', 'frame', 'origin', 'account', 'vaultId']);
  const { frame, origin } = body;
  if (typeof frame !== 'string' || frame === '' || frame.length > PEEK_FRAME_KEY_MAX) {
    throw ApiError.badRequest('Name the frame.');
  }
  if (!isPeekWireText(origin, PEEK_ORIGIN_MAX)) throw ApiError.badRequest('That origin is not valid.');
  return {
    guest: guestOf(body.guest),
    frame,
    origin,
    account: accountOf(body.account),
    vaultId: saveVaultOf(body.vaultId),
  };
}
