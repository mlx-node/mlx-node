/**
 * What `mlx_logins` reaches in the Control Panel: the socket broker and the answer to each of its calls. A list names
 * the Password book logins whose websites match the site the model gave, by the Control Panel's copy of the site
 * matcher (a hint; MAIN and the helper decide any fill): ids, titles and usernames only. Every call reads "Agents can
 * ask to sign in" as it is then; off answers `agents_off`.
 *
 * A fill picks the Peek page whose login form the book login matches (the most recently focused first), asks the
 * person on a card in the conversation, and on Fill once asks MAIN to fill that form for the agent session
 * (`agent:<session id>`; the socket key never leaves the Control Panel). The one-time code after it needs no card
 * while MAIN still holds this session's grant for the same login and the page shows a code form. The model gets back
 * the parts filled, the host and the title, or one reason word; never a value. A fill ends `cancelled` in MAIN, before
 * 1Password answers, when its call goes (the agent cancelled it, the key was revoked) or the switch goes off. A fill
 * runs for the live turn, wake or run a card would open for: with none, or once that one ended, was stopped or gave way
 * to another, MAIN is asked for nothing, the code step included; and its end drops the session's code grant in MAIN,
 * so a later turn's code needs a card again. While a
 * paired peer had the session's last say, a fill is `unavailable` before any card or read: no Fill once, and no code
 * with a grant a turn on this device got either. A peer taking the say while a fill waits ends it the same way: its
 * card goes, and MAIN is not asked, or cancels the fill it has.
 */

import type { LoginAsk, LoginAskAnswer } from '../chat/agent/agent-host.js';
import {
  loginsFailure,
  type FillLoginResult,
  type ListLoginsResult,
  type LoginReason,
  type LoginsAnswer,
  type LoginsRequest,
} from '../chat/logins/broker-wire.js';
import type { ChatMode, LoginEnd } from '../chat/types.js';
import type { PasswordBookService } from './book-service.js';
import { LoginBroker, type LoginBrokerSession } from './login-broker.js';
import type { PeekService } from './peek-service.js';
import {
  PEEK_APPROVAL_MS,
  type PeekCode,
  type PeekFillResult,
  type PeekForm,
  type PeekOwner,
  type PeekStep,
  type PeekTarget,
} from './peek-types.js';
import { fillableOrigin, shownHost, siteVerdict } from './site-match.js';
import type { BookLogin } from './types.js';

/** A list names at most this many logins. */
export const LIST_LOGINS_MAX = 20;

/** What the Chat service hears. */
export interface LoginsHooks {
  /** "Agents can ask to sign in" changed: both agent hosts restart when idle, so sessions gain or lose `mlx_logins`. */
  servedChanged(): void;
}

/** What the agent hosts need from `mlx_logins`. Every member but `fresh` reads memory only. */
export interface LoginsSource {
  /** `mlx_logins` goes into new and loaded sessions: the endpoint is up and the switch was on at the last `fresh`. */
  serves(): boolean;
  /** The socket path or pipe `mlx_logins` asks; '' until it is listening. */
  readonly endpoint: string;
  /** A new key for one session of `mode` (its `mlx_logins` env), or null while the server is not served. */
  issueKey(mode: ChatMode): string | null;
  /** The agent named the session the key went to: its fills are that session's (`agent:<session id>`). */
  bindKey(key: string, sessionId: string): void;
  /** The session's `mlx_logins` is gone: its key reaches nothing more. */
  revokeKey(key: string | null): void;
  /** A paired peer took the say in the session of `key` ({@link AgentLoginsDeps.peerLed}): its fills end `unavailable`. */
  peerTook(key: string | null): void;
  /** Before a session starts or loads: the endpoint is up and the switch is read. Never throws. */
  fresh(): Promise<void>;
  /** Redaction needles: the live keys. */
  secretNeedles(): string[];
  attach(hooks: LoginsHooks): void;
}

/** Opens the sign-in card in the host of the session's mode and waits for it (`ChatService.askLogin`). */
export type LoginAsker = (session: LoginBrokerSession, ask: LoginAsk, signal: AbortSignal) => Promise<LoginAskAnswer>;

export interface AgentLoginsDeps {
  book: Pick<PasswordBookService, 'state' | 'loginsFor' | 'login' | 'onAgentsChange'>;
  /** The 0700 folder of the socket (`ChatPaths.loginsBroker`). */
  brokerDir: string;
  platform?: NodeJS.Platform;
  /**
   * Peek sign-in: the pages with a sign-in form, the fill through MAIN, and the drop of a session's code grant. Without
   * it a fill is `unavailable`.
   */
  peek?: Pick<PeekService, 'targets' | 'fill' | 'dropGrant'>;
  /** Without it a fill is `unavailable`. */
  ask?: LoginAsker;
  /** A paired peer had the last say in the session (`ChatService.loginsPeerLed`). Without it a fill is `unavailable`. */
  peerLed?: (session: LoginBrokerSession) => boolean;
  /**
   * What the end or Stop of the turn, wake or run a fill runs for aborts (`ChatService.loginStop`); null while nothing
   * live runs, and then a fill is `not_answered`. Without it a fill is `unavailable`.
   */
  stops?: (session: LoginBrokerSession) => AbortSignal | null;
  /**
   * A fill 1Password refused with its SDK switch off, in the bound session `sessionId` (`ChatService.loginEnded`): the
   * page names the switch, while the model reads `onepassword_refused` as for any refusal.
   */
  ended?: (sessionId: string, end: LoginEnd) => void;
  /**
   * The origin of the conversation's active agent tab in Peek (`BrowserService.pageOrigin`), or null when none is open.
   * When no eligible user Peek login form matches and the conversation's agent tab is on a matching site, `fill_login`
   * refuses with `agent_tab_not_supported` instead of reporting `no_sign_in_page`.
   */
  agentTabOrigin?: (sessionId: string) => string | null;
  now?: () => number;
}

/** What the model reads for each code MAIN or 1Password refused a fill with. */
export const LOGIN_REASON_OF = {
  'not-for-site': 'login_not_for_this_site',
  'not-https': 'not_https',
  refused: 'onepassword_refused',
  failed: 'onepassword_refused',
  expired: 'onepassword_refused',
  'link-off': 'onepassword_refused',
  channel: 'onepassword_refused',
  'rate-limited': 'onepassword_refused',
  'no-field': 'onepassword_refused',
  'not-allowed': 'onepassword_refused',
  unchanged: 'onepassword_refused',
  off: 'agents_off',
  'not-found': 'not_in_1password',
  'no-frame': 'page_changed',
  'frame-moved': 'page_changed',
  'no-form': 'page_changed',
  'no-guest': 'page_changed',
  'get-form': 'password_in_address',
  busy: 'busy',
  'timed-out': 'timed_out',
  // The 2-minute grant ended between the look at the page and the fill.
  'no-grant': 'timed_out',
  cancelled: 'denied',
} as const satisfies Record<PeekCode, LoginReason>;

/** The registrable domain of an origin a login may fill, else that origin; null for one no login may fill. */
function siteOf(origin: string): string | null {
  const fillable = fillableOrigin(origin);
  return fillable === null ? null : (fillable.site ?? fillable.origin);
}

/**
 * How the card names the form (`site`) and, when the form is in a frame of another origin, the page (`crossSite`): by
 * whole origin when the two hosts read the same (one host on two ports or schemes, the same site included), else by
 * host, with no page named for a frame of another host on the page's own site.
 */
function askSites(target: PeekTarget, form: PeekForm): { site: string; crossSite: string | null } {
  if (form.top || target.mainOrigin === null || form.origin === target.mainOrigin) {
    return { site: form.host, crossSite: null };
  }
  const page = shownHost(target.mainOrigin);
  if (page === form.host) return { site: form.origin, crossSite: target.mainOrigin };
  const main = siteOf(target.mainOrigin) ?? target.mainOrigin;
  if (main === (siteOf(form.origin) ?? form.origin)) return { site: form.host, crossSite: null };
  return { site: form.host, crossSite: page };
}

/** The page and form a fill goes to. */
interface Place {
  target: PeekTarget;
  form: PeekForm;
}

/**
 * The page whose code form this session's live grant for `login` may fill now, with no card: MAIN gave the grant on
 * this session's Fill once, the code is still to come, and the form is on the grant's site.
 */
function codePlace(
  targets: readonly PeekTarget[],
  login: BookLogin,
  owner: PeekOwner,
  now: number,
): (Place & { until: number }) | null {
  for (const target of targets) {
    const grant = target.grant;
    if (grant === null || grant.owner !== owner || grant.codeDone || now >= grant.until) continue;
    if (grant.account !== login.account || grant.vaultId !== login.vaultId || grant.itemId !== login.itemId) continue;
    const form = target.forms.find((one) => one.kind === 'code' && siteOf(one.origin) === grant.site);
    if (form !== undefined) return { target, form, until: grant.until };
  }
  return null;
}

/**
 * The login form the book login fills, on the most recently focused page that has one (`targets` come in that order),
 * the page's own frame first; else why none. A code form the login lists, which only this session's live grant fills
 * with no card ({@link codePlace}), means that grant ran out, was used, or is not this session's: `timed_out`, as MAIN's
 * `no-grant`. Then: a login form only on plain http, or one the login lists only over http, is `not_https`; no login
 * form at all is `no_sign_in_page`; else none the login lists.
 */
function loginPlace(targets: readonly PeekTarget[], login: BookLogin): Place | LoginReason {
  const places = targets.flatMap((target) =>
    target.forms.filter((form) => form.kind === 'login').map((form) => ({ target, form })),
  );
  let httpsOnly = false;
  for (const place of places) {
    const verdict = siteVerdict(login.websites, place.form.origin);
    if (verdict === 'match') return place;
    if (verdict === 'not-https') httpsOnly = true;
  }
  const codeForm = targets.some((target) =>
    target.forms.some((form) => form.kind === 'code' && siteVerdict(login.websites, form.origin) === 'match'),
  );
  if (codeForm) return 'timed_out';
  if (httpsOnly || (places.length === 0 && targets.some((target) => target.httpLogin))) return 'not_https';
  return places.length === 0 ? 'no_sign_in_page' : 'login_not_for_this_site';
}

function methodsOf(login: BookLogin): Array<'password' | 'otp'> {
  return [...(login.methods.password ? (['password'] as const) : []), ...(login.methods.otp ? (['otp'] as const) : [])];
}

/** The origin a site names: a bare host is https; a path or query is dropped. Null for anything not http(s). */
export function siteOrigin(site: string): string | null {
  const url = URL.parse(site.includes('://') ? site : `https://${site}`);
  if (url === null || (url.protocol !== 'https:' && url.protocol !== 'http:')) return null;
  return url.origin;
}

export class AgentLogins implements LoginsSource {
  readonly #book: AgentLoginsDeps['book'];
  readonly #broker: LoginBroker;
  readonly #peek: AgentLoginsDeps['peek'];
  readonly #ask: LoginAsker | undefined;
  readonly #peerLed: AgentLoginsDeps['peerLed'];
  readonly #stops: AgentLoginsDeps['stops'];
  readonly #ended: AgentLoginsDeps['ended'];
  readonly #agentTabOrigin: AgentLoginsDeps['agentTabOrigin'];
  readonly #now: () => number;
  #agents = false;
  #hooks: LoginsHooks = { servedChanged: () => {} };
  /** Each fill MAIN runs for an agent: "Agents can ask to sign in" going off aborts it. */
  readonly #fills = new Set<AbortController>();
  /** Each `fill_login` past the peer check, by its session's key: {@link peerTook} aborts it. */
  readonly #local = new Map<string, Set<AbortController>>();

  constructor(deps: AgentLoginsDeps) {
    this.#book = deps.book;
    this.#peek = deps.peek;
    this.#ask = deps.ask;
    this.#peerLed = deps.peerLed;
    this.#stops = deps.stops;
    this.#ended = deps.ended;
    this.#agentTabOrigin = deps.agentTabOrigin;
    this.#now = deps.now ?? Date.now;
    this.#broker = new LoginBroker({
      dir: deps.brokerDir,
      platform: deps.platform,
      answer: (session, request, signal) => this.answer(session, request, signal),
    });
    // Sessions read the switch only when they start or load; a fill in flight reads it now.
    deps.book.onAgentsChange(() => {
      this.#hooks.servedChanged();
      void this.#agentsOn().then((on) => {
        if (!on) for (const fill of this.#fills) fill.abort();
      });
    });
  }

  attach(hooks: LoginsHooks): void {
    this.#hooks = hooks;
  }

  get endpoint(): string {
    return this.#broker.endpoint ?? '';
  }

  serves(): boolean {
    return this.#agents && this.endpoint !== '';
  }

  issueKey(mode: ChatMode): string | null {
    return this.serves() ? this.#broker.issue(mode) : null;
  }

  bindKey(key: string, sessionId: string): void {
    this.#broker.bind(key, sessionId);
  }

  revokeKey(key: string | null): void {
    this.#broker.revoke(key);
  }

  peerTook(key: string | null): void {
    for (const call of (key === null ? undefined : this.#local.get(key)) ?? []) call.abort();
  }

  async fresh(): Promise<void> {
    await this.#broker.listen();
    this.#agents = await this.#agentsOn();
  }

  secretNeedles(): string[] {
    return this.#broker.liveKeys();
  }

  /** The app quits: every key is revoked and the endpoint goes. */
  close(): Promise<void> {
    return this.#broker.close();
  }

  /** One call of a live key, as the broker hands it over: the switch, then the list or the fill. */
  async answer(session: LoginBrokerSession, request: LoginsRequest, signal: AbortSignal): Promise<LoginsAnswer> {
    if (!(await this.#agentsOn())) return loginsFailure('agents_off');
    if (request.tool === 'fill_login') return this.#fill(session, request, signal);
    return this.#list(request.site);
  }

  /**
   * One `fill_login`: the book login, then this session's code step with no card, else the page's login form, the
   * card, and on Fill once the fill. `reason` goes on the card as the agent's words. The session is read again after
   * each wait, and {@link peerTook} aborts the card and the fill: a session a peer leads by then gets none. The end or
   * Stop of what the call runs for (`stops`) aborts them too, and `stops` is read again before each fill: no live owner,
   * or another one, is `not_answered`.
   */
  async #fill(
    session: LoginBrokerSession,
    request: Extract<LoginsRequest, { tool: 'fill_login' }>,
    signal: AbortSignal,
  ): Promise<FillLoginResult> {
    const login = await this.#book.login(request.id);
    if (login === null) return loginsFailure('not_in_book');
    if (!login.methods.password && login.methods.passkey) return loginsFailure('passkey_not_supported');
    const peek = this.#peek;
    const ask = this.#ask;
    const stops = this.#stops;
    if (peek === undefined || ask === undefined || stops === undefined || session.sessionId === null) {
      return loginsFailure('unavailable');
    }
    if (this.#peerLed?.(session) !== false) return loginsFailure('unavailable');
    const sessionId = session.sessionId;
    const owner: PeekOwner = `agent:${sessionId}`;
    return this.#whileLocal(session, async (peer, led) => {
      const ends = stops(session);
      // Nothing live runs for the call (Stop or the end came first): no card, and no code with a grant either.
      if (ends === null || ends.aborted) return loginsFailure('not_answered');
      const call = AbortSignal.any([signal, peer, ends]);
      const live = (): boolean => !call.aborted && stops(session) === ends;
      const targets = await peek.targets();
      if (led()) return loginsFailure('unavailable');
      const code = codePlace(targets, login, owner, this.#now());
      if (code !== null) {
        if (!live()) return loginsFailure('not_answered');
        // The approval was the Fill once that made the grant: its end is the grant's.
        return this.#peekFill(peek, login, code, 'code', owner, call, code.until, sessionId);
      }
      const place = loginPlace(targets, login);
      if (typeof place === 'string') {
        const agentOrigin = this.#agentTabOrigin?.(sessionId) ?? null;
        if (agentOrigin !== null && siteVerdict(login.websites, agentOrigin) === 'match') {
          return loginsFailure('agent_tab_not_supported');
        }
        return loginsFailure(place);
      }
      const answer = await ask(
        session,
        {
          ...askSites(place.target, place.form),
          tab: place.target.title === '' ? null : place.target.title,
          quote: request.reason,
          title: login.title,
          username: login.username,
          vault: login.vault,
          methods: methodsOf(login),
        },
        call,
      );
      if (led()) return loginsFailure('unavailable');
      if (answer === 'too_many') return loginsFailure('too_many_asks');
      if (answer === 'deny') return loginsFailure('denied');
      // Nobody waits for a fill whose call is gone, or whose owner ended or changed.
      if (answer !== 'fill' || !live()) return loginsFailure('not_answered');
      const until = this.#now() + PEEK_APPROVAL_MS;
      const result = await this.#peekFill(peek, login, place, 'login', owner, call, until, sessionId);
      this.#dropGrantAtEnd(peek, owner, ends);
      return result;
    });
  }

  /**
   * The code grant a login fill may have left in MAIN goes when what the fill ran for ends or is stopped (at once when
   * that came first), so no later turn of the session fills a code with no card on it.
   */
  #dropGrantAtEnd(peek: NonNullable<AgentLoginsDeps['peek']>, owner: PeekOwner, ends: AbortSignal): void {
    const drop = (): void => void peek.dropGrant(owner).catch(() => {});
    if (ends.aborted) drop();
    else ends.addEventListener('abort', drop, { once: true });
  }

  /**
   * Runs `run` with a signal {@link peerTook} aborts for the session and `led`, true once it did or the session reads
   * peer-led; a failure after the abort is `unavailable`.
   */
  async #whileLocal(
    session: LoginBrokerSession,
    run: (peer: AbortSignal, led: () => boolean) => Promise<FillLoginResult>,
  ): Promise<FillLoginResult> {
    const peer = new AbortController();
    const calls = this.#local.get(session.key) ?? new Set<AbortController>();
    calls.add(peer);
    this.#local.set(session.key, calls);
    try {
      const result = await run(peer.signal, () => peer.signal.aborted || this.#peerLed?.(session) !== false);
      return result.ok || !peer.signal.aborted ? result : loginsFailure('unavailable');
    } finally {
      calls.delete(peer);
      if (calls.size === 0 && this.#local.get(session.key) === calls) this.#local.delete(session.key);
    }
  }

  /**
   * MAIN fills the form the card showed, at the origin it showed; the page moving since is `page_changed`. The call
   * going (`signal`) or the switch going off meanwhile cancels it. `until`: the end of the approval's 2 minutes. A
   * `link-off` refusal is also told to the page of `sessionId` ({@link AgentLoginsDeps.ended}).
   */
  async #peekFill(
    peek: NonNullable<AgentLoginsDeps['peek']>,
    login: BookLogin,
    place: Place,
    step: Exclude<PeekStep, 'code-only'>,
    owner: PeekOwner,
    signal: AbortSignal,
    until: number,
    sessionId: string,
  ): Promise<FillLoginResult> {
    const off = new AbortController();
    this.#fills.add(off);
    let result: PeekFillResult;
    try {
      result = await peek.fill(
        {
          guest: place.target.guest,
          frame: place.form.frame,
          origin: place.form.origin,
          pick: { book: login.id },
          step,
        },
        owner,
        AbortSignal.any([signal, off.signal]),
        until,
      );
    } finally {
      this.#fills.delete(off);
    }
    if (!result.ok && off.signal.aborted) return loginsFailure('agents_off');
    if (!result.ok) {
      // The fill reads the book again: a login removed from it meanwhile is `not-found` too.
      if (result.code === 'not-found' && (await this.#book.login(login.id)) === null)
        return loginsFailure('not_in_book');
      if (result.code === 'link-off') this.#ended?.(sessionId, { at: this.#now(), login: login.id, cause: 'link-off' });
      return loginsFailure(LOGIN_REASON_OF[result.code]);
    }
    return { ok: true, filled: result.filled, site: place.form.host, title: login.title };
  }

  /** Off when the book cannot be read. */
  async #agentsOn(): Promise<boolean> {
    try {
      return (await this.#book.state()).settings.agents;
    } catch {
      return false;
    }
  }

  /** Empty for a site no login may be filled on: plain http on a host that is not loopback, or no host at all. */
  async #list(site: string): Promise<ListLoginsResult> {
    const origin = siteOrigin(site);
    const fillable = origin === null ? null : fillableOrigin(origin);
    if (fillable === null) return [];
    const logins = await this.#book.loginsFor(fillable.origin);
    return logins
      .slice(0, LIST_LOGINS_MAX)
      .map((login) => ({ id: login.id, title: login.title, username: login.username }));
  }
}
