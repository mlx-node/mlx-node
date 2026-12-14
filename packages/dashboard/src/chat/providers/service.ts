/**
 * The web search providers: the selection (exactly one search provider or none, Firecrawl independent), the keys,
 * their checks, and the app skill bundles (`chat-web`, `portato`). Keys live in the Keychain; this service keeps a
 * cache filled once and refreshed only by the key routes, so no create or load path waits on the Keychain past
 * {@link KEYCHAIN_CALL_MS}. A replaced or removed key stays in memory as a redaction needle until the process exits.
 * Changes run one at a time; after each one the agent hosts are told to restart when idle.
 *
 * A key linked in the Password book wins over a Keychain key, which stays in the Keychain. Its value comes from
 * 1Password only when a session starts or loads with that provider in use ({@link ProvidersService.resolveLinked}) or
 * on Check, never on a list, so opening the page asks 1Password nothing. It is kept in memory like a Keychain key.
 */

import { join } from 'node:path';

import { ApiError } from '../../api/errors.js';
import type { ChatWebEnv } from '../agent/profiles.js';
import type { ChatPaths } from '../paths.js';
import { SkillsInstaller, type SyncResult } from '../skills/install.js';
import {
  BROWSER_SKILL_BUNDLE,
  CHAT_SKILL_BUNDLE,
  defaultSkillsDir,
  HELP_SKILL_BUNDLE,
  loadManifest,
  type SkillsManifest,
} from '../skills/manifest.js';
import type { ChatHostState } from '../types.js';
import { PROVIDER_ORIGINS } from '../web/http.js';
import { checkKeyFormat, type SecretStore } from './secrets.js';
import {
  defaultSettings,
  KEYED_PROVIDER_IDS,
  PROVIDER_IDS,
  type ProviderSettings,
  readSettings,
  repairSettings,
  writeSettings,
} from './settings.js';
import type { ProviderSource } from './source.js';
import type {
  FetchProviderId,
  KeyCheck,
  KeyedProviderId,
  ProviderCheckReply,
  ProviderFacts,
  ProviderId,
  ProviderKeyReply,
  ProviderSelectionInput,
  ProvidersResponse,
  ProviderState,
  SearchProviderId,
} from './types.js';
import { validateDuckDuckGoProvider, validateKey } from './validate.js';

/** Every Keychain call races this. */
export const KEYCHAIN_CALL_MS = 8_000;

/** How long a session start waits for the linked keys in use; a later answer restarts the idle hosts. */
export const KEY_RESOLVE_WAIT_MS = 10_000;

/** How long a Check waits for a linked key: with the key check after it, within the Control Panel's 30 s call. */
export const KEY_CHECK_WAIT_MS = 15_000;

/** After a linked key could not be read, a session start asks 1Password again only after this; a Check always asks. */
export const KEY_RESOLVE_RETRY_MS = 120_000;

const PROVIDER_NAMES: Readonly<Record<ProviderId, string>> = {
  duckduckgo: 'DuckDuckGo',
  exa: 'Exa',
  deepseek: 'DeepSeek',
  brave: 'Brave',
  firecrawl: 'Firecrawl',
};

/** The bundles every sync keeps installed, whatever the provider selection. */
const APP_BUNDLES = [CHAT_SKILL_BUNDLE, HELP_SKILL_BUNDLE, BROWSER_SKILL_BUNDLE] as const;

const KEYCHAIN_MESSAGE = 'The Keychain cannot be reached.';
const SETTINGS_UNSAVED_MESSAGE = 'The key changed, but the settings could not be saved.';
const LINKED_MESSAGE = 'This key comes from 1Password. Change it in the Password book.';
const LINKED_CHECK_MESSAGE = 'A key from 1Password can only be checked on the host Mac.';
const LINKED_READ_MESSAGE = '1Password did not give the key.';

function keychainError(): ApiError {
  return new ApiError('E_UNAVAILABLE', KEYCHAIN_MESSAGE, 'keychain-unavailable');
}

function linkedError(): ApiError {
  return new ApiError('E_CONFLICT', LINKED_MESSAGE, 'onepassword-linked');
}

/** The Password book's API key links (`PasswordBookService`). */
export interface ProviderLinks {
  /** The book key id of each linked provider; reads the book file only. */
  linked(): Promise<Map<KeyedProviderId, string>>;
  /** The linked value through 1Password, or the code it answered; `signal` aborts the read when nobody waits for it. */
  resolve(id: string, signal?: AbortSignal): Promise<{ value: string } | { code: string }>;
}

/**
 * A linked value as a key: `bad-format` when it does not look like an API key; `linkOff` when 1Password refused it
 * with "Integrate with 1Password SDKs" off.
 */
type LinkedRead = { kind: 'value'; key: string } | { kind: 'failed'; linkOff: boolean } | { kind: 'bad-format' };

interface Resolving {
  linkId: string;
  /** Epoch ms. A session start waits at most until this plus {@link KEY_RESOLVE_WAIT_MS}. */
  startedAt: number;
  done: Promise<LinkedRead>;
  /** Aborted once every caller withdrew: the read is not started, or dropped while it waits for the helper. */
  stop: AbortController;
  /** The callers still waiting; one with no signal never withdraws. */
  callers: number;
}

export interface ProvidersServiceOptions {
  paths: ChatPaths;
  secrets: SecretStore;
  skillsDir?: string;
  /** Provider origins for key checks. Production leaves it unset (the fixed provider hosts). */
  baseUrls?: Partial<Record<ProviderId, string>>;
  fetch?: typeof fetch;
  now?: () => number;
  keychainCallMs?: number;
  validateTimeoutMs?: number;
  /** The Password book's links. Without it no provider is linked. */
  links?: ProviderLinks;
}

/** What the Chat service hears from a change, and what it tells back. */
export interface ProviderHooks {
  /** The selection or a key changed: both agent hosts restart when idle. */
  changed(): void;
  /** A key became known that was not a redaction needle yet: what the pages were sent may hold it. */
  keysChanged(): void;
  /** A host still runs on the old selection with a turn in flight. */
  applyPending(): boolean;
}

type Raced<T> = { kind: 'value'; value: T } | { kind: 'timeout' } | { kind: 'error' };

export class ProvidersService implements ProviderSource {
  private readonly opts: ProvidersServiceOptions;
  private readonly now: () => number;
  private readonly installer: SkillsInstaller;
  private readonly skillsDir: string;
  private settings: ProviderSettings = defaultSettings();
  /** A provider is in the map once the Keychain answered for it: its key, or null for none. */
  private readonly keys = new Map<ProviderId, string | null>();
  /** Bumped on every cache write of a provider's key: a check or a late read that started before it is dropped. */
  private readonly generations = new Map<ProviderId, number>();
  /** Replaced and removed keys, with their provider: redaction needles until the Control Panel exits. */
  private readonly retired = new Map<string, ProviderId>();
  private readonly facts = new Map<ProviderId, ProviderFacts>();
  private readonly installed = new Map<string, boolean>();
  private keychainDown = false;
  /** The selected provider whose key was not in the Keychain at start; told to the page once. */
  private vanished: ProviderId | null = null;
  /** Providers whose Keychain write timed out and is still pending: a newer write could land before it. */
  private readonly writing = new Set<ProviderId>();
  /** The book key id of each linked provider, read at start and on each change of the book's keys. */
  private links = new Map<ProviderId, string>();
  /** The values read from 1Password for the current links. */
  private readonly linkedValues = new Map<ProviderId, string>();
  private readonly resolving = new Map<ProviderId, Resolving>();
  /** Epoch ms of the last failed read of a link. */
  private readonly resolveFailed = new Map<ProviderId, number>();
  /** Linked providers in use that a session started or loaded without: their value, once read, restarts the hosts. */
  private readonly missed = new Set<ProviderId>();
  private chain: Promise<void> = Promise.resolve();
  private started: Promise<void> | null = null;
  private hooks: ProviderHooks = { changed: () => {}, keysChanged: () => {}, applyPending: () => false };

  constructor(options: ProvidersServiceOptions) {
    this.opts = options;
    this.now = options.now ?? Date.now;
    this.skillsDir = options.skillsDir ?? defaultSkillsDir();
    this.installer = new SkillsInstaller({
      skillsDir: this.skillsDir,
      pluginsDir: options.paths.plugins,
      now: this.now,
    });
  }

  attach(hooks: ProviderHooks): void {
    this.hooks = hooks;
  }

  // ── what the hosts read (memory only) ─────────────────────────────────────────────────────────────────────────

  chatWeb(): ChatWebEnv {
    const search = this.selectedSearch();
    const fetchProvider = this.fetchProvider();
    return {
      searchProvider: search ?? 'none',
      searchKey: search === null ? '' : (this.currentKey(search) ?? ''),
      fetchProvider: fetchProvider ?? 'none',
      fetchKey: fetchProvider === null || fetchProvider === 'direct' ? '' : (this.currentKey(fetchProvider) ?? ''),
    };
  }

  workPluginDirs(options?: { browser?: boolean }): string[] {
    const dirs: string[] = [];
    if (this.installed.get(HELP_SKILL_BUNDLE) === true) dirs.push(join(this.opts.paths.plugins, HELP_SKILL_BUNDLE));
    if (options?.browser === true && this.installed.get(BROWSER_SKILL_BUNDLE) === true) {
      dirs.push(join(this.opts.paths.plugins, BROWSER_SKILL_BUNDLE));
    }
    return dirs;
  }

  keysKnown(): boolean {
    return !this.unknownKeys() && [...this.links.keys()].every((id) => this.linkedValues.has(id));
  }

  async refreshKeys(): Promise<void> {
    await this.start();
    if (!this.keychainDown) return;
    const reread = await this.rereadAll();
    await this.exclusive(async () => this.applyReread(reread));
  }

  secretNeedles(): string[] {
    const needles = new Set(this.retired.keys());
    for (const key of this.keys.values()) if (typeof key === 'string') needles.add(key);
    for (const key of this.linkedValues.values()) needles.add(key);
    return [...needles];
  }

  keyNeedles(): Array<{ provider: ProviderId; key: string }> {
    const out: Array<{ provider: ProviderId; key: string }> = [];
    for (const [id, key] of this.keys) if (typeof key === 'string') out.push({ provider: id, key });
    for (const [id, key] of this.linkedValues) if (!out.some((n) => n.key === key)) out.push({ provider: id, key });
    for (const [key, provider] of this.retired) if (!out.some((n) => n.key === key)) out.push({ provider, key });
    return out;
  }

  markKeyCheck(provider: ProviderId, check: 'rejected' | 'no-credit', key: string): void {
    void this.exclusive(async () => {
      if (key === '' || this.currentKey(provider) !== key) return;
      this.settings.checks[provider] = { status: check, at: this.now() };
      await writeSettings(this.opts.paths.providers, this.settings);
    }).catch(() => {});
  }

  /**
   * The app closes: every queued step ends first, the start-up skill sync among them. A route that only reads (a
   * session text route waits for the needles at most until its own reply) can start that sync and leave it running;
   * without this it would write `plugins/` after the runtime closed.
   */
  async close(): Promise<void> {
    for (let chain = this.chain; ; chain = this.chain) {
      await chain;
      if (this.chain === chain) return;
    }
  }

  async settled(): Promise<void> {
    await this.start();
    await this.chain;
  }

  /**
   * Before a session starts or loads: each linked provider in use whose value is not known is read from 1Password,
   * one read per link at a time, waiting at most {@link KEY_RESOLVE_WAIT_MS} from that read's start. A read that failed
   * is asked again only after {@link KEY_RESOLVE_RETRY_MS}. With `unlinkedOnly` (work a paired peer started) 1Password,
   * which may ask for Touch ID on this Mac's screen, is not asked: only a value already in memory is used, and a link
   * without one goes on as a read that failed. `signal` aborted (the work was stopped) asks nothing either; aborted
   * later, it withdraws from each read it joined, and a read all its callers left is not started, or is dropped while it
   * waits for the helper, and does not count as failed. Never throws.
   */
  async resolveLinked(options: { unlinkedOnly?: boolean; signal?: AbortSignal } = {}): Promise<void> {
    await this.start().catch(() => {});
    const wanted = this.selectedKeyedProviders().filter((id) => this.links.has(id) && !this.linkedValues.has(id));
    if (wanted.length === 0) return;
    const now = this.now();
    const reads: Resolving[] =
      options.unlinkedOnly === true || options.signal?.aborted === true
        ? []
        : wanted
            .filter(
              (id) => this.resolving.has(id) || now - (this.resolveFailed.get(id) ?? -Infinity) >= KEY_RESOLVE_RETRY_MS,
            )
            .map((id) => this.resolveLink(id, options.signal))
            .filter((read): read is Resolving => read !== null);
    const deadline = Math.min(...reads.map((read) => read.startedAt)) + KEY_RESOLVE_WAIT_MS;
    const left = deadline - now;
    if (reads.length > 0 && left > 0) {
      let timer: ReturnType<typeof setTimeout> | null = null;
      const budget = new Promise<void>((resolve) => {
        timer = setTimeout(resolve, left);
      });
      try {
        await Promise.race([Promise.all(reads.map((read) => read.done)), budget]);
      } finally {
        if (timer !== null) clearTimeout(timer);
      }
    }
    for (const id of wanted) if (this.links.has(id) && !this.linkedValues.has(id)) this.missed.add(id);
  }

  /**
   * The Password book linked or unlinked a key: the links are read again and the value of a changed link is dropped.
   * A new link (`added`) turns its provider on as a saved key does.
   */
  linksChanged(added: KeyedProviderId | null = null): Promise<void> {
    return this.start()
      .then(() => this.exclusive(() => this.reloadLinks(added)))
      .catch(() => {});
  }

  async chatSkillReady(): Promise<boolean> {
    await this.start();
    await this.chain;
    if (this.installed.get(CHAT_SKILL_BUNDLE) !== true) await this.exclusive(() => this.sync()).catch(() => {});
    return this.installed.get(CHAT_SKILL_BUNDLE) === true;
  }

  summary(): ChatHostState['providers'] {
    const search = this.selectedSearch();
    return {
      search,
      searchCheck: search === null ? null : (this.settings.checks[search]?.status ?? null),
      firecrawl: this.firecrawlOn(),
      fetch: this.fetchProvider(),
      applyPending: this.hooks.applyPending(),
    };
  }

  // ── routes ────────────────────────────────────────────────────────────────────────────────────────────────────

  /**
   * `GET /api/providers`: re-verifies the installed app skill folders. While the Keychain is marked down, every
   * provider is read again (each read bounded); keys the cache did not have yet are taken, and the mark clears when
   * all answer.
   */
  async list(): Promise<ProvidersResponse> {
    await this.start();
    const reread = this.keychainDown ? await this.rereadAll() : null;
    return this.exclusive(async () => {
      if (reread !== null) await this.applyReread(reread);
      await this.verifyInstalled();
      const reply = this.snapshot();
      this.vanished = null;
      return reply;
    });
  }

  /** `PUT /api/providers/:id/key`: checked first; a rejected key is not saved and any earlier key stays. */
  async putKey(id: ProviderId, raw: string): Promise<ProviderKeyReply> {
    if (id === 'duckduckgo') throw ApiError.badRequest('DuckDuckGo does not use an API key.');
    const key = checkKeyFormat(raw);
    if (key === null) throw ApiError.badRequest('That does not look like an API key.');
    await this.start();
    if (this.links.has(id)) throw linkedError();
    const result = await validateKey(id, key, this.validateDeps(id));
    if (result.check === 'rejected') {
      return { saved: false, check: 'rejected', providers: await this.exclusive(async () => this.snapshot()) };
    }
    return this.exclusive(async (): Promise<ProviderKeyReply> => {
      if (this.links.has(id)) throw linkedError();
      if (this.writing.has(id)) throw keychainError();
      await this.keychainWrite(
        id,
        () => this.opts.secrets.set(id, key),
        () => this.replaceKey(id, key),
      );
      this.replaceKey(id, key);
      this.recordCheck(id, result.check, result.facts);
      if (id === 'firecrawl') this.settings.firecrawl = true;
      else if (this.settings.search === null) this.settings.search = id;
      await this.afterKeyChange();
      return { saved: true, check: result.check, providers: this.snapshot() };
    });
  }

  /** `DELETE /api/providers/:id/key`: the selection that used the key is cleared. */
  async deleteKey(id: ProviderId): Promise<ProvidersResponse> {
    if (id === 'duckduckgo') throw ApiError.badRequest('DuckDuckGo does not use an API key.');
    await this.start();
    return this.exclusive(async () => {
      if (this.links.has(id)) throw linkedError();
      if (this.writing.has(id)) throw keychainError();
      await this.keychainWrite(
        id,
        () => this.opts.secrets.delete(id),
        () => this.replaceKey(id, null),
      );
      this.replaceKey(id, null);
      this.recordCheck(id, null, null);
      if (this.settings.search === id) this.settings.search = null;
      if (id === 'firecrawl') this.settings.firecrawl = false;
      await this.afterKeyChange();
      return this.snapshot();
    });
  }

  /**
   * `POST /api/providers/:id/validate`: re-reads the key from the Keychain, or a linked key from 1Password, then checks
   * it. A key route or a link change meanwhile wins: the result is dropped and the current state answers. With
   * `unlinkedOnly` (a paired peer's Check) a linked key answers 403 and is never read: 1Password may ask for Touch ID on
   * this Mac's screen.
   */
  async validate(id: ProviderId, options: { unlinkedOnly?: boolean } = {}): Promise<ProviderCheckReply> {
    await this.start();
    if (id !== 'duckduckgo' && this.links.has(id)) {
      if (options.unlinkedOnly === true) throw new ApiError('E_FORBIDDEN', LINKED_CHECK_MESSAGE);
      return this.validateLinked(id);
    }
    if (id === 'duckduckgo') {
      const result = await validateDuckDuckGoProvider(this.validateDeps(id));
      return this.exclusive(async () => {
        this.recordCheck(id, result.check, null);
        await writeSettings(this.opts.paths.providers, this.settings);
        return { check: result.check, providers: this.snapshot() };
      });
    }
    const generation = this.generation(id);
    const pending = (async () => this.opts.secrets.get(id))();
    const read = await this.race(() => pending);
    if (read.kind !== 'value') {
      this.keychainDown = true;
      if (read.kind === 'timeout') {
        pending.then(
          (value) => void this.exclusive(async () => this.applyRead(id, value, generation)).catch(() => {}),
          () => {},
        );
      }
      throw keychainError();
    }
    const key = read.value;
    const result = key === null ? null : await validateKey(id, key, this.validateDeps(id));
    return this.exclusive(async () => {
      // A link made meanwhile is a key this Check never read.
      if (this.generation(id) !== generation || this.links.has(id)) {
        const current = this.configured(id) ? (this.settings.checks[id]?.status ?? null) : null;
        return { check: current, providers: this.snapshot() };
      }
      this.keychainDown = this.unknownKeys();
      const changed = this.keys.get(id) !== key;
      this.replaceKey(id, key);
      this.recordCheck(id, result?.check ?? null, result?.facts ?? null);
      repairSettings(this.settings, (p) => this.knownConfigured(p));
      try {
        await writeSettings(this.opts.paths.providers, this.settings);
      } finally {
        if (changed) this.hooks.changed();
      }
      return { check: result?.check ?? null, providers: this.snapshot() };
    });
  }

  /** `PUT /api/providers/selection`. */
  async select(input: ProviderSelectionInput): Promise<ProvidersResponse> {
    await this.start();
    return this.exclusive(async () => {
      const previous = { ...this.settings, checks: { ...this.settings.checks } };
      const next = { ...previous, checks: { ...previous.checks } };
      if (input.search !== undefined) {
        if (input.search !== null && !this.configured(input.search)) throw this.needsKey(input.search);
        next.search = input.search;
      }
      if (input.firecrawl !== undefined) {
        if (input.firecrawl && !this.configured('firecrawl')) throw this.needsKey('firecrawl');
        next.firecrawl = input.firecrawl;
      }
      const changed = next.search !== previous.search || next.firecrawl !== previous.firecrawl;
      this.settings = next;
      try {
        await writeSettings(this.opts.paths.providers, this.settings);
      } catch (error) {
        this.settings = previous;
        throw error;
      }
      if (changed) this.hooks.changed();
      return this.snapshot();
    });
  }

  // ── internals ─────────────────────────────────────────────────────────────────────────────────────────────────

  /** First use: settings, the key cache (every read bounded), the invariants, the app skill folders. */
  private start(): Promise<void> {
    this.started ??= this.exclusive(async () => {
      this.settings = await readSettings(this.opts.paths.providers);
      this.links = await this.readLinks();
      await Promise.all(KEYED_PROVIDER_IDS.map((id) => this.fill(id)));
      const wanted = this.selectedKeyedProviders();
      const repaired = repairSettings(this.settings, (p) => this.knownConfigured(p));
      this.vanished = wanted.find((p) => !this.selectedKeyedProviders().includes(p)) ?? null;
      if (repaired) await writeSettings(this.opts.paths.providers, this.settings).catch(() => {});
      await this.sync().catch(() => {});
    });
    return this.started;
  }

  private async fill(id: (typeof KEYED_PROVIDER_IDS)[number]): Promise<void> {
    const pending = (async () => this.opts.secrets.get(id))();
    const read = await this.race(() => pending);
    if (read.kind === 'value') {
      this.keys.set(id, read.value);
      return;
    }
    this.keychainDown = true;
    if (read.kind === 'timeout') {
      // The native call is left to finish; its answer fills the cache when it comes.
      pending.then(
        (value) => {
          if (this.keys.has(id)) return;
          this.replaceKey(id, value);
          this.keychainDown = this.unknownKeys();
          this.hooks.changed();
        },
        () => {},
      );
    }
  }

  private race<T>(call: () => Promise<T>): Promise<Raced<T>> {
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve({ kind: 'timeout' }), this.opts.keychainCallMs ?? KEYCHAIN_CALL_MS);
      let pending: Promise<T>;
      try {
        pending = call();
      } catch {
        clearTimeout(timer);
        resolve({ kind: 'error' });
        return;
      }
      pending.then(
        (value) => {
          clearTimeout(timer);
          resolve({ kind: 'value', value });
        },
        () => {
          clearTimeout(timer);
          resolve({ kind: 'error' });
        },
      );
    });
  }

  /**
   * A Keychain write. A failure is `keychain-unavailable`. After a timeout the provider takes no other write until
   * this one settles; a late success then completes the change under the lock.
   */
  private async keychainWrite(id: ProviderId, call: () => Promise<void>, late: () => void): Promise<void> {
    this.writing.add(id);
    const pending = (async () => call())();
    const result = await this.race(() => pending);
    if (result.kind !== 'timeout') this.writing.delete(id);
    if (result.kind === 'value') {
      this.keychainDown = false;
      return;
    }
    this.keychainDown = true;
    if (result.kind === 'timeout') {
      pending.then(
        () => void this.exclusive(async () => this.lateWrite(id, late)).catch(() => {}),
        () => this.writing.delete(id),
      );
    }
    throw keychainError();
  }

  private async lateWrite(id: ProviderId, late: () => void): Promise<void> {
    this.writing.delete(id);
    try {
      late();
      this.keychainDown = this.unknownKeys();
      if (repairSettings(this.settings, (p) => this.knownConfigured(p))) {
        await writeSettings(this.opts.paths.providers, this.settings).catch(() => {});
      }
    } finally {
      this.hooks.changed();
    }
  }

  /** True while the Keychain has not answered for some provider. */
  private unknownKeys(): boolean {
    return KEYED_PROVIDER_IDS.some((p) => !this.keys.has(p));
  }

  private generation(id: ProviderId): number {
    return this.generations.get(id) ?? 0;
  }

  /** A late Keychain read of one provider, taken only when no key route changed the key since it started. */
  private async applyRead(id: ProviderId, value: string | null, generation: number): Promise<void> {
    if (this.generation(id) !== generation) return;
    const changed = this.keys.get(id) !== value;
    this.replaceKey(id, value);
    this.keychainDown = this.unknownKeys();
    if (repairSettings(this.settings, (p) => this.knownConfigured(p))) {
      await writeSettings(this.opts.paths.providers, this.settings).catch(() => {});
    }
    if (changed) this.hooks.changed();
  }

  private async rereadAll(): Promise<Array<{ id: ProviderId; generation: number; read: Raced<string | null> }>> {
    return Promise.all(
      KEYED_PROVIDER_IDS.map(async (id) => {
        const generation = this.generation(id);
        return { id, generation, read: await this.race(() => this.opts.secrets.get(id)) };
      }),
    );
  }

  /** Keys come only from the key routes once known; a re-read fills only the providers the cache never had. */
  private async applyReread(
    reads: ReadonlyArray<{ id: ProviderId; generation: number; read: Raced<string | null> }>,
  ): Promise<void> {
    let added = false;
    for (const { id, generation, read } of reads) {
      if (read.kind !== 'value' || this.keys.has(id) || this.generation(id) !== generation) continue;
      this.replaceKey(id, read.value);
      added = true;
    }
    this.keychainDown = reads.some((r) => r.read.kind !== 'value') || this.unknownKeys();
    if (!added) return;
    if (repairSettings(this.settings, (p) => this.knownConfigured(p))) {
      await writeSettings(this.opts.paths.providers, this.settings).catch(() => {});
    }
    this.hooks.changed();
  }

  private replaceKey(id: ProviderId, key: string | null): void {
    const old = this.keys.get(id);
    const grew = typeof key === 'string' && !this.secretNeedles().includes(key);
    if (typeof old === 'string' && old !== key) this.retired.set(old, id);
    this.keys.set(id, key);
    this.generations.set(id, this.generation(id) + 1);
    if (grew) this.hooks.keysChanged();
  }

  private recordCheck(id: ProviderId, check: KeyCheck | null, facts: ProviderFacts | null): void {
    if (check === null) delete this.settings.checks[id];
    else this.settings.checks[id] = { status: check, at: this.now() };
    if (facts === null) this.facts.delete(id);
    else this.facts.set(id, facts);
  }

  /** The key already changed in the Keychain and the cache: the settings are saved, and the hosts hear it either way. */
  private async afterKeyChange(): Promise<void> {
    try {
      try {
        await writeSettings(this.opts.paths.providers, this.settings);
      } catch {
        throw new ApiError('E_INTERNAL', SETTINGS_UNSAVED_MESSAGE);
      }
    } finally {
      this.hooks.changed();
    }
  }

  private selectedKeyedProviders(): ProviderId[] {
    const selected: ProviderId[] = [];
    if (this.settings.search !== null && this.settings.search !== 'duckduckgo') selected.push(this.settings.search);
    if (this.settings.firecrawl) selected.push('firecrawl');
    return selected;
  }

  /**
   * Installs the app skill bundles (`chat-web`, `portato`) and removes every other folder (including legacy provider
   * bundles).
   */
  private async sync(): Promise<SyncResult> {
    let result: SyncResult;
    try {
      result = await this.installer.sync(APP_BUNDLES);
    } catch (error) {
      for (const id of APP_BUNDLES) this.installed.set(id, false);
      throw error;
    }
    for (const id of APP_BUNDLES) this.installed.set(id, result[id] === 'ok');
    return result;
  }

  /** Verifies only the app skill bundles. */
  private async verifyInstalled(): Promise<void> {
    const manifest = this.manifest();
    for (const id of APP_BUNDLES) {
      const ok = manifest !== null && (await this.installer.verified(id, manifest).catch(() => false));
      this.installed.set(id, ok);
    }
  }

  private manifest(): SkillsManifest | null {
    try {
      return loadManifest(this.skillsDir);
    } catch {
      return null;
    }
  }

  private exclusive<T>(run: () => Promise<T>): Promise<T> {
    const next = this.chain.then(run, run);
    this.chain = next.then(
      () => {},
      () => {},
    );
    return next;
  }

  private validateDeps(id: ProviderId): { baseUrl: string; fetch: typeof fetch; timeoutMs?: number } {
    return {
      baseUrl: this.opts.baseUrls?.[id] ?? PROVIDER_ORIGINS[id],
      fetch: this.opts.fetch ?? ((input, init) => fetch(input, init)),
      timeoutMs: this.opts.validateTimeoutMs,
    };
  }

  private configured(id: ProviderId): boolean {
    return id === 'duckduckgo' || this.links.has(id) || typeof this.keys.get(id) === 'string';
  }

  /** null when the Keychain has not answered for this provider and no key is linked. */
  private knownConfigured(id: ProviderId): boolean | null {
    return this.links.has(id) || this.keys.has(id) ? this.configured(id) : null;
  }

  /** The key a provider uses now: the linked value when linked (null until read), else the Keychain key. */
  private currentKey(id: ProviderId): string | null {
    if (this.links.has(id)) return this.linkedValues.get(id) ?? null;
    return this.keys.get(id) ?? null;
  }

  private async readLinks(): Promise<Map<ProviderId, string>> {
    if (this.opts.links === undefined) return new Map();
    try {
      return new Map(await this.opts.links.linked());
    } catch {
      return new Map(this.links);
    }
  }

  private async reloadLinks(added: KeyedProviderId | null): Promise<void> {
    const next = await this.readLinks();
    let changed = false;
    for (const id of KEYED_PROVIDER_IDS) {
      if (this.links.get(id) === next.get(id)) continue;
      changed = true;
      this.dropLinked(id);
      this.recordCheck(id, null, null);
    }
    this.links = next;
    if (added !== null && next.has(added)) {
      if (added === 'firecrawl') {
        changed ||= !this.settings.firecrawl;
        this.settings.firecrawl = true;
      } else if (this.settings.search === null) {
        this.settings.search = added;
        changed = true;
      }
    }
    if (!changed) return;
    repairSettings(this.settings, (p) => this.knownConfigured(p));
    try {
      await writeSettings(this.opts.paths.providers, this.settings).catch(() => {});
    } finally {
      this.hooks.changed();
    }
  }

  /**
   * The link went or changed: its value stays a redaction needle, and a read still running is stopped, so MAIN drops it
   * if the helper has not started it, and is not taken.
   */
  private dropLinked(id: ProviderId): void {
    const old = this.linkedValues.get(id);
    if (old !== undefined) this.retired.set(old, id);
    this.linkedValues.delete(id);
    this.resolving.get(id)?.stop.abort();
    this.resolving.delete(id);
    this.resolveFailed.delete(id);
    this.missed.delete(id);
  }

  /**
   * One read of a link's value at a time, which `signal`'s caller joins; its answer is kept only while the link is the
   * same. The read is aborted once every caller's signal did (a caller with none never withdraws), and a stopped read
   * is never joined again: the next caller starts another.
   */
  private resolveLink(id: ProviderId, signal?: AbortSignal): Resolving | null {
    const links = this.opts.links;
    const linkId = this.links.get(id);
    if (links === undefined || linkId === undefined) return null;
    const running = this.resolving.get(id);
    if (running !== undefined && running.linkId === linkId && !running.stop.signal.aborted) {
      this.join(running, signal);
      return running;
    }
    const stop = new AbortController();
    const read: Resolving = {
      linkId,
      startedAt: this.now(),
      stop,
      callers: 0,
      done: (async (): Promise<LinkedRead> => {
        let answer: { value: string } | { code: string };
        try {
          answer = await links.resolve(linkId, stop.signal);
        } catch {
          answer = { code: 'failed' };
        }
        const key = 'value' in answer ? checkKeyFormat(answer.value) : null;
        const result: LinkedRead =
          key !== null
            ? { kind: 'value', key }
            : 'value' in answer
              ? { kind: 'bad-format' }
              : { kind: 'failed', linkOff: answer.code === 'link-off' };
        await this.exclusive(async () => this.landLinked(id, read, result)).catch(() => {});
        return result;
      })(),
    };
    this.resolving.set(id, read);
    this.join(read, signal);
    return read;
  }

  /** One more caller of `read`; its signal aborting withdraws it, and the last one out stops the read. */
  private join(read: Resolving, signal: AbortSignal | undefined): void {
    read.callers += 1;
    if (signal === undefined) return;
    const withdraw = (): void => {
      read.callers -= 1;
      if (read.callers === 0) read.stop.abort();
    };
    if (signal.aborted) {
      withdraw();
      return;
    }
    signal.addEventListener('abort', withdraw, { once: true });
    void read.done.then(() => signal.removeEventListener('abort', withdraw));
  }

  private landLinked(id: ProviderId, read: Resolving, result: LinkedRead): void {
    if (this.resolving.get(id) === read) this.resolving.delete(id);
    if (this.links.get(id) !== read.linkId) return;
    if (result.kind !== 'value') {
      // A read every caller left was dropped, not refused: the next one is not held back.
      if (!read.stop.signal.aborted) this.resolveFailed.set(id, this.now());
      return;
    }
    this.resolveFailed.delete(id);
    const old = this.linkedValues.get(id);
    const missed = this.missed.delete(id);
    if (old === result.key) return;
    const grew = !this.secretNeedles().includes(result.key);
    if (old !== undefined) this.retired.set(old, id);
    this.linkedValues.set(id, result.key);
    if (grew) this.hooks.keysChanged();
    if (old !== undefined || missed) this.hooks.changed();
  }

  /**
   * Check of a linked key: read again from 1Password, then checked like a Keychain key. A read that fails is 503
   * `onepassword-key`, or `onepassword-link-off` when 1Password's SDK switch is off.
   */
  private async validateLinked(id: KeyedProviderId): Promise<ProviderCheckReply> {
    const read = this.resolveLink(id);
    if (read === null) throw new ApiError('E_UNAVAILABLE', LINKED_READ_MESSAGE, 'onepassword-key');
    let timer: ReturnType<typeof setTimeout> | null = null;
    const budget = new Promise<null>((resolve) => {
      timer = setTimeout(() => resolve(null), KEY_CHECK_WAIT_MS);
    });
    let result: LinkedRead | null;
    try {
      result = await Promise.race([read.done, budget]);
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
    // A read the link's change stopped answers failed: that Check answers the current state below.
    if (result === null || (result.kind === 'failed' && this.links.get(id) === read.linkId)) {
      const linkOff = result?.kind === 'failed' && result.linkOff;
      throw new ApiError('E_UNAVAILABLE', LINKED_READ_MESSAGE, linkOff ? 'onepassword-link-off' : 'onepassword-key');
    }
    const checked = result.kind === 'value' ? await validateKey(id, result.key, this.validateDeps(id)) : null;
    return this.exclusive(async () => {
      if (this.links.get(id) !== read.linkId) {
        const current = this.configured(id) ? (this.settings.checks[id]?.status ?? null) : null;
        return { check: current, providers: this.snapshot() };
      }
      const check = checked?.check ?? 'rejected';
      this.recordCheck(id, check, checked?.facts ?? null);
      await writeSettings(this.opts.paths.providers, this.settings);
      return { check, providers: this.snapshot() };
    });
  }

  private selectedSearch(): SearchProviderId | null {
    const search = this.settings.search;
    return search !== null && this.configured(search) ? search : null;
  }

  private firecrawlOn(): boolean {
    return this.settings.firecrawl && this.configured('firecrawl');
  }

  private fetchProvider(): FetchProviderId | null {
    if (this.settings.firecrawl) return this.firecrawlOn() ? 'firecrawl' : null;
    const search = this.selectedSearch();
    return search === 'duckduckgo' ? 'direct' : search;
  }

  private needsKey(id: ProviderId): ApiError {
    return new ApiError('E_CONFLICT', `Add a key for ${PROVIDER_NAMES[id]} first.`);
  }

  private snapshot(): ProvidersResponse {
    const search = this.selectedSearch();
    const firecrawl = this.firecrawlOn();
    const providers = PROVIDER_IDS.map((id): ProviderState => {
      const check = this.settings.checks[id];
      const configured = this.configured(id);
      const selected = id === 'firecrawl' ? firecrawl : search === id;
      return {
        id,
        auth: id === 'duckduckgo' ? 'none' : 'key',
        role: id === 'firecrawl' ? 'crawl' : 'search',
        configured,
        linked: this.links.has(id),
        check: configured ? (check?.status ?? null) : null,
        checkedAt: configured ? (check?.at ?? null) : null,
        selected,
        facts: configured ? (this.facts.get(id) ?? null) : null,
      };
    });
    return {
      search,
      firecrawl,
      fetch: this.fetchProvider(),
      providers,
      chatSkill: { installed: this.installed.get(CHAT_SKILL_BUNDLE) === true },
      keychain: this.keychainDown ? 'unavailable' : 'ok',
      applyPending: this.hooks.applyPending(),
      vanished: this.vanished,
    };
  }
}
