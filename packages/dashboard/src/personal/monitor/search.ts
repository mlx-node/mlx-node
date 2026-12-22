/** A look at a topic: one search with the provider of the settings, and the addresses nobody has seen. */

import type { ChatWebEnv } from '../../chat/agent/profiles.js';
import { parseWebResultText, type WebErrorCode, type WebSearchItem } from '../../chat/web/result-text.js';
import { PRODUCTION_DEPS, type WebDeps, WebTools } from '../../chat/web/tools.js';
import { fetchAllowed } from '../../chat/web/url-policy.js';
import type { MonitorLook, MonitorNews } from '../ports.js';
import type { PersonalSource } from '../types.js';
import { type Failed, failed, siteFailure, stopped } from './failure.js';
import { addressKey, changeData, firstData, namesOf, quoted, readSeen, shortHash, strings } from './text.js';

export const SEARCHES_A_DAY = 40;
export const MAX_SEARCH_WORDS = 200;
const RESULTS = 8;
const SEEN_VERSION = 1;
const MAX_KNOWN = 400;
const DAY_MS = 86_400_000;

/** `ProvidersService` as it is. */
export interface SearchProviders {
  settled(): Promise<void>;
  resolveLinked(options: { unlinkedOnly?: boolean; signal?: AbortSignal }): Promise<void>;
  chatWeb(): ChatWebEnv;
  markKeyCheck(provider: SearchProviderId, check: 'rejected' | 'no-credit', key: string): void;
}

type SearchProviderId = Exclude<ChatWebEnv['searchProvider'], 'none'>;

/** The searches of all monitors on one day. */
export interface SearchBudget {
  /** Takes one: null when it may go, else when the next day begins. */
  take(): number | null;
}

/** A budget that lives over restarts in one small value, such as `PersonalStore.meta`. */
export function searchBudget(options: {
  read(): string | null;
  write(value: string): void;
  /** The day in the user's zone, `YYYY-MM-DD`. */
  day(): string;
  /** When the next day begins there. */
  nextDay(): number;
  limit?: number;
}): SearchBudget {
  const limit = options.limit ?? SEARCHES_A_DAY;
  return {
    take() {
      const day = options.day();
      const [storedDay = '', storedCount = ''] = (options.read() ?? '').split(' ');
      const count = storedDay === day && /^\d{1,6}$/.test(storedCount) ? Number(storedCount) : 0;
      if (count >= limit) return options.nextDay();
      options.write(`${day} ${count + 1}`);
      return null;
    },
  };
}

const SETTINGS = 'Settings, Web search';
export const NO_PROVIDER = `Web search is not set up. Choose a provider in ${SETTINGS}.`;
const NO_KEY = `Portato does not have the key of the search provider now. Check it in ${SETTINGS}.`;

const REASONS: Readonly<Record<WebErrorCode, string>> = {
  'not-configured': NO_PROVIDER,
  'key-rejected': `The search provider did not accept the key. Check it in ${SETTINGS}.`,
  'no-credit': 'The account at the search provider has no credit left.',
  'rate-limited': 'The search provider asked Portato to come back later.',
  timeout: 'The search took too long.',
  offline: 'The search provider does not answer.',
  blocked: 'The search provider did not answer the search.',
  'no-content': 'The search provider did not answer the search.',
  'bad-request': 'The search provider did not understand the search.',
  'provider-error': 'The search did not work.',
};

/** A sentence when the words cannot be searched for; null when they can. */
export function queryProblem(query: string): string | null {
  const words = query.trim();
  if (words === '') return 'Write the words to search for.';
  return Array.from(words).length > MAX_SEARCH_WORDS
    ? `The search has too many words. Use at most ${MAX_SEARCH_WORDS} characters.`
    : null;
}

export interface TopicReaderOptions {
  providers: SearchProviders;
  budget: SearchBudget;
  now: () => number;
  online: () => Promise<boolean>;
  /** Fake providers of a test or the dev harness. */
  web?: WebDeps;
}

export class TopicReader {
  private readonly options: TopicReaderOptions;
  private last: Promise<unknown> = Promise.resolve();
  /** The provider that asked to be left alone, and until when. */
  private hold: { provider: string; until: number } | null = null;

  constructor(options: TopicReaderOptions) {
    this.options = options;
  }

  /** `none`: no provider is chosen. `no-key`: its key is not in memory, such as one 1Password has. */
  async provider(signal?: AbortSignal): Promise<{ web: ChatWebEnv; id: SearchProviderId } | 'none' | 'no-key'> {
    const { providers } = this.options;
    await providers.settled();
    // Never 1Password itself: it would ask for a finger while nobody asked for anything.
    await providers.resolveLinked({ unlinkedOnly: true, signal });
    const web = providers.chatWeb();
    if (web.searchProvider === 'none') return 'none';
    if (web.searchProvider !== 'duckduckgo' && web.searchKey === '') return 'no-key';
    return { web, id: web.searchProvider };
  }

  async look(target: { query: string }, seen: string | null, signal: AbortSignal): Promise<MonitorLook> {
    const problem = queryProblem(target.query);
    if (problem !== null) return failed('bad-request', problem);
    // One search at a time, for all monitors.
    const turn = this.last.then(() => this.search(target.query.trim(), signal));
    this.last = turn.catch(() => {});
    const items = await turn;
    return Array.isArray(items) ? compare(target.query.trim(), items, seen) : items;
  }

  private async search(query: string, signal: AbortSignal): Promise<WebSearchItem[] | Failed> {
    if (signal.aborted) return stopped();
    const provider = await this.provider(signal);
    if (signal.aborted) return stopped();
    if (provider === 'none') return failed('no-provider', NO_PROVIDER);
    if (provider === 'no-key') return failed('no-key', NO_KEY);
    const left = (this.hold?.until ?? 0) - this.options.now();
    if (this.hold?.provider === provider.id && left > 0 && left <= DAY_MS) {
      return failed('rate-limited', REASONS['rate-limited'], this.hold.until);
    }
    if (!(await this.options.online())) return siteFailure('offline');
    const nextDay = this.options.budget.take();
    if (nextDay !== null) return failed('limit', 'Personal has used its searches for today.', nextDay);
    const text = await this.ask(provider.web, query, signal);
    if (signal.aborted) return stopped();
    const result = parseWebResultText(text);
    if (result?.kind === 'search') return result.results.filter((item) => fetchAllowed(item.url));
    return this.broken(result?.kind === 'error' ? result.code : 'provider-error', provider);
  }

  private ask(web: ChatWebEnv, query: string, signal: AbortSignal): Promise<string> {
    const deps = this.options.web ?? PRODUCTION_DEPS;
    const stoppable: WebDeps = {
      ...deps,
      fetch: (input, init) =>
        deps.fetch(input, { ...init, signal: init?.signal ? AbortSignal.any([init.signal, signal]) : signal }),
    };
    return new WebTools({ ...web, ledgerFile: '' }, stoppable).call('web_search', { query, count: RESULTS });
  }

  private broken(code: WebErrorCode, provider: { web: ChatWebEnv; id: SearchProviderId }): Failed {
    if (code === 'key-rejected') this.options.providers.markKeyCheck(provider.id, 'rejected', provider.web.searchKey);
    if (code === 'no-credit') this.options.providers.markKeyCheck(provider.id, 'no-credit', provider.web.searchKey);
    if (code === 'offline') return failed('no-answer', REASONS.offline);
    if (code !== 'rate-limited') return failed(code, REASONS[code]);
    this.hold = { provider: provider.id, until: this.options.now() + DAY_MS };
    return failed(code, REASONS[code], this.hold.until);
  }
}

// ---- Compare -----------------------------------------------------------------------------------------------------

function compare(query: string, items: readonly WebSearchItem[], seen: string | null): MonitorLook {
  const of = shortHash(query.normalize('NFKC').toLowerCase());
  const known = readSeen(seen, SEEN_VERSION, of);
  const before = new Set(strings(known?.known));
  const keys = items.map((item) => shortHash(addressKey(item.url)));
  const remembered = [...new Set([...keys, ...before])].slice(0, MAX_KNOWN);
  const next = JSON.stringify({ v: SEEN_VERSION, of, known: remembered });
  if (known === null) return { type: 'first', seen: next, title: null, now: firstNews(query, items) };
  const fresh = items.filter((_, i) => !before.has(keys[i]) && keys.indexOf(keys[i]) === i);
  if (fresh.length === 0) return { type: 'same', seen: next };
  const old = items.filter((_, i) => before.has(keys[i]));
  return { type: 'news', seen: next, news: resultNews(query, fresh, old) };
}

function resultRow(item: WebSearchItem): string {
  const date = item.date === null ? '' : `, ${item.date}`;
  return `- ${quoted(item.title, 160)}${date}\n  ${item.url}\n  ${item.snippet}`;
}

function sourcesOf(items: readonly WebSearchItem[]): PersonalSource[] {
  return items.map(({ title, url }) => ({ title, url }));
}

const headOf = (query: string): string => `Web search for ${quoted(query, 200)}`;

function firstNews(query: string, items: readonly WebSearchItem[]): MonitorNews {
  const rows = items.length === 0 ? ['- The search found nothing.'] : items.map(resultRow);
  return {
    slot: shortHash(rows.join('\n')),
    summary: `First search for ${quoted(query, 100)}.`,
    data: firstData({ head: headOf(query), rows }),
    sources: sourcesOf(items),
  };
}

function resultNews(query: string, fresh: readonly WebSearchItem[], old: readonly WebSearchItem[]): MonitorNews {
  const changed = fresh.map(resultRow);
  const before = old.map((item) => `- ${quoted(item.title, 160)}`);
  const count = fresh.length === 1 ? 'One new result' : `${fresh.length} new results`;
  return {
    slot: shortHash(changed.join('\n')),
    summary: `${count}: ${namesOf(
      fresh.map((item) => item.title),
      2,
    )}.`,
    data: changeData({
      head: headOf(query),
      changed,
      before: before.length === 0 ? ['- No result of now was there at an earlier look.'] : before,
    }),
    sources: sourcesOf(fresh),
  };
}
