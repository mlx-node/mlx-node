/** Pure view rules of the Web Search page: sentences, card states, the key format check, progress lines. */

import { formatCount, formatDay, formatRelativeTime } from './format';
import { PROVIDERS } from './providers-strings';
import type {
  ProviderId,
  ProviderSelectionInput,
  ProviderState,
  ProvidersResponse,
  SearchProviderId,
} from './providers-types';

export const SEARCH_IDS: readonly SearchProviderId[] = ['duckduckgo', 'exa', 'deepseek', 'brave'];
export const PROVIDER_ORDER: readonly ProviderId[] = ['duckduckgo', 'exa', 'deepseek', 'brave', 'firecrawl'];

/** Where each provider hands out keys. */
export const KEY_PAGES: Readonly<Record<Exclude<ProviderId, 'duckduckgo'>, string>> = {
  exa: 'https://dashboard.exa.ai/api-keys',
  deepseek: 'https://platform.deepseek.com/api_keys',
  brave: 'https://api-dashboard.search.brave.com/app/keys',
  firecrawl: 'https://www.firecrawl.dev/app/api-keys',
};

/** Where credit is added (the "no credit" line). */
export const BILLING_PAGES: Readonly<Record<Exclude<ProviderId, 'duckduckgo'>, string>> = {
  exa: 'https://dashboard.exa.ai',
  deepseek: 'https://platform.deepseek.com',
  brave: 'https://api-dashboard.search.brave.com',
  firecrawl: 'https://www.firecrawl.dev/app',
};

/** `{name}` placeholders filled from `values`; an unknown name stays as written. */
export function fill(template: string, values: Readonly<Record<string, string | number>>): string {
  let out = '';
  let i = 0;
  while (i < template.length) {
    const open = template.indexOf('{', i);
    if (open === -1) break;
    const close = template.indexOf('}', open + 1);
    if (close === -1) break;
    const name = template.slice(open + 1, close);
    out += template.slice(i, open);
    out += Object.hasOwn(values, name) ? String(values[name]) : template.slice(open, close + 1);
    i = close + 1;
  }
  return out + template.slice(i);
}

export function providerName(id: ProviderId): string {
  return PROVIDERS.names[id];
}

export function roleWords(id: ProviderId): string {
  return PROVIDERS.roles[id].join(' · ');
}

export function providerById(data: ProvidersResponse, id: ProviderId): ProviderState | undefined {
  return data.providers.find((p) => p.id === id);
}

/** The key as the server will store it, or null: trimmed, 8 to 512 printable ASCII characters, no spaces. */
export function checkKeyFormat(raw: string): string | null {
  const key = raw.trim();
  if (key.length < 8 || key.length > 512) return null;
  for (let i = 0; i < key.length; i += 1) {
    const c = key.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f) return null;
  }
  return key;
}

export interface Line {
  text: string;
  tone?: 'danger' | 'warning';
}

/** The summary sentence of the Now panel (Chat and Work), plus a line per selected provider whose key failed its check. */
export function chatLines(data: ProvidersResponse): Line[] {
  const search = data.search;
  const fetch = data.fetch;
  let text: string = PROVIDERS.chatOff;
  if (search !== null && fetch === 'firecrawl') {
    text = fill(PROVIDERS.chatBoth, { search: providerName(search), fetch: providerName('firecrawl') });
  } else if (search !== null) {
    text =
      search === 'brave'
        ? PROVIDERS.chatBrave
        : search === 'duckduckgo'
          ? fill(PROVIDERS.chatSearchOnly, { search: providerName(search) })
          : fill(PROVIDERS.chatSame, { search: providerName(search) });
  } else if (fetch === 'firecrawl') {
    text = PROVIDERS.chatPagesOnly;
  }
  const lines: Line[] = [{ text }];
  for (const p of data.providers) {
    if (!p.selected) continue;
    if (p.check === 'rejected')
      lines.push({ text: fill(PROVIDERS.nowRejected, { provider: providerName(p.id) }), tone: 'danger' });
    if (p.check === 'no-credit')
      lines.push({ text: fill(PROVIDERS.nowNoCredit, { provider: providerName(p.id) }), tone: 'warning' });
  }
  return lines;
}

/** The key row of a key linked from 1Password, with its place there once the Password book was read. */
export function linkedKeyText(path: string | null): string {
  return path === null ? PROVIDERS.fromOnePassword : fill(PROVIDERS.fromOnePasswordAt, { path });
}

/** Whether the Keychain being down locks a provider's card: a key linked from 1Password is read without it. */
export function keychainLocks(p: Pick<ProviderState, 'auth' | 'linked'>, keychainDown: boolean): boolean {
  return keychainDown && p.auth === 'key' && !p.linked;
}

/** Whether Check all checks a provider: one with a key the Keychain can give, or a linked one off a remote window. */
export function checkAllTakes(
  p: Pick<ProviderState, 'auth' | 'configured' | 'linked'>,
  keychainDown: boolean,
  remote: boolean,
): boolean {
  return p.configured && !keychainLocks(p, keychainDown) && !(remote && p.linked);
}

export type BadgeState = 'no-key' | 'ready' | 'checking' | 'valid' | 'unverified' | 'rejected' | 'no-credit';

/** The status badge of a provider card. `checking` while a save or a check of this provider is in flight. */
export function badgeState(p: ProviderState, checking: boolean): BadgeState {
  if (checking) return 'checking';
  if (p.auth === 'none') return 'ready';
  if (!p.configured) return 'no-key';
  if (p.check === 'ok') return 'valid';
  if (p.check === 'rejected') return 'rejected';
  if (p.check === 'no-credit') return 'no-credit';
  return 'unverified';
}

/** The facts line of a valid key: numbers only, each part only when present. */
export function factsLine(p: ProviderState): string | null {
  if (p.check !== 'ok') return null;
  if (p.id === 'brave') return PROVIDERS.factsBrave;
  const facts = p.facts;
  if (facts === null) return null;
  if (p.id === 'firecrawl' && facts.remainingCredits !== undefined) {
    const left = formatCount(facts.remainingCredits);
    if (facts.planCredits !== undefined && facts.periodEnd !== undefined) {
      return fill(PROVIDERS.factsFirecrawl, {
        left,
        plan: formatCount(facts.planCredits),
        date: formatDay(facts.periodEnd),
      });
    }
    return fill(PROVIDERS.factsFirecrawlLeft, { left });
  }
  if (p.id === 'deepseek' && facts.balances !== undefined && facts.balances.length > 0) {
    return facts.balances
      .map((b) => fill(PROVIDERS.factsBalance, { amount: b.amount.toFixed(2), currency: b.currency }))
      .join(' · ');
  }
  return null;
}

export function checkedLine(p: ProviderState): string | null {
  return p.checkedAt === null ? null : fill(PROVIDERS.checked, { when: formatRelativeTime(p.checkedAt) });
}

/** The option of the Crawler list in use. */
export type CrawlerValue = 'firecrawl' | 'off';

/** The selection body of each Crawler option, the same from the Web Search page and the `+` menu. */
export const CRAWLER_BODIES: Readonly<Record<CrawlerValue, ProviderSelectionInput>> = {
  firecrawl: { firecrawl: true },
  off: { firecrawl: false },
};

/** From a `/providers` body or the host summary: both carry `firecrawl`. */
export function crawlerValue(data: Pick<ProvidersResponse, 'firecrawl'>): CrawlerValue {
  return data.firecrawl ? 'firecrawl' : 'off';
}

/** Who reads pages when the crawler is off: the search provider, Brave's excerpts, or nobody. */
export function crawlerOffNote(search: SearchProviderId | null): string {
  if (search === null) return PROVIDERS.crawlerOffNone;
  if (search === 'brave') return PROVIDERS.crawlerOffExcerpts;
  if (search === 'duckduckgo') return PROVIDERS.pageReadingOptional;
  return fill(PROVIDERS.crawlerOffReads, { provider: providerName(search) });
}

export interface Progress {
  /** Which part of the Use panel changed. */
  area: 'search' | 'firecrawl';
  text: string;
  /** Kept empty: web providers use the built-in MCP server rather than installed skills. */
  names: readonly string[];
  /** One sentence for the status region. */
  status: string;
}

/** The progress line of a change, read from the replies before and after it. */
export function progressOf(before: ProvidersResponse, after: ProvidersResponse): Progress | null {
  if (before.search !== after.search) {
    if (after.search === null) {
      return { area: 'search', text: PROVIDERS.offStatus, names: [], status: PROVIDERS.offStatus };
    }
    const next = providerById(after, after.search);
    const text =
      next?.auth === 'none'
        ? fill(PROVIDERS.keylessStatus, { provider: providerName(next.id) })
        : fill(PROVIDERS.selectedStatus, { provider: providerName(after.search) });
    return { area: 'search', text, names: [], status: text };
  }
  if (before.firecrawl !== after.firecrawl) {
    const text = after.firecrawl ? PROVIDERS.firecrawlOnStatus : PROVIDERS.firecrawlOffStatus;
    return { area: 'firecrawl', text, names: [], status: text };
  }
  return null;
}

/**
 * A provider that was in use and is no longer configured although the page did not remove it: its key left the
 * Keychain outside the app.
 */
export function vanished(
  before: ProvidersResponse,
  after: ProvidersResponse,
  removed: ProviderId | null,
): ProviderId | null {
  for (const p of before.providers) {
    if (!p.configured || !p.selected || p.id === removed) continue;
    const now = providerById(after, p.id);
    if (now !== undefined && !now.configured) return p.id;
  }
  return null;
}
