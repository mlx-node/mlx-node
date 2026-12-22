import { afterEach, describe, expect, it } from 'vite-plus/test';

import type { ChatWebEnv } from '../src/chat/agent/profiles.js';
import type { ProvidersService } from '../src/chat/providers/service.js';
import { PRODUCTION_DEPS } from '../src/chat/web/tools.js';
import { countsAsFailure } from '../src/personal/monitor/checker.js';
import { searchBudget, type SearchBudget, type SearchProviders } from '../src/personal/monitor/search.js';
import type { MonitorTarget } from '../src/personal/types.js';
import { type FakeProvider, type FakeScript, startFakeProvider } from './helpers/fake-providers.js';
import { as, checkerOf, type Clock, NO_PROVIDERS, signal, START } from './helpers/monitor-checker.js';

const TARGET: MonitorTarget = { type: 'search', query: 'gpu prices' };
const DAY = 86_400_000;
const servers: FakeProvider[] = [];
afterEach(async () => {
  await Promise.all(servers.splice(0).map((server) => server.close()));
});

/** The real service fits where the looks take their providers. */
const fits = (service: ProvidersService): SearchProviders => service;
void fits;

const results = (...ids: Array<number | string>): object => ({
  web: {
    results: ids.map((id) => ({
      title: `Result ${id}`,
      url: typeof id === 'string' ? id : `https://news.example.com/${id}`,
      description: `About ${id}`,
    })),
  },
});

async function setUp(script: FakeScript, options: { web?: Partial<ChatWebEnv>; budget?: SearchBudget } = {}) {
  const brave = await startFakeProvider(script);
  servers.push(brave);
  const clock: Clock = { now: START };
  const checks: string[] = [];
  const asked: unknown[] = [];
  const web: ChatWebEnv = {
    searchProvider: 'brave',
    searchKey: 'key-1234567',
    fetchProvider: 'none',
    fetchKey: '',
    ...options.web,
  };
  const checker = checkerOf(clock, {
    request: () => Promise.reject(new Error('a search reads no page')),
    providers: {
      ...NO_PROVIDERS,
      resolveLinked: (how) => {
        asked.push(how.unlinkedOnly);
        return Promise.resolve();
      },
      chatWeb: () => web,
      markKeyCheck: (provider, check) => void checks.push(`${provider} ${check}`),
    },
    web: { ...PRODUCTION_DEPS, baseUrls: { ...PRODUCTION_DEPS.baseUrls, brave: brave.baseUrl } },
    ...(options.budget === undefined ? {} : { budget: options.budget }),
  });
  return { checker, clock, checks, asked, web, requests: brave.requests };
}

describe('a look at a topic', () => {
  it('tells an address nobody has seen, under each of its spellings', async () => {
    let answer = results(1, 2);
    const { checker, requests, asked } = await setUp(() => ({ json: answer }));
    const first = as('first', await checker.look(TARGET, null, signal()));
    expect(first.now.sources).toHaveLength(2);
    expect(requests[0]?.query).toContainEqual(['q', 'gpu prices']);
    answer = results('http://www.news.example.com/2/?utm_source=mail', 1);
    const same = as('same', await checker.look(TARGET, first.seen, signal()));
    answer = results(3, 1);
    const { seen, news } = as('news', await checker.look(TARGET, same.seen, signal()));
    expect(news.summary).toBe('One new result: “Result 3”.');
    expect(news.sources).toEqual([{ title: 'Result 3', url: 'https://news.example.com/3' }]);
    expect(news.data).toBe(
      'Web search for “gpu prices”\n\nChanged:\n- “Result 3”\n  https://news.example.com/3\n  About 3\n\nBefore:\n- “Result 1”',
    );
    // A result that left the list and comes back is known.
    answer = results(2, 3);
    expect((await checker.look(TARGET, seen, signal())).type).toBe('same');
    // The person's finger is never asked for.
    expect(new Set(asked)).toEqual(new Set([true]));
  });

  it('remembers a search that found nothing', async () => {
    let answer = results();
    const { checker } = await setUp(() => ({ json: answer }));
    const first = as('first', await checker.look(TARGET, null, signal()));
    expect(first.now.data).toContain('The search found nothing.');
    answer = results(1);
    expect((await checker.look(TARGET, first.seen, signal())).type).toBe('news');
  });

  it('gives no address that is not public', async () => {
    const { checker } = await setUp(() => ({ json: results('http://192.168.1.1/admin', 1) }));
    const { now } = as('first', await checker.look(TARGET, null, signal()));
    expect(now.sources.map((source) => source.url)).toEqual(['https://news.example.com/1']);
    expect(now.data).not.toContain('192.168');
  });

  it('has forty searches a day for all monitors, over a restart and until the next day', async () => {
    let stored: string | null = null;
    let day = '2026-12-22';
    const budget = (): SearchBudget =>
      searchBudget({
        read: () => stored,
        write: (value) => void (stored = value),
        day: () => day,
        nextDay: () => START + 16 * 3_600_000,
      });
    const { checker, requests } = await setUp(() => ({ json: results(1) }), { budget: budget() });
    for (let i = 0; i < 40; i++) await checker.look({ type: 'search', query: `topic ${i}` }, null, signal());
    const over = as('failed', await checker.look(TARGET, null, signal()));
    expect(over).toMatchObject({ code: 'limit', retryAt: START + 16 * 3_600_000 });
    expect(countsAsFailure(over.code)).toBe(false);
    expect(requests).toHaveLength(40);
    expect(budget().take()).not.toBeNull();
    day = '2026-12-23';
    expect(budget().take()).toBeNull();
    expect(stored).toBe('2026-12-23 1');
    stored = 'damaged text';
    expect(budget().take()).toBeNull();
  });

  it('leaves a provider alone for a day when it asks for it, but not the one chosen instead', async () => {
    let status = 429;
    const { checker, clock, requests, web } = await setUp(() => ({ status, json: results(1) }));
    const { code, retryAt } = as('failed', await checker.look(TARGET, null, signal()));
    expect([code, retryAt]).toEqual(['rate-limited', START + DAY]);
    status = 200;
    expect(await checker.look({ type: 'search', query: 'other' }, null, signal())).toMatchObject({ retryAt });
    expect(requests).toHaveLength(1);
    web.searchProvider = 'exa';
    web.searchKey = '';
    expect(await checker.look(TARGET, null, signal())).toMatchObject({ code: 'no-key' });
    web.searchProvider = 'brave';
    web.searchKey = 'key-1234567';
    clock.now += DAY;
    expect((await checker.look(TARGET, null, signal())).type).toBe('first');
  });

  it('marks a bad key and an empty account, and says what to do', async () => {
    let status = 401;
    const { checker, checks } = await setUp(() => ({ status, json: { error: 'key-1234567' } }));
    const look = as('failed', await checker.look(TARGET, null, signal()));
    expect(look).toMatchObject({ code: 'key-rejected', retryAt: null });
    expect(look.reason).toBe('The search provider did not accept the key. Check it in Settings, Web search.');
    status = 402;
    expect(await checker.look(TARGET, null, signal())).toMatchObject({ code: 'no-credit' });
    expect(checks).toEqual(['brave rejected', 'brave no-credit']);
  });

  it('spends no search on a target that cannot be searched, on a stop, or without a network', async () => {
    let taken = 0;
    const budget: SearchBudget = { take: () => void taken++ as never };
    const none = await setUp(() => ({ json: results(1) }), { web: { searchProvider: 'none' }, budget });
    expect(await none.checker.look(TARGET, null, signal())).toMatchObject({ code: 'no-provider' });
    expect(await none.checker.look({ type: 'search', query: ' ' }, null, signal())).toMatchObject({
      code: 'bad-request',
    });
    expect(await none.checker.look(TARGET, null, AbortSignal.abort())).toMatchObject({ code: 'stopped' });
    expect(taken).toBe(0);
  });

  it('stops a search that runs', async () => {
    const { checker, requests } = await setUp(() => ({ delayMs: 5_000, json: results(1) }));
    const control = new AbortController();
    const look = checker.look(TARGET, null, control.signal);
    await expect.poll(() => requests.length).toBe(1);
    const started = performance.now();
    control.abort();
    expect(await look).toMatchObject({ code: 'stopped' });
    expect(performance.now() - started).toBeLessThan(1_000);
  });

  it('says at once when no search can work, and sends none to find out', async () => {
    const { checker, requests, web } = await setUp(() => ({ json: results(1) }));
    expect(await checker.problem(TARGET, 'person')).toBeNull();
    expect(await checker.problem({ type: 'search', query: '' }, 'person')).toBe('Write the words to search for.');
    expect(await checker.problem({ type: 'search', query: 'x'.repeat(201) }, 'agent')).toContain('200 characters');
    // A key that 1Password has can come any time.
    web.searchKey = '';
    expect(await checker.problem(TARGET, 'person')).toBeNull();
    web.searchProvider = 'none';
    expect(await checker.problem(TARGET, 'agent')).toBe(
      'Web search is not set up. Choose a provider in Settings, Web search.',
    );
    expect(requests).toEqual([]);
  });
});
