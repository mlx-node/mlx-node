import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { MAX_RESPONSE_BYTES } from '../src/chat/web/http.js';
import { countsAsFailure } from '../src/personal/monitor/checker.js';
import { networkProbe } from '../src/personal/monitor/network.js';
import { askedWait, redirectTarget } from '../src/personal/monitor/site-reader.js';
import { addressKey, DATA_CHARS, rowsWithin } from '../src/personal/monitor/text.js';
import type { MonitorTarget } from '../src/personal/types.js';
import { as, checkerOf, type Clock, scripted, signal, START } from './helpers/monitor-checker.js';
import { type FakeSite, startSite } from './helpers/monitor-site.js';
import { testService } from './helpers/personal-service.js';
import { monitor } from './helpers/personal-store.js';

const HOUR = 3_600_000;
const DAY = 24 * HOUR;
let site: FakeSite;
let clock: Clock;

beforeEach(async () => {
  site = await startSite();
  clock = { now: START };
});
afterEach(() => site.close());

const page = (path: string, lookFor: string | null = null, host?: string): MonitorTarget => ({
  type: 'page',
  url: site.url(path, host),
  lookFor,
});
const shop = (price: string, more = ''): string =>
  `<html><head><title>GPU shop</title></head><body><main><h1>RTX card</h1><p>Price: ${price} €</p>${more}</main></body></html>`;

describe('a page', () => {
  it('remembers at the first look, is quiet while nothing changes, and gives old and new value of a number', async () => {
    const checker = checkerOf(clock, site);
    site.set('/card', shop('1,599.00'));
    const first = as('first', await checker.look(page('/card'), null, signal()));
    expect(first.title).toBe('GPU shop');
    expect(first.now.data).toContain('First look: nothing to compare with.');
    expect(first.now.data).toContain('Price: 1,599.00 €');
    expect(first.now.sources).toEqual([{ title: 'GPU shop', url: site.url('/card') }]);

    const same = as('same', await checker.look(page('/card'), first.seen, signal()));
    site.set('/card', shop('1,499.00', '<p>Tickets for the launch are on sale until Friday evening at the door.</p>'));
    const { news, seen } = as('news', await checker.look(page('/card'), same.seen, signal()));
    expect(news.summary).toBe('1,599.00 is now 1,499.00; one paragraph is new.');
    expect(news.data).toBe(
      [
        'Page: “GPU shop”',
        '',
        'Changed:',
        '- Number: 1,599.00 is now 1,499.00, in “Price: 1,499.00 €” (after “RTX card”)',
        '- New: “Tickets for the launch are on sale until Friday evening at the door.”',
        '',
        'Before:',
        '- “Price: 1,599.00 €” (after “RTX card”)',
      ].join('\n'),
    );
    expect((await checker.look(page('/card'), seen, signal())).type).toBe('same');
  });

  it('finds the same change, under the same key, until its run ended well', async () => {
    const checker = checkerOf(clock, site);
    site.set('/card', shop('1599'));
    const { seen } = as('first', await checker.look(page('/card'), null, signal()));
    site.set('/card', shop('1499'));
    const one = as('news', await checker.look(page('/card'), seen, signal()));
    clock.now += HOUR;
    const two = as('news', await checker.look(page('/card'), seen, signal()));
    expect(two.news).toEqual(one.news);
    site.set('/card', shop('1399'));
    expect(as('news', await checker.look(page('/card'), seen, signal())).news.slot).not.toBe(one.news.slot);
  });

  it('compares only the text around the words, and tells when they come and go', async () => {
    const checker = checkerOf(clock, site);
    const target = page('/show', 'tickets');
    const body = (tickets: string, news: string): string =>
      `<title>Show</title><h1>The show</h1><p>About us</p>${tickets}<p>Middle</p><p>Far away</p><p>${news}</p>`;
    site.set('/show', body('<p>Tickets on sale</p>', 'one'));
    const first = as('first', await checker.look(target, null, signal()));
    expect(first.now.data).toContain('Page: “Show”, only the text around “tickets”');
    expect(first.now.data).not.toContain('Far away');
    site.set('/show', body('<p>Tickets on sale</p>', 'two'));
    const same = as('same', await checker.look(target, first.seen, signal()));
    site.set('/show', body('', 'three'));
    const gone = as('news', await checker.look(target, same.seen, signal()));
    expect(gone.news.data).toContain('- The page does not have “tickets” any more.\n- Gone: “About us”');
    expect(gone.news.data).not.toContain('Far away');
    site.set('/show', body('<p>Tickets sold out</p>', 'four'));
    const { news, seen } = as('news', await checker.look(target, gone.seen, signal()));
    expect(news.data).toContain('- The page has “tickets” now.\n- New: “Tickets sold out”');
    expect(news.data).not.toContain('Gone');
    site.set('/show', body('<p>Tickets sold out</p>', 'five'));
    expect((await checker.look(target, seen, signal())).type).toBe('same');
  });

  it('compares all of a page that does not have the words, and says so', async () => {
    const checker = checkerOf(clock, site);
    const target = page('/lamp', 'price');
    const lamp = (price: string): string => `<title>Lamp</title><h1>Desk lamp</h1><p>${price} €</p><p>In stock</p>`;
    site.set('/lamp', lamp('2,399.00'));
    const first = as('first', await checker.look(target, null, signal()));
    expect(first.now.data).toMatch(
      /^Page: “Lamp”\. The page does not have “price”, so all of it is compared\.[^]*- 2,399\.00 €/,
    );
    site.set('/lamp', lamp('1,799.00'));
    const { news, seen } = as('news', await checker.look(target, first.seen, signal()));
    expect(news.summary).toBe('2,399.00 is now 1,799.00.');
    expect(news.data).toContain('The page does not have “price”, so all of it is compared.');
    expect((await checker.look(target, seen, signal())).type).toBe('same');
  });

  it('shows the start of what it read in the row of its monitor', async () => {
    const test = await testService({ deps: { checker: () => checkerOf(clock, site) } });
    const target = page('/lamp', 'price') as Extract<MonitorTarget, { type: 'page' }>;
    site.set(
      '/lamp',
      `<title>${'Lamp shop '.repeat(20)}</title><h1>Desk lamp</h1><ul><li>24.00 €</li></ul><p>${'Text '.repeat(100)}</p>`,
    );
    const { id } = await test.service.addJob(monitor({ reads: 'nothing', target }));
    await expect.poll(() => test.service.job(id).job.checkedAt).not.toBeNull();
    const { lastRead } = test.service.job(id).job;
    expect(lastRead).toMatchObject({
      text: expect.stringMatching(/^Desk lamp · 24\.00 € · Text Text/),
      lacksWords: true,
    });
    expect([lastRead!.title!.length, lastRead!.text.length].map((length) => length < 150)).toEqual([true, true]);
    expect(lastRead!.title).toMatch(/^Lamp shop .*…$/);
    // What was read for another target says nothing about this one.
    const changed = await test.service.patchJob(id, { target: { ...target, lookFor: 'lamp' } });
    expect(changed).not.toHaveProperty('lastRead');
    await test.service.close();
  });

  it('names what it starts to leave out, once', async () => {
    const checker = checkerOf(clock, site);
    const text = Array.from({ length: 14 }, (_, i) => `<p>Paragraph ${'abcdefghijklmn'[i]} of the page</p>`).join('');
    let seen: string | null = null;
    const ignored: unknown[] = [];
    for (const visitors of ['101', '102', '105', '109', '113']) {
      site.set('/count', `${text}<p>Visitors today: ${visitors}</p>`);
      const look = await checker.look(page('/count'), seen, signal());
      if (look.type === 'failed') throw new Error(look.code);
      seen = look.seen;
      ignored.push('ignored' in look ? look.ignored : look.type);
    }
    expect(ignored).toEqual(['first', 'news', 'news', ['Visitors today: 109'], 'same']);
  });

  it('asks with the validators of the last look, and only the address that gave them', async () => {
    const checker = checkerOf(clock, site);
    site.set('/old', { status: 302, headers: { Location: '/new' } });
    site.set('/new', { body: shop('5'), headers: { ETag: '"v1"' } });
    const { seen } = as('first', await checker.look(page('/old'), null, signal()));
    const same = as('same', await checker.look(page('/old'), seen, signal()));
    expect(site.requests.map(({ path, headers }) => [path, headers['if-none-match']])).toEqual([
      ['/old', undefined],
      ['/new', undefined],
      ['/old', undefined],
      ['/new', '"v1"'],
    ]);
    site.set('/new', { body: shop('6'), headers: { ETag: '"v2"' } });
    as('news', await checker.look(page('/old'), same.seen, signal()));
  });

  it('starts again when the target changed or the memory is damaged or of another version', async () => {
    const checker = checkerOf(clock, site);
    site.set('/card', shop('5'));
    const { seen } = as('first', await checker.look(page('/card'), null, signal()));
    expect((await checker.look(page('/card', 'price'), seen, signal())).type).toBe('first');
    for (const bad of ['', '{', '[]', 'null', '"x"', seen.replace('"v":1', '"v":2')]) {
      expect((await checker.look(page('/card'), bad, signal())).type).toBe('first');
    }
    const odd = JSON.stringify({ ...JSON.parse(seen), units: 7, ids: { a: 1 }, streaks: ['x'] });
    expect((await checker.look(page('/card'), odd, signal())).type).toBe('news');
  });

  it('keeps its memory and what a run reads within their limits', async () => {
    const checker = checkerOf(clock, site);
    const big = (word: string): string =>
      Array.from({ length: 6_000 }, (_, i) => `<p>${word} paragraph ${i} with some words ${'x'.repeat(90)}</p>`).join(
        '',
      );
    site.set('/big', big('Old'));
    const first = as('first', await checker.look(page('/big'), null, signal()));
    site.set('/big', big('New'));
    const { news, seen } = as('news', await checker.look(page('/big'), first.seen, signal()));
    for (const text of [first.now.data, news.data]) {
      expect(text.length).toBeLessThan(DATA_CHARS);
      expect(text).toMatch(/- and \d+ more/);
    }
    expect(news.data).toContain('Before:');
    expect(seen.length).toBeLessThan(120_000);
    site.set('/big', `${big('New')}<p>One more</p>`);
    // The end of a huge page is past what is compared; nothing before it changed.
    expect((await checker.look(page('/big'), seen, signal())).type).toBe('same');
  });

  it('still sees a change in the part whose text it does not keep', async () => {
    const checker = checkerOf(clock, site);
    const long = (last: string): string =>
      `${Array.from({ length: 700 }, (_, i) => `<p>Paragraph ${i} ${'word '.repeat(15)}</p>`).join('')}<p>${last}</p>`;
    site.set('/long', long('The last paragraph of the page is about the summer.'));
    const { seen } = as('first', await checker.look(page('/long'), null, signal()));
    site.set('/long', long('The last paragraph of the page is about the winter.'));
    const { news } = as('news', await checker.look(page('/long'), seen, signal()));
    expect(news.data).toContain('about the winter');
    expect(news.data).toContain('a paragraph far down the page');
  });

  it('says so when a page has no text to read', async () => {
    const checker = checkerOf(clock, site);
    site.set('/app', '<html><body><div id="root"></div><noscript>Turn on JavaScript</noscript></body></html>');
    site.set('/file', { type: 'application/pdf', body: '%PDF' });
    site.set('/packed', { body: Buffer.from([31, 139, 8, 0]), headers: { 'Content-Encoding': 'gzip' } });
    for (const path of ['/app', '/file', '/packed']) {
      expect(await checker.look(page(path), null, signal())).toMatchObject({ type: 'failed', code: 'no-text' });
    }
  });

  it('takes no question about cookies, no sign-in and no check for robots for the page', async () => {
    const checker = checkerOf(clock, site);
    site.set('/card', shop('5'));
    const { seen } = as('first', await checker.look(page('/card'), null, signal()));
    const failure = async (): Promise<unknown> => {
      const look = await checker.look(page('/card'), seen, signal());
      return look.type === 'failed' ? look.code : look.type;
    };
    site.set('/card', '<h1>shop.example.com</h1><p>Checking your browser before you go on.</p>');
    expect(await failure()).toBe('no-text');
    site.set('/card', { status: 302, headers: { Location: '/consent/choose?next=/card' } });
    site.set(
      '/consent/choose?next=/card',
      `<h1>Your choice</h1>${'<p>We and our partners use cookies.</p>'.repeat(90)}`,
    );
    expect(await failure()).toBe('no-text');
    site.set('/card', { status: 302, headers: { Location: '/account/login.aspx?next=/card' } });
    site.set('/account/login.aspx?next=/card', '<h1>Welcome back</h1><p>Sign in with your mail address.</p>');
    expect(await failure()).toBe('sign-in');
    expect(await checker.problem(page('/card'), 'person')).toBe(
      'The page asks for a sign-in, so Portato cannot read it.',
    );
    expect(['no-text', 'sign-in'].map(countsAsFailure)).toEqual([true, true]);
  });

  it('compares the first part of a page that is too big, and nothing that only moved over its end', async () => {
    const checker = checkerOf(clock, site);
    const markup = `<!--${'x'.repeat(2_200)}-->`;
    const rows = Array.from({ length: 1_000 }, (_, i) => `<p>Offer ${i}</p>${markup}`);
    const more = Array.from({ length: 5 }, (_, i) => `<p>Fresh offer ${'abcde'[i]}</p>${markup}`);
    expect(rows.join('').length).toBeGreaterThan(MAX_RESPONSE_BYTES);
    site.set('/offers', rows.join(''));
    const first = as('first', await checker.look(page('/offers'), null, signal()));
    expect(first.now.data).toContain('Now:\n- Only the first part of the page is compared.\n- Offer 0');
    site.set('/offers', [...more, ...rows].join(''));
    const { news, seen } = as('news', await checker.look(page('/offers'), first.seen, signal()));
    expect(news.summary).toBe('5 paragraphs are new.');
    expect(news.data).toContain('- Only the first part of the page is compared.');
    site.set('/offers', rows.join(''));
    const back = as('news', await checker.look(page('/offers'), seen, signal()));
    expect(back.news.summary).toBe('5 paragraphs are gone.');
  });
});

describe('redirects', () => {
  it('follows five steps and no more', async () => {
    const checker = checkerOf(clock, site);
    for (let i = 0; i < 6; i++) site.set(`/${i}`, { status: 301, headers: { Location: `/${i + 1}` } });
    site.set('/6', shop('5'));
    expect((await checker.look(page('/1'), null, signal())).type).toBe('first');
    site.requests.length = 0;
    expect(await checker.look(page('/0'), null, signal())).toMatchObject({ type: 'failed', code: 'redirect' });
    expect(site.requests).toHaveLength(6);
  });

  it('checks each target again and never goes from https to http', async () => {
    const from = 'https://shop.example.com/a';
    for (const location of [
      'http://shop.example.com/a',
      'https://127.0.0.1/',
      'https://192.168.0.1/admin',
      'https://router.local/',
      'https://user:pass@shop.example.com/',
      'https://[::1]/',
      'file:///etc/passwd',
      'javascript:alert(1)',
      `https://shop.example.com/${'a'.repeat(3_000)}`,
      '',
    ]) {
      const request = scripted({ [from]: { status: 302, location } });
      const look = await checkerOf(clock, { request }).look({ type: 'page', url: from, lookFor: null }, null, signal());
      expect([location, look]).toMatchObject([location, { type: 'failed', code: 'redirect' }]);
      expect(request.asked).toEqual([from]);
    }
  });

  it('goes from http to https, and reads an address that a server sent as raw UTF-8', () => {
    expect(redirectTarget('http://a.example.com/', 'https://a.example.com/x#top')).toBe('https://a.example.com/x');
    expect(redirectTarget('https://a.example.com/b/c', '../d')).toBe('https://a.example.com/d');
    const raw = Buffer.from('/größe', 'utf8').toString('latin1');
    expect(redirectTarget('https://a.example.com/', raw)).toBe('https://a.example.com/gr%C3%B6%C3%9Fe');
    expect(redirectTarget('https://a.example.com/', null)).toBeNull();
  });

  it('never sends a private address, and does not send to a name that leads to one', async () => {
    const checker = checkerOf(clock, site);
    for (const url of [
      'http://localhost/',
      'http://10.0.0.1/',
      'ftp://a.example.com/',
      'shop',
      'http://a.b.internal/',
    ]) {
      expect(await checker.look({ type: 'page', url, lookFor: null }, null, signal())).toMatchObject({
        code: 'blocked',
      });
    }
    expect(site.requests).toEqual([]);
  });
});

describe('a site that does not answer as wished', () => {
  it('leaves it alone for a day after 401, 403 and 429, or as long as it asks', async () => {
    const wait = async (status: number, retryAfter?: string): Promise<number | null> => {
      const headers: Record<string, string> = retryAfter === undefined ? {} : { 'Retry-After': retryAfter };
      site.set('/x', { status, headers });
      const look = as('failed', await checkerOf(clock, site).look(page('/x'), null, signal()));
      expect(look.code).toBe(`http-${status}`);
      return look.retryAt === null ? null : look.retryAt - clock.now;
    };
    expect(await wait(401)).toBe(DAY);
    expect(await wait(403)).toBe(DAY);
    expect(await wait(429)).toBe(DAY);
    expect(await wait(429, '7200')).toBe(2 * HOUR);
    expect(await wait(429, new Date(clock.now + 3 * HOUR).toUTCString())).toBe(3 * HOUR);
    expect(await wait(429, '1')).toBe(HOUR / 4);
    expect(await wait(503, '3600')).toBe(HOUR);
    expect(await wait(503, '999999999')).toBe(7 * DAY);
    expect(await wait(403, 'soon')).toBe(DAY);
    expect(await wait(500)).toBeNull();
    expect(await wait(404)).toBeNull();
  });

  it('sends nothing to it before that time, for no monitor of that site', async () => {
    const checker = checkerOf(clock, site);
    site.set('/a', { status: 429, headers: { 'Retry-After': '7200' } });
    site.set('/b', shop('5'));
    site.set('/closed', { status: 403 });
    const { retryAt } = as('failed', await checker.look(page('/a'), null, signal()));
    expect(as('failed', await checker.look(page('/b'), null, signal())).retryAt).toBe(retryAt);
    expect(site.requests).toHaveLength(1);
    expect((await checker.look(page('/b', null, 'other.example.com'), null, signal())).type).toBe('first');
    clock.now = retryAt!;
    expect((await checker.look(page('/b'), null, signal())).type).toBe('first');
    // The clock of the computer was a month ahead.
    expect((await checker.look(page('/a'), null, signal())).type).toBe('failed');
    clock.now -= 30 * DAY;
    expect((await checker.look(page('/b'), null, signal())).type).toBe('first');
    // A closed page says nothing about the pages beside it.
    expect(await checker.look(page('/closed'), null, signal())).toMatchObject({ code: 'http-403' });
    expect((await checker.look(page('/b'), null, signal())).type).toBe('first');
  });

  it('tells a computer without a network from a site that is away', async () => {
    const request = (): Promise<{ kind: 'failed'; code: 'offline' }> =>
      Promise.resolve({ kind: 'failed', code: 'offline' });
    const target = page('/x');
    const away = as('failed', await checkerOf(clock, { request }).look(target, null, signal()));
    const offline = as(
      'failed',
      await checkerOf(clock, { request, online: () => Promise.resolve(false) }).look(target, null, signal()),
    );
    expect([away.code, offline.code]).toEqual(['no-answer', 'offline']);
    expect([away, offline].map((look) => countsAsFailure(look.code))).toEqual([true, false]);
  });

  it('takes a computer for offline when a name leads nowhere, or to the sign-in page of a hotel', async () => {
    const online = (find: () => Promise<{ address: string }>, hasInterface = true): Promise<boolean> =>
      networkProbe({ lookup: find, hasInterface: () => hasInterface })();
    expect(await online(() => Promise.resolve({ address: '93.184.216.34' }))).toBe(true);
    expect(await online(() => Promise.resolve({ address: '10.0.0.1' }))).toBe(false);
    // A proxy program that answers for every name.
    expect(await online(() => Promise.resolve({ address: '198.18.0.7' }))).toBe(true);
    expect(await online(() => Promise.reject(new Error('ENOTFOUND')))).toBe(false);
    expect(await online(() => Promise.resolve({ address: '93.184.216.34' }), false)).toBe(false);
  });

  it('never throws, whatever the transport does', async () => {
    const request = (): Promise<never> => Promise.reject(new Error('secret words'));
    const look = await checkerOf(clock, { request }).look(page('/x'), null, signal());
    expect(look).toEqual({ type: 'failed', code: 'error', reason: 'The check did not work.', retryAt: null });
  });

  it('stops at once when it is told to, and a stopped look is no failure', async () => {
    const checker = checkerOf(clock, site);
    site.set('/slow', { body: shop('5'), delayMs: 5_000 });
    const control = new AbortController();
    const started = performance.now();
    const looks = [
      checker.look(page('/slow'), null, control.signal),
      checker.look(page('/slow'), null, control.signal),
    ];
    await expect.poll(() => site.requests.length).toBe(1);
    control.abort();
    for (const look of await Promise.all(looks)) expect(look).toMatchObject({ type: 'failed', code: 'stopped' });
    expect(performance.now() - started).toBeLessThan(2_000);
    expect(countsAsFailure('stopped')).toBe(false);
    expect(await checker.look(page('/slow'), null, AbortSignal.abort())).toMatchObject({ code: 'stopped' });
    expect(site.requests).toHaveLength(1);
  });

  it('has one look at a time on one host, and does not keep other hosts waiting', async () => {
    const checker = checkerOf(clock, site);
    for (const path of ['/a', '/b', '/c']) site.set(path, { body: shop('5'), delayMs: 40 });
    await Promise.all(['/a', '/b', '/c'].map((path) => checker.look(page(path), null, signal())));
    expect(site.mostOpen()).toBe(1);
    await Promise.all(
      ['one', 'two'].map((name) => checker.look(page('/a', null, `${name}.example.com`), null, signal())),
    );
    expect(site.mostOpen()).toBe(2);
  });
});

describe('whether a target can work', () => {
  it('sends nothing for a target the agent wrote', async () => {
    const checker = checkerOf(clock, site);
    expect(await checker.problem(page('/none'), 'agent')).toBeNull();
    expect(await checker.problem({ type: 'feed', url: site.url('/none') }, 'agent')).toBeNull();
    expect(await checker.problem({ type: 'page', url: 'http://10.1.1.1/', lookFor: null }, 'agent')).toBe(
      'Portato reads only public web pages, and this address is not one.',
    );
    expect(site.requests).toEqual([]);
  });

  it('tries a target of the person, and asks the site once while the form is open', async () => {
    const checker = checkerOf(clock, site);
    site.set('/ok', shop('5'));
    site.set('/busy', { status: 503 });
    expect(await checker.problem(page('/ok'), 'person')).toBeNull();
    expect(await checker.problem(page('/ok', 'price'), 'person')).toBeNull();
    expect(site.requests).toHaveLength(1);
    clock.now += 61_000;
    expect(await checker.problem(page('/ok'), 'person')).toBeNull();
    expect(site.requests).toHaveLength(2);
    expect(await checker.problem(page('/none'), 'person')).toBe('There is no page at this address.');
    // It can work again in a minute.
    expect(await checker.problem(page('/busy'), 'person')).toBeNull();
    expect(await checker.problem({ type: 'feed', url: site.url('/ok') }, 'person')).toBe(
      'There is no feed at this address.',
    );
    expect(await checker.problem({ type: 'page', url: 'shop.example.com', lookFor: null }, 'person')).toBe(
      'Write the whole address, with https:// in front.',
    );
    expect(await checker.problem({ type: 'page', url: ' ', lookFor: null }, 'person')).toBe(
      'Write the address of the page.',
    );
  });
});

describe('the words around a change', () => {
  it('counts the rows that do not fit', () => {
    expect(rowsWithin(['- a', '- b'], 17)).toBe('- a\n- b');
    expect(rowsWithin(['- a', '- b'.repeat(9), '- c'], 24)).toBe('- a\n- and 2 more');
    expect(rowsWithin(Array(30).fill('- 0123456789'), 100).endsWith('- and 24 more')).toBe(true);
    expect(rowsWithin(['x'.repeat(500)], 100)).toBe('- and 1 more');
  });

  it('knows one page under its many addresses', () => {
    const one = addressKey('https://www.example.com/news/?b=2&utm_source=x&a=1&fbclid=9#top');
    expect(one).toBe(addressKey('http://example.com/news?a=1&b=2'));
    expect(one).not.toBe(addressKey('http://example.com/news?a=1&b=3'));
  });

  it('reads how long a site asks to wait', () => {
    expect(askedWait('60', START)).toBe(60_000);
    expect(askedWait('Tue, 22 Dec 2026 08:01:00 GMT', START)).toBe(60_000);
    expect(askedWait('Mon, 21 Dec 2026 08:01:00 GMT', START)).toBe(0);
    for (const bad of ['', '-5', '1.5', 'later', null]) expect(askedWait(bad, START)).toBeNull();
  });
});
