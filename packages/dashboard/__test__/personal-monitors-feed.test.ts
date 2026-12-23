import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { MAX_RESPONSE_BYTES } from '../src/chat/web/http.js';
import { entryText, feedOfPage, MAX_ENTRIES, readFeed } from '../src/personal/monitor/feed-reader.js';
import { DATA_CHARS } from '../src/personal/monitor/text.js';
import type { MonitorTarget } from '../src/personal/types.js';
import { as, checkerOf, type Clock, signal, START } from './helpers/monitor-checker.js';
import { type FakeSite, startSite } from './helpers/monitor-site.js';

const BASE = 'https://blog.example.com/feed.xml';

const rss = (items: string, head = '<title>Blog</title><link>https://blog.example.com/</link>'): string =>
  `<?xml version="1.0"?><rss version="2.0"><channel>${head}${items}</channel></rss>`;
const item = (n: number, more = ''): string =>
  `<item><title>Post ${n}</title><link>https://blog.example.com/${n}</link><guid>g${n}</guid>${more}</item>`;

describe('the entries of a feed', () => {
  it('reads RSS 2.0 with CDATA, escaped markup and names of other modules', () => {
    const feed = readFeed(
      `\ufeff\n${rss(
        `<item>
          <media:title>Not this</media:title><title><![CDATA[Cards & <b>coolers</b>]]></title>
          <link> https://blog.example.com/a?x=1&amp;y=2 </link>
          <guid isPermaLink="false">tag:1</guid><pubDate>Tue, 22 Dec 2026 07:30:00 +0100</pubDate>
          <description>&lt;p&gt;Tom &amp;amp; Ada&lt;/p&gt;&lt;script&gt;x()&lt;/script&gt;</description>
          <author><name>Ada</name><title>Dr.</title></author></item>`,
        '<image><title>Logo</title></image><title>The blog</title><atom:link rel="self" href="/feed.xml"/>',
      )}`,
      BASE,
    )!;
    expect(feed.title).toBe('The blog');
    expect(feed.entries).toHaveLength(1);
    const [entry] = feed.entries;
    expect(entry).toMatchObject({
      id: 'tag:1',
      title: 'Cards & coolers',
      url: 'https://blog.example.com/a?x=1&y=2',
      at: Date.parse('2026-12-22T06:30:00Z'),
    });
    expect(entryText(entry!.body, 100)).toBe('Tom & Ada');
  });

  it('reads Atom: the link to the page, markup that is not escaped, relative addresses', () => {
    const feed = readFeed(
      `<feed xmlns="http://www.w3.org/2005/Atom"><title type="text">Notes</title><link href="https://a.example.com/"/>
       <entry><id>urn:1</id><title type="html">A &amp;lt; B</title>
       <link rel="enclosure" href="/big.mp3"/><link rel="alternate" href="/notes/1"/>
       <source><title>Another feed</title><id>urn:other</id></source>
       <updated>2026-12-22T08:00:00Z</updated>
       <content type="xhtml"><div><p>First</p><p>Second<br/>line</p></div></content></entry></feed>`,
      BASE,
    )!;
    expect(feed.title).toBe('Notes');
    expect(feed.entries[0]).toMatchObject({ id: 'urn:1', title: 'A < B', url: 'https://blog.example.com/notes/1' });
    expect(entryText(feed.entries[0]!.body, 100)).toBe('First Second line');
  });

  it('reads RSS 1.0, whose entries stand beside the channel', () => {
    const feed = readFeed(
      `<rdf:RDF><channel rdf:about="https://x.example.com/"><title>Old style</title></channel>
       <item rdf:about="https://x.example.com/1"><title>One</title><dc:date>2026-12-21</dc:date></item></rdf:RDF>`,
      BASE,
    )!;
    expect(feed).toMatchObject({ title: 'Old style', entries: [{ title: 'One', url: 'https://x.example.com/1' }] });
  });

  it('reads JSON Feed, and takes no other JSON for one', () => {
    const feed = readFeed(
      JSON.stringify({
        version: 'https://jsonfeed.org/version/1.1',
        title: 'Json',
        items: [{ id: 7, url: 'https://j.example.com/7', content_html: '<p>Hi</p>' }, null, 'x', { title: 'No id' }],
      }),
      BASE,
    )!;
    expect(feed.entries.map(({ id, title, url }) => [id, title, url])).toEqual([
      ['7', '', 'https://j.example.com/7'],
      [null, 'No id', null],
    ]);
    for (const text of ['{"items":[]}', '{"version":"1","items":[]}', '[]', '{broken', '', 'plain text']) {
      expect(readFeed(text, BASE)).toBeNull();
    }
  });

  it('gives no address that is not public', () => {
    const links = ['http://10.0.0.1/', 'javascript:alert(1)', 'file:///etc/passwd', 'https://a:b@x.example.com/'];
    const feed = readFeed(
      rss(links.map((link) => `<item><title>x</title><link>${link}</link></item>`).join('')),
      BASE,
    )!;
    expect(feed.entries.map((entry) => entry.url)).toEqual([null, null, null, null]);
  });

  it('gets what it can out of a broken file', () => {
    const titles = (text: string): string[] | undefined => readFeed(text, BASE)?.entries.map((entry) => entry.title);
    // Cut off in the middle, an entry with no end, a title with no end, a stray `<` and `&`, tags that never opened.
    expect(titles(rss(item(1) + item(2)).slice(0, -60))).toEqual(['Post 1', 'Post 2']);
    expect(titles('<rss><channel><item><title>A</title><item><title>B</title></item>')).toEqual(['A', 'B']);
    expect(titles('<rss><item><title>1 < 2 & 3 &unknown;</title></item></rss>')).toEqual(['1 < 2 & 3 &unknown;']);
    expect(titles('<rss></b></item></title><item><title>A</title></item></rss>')).toEqual(['A']);
    expect(titles('<rss><item><title>A</title></item><item foo="bar><title>B</title></item></rss>')).toEqual(['A']);
    expect(titles('<rss><item><title><![CDATA[never closed</title></item></rss>')?.length).toBe(1);
    expect(titles('<html><body>no feed</body></html>')).toBeUndefined();
  });

  it('expands no entity of the file and opens none', () => {
    const lol = Array.from({ length: 12 }, (_, i) => `<!ENTITY l${i + 1} "${`&l${i};`.repeat(10)}">`).join('');
    const text = `<?xml version="1.0"?><!DOCTYPE rss [<!ENTITY l0 "lol">${lol}<!ENTITY f SYSTEM "file:///etc/passwd">]>
      ${rss('<item><title>&l12; &f;</title></item>')}`;
    const started = performance.now();
    expect(readFeed(text, BASE)?.entries[0]?.title).toBe('&l12; &f;');
    expect(performance.now() - started).toBeLessThan(500);
  });

  it('takes no longer than the length of the file for any of these', () => {
    const size = 2_000_000;
    const fill = (part: string): string => part.repeat(Math.floor(size / part.length));
    const hostile = [
      fill('<!'),
      fill('<!-- '),
      fill('<![CDATA['),
      fill('<a b="'),
      fill('<a b=\'<a b="'),
      fill('<a '),
      fill('&'),
      fill('&#'),
      fill('<title>'),
      fill('</title>'),
      fill('<item>'),
      fill('<?x'),
      `<a ${'b '.repeat(size / 2)}`,
      `<!DOCTYPE x [${fill('<!ENTITY a "b">')}`,
    ];
    for (const part of hostile) {
      const started = performance.now();
      const feed = readFeed(`<rss><item><title>A</title>${part}`, BASE);
      expect([part.slice(0, 12), feed?.entries[0]?.title.startsWith('A')]).toEqual([part.slice(0, 12), true]);
      expect([part.slice(0, 12), performance.now() - started < 3_000]).toEqual([part.slice(0, 12), true]);
    }
    expect(readFeed(rss(fill(item(1))), BASE)?.entries).toHaveLength(MAX_ENTRIES);
  });

  it('takes no longer than the length of the file for markup inside an entry', () => {
    for (const part of ['<a b='.repeat(3_900), `${'<nav><form>'.repeat(400)}${'</ '.repeat(5_000)}`]) {
      const markup = `<title><![CDATA[${part}]]></title><description><![CDATA[<p>Hi</p>${part}]]></description>`;
      const started = performance.now();
      const feed = readFeed(rss(`<item>${markup}</item>`.repeat(50)), BASE)!;
      expect(feed.entries.map((entry) => entryText(entry.body, 200))).toHaveLength(50);
      expect([part.slice(0, 12), performance.now() - started < 5_000]).toEqual([part.slice(0, 12), true]);
    }
  });

  it('finds the feed a page names in its head', () => {
    const page = (link: string): string =>
      `<!doctype html><html><head><title>1 < 2</title><script>if (a<b && c=="x) y()</script>${link}</head><body></body>`;
    const find = (link: string): string | null => feedOfPage(page(link), 'https://blog.example.com/');
    expect(find('<link rel="alternate" type="application/rss+xml" href="/rss?a=1&amp;b=2">')).toBe(
      'https://blog.example.com/rss?a=1&b=2',
    );
    expect(find('<link rel=alternate type=application/atom+xml href=/atom.xml>')).toBe(
      'https://blog.example.com/atom.xml',
    );
    expect(find('<link rel="stylesheet" href="/x.css"><link rel="alternate" hreflang="de" href="/de">')).toBeNull();
    expect(find('<link rel="alternate" type="application/rss+xml" href="http://127.0.0.1/rss">')).toBeNull();
    expect(feedOfPage(`${page('')}<link rel="alternate" type="application/rss+xml" href="/late">`, BASE)).toBeNull();
  });
});

describe('a look at a feed', () => {
  let site: FakeSite;
  let clock: Clock;
  beforeEach(async () => {
    site = await startSite();
    clock = { now: START };
  });
  afterEach(() => site.close());

  const target = (path = '/feed'): MonitorTarget => ({ type: 'feed', url: site.url(path) });
  const serve = (body: string, headers: Record<string, string> = {}): void =>
    site.set('/feed', { type: 'application/rss+xml', body, headers });

  it('tells each new entry once, also one that comes back later', async () => {
    const checker = checkerOf(clock, site);
    serve(rss(item(1) + item(2)));
    const first = as('first', await checker.look(target(), null, signal()));
    expect(first.title).toBe('Blog');
    expect(first.now.data).toContain('“Post 2”');
    serve(rss(item(3, '<description>All about three</description>') + item(1)));
    const { seen, news } = as('news', await checker.look(target(), first.seen, signal()));
    expect(news.summary).toBe('One new entry: “Post 3”.');
    expect(news.data).toBe(
      'Feed: “Blog”\n\nChanged:\n- “Post 3”\n  https://blog.example.com/3\n  All about three\n\nBefore:\n- “Post 1”\n  https://blog.example.com/1',
    );
    expect(news.sources).toEqual([{ title: 'Post 3', url: 'https://blog.example.com/3' }]);
    serve(rss(item(2) + item(3) + item(3)));
    const back = as('same', await checker.look(target(), seen, signal()));
    // An empty feed for a moment forgets nothing.
    serve(rss(''));
    const empty = as('same', await checker.look(target(), back.seen, signal()));
    serve(rss(item(1) + item(2) + item(3)));
    expect((await checker.look(target(), empty.seen, signal())).type).toBe('same');
  });

  it('is quiet when a site gives its old entries new ids, but not when each new entry has the link of the site', async () => {
    const checker = checkerOf(clock, site);
    const entries = (id: string, link: (n: number) => string): string =>
      rss(
        [1, 2, 3].map((n) => `<item><title>P${n}</title><link>${link(n)}</link><guid>${id}${n}</guid></item>`).join(''),
      );
    serve(entries('a', (n) => `https://blog.example.com/${n}`));
    const own = as('first', await checker.look(target(), null, signal()));
    serve(entries('b', (n) => `https://blog.example.com/${n}`));
    expect((await checker.look(target(), own.seen, signal())).type).toBe('same');
    // New ids at each look, and one entry that is really new.
    serve(entries('c', (n) => `https://blog.example.com/${n + 1}`));
    expect(as('news', await checker.look(target(), own.seen, signal())).news.summary).toBe('One new entry: “P3”.');
    serve(entries('a', () => 'https://blog.example.com/'));
    const shared = as('first', await checker.look(target(), null, signal()));
    serve(entries('b', () => 'https://blog.example.com/'));
    expect(as('news', await checker.look(target(), shared.seen, signal())).news.summary).toContain('3 new entries');
  });

  it('follows the page of a site to its feed, and asks only the feed if it changed', async () => {
    const checker = checkerOf(clock, site);
    site.set('/', `<head><link rel="alternate" type="application/rss+xml" href="/feed"></head><body>Hi</body>`);
    serve(rss(item(1)), { ETag: '"1"' });
    const { seen } = as('first', await checker.look(target('/'), null, signal()));
    const same = as('same', await checker.look(target('/'), seen, signal()));
    expect(same.seen).toBe(seen);
    expect(site.requests.map(({ path, headers }) => [path, headers['if-none-match']])).toEqual([
      ['/', undefined],
      ['/feed', undefined],
      ['/', undefined],
      ['/feed', '"1"'],
    ]);
  });

  it('reads the first part of a feed that is too big, and takes no entry at its cut end for a new one', async () => {
    const checker = checkerOf(clock, site);
    // The id comes last, so the cut takes it away.
    const episode = (n: number, length = 30_000): string =>
      `<item><title>Post ${n}</title><link>https://blog.example.com/${n}</link>
       <description>${'x'.repeat(length)}</description><guid>g${n}</guid></item>`;
    const old = Array.from({ length: 69 }, (_, i) => episode(500 - i));
    expect(rss(old.join('')).length).toBeLessThan(MAX_RESPONSE_BYTES);
    serve(rss(old.join('')));
    const first = as('first', await checker.look(target(), null, signal()));
    // One more, and the feed is over the limit.
    serve(rss([episode(501), ...old].join('')));
    const { news, seen } = as('news', await checker.look(target(), first.seen, signal()));
    expect(news.summary).toBe('One new entry: “Post 501”.');
    expect((await checker.look(target(), seen, signal())).type).toBe('same');

    // A feed that was cut at the first look: later more of its old entries fit in.
    const long = [...old, ...Array.from({ length: 20 }, (_, i) => episode(431 - i))];
    serve(rss(long.join('')));
    const cut = as('first', await checker.look(target(), null, signal()));
    serve(rss([episode(500, 100), episode(499, 100), episode(498, 100), ...long.slice(3)].join('')));
    const same = as('same', await checker.look(target(), cut.seen, signal()));
    serve(rss([item(501), ...long].join('')));
    expect(as('news', await checker.look(target(), same.seen, signal())).news.summary).toBe(
      'One new entry: “Post 501”.',
    );
  });

  it('says that a JSON feed is too big, because a part of it is no JSON', async () => {
    const checker = checkerOf(clock, site);
    const items = [{ id: 1, content_text: 'x'.repeat(MAX_RESPONSE_BYTES) }];
    site.set('/feed', {
      type: 'application/feed+json',
      body: JSON.stringify({ version: 'https://jsonfeed.org/version/1.1', items }),
    });
    expect(await checker.look(target(), null, signal())).toMatchObject({ type: 'failed', code: 'too-big' });
  });

  it('says so when there is no feed', async () => {
    const checker = checkerOf(clock, site);
    site.set('/page', '<p>Hello</p>');
    site.set('/empty', '');
    for (const path of ['/page', '/empty']) {
      expect(await checker.look(target(path), null, signal())).toMatchObject({ type: 'failed', code: 'no-feed' });
    }
  });

  it('reads a feed of another charset, and keeps hundreds of long entries within the limit', async () => {
    const checker = checkerOf(clock, site);
    serve(rss(item(0)));
    const { seen } = as('first', await checker.look(target(), null, signal()));
    const long = Array.from({ length: 400 }, (_, i) => item(i, `<description>${'word '.repeat(500)}</description>`));
    site.set('/feed', {
      type: 'text/xml',
      body: Buffer.from(
        rss(`<item><title>Größe</title></item>${long.join('')}`).replace('"1.0"', '"1.0" encoding="ISO-8859-1"'),
        'latin1',
      ),
    });
    const look = as('news', await checker.look(target(), seen, signal()));
    expect(look.news.summary).toBe('400 new entries: “Größe”, “Post 1” and 398 more.');
    expect(look.news.data.length).toBeLessThan(DATA_CHARS);
    expect(look.news.data).toMatch(/- and \d+ more\n\nBefore:/);
    expect(look.news.sources.length).toBeLessThanOrEqual(12);
    expect(look.seen.length).toBeLessThan(30_000);
  });
});
