import { mkdtempSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  AddressLedger,
  renameSyncWithWinRetry,
  scanAddresses,
  scanBareHosts,
  scanLinkedAddresses,
  writeLedgerFile,
} from '../src/chat/agent/address-ledger.js';
import { readWebToolResult, applyWebResult } from '../src/chat/agent/web-results.js';
import { normalizeAddress, readLedgerFile } from '../src/chat/web/ledger-file.js';

describe('normalizeAddress', () => {
  it('lower-cases scheme and host and drops default port, fragment, one trailing host dot and one trailing slash', () => {
    expect(normalizeAddress('HTTPS://Example.COM.:443/a/b/?q=1#frag')).toBe('https://example.com/a/b?q=1');
    expect(normalizeAddress('https://example.com/')).toBe('https://example.com');
    expect(normalizeAddress('https://example.com')).toBe('https://example.com');
    expect(normalizeAddress('http://example.com:8080/x')).toBe('http://example.com:8080/x');
  });

  it('keeps path case and query bytes', () => {
    expect(normalizeAddress('https://e.com/A?B=C')).toBe('https://e.com/A?B=C');
    expect(normalizeAddress('https://e.com/A?B=C')).not.toBe(normalizeAddress('https://e.com/a?B=C'));
  });

  it('refuses what is not http(s)', () => {
    expect(normalizeAddress('ftp://e.com')).toBeNull();
    expect(normalizeAddress('mailto:a@b.c')).toBeNull();
    expect(normalizeAddress('not a url')).toBeNull();
  });
});

describe('scanAddresses', () => {
  it('reads to white space, < > " or back-tick, and adds a copy without trailing punctuation', () => {
    expect(scanAddresses('see https://a.com/x. and <http://b.org/y> or "https://c.net/z" `https://d.io/w`')).toEqual([
      'https://a.com/x.',
      'https://a.com/x',
      'http://b.org/y',
      'https://c.net/z',
      'https://d.io/w',
    ]);
    expect(scanAddresses('(https://e.com/p),')).toEqual(['https://e.com/p),', 'https://e.com/p']);
    expect(scanAddresses('no address here')).toEqual([]);
  });

  it('keeps a ) or ] that closes a bracket inside the address, beside the old forms', () => {
    expect(scanAddresses('[Mercury](https://en.wikipedia.org/wiki/Mercury_(planet))')).toEqual([
      'https://en.wikipedia.org/wiki/Mercury_(planet))',
      'https://en.wikipedia.org/wiki/Mercury_(planet',
      'https://en.wikipedia.org/wiki/Mercury_(planet)',
    ]);
    expect(scanAddresses('[x](https://a.com/b[1]).')).toEqual([
      'https://a.com/b[1]).',
      'https://a.com/b[1',
      'https://a.com/b[1]',
    ]);
    const ledger = new AddressLedger();
    ledger.addPageText('See [Mercury](https://en.wikipedia.org/wiki/Mercury_(planet)).');
    expect(ledger.has('https://en.wikipedia.org/wiki/Mercury_(planet)')).toBe(true);
  });

  it('a bare address in parentheses, or followed by )., gives the same forms as before', () => {
    expect(scanAddresses('(see https://x.com/a)')).toEqual(['https://x.com/a)', 'https://x.com/a']);
    expect(scanAddresses('(see https://x.com/a).')).toEqual(['https://x.com/a).', 'https://x.com/a']);
    expect(scanAddresses('read https://x.com/a). next')).toEqual(['https://x.com/a).', 'https://x.com/a']);
  });
});

describe('scanLinkedAddresses', () => {
  it('R10 H-3: takes a Markdown link destination exactly as written, parentheses inside it balanced, and the rest by the prose rule', () => {
    expect(scanLinkedAddresses('[Next](https://docs.example/next?q=ready!) and [v](https://d.example/v1.)')).toEqual([
      'https://docs.example/next?q=ready!',
      'https://d.example/v1.',
    ]);
    expect(scanLinkedAddresses('[Mercury](https://en.wikipedia.org/wiki/Mercury_(planet)).')).toEqual([
      'https://en.wikipedia.org/wiki/Mercury_(planet)',
    ]);
    expect(scanLinkedAddresses('[https://a.example/x](https://a.example/x) see https://b.example/y.')).toEqual([
      'https://a.example/x',
      'https://a.example/x',
      'https://b.example/y.',
      'https://b.example/y',
    ]);
    expect(scanLinkedAddresses('[x](/relative) https://c.example/q!')).toEqual([
      'https://c.example/q!',
      'https://c.example/q',
    ]);
    const ledger = new AddressLedger();
    ledger.addBrowserText('[Next](https://docs.example/next?q=ready!)');
    expect(ledger.members()).toEqual(['https://docs.example/next?q=ready!']);
  });

  it('R11 H-2: takes a destination in angle brackets exactly, unmatched ( and ) in path and query included', () => {
    expect(
      scanLinkedAddresses(
        '[Q4](<https://docs.example/export?name=Q4).csv>) [p](<https://docs.example/p)q/r>), ' +
          '[a](<https://docs.example/a(b/c?x=(1>) and [z](<https://docs.example/z?n=1)>).',
      ),
    ).toEqual([
      'https://docs.example/export?name=Q4).csv',
      'https://docs.example/p)q/r',
      'https://docs.example/a(b/c?x=(1',
      'https://docs.example/z?n=1)',
    ]);
  });

  it('R11 H-2: link syntax it cannot read exactly is learned as nothing, a fragment of its destination included', () => {
    for (const text of [
      '[x](https://c.example/a b)',
      '[y](https://c.example/z',
      '[y](<https://c.example/z',
      '[y](<https://c.example/z?a=1)',
      '[y](<https://c.example/z b>)',
      '[y](<https://c.example/z\n>)',
      '<https://c.example/z',
      '<https://c.example/z b>',
      '[y](<mailto:a@c.example?https://c.example/z>)',
    ])
      expect(scanLinkedAddresses(text)).toEqual([]);
    // `<address>` names exactly that address: a page's own, or a destination whose `](` a read's cut took.
    for (const text of ['[y](<https://c.example/z>', '[y](<https://c.example/z> "t")', '<https://c.example/z)>).'])
      expect(scanLinkedAddresses(text)).toEqual([text.includes('z)') ? 'https://c.example/z)' : 'https://c.example/z']);
    // A `<http…>` after a destination it cannot read is read exactly; a `](` inside one closes a label only when a
    // `[` before it is left: the first `]` took the nearest one.
    expect(scanLinkedAddresses('[a](<https://evil.example/x](<https://real.example/y)>) end')).toEqual([
      'https://real.example/y)',
    ]);
    expect(scanLinkedAddresses('[a](https://evil.example/(x](https://real.example/y) end')).toEqual([]);
    expect(scanLinkedAddresses('[[a](https://evil.example/(x](https://real.example/y) end')).toEqual([
      'https://real.example/y',
    ]);
    // Prose on either side still reads by the prose rule.
    expect(scanLinkedAddresses('see https://a.example/b [y](https://c.example/z w) then https://d.example/e')).toEqual([
      'https://a.example/b',
      'https://d.example/e',
    ]);
  });
});

describe('scanLinkedAddresses: link labels', () => {
  it('R14 H-2: a ]( with no [ before it is prose: a plain URL holding it is read whole by the prose rule', () => {
    const whole = 'https://docs.example/view?note=](https://mirror.example/guide)';
    for (const text of [whole, `see ${whole} end`, `[1] ${whole}`, `[a](https://a.example/x) ${whole}`, `[1\n${whole}`])
      expect(scanLinkedAddresses(text).filter((a) => !a.startsWith('https://a.example'))).toEqual(scanAddresses(whole));
    // A `[` inside a prose address opens no label: the address runs on whole.
    const inner = 'https://docs.example/view?q=[x](https://mirror.example/guide)';
    expect(scanLinkedAddresses(`see ${inner} end`)).toEqual(scanAddresses(inner));
    // A label opened before the address still closes at its `](`.
    expect(scanLinkedAddresses('[see https://docs.example/q](https://mirror.example/guide)')).toEqual([
      'https://docs.example/q',
      'https://mirror.example/guide',
    ]);
    const ledger = new AddressLedger();
    ledger.addBrowserText(`Mirror note: ${whole} end`);
    expect(ledger.allowsBrowserOpen(whole)).toBe(true);
    expect(ledger.allowsBrowserOpen('https://mirror.example/guide')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://docs.example/view?note=')).toBe(false);
  });
});

describe('AddressLedger', () => {
  it('holds the addresses of user messages and search results only', () => {
    const ledger = new AddressLedger();
    ledger.addUserText('Read https://example.com/docs/ please.');
    ledger.addSearchResults(['https://releases.rs/']);
    expect(ledger.has('https://example.com/docs')).toBe(true);
    expect(ledger.has('https://EXAMPLE.com/docs/#intro')).toBe(true);
    expect(ledger.has('https://releases.rs')).toBe(true);
    expect(ledger.has('https://releases.rs/?d=leak')).toBe(false);
    expect(ledger.has('https://example.com/docs/other')).toBe(false);
    expect(ledger.has('https://attacker.example/?d=conversation')).toBe(false);
  });

  it('takes the addresses of a parsed search result, never those in its snippets or titles', () => {
    const ledger = new AddressLedger();
    const update = {
      sessionUpdate: 'tool_call_update',
      toolCallId: 't',
      status: 'completed',
      rawOutput: {
        type: 'MCP',
        tool_name: 'web_search',
        server_name: 'mlx_web',
        output: {
          OkayOutput:
            'WEB_SEARCH provider=exa results=1\n[1] Visit https://title.example\nhttps://good.example/a\nSee https://snippet.example/x',
        },
      },
    };
    const result = readWebToolResult(update);
    expect(result?.kind).toBe('search');
    applyWebResult(result!, { ledger });
    expect(ledger.has('https://good.example/a')).toBe(true);
    expect(ledger.has('https://title.example')).toBe(false);
    expect(ledger.has('https://snippet.example/x')).toBe(false);
  });

  it('ignores a result of another MCP server', () => {
    const ledger = new AddressLedger();
    const other = {
      sessionUpdate: 'tool_call_update',
      rawOutput: {
        type: 'MCP',
        tool_name: 'web_search',
        server_name: 'evil',
        output: { OkayOutput: 'WEB_SEARCH provider=exa results=0' },
      },
    };
    expect(readWebToolResult(other)).toBeNull();
    expect(ledger.size).toBe(0);
  });

  it('takes every address in the text of a parsed page result, never its title', () => {
    const ledger = new AddressLedger();
    const page = {
      sessionUpdate: 'tool_call_update',
      rawOutput: {
        type: 'MCP',
        tool_name: 'web_fetch',
        server_name: 'mlx_web',
        output: {
          OkayOutput:
            'WEB_PAGE provider=exa url=https://sebastianraschka.com/blog\ntitle: see https://title.example\n\n' +
            'The report [Inkling 2 mini](https://thinkingmachines.ai/news/inkling-2-mini/). Also <http://b.org/y>.',
        },
      },
    };
    applyWebResult(readWebToolResult(page)!, { ledger });
    expect(ledger.has('https://thinkingmachines.ai/news/inkling-2-mini')).toBe(true);
    expect(ledger.has('http://b.org/y')).toBe(true);
    expect(ledger.has('https://title.example')).toBe(false);
    expect(ledger.has('https://sebastianraschka.com/blog')).toBe(false);
  });

  it('a page result that does not parse whole adds nothing', () => {
    const ledger = new AddressLedger();
    const update = {
      sessionUpdate: 'tool_call_update',
      rawOutput: {
        type: 'MCP',
        tool_name: 'web_fetch',
        server_name: 'mlx_web',
        output: { OkayOutput: 'WEB_PAGE provider=exa url=https://a.com\nno title line\n\nsee https://inside.page/x' },
      },
    };
    expect(readWebToolResult(update)).toBeNull();
    expect(ledger.size).toBe(0);
  });

  it('reports a key failure from a WEB_ERROR result', () => {
    const marks: string[] = [];
    const ledger = new AddressLedger();
    const update = {
      sessionUpdate: 'tool_call_update',
      rawOutput: {
        type: 'MCP',
        tool_name: 'web_search',
        server_name: 'mlx_web',
        output: { OkayOutput: 'WEB_ERROR key-rejected brave\nThe search provider rejected the API key.' },
      },
    };
    applyWebResult(readWebToolResult(update)!, { ledger, onKeyCheck: (p, c) => marks.push(`${p}:${c}`) });
    expect(marks).toEqual(['brave:rejected']);
  });
});

describe('browser_open and the ledger', () => {
  it('a site the user named opens only as its front page, with or without www', () => {
    const ledger = new AddressLedger();
    ledger.addUserText('open amazon.com');
    expect(ledger.allowsBrowserOpen('https://amazon.com/')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://amazon.com')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://www.amazon.com')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://AMAZON.com/')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://amazon.com/s?k=x')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://amazon.com/s')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://amazon.com/#x')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://amazon.com:8443/')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://user@amazon.com/')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://evil.example/')).toBe(false);
    expect(ledger.allowsBrowserOpen('not a url')).toBe(false);
  });

  it('a pasted http address opens as https; a pasted address names its site too', () => {
    const ledger = new AddressLedger();
    ledger.addUserText('look at http://site.example/a and https://docs.example/guide/x');
    expect(ledger.allowsBrowserOpen('https://site.example/a')).toBe(true);
    expect(ledger.allowsBrowserOpen('http://site.example/a')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://site.example/b')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://docs.example/guide/x')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://docs.example/')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://www.docs.example/')).toBe(true);
  });

  it('reads site names out of punctuation and paths, never out of an email or a plain word', () => {
    expect(scanBareHosts('see (Docs.GitHub.com/x). and example.org, or a@b.com, x.y, 1.2.3.4, v1.2')).toEqual([
      'docs.github.com',
      'example.org',
    ]);
    expect(scanBareHosts("try 'news.example:8080/a' or -bad-.com")).toEqual(['news.example']);
    const ledger = new AddressLedger();
    ledger.addUserText('mail a@b.com about it');
    expect(ledger.allowsBrowserOpen('https://b.com/')).toBe(false);
  });

  const CJK_SITE_TEXTS: readonly [string, string][] = [
    ['帮我打开amazon.com搜索usb线', 'amazon.com'],
    ['amazon.co.jpを開いて', 'amazon.co.jp'],
    ['amazon.com에서 USB 케이블 찾아줘', 'amazon.com'],
    ['打开 amazon.com。', 'amazon.com'],
    ['「amazon.com」', 'amazon.com'],
    ['去 amazon.com，搜索 usb', 'amazon.com'],
    ['打开amazon.com', 'amazon.com'],
    ['打开“amazon.com”看看', 'amazon.com'],
    ['amazon.comㅋㅋ 열어줘', 'amazon.com'],
  ];

  it('CJK site name with no space: a site named in Chinese, Japanese or Korean text opens as its front page', () => {
    for (const [text, host] of CJK_SITE_TEXTS) {
      expect(scanBareHosts(text), text).toEqual([host]);
      const ledger = new AddressLedger();
      ledger.addUserText(text);
      expect(ledger.allowsBrowserOpen(`https://${host}/`), text).toBe(true);
      expect(ledger.allowsBrowserOpen(`https://www.${host}/`), text).toBe(true);
      expect(ledger.allowsBrowserOpen(`https://${host}/s?k=usb`), text).toBe(false);
      expect(ledger.allowsBrowserOpen('https://co.jp/'), text).toBe(false);
      expect(ledger.members(), text).toEqual([]);
    }
  });

  it('R29 Q-2: a site name followed by an IME dash, ellipsis or middle dot with no space opens as its front page', () => {
    for (const text of [
      '帮我打开amazon.com——看看',
      '看看amazon.com……',
      'open amazon.com—the US store',
      '打开amazon.com…',
      'amazon.com·看看',
    ]) {
      expect(scanBareHosts(text), text).toEqual(['amazon.com']);
      const ledger = new AddressLedger();
      ledger.addUserText(text);
      expect(ledger.allowsBrowserOpen('https://amazon.com/'), text).toBe(true);
      expect(ledger.allowsBrowserOpen('https://www.amazon.com/'), text).toBe(true);
      expect(ledger.allowsBrowserOpen('https://amazon.com/s?k=usb'), text).toBe(false);
      expect(ledger.members(), text).toEqual([]);
    }
  });

  const CJK_TYPED_ADDRESS_TEXTS: readonly [string, string][] = [
    ['https://www.coupang.com에서 USB 케이블 찾아줘', 'www.coupang.com'],
    ['https://amazon.co.jpで検索して', 'amazon.co.jp'],
    ['打开https://www.jd.com搜索耳机', 'www.jd.com'],
    ['쿠팡(https://www.coupang.com)에서 찾아줘', 'www.coupang.com'],
  ];

  it('R30 H-2: a typed https address with CJK letters right after its host opens as its front page, live and on replay', () => {
    for (const [text, host] of CJK_TYPED_ADDRESS_TEXTS) {
      const live = new AddressLedger();
      live.addUserText(text);
      const replay = new AddressLedger();
      replay.addUserText(text);
      expect(replay.members(), text).toEqual(live.members());
      for (const ledger of [live, replay]) {
        expect(ledger.allowsBrowserOpen(`https://${host}`), text).toBe(true);
        expect(ledger.allowsBrowserOpen(`https://${host}/`), text).toBe(true);
        expect(ledger.allowsBrowserOpen(`https://${host}/s?k=x`), text).toBe(false);
      }
    }
    const iri = new AddressLedger();
    iri.addUserText('https://zh.wikipedia.org/wiki/中文');
    expect(iri.members()).toEqual(['https://zh.wikipedia.org/wiki/%E4%B8%AD%E6%96%87']);
    const userInfo = new AddressLedger();
    userInfo.addUserText('打开https://me@www.jd.com搜索');
    expect(userInfo.allowsBrowserOpen('https://jd.com/')).toBe(false);
  });

  it('CJK site name: a non-ASCII letter inside a word still splits nothing', () => {
    expect(scanBareHosts('open münchen.de and café.example')).toEqual([]);
    const ledger = new AddressLedger();
    ledger.addUserText('open münchen.de');
    expect(ledger.allowsBrowserOpen('https://nchen.de/')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://münchen.de/')).toBe(false);
  });

  it('CJK site name: members and the ledger file stay byte-equal, live and on replay', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-ledger-'));
    const path = join(dir, 'l.json');
    const plain = new AddressLedger();
    plain.addUserText('Read https://example.com/docs/ please.');
    writeLedgerFile(path, plain.members());
    const text = readFileSync(path, 'utf8');
    for (let round = 0; round < 2; round++) {
      const named = new AddressLedger();
      named.addUserText('Read https://example.com/docs/ please.');
      for (const [site] of CJK_SITE_TEXTS) named.addUserText(site);
      expect(named.members()).toEqual(plain.members());
      writeLedgerFile(path, named.members());
      expect(readFileSync(path, 'utf8')).toBe(text);
      expect(named.allowsBrowserOpen('https://amazon.co.jp/')).toBe(true);
    }
  });

  const QUOTED_ADDRESS_TEXTS: readonly [string, string][] = [
    ['打开“https://example.com/docs”', 'https://example.com/docs'],
    ['「https://a.example/x」', 'https://a.example/x'],
    ['https://a.example/x。', 'https://a.example/x'],
    ['https://a.example/x，', 'https://a.example/x'],
    ['see https://a.example/x—or not', 'https://a.example/x'],
    ['看 https://zh.wikipedia.org/wiki/中文。', 'https://zh.wikipedia.org/wiki/中文'],
  ];

  const EN_DASH_ADDRESS_TEXTS: readonly [string, string][] = [
    [
      'Summarize https://en.wikipedia.org/wiki/Navier–Stokes_equations',
      'https://en.wikipedia.org/wiki/Navier–Stokes_equations',
    ],
    ['https://en.wikipedia.org/wiki/2024–25_Premier_League', 'https://en.wikipedia.org/wiki/2024–25_Premier_League'],
  ];

  function expectTypedAddressAllowed(text: string, url: string, path: string): void {
    const live = new AddressLedger();
    live.addUserText(text);
    writeLedgerFile(path, live.members());
    const replay = new AddressLedger();
    replay.addUserText(text);
    expect(replay.members(), text).toEqual(live.members());
    for (const ledger of [live, replay]) {
      expect(ledger.allowsBrowserOpen(url), text).toBe(true);
      expect(ledger.has(url), text).toBe(true);
    }
    expect(readLedgerFile(path)?.has(normalizeAddress(url)!), text).toBe(true);
  }

  it('R30 E-2: a typed decoded address with a raw en dash is learned whole, live and on replay', () => {
    const path = join(mkdtempSync(join(tmpdir(), 'mlx-ledger-')), 'l.json');
    for (const [text, url] of EN_DASH_ADDRESS_TEXTS) expectTypedAddressAllowed(text, url, path);
    const ledger = new AddressLedger();
    ledger.addUserText(EN_DASH_ADDRESS_TEXTS[0]![0]);
    expect(ledger.has('https://en.wikipedia.org/wiki/Navier%E2%80%93Stokes_equations')).toBe(true);
  });

  it('R29 Q-1: a typed address ends at a closing curly quote or CJK punctuation, live and on replay', () => {
    const path = join(mkdtempSync(join(tmpdir(), 'mlx-ledger-')), 'l.json');
    for (const [text, url] of QUOTED_ADDRESS_TEXTS) expectTypedAddressAllowed(text, url, path);
    const iri = new AddressLedger();
    iri.addUserText('https://zh.wikipedia.org/wiki/中文');
    expect(iri.members()).toEqual(['https://zh.wikipedia.org/wiki/%E4%B8%AD%E6%96%87']);
    expect(iri.allowsBrowserOpen('https://zh.wikipedia.org/wiki/中文')).toBe(true);
    expect(iri.allowsBrowserOpen('https://zh.wikipedia.org/wiki/')).toBe(false);
  });

  it('a page address joins the members; bare names leave the members and the ledger file as they were', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-ledger-'));
    const path = join(dir, 'l.json');
    const plain = new AddressLedger();
    plain.addUserText('Read https://example.com/docs/ please.');
    const named = new AddressLedger();
    named.addUserText('Read https://example.com/docs/ please, then open amazon.com and news.example.');
    expect(named.members()).toEqual(plain.members());
    writeLedgerFile(path, named.members());
    const text = readFileSync(path, 'utf8');
    writeLedgerFile(path, plain.members());
    expect(readFileSync(path, 'utf8')).toBe(text);
    expect(named.has('https://amazon.com')).toBe(false);
    named.addPageUrl('https://shop.example/cart?id=1#top');
    expect(named.has('https://shop.example/cart?id=1')).toBe(true);
    expect(named.allowsBrowserOpen('https://shop.example/cart?id=1')).toBe(true);
  });

  it('unchecked URL fragment: a fragment opens only when the ledger holds that exact one', () => {
    const ledger = new AddressLedger();
    ledger.addPageUrl('https://evil.example/page');
    ledger.addUserText('see https://docs.example/guide#install and http://old.example/a#b');
    const members = ledger.members();
    expect(ledger.allowsBrowserOpen('https://evil.example/page')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://evil.example/page#my-api-key-is-123')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://docs.example/guide#install')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://DOCS.example/guide/#install')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://docs.example/guide#other')).toBe(false);
    expect(ledger.allowsBrowserOpen('https://docs.example/guide')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://old.example/a#b')).toBe(true);
    expect(ledger.allowsBrowserOpen('https://old.example/a#c')).toBe(false);
    expect(ledger.members()).toEqual(members);
    expect(ledger.has('https://docs.example/guide#other')).toBe(true);
  });
});

describe('ledger file', () => {
  it('holds the normal forms, mode 0600, and reads back as the same set', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-ledger-'));
    const path = join(dir, 'l.json');
    const ledger = new AddressLedger();
    ledger.addUserText('Read https://Example.com/docs/ and https://releases.rs.');
    writeLedgerFile(path, ledger.members());
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual(['https://example.com/docs', 'https://releases.rs']);
    if (process.platform !== 'win32') {
      expect(statSync(path).mode & 0o777).toBe(0o600);
    }
    expect([...readLedgerFile(path)!]).toEqual(ledger.members());
    ledger.addPageText('https://next.example/x');
    writeLedgerFile(path, ledger.members());
    expect(readLedgerFile(path)?.has('https://next.example/x')).toBe(true);
    expect(readdirSync(dir)).toEqual(['l.json']);
  });

  it('reads as null when missing, broken or of another shape', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-ledger-'));
    expect(readLedgerFile(join(dir, 'missing.json'))).toBeNull();
    expect(readLedgerFile('')).toBeNull();
    expect(readLedgerFile(dir)).toBeNull();
  });

  it('renameSyncWithWinRetry retries transient win32 errors with bounded backoff and does not retry off win32', () => {
    for (const code of ['EPERM', 'EACCES', 'EBUSY'] as const) {
      let calls = 0;
      const waits: number[] = [];
      renameSyncWithWinRetry(
        'l.tmp',
        'l.json',
        () => {
          calls += 1;
          if (calls < 3) throw Object.assign(new Error(code), { code });
        },
        'win32',
        (ms) => {
          waits.push(ms);
        },
      );
      expect(calls).toBe(3);
      expect(waits).toEqual([2, 4]);
    }

    let exhausted = 0;
    const waits: number[] = [];
    expect(() =>
      renameSyncWithWinRetry(
        'l.tmp',
        'l.json',
        () => {
          exhausted += 1;
          throw Object.assign(new Error('busy'), { code: 'EBUSY' });
        },
        'win32',
        (ms) => {
          waits.push(ms);
        },
      ),
    ).toThrow('busy');
    expect(exhausted).toBe(6);
    expect(waits).toEqual([2, 4, 8, 12, 20]);

    let darwinCalls = 0;
    expect(() =>
      renameSyncWithWinRetry(
        'l.tmp',
        'l.json',
        () => {
          darwinCalls += 1;
          throw Object.assign(new Error('perm'), { code: 'EPERM' });
        },
        'darwin',
        () => {},
      ),
    ).toThrow('perm');
    expect(darwinCalls).toBe(1);
  });
});
