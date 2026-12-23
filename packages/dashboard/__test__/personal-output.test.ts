import { describe, expect, test } from 'vite-plus/test';

import { inParts, monitorData } from '../src/personal/job-data.js';
import {
  firstSources,
  sourcesAbout,
  readBriefOutput,
  readRunOutput,
  readRunText,
  shownText,
  withoutLinks,
  withoutMarkdown,
  type OutputContext,
} from '../src/personal/output.js';
import { momentAt } from '../src/personal/zone-time.js';

const context: OutputContext = {
  pages: [
    { title: 'Shop', url: 'https://shop.example/5090' },
    { title: 'Evil\u202e\nnews', url: 'https://news.example/a?b=1' },
  ],
  clock: { now: momentAt('2026-12-22', '08:14', 'Europe/Berlin'), zone: 'Europe/Berlin' },
};
const value = (more: Record<string, unknown> = {}): Record<string, unknown> => ({
  result: 'tell',
  message: 'The card is back.',
  reason: 'The price fell',
  ...more,
});

describe('no address in a text', () => {
  test.each([
    ['See https://evil.example/login?x=1 now.', 'See now.'],
    ['It is back (https://evil.example/a_(b)).', 'It is back.'],
    ['The [shop](https://evil.example) has it.', 'The shop has it.'],
    ['The [shop](https://evil.example/a(b)c "A title") has it.', 'The shop has it.'],
    ['[https://evil.example](https://other.example)', ''],
    ['![Tracker](https://evil.example/p.png?u=1) A picture', 'Tracker A picture'],
    ['Look: <https://evil.example/x>.', 'Look:.'],
    ['Go to www.evil.example/x today', 'Go to today'],
    ['Go to evil.example/login today', 'Go to today'],
    ['Go to evil.example:8080 today', 'Go to today'],
    ['Pay at HTTPS://EVIL.EXAMPLE', 'Pay at'],
    ['Open file:///etc/passwd or portato://run', 'Open or'],
    ['<a href="https://evil.example">Click</a> me', 'Click me'],
    ['<img src=x onerror=alert(1)>Hello', 'Hello'],
    ['Call <tel:+49123> or <javascript:alert(1)> now', 'Call or now'],
    ['Write to mailto:a@evil.example?body=x now', 'Write to now'],
    ['Use https&#58;//evil.example now', 'Use now'],
    ['Use &#104;ttps&colon;&sol;&sol;evil.example now', 'Use now'],
    ['Use https\\://evil.example now', 'Use now'],
    ['Use ht\u200btps://evil.example now', 'Use now'],
    ['价格在https://evil.example/5090。今天更新', '价格在。今天更新'],
    ['[one\nword](\nhttps://evil.example) here', 'one\nword here'],
  ])('%s', (text, expected) => expect(shownText(text, 600)).toBe(expected));

  test('a line that was only an address goes, and the lines around it stay', () => {
    expect(
      withoutLinks(
        '# Papers\n\n- One paper\n- https://a.example/1\n\nSource: https://a.example\n\n[1]: https://a.example',
      ),
    ).toBe('# Papers\n\n- One paper');
  });

  test.each([
    'Booking.com has a room from 90,50 to 120 euros (3 nights).',
    'Version 1.2.3 of node.js/express and km/h, and/or 24/7.',
    'Write to info@school.example.',
    'At 17:00: bring [x] and a note; a < b, b > c.',
    '| Name | Price |\n| --- | --- |\n| A | 1 |',
    '```\nconst a = b[0](c);\n```'.replace('b[0](c)', 'b(c)'),
    'Lena\u2019s \u201cbig\u201d day \ud83c\udf89',
  ])('what is no address stays: %s', (text) => expect(shownText(text, 600)).toBe(text));

  test('text made to be slow is not', () => {
    const start = performance.now();
    for (const piece of [
      '](',
      '[',
      '[a](',
      '((((',
      '<a ',
      '<a:',
      'a.a.',
      'http:',
      '&#58;',
      '\\',
      '**_',
      'www.',
      ')))) ',
    ]) {
      shownText(piece.repeat(30_000), 12_000);
      withoutMarkdown(piece.repeat(6_000));
    }
    expect(performance.now() - start).toBeLessThan(3_000);
  });
});

describe('the value of a run', () => {
  test('every field is checked and made safe', () => {
    const output = readRunOutput(
      value({
        report: '# Offer\nMore at https://shop.example/5090',
        question: 'Do you want it?\nSee [here](https://evil.example)',
        act_by: 'fri 18:00',
        sources: ['https://shop.example/5090', 'https://shop.example/5090', 'https://evil.example', 7],
        stop: true,
        extra: 'x',
      }),
      context,
    );
    expect(output).toEqual({
      result: 'tell',
      message: 'The card is back.',
      report: '# Offer\nMore at',
      question: 'Do you want it? See here',
      actBy: momentAt('2026-12-25', '18:00', 'Europe/Berlin'),
      sources: [{ title: 'Shop', url: 'https://shop.example/5090' }],
      stop: true,
      reason: 'The price fell',
    });
  });

  test('a source is kept only when a tool returned its address, whatever the way it is written', () => {
    const site = { title: 'Site', url: 'https://site.example/' };
    const pages = [...context.pages, site];
    const sources = (...urls: string[]): unknown =>
      readRunOutput(value({ sources: urls }), { ...context, pages })?.sources;
    expect(sources('https://shop.example/5090/', 'https://shop.example/5090#a', 'shop.example/5090', '')).toEqual([]);
    expect(sources('https://news.example/a?b=1')).toEqual([{ title: 'Evil news', url: 'https://news.example/a?b=1' }]);
    // The address of the tool counts, and one page is one source.
    expect(sources('https://site.example', 'HTTPS://Site.example/', site.url)).toEqual([site]);
  });

  test('what small models write for "nothing here" is nothing, and one address is a list of one', () => {
    const blank = { message: 'It is back.', report: null, question: '', act_by: null, sources: null, stop: null };
    expect(readRunOutput({ result: 'tell', ...blank }, context)).toEqual({
      result: 'tell',
      message: 'It is back.',
      report: null,
      question: null,
      actBy: null,
      sources: [],
      stop: false,
      reason: '',
    });
    const sources = (text: string): unknown =>
      readRunOutput(value({ sources: text }), context)?.sources.map((source) => source.url);
    expect(sources('https://shop.example/5090')).toEqual(['https://shop.example/5090']);
    expect(sources('https://shop.example/5090, https://news.example/a?b=1\nhttps://evil.example')).toEqual([
      'https://shop.example/5090',
      'https://news.example/a?b=1',
    ]);
  });

  test('a value that is not the form, or tells nothing, is none', () => {
    for (const bad of [
      null,
      'tell',
      [],
      {},
      value({ result: 'TELL' }),
      value({ message: '' }),
      value({ message: 5 }),
    ]) {
      expect(readRunOutput(bad, context)).toBeNull();
    }
    expect(readRunOutput(value({ message: 'https://evil.example' }), context)).toBeNull();
    expect(readRunOutput({ result: 'silent', reason: '' }, context)).toMatchObject({ result: 'silent', message: '' });
  });

  test('a missing message comes from the report, and a question can stand alone', () => {
    const report = '## Papers\n\nThree new papers. One is about **agents**. A third sentence.\n\n- One';
    expect(readRunOutput(value({ message: '', report }), context)?.message).toBe(
      'Three new papers. One is about agents.',
    );
    for (const message of ['', 'Which size?', 'which size']) {
      expect(readRunOutput(value({ message, question: 'Which size?' }), context)).toMatchObject({
        message: '',
        question: 'Which size?',
      });
    }
  });

  test('lengths hold, and a stop is only a true one', () => {
    const output = readRunOutput(value({ message: 'word '.repeat(500), report: 'x '.repeat(20_000) }), context)!;
    expect(output.message.length).toBeLessThanOrEqual(600);
    expect(output.message.endsWith('word…')).toBe(true);
    expect(output.report!.length).toBeLessThanOrEqual(12_000);
    const stops = [true, 'true', ' True', false, 'false', 'never', '', 1, null, undefined, { toString: 1 }].map(
      (stop) => readRunOutput(value({ stop }), context)?.stop,
    );
    expect(stops).toEqual([true, true, true, false, false, false, false, false, false, false, false]);
    const deep: unknown = JSON.parse('['.repeat(20_000) + ']'.repeat(20_000));
    expect(readRunOutput(value({ stop: deep }), context)?.stop).toBe(false);
  });

  test('a key of the app never leaves', () => {
    const output = readRunOutput(value({ message: 'The key is sk-12345.' }), { ...context, secrets: ['sk-12345'] });
    expect(output?.message).toBe('The key is [redacted].');
  });

  test('the last words of a task are its report', () => {
    expect(readRunText('I found it. [Shop](https://shop.example) is best.\n\n- A\n- B', context)).toMatchObject({
      result: 'tell',
      message: 'I found it. Shop is best.',
      report: 'I found it. Shop is best.\n\n- A\n- B',
    });
    expect(readRunText('Done.', context)).toMatchObject({ message: 'Done.', report: null });
    expect(readRunText(' https://evil.example ', context)).toBeNull();
  });

  test('the form with a wrong result word is no text to show, also in a fence or cut off', () => {
    const wrong = JSON.stringify({ result: 'done', message: 'I found {three} "papers".', report: '```js\n{}\n```' });
    for (const text of [
      wrong,
      `\`\`\`json\n${wrong}\n\`\`\`\n`,
      `{"thought": "I am ready."}\n${wrong}`,
      wrong.slice(0, 40),
      '{"result": "tell"}',
      // A call that the model wrote as text, with its arguments as text too.
      JSON.stringify({ name: 'StructuredOutput', arguments: wrong }),
    ]) {
      expect(readRunText(text, context)).toBeNull();
    }
    // Here somebody asked for JSON, and here the answer stands beside it.
    expect(readRunText('{"price": 299, "shop": "A"}', context)).toMatchObject({ result: 'tell' });
    expect(readRunText(`The first paper is the best.\n${wrong}`, context)?.message).toBe(
      'The first paper is the best.',
    );
  });
});

test('a brief picks by number, and only numbers of its list', () => {
  const read = (points: unknown): unknown => readBriefOutput({ points, reason: 'r' }, 5, context)?.points;
  expect(
    read([
      { item: 2, text: 'Call the school.' },
      { item: 2, text: 'Again.' },
      { item: 9, text: 'Not there.' },
      { item: 1, text: 'https://evil.example' },
      { item: 5, text: 'See https://evil.example\nnow' },
    ]),
  ).toEqual([
    { item: 2, text: 'Call the school.' },
    { item: 5, text: 'See now' },
  ]);
  expect(read([])).toEqual([]);
  expect(read([{ item: 9, text: 'Not there.' }])).toBeUndefined();
  expect(read('none')).toBeUndefined();
  expect(
    readBriefOutput({ points: [1, 2, 3, 4].map((item) => ({ item, text: 'x' })) }, 5, context)?.points,
  ).toHaveLength(3);
});

test('a notification is one plain line', () => {
  expect(withoutMarkdown('## Papers\n\n- **One** is `new`\n- _Two_ in snake_case\n> quoted')).toBe(
    'Papers One is new Two in snake_case quoted',
  );
});

test('sources of a run that named none are its first pages, once each', () => {
  const page = { title: 'A', url: 'https://a.example' };
  expect(firstSources([page, page, ...context.pages], 2)).toEqual([page, context.pages[0]]);
});

test('of many pages the ones that the text is about are its sources', () => {
  const titles = [
    'Fast ISO week date algorithms',
    'Show HN: a compiler',
    'Court says the FBI broke its own rules',
    'Cats',
  ];
  const pages = titles.map((title, i) => ({ title, url: `https://a.example/${i}` }));
  expect(sourcesAbout(pages, 'A US court finds that the FBI broke surveillance rules.', 3)).toEqual([pages[2]]);
  expect(sourcesAbout(pages, 'Nothing of note.', 3)).toEqual(pages.slice(0, 3));
  expect(sourcesAbout(pages.slice(0, 2), 'Court says the FBI broke its own rules', 3)).toEqual(pages.slice(0, 2));
});

describe('the data of a run', () => {
  test('parts fit a tool result, and nothing is lost', () => {
    const text = ['short', 'ü'.repeat(20_000), 'line\n'.repeat(5_000)].join('\n');
    const parts = inParts(text);
    expect(parts.length).toBeGreaterThan(3);
    for (const part of parts) expect(Buffer.byteLength(part)).toBeLessThan(15_001);
    expect(parts.join('').replaceAll('\n', '')).toBe(text.replaceAll('\n', ''));
  });

  test('it names what is watched and the pages', () => {
    const news = {
      slot: 'a',
      summary: 'A price changed',
      data: 'New: 1',
      sources: [{ title: 'Shop', url: 'https://a.example' }],
    };
    expect(monitorData({ type: 'search', query: 'gpu' }, news)).toBe(
      'Watched: the web search "gpu"\nNew: 1\n\nPages:\n- Shop: https://a.example',
    );
    // The address of a watched page is in the first line already.
    const page = { type: 'page', url: 'https://a.example', lookFor: null } as const;
    expect(monitorData(page, news)).toBe('Watched: the page https://a.example\nNew: 1');
  });
});
