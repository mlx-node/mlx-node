import { describe, expect, it } from 'vite-plus/test';

import { pageChanges, pageSide, siftNoise, type Streaks, withoutCutEnd } from '../src/personal/monitor/page-diff.js';
import { isAgo, isClock, lookForTerms, pageUnits, shapeOf, unitsAround } from '../src/personal/monitor/page-units.js';
import { wallOf } from '../src/personal/monitor/page-wall.js';
import { as, checkerOf, scripted, signal, START } from './helpers/monitor-checker.js';

/** The changes between two pages as short lines. */
function changes(old: string[], now: string[]): string[] {
  return pageChanges(pageSide(old), pageSide(now)).map((change) => {
    if (change.type === 'gone') return `gone ${old[change.old]}`;
    if (change.type === 'new') return `new ${now[change.now]}`;
    if (change.type === 'other') return `${old[change.old]} -> ${now[change.now]}`;
    return change.numbers.map(({ from, to }) => `${from} => ${to}`).join(', ');
  });
}

const LONG = 'A paragraph that is long enough to say by itself what it is about.';
const LONG_2 = 'Another paragraph that is long enough to stand on its own feet here.';

describe('the paragraphs of a page', () => {
  it('splits a long paragraph into sentences, so an edit in it is one small change', () => {
    const text = (price: string): string =>
      `${LONG} ${LONG_2} The card costs ${price} in our shop from today on, while stocks last. ${LONG_2} ${LONG} ${LONG_2} ${LONG}`;
    const old = pageUnits(text('1,599.00 €'));
    const now = pageUnits(text('1,499.00 €'));
    expect(old.length).toBeGreaterThan(4);
    expect(changes(old, now)).toEqual(['1,599.00 => 1,499.00']);
  });

  it('cuts text without an end, and never inside a character', () => {
    const units = pageUnits('😀'.repeat(1_200));
    expect(units.every((unit) => unit.length <= 1_000 && !unit.includes('\ufffd'))).toBe(true);
    expect(units.join('')).toBe('😀'.repeat(1_200));
  });

  it('splits sentences of a language that writes no spaces', () => {
    expect(pageUnits('チケットは本日の午後六時まで販売しています。'.repeat(30)).length).toBeGreaterThan(5);
  });

  it('reads one number with its marks, and thousands with a space', () => {
    expect(shapeOf('Price: 1,599.00 €').numbers).toEqual(['1,599.00']);
    expect(shapeOf('1 599 € statt 1 799 €')).toEqual({ mask: '# € statt # €', numbers: ['1 599', '1 799'] });
    expect(shapeOf('Room 12, 2026 100 people').numbers).toEqual(['12', '2026', '100']);
    expect(shapeOf('Updated 2026-12-22 at 12:31.').numbers).toEqual(['2026-12-22', '12:31']);
  });

  it('knows a clock, a date and an age, and takes no score or price for one', () => {
    expect(['12:31', '08:00:05', '2026-12-22', '22.12.26'].every(isClock)).toBe(true);
    expect(['2:1', '1.599.000', '1,599', '12'].some(isClock)).toBe(false);
    expect(['3 hours ago', 'vor 3 Stunden', '3時間前', 'il y a 3 heures'].every(isAgo)).toBe(true);
    expect(isAgo('Price 300')).toBe(false);
  });
});

describe('the markup of a page', () => {
  const look = (text: string) => {
    const url = 'https://shop.example.com/';
    const checker = checkerOf({ now: START }, { request: scripted({ [url]: { text } }) });
    return checker.look({ type: 'page', url, lookFor: null }, null, signal());
  };

  it('costs no more than its length, also when no tag of it ends', async () => {
    const hostile = [
      '<a b='.repeat(400_000),
      `${'<main>'.repeat(480)}<a b="${'x'.repeat(1_900_000)}">x</a>`,
      `${'<nav><form>'.repeat(1_500)}${'</ '.repeat(650_000)}`,
      `${'<nav><select>'.repeat(1_500)}${'</ '.repeat(650_000)}`,
      `${'<article>'.repeat(480)}${'</article><article>'.repeat(60_000)}`,
    ];
    for (const part of hostile) {
      const started = performance.now();
      await look(`<title>Shop</title><p>${LONG}</p>${part}`);
      expect([part.slice(0, 12), performance.now() - started < 5_000]).toEqual([part.slice(0, 12), true]);
    }
  });

  it('is read to its end when it is only large', async () => {
    const replies = `${'<article><div class="reply"><p>Reply</p>'.repeat(12)}${'</div></article>'.repeat(12)}`;
    const picture = `<img alt="" src="data:image/png;base64,${'iVBORw0K'.repeat(25_000)}">`;
    const page = `<main><h1>Shop</h1>${picture}${replies.repeat(60)}<p>${LONG}</p></main>`;
    expect(as('first', await look(page)).seen).toContain(LONG);
  });
});

describe('the words to look for', () => {
  const units = ['Header', 'Tickets', 'On sale', 'Footer', 'Inside', 'Größe L'];

  it('picks each paragraph with the words, and its neighbours', () => {
    expect(unitsAround(units, lookForTerms('tickets'))).toEqual(['Header', 'Tickets', 'On sale']);
    expect(unitsAround(units, lookForTerms('grösse, GRÖßE'))).toEqual(['Inside', 'Größe L']);
    expect(unitsAround(units, lookForTerms('nothing here'))).toEqual([]);
    expect(unitsAround(units, lookForTerms(null))).toEqual(units);
    expect(unitsAround(units, lookForTerms(' , ;'))).toEqual(units);
  });

  it('takes a short word only when it stands alone', () => {
    expect(unitsAround(['Inside', 'x', 'y', 'In stock'], lookForTerms('"in stock"'))).toEqual(['y', 'In stock']);
  });

  it('keeps the comma of a number', () => {
    expect(lookForTerms('1,599 €, sold out')).toEqual([
      ['1,599', '€'],
      ['sold', 'out'],
    ]);
  });
});

describe('what changed', () => {
  it('sees two short words that change places under their labels', () => {
    const old = ['Small', 'In stock', 'Large', 'Sold out'];
    expect(changes(old, ['Small', 'Sold out', 'Large', 'In stock'])).toEqual([
      'In stock -> Sold out',
      'Sold out -> In stock',
    ]);
    expect(changes(old, ['Small', 'In stock', 'Large', 'In stock'])).toEqual(['Sold out -> In stock']);
  });

  it('says nothing about a paragraph that only moved', () => {
    expect(changes([LONG, 'Buy', LONG_2, 'Sold'], [LONG_2, 'Sold', LONG, 'Buy'])).toEqual([]);
    expect(changes(['Top', 'Menu', LONG], ['Top', LONG, 'Menu'])).toEqual([]);
  });

  it('says only what is new when something goes in before short paragraphs', () => {
    expect(changes(['News', 'A', 'B', 'C'], ['News', 'X', 'A', 'B', 'C'])).toEqual(['new X']);
    expect(changes(['News', 'X', 'A', 'B', 'C'], ['News', 'A', 'B', 'C'])).toEqual(['gone X']);
    expect(changes(['Buy', 'Buy', 'Buy'], ['Buy', 'Buy'])).toEqual(['gone Buy']);
  });

  it('pairs a number that changed while the paragraph moved', () => {
    const price = (value: string): string => `The graphics card costs ${value} € with the cooler in the box.`;
    expect(changes([price('1599'), LONG, LONG_2], [LONG, LONG_2, price('1499')])).toEqual(['1599 => 1499']);
  });

  it('takes a list that is replaced as a whole for new text', () => {
    const list = (word: string): string[] => [
      'News',
      ...Array.from({ length: 12 }, (_, i) => `${word} ${'abcdefghijkl'[i]}`),
    ];
    const result = changes(list('Old'), list('Fresh'));
    expect(result.filter((change) => change.startsWith('new '))).toHaveLength(12);
    expect(result.filter((change) => change.startsWith('gone '))).toHaveLength(12);
    // The same button under each headline does not make each headline a changed one.
    const withButtons = (word: string): string[] => list(word).flatMap((text) => [text, 'Read more']);
    expect(changes(withButtons('Old'), withButtons('Fresh')).filter((change) => change.includes('->'))).toEqual([]);
  });

  it('is fast for two large pages with nothing in common, and for thousands of equal lines', () => {
    const page = (word: string): string[] => Array.from({ length: 4_000 }, (_, i) => `${word} line ${i} of the page`);
    const started = performance.now();
    expect(changes(page('old'), page('new'))).toHaveLength(8_000);
    expect(changes(Array(4_000).fill('Buy'), Array(3_999).fill('Buy'))).toEqual(['gone Buy']);
    expect(performance.now() - started).toBeLessThan(3_000);
  });
});

describe('the end of a page that is cut', () => {
  const page = (from: number, to: number): string[] =>
    Array.from(
      { length: to - from },
      (_, i) => `Offer number ${'abcdefghijklmnopqrstuvwxyz'.repeat(2)[from + i]}${i % 7}`,
    );
  const told = (old: string[], now: string[], oldCut: boolean, nowCut: boolean): string[] => {
    const [before, after] = [pageSide(old), pageSide(now)];
    const changes = pageChanges(before, after);
    const kept = withoutCutEnd(changes, { side: before, isCut: oldCut }, { side: after, isCut: nowCut });
    return kept.map((change) => change.type);
  };

  it('leaves out what goes over it, and only on the side that was cut', () => {
    const long = Array.from(
      { length: 40 },
      (_, i) => `${LONG} Number ${'abcdefghij'[i % 10]}${'klmn'[Math.floor(i / 10)]}`,
    );
    const [short, whole] = [long.slice(0, 37), long];
    expect(told(whole, short, false, true)).toEqual([]);
    expect(told(short, whole, true, false)).toEqual([]);
    expect(told(whole, short, true, false)).toEqual(['gone', 'gone', 'gone']);
    expect(told(short, whole, false, true)).toEqual(['new', 'new', 'new']);
    // Not at the end: a real change.
    expect(told(whole, [...long.slice(0, 20), ...long.slice(21)], true, true)).toEqual(['gone']);
  });

  it('still tells of a page that is another one, and of a short one', () => {
    const other = page(0, 26).map((text) => text.replace('Offer', 'Story'));
    expect(told(page(0, 26), other, true, true).length).toBeGreaterThan(30);
    expect(told([LONG, LONG_2, 'Sold out'], [LONG, LONG_2], true, true)).toEqual(['gone']);
  });
});

describe('a page that is too big', () => {
  const url = 'https://clinic.example.com/';
  const looks = (pages: readonly { text: string; isCut?: true }[]) => {
    let at = 0;
    const checker = checkerOf({ now: START }, { request: async () => ({ ...reply(pages[at++]!) }) });
    return (seen: string | null) => checker.look({ type: 'page', url, lookFor: null }, seen, signal());
  };
  const reply = ({ text, isCut }: { text: string; isCut?: true }) => ({
    kind: 'response' as const,
    status: 200,
    contentType: 'text/html',
    text,
    ...(isCut ? { isCut } : {}),
  });
  const keptIn = (seen: string): string[] => (JSON.parse(seen) as { units: string[] }).units;

  it('loses no paragraph when the cut is behind its content', async () => {
    const page = (word: string) => ({
      text: `<main><h1>Clinic</h1><p>${LONG}</p><p>Appointments are ${word}</p></main><script>var a = "${'x'.repeat(50)}`,
      isCut: true as const,
    });
    const look = looks([page('closed'), page('open')]);
    const { seen } = as('first', await look(null));
    expect(keptIn(seen).at(-1)).toBe('Appointments are closed');
    expect(as('news', await look(seen)).news.data).toContain('Appointments are open');
  });

  it('keeps only whole paragraphs, wherever the cut is', async () => {
    const whole = `<html><body><h1>Clinic</h1><!-- a > b --><p class="a b">One <b title='x'>bold</b> word</p>
      <script type="x">if (a > b) { c("p") }</script><style>p > a { color: red }</style>
      <ul><li>First <a href="/a?b=c">link</a> here</li><li>Second</li></ul><p>Last one</p></body></html>`;
    const paragraphs = keptIn(as('first', await looks([{ text: whole }])(null)).seen);
    expect(paragraphs).toHaveLength(5);
    const start = whole.indexOf('</h1>') + 5;
    for (let end = start; end < whole.length; end++) {
      const { seen } = as('first', await looks([{ text: whole.slice(0, end), isCut: true }])(null));
      const kept = keptIn(seen);
      expect([end, kept]).toEqual([end, paragraphs.slice(0, kept.length)]);
      expect(JSON.parse(seen)).toMatchObject({ cut: true });
    }
  });
});

describe('a wall in the place of a page', () => {
  const ASKED = 'https://shop.example.com/lamp';
  const wall = (units: string[], more: { got?: string; asked?: string; htmlChars?: number } = {}): string | null =>
    wallOf({ asked: ASKED, got: more.asked ?? ASKED, htmlChars: 900, units, ...more });

  it('is known by the address the site sends to', () => {
    for (const [got, code] of [
      ['https://consent.example.com/m?continue=lamp', 'no-text'],
      ['https://www.example.com/sonstiges/zustimmung/auswahl.html', 'no-text'],
      ['https://shop.example.com/signin?next=%2Flamp', 'sign-in'],
      ['https://login.example.com/', 'sign-in'],
      ['https://shop.example.com/Login.aspx', 'sign-in'],
      ['https://shop.example.com/lamp/consent-to-shine', null],
      ['https://shop.example.com/en/lamp?login=1', null],
    ] as const) {
      expect([got, wall(Array(60).fill(LONG), { got })]).toEqual([got, code]);
    }
    const login = 'https://shop.example.com/login';
    expect(wall([LONG], { asked: login, got: 'https://shop.example.com/en/login' })).toBeNull();
  });

  it('is known by its first words, when there are few', () => {
    expect(wall(['Verifying your request...', 'Please wait while we verify your session.'])).toBe('no-text');
    expect(wall(['示例', '正在进行安全检测...'])).toBe('no-text');
    expect(wall(['Please enable JavaScript to go on.', LONG])).toBe('no-text');
    expect(wall(['How to enable JavaScript', ...Array(30).fill(LONG)])).toBeNull();
    // What stands under the form of an ordinary small page.
    expect(wall(['Lamp', '24 €', LONG, LONG_2, 'Your name', 'Protected by a check: you are not a robot.'])).toBeNull();
    expect(wall([LONG, 'We use cookies. With “Accept all” you consent to all of them.'])).toBeNull();
  });

  it('is an empty shell, and no page that is short by nature', () => {
    expect(wall(['.'], { htmlChars: 35_000 })).toBe('no-text');
    expect(wall(['Example shop'], { htmlChars: 35_000 })).toBe('no-text');
    expect(wall(['Loading…'])).toBe('no-text');
    expect(wall(['OPEN'])).toBeNull();
    expect(wall(['All systems work. Last check today at 12:31, no reports.'], { htmlChars: 35_000 })).toBeNull();
  });
});

describe('noise', () => {
  /** Follows a page through its looks: the changes that count at each one. */
  function follow(pages: string[][]): Array<{ told: number; ignored: string[] }> {
    let streaks: Streaks = {};
    return pages.slice(1).map((page, i) => {
      const old = pageSide(pages[i]!);
      const now = pageSide(page);
      const sifted = siftNoise(pageChanges(old, now), old, now, streaks);
      streaks = sifted.streaks;
      return { told: sifted.changes.length, ignored: sifted.ignored.map((item) => item.value ?? 'text') };
    });
  }
  const rest = Array.from({ length: 14 }, (_, i) => `${LONG} Part ${'abcdefghijklmn'[i]}.`);

  it('leaves out what changed in each of the last three looks, and hears it again after a quiet one', () => {
    const page = (visitors: string): string[] => [...rest, `Visitors today: ${visitors}`];
    const looks = follow([page('10'), page('12'), page('15'), page('19'), page('23'), page('23'), page('30')]);
    expect(looks.map((look) => look.told)).toEqual([1, 1, 0, 0, 0, 1]);
    expect(looks[2]!.ignored).toEqual(['19']);
  });

  it('leaves out one number of a paragraph and still tells the other one', () => {
    const page = (price: string, at: string): string[] => [...rest, `Price ${price} €, last checked by us at ${at}`];
    const looks = follow([
      page('1599', '08:00'),
      page('1599', '09:00'),
      page('1599', '10:00'),
      page('1599', '11:00'),
      page('1499', '12:00'),
    ]);
    expect(looks.map((look) => look.told)).toEqual([1, 1, 0, 1]);
    expect(looks[3]!.ignored).toEqual(['12:00']);
  });

  it('leaves out an ad that is another one each time', () => {
    const page = (ad: string): string[] => [rest[0]!, ad, ...rest.slice(1)];
    expect(follow([page('Shoes'), page('Cars'), page('Tea'), page('Beds')]).map((look) => look.told)).toEqual([
      1, 1, 0,
    ]);
  });

  it('never takes a growing list for noise', () => {
    const page = (count: number): string[] => [
      'News',
      ...Array.from({ length: count }, (_, i) => `Order ${count - i} has left our house`),
      ...rest,
    ];
    expect(follow([page(1), page(2), page(3), page(4), page(5)]).map((look) => look.told)).toEqual([1, 1, 1, 1]);
  });

  it('goes on telling the one thing the person watches, but not its clock', () => {
    const page = (price: string, at: string): string[] => ['Bitcoin', `${price} €`, `Updated ${at}`];
    const looks = follow([
      page('61000', '08:00'),
      page('62000', '09:00'),
      page('60500', '10:00'),
      page('60400', '11:00'),
      page('49000', '12:00'),
    ]);
    expect(looks.map((look) => look.told)).toEqual([2, 2, 1, 1]);
    expect(looks[3]!.ignored).toEqual(['12:00']);
  });
});
