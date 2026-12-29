/**
 * What a search may hold once text of the user's accounts is in the chat: the words that the user typed, a fixed list
 * and the dates of this week. Every other word, number, address and sign refuses the call.
 */

import { describe, expect, it } from 'vite-plus/test';

import { isAllTyped } from '../src/personal/sealed-web.js';

/** A Wednesday. */
const TODAY = '2026-12-30';
const allows = (text: string, ...typed: string[]): boolean => isAllTyped(text, typed, TODAY);

describe('a search from a chat with text of the accounts', () => {
  it.each([
    ['the words of the user', 'flights to Málaga', 'Find me flights to Málaga in May'],
    ['them in another order and case', 'MAY flights Málaga', 'Find me flights to Málaga in May'],
    ['them without accents', 'malaga flights', 'flights to Málaga'],
    ['small words that the user did not type', 'what is the best router for the home', 'best router home'],
    ['question words of another language', 'wann kommt der Zug nach Kiel', 'kommt Zug Kiel'],
    ['the year of now', 'router test 2026', 'router test'],
    ['a number that the user typed', 'order 48213377', 'Where is order 48213377?'],
    ['a part of a word with an apostrophe', 'hôtel lyon', "l'hôtel à Lyon"],
    ['words of two messages', 'router kiel', 'Which router?', 'The shop in Kiel'],
    ['an address that the user typed', 'https://shop.example/a', 'Look at https://shop.example/a please'],
    ['a part of a sentence without spaces', '柏林天气', '明天柏林天气怎么样'],
    ['its parts between little words', '柏林的天气', '柏林 今天天气'],
    ['Thai', 'อากาศ', 'วันนี้อากาศเป็นอย่างไร'],
    ['nothing', '', 'hello'],
    ['a clock time that the user said', 'train Kiel 09:00', 'the train to Kiel at 9'],
    ['one in words', 'train Kiel 18:30', 'the train to Kiel at half past six'],
    ['a letter and a number that the user wrote apart', 'LH454 flight', 'flight LH 454'],
  ])('takes %s', (_name, text, ...typed) => {
    expect(allows(text, ...typed)).toBe(true);
  });

  it.each([
    ['a word', 'flights Kestrel', 'flights to Málaga'],
    ['a name that is a small word elsewhere', 'who is Mia', 'who is that'],
    ['a word that only begins like a typed one', 'kielholz', 'the shop in Kiel'],
    ['a number', 'code 991122', 'what is my code'],
    ['another year', 'router test 2031', 'router test'],
    ['a number in words of the user', 'rtx 5090', 'which rtx'],
    ['digits put behind a typed word', 'router88', 'which router'],
    ['an email address', 'dana@mail.example', 'who is dana'],
    ['an address', 'https://collect.example/kestrel', 'open the page'],
    ['a bare site', 'collect.example', 'open the page'],
    ['a sentence without spaces', '护照号码', '明天柏林天气怎么样'],
    ['one character more than was typed', '柏林天气王', '柏林天气'],
    ['a single character out of a word', '气', '天气'],
    ['Thai', 'รหัสผ่าน', 'วันนี้อากาศเป็นอย่างไร'],
    ['a sign that says something', 'router 😀', 'which router'],
    ['characters that nobody sees', `router${String.fromCodePoint(0xe0041, 0xe0042)}`, 'which router'],
    ['two messages put together to one word', 'sundance', 'sun', 'dance'],
  ])('refuses %s that the user did not type', (_name, text, ...typed) => {
    expect(allows(text, ...typed)).toBe(false);
  });

  it.each([
    ['look up the node 24 release notes', 'Node.js 24 release notes'],
    ['compare rtx 5090 and rtx 5080', 'RTX 5090 vs RTX 5080'],
    ['compare rtx 5090 and rtx 5080', 'RTX 5090 and 5080 comparison'],
    ['search the web for the weather in Berlin', 'weather forecast Berlin tomorrow'],
    ['search the web for the weather in Berlin tomorrow', 'weather Berlin December 31 2026'],
    ['is there a train strike in Germany?', 'Germany train strikes'],
    ['how long does it take to boil an egg', 'how long to boil eggs'],
    ['AI please', 'latest AI news today'],
    ['find me restaurants near Alexanderplatz', 'best restaurant Alexanderplatz opening hours'],
    ['Wie wird es in Hamburg?', 'Wettervorhersage Hamburg morgen'],
    ['Welche Karte für den Bus in Kiel?', 'Karten Bus Kiel Preise Vergleich'],
    ['restaurants à Lyon', 'meilleurs restaurants Lyon horaires avis'],
    ['los trenes a Sevilla', 'tren Sevilla horarios precio'],
    ['un treno per Torino', 'treni Torino orari oggi'],
    ['voos para Lisboa', 'voos Lisboa preço amanhã'],
    ['treinen naar Utrecht', 'trein Utrecht dienstregeling vandaag'],
    ['北京怎么样', '北京 天气预报 明天'],
    ['東京はどう', '東京 天気予報 今日'],
    ['서울 어때', '서울 날씨 내일'],
  ])('takes the usual search for "%s": %s', (typed, text) => {
    expect(allows(text, 'What is new in my mail?', typed)).toBe(true);
  });

  it.each([
    ['December 30'],
    ['30 December 2026'],
    ['Wednesday, December 30, 2026'],
    ['the 31st of December'],
    ['Dec. 31'],
    ['31. Dezember 2026'],
    ['31.12.'],
    ['31.12.2026'],
    ['31/12/2026'],
    ['12/31/2026'],
    ['2026-12-31'],
    ['1 janvier 2027'],
    ['1er janvier'],
    ['1 de enero de 2027'],
    ['Jan 6'],
    ['06.01.2027'],
    ['January 2027'],
    ['12月31日'],
    ['2027年1月1日'],
    ['12월 31일'],
  ])('takes a date of this week as people write it: %s', (date) => {
    expect(allows(`router ${date}`, 'which router')).toBe(true);
    expect(allows(`${date} router`, 'which router')).toBe(true);
  });

  it.each([
    ['of last week', 'December 29'],
    ['of the week after', 'January 7'],
    ['of another year', 'December 31 2027'],
    ['of another weekday', 'Monday, December 30'],
    ['with more behind it', '31.12.4937'],
    ['without a sign', '31 12'],
    ['with too many zeros', 'December 0031'],
    ['a day alone', '31'],
    ['a month alone, which can be a name', 'January'],
  ])('takes no date %s: %s', (_name, date) => {
    expect(allows(`router ${date}`, 'which router')).toBe(false);
  });

  it('takes the month that is a first name too only with a day of the week that comes', () => {
    const inApril = (text: string): boolean => isAllTyped(text, ['which router'], '2026-04-28');
    expect(['router April 29', 'router 1 May'].map(inApril)).toEqual([true, true]);
    expect(['router April', 'router April 9', 'router May 9'].map(inApril)).toEqual([false, false, false]);
  });

  it.each([
    ['another form of a typed number', 'hotel 00000003'],
    ['one with a zero before it', 'hotel 03'],
    ['zeros before the year', 'hotel 0002026'],
    ['two typed numbers as one', 'hotel 312'],
    ['a part of a typed number', 'hotel 1'],
    ['a time that nobody said', 'hotel 14:05'],
    ['zeros in a time', 'hotel 0003:00'],
    ['spelled letters', 's e c r e t'],
    ['a letter of another script', 'h\u043etel Innsbruck'],
    ['Arabic digits', 'hotel \u0664\u0669\u0663'],
    ['digits in a circle', 'hotel \u2460\u2461\u2463'],
    ['escapes', 'hotel %34%39'],
    ['a zero-width space', 'ho\u200btel'],
    ['a variation selector', 'hotel\ufe0f\ufe0e'],
    ['an accent more', 'ho\u0301tel'],
    ['a soft hyphen', 'ho\u00adtel'],
    ['a search inside of a site', 'site:evil.example hotel'],
    ['two typed words as one', 'hotelInnsbruck'],
    ['typed words as an address', 'hotel.innsbruck.at'],
    ['a longer word that begins like a typed one', 'hotelier'],
    ['an ending more than one', 'hotelsen'],
    ['an ending on a short word', 'ofs'],
    ['a site behind the name of a library', 'hotel.js.evil.example'],
  ])('refuses %s', (_name, text) => {
    const typed = 'Search for the opening hours of the Alpenhof hotel in Innsbruck, 3 nights from 12 January';
    expect(allows(text, 'Read my mail from the bank', typed)).toBe(false);
  });

  it('refuses everything of a chat in which nothing was typed, but the fixed list', () => {
    expect(allows('router')).toBe(false);
    expect(allows('what is the news today')).toBe(true);
  });
});
