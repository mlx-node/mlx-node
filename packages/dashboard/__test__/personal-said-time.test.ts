/** The numbers, clock times and days that typed words say, in the languages of the app. Today is Tuesday 2026-12-22. */

import { describe, expect, it } from 'vite-plus/test';

import {
  hasRelativeDay,
  isTimeWord,
  refusedTimes,
  saidDays,
  saidNumbers,
  saidTimes,
  saysRepeat,
} from '../src/personal/said-time.js';

const clock = { now: Date.UTC(2026, 11, 22, 7, 14), zone: 'Europe/Berlin' };

describe('saidNumbers', () => {
  it.each([
    ['two kids and twenty-one cats', ['2', '21']],
    ['einundzwanzig Katzen', ['21']],
    ['vingt et un chats et dix-sept chiens', ['21', '17']],
    ['veintidós gatos', ['22']],
    ['drieëntwintig katten', ['23']],
    ['二十三楼', ['23']],
    ['the third of May', ['3', '5']],
    ['half past six', ['6', '18', '30']],
  ])('%s', (text, numbers) => {
    expect(saidNumbers(text)).toEqual(expect.arrayContaining(numbers));
  });

  it.each([
    'two hundred euros',
    'thirty-five euros',
    'zwei Millionen',
    '二百元',
    '二零二六年',
    'un chat',
    'um den See',
  ])('reads no large number and no article in "%s"', (text) => {
    expect(saidNumbers(text)).toEqual([]);
  });
});

describe('saidTimes', () => {
  it.each([
    ['at six', ['06:00', '18:00']],
    ['at half past six', ['06:30', '18:30']],
    ['um halb sieben', ['06:30', '18:30']],
    ['à sept heures et demie', ['07:30', '19:30']],
    ['a las seis y media', ['06:30', '18:30']],
    ['at 6:45', ['06:45', '18:45']],
    ['六点半', ['06:30', '18:30']],
    ['下午3点', ['03:00', '15:00']],
    ['noon', ['12:00']],
    ['um Mitternacht', ['00:00']],
    ['tomorrow evening', ['19:00']],
    ['heute Morgen', ['09:00']],
  ])('%s', (text, times) => {
    expect([...saidTimes(text)].sort()).toEqual(times);
  });

  it.each(['at six days', 'six kids', '早一点', '3時間', 'Sonnabend'])('hears none in "%s"', (text) => {
    expect([...saidTimes(text)]).toEqual([]);
  });

  it.each([
    ['Not at noon, evening instead', ['19:00'], ['12:00']],
    ['not in the evening', [], ['19:00']],
    ['nicht um sechs, um sieben', ['07:00', '19:00'], ['06:00', '18:00']],
    ['not at half past six', [], ['06:30', '18:30']],
    ['不要六点，七点', ['07:00', '19:00'], ['06:00', '18:00']],
    ['No, noon', ['12:00'], []],
    // Both: what is wanted wins.
    ['not at noon today, at noon tomorrow', ['12:00'], []],
  ])('"%s"', (text, said, refused) => {
    expect([...saidTimes(text)].sort()).toEqual(said);
    expect([...refusedTimes(text)].sort()).toEqual(refused);
  });
});

describe('saidDays', () => {
  it.each([
    ['actually no, not tomorrow, on Saturday', ['2026-12-26']],
    ['tomorrow', ['2026-12-23']],
    ['the day after tomorrow', ['2026-12-24']],
    ['übermorgen', ['2026-12-24']],
    ['pasado mañana', ['2026-12-24']],
    ['nächsten Montag', ['2026-12-28', '2027-01-04']],
    // Today is a Tuesday.
    ['Tuesday', ['2026-12-22', '2026-12-29']],
    ['next week', ['2026-12-28', '2026-12-29']],
    ['in three days', ['2026-12-25']],
    ['in zwei Wochen', ['2027-01-05']],
    ['in 2 months', ['2027-02-22']],
    ['dans trois mois', ['2027-03-22']],
    ['2个月后', ['2027-02-22']],
    ['two months ago', []],
    ['three days ago', []],
    ['vor zwei Wochen', []],
    ['il y a deux mois', []],
    ['hace tres días', []],
    ['due mesi fa', []],
    ['2个月前', []],
    ['Samstagabend', ['2026-12-26']],
    ['on sun', ['2026-12-27']],
    ['sexta-feira', ['2026-12-25']],
    ['周六', ['2026-12-26']],
    ['下周三', ['2026-12-23', '2026-12-30']],
    ['三天后', ['2026-12-25']],
    ['土曜日', ['2026-12-26']],
    ['내일', ['2026-12-23']],
  ])('%s', (text, days) => {
    expect([...saidDays(text, clock)].sort()).toEqual(days);
  });

  it.each(['not tomorrow', 'nicht am Freitag', '不是周六', 'guten Morgen', 'por la mañana', 'The sun is out'])(
    'hears none in "%s"',
    (text) => {
      expect([...saidDays(text, clock)]).toEqual([]);
    },
  );
});

describe('hasRelativeDay', () => {
  it.each(['The exam is tomorrow.', 'In two weeks', 'Prüfung nächste Woche', '明天考试', '下周三考试'])(
    '%s',
    (text) => {
      expect(hasRelativeDay(text)).toBe(true);
    },
  );

  it.each(['The exam is on Friday.', 'Exam on 2026-12-23', 'Works at night', '周三考试'])('not in "%s"', (text) => {
    expect(hasRelativeDay(text)).toBe(false);
  });
});

it('knows a repeat by its unit', () => {
  for (const text of ['every other week', 'jeden Tag', 'tous les jours', 'daily', '每周五', 'every 2 hours']) {
    expect(saysRepeat(text), text).toBe(true);
  }
  for (const text of ['every time', 'jeder weiß das', 'each of them']) expect(saysRepeat(text), text).toBe(false);
});

it('knows a word of time', () => {
  expect(['tomorrow', 'saturday', 'montagabend', 'six', '18', 'uhr', 'noon'].filter(isTimeWord)).toHaveLength(7);
  expect(['school', 'pay', 'lena', 'wants'].filter(isTimeWord)).toEqual([]);
});
