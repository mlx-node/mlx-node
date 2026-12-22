import { describe, expect, it } from 'vite-plus/test';

import {
  foldWords,
  gistOf,
  hasAll,
  holdsGist,
  holdsPhrase,
  phraseOf,
  rankTexts,
  snippetOf,
  wantedOf,
} from '../src/personal/word-search.js';

const finds = (query: string, text: string): boolean => hasAll(foldWords(text), wantedOf(query));

describe('the search box', () => {
  it('reads letter case, accents, width and punctuation as nothing', () => {
    expect(finds('MULLER', 'Frau Müller, Zahnärztin')).toBe(true);
    expect(finds('strasse', 'Hauptstrasse 5, Lange Straße')).toBe(true);
    expect(finds('école', "Demain à l'École")).toBe(true);
    expect(finds('５０９０', 'the 5090 card')).toBe(true);
    expect(finds('istanbul', 'İSTANBUL')).toBe(true);
    expect(finds('don’t', "I don't")).toBe(true);
  });

  it('takes a half typed word, but only from its start', () => {
    expect(finds('vegeta', 'I am vegetarian')).toBe(true);
    expect(finds('tarian', 'I am vegetarian')).toBe(false);
  });

  it('wants every word', () => {
    expect(finds('lena nuts', 'Nuts are bad for Lena')).toBe(true);
    expect(finds('lena milk', 'Nuts are bad for Lena')).toBe(false);
  });

  it('finds Chinese, Japanese, Korean and Thai anywhere in a sentence, in the order it was typed', () => {
    expect(finds('顯卡', '我想買5090顯卡的價格')).toBe(true);
    expect(finds('5090顯卡', '我想買5090顯卡的價格')).toBe(true);
    expect(finds('卡顯', '我想買5090顯卡的價格')).toBe(false);
    expect(finds('ラーメン', '明日はラーメンを食べる')).toBe(true);
    expect(finds('ﾗｰﾒﾝ', '明日はラーメンを食べる')).toBe(true);
    expect(finds('학교', '학교에 전화하기')).toBe(true);
    expect(finds('แพ้', 'ฉันแพ้ถั่ว')).toBe(true);
  });

  it('finds nothing for a query without a word', () => {
    for (const query of ['', '  ', '…', '👍', '"%_*']) expect(finds(query, 'anything 100%')).toBe(false);
  });
});

describe('the best texts', () => {
  const texts = [
    'I am allergic to peanuts and to cats.',
    'The report of the week is the one with the numbers and the plan for the team.',
    'Lena starts school in September.',
    'The router in the kitchen is slow, and the one in the hall is fine.',
    '我對花生過敏',
  ].map(foldWords);

  it('puts the rare word before the common ones, and leaves out what shares only common ones', () => {
    expect(rankTexts('what is the name of the school', texts, 5)).toEqual([2]);
  });

  it('knows a word of the same family', () => {
    expect(rankTexts('allergies', texts, 5)).toEqual([0]);
    expect(rankTexts('routers', texts, 5)).toEqual([3]);
  });

  it('knows one and many of a short word, and the two spellings of an umlaut', () => {
    for (const [query, text] of [
      ['nuts', 'Lena has a nut allergy'],
      ['nut', 'Lena is allergic to nuts'],
      ['dogs', 'My dog is called Bo'],
      ['cars', 'drives a car'],
      ['boxes', 'the box in the hall'],
      ['babies', 'the baby sleeps'],
      ['Kinder', 'ein Kind in der Schule'],
      ['Mueller', 'Termin bei Dr. Müller'],
      ['Müller', 'Termin bei Dr. Mueller'],
      ['strasse', 'Adresse: Lange Straße 5'],
    ]) {
      expect(rankTexts(query, [foldWords(text)], 5), query).toEqual([0]);
    }
    expect(rankTexts('car', ['a card came', 'the car is red'].map(foldWords), 5)[0]).toBe(1);
    expect(rankTexts('cars', [foldWords('a card came')], 5)).toEqual([]);
    expect(rankTexts('nuts', ['a nut', 'some nuts'].map(foldWords), 5)).toEqual([1, 0]);
  });

  it('knows a name that is an empty word in another language', () => {
    const rows = ["Mia's birthday is on 3 May", "Lena's birthday is on 5 June"].map(foldWords);
    expect(rankTexts("When is Mia's birthday?", rows, 2)[0]).toBe(0);
    expect(rankTexts('Mia birthday', rows, 2)[0]).toBe(0);
    expect(rankTexts('mia birthday', rows, 2)[0]).toBe(0);
    // A word like "on" alone brings nothing.
    expect(rankTexts('the plan on Friday', rows, 2)).toEqual([]);
  });

  it('finds Chinese by pairs, also when the words around differ', () => {
    expect(rankTexts('花生可以吃嗎', texts, 5)).toEqual([4]);
  });

  it('prefers the whole word, and of two that fit as well the newer one', () => {
    const rows = ['the car is red', 'a card came', 'the car is blue'].map(foldWords);
    expect(rankTexts('car', rows, 3).slice(0, 2)).toEqual([2, 0]);
  });

  it('answers a query without words, and no texts, with nothing', () => {
    expect(rankTexts('?!', texts, 5)).toEqual([]);
    expect(rankTexts('car', [], 5)).toEqual([]);
    expect(rankTexts('school', texts, 0)).toEqual([]);
  });
});

describe('what a sentence is about', () => {
  const holds = (text: string, note: string): boolean => holdsGist(foldWords(text), gistOf(note)!);

  it('is in a text with one of the thing for many, and in a joined word', () => {
    expect(holds('Something without a nut, because of your allergy', 'Allergic to nuts')).toBe(true);
    expect(holds('Wegen deiner Nussallergie ohne Mandeln', 'Allergisch gegen Nüsse')).toBe(true);
    expect(holds('The two cats sleep', 'cat')).toBe(true);
  });

  it('is not in a text that lacks a word, or has it by chance', () => {
    expect(holds('A pharmacy sells allergy tests', 'Allergic to nuts')).toBe(false);
    expect(holds('A category of its own', 'cat')).toBe(false);
    expect(holds('I like nuts', 'Allergic to nuts')).toBe(false);
  });
});

describe('a phrase', () => {
  const holds = (text: string, quote: string): boolean => holdsPhrase(foldWords(text), phraseOf(quote)!);

  it('stands in a row of whole words', () => {
    expect(holds('Well, I’m allergic to nuts!', 'i’m allergic to NUTS')).toBe(true);
    expect(holds('I am allergic, she goes nuts', 'allergic nuts')).toBe(false);
    expect(holds('doughnuts for all', 'nuts')).toBe(false);
    expect(holds('其實我吃素，你呢', '我吃素')).toBe(true);
  });

  it('is still found when it was cut inside a word', () => {
    expect(holds('I am allergic to peanuts', 'I am allergic to pean…')).toBe(true);
  });

  it('is telling only when it is long enough to mean one thing', () => {
    expect(['yes', 'nuts', '我吃素'].map((text) => phraseOf(text)!.telling)).toEqual([false, false, false]);
    expect(['I am vegetarian', '我對花生過敏'].map((text) => phraseOf(text)!.telling)).toEqual([true, true]);
    expect(phraseOf('👍')).toBeNull();
  });
});

describe('the words around a match', () => {
  it('shows the match of a long text in one line, cut at words', () => {
    const text = `${'before it '.repeat(40)}\n\nthe Müller family ${'after it '.repeat(40)}`;
    const shown = snippetOf(text, wantedOf('muller'), 80);
    expect(shown).toContain('the Müller family');
    expect(shown.length).toBeLessThanOrEqual(82);
    expect(shown).toMatch(/^…(before|it) .* (after|it)…$/);
  });

  it('keeps a short text whole and never cuts a character in two', () => {
    expect(snippetOf('a  short\nline', wantedOf('short'), 80)).toBe('a short line');
    const emoji = `${'😀'.repeat(100)}茶${'😀'.repeat(100)}`;
    const shown = snippetOf(emoji, wantedOf('茶'), 40);
    expect(shown).toContain('茶');
    expect(shown.isWellFormed()).toBe(true);
    expect(snippetOf(`x${emoji}`, wantedOf('茶'), 40).isWellFormed()).toBe(true);
  });

  it('shows the end of a text whose match is the last word', () => {
    expect(snippetOf(`${'word '.repeat(60)}needle`, wantedOf('needle'), 40)).toMatch(/^…(word )+needle$/);
  });
});
