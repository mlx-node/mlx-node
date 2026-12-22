import { describe, expect, it } from 'vite-plus/test';

import {
  foldWords,
  hasAll,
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
