/**
 * The pure steps behind code that moves from version to version (`ui/src/components/arc-x/code-steps`). The iPhone app runs
 * the same steps and has the same cases: a number changed here changes there too.
 */

import { describe, expect, it } from 'vite-plus/test';

import { characterEnds, moveTimes, shownStep, typedCount } from '../ui/src/components/arc-x/code-steps/move-times.js';
import { changedBands, changedLines, pairWords, wordsOf } from '../ui/src/components/arc-x/code-steps/words.js';

/** `words` as line:start:text; `pairs` by them, -1 for a new word; `bands` as first line and count. */
const CASES = [
  {
    a: 'const total = 1;',
    b: 'const total = price * 2;',
    words: '0:0:const 0:6:total 0:12:= 0:14:price 0:20:* 0:22:2 0:23:;',
    pairs: [0, 1, 2, -1, -1, -1, -1],
    bands: [[0, 1]],
    added: 1,
    removed: 1,
  },
  {
    a: 'a();\nload(user);\nb();',
    b: 'load(user);\na();\nb();',
    words: '0:0:load 0:4:( 0:5:user 0:9:) 0:10:; 1:0:a 1:1:( 1:2:) 1:3:; 2:0:b 2:1:( 2:2:) 2:3:;',
    pairs: [4, 5, 6, 7, 8, 0, 1, 2, 3, 9, 10, 11, 12],
    bands: [],
    added: 0,
    removed: 0,
  },
  {
    a: 'let 名前 = "x"; // 日本 test',
    b: 'let 名前 = "xy";\n// 日本 test',
    words: '0:0:let 0:4:名前 0:7:= 0:9:" 0:10:xy 0:12:" 0:13:; 1:0:/ 1:1:/ 1:3:日本 1:6:test',
    pairs: [0, 1, 2, 3, -1, 5, 6, 7, 8, 9, 10],
    bands: [[0, 1]],
    added: 2,
    removed: 1,
  },
  {
    a: 'return <b>Save</b>;',
    b: 'return (\n  <b on={save}>Save</b>\n);',
    words:
      '0:0:return 0:7:( 1:2:< 1:3:b 1:5:on 1:7:= 1:8:{ 1:9:save 1:13:} 1:14:> 1:15:Save 1:19:< 1:20:/ 1:21:b 1:22:> 2:0:) 2:1:;',
    pairs: [0, -1, 1, 2, -1, -1, -1, -1, -1, 3, 4, 5, 6, 7, 8, -1, -1],
    bands: [[0, 3]],
    added: 3,
    removed: 1,
  },
  {
    a: 'function f() {\n  go();\n}',
    b: 'async function f() {\n  try {\n    go();\n  } catch (e) {\n    log(e);\n  }\n}',
    words:
      '0:0:async 0:6:function 0:15:f 0:16:( 0:17:) 0:19:{ 1:2:try 1:6:{ 2:4:go 2:6:( 2:7:) 2:8:; 3:2:} 3:4:catch 3:10:( 3:11:e 3:12:) 3:14:{ 4:4:log 4:7:( 4:8:e 4:9:) 4:10:; 5:2:} 6:0:}',
    pairs: [-1, 0, 1, 2, 3, 4, -1, -1, 5, 6, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 9],
    bands: [
      [0, 2],
      [3, 3],
    ],
    added: 5,
    removed: 1,
  },
];

describe('the words of a step', () => {
  for (const one of CASES) {
    it(`pairs ${JSON.stringify(one.b.slice(0, 24))} with the step before`, () => {
      const words = wordsOf(one.b);
      const pairs = pairWords(wordsOf(one.a), words);
      expect(words.map((word) => `${word.line}:${word.start}:${word.text}`).join(' ')).toBe(one.words);
      expect(pairs).toEqual(one.pairs);
      expect(changedBands(words, pairs)).toEqual(one.bands);
      expect(changedLines(one.a, one.b)).toEqual({ added: one.added, removed: one.removed });
    });
  }

  it('counts no line that only moved in, and no empty line', () => {
    expect(changedLines('a();\n\nb();', 'if (x) {\n  a();\n}\n\n\nb();')).toEqual({ added: 2, removed: 0 });
  });
});

describe('the step that shows', () => {
  const steps = [
    { id: 'a', partial: false },
    { id: 'b', partial: false },
    { id: 'c', partial: true },
  ];

  it('is the first one of a view that was there already', () => {
    expect(shownStep(steps, null, false)).toBe('a');
  });

  it('is the last ready one of a view that was seen while it came', () => {
    expect(shownStep(steps, null, true)).toBe('b');
    expect(shownStep([...steps.slice(0, 2), { id: 'c', partial: false }], null, true)).toBe('c');
  });

  it('is the one the person picked, also when more steps come', () => {
    expect(shownStep(steps, 'a', true)).toBe('a');
    expect(shownStep(steps, 'gone', true)).toBe('b');
  });

  it('is the one that still grows only while no step is ready', () => {
    expect(shownStep([{ id: 'a', partial: true }], null, true)).toBe('a');
    expect(shownStep([], null, true)).toBeNull();
  });
});

describe('the times of a move', () => {
  it('types new words after the others began to glide, one character after the other', () => {
    const times = moveTimes({ glides: true, leaves: true, typed: [10, 20], bands: [0, 1] });
    expect(times.typeStart).toBeCloseTo(0.24);
    expect(times.typeEnd).toBeCloseTo(0.24 + 0.36);
    expect(times.words[1]).toBeCloseTo(0.24 + 0.12);
    expect(times.bands).toEqual(times.words);
    expect(times.end).toBeCloseTo(0.6 + 0.2);
  });

  it('starts to type at once when nothing moves or goes', () => {
    const times = moveTimes({ glides: false, leaves: false, typed: [2], bands: [0] });
    expect(times.typeStart).toBe(0);
    expect(times.typeEnd).toBeCloseTo(0.16);
  });

  it('types much code faster', () => {
    const times = moveTimes({ glides: true, leaves: false, typed: [400, 600], bands: [] });
    expect(times.typeEnd).toBeCloseTo(0.24 + 0.9);
    expect(times.end).toBeCloseTo(0.24 + 0.9 + 0.2);
  });

  it('lasts as long as what happens in it', () => {
    expect(moveTimes({ glides: true, leaves: false, typed: [], bands: [] }).end).toBeCloseTo(0.6);
    expect(moveTimes({ glides: false, leaves: true, typed: [], bands: [] }).end).toBeCloseTo(0.18);
    expect(moveTimes({ glides: false, leaves: true, typed: [], bands: [-1] }).end).toBeCloseTo(0.18);
    expect(moveTimes({ glides: false, leaves: false, typed: [], bands: [] }).end).toBe(0);
  });

  it('shows the first character at the start of a word and all of them at its end', () => {
    expect(typedCount(0.239, 0.24, 0.012, 4)).toBe(0);
    expect(typedCount(0.24, 0.24, 0.012, 4)).toBe(1);
    expect(typedCount(0.24 + 0.012, 0.24, 0.012, 4)).toBe(2);
    expect(typedCount(0.24 + 0.047, 0.24, 0.012, 4)).toBe(4);
    expect(typedCount(9, 0.24, 0.012, 4)).toBe(4);
  });

  it('never cuts a character in two', () => {
    expect(characterEnds('save')).toEqual([1, 2, 3, 4]);
    expect(characterEnds('名前')).toEqual([1, 2]);
    expect(characterEnds('e\u0301a')).toEqual([2, 3]);
    expect(characterEnds('👨‍👩‍👧x')).toEqual([8, 9]);
  });
});
