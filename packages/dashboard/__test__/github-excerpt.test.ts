/**
 * The description excerpt of a GitHub card (`src/github/excerpt.ts`): Markdown and HTML of real pull request and
 * issue bodies read as one line of plain words, cut on a word.
 */

import { describe, expect, it } from 'vite-plus/test';

import { EXCERPT_MAX, EXCERPT_SOURCE_MAX, plainExcerpt } from '../src/github/excerpt.js';

describe('plainExcerpt', () => {
  it('reads a pull request template as its words', () => {
    const body = [
      '<!-- Thank you for the pull request! Please describe it below. -->',
      '## Summary',
      '',
      'Fixes #886: the **scheduler** no longer _deadlocks_ when `run_once` is called twice.',
      '',
      '- [x] Tests',
      '- [ ] Docs',
      '',
      '```ts',
      'const secret = "code is not words";',
      '```',
      '',
      '| a | b |',
      '|---|:-:|',
      '| 1 | 2 |',
    ].join('\r\n');
    expect(plainExcerpt(body)).toBe(
      'Summary Fixes #886: the scheduler no longer deadlocks when run_once is called twice. Tests Docs a b 1 2',
    );
  });

  it('keeps the words of links and images and drops their targets, tags and badges', () => {
    expect(
      plainExcerpt(
        '<p align="center"><img src="x.png" alt="logo"></p>\n[![CI](https://ci/badge.svg)](https://ci) See [the docs][1] and <https://oxc.rs>.\n\n[1]: https://docs',
      ),
    ).toBe('CI See the docs and https://oxc.rs. [1]: https://docs');
    expect(plainExcerpt('Uses <code>foo</code><b>bar</b> and a<br>b, 1 < 2 > 0')).toBe(
      'Uses foobar and a b, 1 < 2 > 0',
    );
  });

  it('reads escapes and entities, and keeps underscores inside words', () => {
    expect(plainExcerpt('a \\*literal\\* star, snake_case, __init__ &amp; &lt;tag&gt; &#39;q&#x27; &bogus; &')).toBe(
      "a *literal* star, snake_case, init & <tag> 'q' &bogus; &",
    );
  });

  it('drops quote, heading and list markers, rules and setext lines', () => {
    expect(plainExcerpt('> Quoted\n> > twice\n\nTitle\n=====\n\n---\n1. first\n2) second\n### Third')).toBe(
      'Quoted twice Title first second Third',
    );
  });

  it('gives null for no words, a comment that never ends, or no string', () => {
    expect(plainExcerpt('')).toBeNull();
    expect(plainExcerpt('<!-- only a template')).toBeNull();
    expect(plainExcerpt('```\ncode only\n```')).toBeNull();
    expect(plainExcerpt(null)).toBeNull();
    expect(plainExcerpt(42)).toBeNull();
  });

  it(`cuts at a space before ${EXCERPT_MAX} units and ends with an ellipsis`, () => {
    const words = Array.from({ length: 120 }, (_, i) => `word${i}`).join(' ');
    const excerpt = plainExcerpt(words)!;
    expect(excerpt.length).toBeLessThanOrEqual(EXCERPT_MAX);
    expect(excerpt.endsWith('…')).toBe(true);
    expect(words.startsWith(excerpt.slice(0, -1))).toBe(true);
    expect(words[excerpt.length - 1]).toBe(' ');
  });

  it('never splits a surrogate pair, and reads only the first part of a long body', () => {
    const emoji = plainExcerpt('😀'.repeat(400))!;
    expect(emoji.length).toBeLessThanOrEqual(EXCERPT_MAX);
    expect(emoji.endsWith('😀…')).toBe(true);
    const tail = `${'a'.repeat(EXCERPT_SOURCE_MAX)}<!-- x -->`;
    expect(plainExcerpt(`<!--${tail}`)).toBeNull();
  });
});
