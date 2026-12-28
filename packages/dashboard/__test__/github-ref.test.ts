/** The argument scanner of the GitHub routes (`src/github/ref.ts`): only these keys may reach a GitHub request. */

import { describe, expect, it } from 'vite-plus/test';

import { parseRefKey, refLookupKey } from '../src/github/ref.js';

describe('parseRefKey', () => {
  it('takes the five kinds', () => {
    expect(parseRefKey('oxc-project/oxc/pull/91')).toEqual({
      kind: 'number',
      owner: 'oxc-project',
      repo: 'oxc',
      number: '91',
    });
    expect(parseRefKey('cli/cli/issue/2147483647')).toEqual({
      kind: 'number',
      owner: 'cli',
      repo: 'cli',
      number: '2147483647',
    });
    expect(parseRefKey('cli/cli/commit/AEC38089147AE38264668843FA6126022C56A0E4')).toEqual({
      kind: 'commit',
      owner: 'cli',
      repo: 'cli',
      sha: 'aec38089147ae38264668843fa6126022c56a0e4',
    });
    expect(parseRefKey('napi-rs/napi-rs/advisory/GHSA-2mgv-3h6m-5c38')).toEqual({
      kind: 'advisory',
      owner: 'napi-rs',
      repo: 'napi-rs',
      ghsa: 'GHSA-2mgv-3h6m-5c38',
    });
    expect(parseRefKey('Brooooooklyn/Image/release/@napi-rs/image@1.17.1')).toEqual({
      kind: 'release',
      owner: 'Brooooooklyn',
      repo: 'Image',
      tag: '@napi-rs/image@1.17.1',
    });
  });

  it('takes a tag as written, up to 100 characters', () => {
    for (const tag of ['v2.60.0', '1.0.0+build.5', 'release/2026/12', 'V1', 'a%b', 'a'.repeat(100)]) {
      expect(parseRefKey(`o/r/release/${tag}`)).toEqual({ kind: 'release', owner: 'o', repo: 'r', tag });
    }
  });

  it.each([
    ['nothing', ''],
    ['a leading -', '-v1'],
    ['a leading /', '/v1'],
    ['a trailing /', 'v1/'],
    ['an empty part', 'a//b'],
    ['a space', 'v 1'],
    ['a control character', 'v\u00001'],
    ['a line break', 'v1\n'],
    ['a bidi control', '\u202ev1'],
    ['a non-ASCII letter', 'vé'],
    ['a colon', 'a:b'],
    ['a question mark', 'v1?x'],
    ['a backslash', 'a\\b'],
    ['101 characters', 'a'.repeat(101)],
  ])('rejects a tag with %s', (_what, tag) => {
    expect(parseRefKey(`o/r/release/${tag}`)).toBeNull();
  });

  it('keeps the case of owner and repo, and takes the edges of each part', () => {
    expect(parseRefKey('Cli/CLI/pull/1')).toMatchObject({ owner: 'Cli', repo: 'CLI' });
    expect(parseRefKey(`${'a'.repeat(39)}/r/pull/1`)).not.toBeNull();
    expect(parseRefKey(`o/${'r'.repeat(100)}/pull/1`)).not.toBeNull();
    expect(parseRefKey('o/.github/pull/1')).toMatchObject({ repo: '.github' });
    expect(parseRefKey('o/r_x.y-z/pull/1')).toMatchObject({ repo: 'r_x.y-z' });
    expect(parseRefKey('o_x/r/pull/1')).toMatchObject({ owner: 'o_x' });
    expect(parseRefKey('o/r/commit/abcdef0')).toMatchObject({ sha: 'abcdef0' });
    expect(parseRefKey(`o/r/commit/${'a'.repeat(40)}`)).not.toBeNull();
  });

  it.each([
    ['an owner starting with -', '-x/r/pull/1'],
    ['an owner starting with _', '_x/r/pull/1'],
    ['a repo starting with -', 'o/-r/pull/1'],
    ['a repo of dots', 'o/../pull/1'],
    ['a repo of one dot', 'o/./pull/1'],
    ['a leading zero', 'o/r/pull/01'],
    ['zero', 'o/r/issue/0'],
    ['eleven digits', 'o/r/pull/99999999999'],
    ['a number past 2147483647', 'o/r/pull/2147483648'],
    ['a fifth part', 'o/r/pull/1/x'],
    ['three parts', 'o/r/pull'],
    ['an empty part', 'o//pull/1'],
    ['pulls', 'o/r/pulls/1'],
    ['issues', 'o/r/issues/1'],
    ['a short sha', 'o/r/commit/abc'],
    ['a sha that is not hex', 'o/r/commit/zzzzzzz'],
    ['a 41-digit sha', `o/r/commit/${'a'.repeat(41)}`],
    ['a percent sign', 'o/r%2f/pull/1'],
    ['braces', 'o/{owner}/pull/1'],
    ['a question mark', 'o/r?x/pull/1'],
    ['a hash', 'o/r#x/pull/1'],
    ['an at sign', 'o/r@x/pull/1'],
    ['a space', 'o/r x/pull/1'],
    ['a control character', 'o/r\u0000/pull/1'],
    ['a non-ASCII letter', 'o/ré/pull/1'],
    ['a 40-character owner', `${'a'.repeat(40)}/r/pull/1`],
    ['a 101-character repo', `o/${'r'.repeat(101)}/pull/1`],
    ['a 257-character key', `o/r/pull/${'1'.repeat(248)}`],
    ['releases', 'o/r/releases/v1'],
    ['an empty key', ''],
    ['__proto__', '__proto__'],
    ['a minus number', 'o/r/pull/-1'],
  ])('rejects %s', (_what, key) => {
    expect(parseRefKey(key)).toBeNull();
  });

  it('takes the longest key the grammar allows', () => {
    const key = `${'a'.repeat(39)}/${'r'.repeat(100)}/release/${'a'.repeat(100)}`;
    expect(key.length).toBe(249);
    expect(parseRefKey(key)).not.toBeNull();
  });

  it.each([
    ['lower-case prefix', 'ghsa-2mgv-3h6m-5c38'],
    ['upper-case groups', 'GHSA-2MGV-3H6M-5C38'],
    ['18 characters', 'GHSA-2mgv-3h6m-5c3'],
    ['20 characters', 'GHSA-2mgv-3h6m-5c38x'],
    ['a fourth group', 'GHSA-2mgv-3h6m-5c38-2222'],
    ['an underscore for a hyphen', 'GHSA-2mgv_3h6m-5c38'],
    ['1, not in the alphabet', 'GHSA-1mgv-3h6m-5c38'],
    ['a, not in the alphabet', 'GHSA-2mgv-3h6m-5c3a'],
    ['0, not in the alphabet', 'GHSA-2mgv-3h6m-5c30'],
    ['a leading hyphen', '-GHSA-2mgv-3h6m-5c3'],
  ])('rejects an advisory id with %s', (_what, id) => {
    expect(parseRefKey(`o/r/advisory/${id}`)).toBeNull();
  });

  it('rejects the advisory kind under another name', () => {
    expect(parseRefKey('o/r/advisories/GHSA-2mgv-3h6m-5c38')).toBeNull();
    expect(parseRefKey('o/r/security/GHSA-2mgv-3h6m-5c38')).toBeNull();
  });

  it('takes every letter of the alphabet in every group', () => {
    const alphabet = '23456789cfghjmpqrvwx';
    for (let i = 0; i < alphabet.length; i += 4) {
      const group = alphabet.slice(i, i + 4);
      expect(parseRefKey(`o/r/advisory/GHSA-${group}-${group}-${group}`)).not.toBeNull();
    }
  });
});

describe('refLookupKey', () => {
  it('shares one key for pull and issue of a number, whatever the case of the repository', () => {
    const pull = parseRefKey('Cli/CLI/pull/1')!;
    const issue = parseRefKey('cli/cli/issue/1')!;
    expect(refLookupKey(pull)).toBe('cli/cli#1');
    expect(refLookupKey(issue)).toBe('cli/cli#1');
    expect(refLookupKey(parseRefKey('o/r/commit/ABCDEF0')!)).toBe('o/r@abcdef0');
    expect(refLookupKey(parseRefKey('N/R/advisory/GHSA-2mgv-3h6m-5c38')!)).toBe('n/r!GHSA-2mgv-3h6m-5c38');
    expect(refLookupKey(parseRefKey('N/R/release/@s/Pkg@1.0.0')!)).toBe('n/r:@s/Pkg@1.0.0');
  });
});
