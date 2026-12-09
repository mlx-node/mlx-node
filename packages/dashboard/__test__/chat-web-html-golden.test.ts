/**
 * `web_fetch` reads HTML byte for byte as main (834a9e185) does, the browser read being MAIN's DOM walk: `htmlText` of
 * every page the browser read and web tests gave it, a seeded tag-soup corpus (raw text, math and svg, comments, broken
 * and unclosed tags, entities, links), pages past its work cap and the pages a read budget once cut (nested articles
 * around long attributes), each against the title and text main's `htmlText` gave.
 */

import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';

import { describe, expect, it } from 'vite-plus/test';

import { htmlText } from '../src/chat/web/html-text.js';

interface Case {
  html: string;
  base: string | null;
  title: string;
  text: string;
}

const GOLDEN = new URL('./fixtures/chat-web-html-golden.json.gz', import.meta.url);

describe('web_fetch HTML golden', () => {
  it('R19 A-3: reads every stored page to the title and text main gave', () => {
    const { cases } = JSON.parse(gunzipSync(readFileSync(GOLDEN)).toString('utf8')) as { cases: Case[] };
    expect(cases).toHaveLength(2_157);
    const changed: number[] = [];
    for (const [i, c] of cases.entries()) {
      const read = htmlText(c.html, c.base ?? undefined);
      if (read.title !== c.title || read.text !== c.text) changed.push(i);
    }
    expect(changed).toEqual([]);
  });
});
