/** The `@` of a message to Personal: which one leads the agent to a file of the computer, and which one stays. */

import { describe, expect, it } from 'vite-plus/test';

import { withFileMarks, withoutFileMarks } from '../src/chat/file-marks.js';

describe('an @ in a message', () => {
  it('is taken away where it can lead out of the empty folder of the agent', () => {
    for (const text of [
      'see @/etc/hosts',
      'see (@/etc/hosts).',
      'see @@/etc/hosts',
      'see @ /etc/hosts',
      'see @\n../.ssh/id_rsa',
      'see @../../.ssh/id_rsa:1-40',
      'see @a/../../../.ssh/id_rsa',
      'see @x@../../.ssh/id_rsa',
      String.raw`see @C:\Users\mara\notes.txt`,
      String.raw`see @\\server\share\a.txt`,
      String.raw`see @..\..\a.txt`,
      'https://shop.example/@/etc/hosts',
      'https://shop.example/@/../../../etc/hosts',
      '\u200B@/etc/hosts',
      '＠@/etc/hosts',
    ]) {
      const sent = withoutFileMarks(text);
      expect(leadsOut(sent), text).toBe(false);
      expect(withFileMarks(sent)).toBe(withFileMarks(text));
    }
  });

  it('stays in a web address, a name and an email address', () => {
    for (const text of [
      'Read https://www.video.example/@some.channel/videos for me',
      'https://maps.example/maps/@52.5200,13.4050,12z',
      'https://packages.example/package/@types/node/v/22.1.0',
      'I am @mara on that site, write to mara@post.example',
      '写信给@小明',
    ]) {
      expect(withoutFileMarks(text)).toBe(text);
    }
  });

  it('is found in a long text at once', () => {
    const started = performance.now();
    for (const part of ['@', '..', '@a', 'a', '@ ', '../', '@../']) withoutFileMarks(part.repeat(200_000));
    expect(performance.now() - started).toBeLessThan(2_000);
  });
});

/** The files the agent would read: the word behind each mark, as its own prompt parser takes them. */
function leadsOut(text: string): boolean {
  for (let at = text.indexOf('@'); at !== -1; at = text.indexOf('@', at + 1)) {
    if (/[\p{L}\p{N}_]$/u.test(text.slice(0, at))) continue;
    const word = /[^\p{White_Space}]+/u.exec(text.slice(at + 1))?.[0].replace(/^@/, '') ?? '';
    if (/^(?:[\\/]|[a-z]:)|\.\.[\\/]/i.test(word)) return true;
  }
  return false;
}
