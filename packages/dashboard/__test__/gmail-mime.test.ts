/**
 * The message Send builds: addresses parsed by hand (no header can be smuggled in), a UTF-8 subject as RFC 2047 words,
 * the body in base64, a reply's In-Reply-To and References, and Gmail's base64url `raw`.
 */

import { describe, expect, it } from 'vite-plus/test';

import {
  buildMessage,
  encodedWords,
  mailDate,
  messageIds,
  parseMailboxes,
  rawMessage,
  replyReferences,
  type OutgoingMail,
} from '../src/chat/gmail-account/mime.js';

function headerBlock(message: string): Map<string, string> {
  const head = message.slice(0, message.indexOf('\r\n\r\n'));
  const out = new Map<string, string>();
  let name = '';
  for (const line of head.split('\r\n')) {
    if (line.startsWith(' ')) out.set(name, `${out.get(name)!}\r\n${line}`);
    else {
      const colon = line.indexOf(': ');
      name = line.slice(0, colon);
      out.set(name, line.slice(colon + 2));
    }
  }
  return out;
}

/** RFC 2047 `B` words back to text. */
function decodeWords(value: string): string {
  return value
    .split('\r\n ')
    .map((word) => {
      expect(word.startsWith('=?UTF-8?B?') && word.endsWith('?=')).toBe(true);
      expect(word.length).toBeLessThanOrEqual(75);
      return Buffer.from(word.slice(10, -2), 'base64');
    })
    .reduce((all, b) => Buffer.concat([all, b]), Buffer.alloc(0))
    .toString('utf8');
}

const BASE: OutgoingMail = {
  from: 'dana@example.com',
  to: [{ name: null, address: 'sam@example.com' }],
  cc: [],
  subject: 'Hello',
  body: 'Hi Sam,\nThursday works.\n',
  replyTo: null,
  date: new Date(Date.UTC(2026, 11, 3, 14, 2, 0)),
};

describe('addresses', () => {
  it('reads names, quotes and lists', () => {
    expect(parseMailboxes('Sam Ortiz <sam@example.com>, priya@x.org')).toEqual([
      { name: 'Sam Ortiz', address: 'sam@example.com' },
      { name: null, address: 'priya@x.org' },
    ]);
    expect(parseMailboxes('"Ortiz, Sam" <sam@example.com>; b@c.io')).toEqual([
      { name: 'Ortiz, Sam', address: 'sam@example.com' },
      { name: null, address: 'b@c.io' },
    ]);
    expect(parseMailboxes('')).toEqual([]);
  });

  it('refuses anything that could add a header or is no address', () => {
    expect(parseMailboxes('sam@example.com\r\nBcc: evil@x.com')).toBeNull();
    expect(parseMailboxes('sam@example.com\nBcc: evil@x.com')).toBeNull();
    expect(parseMailboxes('not an address')).toBeNull();
    expect(parseMailboxes('a@b')).toBeNull();
    expect(parseMailboxes('<a@@b.com>')).toBeNull();
    expect(parseMailboxes('Sam <sam@example.com')).toBeNull();
  });
});

describe('the message', () => {
  it('encodes a UTF-8 subject and display name as encoded words', () => {
    const subject = 'Ré: Café meeting — 会议 🚀 '.repeat(3).trim();
    const message = buildMessage({ ...BASE, subject, to: [{ name: 'Zoë Ünal', address: 'zoe@example.com' }] });
    const headers = headerBlock(message);
    expect(decodeWords(headers.get('Subject')!)).toBe(subject);
    const to = headers.get('To')!;
    expect(decodeWords(to.slice(0, to.indexOf(' <')))).toBe('Zoë Ünal');
    expect(to.endsWith(' <zoe@example.com>')).toBe(true);
  });

  it('keeps a plain ASCII subject and quotes a plain name', () => {
    const headers = headerBlock(buildMessage({ ...BASE, to: [{ name: 'Ortiz, Sam', address: 'sam@example.com' }] }));
    expect(headers.get('Subject')).toBe('Hello');
    expect(headers.get('To')).toBe('"Ortiz, Sam" <sam@example.com>');
    expect(headers.get('From')).toBe('dana@example.com');
    expect(headers.get('Date')).toBe('Thu, 03 Dec 2026 14:02:00 +0000');
    expect(headers.get('MIME-Version')).toBe('1.0');
    expect(headers.get('Content-Type')).toBe('text/plain; charset="UTF-8"');
    expect(headers.get('Content-Transfer-Encoding')).toBe('base64');
    expect(headers.has('In-Reply-To')).toBe(false);
  });

  it('turns a line break in the subject into a space', () => {
    const headers = headerBlock(buildMessage({ ...BASE, subject: 'Hi\r\nBcc: x@y.com' }));
    expect(headers.get('Subject')).toBe('Hi  Bcc: x@y.com');
    expect(headers.has('Bcc')).toBe(false);
  });

  it('puts the body in base64 with CRLF line ends', () => {
    const message = buildMessage({ ...BASE, body: 'Línea 1\nLine 2\r\nLine 3' });
    const body = message
      .slice(message.indexOf('\r\n\r\n') + 4)
      .split('\r\n')
      .join('');
    expect(Buffer.from(body, 'base64').toString('utf8')).toBe('Línea 1\r\nLine 2\r\nLine 3');
    for (const line of message.split('\r\n')) expect(line.length).toBeLessThanOrEqual(998);
  });

  it('adds In-Reply-To and References for a reply', () => {
    const replyTo = { messageId: '<m3@mail.example.com>', references: '<m1@x> <m2@x>' };
    const headers = headerBlock(buildMessage({ ...BASE, replyTo }));
    expect(headers.get('In-Reply-To')).toBe('<m3@mail.example.com>');
    expect(headers.get('References')).toBe('<m1@x>\r\n <m2@x>\r\n <m3@mail.example.com>');
    expect(replyReferences({ messageId: '<a@b>', references: '' })).toEqual(['<a@b>']);
    expect(messageIds('junk <a@b> <c d> <e@f>')).toEqual(['<a@b>', '<e@f>']);
  });

  it('gives Gmail base64url without padding', () => {
    const raw = rawMessage(BASE);
    expect(raw.includes('+') || raw.includes('/') || raw.includes('=')).toBe(false);
    expect(Buffer.from(raw, 'base64url').toString('utf8')).toBe(buildMessage(BASE));
  });

  it('never splits a character across encoded words', () => {
    const text = '🚀'.repeat(40);
    expect(decodeWords(encodedWords(text))).toBe(text);
    expect(mailDate(new Date(Date.UTC(2026, 0, 5, 3, 4, 5)))).toBe('Mon, 05 Jan 2026 03:04:05 +0000');
  });
});
