/**
 * Browser tool input, read leniently by one module that `mlx_browser` and the host share: every accepted spelling of
 * each argument becomes one canonical call, an address without a scheme gets the right one (plain `new URL` reads
 * `localhost:5173` as the scheme `localhost:`), anything else is refused whole, and the host signs the same text the
 * server would for a direct call and for a `use_tool` call with its input as an object or as JSON text.
 */

import { createHash } from 'node:crypto';

import { describe, expect, expectTypeOf, it } from 'vite-plus/test';

import {
  BROWSER_KEYS,
  BROWSER_TOOL_NAMES,
  browserToolName,
  canonicalText,
  exactBrowserCall,
  readBrowserArgs,
  readKey,
  readPress,
  readRef,
  readUrl,
  type BrowserCall,
  type BrowserKey,
} from '../src/chat/browser/args.js';
import {
  askLine,
  dropLine,
  isBookingId,
  isKeyText,
  isToolCallId,
  readReplyLine,
  replyLine,
  reserveLine,
  TOOL_CALL_ID_MAX_CHARS,
} from '../src/chat/browser/broker-wire.js';
import type * as Wire from '../src/chat/browser/broker-wire.js';
import * as Main from '../src/chat/browser/main-wire.js';
import { PRESS_KEY_NAMES, type PressKeyName } from '../src/chat/browser/result-text.js';
import { interactionInput } from '../src/chat/route-input.js';

function sig(call: BrowserCall | null): string | null {
  return call === null ? null : createHash('sha256').update(canonicalText(call)).digest('hex');
}

describe('browser args: ref', () => {
  it('reads every spelling of a ref as eN', () => {
    for (const value of ['e12', 'E12', '@e12', '[e12]', 'ref=e12', 'REF=e12', ' e12 ', '12', 12, '[@E12]']) {
      expect(readRef(value), String(value)).toBe('e12');
    }
    expect(readRef('e1')).toBe('e1');
    expect(readRef('e999999')).toBe('e999999');
  });

  it('R29 R-1h: a ref reads up to e999999999, the bound MAIN shares; e1000000000 is refused', () => {
    for (const value of ['e999999999', 'E999999999', '999999999', 999_999_999, '[e999999999]', 'ref=e999999999']) {
      expect(readRef(value), String(value)).toBe('e999999999');
    }
    expect(readRef('e1000000')).toBe('e1000000');
    for (const value of ['e1000000000', '1000000000', 1_000_000_000, 'e9999999999']) {
      expect(readRef(value), String(value)).toBeNull();
    }
    expect(readBrowserArgs('browser_click', { ref: 'e999999999' })).toEqual({
      tool: 'browser_click',
      ref: 'e999999999',
    });
    expect(readBrowserArgs('browser_click', { ref: 'e1000000000' })).toBeNull();
  });

  it('zero ref: refused at once (bad-request), since MAIN reads only refs 1 to 999999999 and never answers e0', () => {
    for (const value of ['e0', 'E0', '0', 0, '@e0', '[e0]', 'ref=e0']) {
      expect(readRef(value), String(value)).toBeNull();
    }
    expect(readBrowserArgs('browser_click', { ref: 0 })).toBeNull();
    expect(readBrowserArgs('browser_type', { ref: 'e0', text: 'x' })).toBeNull();
    expect(exactBrowserCall({ tool: 'browser_click', ref: 'e0' })).toBeNull();
    // MAIN's request reader (desktop `control-panel/browser-messages.ts` `isRef`): a safe integer from 1 to 999999999.
    const mainTakes = (n: number): boolean => Number.isSafeInteger(n) && n >= 1 && n <= 999_999_999;
    for (const n of [-1, 0, 1, 2, 10, 999_999, 1_000_000, 999_999_998, 999_999_999, 1_000_000_000]) {
      expect([n, readRef(n) !== null], 'number').toEqual([n, mainTakes(n)]);
      expect([n, readRef(`e${String(n)}`) !== null], 'text').toEqual([n, mainTakes(n)]);
    }
  });

  it('refuses a leading zero, too many digits, other words and other types', () => {
    for (const value of [
      'e012',
      'e1234567890',
      1_000_000_000,
      'e',
      '',
      'e1x',
      'button e5',
      'e-1',
      -1,
      1.5,
      true,
      null,
      {},
    ]) {
      expect(readRef(value), JSON.stringify(value)).toBeNull();
    }
  });

  it('takes the first key that is there: ref, element, target, id', () => {
    expect(readBrowserArgs('browser_click', { ref: 'e1', element: 'e2' })).toEqual({
      tool: 'browser_click',
      ref: 'e1',
    });
    expect(readBrowserArgs('browser_click', { element: 'e2', target: 'e3' })).toEqual({
      tool: 'browser_click',
      ref: 'e2',
    });
    expect(readBrowserArgs('browser_click', { target: 'e3', id: 'e4' })).toEqual({ tool: 'browser_click', ref: 'e3' });
    expect(readBrowserArgs('browser_click', { id: 4 })).toEqual({ tool: 'browser_click', ref: 'e4' });
    expect(readBrowserArgs('browser_click', { ref: null, id: 'e4' })).toEqual({ tool: 'browser_click', ref: 'e4' });
    expect(readBrowserArgs('browser_click', { ref: 'bad', id: 'e4' })).toBeNull();
    expect(readBrowserArgs('browser_click', {})).toBeNull();
  });
});

describe('browser args: url', () => {
  it('gives an address without a scheme the right one', () => {
    const cases: Array<[string, string]> = [
      ['localhost:5173', 'http://localhost:5173/'],
      ['localhost', 'http://localhost/'],
      ['app.localhost:3000/x', 'http://app.localhost:3000/x'],
      ['127.0.0.1:8000', 'http://127.0.0.1:8000/'],
      ['127.0.0.1:8000/a', 'http://127.0.0.1:8000/a'],
      ['[::1]:3000', 'http://[::1]:3000/'],
      ['example.com/x', 'https://example.com/x'],
      ['example.com', 'https://example.com/'],
      ['Example.COM:8443/a?b=1#c', 'https://example.com:8443/a?b=1#c'],
      ['example.com/go?to=https://other.example', 'https://example.com/go?to=https://other.example'],
      ['10.0.0.1:80', 'https://10.0.0.1:80/'],
    ];
    for (const [text, url] of cases) expect(readUrl(text), text).toBe(url);
  });

  it('keeps http only for a host on this machine', () => {
    expect(readUrl('http://site.example')).toBe('https://site.example/');
    expect(readUrl('HTTP://site.example/a')).toBe('https://site.example/a');
    expect(readUrl('https://site.example/a b')).toBe('https://site.example/a%20b');
    expect(readUrl('http://localhost:5173/x')).toBe('http://localhost:5173/x');
    expect(readUrl('http://127.0.0.1:8000')).toBe('http://127.0.0.1:8000/');
    expect(readUrl('http://[::1]:3000')).toBe('http://[::1]:3000/');
    expect(readUrl('https://localhost:5173')).toBe('https://localhost:5173/');
  });

  it('refuses other schemes, an empty host, a bad port and an over-long address', () => {
    for (const text of [
      'javascript:alert(1)',
      'mailto:a@b',
      'about:blank',
      'data:text/html,x',
      'file:///etc/hosts',
      'ftp://example.com/',
      'chrome://settings',
      '/path',
      ':8080',
      '//example.com',
      'example.com:',
      'example.com:abc',
      'example.com:1234567',
      '[::1',
      '',
      '   ',
      `https://example.com/${'a'.repeat(2048)}`,
    ]) {
      expect(readUrl(text), text).toBeNull();
    }
    expect(readUrl(42)).toBeNull();
  });

  it('reads url, address, href and link, first one there wins', () => {
    expect(readBrowserArgs('browser_open', { address: 'example.com', url: 'example.org' })).toEqual({
      tool: 'browser_open',
      url: 'https://example.org/',
    });
    for (const key of ['address', 'href', 'link']) {
      expect(readBrowserArgs('browser_open', { [key]: 'example.com' })).toEqual({
        tool: 'browser_open',
        url: 'https://example.com/',
      });
    }
    expect(readBrowserArgs('browser_open', { url: 'javascript:alert(1)' })).toBeNull();
  });
});

describe('browser args: type', () => {
  it('reads text, value, query or input; a number is its text; longer than 2,000 is refused', () => {
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: 'usb c cable', press: 'Enter' })).toEqual({
      tool: 'browser_type',
      ref: 'e3',
      text: 'usb c cable',
      press: 'Enter',
    });
    for (const key of ['value', 'query', 'input']) {
      expect(readBrowserArgs('browser_type', { element: '@e3', [key]: 'x' })).toEqual({
        tool: 'browser_type',
        ref: 'e3',
        text: 'x',
        press: null,
      });
    }
    expect(readBrowserArgs('browser_type', { ref: 3, text: 2026 })).toMatchObject({ text: '2026' });
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: '' })).toMatchObject({ text: '' });
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: '  keep  ' })).toMatchObject({ text: '  keep  ' });
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: 'a'.repeat(2000) })).not.toBeNull();
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: '😀'.repeat(2000) })).not.toBeNull();
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: 'a'.repeat(2001) })).toBeNull();
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: true })).toBeNull();
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: Number.NaN })).toBeNull();
    expect(readBrowserArgs('browser_type', { ref: 'e3' })).toBeNull();
  });

  it('reads the key after typing from press, submit or then; anything else is no key', () => {
    for (const value of ['Enter', 'enter', '\n', true, 'yes', 'RETURN']) expect(readPress(value)).toBe('Enter');
    for (const value of ['Tab', 'tab', '\t']) expect(readPress(value)).toBe('Tab');
    for (const value of [false, 'no', 'Escape', 1, null, undefined, '']) expect(readPress(value)).toBeNull();
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: 'x', submit: true })).toMatchObject({ press: 'Enter' });
    expect(readBrowserArgs('browser_type', '{"ref":"e3","text":"x","then":"tab"}')).toMatchObject({ press: 'Tab' });
    expect(readBrowserArgs('browser_type', { ref: 'e3', text: 'x', press: 'Escape' })).toMatchObject({ press: null });
  });
});

describe('browser args: press', () => {
  it('reads every key name in any case and with the usual short names', () => {
    const cases: Array<[unknown, BrowserKey]> = [
      ['enter', 'Enter'],
      ['Return', 'Enter'],
      ['esc', 'Escape'],
      ['ESCAPE', 'Escape'],
      ['tab', 'Tab'],
      ['shift tab', 'Shift+Tab'],
      ['Shift+Tab', 'Shift+Tab'],
      ['backtab', 'Shift+Tab'],
      ['up', 'ArrowUp'],
      ['down', 'ArrowDown'],
      ['left', 'ArrowLeft'],
      ['right', 'ArrowRight'],
      ['arrowup', 'ArrowUp'],
      ['Arrow Down', 'ArrowDown'],
      ['pgdn', 'PageDown'],
      ['page down', 'PageDown'],
      ['pagedown', 'PageDown'],
      ['pgup', 'PageUp'],
      ['page up', 'PageUp'],
      ['home', 'Home'],
      ['End', 'End'],
      ['backspace', 'Backspace'],
      ['space', 'Space'],
      [' ', 'Space'],
      [['Enter'], 'Enter'],
    ];
    for (const [value, key] of cases) expect(readKey(value), String(value)).toBe(key);
    for (const key of BROWSER_KEYS) expect(readKey(key)).toBe(key);
  });

  it('refuses other keys, chords and types', () => {
    for (const value of ['F5', 'ctrl+a', 'a', '', 13, ['Enter', 'Tab'], null]) {
      expect(readKey(value), String(value)).toBeNull();
    }
  });

  it('reads key, keys or press', () => {
    expect(readBrowserArgs('browser_press', { key: 'esc' })).toEqual({ tool: 'browser_press', key: 'Escape' });
    expect(readBrowserArgs('browser_press', { keys: 'Enter' })).toEqual({ tool: 'browser_press', key: 'Enter' });
    expect(readBrowserArgs('browser_press', { press: 'Tab' })).toEqual({ tool: 'browser_press', key: 'Tab' });
    expect(readBrowserArgs('browser_press', { key: 'F5' })).toBeNull();
  });
});

describe('browser args: snapshot, read, scroll', () => {
  it('clamps the offset to the tool range; absent is 0', () => {
    expect(readBrowserArgs('browser_snapshot', {})).toEqual({ tool: 'browser_snapshot', offset: 0, find: null });
    expect(readBrowserArgs('browser_snapshot', { offset: 40 })).toMatchObject({ offset: 40 });
    expect(readBrowserArgs('browser_snapshot', { start: '40' })).toMatchObject({ offset: 40 });
    expect(readBrowserArgs('browser_snapshot', { offset: 9999 })).toMatchObject({ offset: 3000 });
    expect(readBrowserArgs('browser_snapshot', { offset: -5 })).toMatchObject({ offset: 0 });
    expect(readBrowserArgs('browser_snapshot', { offset: 12.7 })).toMatchObject({ offset: 12 });
    expect(readBrowserArgs('browser_read', { offset: 400000 })).toMatchObject({ offset: 400000 });
    expect(readBrowserArgs('browser_read', { offset: '9999999' })).toMatchObject({ offset: 500000 });
    expect(readBrowserArgs('browser_read', { offset: 'ten' })).toBeNull();
    expect(readBrowserArgs('browser_read', { offset: '-1' })).toBeNull();
  });

  it('reads find, search or words: trimmed, cut at 100 characters, empty is none', () => {
    expect(readBrowserArgs('browser_snapshot', { find: '  sign in ' })).toMatchObject({ find: 'sign in' });
    expect(readBrowserArgs('browser_read', { search: 'price' })).toMatchObject({ find: 'price' });
    expect(readBrowserArgs('browser_read', { words: 2026 })).toMatchObject({ find: '2026' });
    expect(readBrowserArgs('browser_read', { find: '   ' })).toMatchObject({ find: null });
    const long = readBrowserArgs('browser_read', { find: 'x'.repeat(150) });
    expect(long).toMatchObject({ find: 'x'.repeat(100) });
    expect(readBrowserArgs('browser_read', { find: ['a'] })).toBeNull();
  });

  it('reads the direction in any case; bottom is down, top is up, absent is down', () => {
    expect(readBrowserArgs('browser_scroll', {})).toEqual({ tool: 'browser_scroll', direction: 'down' });
    expect(readBrowserArgs('browser_scroll', { direction: 'UP' })).toEqual({ tool: 'browser_scroll', direction: 'up' });
    expect(readBrowserArgs('browser_scroll', { dir: 'bottom' })).toMatchObject({ direction: 'down' });
    expect(readBrowserArgs('browser_scroll', { dir: 'top' })).toMatchObject({ direction: 'up' });
    expect(readBrowserArgs('browser_scroll', { direction: 'left' })).toBeNull();
  });

  it('takes back and screenshot with no input at all', () => {
    expect(readBrowserArgs('browser_back', undefined)).toEqual({ tool: 'browser_back' });
    expect(readBrowserArgs('browser_back', null)).toEqual({ tool: 'browser_back' });
    expect(readBrowserArgs('browser_screenshot', { extra: 1 })).toEqual({ tool: 'browser_screenshot' });
  });
});

describe('browser args: input and tool name', () => {
  it('reads an object or a JSON text of an object, and ignores unknown keys', () => {
    expect(readBrowserArgs('browser_click', '{"ref":"e5"}')).toEqual({ tool: 'browser_click', ref: 'e5' });
    expect(readBrowserArgs('browser_click', { ref: 'e5', reason: 'the button' })).toEqual({
      tool: 'browser_click',
      ref: 'e5',
    });
    for (const input of ['e5', '[1]', '"e5"', '{bad', '', 5, ['e5']]) {
      expect(readBrowserArgs('browser_click', input), String(input)).toBeNull();
    }
  });

  it('takes the bare name or the name with the server prefix, nothing else', () => {
    expect(browserToolName('browser_open')).toBe('browser_open');
    expect(browserToolName('mlx_browser__browser_open')).toBe('browser_open');
    expect(browserToolName('mlx_web__web_fetch')).toBeNull();
    expect(browserToolName('browser_eval')).toBeNull();
    expect(readBrowserArgs('browser_eval', {})).toBeNull();
    expect(BROWSER_TOOL_NAMES).toHaveLength(9);
  });
});

describe('browser args: canonical text and signature', () => {
  const calls: Array<[string, unknown, string]> = [
    ['browser_open', { url: 'localhost:5173' }, 'browser_open\0["http://localhost:5173/"]'],
    ['browser_click', { ref: '@E12' }, 'browser_click\0["e12"]'],
    ['browser_type', { ref: 3, text: 'usb c cable', press: 'enter' }, 'browser_type\0["e3","usb c cable","Enter"]'],
    ['browser_type', { ref: 'e3', text: 'x' }, 'browser_type\0["e3","x",null]'],
    ['browser_press', { key: 'esc' }, 'browser_press\0["Escape"]'],
    ['browser_snapshot', { find: 'buy' }, 'browser_snapshot\0[0,"buy"]'],
    ['browser_read', { offset: '12000' }, 'browser_read\0[12000,null]'],
    ['browser_scroll', {}, 'browser_scroll\0["down"]'],
    ['browser_back', {}, 'browser_back\0[]'],
    ['browser_screenshot', {}, 'browser_screenshot\0[]'],
  ];

  it('is the tool, a NUL and the values in the fixed field order', () => {
    for (const [tool, input, text] of calls) {
      const call = readBrowserArgs(tool, input);
      expect(call).not.toBeNull();
      expect(canonicalText(call!)).toBe(text);
    }
  });

  it('is the same for every spelling of one call, and differs between calls', () => {
    const a = sig(readBrowserArgs('browser_type', { ref: 'e3', text: 'hi', press: 'Enter' }));
    const b = sig(readBrowserArgs('browser_type', { element: '[E3]', value: 'hi', submit: true, note: 'x' }));
    const c = sig(readBrowserArgs('browser_type', { ref: 'e3', text: 'hi' }));
    expect(a).toBe(b);
    expect(a).not.toBe(c);
  });

  it('host signature equals server signature for a direct call and for use_tool with an object or a text', () => {
    for (const [tool, input] of calls) {
      // The server: `tools/call` with the bare name and the arguments object the agent sent.
      const server = sig(readBrowserArgs(tool, input));
      // The host, direct: the qualified name and `rawInput`.
      const direct = sig(readBrowserArgs(`mlx_browser__${tool}`, input));
      // The host, `use_tool`: `tool_input` as an object, or as the JSON text of it.
      const useTool = { tool_name: `mlx_browser__${tool}`, tool_input: input };
      const asObject = sig(readBrowserArgs(useTool.tool_name, useTool.tool_input));
      const asText = sig(readBrowserArgs(useTool.tool_name, JSON.stringify(useTool.tool_input)));
      expect(server).not.toBeNull();
      expect(direct).toBe(server);
      expect(asObject).toBe(server);
      expect(asText).toBe(server);
    }
  });

  it('reads a canonical call back exactly, and nothing looser', () => {
    for (const [tool, input] of calls) {
      const call = readBrowserArgs(tool, input)!;
      expect(exactBrowserCall(JSON.parse(JSON.stringify(call)))).toEqual(call);
    }
    expect(exactBrowserCall({ tool: 'browser_click', ref: 12 })).toBeNull();
    expect(exactBrowserCall({ tool: 'browser_click', ref: 'E12' })).toBeNull();
    expect(exactBrowserCall({ tool: 'browser_click', ref: 'e12', extra: 1 })).toBeNull();
    expect(exactBrowserCall({ tool: 'mlx_browser__browser_click', ref: 'e12' })).toBeNull();
    expect(exactBrowserCall({ tool: 'browser_type', ref: 'e3', text: 'x' })).toBeNull();
    expect(exactBrowserCall({ tool: 'browser_type', ref: 'e3', text: 'x', press: 'enter' })).toBeNull();
    expect(exactBrowserCall({ tool: 'browser_press', key: 'esc' })).toBeNull();
    expect(exactBrowserCall({ tool: 'browser_open', url: 'example.com' })).toBeNull();
    expect(exactBrowserCall({ tool: 'browser_snapshot', offset: '0', find: null })).toBeNull();
    expect(exactBrowserCall({ tool: 'browser_scroll' })).toBeNull();
    expect(exactBrowserCall(null)).toBeNull();
  });
});

describe('browser broker wire lines', () => {
  const key = 'a'.repeat(64);

  it('writes one booking line a host reads back as a canonical call, then a run or a drop line by its id', () => {
    const call = readBrowserArgs('browser_type', { ref: 'e3', text: 'usb c cable', press: 'Enter' })!;
    const id = 'b'.repeat(32);
    const line = reserveLine(key, id, 'call_7', call);
    expect(line.endsWith('\n')).toBe(true);
    expect(line.indexOf('\n')).toBe(line.length - 1);
    const reserve = JSON.parse(line) as Wire.BrokerReserve;
    expect(reserve).toEqual({ v: 1, key, reserve: id, toolCallId: 'call_7', request: call });
    expect(exactBrowserCall(reserve.request)).toEqual(call);
    expect(JSON.parse(askLine(key, id)) as Wire.BrokerAsk).toEqual({ v: 1, key, run: id });
    expect(JSON.parse(dropLine(key, id)) as Wire.BrokerDrop).toEqual({ v: 1, key, drop: id });
    expect(isBookingId(id)).toBe(true);
    expect(isBookingId('B'.repeat(32))).toBe(false);
    expect(isBookingId('b'.repeat(31))).toBe(false);
    expect(isToolCallId('call_7')).toBe(true);
    expect(isToolCallId('x'.repeat(TOOL_CALL_ID_MAX_CHARS))).toBe(true);
    expect(isToolCallId('x'.repeat(TOOL_CALL_ID_MAX_CHARS + 1))).toBe(false);
    expect(isToolCallId('')).toBe(false);
    expect(isToolCallId(7)).toBe(false);
  });

  it('reads a key only as 64 lowercase hex characters', () => {
    expect(isKeyText(key)).toBe(true);
    expect(isKeyText('A'.repeat(64))).toBe(false);
    expect(isKeyText('a'.repeat(63))).toBe(false);
    expect(isKeyText('g'.repeat(64))).toBe(false);
    expect(isKeyText(5)).toBe(false);
  });

  it('reads a reply line of text and an optional JPEG, exact keys only', () => {
    const text = 'BROWSER_SHOT\nx';
    expect(readReplyLine(replyLine({ text, image: null }))).toEqual({ text, image: null });
    const image = { mimeType: 'image/jpeg' as const, data: 'AAEC/w==' };
    expect(readReplyLine(replyLine({ text, image }))).toEqual({ text, image });
    for (const line of [
      '{"text":"x"}',
      '{"text":"x","image":null,"more":1}',
      '{"text":1,"image":null}',
      '{"text":"x","image":{"mimeType":"image/png","data":"AAAA"}}',
      '{"text":"x","image":{"mimeType":"image/jpeg","data":"AA=A"}}',
      '{"text":"x","image":{"mimeType":"image/jpeg","data":"AAA"}}',
      '{"text":"x","image":{"mimeType":"image/jpeg","data":""}}',
      '{"text":"x","image":{"mimeType":"image/jpeg","data":"AAAA","w":1}}',
      '[]',
      'not json',
    ]) {
      expect(readReplyLine(line), line).toBeNull();
    }
  });
});

describe('browser card answer body', () => {
  it('is exactly {browser: allow} or {browser: deny}', () => {
    expect(interactionInput({ browser: 'allow' })).toEqual({ browser: 'allow' });
    expect(interactionInput({ browser: 'deny' })).toEqual({ browser: 'deny' });
    expect(() => interactionInput({ browser: 'always' })).toThrow('Field "browser" must be "allow" or "deny".');
    expect(() => interactionInput({ browser: 'allow', note: 'x' })).toThrow();
    expect(() => interactionInput({ browser: true })).toThrow();
  });
});

describe('browser key lists', () => {
  it('are the same in args, the MAIN wire and the result text', () => {
    expectTypeOf<BrowserKey>().toEqualTypeOf<Main.BrowserKey>();
    expectTypeOf<BrowserKey>().toEqualTypeOf<PressKeyName>();
    expectTypeOf<Wire.BrowserKey>().toEqualTypeOf<BrowserKey>();
    expect([...BROWSER_KEYS]).toEqual([...Main.BROWSER_KEYS]);
    expect([...BROWSER_KEYS]).toEqual([...PRESS_KEY_NAMES]);
  });
});
