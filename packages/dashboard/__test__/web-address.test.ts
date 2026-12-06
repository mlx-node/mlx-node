/**
 * Peek's address readers (`ui/src/lib/web-address.ts`): the address field's Enter, terminal escapes, the servers a
 * command printed, and a host on this machine. The desktop tests check that MAIN's copy of `isLoopbackHost` agrees.
 */

import { describe, expect, it } from 'vite-plus/test';

import {
  findLocalServers,
  hostLabel,
  isLoopbackHost,
  originOf,
  parseAddress,
  stripAnsi,
  tabKindOf,
} from '../ui/src/lib/web-address.js';
import {
  clampPaneWidth,
  defaultPaneWidth,
  fitPaneWidth,
  isPaneWidth,
  MAIN_MIN_PX,
  PANE_MIN_PX,
  paneLimits,
} from '../ui/src/lib/web-pane-size.js';

const ESC = '\u001b';

/** Vite 7's banner as it prints it to a terminal: green name, bold port, cyan address, dim Network line. */
const VITE_BANNER = [
  '',
  `  ${ESC}[32m${ESC}[1mVITE${ESC}[22m v7.1.3${ESC}[39m  ${ESC}[2mready in ${ESC}[0m${ESC}[1m312${ESC}[22m${ESC}[2m${ESC}[0m ms${ESC}[22m`,
  '',
  `  ${ESC}[32m➜${ESC}[39m  ${ESC}[1mLocal${ESC}[22m:   ${ESC}[36mhttp://localhost:${ESC}[1m5173${ESC}[22m/${ESC}[39m`,
  `  ${ESC}[2m${ESC}[32m➜${ESC}[39m  ${ESC}[1mNetwork${ESC}[22m${ESC}[2m: use ${ESC}[22m${ESC}[1m--host${ESC}[22m${ESC}[2m to expose${ESC}[22m`,
  '',
].join('\n');

describe('isLoopbackHost', () => {
  it('knows localhost, its subdomains, 127/8 and [::1]', () => {
    for (const host of ['localhost', 'Localhost', 'localhost.', 'app.localhost', '127.0.0.1', '127.9.8.7', '[::1]']) {
      expect(isLoopbackHost(host), host).toBe(true);
    }
  });

  // Mutation: dropping the octet check lets `127.evil.com` and `127.0.0.1.nip.io` through.
  it('refuses look-alikes and other local addresses', () => {
    for (const host of [
      '0.0.0.0',
      '192.168.0.2',
      '127.evil.com',
      '127.0.0.1.nip.io',
      '127.0.0.256',
      'localhost.evil.com',
      '.localhost',
      '[::ffff:7f00:1]',
      '',
    ]) {
      expect(isLoopbackHost(host), host).toBe(false);
    }
  });
});

describe('tabKindOf', () => {
  it('reads a server on this machine as local in http and https, any other https page as web', () => {
    expect(tabKindOf('http://localhost:5173/')).toBe('local');
    expect(tabKindOf('https://localhost/')).toBe('local');
    expect(tabKindOf('https://github.com/')).toBe('web');
    for (const url of ['http://github.com/', 'mailto:a@b.co', 'ws://localhost:5173/', 'file:///x', 'nonsense']) {
      expect(tabKindOf(url), url).toBeNull();
    }
  });

  it('names a host by host:port and an origin by scheme, host and port', () => {
    expect(hostLabel('http://localhost:5173/app')).toBe('localhost:5173');
    expect(hostLabel('nonsense')).toBe('nonsense');
    expect(originOf('http://localhost:5173/a?b')).toBe('http://localhost:5173');
    expect(originOf('nonsense')).toBeNull();
  });
});

describe('parseAddress', () => {
  it('opens a host on this machine over http when no scheme is typed', () => {
    expect(parseAddress('localhost:5173')).toEqual({ kind: 'local', url: 'http://localhost:5173/' });
    expect(parseAddress('  127.0.0.1:8080/app  ')).toEqual({ kind: 'local', url: 'http://127.0.0.1:8080/app' });
    expect(parseAddress('[::1]:3000')).toEqual({ kind: 'local', url: 'http://[::1]:3000/' });
    expect(parseAddress('app.localhost')).toEqual({ kind: 'local', url: 'http://app.localhost/' });
  });

  it('opens any other host over https when no scheme is typed', () => {
    expect(parseAddress('github.com/nodejs/node')).toEqual({ kind: 'web', url: 'https://github.com/nodejs/node' });
    expect(parseAddress('example.com:8443')).toEqual({ kind: 'web', url: 'https://example.com:8443/' });
  });

  it('keeps a typed scheme: https and this machine open here, other http goes to the browser', () => {
    expect(parseAddress('https://localhost:5173')).toEqual({ kind: 'local', url: 'https://localhost:5173/' });
    expect(parseAddress('HTTP://LOCALHOST:5173')).toEqual({ kind: 'local', url: 'http://localhost:5173/' });
    expect(parseAddress('https://github.com')).toEqual({ kind: 'web', url: 'https://github.com/' });
    expect(parseAddress('http://example.com/a')).toEqual({ kind: 'browser', url: 'http://example.com/a' });
    expect(parseAddress('http://0.0.0.0:5173')).toEqual({ kind: 'browser', url: 'http://0.0.0.0:5173/' });
  });

  // Mutation: reading any `word:` as a host and port opens `javascript:alert(1)` as https://javascript:alert(1).
  it('refuses other schemes, spaces and text that is no address', () => {
    for (const text of [
      '',
      '   ',
      'mailto:a@b.co',
      'javascript:alert(1)',
      'about:blank',
      'file:///etc/passwd',
      'ftp://example.com/',
      'ws://localhost:5173/',
      'preview://x/',
      'app://mlx/',
      'two words',
      'localhost:5173 x',
      'localhost:abc',
      'https://',
    ]) {
      expect(parseAddress(text), text).toEqual({ kind: 'invalid' });
    }
  });
});

describe('stripAnsi', () => {
  it('drops colors, bolds and resets', () => {
    expect(stripAnsi(`${ESC}[36mhttp://localhost:${ESC}[1m5173${ESC}[22m/${ESC}[39m`)).toBe('http://localhost:5173/');
    expect(stripAnsi(`${ESC}[38;5;208mx${ESC}[0m`)).toBe('x');
  });

  it('drops hyperlinks and titles, ended by BEL or ESC \\', () => {
    expect(stripAnsi(`${ESC}]8;;http://a/${ESC}\\link${ESC}]8;;${ESC}\\`)).toBe('link');
    expect(stripAnsi(`${ESC}]0;title\u0007after`)).toBe('after');
  });

  it('drops the 8-bit introducer, charset picks and lone escapes', () => {
    expect(stripAnsi('\u009b31mred\u009b0m')).toBe('red');
    expect(stripAnsi(`${ESC}(Bplain`)).toBe('plain');
    expect(stripAnsi(`a${ESC}7b${ESC}8c`)).toBe('abc');
  });

  it('keeps text with no escape as it is, and survives an escape cut at the end', () => {
    const text = 'no escapes here';
    expect(stripAnsi(text)).toBe(text);
    expect(stripAnsi(`ok${ESC}[`)).toBe('ok');
    expect(stripAnsi(`ok${ESC}`)).toBe('ok');
  });
});

describe('findLocalServers', () => {
  it("finds the server in Vite's colored banner", () => {
    expect(findLocalServers(VITE_BANNER)).toEqual([{ url: 'http://localhost:5173/', label: 'localhost:5173' }]);
  });

  it('keeps one per origin, in the order printed, at most two', () => {
    const output = [
      'Local: http://localhost:3000/',
      'again http://localhost:3000/docs',
      'api at http://127.0.0.1:8080/api.',
      'third http://[::1]:9000/',
    ].join('\n');
    expect(findLocalServers(output)).toEqual([
      { url: 'http://localhost:3000/', label: 'localhost:3000' },
      { url: 'http://127.0.0.1:8080/api', label: '127.0.0.1:8080' },
    ]);
    expect(findLocalServers(output, 3).at(-1)).toEqual({ url: 'http://[::1]:9000/', label: '[::1]:9000' });
  });

  it('ends an address at whitespace, quotes, brackets and closing punctuation', () => {
    expect(findLocalServers('"http://localhost:1/a"')[0]?.url).toBe('http://localhost:1/a');
    expect(findLocalServers('(see http://localhost:2/b).')[0]?.url).toBe('http://localhost:2/b');
    expect(findLocalServers('<http://localhost:3/c>')[0]?.url).toBe('http://localhost:3/c');
    expect(findLocalServers('at http://localhost:4/d, then')[0]?.url).toBe('http://localhost:4/d');
    expect(findLocalServers("'http://localhost:5'")[0]?.url).toBe('http://localhost:5/');
  });

  it('skips servers off this machine and other schemes', () => {
    const output =
      'Network: http://192.168.1.5:5173/\nhttp://0.0.0.0:5173/\nws://localhost:24678/\nhttps://github.com/';
    expect(findLocalServers(output)).toEqual([]);
  });

  it('finds an https server too, and nothing in empty output', () => {
    expect(findLocalServers('ready on https://localhost:8443')).toEqual([
      { url: 'https://localhost:8443/', label: 'localhost:8443' },
    ]);
    expect(findLocalServers('')).toEqual([]);
  });
});

describe('pane width', () => {
  it('opens at 46% of the room, within the limits', () => {
    expect(defaultPaneWidth(1200)).toBe(552);
    expect(paneLimits(1200)).toEqual({ min: PANE_MIN_PX, max: 1200 - MAIN_MIN_PX });
  });

  // Mutation: letting the main column's minimum win gives the pane less than its own minimum.
  it('keeps the pane at its minimum when both columns cannot have theirs', () => {
    expect(paneLimits(600)).toEqual({ min: PANE_MIN_PX, max: PANE_MIN_PX });
    expect(defaultPaneWidth(600)).toBe(PANE_MIN_PX);
    expect(fitPaneWidth(900, 600)).toBe(PANE_MIN_PX);
  });

  it('fits a chosen width to the room, and reads only a sane stored width', () => {
    expect(fitPaneWidth(700, 1600)).toBe(700);
    expect(fitPaneWidth(2000, 1600)).toBe(1600 - MAIN_MIN_PX);
    expect(fitPaneWidth(null, 1000)).toBe(460);
    expect(clampPaneWidth(100, { min: 320, max: 900 })).toBe(320);
    expect(isPaneWidth(480)).toBe(true);
    for (const value of [Number.NaN, 100, Number.POSITIVE_INFINITY, '480', null]) {
      expect(isPaneWidth(value), String(value)).toBe(false);
    }
  });
});
