import { EventEmitter } from 'node:events';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import https, { createServer as createSecureServer, type RequestOptions } from 'node:https';
import { syncBuiltinESMExports } from 'node:module';
import type { AddressInfo } from 'node:net';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { directFetch } from '../src/chat/web/adapters/direct.js';
import {
  type DirectAddress,
  type DirectLookup,
  type DirectRequestOptions,
  publicAddress,
} from '../src/chat/web/direct-transport.js';
import { type AdapterContext, httpDirectText, MAX_RESPONSE_BYTES } from '../src/chat/web/http.js';
import { parseWebResultText } from '../src/chat/web/result-text.js';
import { testCertificate } from './helpers/test-certificate.js';

const SECRET = 'key-that-must-not-be-returned';
const BLOCKED_ADDRESSES: DirectAddress[][] = [
  [{ address: '127.0.0.1', family: 4 }],
  [{ address: '10.0.0.1', family: 4 }],
  [{ address: '169.254.169.254', family: 4 }],
  [
    { address: '93.184.216.34', family: 4 },
    { address: '192.168.1.1', family: 4 },
  ],
  [{ address: '::ffff:127.0.0.1', family: 6 }],
  [{ address: '::ffff:7f00:1', family: 6 }],
  [{ address: 'fd00::1', family: 6 }],
  [{ address: 'fe80::1', family: 6 }],
  [{ address: 'ff02::1', family: 6 }],
  [{ address: '::', family: 6 }],
  [{ address: '2001:db8::1', family: 6 }],
  [{ address: '64:ff9b:1::7f00:1', family: 6 }],
];
const servers: Server[] = [];
const realHttps = https.request;
const look: DirectLookup = () => Promise.resolve([{ address: '93.184.216.34', family: 4 }]);

afterEach(async () => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  syncBuiltinESMExports();
  await Promise.all(
    servers.splice(0).map(
      (server) =>
        new Promise<void>((resolve) => {
          server.closeAllConnections();
          server.close(() => resolve());
        }),
    ),
  );
});

async function listen(handler: (request: IncomingMessage, response: ServerResponse) => void): Promise<number> {
  const server = createServer(handler);
  servers.push(server);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  return (server.address() as AddressInfo).port;
}

function url(port: number, path = '/'): URL {
  return new URL(`http://example.test:${port}${path}`);
}

async function fetchLoopback(port: number, path = '/', timeoutMs = 1000) {
  return httpDirectText({ url: url(port, path), timeoutMs, lookup: look, dialAddress: '127.0.0.1' });
}

describe('direct DNS and address validation', () => {
  it('rejects every private or special DNS answer, including a mixed answer, before a socket', async () => {
    for (const addresses of BLOCKED_ADDRESSES) {
      let called = 0;
      const resolver: DirectLookup = () => Promise.resolve(addresses);
      const result = await httpDirectText({
        url: new URL('http://example.test:12345/'),
        timeoutMs: 100,
        lookup: (host, options) => {
          called += 1;
          expect(host).toBe('example.test');
          expect(options).toEqual({ all: true, verbatim: true });
          return resolver(host, options);
        },
      });
      expect([addresses, result]).toEqual([addresses, { kind: 'failed', code: 'blocked' }]);
      expect(called).toBe(1);
    }
  });

  it('does not connect when production DNS rejects a loopback target', async () => {
    let hits = 0;
    const port = await listen((_request, response) => {
      hits += 1;
      response.end('private');
    });
    const result = await httpDirectText({ url: new URL(`http://127.0.0.1:${port}/`), timeoutMs: 500 });
    expect(result).toEqual({ kind: 'failed', code: 'blocked' });
    expect(hits).toBe(0);
  });

  it('blocks a peer outside the validated DNS set', async () => {
    let hits = 0;
    const port = await listen((_request, response) => {
      hits += 1;
      response.end('wrong peer');
    });
    const result = await httpDirectText({
      url: url(port),
      timeoutMs: 100,
      lookup: look,
      dialAddress: '93.184.216.35',
    });
    expect(result).toEqual({ kind: 'failed', code: 'blocked' });
    expect(hits).toBe(0);
  });

  it('recognizes global IPv4 and IPv6 and rejects embedded private IPv4 forms', () => {
    for (const address of ['8.8.8.8', '100.63.255.255', '2001:4860:4860::8888', '2606:4700:4700::1111']) {
      expect([address, publicAddress(address)]).toEqual([address, true]);
    }
    for (const address of [
      '::1',
      '::',
      '::ffff:10.0.0.1',
      '64:ff9b::127.0.0.1',
      '64:ff9b:1::127.0.0.1',
      '2002:7f00:1::',
      'fc00::1',
      'fec0::1',
      '2001:10::1',
      '100::1',
    ]) {
      expect([address, publicAddress(address)]).toEqual([address, false]);
    }
  });

  it('maps DNS failure, empty answers, invalid addresses and DNS timeout without throwing', async () => {
    const target = new URL('https://example.test/');
    await expect(
      httpDirectText({ url: target, timeoutMs: 30, lookup: () => Promise.reject(new Error(SECRET)) }),
    ).resolves.toEqual({ kind: 'failed', code: 'offline' });
    await expect(httpDirectText({ url: target, timeoutMs: 30, lookup: () => Promise.resolve([]) })).resolves.toEqual({
      kind: 'failed',
      code: 'blocked',
    });
    await expect(
      httpDirectText({
        url: target,
        timeoutMs: 30,
        lookup: () => Promise.resolve([{ address: SECRET, family: 4 }]),
      }),
    ).resolves.toEqual({ kind: 'failed', code: 'blocked' });
    await expect(
      httpDirectText({
        url: target,
        timeoutMs: 25,
        lookup: () => new Promise(() => {}),
      }),
    ).resolves.toEqual({ kind: 'failed', code: 'timeout' });
  });
});

describe('behind a proxy program that answers every name with its own address', () => {
  const PROXY: DirectAddress = { address: '198.18.1.116', family: 4 };
  const byProxy: DirectLookup = () => Promise.resolve([PROXY]);

  /** Catches each https request before a socket is made. */
  function catchHttps(answer: (options: RequestOptions) => ReturnType<typeof https.request>): RequestOptions[] {
    const asked: RequestOptions[] = [];
    vi.spyOn(https, 'request').mockImplementation(((options: RequestOptions) => {
      asked.push(options);
      return answer(options);
    }) as typeof https.request);
    syncBuiltinESMExports();
    return asked;
  }

  /** A TLS server with a certificate for `host`. The requests go to it, and trust that certificate when `trusted`. */
  async function secureSite(host: string, trusted: boolean) {
    const { key, cert } = testCertificate(host);
    const served: Array<string | undefined> = [];
    let calls = 0;
    const server = createSecureServer({ key, cert }, (request, response) => {
      served.push(request.url);
      response.writeHead(200, { 'Content-Type': 'text/html' });
      response.end('<h1>Hello</h1>');
    });
    server.on('connection', () => (calls += 1));
    servers.push(server);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const { port } = server.address() as AddressInfo;
    const asked = catchHttps((options) => realHttps({ ...options, port, ...(trusted ? { ca: cert } : {}) }));
    return { served, asked, calls: () => calls };
  }

  const read = (address: string, lookup: DirectLookup = byProxy) =>
    httpDirectText({ url: new URL(address), timeoutMs: 2_000, lookup, dialAddress: '127.0.0.1' });

  /** The addresses that a request may dial; it ends before it dials one. */
  async function dialed(addresses: DirectAddress[]): Promise<unknown> {
    let given: unknown = null;
    catchHttps(({ lookup }) => {
      lookup!('example.test', { all: true }, (_error, found) => {
        given = found;
      });
      const request = new EventEmitter();
      return Object.assign(request, { end: () => request.emit('error', new Error('end')), destroy: () => {} }) as never;
    });
    await httpDirectText({
      url: new URL('https://example.test/'),
      timeoutMs: 500,
      lookup: () => Promise.resolve(addresses),
    });
    return given;
  }

  it('reads a name over https', async () => {
    const { served, asked } = await secureSite('example.test', true);
    expect(await read('https://example.test/page?q=1')).toMatchObject({ status: 200, text: '<h1>Hello</h1>' });
    expect(served).toEqual(['/page?q=1']);
    expect(asked).toMatchObject([{ protocol: 'https:', servername: 'example.test' }]);
  });

  it('asks for a page of http over https, and refuses one with a port of its own', async () => {
    const { served, asked } = await secureSite('example.test', true);
    expect(await read('http://example.test/page')).toMatchObject({ status: 200, text: '<h1>Hello</h1>' });
    expect(asked).toMatchObject([{ protocol: 'https:', port: undefined }]);
    expect(await read('http://example.test:8080/page')).toEqual({ kind: 'failed', code: 'blocked' });
    expect(served).toEqual(['/page']);
  });

  it('sends nothing to a server whose certificate is not one of the name', async () => {
    // Of another name, though trusted; of the name, but signed by nobody; and the check switched off for the process.
    const other = await secureSite('router.test', true);
    expect(await read('https://example.test/')).toEqual({ kind: 'failed', code: 'offline' });
    const own = await secureSite('example.test', false);
    expect(await read('https://example.test/')).toEqual({ kind: 'failed', code: 'offline' });
    vi.stubEnv('NODE_TLS_REJECT_UNAUTHORIZED', '0');
    expect(await read('http://example.test/')).toEqual({ kind: 'failed', code: 'offline' });
    expect([other.calls(), own.calls()]).toEqual([1, 2]);
    expect([...other.served, ...own.served]).toEqual([]);
  });

  it('refuses the address itself in an address', async () => {
    const asked = catchHttps(() => {
      throw new Error('asked');
    });
    for (const host of ['198.18.0.1', '198.19.255.255']) {
      for (const scheme of ['http', 'https']) {
        const lookup: DirectLookup = (name) => Promise.resolve([{ address: name, family: 4 }]);
        expect([host, await read(`${scheme}://${host}/`, lookup)]).toEqual([host, { kind: 'failed', code: 'blocked' }]);
      }
      expect(publicAddress(host)).toBe(false);
    }
    expect(asked).toEqual([]);
  });

  it('goes to the address of the proxy only, whatever stands beside it', async () => {
    const inner: DirectAddress = { address: '192.168.1.1', family: 4 };
    const outer: DirectAddress = { address: '93.184.216.34', family: 4 };
    const other: DirectAddress = { address: '198.19.0.4', family: 4 };
    expect(await dialed([inner, PROXY, outer, { address: 'fc00::1', family: 6 }, other])).toEqual([PROXY, other]);
  });

  it('takes no other private address for one of a proxy', async () => {
    const asked = catchHttps(() => {
      throw new Error('asked');
    });
    const near = ['198.17.255.255', '198.20.0.0'];
    const addresses = [
      ...BLOCKED_ADDRESSES,
      ...['198.51.100.7', '100.64.0.1', '172.16.0.1', '192.0.0.8', '203.0.113.9'].map((address) => [
        { address, family: 4 },
      ]),
      [{ address: '::ffff:198.18.0.1', family: 6 }],
    ];
    for (const answer of addresses) {
      expect([answer, await read('https://example.test/', () => Promise.resolve(answer))]).toEqual([
        answer,
        { kind: 'failed', code: 'blocked' },
      ]);
    }
    expect(asked).toEqual([]);
    for (const address of near) expect([address, publicAddress(address)]).toEqual([address, true]);
  });
});

describe('direct node request', () => {
  it('pins the socket while retaining the original Host, allows its port, and never sends credentials', async () => {
    let seen: IncomingMessage | undefined;
    const port = await listen((request, response) => {
      seen = request;
      response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      response.end('<h1>Hello</h1>');
    });
    await expect(fetchLoopback(port, '/page?q=one')).resolves.toEqual({
      kind: 'response',
      status: 200,
      text: '<h1>Hello</h1>',
      contentType: 'text/html; charset=utf-8',
    });
    expect(seen?.url).toBe('/page?q=one');
    expect(seen?.headers.host).toBe(`example.test:${port}`);
    expect(seen?.headers['accept-encoding']).toBe('identity');
    expect(seen?.headers.authorization).toBeUndefined();
    expect(seen?.headers.cookie).toBeUndefined();
  });

  it('preserves readable content types, decodes common charsets, and refuses redirects', async () => {
    let hits = 0;
    const port = await listen((request, response) => {
      hits += 1;
      if (request.url === '/redirect') {
        response.writeHead(302, { Location: '/private', 'Content-Type': 'text/html' });
        response.end(SECRET);
      } else if (request.url === '/latin') {
        response.writeHead(200, { 'Content-Type': 'text/plain; charset=windows-1252' });
        response.end(Buffer.from([0x48, 0x65, 0x6c, 0x6c, 0x6f, 0x20, 0x80]));
      } else if (request.url === '/missing-type') {
        response.writeHead(200, { 'Content-Type': '' });
        response.end('text');
      } else {
        response.writeHead(200, { 'Content-Type': 'application/markdown' });
        response.end('# Markdown');
      }
    });
    expect(await fetchLoopback(port, '/latin')).toMatchObject({ text: 'Hello €' });
    expect(await fetchLoopback(port, '/markdown')).toMatchObject({
      contentType: 'application/markdown',
      text: '# Markdown',
    });
    expect(await fetchLoopback(port, '/redirect')).toEqual({
      kind: 'response',
      status: 302,
      text: '',
      contentType: 'text/html',
    });
    expect(await fetchLoopback(port, '/missing-type')).toEqual({
      kind: 'response',
      status: 200,
      text: '',
      contentType: '',
    });
    expect(hits).toBe(4);
  });

  it('passes an unsupported MIME to the adapter as a typed, bodyless response', async () => {
    const port = await listen((_request, response) => {
      response.writeHead(200, { 'Content-Type': 'application/pdf' });
      response.end(`%PDF ${SECRET}`);
    });
    const reply = await fetchLoopback(port);
    expect(reply).toEqual({ kind: 'response', status: 200, text: '', contentType: 'application/pdf' });
    const ctx: AdapterContext = {
      baseUrl: '',
      key: '',
      keys: [],
      fetch: () => Promise.reject(new Error('unused')),
      now: () => 0,
      directRequest: () => Promise.resolve(reply),
    };
    expect(parseWebResultText(await directFetch(`http://example.test:${port}/`, ctx))).toMatchObject({
      kind: 'error',
      code: 'no-content',
      provider: 'direct',
    });
  });

  it('caps streamed bodies, rejects a declared oversized body, and hides error bodies', async () => {
    const port = await listen((request, response) => {
      if (request.url === '/declared') {
        response.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': MAX_RESPONSE_BYTES + 1 });
        response.end();
        return;
      }
      if (request.url === '/stream') {
        response.writeHead(200, { 'Content-Type': 'text/plain' });
        response.write(Buffer.alloc(MAX_RESPONSE_BYTES, 0x61));
        setTimeout(() => response.end(Buffer.alloc(100, 0x62)), 10);
        return;
      }
      response.writeHead(500, { 'Content-Type': 'text/plain' });
      response.end(SECRET);
    });
    expect(await fetchLoopback(port, '/declared')).toEqual({ kind: 'failed', code: 'provider-error' });
    expect(await fetchLoopback(port, '/stream')).toEqual({ kind: 'failed', code: 'provider-error' });
    expect(await fetchLoopback(port, '/error')).toEqual({
      kind: 'response',
      status: 500,
      text: '',
      contentType: 'text/plain',
    });
  });

  it('gives the first part of a body over the limit when it is asked to', async () => {
    let closed = 0;
    const port = await listen((request, response) => {
      response.on('close', () => (closed += 1));
      const size = request.url === '/exact' ? MAX_RESPONSE_BYTES : MAX_RESPONSE_BYTES + 1_000;
      response.writeHead(200, {
        'Content-Type': 'text/plain',
        ...(request.url === '/stream' ? {} : { 'Content-Length': size }),
      });
      response.write(Buffer.alloc(size, 0x61));
      if (request.url !== '/stream') response.end();
    });
    const read = (path: string, transport: Partial<DirectRequestOptions & { fetch: typeof fetch }> = {}) =>
      httpDirectText({
        url: url(port, path),
        timeoutMs: 5_000,
        lookup: look,
        dialAddress: '127.0.0.1',
        cut: true,
        ...transport,
      });
    const viaFetch = { fetch: ((target: URL) => fetch(`http://127.0.0.1:${port}${target.pathname}`)) as typeof fetch };
    for (const transport of [{}, viaFetch]) {
      for (const path of ['/declared', '/stream']) {
        const reply = await read(path, transport);
        expect([path, reply]).toMatchObject([path, { kind: 'response', status: 200, isCut: true }]);
        expect(reply).toMatchObject({ text: expect.objectContaining({ length: MAX_RESPONSE_BYTES }) });
      }
      const whole = await read('/exact', transport);
      expect(whole).toMatchObject({ text: expect.objectContaining({ length: MAX_RESPONSE_BYTES }) });
      expect(whole).not.toHaveProperty('isCut');
    }
    // The rest is not loaded.
    await expect.poll(() => closed).toBe(6);
  });

  it('applies the deadline while waiting for the body and maps a dropped socket to offline', async () => {
    const port = await listen((request, response) => {
      if (request.url === '/drop') {
        request.socket.destroy();
        return;
      }
      response.writeHead(200, { 'Content-Type': 'text/plain' });
      response.write('partial');
    });
    expect(await fetchLoopback(port, '/slow', 30)).toEqual({ kind: 'failed', code: 'timeout' });
    expect(await fetchLoopback(port, '/drop')).toEqual({ kind: 'failed', code: 'offline' });
  });
});

describe('what a caller may ask for beside the text', () => {
  const ask = (port: number, path: string, more: Partial<DirectRequestOptions> = {}) =>
    httpDirectText({ url: url(port, path), timeoutMs: 1000, lookup: look, dialAddress: '127.0.0.1', ...more });

  it('names the target of a redirect and never opens it', async () => {
    const paths: Array<string | undefined> = [];
    const port = await listen((request, response) => {
      paths.push(request.url);
      response.writeHead(301, { Location: 'https://other.example/next', 'Retry-After': '120' });
      response.end(SECRET);
    });
    expect(await ask(port, '/old', { wantHeaders: true })).toEqual({
      kind: 'response',
      status: 301,
      text: '',
      contentType: '',
      headers: {
        location: 'https://other.example/next',
        etag: null,
        lastModified: null,
        retryAfter: '120',
        contentEncoding: null,
      },
    });
    expect(paths).toEqual(['/old']);
  });

  it('sends the validators of the last read, and reads more types under another Accept', async () => {
    const seen: IncomingMessage[] = [];
    const port = await listen((request, response) => {
      seen.push(request);
      if (request.headers['if-none-match'] === '"a1"') {
        response.writeHead(304);
        response.end();
        return;
      }
      response.writeHead(200, { 'Content-Type': 'application/rss+xml', ETag: '"a1"' });
      response.end('<rss/>');
    });
    const types = new Set(['application/rss+xml']);
    const first = await ask(port, '/feed', { types, accept: 'application/rss+xml', wantHeaders: true });
    expect(first).toMatchObject({ status: 200, text: '<rss/>', headers: { etag: '"a1"' } });
    const validators = { etag: '"a1"', lastModified: 'Tue, 22 Dec 2026 08:00:00 GMT' };
    expect(await ask(port, '/feed', { types, validators })).toMatchObject({ status: 304, text: '' });
    expect(seen[0]?.headers).toMatchObject({ accept: 'application/rss+xml' });
    expect(seen[1]?.headers['if-modified-since']).toBe(validators.lastModified);
    expect(await ask(port, '/feed')).toMatchObject({ status: 200, text: '' });
  });

  it('reads the charset the document names, only when asked', async () => {
    const pages: Record<string, [string, Buffer]> = {
      '/meta': ['text/html', Buffer.concat([Buffer.from('<meta charset="shift_jis"><p>'), Buffer.from([0x93, 0xfa])])],
      '/xml': [
        'application/xml',
        Buffer.concat([Buffer.from('<?xml version="1.0" encoding="ISO-8859-1"?><a>'), Buffer.from([0xe9])]),
      ],
      '/header': [
        'text/html; charset=windows-1251',
        Buffer.concat([Buffer.from('<meta charset=utf-8>'), Buffer.from([0xc4])]),
      ],
      '/lies': ['text/html', Buffer.from('<meta charset="utf-16"><p>äö')],
      '/unknown': ['text/html', Buffer.from('<meta charset="no-such-set"><p>äö')],
    };
    const port = await listen((request, response) => {
      const [type, body] = pages[request.url ?? '']!;
      response.writeHead(200, { 'Content-Type': type });
      response.end(body);
    });
    const more = { sniffCharset: true, types: new Set(['application/xml']) };
    const text = async (path: string, options?: Partial<DirectRequestOptions>): Promise<string> => {
      const reply = await ask(port, path, options);
      return reply.kind === 'response' ? reply.text : reply.code;
    };
    expect(await text('/meta', more)).toContain('日');
    expect(await text('/xml', more)).toContain('é');
    expect(await text('/header', more)).toContain('Д');
    expect(await text('/lies', more)).toContain('äö');
    expect(await text('/unknown', more)).toContain('äö');
    expect(await text('/meta')).not.toContain('日');
  });

  it('ends at once when its signal aborts, before and during the read', async () => {
    let hits = 0;
    const port = await listen((_request, response) => {
      hits += 1;
      response.writeHead(200, { 'Content-Type': 'text/html' });
      response.write('<p>part');
    });
    const during = new AbortController();
    const reading = ask(port, '/', { signal: during.signal, timeoutMs: 20_000 });
    await expect.poll(() => hits).toBe(1);
    during.abort();
    expect(await reading).toEqual({ kind: 'failed', code: 'offline' });
    expect(await ask(port, '/', { signal: AbortSignal.abort() })).toEqual({ kind: 'failed', code: 'offline' });
    expect(hits).toBe(1);
  });
});
