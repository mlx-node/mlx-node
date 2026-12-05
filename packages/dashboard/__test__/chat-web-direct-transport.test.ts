import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { directFetch } from '../src/chat/web/adapters/direct.js';
import { type DirectAddress, type DirectLookup, publicAddress } from '../src/chat/web/direct-transport.js';
import { type AdapterContext, httpDirectText, MAX_RESPONSE_BYTES } from '../src/chat/web/http.js';
import { parseWebResultText } from '../src/chat/web/result-text.js';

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
const look: DirectLookup = () => Promise.resolve([{ address: '93.184.216.34', family: 4 }]);

afterEach(async () => {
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
