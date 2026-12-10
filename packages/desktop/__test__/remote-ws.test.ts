import { createHash, generateKeyPairSync, randomBytes, sign } from 'node:crypto';
import http from 'node:http';
import https from 'node:https';
import net from 'node:net';
import { PassThrough } from 'node:stream';
import tls from 'node:tls';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { createRpcClient } from '../../dashboard/src/rpc/client.js';
import { serveRuntimeOverPort, type RpcRuntime } from '../../dashboard/src/rpc/host.js';
import {
  RemoteWebSocket,
  acceptWebSocketUpgrade,
  connectWebSocket,
  createWsRpcPort,
  rejectHttpUpgrade,
  type WsOptions,
} from '../src/remote/ws.js';

const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';
const NO_KEEPALIVE: WsOptions = { pingIntervalMs: 0, pongTimeoutMs: 0 };

const cleanups: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  vi.useRealTimers();
  while (cleanups.length > 0) {
    const fn = cleanups.pop();
    try {
      await fn?.();
    } catch {
      // Already closed by test body.
    }
  }
});

// ---------------------------------------------------------------------------
// Minimal pure-Node Ed25519 self-signed X.509 v3 cert generator (no openssl CLI)
// ---------------------------------------------------------------------------

function derLen(len: number): Buffer {
  if (len < 128) return Buffer.from([len]);
  const bytes: number[] = [];
  let n = len;
  while (n > 0) {
    bytes.unshift(n & 0xff);
    n >>= 8;
  }
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}

function derTag(tag: number, content: Buffer): Buffer {
  return Buffer.concat([Buffer.from([tag]), derLen(content.length), content]);
}

function derSeq(...items: Buffer[]): Buffer {
  return derTag(0x30, Buffer.concat(items));
}

function derSet(...items: Buffer[]): Buffer {
  return derTag(0x31, Buffer.concat(items));
}

function derOid(oid: string): Buffer {
  const parts = oid.split('.').map(Number);
  const out = [parts[0]! * 40 + parts[1]!];
  for (let i = 2; i < parts.length; i += 1) {
    let v = parts[i]!;
    const enc = [v & 0x7f];
    while ((v >>= 7) > 0) enc.unshift(0x80 | (v & 0x7f));
    out.push(...enc);
  }
  return derTag(0x06, Buffer.from(out));
}

/** Minimal DER: a random serial can start with 0x00, and OpenSSL refuses a leading zero it does not need. */
function derInt(buf: Buffer): Buffer {
  let start = 0;
  while (start < buf.length - 1 && buf[start] === 0) start += 1;
  const trimmed = buf.subarray(start);
  const positive = (trimmed[0]! & 0x80) !== 0 ? Buffer.concat([Buffer.from([0]), trimmed]) : trimmed;
  return derTag(0x02, positive);
}

function derBitString(buf: Buffer): Buffer {
  return derTag(0x03, Buffer.concat([Buffer.from([0]), buf]));
}

function derUtcTime(date: Date): Buffer {
  const pad = (n: number): string => String(n).padStart(2, '0');
  const str =
    pad(date.getUTCFullYear() % 100) +
    pad(date.getUTCMonth() + 1) +
    pad(date.getUTCDate()) +
    pad(date.getUTCHours()) +
    pad(date.getUTCMinutes()) +
    pad(date.getUTCSeconds()) +
    'Z';
  return derTag(0x17, Buffer.from(str, 'ascii'));
}

function createSelfSignedCert(): { cert: string; key: string } {
  const { publicKey, privateKey } = generateKeyPairSync('ed25519');
  const spki = publicKey.export({ type: 'spki', format: 'der' });
  const algId = derSeq(derOid('1.3.101.112')); // Ed25519
  const serial = derInt(randomBytes(8));
  const name = derSeq(derSet(derSeq(derOid('2.5.4.3'), derTag(0x0c, Buffer.from('127.0.0.1', 'utf8')))));
  const validity = derSeq(derUtcTime(new Date(Date.now() - 60_000)), derUtcTime(new Date(Date.now() + 86_400_000)));
  const sanValue = derSeq(derTag(0x87, Buffer.from([127, 0, 0, 1])), derTag(0x82, Buffer.from('localhost', 'ascii')));
  const sanExt = derSeq(derOid('2.5.29.17'), derTag(0x04, sanValue));
  const extensions = derTag(0xa3, derSeq(sanExt));
  const tbs = derSeq(derTag(0xa0, derInt(Buffer.from([2]))), serial, algId, name, validity, name, spki, extensions);
  const sig = sign(null, tbs, privateKey);
  const certDer = derSeq(tbs, algId, derBitString(sig));
  const b64 = certDer.toString('base64');
  const lines = b64.match(/.{1,64}/g) ?? [];
  const cert = `-----BEGIN CERTIFICATE-----\n${lines.join('\n')}\n-----END CERTIFICATE-----\n`;
  const key = privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
  return { cert, key };
}

const TEST_CERT = createSelfSignedCert();

// ---------------------------------------------------------------------------
// Raw WebSocket frame builder for adversarial / protocol-level tests
// ---------------------------------------------------------------------------

function buildRawFrame(opts: {
  fin?: boolean;
  rsv?: number;
  opcode: number;
  masked?: boolean;
  payload?: Buffer;
  overrideLength?: { len7: number; ext?: Buffer };
}): Buffer {
  const fin = opts.fin ?? true;
  const rsv = opts.rsv ?? 0;
  const masked = opts.masked ?? false;
  const payload = opts.payload ?? Buffer.alloc(0);

  const b0 = (fin ? 0x80 : 0x00) | (rsv & 0x70) | (opts.opcode & 0x0f);
  let len7: number;
  let ext: Buffer;
  if (opts.overrideLength !== undefined) {
    len7 = opts.overrideLength.len7;
    ext = opts.overrideLength.ext ?? Buffer.alloc(0);
  } else if (payload.length < 126) {
    len7 = payload.length;
    ext = Buffer.alloc(0);
  } else if (payload.length <= 0xffff) {
    len7 = 126;
    ext = Buffer.alloc(2);
    ext.writeUInt16BE(payload.length, 0);
  } else {
    len7 = 127;
    ext = Buffer.alloc(8);
    ext.writeUInt32BE(Math.floor(payload.length / 0x1_0000_0000), 0);
    ext.writeUInt32BE(payload.length >>> 0, 4);
  }

  const b1 = (masked ? 0x80 : 0x00) | (len7 & 0x7f);
  if (!masked) {
    return Buffer.concat([Buffer.from([b0, b1]), ext, payload]);
  }
  const mask = randomBytes(4);
  const maskedPayload = Buffer.from(payload);
  for (let i = 0; i < maskedPayload.length; i += 1) {
    maskedPayload[i] = maskedPayload[i]! ^ mask[i & 3]!;
  }
  return Buffer.concat([Buffer.from([b0, b1]), ext, mask, maskedPayload]);
}

function nextMessage(ws: RemoteWebSocket): Promise<{ data: string | Buffer; isBinary: boolean }> {
  return new Promise((resolve) => {
    ws.once('message', (data, isBinary) => resolve({ data, isBinary }));
  });
}

function nextClose(ws: RemoteWebSocket): Promise<{ code: number; reason: string }> {
  return new Promise((resolve) => {
    ws.once('close', (code, reason) => resolve({ code, reason }));
  });
}

/** Real event-loop turns until `check` holds: socket I/O runs, fake timers stay where they are. */
async function until(check: () => boolean, label: string): Promise<void> {
  const deadline = performance.now() + 5_000;
  while (!check()) {
    if (performance.now() > deadline) throw new Error(`Timed out waiting for ${label}`);
    await new Promise((resolve) => setImmediate(resolve));
  }
}

async function startHttpWsServer(
  onUpgrade: (req: http.IncomingMessage, socket: net.Socket, head: Buffer) => void,
): Promise<{ server: http.Server; port: number }> {
  const server = http.createServer();
  server.on('upgrade', (req, socket, head) => {
    onUpgrade(req, socket as net.Socket, head);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const addr = server.address() as net.AddressInfo;
  cleanups.push(async () => {
    server.closeAllConnections?.();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  });
  return { server, port: addr.port };
}

async function startHttpsWsServer(
  tlsOpts: tls.TlsOptions,
  onUpgrade: (req: http.IncomingMessage, socket: tls.TLSSocket, head: Buffer) => void,
): Promise<{ server: https.Server; port: number }> {
  const server = https.createServer(tlsOpts);
  server.on('upgrade', (req, socket, head) => {
    onUpgrade(req, socket as tls.TLSSocket, head);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const addr = server.address() as net.AddressInfo;
  cleanups.push(async () => {
    server.closeAllConnections?.();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  });
  return { server, port: addr.port };
}

async function rawUpgradeClient(port: number, rawRequest: string): Promise<{ socket: net.Socket; response: Buffer }> {
  const socket = net.connect({ host: '127.0.0.1', port });
  cleanups.push(() => {
    if (!socket.destroyed) socket.destroy();
  });
  await new Promise<void>((resolve, reject) => {
    socket.once('connect', resolve);
    socket.once('error', reject);
  });
  socket.write(rawRequest);
  const response = await new Promise<Buffer>((resolve, reject) => {
    const chunks: Buffer[] = [];
    const onData = (chunk: Buffer): void => {
      chunks.push(chunk);
      const joined = Buffer.concat(chunks);
      if (joined.includes('\r\n\r\n')) {
        socket.off('data', onData);
        socket.off('error', reject);
        resolve(joined);
      }
    };
    socket.on('data', onData);
    socket.once('error', reject);
    socket.once('end', () => resolve(Buffer.concat(chunks)));
  });
  return { socket, response };
}

// ---------------------------------------------------------------------------
// 1. TLS 1.3 + X25519MLKEM768 & verifyTlsSocket security boundary
// ---------------------------------------------------------------------------

describe('TLS 1.3 X25519MLKEM768 handshake and pre-HTTP verification', () => {
  it('completes a WebSocket handshake over TLS 1.3 with X25519MLKEM768 and exchanges messages', async () => {
    let serverWs: RemoteWebSocket | null = null;
    let receivedAuth: string | undefined;

    const { port } = await startHttpsWsServer(
      {
        key: TEST_CERT.key,
        cert: TEST_CERT.cert,
        minVersion: 'TLSv1.3',
        ecdhCurve: 'X25519MLKEM768',
      },
      (req, socket, head) => {
        receivedAuth = req.headers.authorization;
        serverWs = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE);
        serverWs?.on('message', (data) => {
          serverWs?.send(data);
        });
      },
    );

    let verifiedProtocol: string | null = null;
    let verifiedGroup: string | undefined;

    const { ws, socket, headers } = await connectWebSocket({
      host: '127.0.0.1',
      port,
      path: '/rpc?v=1',
      headers: { Authorization: 'Bearer pq-verified-token' },
      tls: {
        ca: TEST_CERT.cert,
        minVersion: 'TLSv1.3',
        ecdhCurve: 'X25519MLKEM768',
      },
      verifyTlsSocket(tlsSocket) {
        verifiedProtocol = tlsSocket.getProtocol();
        const eph = tlsSocket.getEphemeralKeyInfo();
        verifiedGroup = eph !== null && 'name' in eph ? eph.name : undefined;
        if (verifiedProtocol !== 'TLSv1.3' || verifiedGroup !== 'X25519MLKEM768') {
          throw new Error(
            `Expected TLSv1.3 + X25519MLKEM768, got ${String(verifiedProtocol)} / ${String(verifiedGroup)}`,
          );
        }
      },
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => ws.terminate());

    expect(socket).toBeInstanceOf(tls.TLSSocket);
    expect(verifiedProtocol).toBe('TLSv1.3');
    expect(verifiedGroup).toBe('X25519MLKEM768');
    expect(headers.upgrade?.toLowerCase()).toBe('websocket');
    expect(receivedAuth).toBe('Bearer pq-verified-token');

    const reply = nextMessage(ws);
    expect(ws.send('hello pq world')).toBe(true);
    expect(await reply).toEqual({ data: 'hello pq world', isBinary: false });

    const closed = nextClose(ws);
    ws.close(1000, 'done');
    expect(await closed).toEqual({ code: 1000, reason: 'done' });
    expect(ws.readyState).toBe('closed');
  });

  it('aborts in verifyTlsSocket BEFORE sending any HTTP bytes or Authorization headers', async () => {
    const rawReceived: Buffer[] = [];
    let sawTcpConnection = false;
    let verifyCalled = false;

    // Raw TLS server (classical X25519 only — not X25519MLKEM768) that records EVERY decrypted byte.
    const rawTlsServer = tls.createServer(
      {
        key: TEST_CERT.key,
        cert: TEST_CERT.cert,
        minVersion: 'TLSv1.3',
        ecdhCurve: 'X25519',
      },
      (tlsSocket) => {
        tlsSocket.on('data', (chunk) => {
          rawReceived.push(Buffer.from(chunk));
        });
        tlsSocket.on('error', () => {
          // Expected when client destroys the socket right after TLS handshake.
        });
      },
    );
    let tcpClosed = false;
    rawTlsServer.on('connection', (socket: net.Socket) => {
      sawTcpConnection = true;
      socket.once('close', () => {
        tcpClosed = true;
      });
    });
    rawTlsServer.on('tlsClientError', () => {
      // Expected if client tears down TLS immediately on secureConnect before sending Finished.
    });
    await new Promise<void>((resolve) => rawTlsServer.listen(0, '127.0.0.1', () => resolve()));
    const addr = rawTlsServer.address() as net.AddressInfo;
    cleanups.push(async () => {
      await new Promise<void>((resolve) => rawTlsServer.close(() => resolve()));
    });

    await expect(
      connectWebSocket({
        host: '127.0.0.1',
        port: addr.port,
        path: '/rpc',
        headers: {
          Authorization: 'Bearer TOP-SECRET-NEVER-LEAK',
          'X-Secret-Token': 'must-not-appear-on-wire',
        },
        tls: {
          ca: TEST_CERT.cert,
          minVersion: 'TLSv1.3',
          ecdhCurve: 'X25519MLKEM768:X25519',
        },
        verifyTlsSocket(tlsSocket) {
          verifyCalled = true;
          const eph = tlsSocket.getEphemeralKeyInfo();
          const group = eph !== null && 'name' in eph ? eph.name : 'unknown';
          if (group !== 'X25519MLKEM768') {
            throw new Error(`Rejected non-PQ key exchange: ${group}`);
          }
        },
        wsOptions: NO_KEEPALIVE,
      }),
    ).rejects.toThrow('Rejected non-PQ key exchange: X25519');

    // Every byte the client sent has reached the server once its TCP socket has closed.
    await until(() => tcpClosed, 'the server to see the aborted connection close');

    expect(sawTcpConnection).toBe(true);
    expect(verifyCalled).toBe(true);
    const allBytes = Buffer.concat(rawReceived).toString('utf8');
    expect(allBytes).toBe('');
    expect(allBytes).not.toContain('TOP-SECRET-NEVER-LEAK');
    expect(allBytes).not.toContain('GET ');
  });

  it('rejects verifyTlsSocket when tls is disabled', async () => {
    await expect(
      connectWebSocket({
        host: '127.0.0.1',
        port: 9,
        path: '/rpc',
        tls: false,
        verifyTlsSocket: () => {},
      }),
    ).rejects.toThrow('verifyTlsSocket cannot be used when tls is disabled');
  });
});

// ---------------------------------------------------------------------------
// 2. Payload sizes (7-bit, 16-bit, 64-bit / 2 MiB JSON) both ways
// ---------------------------------------------------------------------------

describe('frame payload sizes both ways', () => {
  it('round-trips empty, small (<126B), medium (>125B / 16-bit), and large (>65KB / 2 MiB JSON 64-bit) messages', async () => {
    let serverWs!: RemoteWebSocket;
    const { port } = await startHttpWsServer((req, socket, head) => {
      const accepted = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE);
      expect(accepted).not.toBeNull();
      serverWs = accepted!;
      serverWs.on('message', (data) => {
        serverWs.send(data);
      });
    });

    const { ws: clientWs } = await connectWebSocket({
      host: '127.0.0.1',
      port,
      path: '/echo',
      tls: false,
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => clientWs.terminate());

    // Empty text & empty binary
    {
      const p = nextMessage(clientWs);
      clientWs.send('');
      expect(await p).toEqual({ data: '', isBinary: false });

      const pBin = nextMessage(clientWs);
      clientWs.send(Buffer.alloc(0));
      const res = await pBin;
      expect(res.isBinary).toBe(true);
      expect(Buffer.isBuffer(res.data) && res.data.length === 0).toBe(true);
    }

    // 7-bit length boundary (125B) and 16-bit length boundaries (126B, 1024B, 65535B)
    for (const size of [1, 125, 126, 127, 1024, 65_535]) {
      const text = 'a'.repeat(size);
      const p = nextMessage(clientWs);
      clientWs.send(text);
      const res = await p;
      expect(res.isBinary).toBe(false);
      expect(res.data).toBe(text);
    }

    // 64-bit length (> 65535B): 65536B binary + 2 MiB JSON payload both ways
    {
      const originalBin = randomBytes(65_536);
      const snapshot = Buffer.from(originalBin);
      const p = nextMessage(clientWs);
      clientWs.send(originalBin);
      // Verify masking did NOT mutate the caller's Buffer.
      expect(originalBin.equals(snapshot)).toBe(true);
      const res = await p;
      expect(res.isBinary).toBe(true);
      expect(Buffer.isBuffer(res.data) && res.data.equals(snapshot)).toBe(true);
    }

    {
      const bigJson = JSON.stringify({
        kind: 'response',
        id: 42,
        items: Array.from({ length: 16_384 }, (_, i) => ({
          idx: i,
          text: `payload-${String(i).padStart(6, '0')}-${'x'.repeat(96)}`,
        })),
      });
      expect(Buffer.byteLength(bigJson, 'utf8')).toBeGreaterThan(2 * 1024 * 1024);

      const p = nextMessage(clientWs);
      clientWs.send(bigJson);
      const res = await p;
      expect(res.isBinary).toBe(false);
      expect(res.data).toBe(bigJson);
    }
  });
});

// ---------------------------------------------------------------------------
// 3. Fragmented messages, interleaved control frames, byte-by-byte chunking, pipelining
// ---------------------------------------------------------------------------

describe('fragmentation, interleaved control frames, and streaming parser', () => {
  it('reassembles fragmented text with split multi-byte UTF-8 and interleaved ping/pong frames', async () => {
    const serverMessages: Array<{ data: string | Buffer; isBinary: boolean }> = [];
    const serverPongs: Buffer[] = [];
    let serverReady!: (ws: RemoteWebSocket) => void;
    const serverWsPromise = new Promise<RemoteWebSocket>((resolve) => {
      serverReady = resolve;
    });

    const { port } = await startHttpWsServer((req, socket, head) => {
      const ws = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE)!;
      ws.on('message', (data, isBinary) => serverMessages.push({ data, isBinary }));
      ws.on('pong', (payload) => serverPongs.push(payload));
      serverReady(ws);
    });

    const key = randomBytes(16).toString('base64');
    const { socket } = await rawUpgradeClient(
      port,
      `GET /frag HTTP/1.1\r\nHost: 127.0.0.1:${String(port)}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
    );
    const serverWs = await serverWsPromise;

    // Collect raw frames sent back by the server (unmasked pong).
    const clientReceived: Buffer[] = [];
    socket.on('data', (chunk) => clientReceived.push(Buffer.from(chunk)));

    // Emoji 🚀 is UTF-8 [0xF0, 0x9F, 0x9A, 0x80] — split right in the middle across fragments!
    const emoji = Buffer.from('🚀', 'utf8');
    const frag1 = buildRawFrame({
      fin: false,
      opcode: 0x1,
      masked: true,
      payload: Buffer.concat([Buffer.from('hello '), emoji.subarray(0, 2)]),
    });
    const interleavedPing = buildRawFrame({
      fin: true,
      opcode: 0x9,
      masked: true,
      payload: Buffer.from('mid-ping'),
    });
    const frag2 = buildRawFrame({
      fin: false,
      opcode: 0x0,
      masked: true,
      payload: Buffer.concat([emoji.subarray(2), Buffer.from(' world')]),
    });
    const interleavedPong = buildRawFrame({
      fin: true,
      opcode: 0xa,
      masked: true,
      payload: Buffer.from('unsolicited-pong'),
    });
    const frag3 = buildRawFrame({
      fin: true,
      opcode: 0x0,
      masked: true,
      payload: Buffer.from('!'),
    });

    const allWire = Buffer.concat([frag1, interleavedPing, frag2, interleavedPong, frag3]);
    // Drip-feed 1 byte at a time to exercise split headers, split masks, and split payloads!
    for (let i = 0; i < allWire.length; i += 1) {
      socket.write(allWire.subarray(i, i + 1));
    }

    await new Promise<void>((resolve) => {
      const check = (): void => {
        if (serverMessages.length === 1 && Buffer.concat(clientReceived).length >= 10) {
          resolve();
        } else {
          setTimeout(check, 5);
        }
      };
      check();
    });

    expect(serverMessages).toEqual([{ data: 'hello 🚀 world!', isBinary: false }]);
    expect(serverPongs).toEqual([Buffer.from('unsolicited-pong')]);

    // Verify server replied with an unmasked pong frame (0x8A, length 8, 'mid-ping').
    const pongWire = Buffer.concat(clientReceived);
    expect(pongWire[0]).toBe(0x8a);
    expect(pongWire[1]).toBe(8);
    expect(pongWire.subarray(2, 10).toString('utf8')).toBe('mid-ping');

    serverWs.terminate();
  });

  it('delivers pipelined frames carried in server upgrade head and client response leftover', async () => {
    // 1. Server upgrade head: raw client pipelines a masked text frame right after the HTTP upgrade request.
    let resolveHeadMessage!: (msg: { data: string | Buffer; isBinary: boolean }) => void;
    const headMessagePromise = new Promise<{ data: string | Buffer; isBinary: boolean }>((resolve) => {
      resolveHeadMessage = resolve;
    });
    const { port: httpPort } = await startHttpWsServer((req, socket, head) => {
      const ws = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE)!;
      void nextMessage(ws).then(resolveHeadMessage);
      cleanups.push(() => ws.terminate());
    });

    const key = randomBytes(16).toString('base64');
    const pipelinedClientFrame = buildRawFrame({
      fin: true,
      opcode: 0x1,
      masked: true,
      payload: Buffer.from('from-head'),
    });
    const reqBuf = Buffer.concat([
      Buffer.from(
        `GET /head HTTP/1.1\r\nHost: 127.0.0.1:${String(httpPort)}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
        'ascii',
      ),
      pipelinedClientFrame,
    ]);

    const rawSock = net.connect({ host: '127.0.0.1', port: httpPort });
    cleanups.push(() => {
      rawSock.destroy();
    });
    await new Promise<void>((resolve) => rawSock.once('connect', resolve));
    rawSock.write(reqBuf);
    expect(await headMessagePromise).toEqual({ data: 'from-head', isBinary: false });

    // 2. Client response leftover: raw server sends 101 + unmasked text frame in a single write.
    const rawServer = net.createServer((sock) => {
      sock.once('data', (chunk) => {
        const match = /Sec-WebSocket-Key:\s*([^\r\n]+)/i.exec(chunk.toString('latin1'));
        const accept = createHash('sha1').update(`${match![1]!.trim()}${WS_GUID}`).digest('base64');
        const firstFrame = buildRawFrame({
          fin: true,
          opcode: 0x1,
          masked: false,
          payload: Buffer.from('from-leftover'),
        });
        sock.write(
          Buffer.concat([
            Buffer.from(
              `HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`,
              'ascii',
            ),
            firstFrame,
          ]),
        );
      });
    });
    await new Promise<void>((resolve) => rawServer.listen(0, '127.0.0.1', () => resolve()));
    const rawAddr = rawServer.address() as net.AddressInfo;
    cleanups.push(async () => {
      await new Promise<void>((resolve) => rawServer.close(() => resolve()));
    });

    const { ws: clientWs } = await connectWebSocket({
      host: '127.0.0.1',
      port: rawAddr.port,
      path: '/leftover',
      tls: false,
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => clientWs.terminate());
    expect(await nextMessage(clientWs)).toEqual({ data: 'from-leftover', isBinary: false });
  });
});

// ---------------------------------------------------------------------------
// 4. maxPayloadBytes enforcement (single, fragmented, and 64-bit header before allocation)
// ---------------------------------------------------------------------------

describe('maxPayloadBytes enforcement', () => {
  it('closes with 1009 on single frame exceeding maxPayloadBytes', async () => {
    let serverClose!: Promise<{ code: number; reason: string }>;
    const { port } = await startHttpWsServer((req, socket, head) => {
      const ws = acceptWebSocketUpgrade(req, socket, head, { ...NO_KEEPALIVE, maxPayloadBytes: 64 })!;
      serverClose = nextClose(ws);
    });

    const { ws: clientWs } = await connectWebSocket({
      host: '127.0.0.1',
      port,
      path: '/limit',
      tls: false,
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => clientWs.terminate());

    const clientClose = nextClose(clientWs);
    clientWs.send('x'.repeat(65));

    expect((await serverClose).code).toBe(1009);
    expect((await clientClose).code).toBe(1009);
  });

  it('closes with 1009 when accumulated fragmented message exceeds maxPayloadBytes', async () => {
    let serverClose!: Promise<{ code: number; reason: string }>;
    const { port } = await startHttpWsServer((req, socket, head) => {
      const ws = acceptWebSocketUpgrade(req, socket, head, { ...NO_KEEPALIVE, maxPayloadBytes: 50 })!;
      serverClose = nextClose(ws);
    });

    const key = randomBytes(16).toString('base64');
    const { socket } = await rawUpgradeClient(
      port,
      `GET /frag-limit HTTP/1.1\r\nHost: 127.0.0.1:${String(port)}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
    );

    // 30 + 25 = 55 > 50, even though each individual fragment is <= 50.
    socket.write(buildRawFrame({ fin: false, opcode: 0x2, masked: true, payload: Buffer.alloc(30, 1) }));
    socket.write(buildRawFrame({ fin: true, opcode: 0x0, masked: true, payload: Buffer.alloc(25, 2) }));
    socket.resume();

    expect((await serverClose).code).toBe(1009);
  });

  it('closes immediately with 1009 on an oversized 64-bit header without allocating the payload', async () => {
    let serverClose!: Promise<{ code: number; reason: string }>;
    const { port } = await startHttpWsServer((req, socket, head) => {
      const ws = acceptWebSocketUpgrade(req, socket, head, { ...NO_KEEPALIVE, maxPayloadBytes: 1024 })!;
      serverClose = nextClose(ws);
    });

    const key = randomBytes(16).toString('base64');
    const { socket } = await rawUpgradeClient(
      port,
      `GET /huge-hdr HTTP/1.1\r\nHost: 127.0.0.1:${String(port)}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
    );

    // Send ONLY a 14-byte header claiming a 10 GiB payload (0 payload bytes sent).
    const ext = Buffer.alloc(8);
    ext.writeUInt32BE(0x0000_0002, 0);
    ext.writeUInt32BE(0x8000_0000, 4);
    const headerOnly = buildRawFrame({
      fin: true,
      opcode: 0x2,
      masked: true,
      overrideLength: { len7: 127, ext },
    });
    socket.write(headerOnly);
    socket.resume();

    expect((await serverClose).code).toBe(1009);
  });
});

// ---------------------------------------------------------------------------
// 5. Protocol violations (1002 & 1007) and HTTP upgrade validation (400 / 401 / etc.)
// ---------------------------------------------------------------------------

describe('RFC 6455 protocol validation and upgrade rejections', () => {
  async function expectServerProtocolClose(badFrame: Buffer, expectedCode: number): Promise<void> {
    let serverClose!: Promise<{ code: number; reason: string }>;
    const { port } = await startHttpWsServer((req, socket, head) => {
      const ws = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE)!;
      serverClose = nextClose(ws);
    });

    const key = randomBytes(16).toString('base64');
    const { socket } = await rawUpgradeClient(
      port,
      `GET /proto HTTP/1.1\r\nHost: 127.0.0.1:${String(port)}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
    );

    const serverWireClose = new Promise<Buffer>((resolve) => {
      socket.once('data', (chunk) => resolve(Buffer.from(chunk)));
    });
    socket.write(badFrame);

    const [closeEvent, wireFrame] = await Promise.all([serverClose, serverWireClose]);
    expect(closeEvent.code).toBe(expectedCode);
    // Server's outgoing close frame: FIN=1, opcode=0x8 (0x88), unmasked, first 2 payload bytes = expectedCode.
    expect(wireFrame[0]).toBe(0x88);
    expect(wireFrame.readUInt16BE(2)).toBe(expectedCode);
  }

  it('rejects unmasked client frames with 1002', async () => {
    await expectServerProtocolClose(
      buildRawFrame({ fin: true, opcode: 0x1, masked: false, payload: Buffer.from('unmasked') }),
      1002,
    );
  });

  it('rejects non-zero RSV bits with 1002', async () => {
    await expectServerProtocolClose(
      buildRawFrame({ fin: true, rsv: 0x40, opcode: 0x1, masked: true, payload: Buffer.from('rsv1') }),
      1002,
    );
  });

  it('rejects fragmented control frames and >125B control frames with 1002', async () => {
    await expectServerProtocolClose(
      buildRawFrame({ fin: false, opcode: 0x9, masked: true, payload: Buffer.from('bad-ping') }),
      1002,
    );
    const ext = Buffer.alloc(2);
    ext.writeUInt16BE(126, 0);
    await expectServerProtocolClose(
      buildRawFrame({
        fin: true,
        opcode: 0x9,
        masked: true,
        overrideLength: { len7: 126, ext },
        payload: Buffer.alloc(126),
      }),
      1002,
    );
  });

  it('rejects unexpected continuation frame and 64-bit MSB=1 length with 1002', async () => {
    await expectServerProtocolClose(
      buildRawFrame({ fin: true, opcode: 0x0, masked: true, payload: Buffer.from('orphan') }),
      1002,
    );
    const badExt = Buffer.alloc(8);
    badExt.writeUInt32BE(0x8000_0000, 0);
    await expectServerProtocolClose(
      buildRawFrame({ fin: true, opcode: 0x2, masked: true, overrideLength: { len7: 127, ext: badExt } }),
      1002,
    );
  });

  it('rejects invalid UTF-8 in text frames and close reasons with 1007', async () => {
    await expectServerProtocolClose(
      buildRawFrame({ fin: true, opcode: 0x1, masked: true, payload: Buffer.from([0xff, 0xfe, 0x80]) }),
      1007,
    );
    const badClosePayload = Buffer.concat([Buffer.from([0x03, 0xe8]), Buffer.from([0xc0, 0xaf])]);
    await expectServerProtocolClose(
      buildRawFrame({ fin: true, opcode: 0x8, masked: true, payload: badClosePayload }),
      1007,
    );
  });

  it('rejects close frames with invalid length or reserved wire codes with 1002', async () => {
    await expectServerProtocolClose(
      buildRawFrame({ fin: true, opcode: 0x8, masked: true, payload: Buffer.from([0x01]) }),
      1002,
    );
    const reservedCode = Buffer.alloc(2);
    reservedCode.writeUInt16BE(1005, 0);
    await expectServerProtocolClose(
      buildRawFrame({ fin: true, opcode: 0x8, masked: true, payload: reservedCode }),
      1002,
    );
  });

  it('client rejects masked frames from a misbehaving server with 1002', async () => {
    const rawServer = net.createServer((sock) => {
      sock.once('data', (chunk) => {
        const match = /Sec-WebSocket-Key:\s*([^\r\n]+)/i.exec(chunk.toString('latin1'));
        const accept = createHash('sha1').update(`${match![1]!.trim()}${WS_GUID}`).digest('base64');
        sock.write(
          `HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`,
        );
        // Send illegally masked frame from server -> client.
        sock.write(buildRawFrame({ fin: true, opcode: 0x1, masked: true, payload: Buffer.from('illegal') }));
      });
    });
    await new Promise<void>((resolve) => rawServer.listen(0, '127.0.0.1', () => resolve()));
    const rawAddr = rawServer.address() as net.AddressInfo;
    cleanups.push(async () => {
      await new Promise<void>((resolve) => rawServer.close(() => resolve()));
    });

    const { ws } = await connectWebSocket({
      host: '127.0.0.1',
      port: rawAddr.port,
      path: '/masked-server',
      tls: false,
      wsOptions: NO_KEEPALIVE,
    });
    const closed = await nextClose(ws);
    expect(closed.code).toBe(1002);
  });

  it('rejects malformed HTTP upgrade headers with 400 Bad Request and supports rejectHttpUpgrade', async () => {
    const acceptedResults: Array<RemoteWebSocket | null> = [];
    const { port } = await startHttpWsServer((req, socket, head) => {
      if (req.url === '/auth') {
        rejectHttpUpgrade(socket, 401, 'Unauthorized token');
        return;
      }
      acceptedResults.push(acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE));
    });

    const validKey = randomBytes(16).toString('base64');
    const badRequests = [
      // Missing Sec-WebSocket-Key
      `GET /bad HTTP/1.1\r\nHost: 127.0.0.1:${String(port)}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n\r\n`,
      // Wrong version
      `GET /bad HTTP/1.1\r\nHost: 127.0.0.1:${String(port)}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${validKey}\r\nSec-WebSocket-Version: 12\r\n\r\n`,
      // Non-16-byte base64 key
      `GET /bad HTTP/1.1\r\nHost: 127.0.0.1:${String(port)}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: c2hvcnQ=\r\nSec-WebSocket-Version: 13\r\n\r\n`,
      // Wrong Upgrade protocol (Node still routes to 'upgrade' because Connection: Upgrade is set)
      `GET /bad HTTP/1.1\r\nHost: 127.0.0.1:${String(port)}\r\nUpgrade: h2c\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${validKey}\r\nSec-WebSocket-Version: 13\r\n\r\n`,
    ];

    for (const rawReq of badRequests) {
      const { response } = await rawUpgradeClient(port, rawReq);
      expect(response.toString('utf8')).toMatch(/^HTTP\/1\.1 400 Bad Request\r\n/);
    }
    expect(acceptedResults).toEqual([null, null, null, null]);

    // Also verify missing Connection: Upgrade directly on acceptWebSocketUpgrade (Node's http.Server routes that to 'request').
    const mockSocket = new PassThrough();
    const chunks: Buffer[] = [];
    mockSocket.on('data', (chunk: Buffer) => chunks.push(chunk));
    const missingConn = acceptWebSocketUpgrade(
      {
        method: 'GET',
        headers: {
          upgrade: 'websocket',
          connection: 'keep-alive',
          'sec-websocket-version': '13',
          'sec-websocket-key': validKey,
        },
      } as unknown as http.IncomingMessage,
      mockSocket,
      Buffer.alloc(0),
      NO_KEEPALIVE,
    );
    expect(missingConn).toBeNull();
    expect(Buffer.concat(chunks).toString('utf8')).toMatch(/^HTTP\/1\.1 400 Bad Request\r\n/);

    await expect(
      connectWebSocket({
        host: '127.0.0.1',
        port,
        path: '/auth',
        tls: false,
        wsOptions: NO_KEEPALIVE,
      }),
    ).rejects.toThrow('HTTP 401 Unauthorized');
  });

  it('blocks CR/LF injection in path, host, and headers, and validates Sec-WebSocket-Accept & header size', async () => {
    await expect(
      connectWebSocket({ host: '127.0.0.1', port: 1234, path: '/ok\r\nX-Injected: 1', tls: false }),
    ).rejects.toThrow('Invalid WebSocket path');

    await expect(
      connectWebSocket({ host: '127.0.0.1\r\nEvil: 1', port: 1234, path: '/ok', tls: false }),
    ).rejects.toThrow('Invalid WebSocket host');

    await expect(
      connectWebSocket({
        host: '127.0.0.1',
        port: 1234,
        path: '/ok',
        tls: false,
        headers: { 'X-Test': 'ok\r\nInjected: yes' },
      }),
    ).rejects.toThrow('Invalid HTTP header value');

    await expect(
      connectWebSocket({
        host: '127.0.0.1',
        port: 1234,
        path: '/ok',
        tls: false,
        headers: { 'Bad Header': 'value' },
      }),
    ).rejects.toThrow('Invalid HTTP header name');

    // Server returning wrong Sec-WebSocket-Accept
    const badAcceptServer = net.createServer((sock) => {
      sock.once('data', () => {
        sock.write(
          'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: AAAAAAAAAAAAAAAAAAAAAAAAAAA=\r\n\r\n',
        );
      });
    });
    await new Promise<void>((resolve) => badAcceptServer.listen(0, '127.0.0.1', () => resolve()));
    const badAcceptPort = (badAcceptServer.address() as net.AddressInfo).port;
    cleanups.push(async () => {
      await new Promise<void>((resolve) => badAcceptServer.close(() => resolve()));
    });

    await expect(
      connectWebSocket({ host: '127.0.0.1', port: badAcceptPort, path: '/rpc', tls: false }),
    ).rejects.toThrow('Invalid Sec-WebSocket-Accept header');

    // Server flooding > 16 KiB of HTTP response headers without \r\n\r\n
    const giantHeaderServer = net.createServer((sock) => {
      sock.once('data', () => {
        sock.write(`HTTP/1.1 101 Switching Protocols\r\nX-Pad: ${'A'.repeat(20 * 1024)}`);
      });
    });
    await new Promise<void>((resolve) => giantHeaderServer.listen(0, '127.0.0.1', () => resolve()));
    const giantPort = (giantHeaderServer.address() as net.AddressInfo).port;
    cleanups.push(async () => {
      await new Promise<void>((resolve) => giantHeaderServer.close(() => resolve()));
    });

    await expect(connectWebSocket({ host: '127.0.0.1', port: giantPort, path: '/rpc', tls: false })).rejects.toThrow(
      '16 KiB limit',
    );

    // Server that never answers upgrade request -> hits timeoutMs
    let upgradeRequested = false;
    const hangingServer = net.createServer((sock) => {
      sock.once('data', () => {
        upgradeRequested = true;
      });
      sock.resume();
    });
    await new Promise<void>((resolve) => hangingServer.listen(0, '127.0.0.1', () => resolve()));
    const hangingPort = (hangingServer.address() as net.AddressInfo).port;
    cleanups.push(async () => {
      await new Promise<void>((resolve) => hangingServer.close(() => resolve()));
    });

    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const hanging = expect(
      connectWebSocket({ host: '127.0.0.1', port: hangingPort, path: '/hang', tls: false, timeoutMs: 50 }),
    ).rejects.toThrow('timed out');
    await until(() => upgradeRequested, 'the upgrade request to reach the silent server');
    await vi.advanceTimersByTimeAsync(50);
    await hanging;
  });
});

// ---------------------------------------------------------------------------
// 6. Keepalive ping/pong and dead peer timeout
// ---------------------------------------------------------------------------

describe('keepalive ping/pong and dead peer detection', () => {
  it('exchanges keepalive pings/pongs and keeps a live connection open', async () => {
    const { port } = await startHttpWsServer((req, socket, head) => {
      const ws = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE)!;
      cleanups.push(() => ws.terminate());
    });

    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    const { ws: clientWs } = await connectWebSocket({
      host: '127.0.0.1',
      port,
      path: '/keepalive',
      tls: false,
      wsOptions: { pingIntervalMs: 30, pongTimeoutMs: 200 },
    });
    cleanups.push(() => clientWs.terminate());

    const pongs: Buffer[] = [];
    clientWs.on('pong', (payload) => {
      pongs.push(payload);
    });
    await vi.advanceTimersByTimeAsync(30);
    await until(() => pongs.length >= 1, 'the first pong');
    await vi.advanceTimersByTimeAsync(30);
    await until(() => pongs.length >= 2, 'the second pong');

    expect(pongs.length).toBeGreaterThanOrEqual(2);
    expect(clientWs.readyState).toBe('open');
  });

  it('terminates a dead peer that stops answering pings after pongTimeoutMs', async () => {
    // Raw TCP server completes handshake but ignores all pings (never sends pong).
    const silentServer = net.createServer((sock) => {
      sock.once('data', (chunk) => {
        const match = /Sec-WebSocket-Key:\s*([^\r\n]+)/i.exec(chunk.toString('latin1'));
        const accept = createHash('sha1').update(`${match![1]!.trim()}${WS_GUID}`).digest('base64');
        sock.write(
          `HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`,
        );
        // Drain client pings silently without responding.
        sock.resume();
      });
    });
    await new Promise<void>((resolve) => silentServer.listen(0, '127.0.0.1', () => resolve()));
    const silentPort = (silentServer.address() as net.AddressInfo).port;
    cleanups.push(async () => {
      await new Promise<void>((resolve) => silentServer.close(() => resolve()));
    });

    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    const { ws } = await connectWebSocket({
      host: '127.0.0.1',
      port: silentPort,
      path: '/dead',
      tls: false,
      wsOptions: { pingIntervalMs: 30, pongTimeoutMs: 60 },
    });
    cleanups.push(() => ws.terminate());

    const closing = nextClose(ws);
    await vi.advanceTimersByTimeAsync(30 + 59);
    expect(ws.readyState).toBe('open');
    await vi.advanceTimersByTimeAsync(1);
    const closed = await closing;
    expect(closed.code).toBe(1006);
    expect(ws.readyState).toBe('closed');
    expect(ws.send('after-timeout')).toBe(false);
  });

  it('truncates oversized multi-byte UTF-8 close reasons cleanly without breaking UTF-8', async () => {
    let serverClose!: Promise<{ code: number; reason: string }>;
    const { port } = await startHttpWsServer((req, socket, head) => {
      const ws = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE)!;
      serverClose = nextClose(ws);
    });

    const { ws: clientWs } = await connectWebSocket({
      host: '127.0.0.1',
      port,
      path: '/reason',
      tls: false,
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => clientWs.terminate());

    const clientClose = nextClose(clientWs);
    // 40 * 4 = 160 UTF-8 bytes > 123 byte limit; must truncate cleanly to 30 emojis (120 bytes).
    clientWs.close(1000, '🚀'.repeat(40));

    const [sClose, cClose] = await Promise.all([serverClose, clientClose]);
    expect(sClose.code).toBe(1000);
    expect(sClose.reason).toBe('🚀'.repeat(30));
    expect(cClose).toEqual(sClose);
  });
});

// ---------------------------------------------------------------------------
// 7. createWsRpcPort adapter + dashboard RpcClient / serveRuntimeOverPort integration
// ---------------------------------------------------------------------------

describe('createWsRpcPort adapter', () => {
  it('round-trips JSON messages, ignores malformed JSON, and delivers onClose at most once', async () => {
    let serverWs!: RemoteWebSocket;
    let serverReady!: () => void;
    const serverReadyPromise = new Promise<void>((resolve) => {
      serverReady = resolve;
    });

    const { port } = await startHttpWsServer((req, socket, head) => {
      serverWs = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE)!;
      serverReady();
    });

    const { ws: clientWs } = await connectWebSocket({
      host: '127.0.0.1',
      port,
      path: '/rpc',
      tls: false,
      wsOptions: NO_KEEPALIVE,
    });
    await serverReadyPromise;
    cleanups.push(() => {
      clientWs.terminate();
      serverWs.terminate();
    });

    const clientPort = createWsRpcPort(clientWs);
    const serverPort = createWsRpcPort(serverWs);

    const serverSeen: unknown[] = [];
    let serverCloses = 0;
    const detachServer = serverPort.listen({
      onMessage: (data) => {
        serverSeen.push(data);
        serverPort.postMessage({ echo: data });
      },
      onClose: () => {
        serverCloses += 1;
      },
    });

    const clientSeen: unknown[] = [];
    let clientCloses = 0;
    const detachClient = clientPort.listen({
      onMessage: (data) => clientSeen.push(data),
      onClose: () => {
        clientCloses += 1;
      },
    });

    // Send malformed JSON + binary frame directly on underlying WS, followed by valid RPC message.
    clientWs.send('{not valid json');
    clientWs.send(Buffer.from([1, 2, 3, 4]));
    clientPort.postMessage({ kind: 'call', id: 1, call: { method: 'GET', path: '/api/health' } });

    await new Promise<void>((resolve) => {
      const check = (): void => {
        if (clientSeen.length === 1) resolve();
        else setTimeout(check, 5);
      };
      check();
    });

    expect(serverSeen).toEqual([{ kind: 'call', id: 1, call: { method: 'GET', path: '/api/health' } }]);
    expect(clientSeen).toEqual([{ echo: { kind: 'call', id: 1, call: { method: 'GET', path: '/api/health' } } }]);

    // Idempotent close + onClose delivered exactly once on both sides.
    clientPort.close();
    clientPort.close();
    // Posting on a closed port must not throw.
    expect(() => clientPort.postMessage({ ignored: true })).not.toThrow();

    await new Promise<void>((resolve) => {
      const check = (): void => {
        if (clientCloses === 1 && serverCloses === 1) resolve();
        else setTimeout(check, 5);
      };
      check();
    });

    expect(clientCloses).toBe(1);
    expect(serverCloses).toBe(1);
    detachClient();
    detachServer();

    // Listening on an ALREADY-CLOSED port fires onClose once (via microtask), and detach prevents it if cancelled.
    let lateCloses = 0;
    const detachLate = clientPort.listen({
      onMessage: () => {},
      onClose: () => {
        lateCloses += 1;
      },
    });
    await Promise.resolve();
    expect(lateCloses).toBe(1);
    detachLate();

    let cancelledCloses = 0;
    const detachCancelled = clientPort.listen({
      onMessage: () => {},
      onClose: () => {
        cancelledCloses += 1;
      },
    });
    detachCancelled();
    await Promise.resolve();
    expect(cancelledCloses).toBe(0);
  });

  it('drives real dashboard createRpcClient <-> serveRuntimeOverPort over TLS 1.3 X25519MLKEM768', async () => {
    const runtime: RpcRuntime = {
      async call(apiCall) {
        return { ok: true, status: 200, body: { method: apiCall.method, path: apiCall.path } };
      },
      subscribe() {
        return () => {};
      },
      watchLive(listener) {
        queueMicrotask(() => listener({ type: 'data', version: 1, traces: true, runtime: false }));
        return () => {};
      },
    };

    const { port } = await startHttpsWsServer(
      {
        key: TEST_CERT.key,
        cert: TEST_CERT.cert,
        minVersion: 'TLSv1.3',
        ecdhCurve: 'X25519MLKEM768',
      },
      (req, socket, head) => {
        const ws = acceptWebSocketUpgrade(req, socket, head, NO_KEEPALIVE);
        if (ws === null) return;
        const dispose = serveRuntimeOverPort(runtime, createWsRpcPort(ws));
        cleanups.push(() => {
          dispose();
          ws.terminate();
        });
      },
    );

    const { ws } = await connectWebSocket({
      host: '127.0.0.1',
      port,
      path: '/rpc',
      tls: {
        ca: TEST_CERT.cert,
        minVersion: 'TLSv1.3',
        ecdhCurve: 'X25519MLKEM768',
      },
      wsOptions: NO_KEEPALIVE,
    });
    const rpcClient = createRpcClient(createWsRpcPort(ws));
    cleanups.push(() => {
      rpcClient.close();
      ws.terminate();
    });

    const liveEvent = new Promise<unknown>((resolve) => {
      const unsub = rpcClient.watchLive((ev) => {
        unsub();
        resolve(ev);
      });
    });

    const response = await rpcClient.call({ method: 'GET', path: '/api/models?installed=1' });
    expect(response).toEqual({
      ok: true,
      status: 200,
      body: { method: 'GET', path: '/api/models?installed=1' },
    });
    expect(await liveEvent).toEqual({ type: 'data', version: 1, traces: true, runtime: false });
  });
});
