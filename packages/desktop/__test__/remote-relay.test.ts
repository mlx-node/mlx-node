import { createHash, randomBytes } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import http from 'node:http';
import net from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Duplex, duplexPair } from 'node:stream';
import tls from 'node:tls';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { relaySourceModule } from '../scripts/generate-relay-source.js';
import type { RemoteRoute } from '../src/remote/dial.js';
import {
  createRemoteGateway,
  openVerifiedPqTlsSocket,
  pairWithRemoteHost,
  pingRemoteHost,
  requestRemotePairing,
  type RemoteGateway,
  type VerifiedPqTlsConnection,
} from '../src/remote/gateway.js';
import {
  generateSelfSignedEcCert,
  loadOrCreateHostIdentity,
  type GeneratedSelfSignedCert,
  type HostIdentity,
} from '../src/remote/pq-tls.js';
import {
  formatCloudflareAddress,
  newRelayKey,
  parseCloudflareAddress,
  parseRelayUrl,
  type RelayEndpoint,
} from '../src/remote/relay/address.js';
import {
  classifyRelayError,
  connectRelaySocket,
  RelayConnectError,
  type RelaySocketConnector,
  type RelaySocketOptions,
} from '../src/remote/relay/connect.js';
import {
  createRemoteDialer,
  DIRECT_PROBE_MS,
  PATH_CACHE_MS,
  RELAY_HOST_OFFLINE_TEXT,
  RELAY_IDLE_MS,
  RELAY_SETUP_TIMEOUT_MS,
  RelayDialer,
  type DirectConnector,
  type RemoteDialer,
} from '../src/remote/relay/dialer.js';
import {
  createRelayHostConnector,
  type RelayHostConnector,
  type RelayHostStatus,
} from '../src/remote/relay/host-connector.js';
import { MuxSession, type MuxStream } from '../src/remote/relay/mux.js';
import {
  CLOSE_HOST_OFFLINE,
  decodeConnOpen,
  decodeFrames,
  encodeFrame,
  encodeResetReason,
  FRAME_CONN_CLOSE,
  FRAME_CONN_OPEN,
  FRAME_DATA,
  FRAME_FIN,
  FRAME_OPEN,
  FRAME_RESET,
  FRAME_WINDOW,
  FrameWriter,
  RelayProtocolError,
} from '../src/remote/relay/protocol.js';
import { RELAY_SOURCE } from '../src/remote/relay/worker/relay-source.js';
import { openRemoteStore, type RemoteStore, type SecretBox } from '../src/remote/store.js';
import { acceptWebSocketUpgrade, RemoteWebSocket, WebSocketUpgradeError, type WsOptions } from '../src/remote/ws.js';
import { startFakeRelay, type FakeRelay } from './fixtures/relay-harness.js';

const NO_KEEPALIVE: WsOptions = { pingIntervalMs: 0, pongTimeoutMs: 0 };

const cleanups: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  vi.useRealTimers();
  vi.unstubAllEnvs();
  while (cleanups.length > 0) {
    try {
      await cleanups.pop()?.();
    } catch {
      // Already closed.
    }
  }
});

function plainSecretBox(): SecretBox {
  return {
    isAvailable: () => true,
    isOsBacked: () => true,
    encrypt: (plaintext: string) => Buffer.from(plaintext, 'utf8'),
    decrypt: (ciphertext: Buffer) => ciphertext.toString('utf8'),
  };
}

function readAll(stream: Duplex): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    stream.on('data', (chunk: Buffer) => chunks.push(chunk));
    stream.once('end', () => resolve(Buffer.concat(chunks)));
    stream.once('error', reject);
  });
}

interface DoSocket {
  sent: Uint8Array[];
  closed: { code: number; reason: string } | null;
  readyState: number;
  send(data: Uint8Array): void;
  close(code: number, reason: string): void;
}

interface RelayObject {
  webSocketMessage(ws: DoSocket, message: ArrayBuffer): Promise<void>;
}

/** The relay's Durable Object with a stand-in state that holds sockets by tag. */
async function relayObject(): Promise<{ durable: RelayObject; socket: (tag: string) => DoSocket }> {
  const href = new URL('../src/remote/relay/worker/relay.mjs', import.meta.url).href;
  const mod = (await import(/* @vite-ignore */ href)) as { RelayDurableObject: new (ctx: unknown) => RelayObject };
  const tags = new Map<DoSocket, string[]>();
  const ctx = {
    getWebSockets: (tag?: string): DoSocket[] =>
      Array.from(tags)
        .filter(([ws, list]) => ws.readyState === 1 && (tag === undefined || list.includes(tag)))
        .map(([ws]) => ws),
    getTags: (ws: DoSocket): string[] => tags.get(ws) ?? [],
    acceptWebSocket: (): void => {},
  };
  return {
    durable: new mod.RelayDurableObject(ctx),
    /** A new host socket starts a new round: the sockets of the round before are forgotten. */
    socket: (tag: string): DoSocket => {
      if (tag === 'host') tags.clear();
      const ws: DoSocket = {
        sent: [],
        closed: null,
        readyState: 1,
        send(data: Uint8Array): void {
          this.sent.push(new Uint8Array(data));
        },
        close(code: number, reason: string): void {
          this.closed = { code, reason };
          this.readyState = 3;
        },
      };
      tags.set(ws, [tag]);
      return ws;
    },
  };
}

function toArrayBuffer(buf: Buffer): ArrayBuffer {
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
}

/** Two mux sessions joined back to back, frames passing through the client- and host-leg codecs. */
function linkedSessions(opts: { onStream: (stream: MuxStream) => void; windowBytes?: number }): {
  client: MuxSession;
  host: MuxSession;
  framesSent: { count: number };
} {
  const framesSent = { count: 0 };
  let host!: MuxSession;
  const client = new MuxSession({
    role: 'client',
    initialWindowBytes: opts.windowBytes,
    sendFrame: (type, stream, payload) => {
      framesSent.count += 1;
      const wire = encodeFrame('client', type, 0, stream, payload);
      queueMicrotask(() => {
        for (const frame of decodeFrames('client', wire)) host.handleFrame(frame.type, frame.stream, frame.payload);
      });
    },
  });
  host = new MuxSession({
    role: 'host',
    initialWindowBytes: opts.windowBytes,
    onStream: opts.onStream,
    sendFrame: (type, stream, payload) => {
      framesSent.count += 1;
      const wire = encodeFrame('host', type, 9, stream, payload);
      queueMicrotask(() => {
        for (const frame of decodeFrames('host', wire)) client.handleFrame(frame.type, frame.stream, frame.payload);
      });
    },
  });
  return { client, host, framesSent };
}

describe('relay protocol codec', () => {
  it('round-trips frames on both legs and splits a coalesced message', () => {
    const a = encodeFrame('client', FRAME_OPEN, 0, 1);
    const b = encodeFrame('client', FRAME_DATA, 0, 1, Buffer.from('hello'));
    const frames = decodeFrames('client', Buffer.concat([a, b]));
    expect(frames.map((f) => [f.type, f.stream, f.payload.toString()])).toEqual([
      [FRAME_OPEN, 1, ''],
      [FRAME_DATA, 1, 'hello'],
    ]);
    const host = decodeFrames('host', encodeFrame('host', FRAME_WINDOW, 0xffffffff, 3, Buffer.from([0, 0, 1, 0])));
    expect(host[0]).toMatchObject({ type: FRAME_WINDOW, conn: 0xffffffff, stream: 3 });
  });

  it('rejects truncated, oversized and unknown frames', () => {
    const good = encodeFrame('client', FRAME_DATA, 0, 1, Buffer.from('abc'));
    expect(() => decodeFrames('client', good.subarray(0, good.length - 1))).toThrow(RelayProtocolError);
    expect(() => decodeFrames('client', good.subarray(0, 6))).toThrow(RelayProtocolError);
    const unknown = Buffer.from(good);
    unknown.writeUInt8(99, 4);
    expect(() => decodeFrames('client', unknown)).toThrow('Unknown relay frame type 99');
    expect(() => encodeFrame('client', 0, 0, 1)).toThrow(RangeError);
  });

  it('reads the CONN_OPEN address and cuts reset reasons on a character edge', () => {
    expect(decodeConnOpen(Buffer.from('{"ip":"203.0.113.7"}'))).toEqual({ ip: '203.0.113.7' });
    expect(decodeConnOpen(Buffer.from('{"ip":"a b"}'))).toBeNull();
    expect(decodeConnOpen(Buffer.from('[1]'))).toBeNull();
    expect(decodeConnOpen(Buffer.from('nope'))).toBeNull();
    const reason = encodeResetReason('é'.repeat(200));
    expect(reason.length).toBeLessThanOrEqual(256);
    expect(reason.toString('utf8')).toBe('é'.repeat(128));
  });

  it('takes at most 256 frames a message, each the size its type allows, and only the types of its leg', () => {
    const windows = (count: number): Buffer =>
      Buffer.concat(Array.from({ length: count }, () => encodeFrame('client', FRAME_WINDOW, 0, 1, Buffer.alloc(4))));
    expect(decodeFrames('client', windows(256))).toHaveLength(256);
    expect(() => decodeFrames('client', windows(257))).toThrow(RelayProtocolError);
    expect(decodeFrames('client', encodeFrame('client', FRAME_DATA, 0, 1, Buffer.alloc(64 * 1024)))).toHaveLength(1);
    for (const bad of [
      encodeFrame('client', FRAME_DATA, 0, 1, Buffer.alloc(64 * 1024 + 1)),
      encodeFrame('client', FRAME_RESET, 0, 1, Buffer.alloc(257)),
      encodeFrame('client', FRAME_WINDOW, 0, 1, Buffer.alloc(3)),
      encodeFrame('client', FRAME_WINDOW, 0, 1, Buffer.alloc(5)),
      encodeFrame('client', FRAME_OPEN, 0, 1, Buffer.alloc(1)),
      encodeFrame('client', FRAME_FIN, 0, 1, Buffer.alloc(1)),
      encodeFrame('client', 6, 0, 0, Buffer.from('{"ip":"203.0.113.7"}')),
      encodeFrame('client', 7, 0, 0),
    ]) {
      expect(() => decodeFrames('client', bad)).toThrow(RelayProtocolError);
    }
    expect(decodeFrames('host', encodeFrame('host', 6, 3, 0, Buffer.from('{"ip":"203.0.113.7"}')))).toHaveLength(1);
    expect(() => decodeFrames('host', encodeFrame('host', 6, 3, 0, Buffer.alloc(1025)))).toThrow(RelayProtocolError);
    expect(() => decodeFrames('host', encodeFrame('host', 7, 3, 0, Buffer.alloc(1)))).toThrow(RelayProtocolError);
  });

  it('sends a message as soon as it holds 256 frames', () => {
    vi.useFakeTimers();
    const sent: Buffer[] = [];
    const writer = new FrameWriter({ send: (m) => sent.push(m) });
    for (let i = 0; i < 300; i += 1) writer.push(encodeFrame('client', FRAME_WINDOW, 0, 1, Buffer.alloc(4)));
    expect(sent).toHaveLength(1);
    vi.advanceTimersByTime(5);
    expect(sent.map((m) => decodeFrames('client', m).length)).toEqual([256, 44]);
  });

  it('coalesces frames for 5 ms or until 64 KiB, never past the message cap', () => {
    vi.useFakeTimers();
    const sent: Buffer[] = [];
    const writer = new FrameWriter({ send: (m) => sent.push(m), maxMessageBytes: 200 * 1024 });
    writer.push(encodeFrame('client', FRAME_OPEN, 0, 1));
    writer.push(encodeFrame('client', FRAME_DATA, 0, 1, Buffer.alloc(10)));
    expect(sent).toHaveLength(0);
    vi.advanceTimersByTime(5);
    expect(sent).toHaveLength(1);
    expect(decodeFrames('client', sent[0]!)).toHaveLength(2);
    writer.push(encodeFrame('client', FRAME_DATA, 0, 1, Buffer.alloc(64 * 1024)));
    expect(sent).toHaveLength(2);
    writer.push(encodeFrame('client', FRAME_DATA, 0, 1, Buffer.alloc(60 * 1024)));
    expect(sent).toHaveLength(2);
    writer.push(encodeFrame('client', FRAME_DATA, 0, 1, Buffer.alloc(150 * 1024)));
    expect(sent).toHaveLength(4);
    expect(sent.every((m) => m.length <= 200 * 1024)).toBe(true);
    writer.push(encodeFrame('client', FRAME_DATA, 0, 1, Buffer.alloc(10)));
    writer.close();
    vi.advanceTimersByTime(10);
    expect(sent).toHaveLength(4);
  });
});

describe('relay mux', () => {
  it('moves 20 MB each way under a 256 KiB window and half-closes cleanly', async () => {
    const payload = randomBytes(20 * 1024 * 1024);
    let maxInFlight = 0;
    const { client } = linkedSessions({
      onStream: (stream) => {
        void readAll(stream).then((data) => {
          expect(createHash('sha256').update(data).digest('hex')).toBe(
            createHash('sha256').update(payload).digest('hex'),
          );
          stream.end(payload);
        });
      },
    });
    const stream = client.openStream();
    const reply = readAll(stream);
    stream.end(payload);
    const got = await reply;
    expect(got.equals(payload)).toBe(true);
    maxInFlight = Math.max(maxInFlight, client.streamCount);
    await new Promise((resolve) => setImmediate(resolve));
    expect(client.streamCount).toBe(0);
  });

  it('holds a writer at the window until the reader takes data', async () => {
    let hostStream: MuxStream | null = null;
    const { client } = linkedSessions({ windowBytes: 1024, onStream: (s) => (hostStream = s) });
    const stream = client.openStream();
    let done = false;
    stream.write(Buffer.alloc(4096), () => (done = true));
    await new Promise((resolve) => setTimeout(resolve, 5));
    expect(done).toBe(false);
    expect(hostStream).not.toBeNull();
    const reader = hostStream!;
    reader.resume();
    await new Promise((resolve) => setTimeout(resolve, 5));
    expect(done).toBe(true);
  });

  it('resets the peer stream on destroy and ends every stream when the session goes', async () => {
    const hostStreams: MuxStream[] = [];
    const { client, host } = linkedSessions({ onStream: (s) => hostStreams.push(s) });
    const a = client.openStream();
    const b = client.openStream();
    await new Promise((resolve) => setImmediate(resolve));
    expect(hostStreams.map((s) => s.id)).toEqual([1, 3]);
    const hostError = new Promise<Error>((resolve) => hostStreams[0]!.once('error', resolve));
    hostStreams[1]!.on('error', () => {});
    a.on('error', () => {});
    a.destroy(new Error('client gave up'));
    expect((await hostError).message).toBe('client gave up');
    const bError = new Promise<Error>((resolve) => b.once('error', resolve));
    client.destroy(new Error('relay gone'));
    expect((await bError).message).toBe('relay gone');
    host.destroy();
    expect(host.streamCount).toBe(0);
  });

  it('refuses a stream that writes past the granted window', async () => {
    const hostStreams: MuxStream[] = [];
    const host = new MuxSession({
      role: 'host',
      initialWindowBytes: 16,
      sendFrame: () => {},
      onStream: (s) => hostStreams.push(s),
    });
    host.handleFrame(FRAME_OPEN, 1, Buffer.alloc(0));
    const error = new Promise<Error>((resolve) => hostStreams[0]!.once('error', resolve));
    host.handleFrame(FRAME_DATA, 1, Buffer.alloc(17));
    expect((await error).message).toContain('flow control window');
    host.handleFrame(FRAME_OPEN, 2, Buffer.alloc(0));
    expect(host.streamCount).toBe(0);
  });

  it('keeps only the charged bytes of a stalled stream, not the whole messages they came in', async () => {
    const streams = new Map<number, MuxStream>();
    const host = new MuxSession({ role: 'host', sendFrame: () => {}, onStream: (s) => streams.set(s.id, s) });
    for (const id of [1, 3, 5]) host.handleFrame(FRAME_OPEN, id, Buffer.alloc(0));
    const neverRead = streams.get(1)!;
    const paused = streams.get(3)!;
    const moving = streams.get(5)!;
    // A reader that took nothing yet: what arrives goes into the stream's own read buffer.
    paused.read(0);
    let movedBytes = 0;
    moving.on('data', (chunk: Buffer) => (movedBytes += chunk.length));
    await new Promise((resolve) => setImmediate(resolve));

    const messages: Buffer[] = [];
    for (let i = 0; i < 100; i += 1) {
      const message = Buffer.concat([
        encodeFrame('host', FRAME_DATA, 9, 1, Buffer.from([i])),
        encodeFrame('host', FRAME_DATA, 9, 3, Buffer.from([i])),
        ...Array.from({ length: 3 }, () => encodeFrame('host', FRAME_DATA, 9, 5, Buffer.alloc(64 * 1024))),
      ]);
      messages.push(message);
      for (const frame of decodeFrames('host', message)) host.handleFrame(frame.type, frame.stream, frame.payload);
    }
    expect(movedBytes).toBe(100 * 3 * 64 * 1024);

    const messageBuffers = new Set(messages.map((m) => m.buffer));
    for (const stalled of [neverRead, paused]) {
      const chunks: Buffer[] = [];
      stalled.on('data', (chunk: Buffer) => chunks.push(chunk));
      await new Promise((resolve) => setImmediate(resolve));
      expect(Buffer.concat(chunks)).toEqual(Buffer.from(Array.from({ length: 100 }, (_, i) => i)));
      const held = new Set(chunks.map((c) => c.buffer));
      expect([...held].filter((b) => messageBuffers.has(b))).toEqual([]);
      expect([...held].reduce((sum, b) => sum + b.byteLength, 0)).toBe(100);
    }
  });
});

describe('relay addresses', () => {
  it('accepts workers.dev origins and the Cloudflare address with its key', () => {
    const key = newRelayKey();
    expect(parseRelayUrl('https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev/', false)).toMatchObject({
      url: 'https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev',
      port: 443,
      secure: true,
    });
    const endpoint = { url: 'https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev', accessKey: key };
    expect(parseCloudflareAddress(`  ${formatCloudflareAddress(endpoint)} `, false)).toEqual(endpoint);
    for (const bad of [
      'http://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev',
      'https://evil.example.com',
      'https://a.b.c.workers.dev',
      'https://-a.alice.workers.dev',
      'https://x.alice.workers.dev/path',
      'https://u:p@x.alice.workers.dev',
      'http://localhost:8787',
    ]) {
      expect(parseRelayUrl(bad, false)).toBeNull();
    }
    expect(parseRelayUrl('http://localhost:8787', true)).toMatchObject({
      host: 'localhost',
      port: 8787,
      secure: false,
    });
    expect(parseCloudflareAddress('https://x.alice.workers.dev/#k=short', false)).toBeNull();
    expect(parseCloudflareAddress('https://x.alice.workers.dev/', false)).toBeNull();
  });

  it('maps relay upgrade answers to what they mean', () => {
    expect(classifyRelayError(new WebSocketUpgradeError(401, 'x', '')).kind).toBe('unauthorized');
    expect(classifyRelayError(new WebSocketUpgradeError(429, 'x', '')).kind).toBe('limit');
    expect(classifyRelayError(new WebSocketUpgradeError(503, 'x', 'error code: 1027')).kind).toBe('limit');
    expect(classifyRelayError(new WebSocketUpgradeError(404, 'x', '')).kind).toBe('offline');
    expect(classifyRelayError(new Error('ECONNRESET')).kind).toBe('network');
  });
});

describe('relay Worker', () => {
  it('ships the source of relay.mjs (run scripts/generate-relay-source.ts after changing it)', () => {
    const file = readFileSync(new URL('../src/remote/relay/worker/relay.mjs', import.meta.url), 'utf8');
    expect(RELAY_SOURCE).toBe(file);
    const generated = readFileSync(new URL('../src/remote/relay/worker/relay-source.ts', import.meta.url), 'utf8');
    expect(generated).toBe(relaySourceModule(file));
  });

  it('closes a leg that sends a message over 1 MiB, over 256 frames, an oversized frame, or a type it never sends', async () => {
    const { durable, socket } = await relayObject();
    const data = (count: number, bytes: number): Buffer =>
      Buffer.concat(Array.from({ length: count }, () => encodeFrame('client', FRAME_DATA, 0, 1, Buffer.alloc(bytes))));
    const fromClient = async (message: Buffer): Promise<{ host: DoSocket; client: DoSocket }> => {
      const host = socket('host');
      const client = socket('c:7');
      await durable.webSocketMessage(client, toArrayBuffer(message));
      return { host, client };
    };

    // 256 frames in exactly 1 MiB pass, and the host gets them with the conn put in: 1 MiB + 256 * 4 bytes.
    const full = await fromClient(data(256, 4087));
    expect(full.client.closed).toBeNull();
    expect(full.host.sent.map((m) => m.length)).toEqual([1024 * 1024 + 1024]);
    const forwarded = decodeFrames('host', Buffer.from(full.host.sent[0]!));
    expect(forwarded).toHaveLength(256);
    expect(forwarded.every((f) => f.conn === 7 && f.payload.length === 4087)).toBe(true);

    expect(
      (await fromClient(Buffer.concat([data(1, 4087), Buffer.alloc(1024 * 1024 - 4096 + 1)]))).client.closed?.code,
    ).toBe(1009);
    const tooBig = await fromClient(Buffer.alloc(1024 * 1024 + 1));
    expect(tooBig.client.closed?.code).toBe(1009);
    expect(tooBig.host.sent).toEqual([]);
    for (const bad of [
      Buffer.concat(Array.from({ length: 257 }, () => encodeFrame('client', FRAME_WINDOW, 0, 1, Buffer.alloc(4)))),
      encodeFrame('client', FRAME_DATA, 0, 1, Buffer.alloc(64 * 1024 + 1)),
      encodeFrame('client', FRAME_RESET, 0, 1, Buffer.alloc(257)),
      encodeFrame('client', FRAME_WINDOW, 0, 1, Buffer.alloc(3)),
      encodeFrame('client', FRAME_OPEN, 0, 1, Buffer.alloc(1)),
      encodeFrame('client', 6, 0, 0, Buffer.from('{"ip":"x"}')),
      encodeFrame('client', 7, 0, 0),
    ]) {
      const result = await fromClient(bad);
      expect(result.client.closed?.code).toBe(1002);
      expect(result.host.sent).toEqual([]);
    }

    const fromHost = async (message: Buffer): Promise<{ host: DoSocket; client: DoSocket }> => {
      const host = socket('host');
      const client = socket('c:7');
      await durable.webSocketMessage(host, toArrayBuffer(message));
      return { host, client };
    };
    const good = await fromHost(encodeFrame('host', FRAME_DATA, 7, 1, Buffer.from('hi')));
    expect(good.host.closed).toBeNull();
    expect(decodeFrames('client', Buffer.from(good.client.sent[0]!))[0]!.payload.toString()).toBe('hi');
    expect((await fromHost(Buffer.alloc(1024 * 1024 + 1))).host.closed?.code).toBe(1009);
    for (const bad of [
      encodeFrame('host', FRAME_OPEN, 7, 1),
      encodeFrame('host', 6, 7, 0, Buffer.from('{"ip":"x"}')),
      encodeFrame('host', 7, 7, 0, Buffer.alloc(1)),
      encodeFrame('host', FRAME_DATA, 7, 1, Buffer.alloc(64 * 1024 + 1)),
      Buffer.concat(Array.from({ length: 257 }, () => encodeFrame('host', FRAME_WINDOW, 7, 1, Buffer.alloc(4)))),
    ]) {
      const result = await fromHost(bad);
      expect(result.host.closed?.code).toBe(1002);
      expect(result.client.sent).toEqual([]);
    }
  });

  it('sends a conn its frames, then closes it, when one host message holds both, in either order', async () => {
    const { durable, socket } = await relayObject();
    for (const closeFirst of [false, true]) {
      const host = socket('host');
      const seven = socket('c:7');
      const eight = socket('c:8');
      const close = encodeFrame('host', FRAME_CONN_CLOSE, 7, 0);
      const data = encodeFrame('host', FRAME_DATA, 7, 1, Buffer.from('bye'));
      const other = encodeFrame('host', FRAME_DATA, 8, 1, Buffer.from('other'));
      await durable.webSocketMessage(
        host,
        toArrayBuffer(Buffer.concat(closeFirst ? [close, data, other] : [data, close, other])),
      );
      expect(host.closed).toBeNull();
      expect(
        seven.sent.flatMap((m) =>
          decodeFrames('client', Buffer.from(m)).map((f) => [f.type, f.stream, f.payload.toString()]),
        ),
      ).toEqual([[FRAME_DATA, 1, 'bye']]);
      expect(seven.closed?.code).toBe(1000);
      expect(
        eight.sent.flatMap((m) => decodeFrames('client', Buffer.from(m)).map((f) => f.payload.toString())),
      ).toEqual(['other']);
      expect(eight.closed).toBeNull();
    }
  });

  it('reads relay sockets with the relay message cap: 1 MiB to a client, 1 MiB + 1 KiB to the host', async () => {
    const server = http.createServer();
    const upgraded = new Set<Duplex>();
    server.on('upgrade', (req: http.IncomingMessage, sock: Duplex, head: Buffer) => {
      upgraded.add(sock);
      const ws = acceptWebSocketUpgrade(req, sock, head, NO_KEEPALIVE);
      if (ws === null) return;
      const limit = req.url === '/v1/host' ? 1024 * 1024 + 1024 : 1024 * 1024;
      ws.send(Buffer.alloc(limit));
      ws.send(Buffer.alloc(limit + 1));
      // A reader without the cap takes both and sees this close instead of 1009.
      ws.close(1000, 'done');
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => {
      for (const sock of upgraded) sock.destroy();
      return new Promise<void>((resolve) => server.close(() => resolve()));
    });
    const url = `http://127.0.0.1:${String((server.address() as net.AddressInfo).port)}`;
    for (const path of ['/v1/host', '/v1/connect']) {
      const ws = await connectRelaySocket({
        url,
        path,
        headers: {},
        allowInsecure: true,
        timeoutMs: 2_000,
        wsOptions: NO_KEEPALIVE,
      });
      const sizes: number[] = [];
      ws.on('message', (message) => sizes.push(message.length));
      const closed = new Promise<number>((resolve) => ws.once('close', (c) => resolve(c)));
      ws.start();
      const code = await closed;
      expect(code).toBe(1009);
      expect(sizes).toEqual([path === '/v1/host' ? 1024 * 1024 + 1024 : 1024 * 1024]);
    }
  });

  it('serves the info page, and turns away bad paths, plain requests, other protocols and wrong keys', async () => {
    const keys = { hostKey: newRelayKey(), accessKey: newRelayKey() };
    const relay = await startFakeRelay(keys);
    cleanups.push(() => relay.close());
    const info = await fetch(`${relay.url}/`);
    expect(info.status).toBe(200);
    expect(await info.text()).toContain('This is a Portato relay.');
    expect((await fetch(`${relay.url}/nope`)).status).toBe(404);
    expect((await fetch(`${relay.url}/v1/connect`)).status).toBe(426);

    const { connectRelaySocket } = await import('../src/remote/relay/connect.js');
    const base = { url: relay.url, allowInsecure: true, timeoutMs: 2_000, wsOptions: NO_KEEPALIVE };
    await expect(
      connectRelaySocket({ ...base, path: '/v1/host', headers: { Authorization: `Bearer ${keys.accessKey}` } }),
    ).rejects.toMatchObject({ kind: 'unauthorized', statusCode: 401 });
    await expect(
      connectRelaySocket({ ...base, path: '/v1/connect', headers: { 'x-portato-relay-key': keys.hostKey } }),
    ).rejects.toMatchObject({ kind: 'unauthorized' });
    await expect(
      connectRelaySocket({
        ...base,
        path: '/v1/connect',
        headers: { 'x-portato-relay-key': keys.accessKey, 'x-portato-relay-protocol': '2' },
      }),
    ).rejects.toMatchObject({ kind: 'protocol', statusCode: 400 });
    expect(relay.socketCount()).toBe(0);
  });
});

describe('relay dialer', () => {
  const endpoint: RelayEndpoint = {
    url: 'https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev',
    accessKey: newRelayKey(),
  };

  /** A relay that answers an upgrade only when the test says so. */
  function heldRelay(): {
    calls: Array<{ opts: RelaySocketOptions; answer: () => void }>;
    connectSocket: RelaySocketConnector;
  } {
    const calls: Array<{ opts: RelaySocketOptions; answer: () => void }> = [];
    const connectSocket: RelaySocketConnector = (opts) =>
      new Promise<RemoteWebSocket>((resolve) => {
        const answer = (): void => {
          const wire = new Duplex({ read() {}, write: (_chunk, _encoding, callback) => callback() });
          resolve(new RemoteWebSocket(wire, true, NO_KEEPALIVE, undefined, true));
        };
        calls.push({ opts, answer });
      });
    return { calls, connectSocket };
  }

  function track<T>(promise: Promise<T>): { result: T | Error | null } {
    const state: { result: T | Error | null } = { result: null };
    promise.then(
      (value) => (state.result = value),
      (err: unknown) => (state.result = err instanceof Error ? err : new Error(String(err))),
    );
    return state;
  }

  it('lets each caller of a shared relay upgrade give up at its own deadline without ending it for the others', async () => {
    vi.useFakeTimers();
    const relay = heldRelay();
    const dialer = new RelayDialer({ allowInsecure: () => false, connectSocket: relay.connectSocket });
    cleanups.push(() => dialer.close());
    const patient = track(dialer.openStream(endpoint, 0));
    const hurried = track(dialer.openStream(endpoint, 300));
    expect(relay.calls).toHaveLength(1);
    expect(relay.calls[0]!.opts.timeoutMs).toBe(10_000);
    await vi.advanceTimersByTimeAsync(299);
    expect(hurried.result).toBeNull();
    await vi.advanceTimersByTimeAsync(1);
    expect((hurried.result as Error).message).toBe('Relay connection timed out after 300 ms');
    expect(relay.calls[0]!.opts.signal?.aborted).toBe(false);
    relay.calls[0]!.answer();
    await vi.advanceTimersByTimeAsync(0);
    expect(patient.result).toBeInstanceOf(Duplex);
    (patient.result as Duplex).destroy();
    expect(relay.calls).toHaveLength(1);
  });

  it('drops a relay upgrade that has not answered in 10 s, so the next call starts a fresh one', async () => {
    vi.useFakeTimers();
    const relay = heldRelay();
    const dialer = new RelayDialer({ allowInsecure: () => false, connectSocket: relay.connectSocket });
    cleanups.push(() => dialer.close());
    const first = track(dialer.openStream(endpoint, 0));
    await vi.advanceTimersByTimeAsync(9_999);
    expect(first.result).toBeNull();
    await vi.advanceTimersByTimeAsync(1);
    expect((first.result as Error).message).toBe('The relay did not answer within 10000 ms');
    expect(relay.calls[0]!.opts.signal?.aborted).toBe(true);
    expect(dialer.sessionCount).toBe(0);
    const second = track(dialer.openStream(endpoint, 0));
    expect(relay.calls).toHaveLength(2);
    relay.calls[1]!.answer();
    await vi.advanceTimersByTimeAsync(0);
    expect(second.result).toBeInstanceOf(Duplex);
    (second.result as Duplex).destroy();
  });

  it('does not try direct again after a refusal when the relay fails', async () => {
    let tries = 0;
    const dialer = createRemoteDialer({
      isNearby: () => true,
      relay: { openStream: () => Promise.reject(new RelayConnectError('limit', 'Over the limit')), close: () => {} },
      connectDirect: () => {
        tries += 1;
        return Promise.reject(new Error('connect ECONNREFUSED'));
      },
    });
    await expect(
      dialer.connect({ hostId: 'h', host: '127.0.0.1', port: 9, relay: endpoint }, 5_000, () =>
        Promise.reject(new Error('unused')),
      ),
    ).rejects.toThrow('Over the limit');
    expect(tries).toBe(1);
  });

  it('tries direct when the cache picked the relay, Bonjour does not see the host, and the relay now fails', async () => {
    vi.useFakeTimers();
    const pipe = (): Duplex => new Duplex({ read() {}, write: (_chunk, _encoding, callback) => callback() });
    for (const timeoutMs of [5_000, 0]) {
      let back = false;
      let tries = 0;
      const dialer = createRemoteDialer({
        isNearby: () => false,
        relay: {
          openStream: () =>
            back
              ? Promise.reject(new RelayConnectError('network', 'Relay connection closed'))
              : Promise.resolve(pipe()),
          close: () => {},
        },
        connectDirect: () => {
          tries += 1;
          return back ? Promise.resolve(pipe()) : Promise.reject(new Error('connect ECONNREFUSED'));
        },
      });
      const route = { hostId: 'h', host: '192.168.1.20', port: 7878, relay: endpoint };
      const secure = (stream: Duplex, path: string): Promise<string> => {
        stream.destroy();
        return Promise.resolve(path);
      };
      await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('relay');
      expect(dialer.pathOf('h')).toBe('relay');
      back = true;
      await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('direct');
      expect(dialer.pathOf('h')).toBe('direct');
      expect(tries).toBe(2);
      dialer.close();
    }
  });

  it('gives a direct try skipped for a cached relay only the probe time when the relay fails, with or without a deadline', async () => {
    vi.useFakeTimers();
    const pipe = (): Duplex => new Duplex({ read() {}, write: (_chunk, _encoding, callback) => callback() });
    /** An address that drops packets: the try ends only at its own deadline or on abort. */
    const dropping: DirectConnector = (_host, _port, timeoutMs, signal) =>
      new Promise<Duplex>((_resolve, reject) => {
        const timer =
          timeoutMs > 0 ? setTimeout(() => reject(new Error('Direct connection timed out')), timeoutMs) : null;
        signal?.addEventListener(
          'abort',
          () => {
            if (timer !== null) clearTimeout(timer);
            reject(new Error('Connection aborted'));
          },
          { once: true },
        );
      });
    for (const timeoutMs of [0, 10_000]) {
      let back = false;
      const dialer = createRemoteDialer({
        isNearby: () => false,
        relay: {
          openStream: () =>
            back
              ? Promise.reject(new RelayConnectError('network', 'Relay connection closed'))
              : Promise.resolve(pipe()),
          close: () => {},
        },
        connectDirect: (host, port, ms, signal) =>
          back ? dropping(host, port, ms, signal) : Promise.reject(new Error('connect ECONNREFUSED')),
      });
      const route = { hostId: 'h', host: '192.168.1.20', port: 7878, relay: endpoint };
      const secure = (stream: Duplex, path: string): Promise<string> => {
        stream.destroy();
        return Promise.resolve(path);
      };
      await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('relay');
      back = true;
      const dial = track(dialer.connect(route, timeoutMs, secure));
      await vi.advanceTimersByTimeAsync(DIRECT_PROBE_MS - 1);
      expect([timeoutMs, dial.result]).toEqual([timeoutMs, null]);
      await vi.advanceTimersByTimeAsync(1);
      expect([timeoutMs, (dial.result as Error | null)?.message]).toEqual([timeoutMs, 'Relay connection closed']);
      expect(dialer.pathOf('h')).toBeNull();
      dialer.close();
    }
  });

  it('probes direct once a minute after the last direct try while the cached relay keeps working and Bonjour does not see the host', async () => {
    vi.useFakeTimers();
    const pipe = (): Duplex => new Duplex({ read() {}, write: (_chunk, _encoding, callback) => callback() });
    const pollMs = 10_000;
    for (const timeoutMs of [5_000, 0]) {
      const startedAt = Date.now();
      let reachable = false;
      const directTries: number[] = [];
      const relayOpens: number[] = [];
      const dialer = createRemoteDialer({
        isNearby: () => false,
        relay: {
          openStream: () => {
            relayOpens.push(Date.now() - startedAt);
            return Promise.resolve(pipe());
          },
          close: () => {},
        },
        connectDirect: (_host, _port, _ms, signal) => {
          directTries.push(Date.now() - startedAt);
          if (reachable) return Promise.resolve(pipe());
          // The Mac is away and its saved address drops packets: only the probe cap ends the try.
          return new Promise<Duplex>((_resolve, reject) =>
            signal?.addEventListener('abort', () => reject(new Error('Connection aborted')), { once: true }),
          );
        },
      });
      const route = { hostId: 'h', host: '192.168.1.20', port: 7878, relay: endpoint };
      const secure = (stream: Duplex, path: string): Promise<string> => {
        stream.destroy();
        return Promise.resolve(path);
      };
      const paths: Array<string | Error | null> = [];
      for (let poll = 0; poll < 20; poll += 1) {
        if (poll === 13) reachable = true;
        const dial = track(dialer.connect(route, timeoutMs, secure));
        await vi.advanceTimersByTimeAsync(pollMs);
        paths.push(dial.result);
      }
      expect([timeoutMs, directTries]).toEqual([
        timeoutMs,
        [0, PATH_CACHE_MS, 2 * PATH_CACHE_MS, 3 * PATH_CACHE_MS, 3 * PATH_CACHE_MS + pollMs],
      ]);
      expect([timeoutMs, relayOpens.filter((at) => at % pollMs !== 0)]).toEqual([
        timeoutMs,
        [DIRECT_PROBE_MS, PATH_CACHE_MS + DIRECT_PROBE_MS, 2 * PATH_CACHE_MS + DIRECT_PROBE_MS],
      ]);
      expect([timeoutMs, paths]).toEqual([timeoutMs, [...Array<string>(18).fill('relay'), 'direct', 'direct']]);
      expect([timeoutMs, dialer.pathOf('h'), vi.getTimerCount()]).toEqual([timeoutMs, 'direct', 0]);
      dialer.close();
    }
  });

  it('probes direct at the next dial after the wall clock steps back, then once a minute again', async () => {
    vi.useFakeTimers();
    const pipe = (): Duplex => new Duplex({ read() {}, write: (_chunk, _encoding, callback) => callback() });
    for (const timeoutMs of [5_000, 0]) {
      let poll = 0;
      const directTries: number[] = [];
      const dialer = createRemoteDialer({
        isNearby: () => false,
        relay: { openStream: () => Promise.resolve(pipe()), close: () => {} },
        connectDirect: (_host, _port, _ms, signal) => {
          directTries.push(poll);
          return new Promise<Duplex>((_resolve, reject) =>
            signal?.addEventListener('abort', () => reject(new Error('Connection aborted')), { once: true }),
          );
        },
      });
      const route = { hostId: 'h', host: '192.168.1.20', port: 7878, relay: endpoint };
      const secure = (stream: Duplex, path: string): Promise<string> => {
        stream.destroy();
        return Promise.resolve(path);
      };
      const paths: Array<string | Error | null> = [];
      for (poll = 0; poll < 14; poll += 1) {
        if (poll === 1) vi.setSystemTime(Date.now() - 3_600_000);
        const dial = track(dialer.connect(route, timeoutMs, secure));
        await vi.advanceTimersByTimeAsync(10_000);
        paths.push(dial.result);
      }
      expect([timeoutMs, directTries]).toEqual([timeoutMs, [0, 1, 7, 13]]);
      expect([timeoutMs, paths]).toEqual([timeoutMs, Array<string>(14).fill('relay')]);
      expect([timeoutMs, vi.getTimerCount()]).toEqual([timeoutMs, 0]);
      dialer.close();
    }
  });

  it('keeps the path of a later-started dial when an earlier dial through the relay ends after it', async () => {
    vi.useFakeTimers();
    const pipe = (): Duplex => new Duplex({ read() {}, write: (_chunk, _encoding, callback) => callback() });
    for (const timeoutMs of [5_000, 0]) {
      let reachable = false;
      let hold = false;
      const held: Array<{ resolve: (stream: Duplex) => void; reject: (err: Error) => void }> = [];
      const changes: Array<string | null> = [];
      const dialer = createRemoteDialer({
        isNearby: () => false,
        relay: {
          openStream: () =>
            hold ? new Promise<Duplex>((resolve, reject) => held.push({ resolve, reject })) : Promise.resolve(pipe()),
          close: () => {},
        },
        connectDirect: () => (reachable ? Promise.resolve(pipe()) : Promise.reject(new Error('connect ECONNREFUSED'))),
        onPathChange: (_hostId, path) => changes.push(path),
      });
      const route = { hostId: 'h', host: '192.168.1.20', port: 7878, relay: endpoint };
      const secure = (stream: Duplex, path: string): Promise<string> => {
        stream.destroy();
        return Promise.resolve(path);
      };
      const pinMismatch = (stream: Duplex): Promise<string> => {
        stream.destroy();
        return Promise.reject(new Error('Pin mismatch'));
      };
      await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('relay');
      await vi.advanceTimersByTimeAsync(30_000);
      await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('relay');
      await vi.advanceTimersByTimeAsync(PATH_CACHE_MS - 31_000);
      hold = true;
      const earlierWin = track(dialer.connect(route, timeoutMs, secure));
      const earlierLoss = track(dialer.connect(route, timeoutMs, pinMismatch));
      await vi.advanceTimersByTimeAsync(1_000);
      expect([timeoutMs, held.length]).toEqual([timeoutMs, 2]);
      reachable = true;
      hold = false;
      await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('direct');
      held[0]!.resolve(pipe());
      await vi.advanceTimersByTimeAsync(0);
      expect([timeoutMs, earlierWin.result, dialer.pathOf('h')]).toEqual([timeoutMs, 'relay', 'direct']);
      await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('direct');
      held[1]!.reject(new RelayConnectError('network', 'Relay connection closed'));
      await vi.advanceTimersByTimeAsync(0);
      expect([timeoutMs, (earlierLoss.result as Error | null)?.message, dialer.pathOf('h')]).toEqual([
        timeoutMs,
        'Relay connection closed',
        'direct',
      ]);
      await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('direct');
      expect([timeoutMs, changes, vi.getTimerCount()]).toEqual([timeoutMs, ['relay', 'direct'], 0]);
      dialer.close();
    }
  });

  it('keeps the direct path a probe finds, whether it ends before or after a relay dial that skipped direct while it ran', async () => {
    vi.useFakeTimers();
    const pipe = (): Duplex => new Duplex({ read() {}, write: (_chunk, _encoding, callback) => callback() });
    for (const timeoutMs of [5_000, 0]) {
      for (const first of ['relay', 'direct'] as const) {
        const run = [timeoutMs, first];
        let direct: 'refuse' | 'hold' | 'open' = 'refuse';
        let holdRelay = false;
        const heldRelays: Array<(stream: Duplex) => void> = [];
        const heldDirects: Array<(stream: Duplex) => void> = [];
        const dialer = createRemoteDialer({
          isNearby: () => false,
          relay: {
            openStream: () =>
              holdRelay ? new Promise<Duplex>((resolve) => heldRelays.push(resolve)) : Promise.resolve(pipe()),
            close: () => {},
          },
          connectDirect: () =>
            direct === 'refuse'
              ? Promise.reject(new Error('connect ECONNREFUSED'))
              : direct === 'hold'
                ? new Promise<Duplex>((resolve) => heldDirects.push(resolve))
                : Promise.resolve(pipe()),
        });
        const route = { hostId: 'h', host: '192.168.1.20', port: 7878, relay: endpoint };
        const secure = (stream: Duplex, path: string): Promise<string> => {
          stream.destroy();
          return Promise.resolve(path);
        };
        await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('relay');
        await vi.advanceTimersByTimeAsync(30_000);
        await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('relay');
        await vi.advanceTimersByTimeAsync(PATH_CACHE_MS - 30_000);
        direct = 'hold';
        holdRelay = first === 'direct';
        const probe = track(dialer.connect(route, timeoutMs, secure));
        const skipped = track(dialer.connect(route, timeoutMs, secure));
        await vi.advanceTimersByTimeAsync(0);
        expect([run, heldDirects.length, heldRelays.length]).toEqual([run, 1, first === 'direct' ? 1 : 0]);
        if (first === 'relay') {
          expect([run, skipped.result, probe.result]).toEqual([run, 'relay', null]);
          heldDirects[0]!(pipe());
          await vi.advanceTimersByTimeAsync(0);
          expect([run, probe.result]).toEqual([run, 'direct']);
        } else {
          heldDirects[0]!(pipe());
          await vi.advanceTimersByTimeAsync(0);
          expect([run, probe.result, skipped.result, dialer.pathOf('h')]).toEqual([run, 'direct', null, 'direct']);
          heldRelays[0]!(pipe());
          await vi.advanceTimersByTimeAsync(0);
          expect([run, skipped.result]).toEqual([run, 'relay']);
        }
        expect([run, dialer.pathOf('h')]).toEqual([run, 'direct']);
        direct = 'open';
        await expect(dialer.connect(route, timeoutMs, secure)).resolves.toBe('direct');
        expect([run, vi.getTimerCount()]).toEqual([run, 0]);
        dialer.close();
      }
    }
  });

  it('shows the relay path of an earlier dial that gets through after a later one gave up at its own abort or deadline', async () => {
    vi.useFakeTimers();
    for (const host of ['', '192.168.1.20']) {
      for (const giveUp of ['abort', 'deadline'] as const) {
        const run = [host, giveUp];
        const relay = heldRelay();
        const relayDialer = new RelayDialer({
          allowInsecure: () => false,
          connectSocket: relay.connectSocket,
          wsOptions: NO_KEEPALIVE,
        });
        const dialer = createRemoteDialer({
          isNearby: () => false,
          relay: relayDialer,
          connectDirect: () => Promise.reject(new Error('connect ECONNREFUSED')),
        });
        const route = { hostId: 'h', host, port: 7878, relay: endpoint };
        const secure = (stream: Duplex, path: string): Promise<string> => {
          stream.destroy();
          return Promise.resolve(path);
        };
        const earlier = track(dialer.connect(route, 0, secure));
        const abort = new AbortController();
        const later = track(
          giveUp === 'abort' ? dialer.connect(route, 0, secure, abort.signal) : dialer.connect(route, 2_000, secure),
        );
        await vi.advanceTimersByTimeAsync(0);
        expect([run, relay.calls.length]).toEqual([run, 1]);
        if (giveUp === 'abort') abort.abort();
        await vi.advanceTimersByTimeAsync(2_000);
        expect([run, (later.result as Error | null)?.message, dialer.pathOf('h')]).toEqual([
          run,
          giveUp === 'abort' ? 'Connection aborted' : 'Relay connection timed out after 2000 ms',
          null,
        ]);
        relay.calls[0]!.answer();
        await vi.advanceTimersByTimeAsync(0);
        expect([run, earlier.result, dialer.pathOf('h')]).toEqual([run, 'relay', 'relay']);
        dialer.close();
      }
    }
  });

  it('shows the relay path of an earlier dial that gets through after a later one gave up during its direct try after a relay failure', async () => {
    vi.useFakeTimers();
    const pipe = (): Duplex => new Duplex({ read() {}, write: (_chunk, _encoding, callback) => callback() });
    for (const giveUp of ['abort', 'deadline'] as const) {
      const run = [giveUp];
      let hold = false;
      const relays: Array<{ resolve: (stream: Duplex) => void; reject: (err: Error) => void }> = [];
      const directs: AbortSignal[] = [];
      const dialer = createRemoteDialer({
        isNearby: () => false,
        relay: {
          openStream: () =>
            hold ? new Promise<Duplex>((resolve, reject) => relays.push({ resolve, reject })) : Promise.resolve(pipe()),
          close: () => {},
        },
        connectDirect: (_host, _port, _timeoutMs, signal) => {
          if (!hold) return Promise.reject(new Error('connect ECONNREFUSED'));
          directs.push(signal!);
          return new Promise<Duplex>((_resolve, reject) =>
            signal!.addEventListener('abort', () => reject(new Error('Connection aborted')), { once: true }),
          );
        },
      });
      const route = { hostId: 'h', host: '192.168.1.20', port: 7878, relay: endpoint };
      const secure = (stream: Duplex, path: string): Promise<string> => {
        stream.destroy();
        return Promise.resolve(path);
      };
      await expect(dialer.connect(route, 0, secure)).resolves.toBe('relay');
      hold = true;
      const earlier = track(dialer.connect(route, 0, secure));
      const abort = new AbortController();
      const later = track(
        giveUp === 'abort' ? dialer.connect(route, 0, secure, abort.signal) : dialer.connect(route, 2_000, secure),
      );
      await vi.advanceTimersByTimeAsync(1_000);
      expect([run, relays.length, directs.length]).toEqual([run, 2, 0]);
      relays[1]!.reject(new RelayConnectError('network', 'Relay connection closed'));
      await vi.advanceTimersByTimeAsync(0);
      expect([run, directs.length, later.result]).toEqual([run, 1, null]);
      if (giveUp === 'abort') abort.abort();
      await vi.advanceTimersByTimeAsync(1_000);
      expect([run, directs[0]!.aborted, (later.result as Error | null)?.message]).toEqual([
        run,
        true,
        'Relay connection closed',
      ]);
      relays[0]!.resolve(pipe());
      await vi.advanceTimersByTimeAsync(0);
      expect([run, earlier.result, dialer.pathOf('h'), vi.getTimerCount()]).toEqual([run, 'relay', 'relay', 0]);
      dialer.close();
    }
  });

  it('gives the direct retry after a cut probe the relay setup time when the dial has no deadline', async () => {
    vi.useFakeTimers();
    const pipe = (): Duplex => new Duplex({ read() {}, write: (_chunk, _encoding, callback) => callback() });
    const direct: Duplex[] = [];
    const dialer = createRemoteDialer({
      isNearby: () => true,
      relay: {
        openStream: () => Promise.reject(new RelayConnectError('network', 'Relay connection closed')),
        close: () => {},
      },
      connectDirect: () => {
        const stream = pipe();
        direct.push(stream);
        return Promise.resolve(stream);
      },
    });
    cleanups.push(() => dialer.close());
    // A Mac whose kernel takes the TCP connection while its server never answers TLS: only a destroy ends the try.
    const silentTls = (stream: Duplex): Promise<never> =>
      new Promise((_resolve, reject) => stream.once('close', () => reject(new Error('closed'))));
    const dial = track(
      dialer.connect({ hostId: 'h', host: '192.168.1.20', port: 7878, relay: endpoint }, 0, silentTls),
    );
    await vi.advanceTimersByTimeAsync(DIRECT_PROBE_MS);
    expect([direct.length, direct[0]!.destroyed, direct[1]?.destroyed]).toEqual([2, true, false]);
    await vi.advanceTimersByTimeAsync(RELAY_SETUP_TIMEOUT_MS - 1);
    expect([dial.result, direct[1]!.destroyed]).toEqual([null, false]);
    await vi.advanceTimersByTimeAsync(1);
    expect([(dial.result as Error | null)?.message, direct[1]!.destroyed]).toEqual(['Relay connection closed', true]);
    expect([dialer.pathOf('h'), vi.getTimerCount()]).toEqual([null, 0]);
  });

  /** One end (`near`) of an in-memory link whose other end is a PQ TLS server that echoes what it reads. */
  function tlsPeer(cert: GeneratedSelfSignedCert): { near: Duplex; server: tls.TLSSocket } {
    const [near, far] = duplexPair();
    const server = new tls.TLSSocket(far, {
      isServer: true,
      secureContext: tls.createSecureContext({
        key: cert.keyPem,
        cert: cert.certPem,
        minVersion: 'TLSv1.3',
        maxVersion: 'TLSv1.3',
        ecdhCurve: 'X25519MLKEM768',
      }),
    });
    server.on('error', () => {});
    server.on('data', (chunk: Buffer) => server.write(chunk));
    cleanups.push(() => {
      server.destroy();
    });
    return { near, server };
  }

  it('gives a relay that upgrades but never answers TLS the relay setup time, then tries direct, with no deadline or a long one', async () => {
    vi.useFakeTimers();
    const cert = generateSelfSignedEcCert('Mac Studio');
    for (const timeoutMs of [0, 30_000]) {
      for (const directBack of [false, true]) {
        const run = [timeoutMs, directBack];
        const relay = heldRelay();
        const relayDialer = new RelayDialer({
          allowInsecure: () => false,
          connectSocket: relay.connectSocket,
          wsOptions: NO_KEEPALIVE,
        });
        const streams: Duplex[] = [];
        const peers: Duplex[] = [];
        let directTries = 0;
        const dialer = createRemoteDialer({
          isNearby: () => false,
          relay: {
            openStream: async (relayEndpoint, ms, signal) => {
              const stream = await relayDialer.openStream(relayEndpoint, ms, signal);
              streams.push(stream);
              return stream;
            },
            close: () => relayDialer.close(),
          },
          connectDirect: (_host, _port, _ms, signal) => {
            directTries += 1;
            if (directTries === 1) {
              return new Promise<Duplex>((_resolve, reject) =>
                signal?.addEventListener('abort', () => reject(new Error('Connection aborted')), { once: true }),
              );
            }
            if (!directBack) return Promise.reject(new Error('connect ECONNREFUSED'));
            const peer = tlsPeer(cert);
            peers.push(peer.near);
            return Promise.resolve(peer.near);
          },
        });
        const dial = track(
          openVerifiedPqTlsSocket({
            host: '192.168.1.20',
            port: 7878,
            timeoutMs,
            via: { dialer, hostId: 'h', relay: endpoint },
          }),
        );
        await vi.advanceTimersByTimeAsync(DIRECT_PROBE_MS + 4_000);
        expect([run, relay.calls.length]).toEqual([run, 1]);
        relay.calls[0]!.answer();
        await vi.advanceTimersByTimeAsync(RELAY_SETUP_TIMEOUT_MS - 4_000 - 1);
        expect([run, dial.result, streams.length, streams[0]?.destroyed]).toEqual([run, null, 1, false]);
        await vi.advanceTimersByTimeAsync(1);
        expect([run, streams[0]!.destroyed, directTries]).toEqual([run, true, 2]);
        if (directBack) {
          const dialed = dial.result as VerifiedPqTlsConnection;
          expect([run, dialed.path, dialer.pathOf('h')]).toEqual([run, 'direct', 'direct']);
          dialed.socket.destroy();
          await vi.advanceTimersByTimeAsync(0);
          expect([run, peers.map((peer) => peer.destroyed)]).toEqual([run, [true]]);
        } else {
          expect([run, (dial.result as Error).message, dialer.pathOf('h')]).toEqual([
            run,
            'PQ TLS connection timed out after 11000 ms',
            null,
          ]);
        }
        expect([run, relayDialer.sessionCount]).toEqual([run, 1]);
        await vi.advanceTimersByTimeAsync(RELAY_IDLE_MS + 5_000);
        expect([run, relayDialer.sessionCount, vi.getTimerCount()]).toEqual([run, 0, 0]);
        dialer.close();
      }
    }
  });

  it('leaves a relay stream with no deadline open past the relay setup time once TLS is up', async () => {
    vi.useFakeTimers();
    const peer = tlsPeer(generateSelfSignedEcCert('Mac Studio'));
    const dialer = createRemoteDialer({
      isNearby: () => false,
      relay: { openStream: () => Promise.resolve(peer.near), close: () => {} },
    });
    cleanups.push(() => dialer.close());
    const dial = track(
      openVerifiedPqTlsSocket({ host: '', port: 0, timeoutMs: 0, via: { dialer, hostId: 'h', relay: endpoint } }),
    );
    await vi.advanceTimersByTimeAsync(0);
    const dialed = dial.result as VerifiedPqTlsConnection;
    expect(dialed.path).toBe('relay');
    await vi.advanceTimersByTimeAsync(RELAY_SETUP_TIMEOUT_MS * 2);
    expect(dialed.socket.destroyed).toBe(false);
    const echoed = new Promise<Buffer>((resolve) => dialed.socket.once('data', resolve));
    dialed.socket.write('still here');
    await vi.advanceTimersByTimeAsync(0);
    expect((await echoed).toString()).toBe('still here');
    dialed.socket.destroy();
    await vi.advanceTimersByTimeAsync(0);
    expect([peer.near.destroyed, vi.getTimerCount()]).toEqual([true, 0]);
  });

  it('drops the socket of a relay upgrade that is aborted', async () => {
    const held: net.Socket[] = [];
    const silent = net.createServer((socket) => {
      held.push(socket);
      socket.resume();
    });
    await new Promise<void>((resolve) => silent.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => {
      for (const socket of held) socket.destroy();
      return new Promise<void>((resolve) => silent.close(() => resolve()));
    });
    const upgrade = new AbortController();
    const pending = connectRelaySocket({
      url: `http://127.0.0.1:${String((silent.address() as net.AddressInfo).port)}`,
      path: '/v1/connect',
      headers: {},
      allowInsecure: true,
      timeoutMs: 10_000,
      signal: upgrade.signal,
    });
    await vi.waitFor(() => expect(held).toHaveLength(1));
    const serverSideClosed = new Promise<void>((resolve) => held[0]!.once('close', () => resolve()));
    upgrade.abort();
    await expect(pending).rejects.toThrow('WebSocket connection aborted');
    await serverSideClosed;
  });

  it('ends a pending relay upgrade and its waiters on close', async () => {
    vi.useFakeTimers();
    const relay = heldRelay();
    const dialer = new RelayDialer({ allowInsecure: () => false, connectSocket: relay.connectSocket });
    const waiting = track(dialer.openStream(endpoint, 0));
    await vi.advanceTimersByTimeAsync(10);
    dialer.close();
    await vi.advanceTimersByTimeAsync(0);
    expect((waiting.result as Error).message).toBe('Relay dialer is closed');
    expect(relay.calls[0]!.opts.signal?.aborted).toBe(true);
    expect(dialer.sessionCount).toBe(0);
  });

  /** Relay sockets that open at once; the relay end of each reads nothing, a close included, until the test starts it. */
  function quietRelay(): {
    sockets: Array<{ client: RemoteWebSocket; relay: RemoteWebSocket; relayEnd: Duplex; messages: Buffer[] }>;
    connectSocket: RelaySocketConnector;
  } {
    const sockets: Array<{ client: RemoteWebSocket; relay: RemoteWebSocket; relayEnd: Duplex; messages: Buffer[] }> =
      [];
    const connectSocket: RelaySocketConnector = () => {
      const [near, relayEnd] = duplexPair();
      const relay = new RemoteWebSocket(relayEnd, false, NO_KEEPALIVE, undefined, true);
      const messages: Buffer[] = [];
      relay.on('message', (data) => {
        if (Buffer.isBuffer(data)) messages.push(data);
      });
      const client = new RemoteWebSocket(near, true, NO_KEEPALIVE, undefined, true);
      sockets.push({ client, relay, relayEnd, messages });
      return Promise.resolve(client);
    };
    return { sockets, connectSocket };
  }

  const dataSent = (messages: Buffer[]): string =>
    Buffer.concat(
      messages
        .flatMap((message) => decodeFrames('client', message))
        .filter((frame) => frame.type === FRAME_DATA)
        .map((frame) => Buffer.from(frame.payload)),
    ).toString('utf8');

  it("opens a new relay socket for a dial while the idle one waits for its close answer, and the new stream's bytes arrive", async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const relay = quietRelay();
    const dialer = new RelayDialer({ allowInsecure: () => false, connectSocket: relay.connectSocket, idleMs: 1_000 });
    cleanups.push(() => dialer.close());
    (await dialer.openStream(endpoint, 0)).destroy();
    await vi.advanceTimersByTimeAsync(1_000);
    expect(relay.sockets[0]!.client.readyState).toBe('closing');
    expect(dialer.sessionCount).toBe(0);

    const stream = await dialer.openStream(endpoint, 0);
    expect(relay.sockets).toHaveLength(2);
    relay.sockets[1]!.relay.start();
    stream.write('hello');
    await vi.advanceTimersByTimeAsync(10);
    await vi.waitFor(() => expect(dataSent(relay.sockets[1]!.messages)).toBe('hello'));
    expect(relay.sockets[0]!.client.readyState).toBe('closing');
    stream.destroy();
  });

  it("opens a new relay socket for a dial while the relay closes the old one, and the new stream's bytes arrive", async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const relay = quietRelay();
    const dialer = new RelayDialer({ allowInsecure: () => false, connectSocket: relay.connectSocket });
    cleanups.push(() => dialer.close());
    const first = await dialer.openStream(endpoint, 0);
    // A bare close frame (1001), with the relay's side of the socket left open: the close answer never completes.
    relay.sockets[0]!.relayEnd.write(Buffer.from([0x88, 0x02, 0x03, 0xe9]));
    await vi.waitFor(() => expect(relay.sockets[0]!.client.readyState).toBe('closing'));
    expect(dialer.sessionCount).toBe(1);

    const stream = await dialer.openStream(endpoint, 0);
    expect(relay.sockets).toHaveLength(2);
    relay.sockets[1]!.relay.start();
    stream.write('hello');
    await vi.advanceTimersByTimeAsync(10);
    await vi.waitFor(() => expect(dataSent(relay.sockets[1]!.messages)).toBe('hello'));
    first.destroy();
    stream.destroy();
  });

  /** A close frame from the relay, unmasked as a server sends it. */
  const relayCloseFrame = (code: number, reason: string): Buffer => {
    const payload = Buffer.concat([Buffer.from([code >> 8, code & 0xff]), Buffer.from(reason, 'utf8')]);
    return Buffer.concat([Buffer.from([0x88, payload.length]), payload]);
  };

  it.each([
    [CLOSE_HOST_OFFLINE, 'host offline', RELAY_HOST_OFFLINE_TEXT],
    [1001, '', 'Relay connection closed'],
  ] as const)(
    'fails the dial that opened a relay socket and the one waiting on it when a close (%i) came with the upgrade answer, and the next dial opens a new socket',
    async (code, reason, message) => {
      const answers: Array<(ws: RemoteWebSocket) => void> = [];
      const connectSocket: RelaySocketConnector = () =>
        new Promise<RemoteWebSocket>((resolve) => answers.push(resolve));
      const dialer = new RelayDialer({ allowInsecure: () => false, connectSocket });
      cleanups.push(() => dialer.close());
      const opener = track(dialer.openStream(endpoint, 0));
      const waiter = track(dialer.openStream(endpoint, 0));
      expect(answers).toHaveLength(1);
      // The relay's end stays open and reads nothing: the close answer never completes.
      const [near] = duplexPair();
      const ws = new RemoteWebSocket(near, true, NO_KEEPALIVE, relayCloseFrame(code, reason), true);
      answers[0]!(ws);
      await vi.waitFor(() => expect(opener.result).not.toBeNull());
      await vi.waitFor(() => expect(waiter.result).not.toBeNull());
      expect(opener.result).toBeInstanceOf(RelayConnectError);
      expect((opener.result as Error).message).toBe(message);
      expect(waiter.result).toBeInstanceOf(RelayConnectError);
      expect((waiter.result as Error).message).toBe(message);
      expect(ws.readyState).toBe('closed');
      expect(dialer.sessionCount).toBe(0);

      const next = track(dialer.openStream(endpoint, 0));
      expect(answers).toHaveLength(2);
      answers[1]!(new RemoteWebSocket(duplexPair()[0], true, NO_KEEPALIVE, undefined, true));
      await vi.waitFor(() => expect(next.result).toBeInstanceOf(Duplex));
      (next.result as Duplex).destroy();
    },
  );
});

describe('relay host connector', () => {
  it('opens the session for a CONN_OPEN that arrives in the same read as the 101 answer', async () => {
    const wsFrame = (payload: Buffer): Buffer => Buffer.concat([Buffer.from([0x82, payload.length]), payload]);
    const relaySide: net.Socket[] = [];
    const server = net.createServer((socket) => {
      relaySide.push(socket);
      socket.on('error', () => {});
      let request = Buffer.alloc(0);
      const onRequest = (chunk: Buffer): void => {
        request = Buffer.concat([request, chunk]);
        const end = request.indexOf('\r\n\r\n');
        if (end === -1) return;
        socket.off('data', onRequest);
        socket.resume();
        const keyLine = request
          .subarray(0, end)
          .toString('latin1')
          .split('\r\n')
          .find((line) => line.toLowerCase().startsWith('sec-websocket-key:'))!;
        const key = keyLine.slice(keyLine.indexOf(':') + 1).trim();
        const accept = createHash('sha1').update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`).digest('base64');
        const answer = `HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`;
        socket.write(
          Buffer.concat([
            Buffer.from(answer, 'latin1'),
            wsFrame(encodeFrame('host', FRAME_CONN_OPEN, 42, 0, Buffer.from('{"ip":"203.0.113.9"}'))),
          ]),
        );
      };
      socket.on('data', onRequest);
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => {
      for (const socket of relaySide) socket.destroy();
      return new Promise<void>((resolve) => server.close(() => resolve()));
    });
    const accepted: string[] = [];
    const connector = createRelayHostConnector({
      url: `http://127.0.0.1:${String((server.address() as net.AddressInfo).port)}`,
      hostKey: newRelayKey(),
      allowInsecure: true,
      acceptConnection: (stream, meta) => {
        accepted.push(meta.peerLabel);
        stream.destroy();
      },
      wsOptions: NO_KEEPALIVE,
    });
    cleanups.push(() => connector.stop());
    connector.start();
    await vi.waitFor(() => expect(connector.getStatus()).toBe('connected'));
    await vi.waitFor(() => expect(connector.connectionCount()).toBe(1));
    relaySide[0]!.write(wsFrame(encodeFrame('host', FRAME_OPEN, 42, 1)));
    await vi.waitFor(() => expect(accepted).toEqual(['203.0.113.9 through Cloudflare']));
  });
});

interface Chain {
  relay: FakeRelay;
  endpoint: RelayEndpoint;
  identity: HostIdentity;
  store: RemoteStore;
  gateway: RemoteGateway;
  gatewayPort: number;
  connector: RelayHostConnector;
  statuses: RelayHostStatus[];
  dialer: RemoteDialer;
  relayDialer: RelayDialer;
  route: (hostId: string | null) => RemoteRoute;
}

async function startChain(opts: { connectDirect?: DirectConnector; nearby?: boolean } = {}): Promise<Chain> {
  vi.stubEnv('MLX_REMOTE_RELAY_ALLOW_INSECURE', '1');
  const dir = await mkdtemp(join(tmpdir(), 'portato-relay-'));
  cleanups.push(() => rm(dir, { recursive: true, force: true }));
  const keys = { hostKey: newRelayKey(), accessKey: newRelayKey() };
  const relay = await startFakeRelay(keys);
  cleanups.push(() => relay.close());
  const endpoint: RelayEndpoint = { url: relay.url, accessKey: keys.accessKey };
  const identity = await loadOrCreateHostIdentity(join(dir, 'identity'), 'Mac Studio');
  const store = await openRemoteStore({ dir: join(dir, 'store'), secretBox: plainSecretBox() });
  const gateway = createRemoteGateway({
    identity,
    store,
    getMode: () => 'control',
    getHostName: () => 'Mac Studio',
    port: 0,
    host: '127.0.0.1',
    getInferenceTarget: () => null,
    wsOptions: NO_KEEPALIVE,
    getRelay: () => endpoint,
  });
  const { port: gatewayPort } = await gateway.start();
  cleanups.push(async () => {
    await gateway.stop();
    await store.flush();
  });
  const statuses: RelayHostStatus[] = [];
  const connector = createRelayHostConnector({
    url: relay.url,
    hostKey: keys.hostKey,
    allowInsecure: true,
    acceptConnection: (stream, meta) => gateway.acceptConnection(stream, meta),
    onStatus: (status) => statuses.push(status),
    wsOptions: NO_KEEPALIVE,
    backoffBaseMs: 5,
    backoffMaxMs: 20,
  });
  cleanups.push(() => connector.stop());
  connector.start();
  await vi.waitFor(() => expect(connector.getStatus()).toBe('connected'));
  const relayDialer = new RelayDialer({ allowInsecure: () => true, wsOptions: NO_KEEPALIVE, idleMs: 50 });
  const dialer = createRemoteDialer({
    isNearby: () => opts.nearby ?? false,
    relay: relayDialer,
    ...(opts.connectDirect !== undefined ? { connectDirect: opts.connectDirect } : {}),
    directProbeMs: 200,
  });
  cleanups.push(() => dialer.close());
  return {
    relay,
    endpoint,
    identity,
    store,
    gateway,
    gatewayPort,
    connector,
    statuses,
    dialer,
    relayDialer,
    route: (hostId) => ({ dialer, hostId, relay: endpoint }),
  };
}

const refuseDirect: DirectConnector = () => Promise.reject(new Error('connect ECONNREFUSED'));

describe('relay end to end (in-process Worker)', () => {
  it('asks to pair through the relay and labels the request with the relay-seen address', async () => {
    const chain = await startChain();
    const accepted = await requestRemotePairing({
      host: '',
      port: 0,
      deviceName: 'MacBook Air',
      requestSecret: randomBytes(16).toString('hex'),
      timeoutMs: 5_000,
      via: chain.route(null),
    });
    expect(accepted.hostId).toBe(chain.identity.hostId);
    const requests = chain.store.listPairRequests();
    expect(requests).toHaveLength(1);
    expect(requests[0]!.address).toBe('203.0.113.7 through Cloudflare');
  });

  it('pairs and pings through the relay, and the replies carry the relay', async () => {
    const chain = await startChain();
    const pairing = chain.store.startPairing({
      scope: 'control',
      hostId: chain.identity.hostId,
      hostName: 'Mac Studio',
      addresses: [],
      port: chain.gatewayPort,
      certFingerprint256: chain.identity.certFingerprint256,
      shortCode: chain.identity.shortCode,
    });
    const paired = await pairWithRemoteHost({
      host: '',
      port: 0,
      pin: pairing.pin,
      deviceName: 'MacBook Air',
      expectedShortCode: chain.identity.shortCode,
      timeoutMs: 5_000,
      via: chain.route(null),
    });
    expect(paired.path).toBe('relay');
    expect(paired.relay).toEqual(chain.endpoint);
    const ping = await pingRemoteHost({
      host: '',
      port: 0,
      certFingerprint256: paired.certFingerprint256,
      deviceToken: paired.deviceToken,
      labels: { name: 'MacBook Air', hostId: null },
      timeoutMs: 5_000,
      via: chain.route(paired.hostId),
    });
    expect(ping).toMatchObject({ ok: true, hostId: chain.identity.hostId, path: 'relay', relay: chain.endpoint });
    expect(chain.dialer.pathOf(paired.hostId)).toBe('relay');
  });

  it('goes direct when the host answers on its address, else through the relay, and caches the choice', async () => {
    let directTries = 0;
    const countingDirect: DirectConnector = (host, port, timeoutMs, signal) => {
      directTries += 1;
      return new Promise<Duplex>((resolve, reject) => {
        const socket = net.connect({ host, port });
        socket.once('connect', () => resolve(socket));
        socket.once('error', reject);
        signal?.addEventListener('abort', () => socket.destroy());
        void timeoutMs;
      });
    };
    const chain = await startChain({ connectDirect: countingDirect });
    const hostId = chain.identity.hostId;
    const direct = await openVerifiedPqTlsSocket({
      host: '127.0.0.1',
      port: chain.gatewayPort,
      timeoutMs: 5_000,
      via: chain.route(hostId),
    });
    expect(direct.path).toBe('direct');
    direct.socket.destroy();

    const chainOffline = await startChain({ connectDirect: refuseDirect });
    const viaRelay = await openVerifiedPqTlsSocket({
      host: '127.0.0.1',
      port: 1,
      timeoutMs: 5_000,
      via: chainOffline.route(hostId),
    });
    expect(viaRelay.path).toBe('relay');
    viaRelay.socket.destroy();
    expect(chainOffline.dialer.pathOf(hostId)).toBe('relay');
    expect(directTries).toBe(1);
  });

  it('falls back to the relay when the saved address is another TLS service, and caches only the verified path', async () => {
    const other = generateSelfSignedEcCert('Another service');
    const stranger = tls.createServer(
      { key: other.keyPem, cert: other.certPem, minVersion: 'TLSv1.3', ecdhCurve: 'X25519MLKEM768' },
      (socket) => socket.end(),
    );
    await new Promise<void>((resolve) => stranger.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => new Promise<void>((resolve) => stranger.close(() => resolve())));
    const strangerPort = (stranger.address() as net.AddressInfo).port;
    let directTries = 0;
    const tcp: DirectConnector = (host, port) => {
      directTries += 1;
      return new Promise<Duplex>((resolve, reject) => {
        const socket = net.connect({ host, port });
        socket.once('connect', () => resolve(socket));
        socket.once('error', reject);
      });
    };
    const chain = await startChain({ connectDirect: tcp });
    const hostId = chain.identity.hostId;
    const dial = () =>
      openVerifiedPqTlsSocket({
        host: '127.0.0.1',
        port: strangerPort,
        expectedFingerprint256: chain.identity.certFingerprint256,
        timeoutMs: 5_000,
        via: chain.route(hostId),
      });
    const first = await dial();
    expect(first.path).toBe('relay');
    expect(first.fingerprint256).toBe(chain.identity.certFingerprint256);
    first.socket.destroy();
    expect(chain.dialer.pathOf(hostId)).toBe('relay');
    expect(directTries).toBe(1);

    const second = await dial();
    expect(second.path).toBe('relay');
    second.socket.destroy();
    expect(directTries).toBe(1);
  });

  it('leaves the relay its time when Bonjour sees the host but its address never answers', async () => {
    const held: net.Socket[] = [];
    const silent = net.createServer((socket) => held.push(socket));
    await new Promise<void>((resolve) => silent.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => {
      for (const socket of held) socket.destroy();
      return new Promise<void>((resolve) => silent.close(() => resolve()));
    });
    const silentPort = (silent.address() as net.AddressInfo).port;
    // Packets to the port are dropped: the connect only ends at its own timeout or when it is aborted.
    const dropped: DirectConnector = (_host, _port, timeoutMs, signal) =>
      new Promise<Duplex>((_resolve, reject) => {
        if (timeoutMs > 0) setTimeout(() => reject(new Error('Direct connection timed out')), timeoutMs).unref();
        signal?.addEventListener('abort', () => reject(new Error('Connection aborted')), { once: true });
      });
    for (const connectDirect of [undefined, dropped]) {
      const chain = await startChain({ nearby: true, ...(connectDirect !== undefined ? { connectDirect } : {}) });
      const startedAt = Date.now();
      const dialed = await openVerifiedPqTlsSocket({
        host: '127.0.0.1',
        port: silentPort,
        expectedFingerprint256: chain.identity.certFingerprint256,
        timeoutMs: 3_000,
        via: chain.route(chain.identity.hostId),
      });
      expect(dialed.path).toBe('relay');
      expect(Date.now() - startedAt).toBeLessThan(3_000);
      dialed.socket.destroy();
    }
    expect(held.length).toBeGreaterThan(0);
  });

  it('goes direct after all when the direct try was only slow and the relay fails', async () => {
    const chain = await startChain({ nearby: true });
    const conns: net.Socket[] = [];
    // Answers TLS 600 ms late, past the chain's 200 ms direct cap.
    const slow = net.createServer((client) => {
      conns.push(client);
      client.pause();
      client.on('error', () => {});
      const timer = setTimeout(() => {
        const upstream = net.connect(chain.gatewayPort, '127.0.0.1', () => {
          client.pipe(upstream);
          upstream.pipe(client);
          client.resume();
        });
        upstream.on('error', () => client.destroy());
        client.once('close', () => upstream.destroy());
      }, 600);
      client.once('close', () => clearTimeout(timer));
    });
    await new Promise<void>((resolve) => slow.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => {
      for (const socket of conns) socket.destroy();
      return new Promise<void>((resolve) => slow.close(() => resolve()));
    });
    chain.relay.failUpgradesWith(429, 'daily-limit');
    const startedAt = Date.now();
    const dialed = await openVerifiedPqTlsSocket({
      host: '127.0.0.1',
      port: (slow.address() as net.AddressInfo).port,
      expectedFingerprint256: chain.identity.certFingerprint256,
      timeoutMs: 5_000,
      via: chain.route(chain.identity.hostId),
    });
    expect(dialed.path).toBe('direct');
    expect(Date.now() - startedAt).toBeLessThan(5_000);
    expect(chain.dialer.pathOf(chain.identity.hostId)).toBe('direct');
    expect(conns).toHaveLength(2);
    dialed.socket.destroy();
  });

  it('reports a host that is not connected to Cloudflare', async () => {
    const chain = await startChain({ connectDirect: refuseDirect });
    chain.connector.stop();
    await vi.waitFor(() => expect(chain.relay.socketCount('host')).toBe(0));
    await expect(
      openVerifiedPqTlsSocket({ host: '', port: 0, timeoutMs: 5_000, via: chain.route(null) }),
    ).rejects.toThrow(RELAY_HOST_OFFLINE_TEXT);
  });

  it('reconnects the host leg after Cloudflare drops it, and reports the daily limit', async () => {
    const chain = await startChain();
    chain.relay.failUpgradesWith(429, 'daily-limit');
    chain.relay.dropAll();
    await vi.waitFor(() => expect(chain.connector.getStatus()).toBe('limit'));
    chain.relay.failUpgradesWith(null);
    chain.connector.stop();
    chain.connector.start();
    await vi.waitFor(() => expect(chain.connector.getStatus()).toBe('connected'));
    expect(chain.statuses).toContain('reconnecting');
  });

  it('closes an idle client relay connection', async () => {
    const chain = await startChain();
    const verified = await openVerifiedPqTlsSocket({ host: '', port: 0, timeoutMs: 5_000, via: chain.route(null) });
    expect(chain.relayDialer.sessionCount).toBe(1);
    verified.socket.destroy();
    await vi.waitFor(() => expect(chain.relayDialer.sessionCount).toBe(0));
    expect(new RelayConnectError('offline', 'x').kind).toBe('offline');
  });
});
