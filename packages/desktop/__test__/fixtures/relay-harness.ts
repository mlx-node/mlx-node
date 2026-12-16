/**
 * Runs the relay Worker (`relay.mjs`) in this process behind a plain HTTP server, with small stand-ins for the
 * Workers runtime: `WebSocketPair`, a `Response` that allows 101, and a Durable Object state with hibernatable
 * WebSockets. Tests reach it over real TCP at `http://127.0.0.1:<port>` (an insecure dev relay).
 */

import { createHash } from 'node:crypto';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import type { Duplex } from 'node:stream';

import { acceptWebSocketUpgrade, type RemoteWebSocket } from '../../src/remote/ws.js';

const RELAY_MODULE_PATH = new URL('../../src/remote/relay/worker/relay.mjs', import.meta.url).href;

interface FakeResponseInit {
  status?: number;
  headers?: Record<string, string>;
  webSocket?: FakeWebSocket;
}

class FakeResponse {
  readonly status: number;
  readonly headers: Headers;
  readonly webSocket: FakeWebSocket | null;
  readonly bodyText: string;

  constructor(body: string | null, init: FakeResponseInit = {}) {
    this.status = init.status ?? 200;
    this.headers = new Headers(init.headers ?? {});
    this.webSocket = init.webSocket ?? null;
    this.bodyText = body ?? '';
  }
}

interface PairLink {
  node: RemoteWebSocket | null;
  queued: Array<{ kind: 'send'; data: Buffer } | { kind: 'close'; code: number; reason: string }>;
}

class FakeWebSocket {
  readyState = 1;
  attachment: unknown = null;
  /** Set when this end was accepted with ctx.acceptWebSocket. */
  hibernatable = false;
  link: PairLink;

  constructor(link: PairLink) {
    this.link = link;
  }

  accept(): void {}

  send(data: Uint8Array | ArrayBuffer | string): void {
    if (this.readyState !== 1) throw new Error('WebSocket is not open');
    const buf =
      typeof data === 'string'
        ? Buffer.from(data, 'utf8')
        : data instanceof ArrayBuffer
          ? Buffer.from(data)
          : Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    if (this.link.node === null) this.link.queued.push({ kind: 'send', data: Buffer.from(buf) });
    else this.link.node.send(Buffer.from(buf));
  }

  close(code = 1000, reason = ''): void {
    if (this.readyState >= 2) return;
    this.readyState = 2;
    if (this.link.node === null) this.link.queued.push({ kind: 'close', code, reason });
    else this.link.node.close(code, reason);
  }

  serializeAttachment(value: unknown): void {
    this.attachment = structuredClone(value);
  }

  deserializeAttachment(): unknown {
    return this.attachment;
  }
}

class FakeWebSocketPair {
  0: FakeWebSocket;
  1: FakeWebSocket;

  constructor() {
    const link: PairLink = { node: null, queued: [] };
    this[0] = new FakeWebSocket(link);
    this[1] = new FakeWebSocket(link);
  }
}

interface RelayDurableObjectLike {
  fetch(request: Request): Promise<FakeResponse>;
  webSocketMessage(ws: FakeWebSocket, message: ArrayBuffer | string): Promise<void>;
  webSocketClose(ws: FakeWebSocket, code: number, reason: string, wasClean: boolean): Promise<void>;
}

interface RelayModule {
  default: { fetch(request: Request, env: unknown): Promise<FakeResponse> };
  RelayDurableObject: new (ctx: unknown) => RelayDurableObjectLike;
}

export interface FakeRelay {
  url: string;
  port: number;
  /** Open host-leg and client-leg sockets the Durable Object holds. */
  socketCount(tag?: string): number;
  /** Ends every relay socket as if Cloudflare dropped it. */
  dropAll(): void;
  /** Answers every new upgrade with this HTTP status instead (null to stop). */
  failUpgradesWith(status: number | null, body?: string): void;
  /** What a deploy does: the Worker's key secrets become these SHA-256 hex digests. */
  setKeyHashes(hashes: { hostKeySha256: string; accessKeySha256: string }): void;
  close(): Promise<void>;
}

function sha256Hex(value: string): string {
  return createHash('sha256').update(value).digest('hex');
}

function writeHttpResponse(socket: Duplex, status: number, body: string): void {
  const payload = Buffer.from(body, 'utf8');
  socket.end(
    `HTTP/1.1 ${String(status)} X\r\nContent-Type: text/plain\r\nContent-Length: ${String(payload.length)}\r\nConnection: close\r\n\r\n${body}`,
  );
}

function toRequest(req: http.IncomingMessage, port: number): Request {
  const headers = new Headers();
  for (const [name, value] of Object.entries(req.headers)) {
    if (value === undefined) continue;
    headers.set(name, Array.isArray(value) ? value.join(', ') : value);
  }
  headers.set('cf-connecting-ip', '203.0.113.7');
  return new Request(`http://127.0.0.1:${String(port)}${req.url ?? '/'}`, { method: req.method ?? 'GET', headers });
}

/** `listenPort`: 0 for a free one. */
export async function startFakeRelay(
  keys: { hostKey: string; accessKey: string },
  listenPort = 0,
): Promise<FakeRelay> {
  const mod = (await import(/* @vite-ignore */ RELAY_MODULE_PATH)) as RelayModule;
  const sockets = new Map<FakeWebSocket, string[]>();
  const nodeSockets = new Set<RemoteWebSocket>();
  let failStatus: number | null = null;
  let failBody = '';

  const ctx = {
    acceptWebSocket(ws: FakeWebSocket, tags: string[] = []): void {
      ws.hibernatable = true;
      sockets.set(ws, [...tags]);
    },
    getWebSockets(tag?: string): FakeWebSocket[] {
      const out: FakeWebSocket[] = [];
      for (const [ws, tags] of sockets) {
        if (tag === undefined || tags.includes(tag)) out.push(ws);
      }
      return out;
    },
    getTags(ws: FakeWebSocket): string[] {
      return sockets.get(ws) ?? [];
    },
  };
  const durable = new mod.RelayDurableObject(ctx);
  const env = {
    HOST_KEY_SHA256: sha256Hex(keys.hostKey),
    ACCESS_KEY_SHA256: sha256Hex(keys.accessKey),
    RELAY: {
      idFromName: (name: string) => name,
      get: () => ({ fetch: (request: Request) => durable.fetch(request) }),
    },
  };

  const g = globalThis as Record<string, unknown>;
  const savedResponse = g.Response;
  const savedPair = g.WebSocketPair;
  g.Response = FakeResponse;
  g.WebSocketPair = FakeWebSocketPair;

  const server = http.createServer((req, res) => {
    void mod.default.fetch(toRequest(req, port), env).then((response) => {
      res.writeHead(response.status, Object.fromEntries(response.headers.entries()));
      res.end(response.bodyText);
    });
  });
  server.on('upgrade', (req: http.IncomingMessage, socket: Duplex, head: Buffer) => {
    if (failStatus !== null) {
      writeHttpResponse(socket, failStatus, failBody);
      return;
    }
    void mod.default.fetch(toRequest(req, port), env).then((response) => {
      if (response.status !== 101 || response.webSocket === null) {
        writeHttpResponse(socket, response.status, response.bodyText);
        return;
      }
      const node = acceptWebSocketUpgrade(req, socket, head, { pingIntervalMs: 0 });
      if (node === null) return;
      nodeSockets.add(node);
      const link = response.webSocket.link;
      const serverEnd = Array.from(sockets.keys()).find((ws) => ws.link === link) ?? null;
      link.node = node;
      for (const op of link.queued.splice(0)) {
        if (op.kind === 'send') node.send(op.data);
        else node.close(op.code, op.reason);
      }
      node.on('message', (data, isBinary) => {
        if (serverEnd === null || !serverEnd.hibernatable) return;
        const message =
          isBinary && Buffer.isBuffer(data)
            ? data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)
            : String(data);
        void durable.webSocketMessage(serverEnd, message as ArrayBuffer | string);
      });
      node.on('error', () => {});
      node.once('close', (code, reason) => {
        nodeSockets.delete(node);
        if (serverEnd === null) return;
        serverEnd.readyState = 3;
        void durable.webSocketClose(serverEnd, code, reason, true).finally(() => sockets.delete(serverEnd));
      });
    });
  });

  await new Promise<void>((resolve) => server.listen(listenPort, '127.0.0.1', resolve));
  const port = (server.address() as AddressInfo).port;

  return {
    url: `http://127.0.0.1:${String(port)}`,
    port,
    socketCount(tag?: string): number {
      return ctx.getWebSockets(tag).filter((ws) => ws.readyState === 1).length;
    },
    dropAll(): void {
      for (const node of Array.from(nodeSockets)) node.terminate();
    },
    failUpgradesWith(status: number | null, body = ''): void {
      failStatus = status;
      failBody = body;
    },
    setKeyHashes(hashes): void {
      env.HOST_KEY_SHA256 = hashes.hostKeySha256;
      env.ACCESS_KEY_SHA256 = hashes.accessKeySha256;
    },
    async close(): Promise<void> {
      for (const node of Array.from(nodeSockets)) node.terminate();
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
      g.Response = savedResponse;
      g.WebSocketPair = savedPair;
    },
  };
}
