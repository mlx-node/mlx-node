// Portato relay: a Worker and one Durable Object that Portato deploys into the user's own Cloudflare account.
// It joins a Portato client to the user's host Mac. It only moves frames: the bytes are Portato's post-quantum
// TLS records, so the relay sees ciphertext. Frame layout: packages/desktop/src/remote/relay/protocol.ts.

const PROTOCOL_HEADER = 'x-portato-relay-protocol';
const PROTOCOL_VERSION = '1';
const ACCESS_KEY_HEADER = 'x-portato-relay-key';
const HOST_PATH = '/v1/host';
const CONNECT_PATH = '/v1/connect';
const HOST_TAG = 'host';
const CLIENT_TAG_PREFIX = 'c:';

const FRAME_OPEN = 1;
const FRAME_DATA = 2;
const FRAME_WINDOW = 3;
const FRAME_FIN = 4;
const FRAME_RESET = 5;
const FRAME_CONN_OPEN = 6;
const FRAME_CONN_CLOSE = 7;
const CLIENT_HEADER = 9;
const HOST_HEADER = 13;
const CONN_BYTES = 4;

// Checked on every incoming message before anything is copied. A client message grows by CONN_BYTES a frame on the
// way to the host, so the host leg carries at most MAX_MESSAGE_BYTES + MAX_FRAMES * CONN_BYTES.
const MAX_MESSAGE_BYTES = 1024 * 1024;
const MAX_FRAMES = 256;
const MAX_DATA_BYTES = 64 * 1024;
const MAX_RESET_BYTES = 256;
const WINDOW_BYTES = 4;

const CLOSE_HOST_REPLACED = 4000;
const CLOSE_HOST_OFFLINE = 4004;
const CLOSE_PROTOCOL = 1002;
const CLOSE_UNSUPPORTED = 1003;
const CLOSE_TOO_BIG = 1009;
const MAX_KEY_CHARS = 256;
const READY_STATE_OPEN = 1;

const INFO_PAGE =
  '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
  '<title>Portato relay</title></head><body style="font:15px/1.5 -apple-system,BlinkMacSystemFont,sans-serif;margin:40px">' +
  '<p>This is a Portato relay. Paste this address in Portato › Settings › Remote › Pair with an address.</p></body></html>';

function textResponse(status, body) {
  return new Response(body, {
    status,
    headers: { 'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store' },
  });
}

function hexDigit(code) {
  if (code >= 0x30 && code <= 0x39) return code - 0x30;
  if (code >= 0x61 && code <= 0x66) return code - 0x57;
  if (code >= 0x41 && code <= 0x46) return code - 0x37;
  return -1;
}

function hexToBytes(hex) {
  if (typeof hex !== 'string' || hex.length !== 64) return null;
  const out = new Uint8Array(32);
  for (let i = 0; i < 32; i += 1) {
    const high = hexDigit(hex.charCodeAt(i * 2));
    const low = hexDigit(hex.charCodeAt(i * 2 + 1));
    if (high < 0 || low < 0) return null;
    out[i] = high * 16 + low;
  }
  return out;
}

// SHA-256 of the presented key against the stored digest, in constant time over the two 32-byte digests.
async function keyMatches(presented, expectedHex) {
  const expected = hexToBytes(expectedHex);
  const value = typeof presented === 'string' && presented.length <= MAX_KEY_CHARS ? presented : '';
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value)));
  if (expected === null) return false;
  let diff = value.length === 0 ? 1 : 0;
  for (let i = 0; i < 32; i += 1) diff |= digest[i] ^ expected[i];
  return diff === 0;
}

function bearerToken(request) {
  const header = request.headers.get('authorization');
  if (header === null) return null;
  const prefix = 'Bearer ';
  return header.startsWith(prefix) ? header.slice(prefix.length) : null;
}

function isWebSocketUpgrade(request) {
  const upgrade = request.headers.get('upgrade');
  return request.method === 'GET' && upgrade !== null && upgrade.toLowerCase() === 'websocket';
}

function upgradeResponse(webSocket) {
  return new Response(null, { status: 101, webSocket, headers: { [PROTOCOL_HEADER]: PROTOCOL_VERSION } });
}

function closeQuietly(ws, code, reason) {
  try {
    ws.close(code, reason);
  } catch {
    // Already closed.
  }
}

function sendQuietly(ws, message) {
  try {
    ws.send(message);
    return true;
  } catch {
    return false;
  }
}

function toBytes(message) {
  if (message instanceof Uint8Array) return message;
  if (message instanceof ArrayBuffer) return new Uint8Array(message);
  return null;
}

// Whether a frame of `type` may carry `bytes` of payload coming in on this leg. A client never sends the relay's own
// frames, and a host never opens a stream.
function frameFits(fromHost, type, bytes) {
  switch (type) {
    case FRAME_OPEN:
      return !fromHost && bytes === 0;
    case FRAME_DATA:
      return bytes <= MAX_DATA_BYTES;
    case FRAME_WINDOW:
      return bytes === WINDOW_BYTES;
    case FRAME_FIN:
      return bytes === 0;
    case FRAME_RESET:
      return bytes <= MAX_RESET_BYTES;
    case FRAME_CONN_CLOSE:
      return fromHost && bytes === 0;
    default:
      return false;
  }
}

// The frame count of a message that keeps every limit, or null.
function countFrames(data, header, fromHost) {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let count = 0;
  let offset = 0;
  while (offset < data.length) {
    if (count === MAX_FRAMES || data.length - offset < header) return null;
    const len = view.getUint32(offset);
    if (len < header - 4 || len > data.length - offset - 4) return null;
    if (!frameFits(fromHost, view.getUint8(offset + 4), len + 4 - header)) return null;
    count += 1;
    offset += 4 + len;
  }
  return count;
}

// Client-leg frames with `conn` put in: [len][type][conn][stream][payload], in one buffer. Null on a bad message.
function clientToHost(data, conn) {
  const count = countFrames(data, CLIENT_HEADER, false);
  if (count === null) return null;
  const out = new Uint8Array(data.length + count * CONN_BYTES);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const outView = new DataView(out.buffer);
  let offset = 0;
  let at = 0;
  while (offset < data.length) {
    const len = view.getUint32(offset);
    outView.setUint32(at, len + CONN_BYTES);
    outView.setUint8(at + 4, view.getUint8(offset + 4));
    outView.setUint32(at + 5, conn);
    out.set(data.subarray(offset + 5, offset + 4 + len), at + 9);
    offset += 4 + len;
    at += 8 + len;
  }
  return out;
}

// Host-leg frames split by conn, with `conn` taken out: one buffer per conn. Null on a bad message.
function hostToClients(data) {
  if (countFrames(data, HOST_HEADER, true) === null) return null;
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const sizes = new Map();
  const closed = new Set();
  for (let offset = 0; offset < data.length; offset += 4 + view.getUint32(offset)) {
    const conn = view.getUint32(offset + 5);
    if (view.getUint8(offset + 4) === FRAME_CONN_CLOSE) closed.add(conn);
    else sizes.set(conn, (sizes.get(conn) ?? 0) + view.getUint32(offset));
  }
  const byConn = new Map();
  for (const [conn, size] of sizes) byConn.set(conn, { out: new Uint8Array(size), at: 0 });
  for (let offset = 0; offset < data.length; offset += 4 + view.getUint32(offset)) {
    if (view.getUint8(offset + 4) === FRAME_CONN_CLOSE) continue;
    const len = view.getUint32(offset);
    const entry = byConn.get(view.getUint32(offset + 5));
    if (entry === undefined) continue;
    const outView = new DataView(entry.out.buffer);
    outView.setUint32(entry.at, len - CONN_BYTES);
    outView.setUint8(entry.at + 4, view.getUint8(offset + 4));
    entry.out.set(data.subarray(offset + 9, offset + 4 + len), entry.at + 5);
    entry.at += len;
  }
  return { byConn, closed };
}

function connFrame(type, conn, payload) {
  const body = payload ?? new Uint8Array(0);
  const out = new Uint8Array(HOST_HEADER + body.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, HOST_HEADER - 4 + body.length);
  view.setUint8(4, type);
  view.setUint32(5, conn);
  view.setUint32(9, 0);
  out.set(body, HOST_HEADER);
  return out;
}

function clientConn(tags) {
  for (const tag of tags) {
    if (tag.startsWith(CLIENT_TAG_PREFIX)) {
      const conn = Number(tag.slice(CLIENT_TAG_PREFIX.length));
      if (Number.isInteger(conn) && conn > 0 && conn <= 0xffffffff) return conn;
    }
  }
  return null;
}

export class RelayDurableObject {
  constructor(ctx) {
    this.ctx = ctx;
  }

  async fetch(request) {
    const path = new URL(request.url).pathname;
    if (!isWebSocketUpgrade(request)) return textResponse(426, 'Expected a WebSocket upgrade.');
    const pair = new WebSocketPair();
    const client = pair[0];
    const server = pair[1];

    if (path === HOST_PATH) {
      const older = this.ctx.getWebSockets(HOST_TAG);
      for (const ws of older) closeQuietly(ws, CLOSE_HOST_REPLACED, 'replaced');
      this.closeClients();
      this.ctx.acceptWebSocket(server, [HOST_TAG]);
      return upgradeResponse(client);
    }

    if (path === CONNECT_PATH) {
      const host = this.liveHost();
      if (host === undefined) {
        server.accept();
        server.close(CLOSE_HOST_OFFLINE, 'host offline');
        return upgradeResponse(client);
      }
      const ip = request.headers.get('cf-connecting-ip') ?? 'unknown';
      const conn = this.newConn();
      server.serializeAttachment({ conn, ip });
      this.ctx.acceptWebSocket(server, [`${CLIENT_TAG_PREFIX}${conn}`]);
      sendQuietly(host, connFrame(FRAME_CONN_OPEN, conn, new TextEncoder().encode(JSON.stringify({ ip }))));
      return upgradeResponse(client);
    }

    return textResponse(404, 'Not found.');
  }

  // A replaced host stays in getWebSockets() until its close handshake ends.
  liveHost() {
    return this.ctx.getWebSockets(HOST_TAG).find((ws) => ws.readyState === READY_STATE_OPEN);
  }

  newConn() {
    for (;;) {
      const conn = crypto.getRandomValues(new Uint32Array(1))[0];
      if (conn !== 0 && this.ctx.getWebSockets(`${CLIENT_TAG_PREFIX}${conn}`).length === 0) return conn;
    }
  }

  closeClients() {
    for (const ws of this.ctx.getWebSockets()) {
      if (clientConn(this.ctx.getTags(ws)) !== null) closeQuietly(ws, CLOSE_HOST_OFFLINE, 'host offline');
    }
  }

  async webSocketMessage(ws, message) {
    const data = toBytes(message);
    if (data === null) {
      closeQuietly(ws, CLOSE_UNSUPPORTED, 'binary frames only');
      return;
    }
    if (data.length > MAX_MESSAGE_BYTES) {
      closeQuietly(ws, CLOSE_TOO_BIG, 'message too big');
      return;
    }
    const tags = this.ctx.getTags(ws);
    if (tags.includes(HOST_TAG)) {
      this.fromHost(ws, data);
      return;
    }
    const conn = clientConn(tags);
    if (conn === null) return;
    const host = this.liveHost();
    if (host === undefined) {
      closeQuietly(ws, CLOSE_HOST_OFFLINE, 'host offline');
      return;
    }
    const out = clientToHost(data, conn);
    if (out === null) {
      closeQuietly(ws, CLOSE_PROTOCOL, 'bad frame');
      return;
    }
    if (out.length > 0) sendQuietly(host, out);
  }

  fromHost(ws, data) {
    const routed = hostToClients(data);
    if (routed === null) {
      closeQuietly(ws, CLOSE_PROTOCOL, 'bad frame');
      return;
    }
    for (const [conn, entry] of routed.byConn) {
      const client = this.ctx.getWebSockets(`${CLIENT_TAG_PREFIX}${conn}`)[0];
      if (client !== undefined) sendQuietly(client, entry.out);
    }
    for (const conn of routed.closed) {
      const client = this.ctx.getWebSockets(`${CLIENT_TAG_PREFIX}${conn}`)[0];
      if (client !== undefined) closeQuietly(client, 1000, 'closed by host');
    }
  }

  async webSocketClose(ws) {
    closeQuietly(ws, 1000, 'closed');
    this.onGone(ws);
  }

  async webSocketError(ws) {
    this.onGone(ws);
  }

  onGone(ws) {
    const tags = this.ctx.getTags(ws);
    if (tags.includes(HOST_TAG)) {
      if (this.liveHost() === undefined) this.closeClients();
      return;
    }
    const conn = clientConn(tags);
    if (conn === null) return;
    const host = this.liveHost();
    if (host !== undefined) sendQuietly(host, connFrame(FRAME_CONN_CLOSE, conn));
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === '/' && request.method === 'GET' && request.headers.get('upgrade') === null) {
      return new Response(INFO_PAGE, {
        headers: { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' },
      });
    }
    if (url.pathname !== HOST_PATH && url.pathname !== CONNECT_PATH) return textResponse(404, 'Not found.');
    if (!isWebSocketUpgrade(request)) return textResponse(426, 'Expected a WebSocket upgrade.');
    if (request.headers.get(PROTOCOL_HEADER) !== PROTOCOL_VERSION) {
      return textResponse(400, 'Unsupported relay protocol.');
    }
    const allowed =
      url.pathname === HOST_PATH
        ? await keyMatches(bearerToken(request), env.HOST_KEY_SHA256)
        : await keyMatches(request.headers.get(ACCESS_KEY_HEADER), env.ACCESS_KEY_SHA256);
    if (!allowed) return textResponse(401, 'Unauthorized.');
    try {
      return await env.RELAY.get(env.RELAY.idFromName('relay')).fetch(request);
    } catch (error) {
      // Durable Objects past the free daily limit throw instead of answering.
      const text = error instanceof Error ? error.message.toLowerCase() : '';
      return text.includes('exceeded') ? textResponse(429, 'daily-limit') : textResponse(503, 'Relay unavailable.');
    }
  },
};
