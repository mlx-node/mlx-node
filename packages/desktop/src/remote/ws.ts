/**
 * Zero-dependency RFC 6455 WebSocket implementation (server upgrade, TLS-verified
 * client connector, streaming frame parser/encoder, keepalive) and {@link RpcPort}
 * adapter using only Node built-ins.
 */

import { createHash, randomBytes, timingSafeEqual } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { STATUS_CODES, type IncomingHttpHeaders, type IncomingMessage } from 'node:http';
import net from 'node:net';
import type { Duplex } from 'node:stream';
import tls from 'node:tls';

import type { RpcPort, RpcPortEvents } from '@mlx-node/dashboard';

const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';

export const DEFAULT_MAX_PAYLOAD_BYTES = 48 * 1024 * 1024;
export const DEFAULT_PING_INTERVAL_MS = 15_000;
export const DEFAULT_PONG_TIMEOUT_MS = 10_000;

const DEFAULT_CONNECT_TIMEOUT_MS = 15_000;
const CLOSE_HANDSHAKE_TIMEOUT_MS = 5_000;
const REJECT_SOCKET_DESTROY_MS = 1_000;
const MAX_HTTP_RESPONSE_HEADER_BYTES = 16 * 1024;
const MAX_CONTROL_PAYLOAD_BYTES = 125;
const MAX_CLOSE_REASON_BYTES = 123;
const SMALL_FRAME_COALESCE_BYTES = 4_096;

const OP_CONTINUATION = 0x0;
const OP_TEXT = 0x1;
const OP_BINARY = 0x2;
const OP_CLOSE = 0x8;
const OP_PING = 0x9;
const OP_PONG = 0xa;

const EMPTY_BUFFER = Buffer.alloc(0);
const HEADER_TERMINATOR = Buffer.from('\r\n\r\n', 'ascii');
const WS_KEY_REGEX = /^[A-Za-z0-9+/]{22}==$/;
const HTTP_TOKEN_REGEX = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;
const RESERVED_HANDSHAKE_HEADERS = new Set(['upgrade', 'connection', 'sec-websocket-key', 'sec-websocket-version']);

function hasInvalidHeaderValue(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code === 0x09) continue; // HTAB is allowed inside HTTP header values.
    if (code < 0x20 || code === 0x7f || code > 0xff) return true;
  }
  return false;
}

function hasInvalidPathOrHostChar(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code <= 0x20 || code >= 0x7f) return true;
  }
  return false;
}

interface ResolvedWsOptions {
  maxPayloadBytes: number;
  pingIntervalMs: number;
  pongTimeoutMs: number;
}

function resolveWsOptions(opts?: WsOptions): ResolvedWsOptions {
  const maxPayloadBytes = opts?.maxPayloadBytes ?? DEFAULT_MAX_PAYLOAD_BYTES;
  if (!Number.isInteger(maxPayloadBytes) || maxPayloadBytes < 0 || maxPayloadBytes > Number.MAX_SAFE_INTEGER) {
    throw new RangeError('maxPayloadBytes must be a non-negative safe integer');
  }
  const pingIntervalMs = opts?.pingIntervalMs ?? DEFAULT_PING_INTERVAL_MS;
  if (!Number.isFinite(pingIntervalMs) || pingIntervalMs < 0) {
    throw new RangeError('pingIntervalMs must be a non-negative number');
  }
  const pongTimeoutMs = opts?.pongTimeoutMs ?? DEFAULT_PONG_TIMEOUT_MS;
  if (!Number.isFinite(pongTimeoutMs) || pongTimeoutMs < 0) {
    throw new RangeError('pongTimeoutMs must be a non-negative number');
  }
  return { maxPayloadBytes, pingIntervalMs, pongTimeoutMs };
}

export type WsReadyState = 'open' | 'closing' | 'closed';

export interface WsOptions {
  /** Maximum payload bytes for a single frame or reassembled fragmented message. Defaults to 48 MiB. */
  maxPayloadBytes?: number;
  /** Interval in ms between keepalive pings (`0` disables keepalive). Defaults to 15_000. */
  pingIntervalMs?: number;
  /** Timeout in ms awaiting a pong before terminating a dead peer (`0` disables timeout). Defaults to 10_000. */
  pongTimeoutMs?: number;
}

export interface RemoteWebSocketEventMap {
  message: [data: string | Buffer, isBinary: boolean];
  close: [code: number, reason: string];
  error: [err: Error];
  pong: [payload: Buffer];
}

export interface ConnectWebSocketOptions {
  host: string;
  port: number;
  path: string;
  tls?: tls.ConnectionOptions | false;
  headers?: Record<string, string>;
  timeoutMs?: number;
  verifyTlsSocket?: (socket: tls.TLSSocket) => void;
  wsOptions?: WsOptions;
  /**
   * An already connected stream to run the upgrade over instead of a new TCP connection. With `tls` the TLS
   * handshake runs over it; with `tls: false` it is used as it is (for example a socket already verified by the
   * caller). `host` and `port` then only name the Host header.
   */
  socket?: Duplex;
  /**
   * Nothing is read, and no message is emitted, until `ws.start()`: for a caller that hands the socket on, so frames
   * that came in with the 101 answer wait for the code that handles them.
   */
  manualStart?: boolean;
  /** Aborts the connection and the upgrade while they are under way. */
  signal?: AbortSignal;
}

export interface ConnectWebSocketResult {
  ws: RemoteWebSocket;
  socket: Duplex;
  headers: IncomingHttpHeaders;
}

/** The server answered the upgrade with an HTTP status other than 101. */
export class WebSocketUpgradeError extends Error {
  readonly statusCode: number;
  /** The first bytes of the response body that arrived with the headers. */
  readonly bodyStart: string;

  constructor(statusCode: number, message: string, bodyStart: string) {
    super(message);
    this.name = 'WebSocketUpgradeError';
    this.statusCode = statusCode;
    this.bodyStart = bodyStart;
  }
}

const MAX_UPGRADE_ERROR_BODY_BYTES = 1024;

interface ParsedFrameHeader {
  fin: boolean;
  opcode: number;
  masked: boolean;
  payloadLength: number;
  maskKey: Buffer | null;
}

function computeWebSocketAccept(key: string): string {
  return createHash('sha1').update(`${key}${WS_GUID}`).digest('base64');
}

function isValidWebSocketKey(key: string): boolean {
  if (!WS_KEY_REGEX.test(key)) return false;
  const decoded = Buffer.from(key, 'base64');
  return decoded.length === 16 && decoded.toString('base64') === key;
}

function isValidWireCloseCode(code: number): boolean {
  if (!Number.isInteger(code)) return false;
  return (code >= 1000 && code <= 1003) || (code >= 1007 && code <= 1014) || (code >= 3000 && code <= 4999);
}

function isValidOpcode(opcode: number): boolean {
  return (
    opcode === OP_CONTINUATION ||
    opcode === OP_TEXT ||
    opcode === OP_BINARY ||
    opcode === OP_CLOSE ||
    opcode === OP_PING ||
    opcode === OP_PONG
  );
}

function decodeUtf8Strict(buf: Buffer): string {
  return new TextDecoder('utf-8', { fatal: true }).decode(buf);
}

/** Truncate a string to at most `maxBytes` UTF-8 bytes without splitting a multi-byte sequence. */
function truncateUtf8(text: string, maxBytes: number): Buffer {
  const buf = Buffer.from(text, 'utf8');
  if (buf.length <= maxBytes) return buf;
  let end = maxBytes;
  // Walk back past UTF-8 continuation bytes (10xxxxxx) to the start of any split character.
  while (end > 0 && (buf[end]! & 0xc0) === 0x80) {
    end -= 1;
  }
  return buf.subarray(0, end);
}

function applyMask(data: Buffer, mask: Buffer): void {
  const m0 = mask[0]!;
  const m1 = mask[1]!;
  const m2 = mask[2]!;
  const m3 = mask[3]!;
  const len = data.length;
  let i = 0;
  const limit = len - 3;
  for (; i < limit; i += 4) {
    data[i] = data[i]! ^ m0;
    data[i + 1] = data[i + 1]! ^ m1;
    data[i + 2] = data[i + 2]! ^ m2;
    data[i + 3] = data[i + 3]! ^ m3;
  }
  if (i < len) data[i] = data[i]! ^ m0;
  if (i + 1 < len) data[i + 1] = data[i + 1]! ^ m1;
  if (i + 2 < len) data[i + 2] = data[i + 2]! ^ m2;
}

function encodeFrameHeader(fin: boolean, opcode: number, payloadLength: number, maskKey: Buffer | null): Buffer {
  const masked = maskKey !== null;
  let extLen = 0;
  let len7 = payloadLength;
  if (payloadLength > 0xffff) {
    len7 = 127;
    extLen = 8;
  } else if (payloadLength >= 126) {
    len7 = 126;
    extLen = 2;
  }

  const header = Buffer.allocUnsafe(2 + extLen + (masked ? 4 : 0));
  header[0] = (fin ? 0x80 : 0x00) | (opcode & 0x0f);
  header[1] = (masked ? 0x80 : 0x00) | len7;

  if (extLen === 2) {
    header.writeUInt16BE(payloadLength, 2);
  } else if (extLen === 8) {
    const high = Math.floor(payloadLength / 0x1_0000_0000);
    const low = payloadLength >>> 0;
    header.writeUInt32BE(high, 2);
    header.writeUInt32BE(low, 6);
  }

  if (maskKey !== null) {
    maskKey.copy(header, 2 + extLen, 0, 4);
  }

  return header;
}

function headerSingleValue(value: string | string[] | undefined): string | null {
  if (typeof value === 'string') return value;
  if (Array.isArray(value) && value.length === 1) return value[0] ?? null;
  return null;
}

function headerContainsToken(value: string | string[] | undefined, tokenLower: string): boolean {
  const combined = Array.isArray(value) ? value.join(',') : value;
  if (typeof combined !== 'string') return false;
  for (const part of combined.split(',')) {
    if (part.trim().toLowerCase() === tokenLower) return true;
  }
  return false;
}

function formatHostHeader(host: string, port: number, useTls: boolean): string {
  const formattedHost = host.includes(':') && !host.startsWith('[') ? `[${host}]` : host;
  const defaultPort = useTls ? 443 : 80;
  return port === defaultPort ? formattedHost : `${formattedHost}:${String(port)}`;
}

/**
 * RFC 6455 WebSocket endpoint over an upgraded `net.Socket`, `tls.TLSSocket`,
 * or any `stream.Duplex`.
 */
export class RemoteWebSocket extends EventEmitter<RemoteWebSocketEventMap> {
  readonly isClient: boolean;

  private readonly _socket: Duplex;
  private readonly _maxPayloadBytes: number;
  private readonly _pingIntervalMs: number;
  private readonly _pongTimeoutMs: number;

  private _readyState: WsReadyState = 'open';
  private _started = false;
  private _terminated = false;
  private _protocolFailed = false;
  private _closeSent = false;
  private _closeReceived = false;

  private _localCloseCode = 1000;
  private _localCloseReason = '';
  private _peerCloseCode = 1005;
  private _peerCloseReason = '';
  private _abnormalReason = '';

  // Incremental O(N) chunk queue for the frame parser.
  private _chunks: Buffer[] = [];
  private _headIndex = 0;
  private _headOffset = 0;
  private _bufferedBytes = 0;

  private _currentHeader: ParsedFrameHeader | null = null;
  private _fragmentOpcode: number | null = null;
  private _fragments: Buffer[] = [];
  private _fragmentTotalBytes = 0;

  private _pingTimer: ReturnType<typeof setInterval> | null = null;
  private _pongTimer: ReturnType<typeof setTimeout> | null = null;
  private _closeTimer: ReturnType<typeof setTimeout> | null = null;
  private _pingSeq = 0;

  constructor(socket: Duplex, isClient: boolean, opts?: WsOptions, initialData?: Buffer, manualStart = false) {
    super();
    this._socket = socket;
    this.isClient = isClient;

    const resolved = resolveWsOptions(opts);
    this._maxPayloadBytes = resolved.maxPayloadBytes;
    this._pingIntervalMs = resolved.pingIntervalMs;
    this._pongTimeoutMs = resolved.pongTimeoutMs;

    if (initialData !== undefined && initialData.length > 0) {
      this._pushChunk(Buffer.from(initialData));
    }

    // Pause before attaching data listeners so pipelined bytes in `head` /
    // response leftover are delivered only after the caller has a chance to
    // register `ws.on('message', ...)` on the current turn.
    this._socket.pause();
    this._socket.on('error', this._onSocketError);
    this._socket.once('close', this._onSocketClose);

    if (this._socket.destroyed) {
      this._finalizeClose();
      return;
    }

    if (!manualStart) {
      void Promise.resolve().then(() => {
        this.start();
      });
    }
  }

  get readyState(): WsReadyState {
    return this._readyState;
  }

  /** Starts reading from the socket, upgrade leftovers first. Only a socket made with a manual start needs it. */
  start(): void {
    if (this._started || this._readyState === 'closed' || this._terminated) return;
    this._started = true;

    this._socket.on('data', this._onSocketData);
    this._socket.once('end', this._onSocketEnd);
    this._startKeepalive();

    if (this._bufferedBytes > 0) {
      this._drain();
    }

    if (this.readyState !== 'closed' && !this._terminated && !this._socket.destroyed) {
      this._socket.resume();
    }
  }

  send(data: string | Buffer): boolean {
    if (this._readyState !== 'open' || this._socket.destroyed || this._socket.writableEnded) {
      return false;
    }
    const isBinary = Buffer.isBuffer(data);
    const payload = isBinary ? data : Buffer.from(data, 'utf8');
    return this._writeFrame(true, isBinary ? OP_BINARY : OP_TEXT, payload);
  }

  ping(payload?: Buffer): void {
    if (this._readyState !== 'open' || this._socket.destroyed || this._socket.writableEnded) {
      return;
    }
    const buf = payload ?? EMPTY_BUFFER;
    if (buf.length > MAX_CONTROL_PAYLOAD_BYTES) {
      throw new RangeError(`Ping payload must not exceed ${String(MAX_CONTROL_PAYLOAD_BYTES)} bytes`);
    }
    this._writeFrame(true, OP_PING, buf);
  }

  close(code?: number, reason?: string): void {
    if (this._readyState !== 'open') return;
    const closeCode = code ?? 1000;
    if (!isValidWireCloseCode(closeCode)) {
      throw new RangeError(`Invalid WebSocket close code: ${String(closeCode)}`);
    }
    const reasonBuf =
      reason !== undefined && reason.length > 0 ? truncateUtf8(reason, MAX_CLOSE_REASON_BYTES) : EMPTY_BUFFER;
    this._readyState = 'closing';
    this._clearKeepalive();
    this._localCloseCode = closeCode;
    this._localCloseReason = reasonBuf.toString('utf8');
    this._sendCloseFrame(closeCode, reasonBuf);
    this._endSocketGracefully();
  }

  terminate(): void {
    if (this._terminated) return;
    this._terminated = true;
    if (this._readyState === 'open') {
      this._readyState = 'closing';
    }
    this._clearTimers();
    this._clearBuffers();
    if (!this._socket.destroyed) {
      this._socket.destroy();
    }
    if (this._socket.closed) {
      this._finalizeClose();
    }
  }

  private readonly _onSocketData = (chunk: Buffer | string): void => {
    if (this._readyState === 'closed' || this._terminated || this._protocolFailed || this._closeReceived) {
      return;
    }
    const buf = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk;
    if (buf.length === 0) return;
    this._pushChunk(buf);
    this._drain();
  };

  private readonly _onSocketEnd = (): void => {
    if (!this._socket.destroyed && !this._socket.writableEnded) {
      this._socket.end();
    }
  };

  private readonly _onSocketError = (err: Error): void => {
    if (this.listenerCount('error') > 0) {
      this.emit('error', err);
    }
    if (!this._socket.destroyed) {
      this._socket.destroy();
    }
  };

  private readonly _onSocketClose = (): void => {
    this._finalizeClose();
  };

  private _pushChunk(chunk: Buffer): void {
    this._chunks.push(chunk);
    this._bufferedBytes += chunk.length;
  }

  private _peekByte(offset: number): number {
    let remaining = offset;
    let idx = this._headIndex;
    let chunkOff = this._headOffset;
    while (idx < this._chunks.length) {
      const chunk = this._chunks[idx]!;
      const avail = chunk.length - chunkOff;
      if (remaining < avail) {
        return chunk[chunkOff + remaining]!;
      }
      remaining -= avail;
      idx += 1;
      chunkOff = 0;
    }
    throw new RangeError('Peek past buffered data');
  }

  private _readBytes(count: number): Buffer {
    if (count === 0) return EMPTY_BUFFER;
    const first = this._chunks[this._headIndex]!;
    const firstAvail = first.length - this._headOffset;
    if (firstAvail >= count) {
      const slice = first.subarray(this._headOffset, this._headOffset + count);
      this._headOffset += count;
      this._bufferedBytes -= count;
      if (this._headOffset === first.length) {
        this._headIndex += 1;
        this._headOffset = 0;
        this._compactChunks();
      }
      return slice;
    }

    const out = Buffer.allocUnsafe(count);
    let written = 0;
    while (written < count) {
      const chunk = this._chunks[this._headIndex]!;
      const avail = chunk.length - this._headOffset;
      const toCopy = Math.min(avail, count - written);
      chunk.copy(out, written, this._headOffset, this._headOffset + toCopy);
      written += toCopy;
      this._headOffset += toCopy;
      this._bufferedBytes -= toCopy;
      if (this._headOffset === chunk.length) {
        this._headIndex += 1;
        this._headOffset = 0;
      }
    }
    this._compactChunks();
    return out;
  }

  private _compactChunks(): void {
    if (this._headIndex === this._chunks.length) {
      this._chunks = [];
      this._headIndex = 0;
      this._headOffset = 0;
      return;
    }
    if (this._headIndex >= 64 && this._headIndex * 2 >= this._chunks.length) {
      this._chunks = this._chunks.slice(this._headIndex);
      this._headIndex = 0;
    }
  }

  private _clearBuffers(): void {
    this._chunks = [];
    this._headIndex = 0;
    this._headOffset = 0;
    this._bufferedBytes = 0;
    this._currentHeader = null;
    this._fragmentOpcode = null;
    this._fragments = [];
    this._fragmentTotalBytes = 0;
  }

  private _drain(): void {
    while (this._readyState !== 'closed' && !this._terminated && !this._protocolFailed && !this._closeReceived) {
      if (this._currentHeader === null) {
        if (this._bufferedBytes < 2) break;

        const b0 = this._peekByte(0);
        const b1 = this._peekByte(1);
        const fin = (b0 & 0x80) !== 0;
        const rsv = b0 & 0x70;
        const opcode = b0 & 0x0f;
        const masked = (b1 & 0x80) !== 0;
        const len7 = b1 & 0x7f;

        if (rsv !== 0) {
          this._failProtocol(1002, 'Reserved bits must be zero');
          return;
        }
        if (!isValidOpcode(opcode)) {
          this._failProtocol(1002, `Unsupported opcode: 0x${opcode.toString(16)}`);
          return;
        }

        const isControl = (opcode & 0x8) !== 0;
        if (isControl && !fin) {
          this._failProtocol(1002, 'Control frames must not be fragmented');
          return;
        }
        if (isControl && len7 > MAX_CONTROL_PAYLOAD_BYTES) {
          this._failProtocol(1002, 'Control frame payload exceeds 125 bytes');
          return;
        }

        // RFC 6455 §5.1: client->server frames MUST be masked; server->client frames MUST NOT be masked.
        if (!this.isClient && !masked) {
          this._failProtocol(1002, 'Client frames must be masked');
          return;
        }
        if (this.isClient && masked) {
          this._failProtocol(1002, 'Server frames must not be masked');
          return;
        }

        if (!isControl) {
          if (opcode === OP_CONTINUATION && this._fragmentOpcode === null) {
            this._failProtocol(1002, 'Unexpected continuation frame');
            return;
          }
          if (opcode !== OP_CONTINUATION && this._fragmentOpcode !== null) {
            this._failProtocol(1002, 'Expected continuation frame');
            return;
          }
        }

        const extLenBytes = len7 === 126 ? 2 : len7 === 127 ? 8 : 0;
        const maskBytes = masked ? 4 : 0;
        const headerLen = 2 + extLenBytes + maskBytes;
        if (this._bufferedBytes < headerLen) break;

        const hdr = this._readBytes(headerLen);
        let payloadLength: number;
        if (len7 < 126) {
          payloadLength = len7;
        } else if (len7 === 126) {
          payloadLength = hdr.readUInt16BE(2);
        } else {
          const high = hdr.readUInt32BE(2);
          const low = hdr.readUInt32BE(6);
          if ((high & 0x80000000) !== 0) {
            this._failProtocol(1002, 'Invalid 64-bit payload length');
            return;
          }
          if (high > 0x1fffff) {
            this._failProtocol(1009, 'Payload length exceeds maximum safe integer');
            return;
          }
          payloadLength = high * 0x1_0000_0000 + low;
        }

        if (!isControl) {
          if (payloadLength > this._maxPayloadBytes) {
            this._failProtocol(1009, 'Message exceeds maximum payload size');
            return;
          }
          if (this._fragmentOpcode !== null && this._fragmentTotalBytes + payloadLength > this._maxPayloadBytes) {
            this._failProtocol(1009, 'Fragmented message exceeds maximum payload size');
            return;
          }
        }

        const maskKey = masked ? Buffer.from(hdr.subarray(2 + extLenBytes, headerLen)) : null;
        this._currentHeader = { fin, opcode, masked, payloadLength, maskKey };
      }

      const header = this._currentHeader;
      if (this._bufferedBytes < header.payloadLength) break;

      const payload = this._readBytes(header.payloadLength);
      this._currentHeader = null;

      if (header.masked && header.maskKey !== null && payload.length > 0) {
        applyMask(payload, header.maskKey);
      }

      this._handleFrame(header.fin, header.opcode, payload);
    }
  }

  private _handleFrame(fin: boolean, opcode: number, payload: Buffer): void {
    switch (opcode) {
      case OP_PING: {
        if (this._readyState === 'open') {
          this._writeFrame(true, OP_PONG, payload);
        }
        return;
      }
      case OP_PONG: {
        this._clearPongTimer();
        this.emit('pong', payload);
        return;
      }
      case OP_CLOSE: {
        this._handleCloseFrame(payload);
        return;
      }
      case OP_TEXT:
      case OP_BINARY: {
        if (fin) {
          this._emitMessage(opcode, payload);
        } else {
          this._fragmentOpcode = opcode;
          this._fragments = payload.length > 0 ? [payload] : [];
          this._fragmentTotalBytes = payload.length;
        }
        return;
      }
      case OP_CONTINUATION: {
        if (payload.length > 0) {
          this._fragments.push(payload);
          this._fragmentTotalBytes += payload.length;
        }
        if (fin) {
          const messageOpcode = this._fragmentOpcode!;
          const fullPayload =
            this._fragments.length === 0
              ? EMPTY_BUFFER
              : this._fragments.length === 1
                ? this._fragments[0]!
                : Buffer.concat(this._fragments, this._fragmentTotalBytes);
          this._fragmentOpcode = null;
          this._fragments = [];
          this._fragmentTotalBytes = 0;
          this._emitMessage(messageOpcode, fullPayload);
        }
        return;
      }
      default: {
        this._failProtocol(1002, `Unsupported opcode: 0x${opcode.toString(16)}`);
      }
    }
  }

  private _emitMessage(opcode: number, payload: Buffer): void {
    if (opcode === OP_TEXT) {
      let text: string;
      try {
        text = decodeUtf8Strict(payload);
      } catch {
        this._failProtocol(1007, 'Invalid UTF-8 in text frame');
        return;
      }
      this.emit('message', text, false);
    } else {
      this.emit('message', payload, true);
    }
  }

  private _handleCloseFrame(payload: Buffer): void {
    if (payload.length === 1) {
      this._failProtocol(1002, 'Invalid close frame payload length');
      return;
    }

    let peerCode = 1005;
    let peerReason = '';
    if (payload.length >= 2) {
      const code = payload.readUInt16BE(0);
      if (!isValidWireCloseCode(code)) {
        this._failProtocol(1002, `Invalid close status code: ${String(code)}`);
        return;
      }
      try {
        peerReason = decodeUtf8Strict(payload.subarray(2));
      } catch {
        this._failProtocol(1007, 'Invalid UTF-8 in close reason');
        return;
      }
      peerCode = code;
    }

    this._closeReceived = true;
    this._peerCloseCode = peerCode;
    this._peerCloseReason = peerReason;
    this._clearKeepalive();
    this._clearBuffers();

    if (!this._closeSent) {
      this._readyState = 'closing';
      if (payload.length === 0) {
        this._closeSent = true;
        this._writeFrame(true, OP_CLOSE, EMPTY_BUFFER);
      } else {
        this._sendCloseFrame(peerCode, payload.subarray(2));
      }
      this._endSocketGracefully();
    } else {
      this._armCloseTimer();
    }
  }

  private _failProtocol(code: number, reason: string): void {
    if (this._protocolFailed || this._readyState === 'closed') return;
    this._protocolFailed = true;
    this._readyState = 'closing';
    this._clearKeepalive();
    this._clearBuffers();

    if (!this._closeSent) {
      const reasonBuf = truncateUtf8(reason, MAX_CLOSE_REASON_BYTES);
      this._localCloseCode = code;
      this._localCloseReason = reasonBuf.toString('utf8');
      this._sendCloseFrame(code, reasonBuf);
    }
    this._endSocketGracefully();
  }

  private _sendCloseFrame(code: number, reasonBuf: Buffer): void {
    if (this._closeSent) return;
    this._closeSent = true;
    const payload = Buffer.allocUnsafe(2 + reasonBuf.length);
    payload.writeUInt16BE(code, 0);
    if (reasonBuf.length > 0) {
      reasonBuf.copy(payload, 2);
    }
    this._writeFrame(true, OP_CLOSE, payload);
  }

  private _writeFrame(fin: boolean, opcode: number, payload: Buffer): boolean {
    if (this._socket.destroyed || this._socket.writableEnded) {
      return false;
    }
    try {
      if (this.isClient) {
        const maskKey = randomBytes(4);
        const header = encodeFrameHeader(fin, opcode, payload.length, maskKey);
        const frame = Buffer.allocUnsafe(header.length + payload.length);
        header.copy(frame, 0);
        if (payload.length > 0) {
          payload.copy(frame, header.length);
          applyMask(frame.subarray(header.length), maskKey);
        }
        this._socket.write(frame);
        return true;
      }

      const header = encodeFrameHeader(fin, opcode, payload.length, null);
      if (payload.length === 0) {
        this._socket.write(header);
      } else if (payload.length <= SMALL_FRAME_COALESCE_BYTES) {
        const frame = Buffer.allocUnsafe(header.length + payload.length);
        header.copy(frame, 0);
        payload.copy(frame, header.length);
        this._socket.write(frame);
      } else {
        this._socket.cork();
        try {
          this._socket.write(header);
          this._socket.write(payload);
        } finally {
          this._socket.uncork();
        }
      }
      return true;
    } catch {
      return false;
    }
  }

  private _endSocketGracefully(): void {
    if (!this._socket.destroyed && !this._socket.writableEnded) {
      try {
        this._socket.end();
      } catch {
        this._socket.destroy();
      }
    }
    this._armCloseTimer();
  }

  private _armCloseTimer(): void {
    if (this._closeTimer !== null || this._readyState === 'closed') return;
    this._closeTimer = setTimeout(() => {
      this._closeTimer = null;
      if (!this._socket.destroyed) {
        this._socket.destroy();
      }
    }, CLOSE_HANDSHAKE_TIMEOUT_MS);
    this._closeTimer.unref();
  }

  private _startKeepalive(): void {
    if (this._pingIntervalMs <= 0 || this._readyState !== 'open') return;
    this._pingTimer = setInterval(() => {
      if (this._readyState !== 'open') return;
      this._pingSeq = (this._pingSeq + 1) >>> 0;
      const payload = Buffer.allocUnsafe(4);
      payload.writeUInt32BE(this._pingSeq, 0);
      this.ping(payload);

      if (this._pongTimeoutMs > 0 && this._pongTimer === null) {
        this._pongTimer = setTimeout(() => {
          this._pongTimer = null;
          this._abnormalReason = 'Keepalive pong timeout';
          this.terminate();
        }, this._pongTimeoutMs);
        this._pongTimer.unref();
      }
    }, this._pingIntervalMs);
    this._pingTimer.unref();
  }

  private _clearPongTimer(): void {
    if (this._pongTimer !== null) {
      clearTimeout(this._pongTimer);
      this._pongTimer = null;
    }
  }

  private _clearKeepalive(): void {
    if (this._pingTimer !== null) {
      clearInterval(this._pingTimer);
      this._pingTimer = null;
    }
    this._clearPongTimer();
  }

  private _clearTimers(): void {
    this._clearKeepalive();
    if (this._closeTimer !== null) {
      clearTimeout(this._closeTimer);
      this._closeTimer = null;
    }
  }

  private _finalizeClose(): void {
    if (this._readyState === 'closed') return;
    this._readyState = 'closed';
    this._clearTimers();
    this._clearBuffers();
    this._socket.off('data', this._onSocketData);
    this._socket.off('end', this._onSocketEnd);
    this._socket.off('error', this._onSocketError);
    this._socket.off('close', this._onSocketClose);

    let code: number;
    let reason: string;
    if (this._protocolFailed) {
      code = this._localCloseCode;
      reason = this._localCloseReason;
    } else if (this._closeReceived) {
      code = this._peerCloseCode;
      reason = this._peerCloseReason;
    } else if (this._closeSent) {
      code = this._localCloseCode;
      reason = this._localCloseReason;
    } else {
      code = 1006;
      reason = this._abnormalReason;
    }

    this.emit('close', code, reason);
  }
}

/**
 * Write a minimal HTTP/1.1 error response to a raw upgrade socket and close it cleanly.
 */
export function rejectHttpUpgrade(socket: Duplex, statusCode: number, message: string): void {
  const safeStatus = Number.isInteger(statusCode) && statusCode >= 400 && statusCode <= 599 ? statusCode : 400;
  const statusText = (STATUS_CODES[safeStatus] ?? 'Error').replace(/[\r\n]/g, '');
  const body = Buffer.from(message, 'utf8');
  const raw =
    `HTTP/1.1 ${String(safeStatus)} ${statusText}\r\n` +
    'Connection: close\r\n' +
    'Content-Type: text/plain; charset=utf-8\r\n' +
    `Content-Length: ${String(body.length)}\r\n` +
    '\r\n';

  socket.once('error', () => {
    // Ignore transport write errors when rejecting an upgrade.
  });

  if (!socket.destroyed && socket.writable) {
    socket.end(Buffer.concat([Buffer.from(raw, 'ascii'), body]));
  } else if (!socket.destroyed) {
    socket.destroy();
    return;
  }

  const timer = setTimeout(() => {
    if (!socket.destroyed) socket.destroy();
  }, REJECT_SOCKET_DESTROY_MS);
  timer.unref();
  socket.once('close', () => clearTimeout(timer));
}

/**
 * Validate and accept an incoming Node HTTP/HTTPS `'upgrade'` request as an RFC 6455 WebSocket.
 * Returns `null` after rejecting the socket with `400 Bad Request` if the handshake is invalid.
 */
export function acceptWebSocketUpgrade(
  req: IncomingMessage,
  socket: Duplex,
  head: Buffer,
  opts?: WsOptions,
): RemoteWebSocket | null {
  if (req.method !== undefined && req.method !== 'GET') {
    rejectHttpUpgrade(socket, 400, 'Bad Request');
    return null;
  }

  const upgradeValid = headerContainsToken(req.headers.upgrade, 'websocket');
  const connectionValid = headerContainsToken(req.headers.connection, 'upgrade');
  const version = headerSingleValue(req.headers['sec-websocket-version'])?.trim();
  const key = headerSingleValue(req.headers['sec-websocket-key'])?.trim();

  if (!upgradeValid || !connectionValid || version !== '13' || key === undefined || !isValidWebSocketKey(key)) {
    rejectHttpUpgrade(socket, 400, 'Bad Request');
    return null;
  }

  if (socket.destroyed || !socket.writable) {
    return null;
  }

  const resolvedOpts = resolveWsOptions(opts);
  const accept = computeWebSocketAccept(key);

  if ('setNoDelay' in socket && typeof socket.setNoDelay === 'function') {
    (socket as net.Socket).setNoDelay(true);
  }
  if ('setTimeout' in socket && typeof socket.setTimeout === 'function') {
    (socket as net.Socket).setTimeout(0);
  }

  const response =
    'HTTP/1.1 101 Switching Protocols\r\n' +
    'Upgrade: websocket\r\n' +
    'Connection: Upgrade\r\n' +
    `Sec-WebSocket-Accept: ${accept}\r\n` +
    '\r\n';

  try {
    socket.write(response);
  } catch {
    socket.destroy();
    return null;
  }

  return new RemoteWebSocket(socket, false, resolvedOpts, head);
}

function parseUpgradeResponseHeaders(rawHeaderText: string): {
  statusCode: number;
  statusMessage: string;
  headers: IncomingHttpHeaders;
} {
  const lines = rawHeaderText.split('\r\n');
  const statusLine = lines[0];
  if (statusLine === undefined) {
    throw new Error('Empty HTTP upgrade response');
  }

  const statusMatch = /^HTTP\/1\.1 (\d{3})(?: (.*))?$/.exec(statusLine);
  if (statusMatch === null) {
    throw new Error(`Malformed HTTP status line: ${statusLine}`);
  }

  const statusCode = Number(statusMatch[1]);
  const statusMessage = statusMatch[2] ?? '';
  const headers: IncomingHttpHeaders = {};
  let acceptHeaderSeen = false;

  for (let i = 1; i < lines.length; i += 1) {
    const line = lines[i]!;
    const colon = line.indexOf(':');
    if (colon <= 0) {
      throw new Error(`Malformed HTTP response header: ${line}`);
    }
    const name = line.slice(0, colon).trim().toLowerCase();
    const value = line.slice(colon + 1).trim();
    if (!HTTP_TOKEN_REGEX.test(name)) {
      throw new Error(`Invalid HTTP response header name: ${name}`);
    }
    if (name === 'sec-websocket-accept') {
      if (acceptHeaderSeen) {
        throw new Error('Duplicate Sec-WebSocket-Accept header');
      }
      acceptHeaderSeen = true;
      headers[name] = value;
      continue;
    }
    if (name === 'set-cookie') {
      const existing = headers['set-cookie'];
      if (existing === undefined) headers['set-cookie'] = [value];
      else existing.push(value);
      continue;
    }
    const existing = headers[name];
    if (existing === undefined) {
      headers[name] = value;
    } else if (Array.isArray(existing)) {
      existing.push(value);
    } else {
      headers[name] = `${existing}, ${value}`;
    }
  }

  return { statusCode, statusMessage, headers };
}

function validateAndFormatCustomHeaders(headers: Record<string, string> | undefined): {
  lines: string[];
  hasHost: boolean;
} {
  const lines: string[] = [];
  let hasHost = false;
  if (headers === undefined) return { lines, hasHost };

  for (const [name, value] of Object.entries(headers)) {
    if (!HTTP_TOKEN_REGEX.test(name)) {
      throw new Error(`Invalid HTTP header name: ${JSON.stringify(name)}`);
    }
    if (hasInvalidHeaderValue(value)) {
      throw new Error(`Invalid HTTP header value for ${name}`);
    }
    const lower = name.toLowerCase();
    if (RESERVED_HANDSHAKE_HEADERS.has(lower)) {
      throw new Error(`Cannot override WebSocket handshake header: ${name}`);
    }
    if (lower === 'host') {
      hasHost = true;
    }
    lines.push(`${name}: ${value}`);
  }
  return { lines, hasHost };
}

/**
 * Connect to an RFC 6455 WebSocket server over TLS (default) or plain TCP (`tls: false`).
 *
 * When TLS is enabled, `verifyTlsSocket(socket)` runs immediately on `'secureConnect'`
 * BEFORE any HTTP upgrade request or custom headers (such as `Authorization`) are sent.
 */
export function connectWebSocket(opts: ConnectWebSocketOptions): Promise<ConnectWebSocketResult> {
  return new Promise<ConnectWebSocketResult>((resolve, reject) => {
    const tlsOpts: tls.ConnectionOptions | null = opts.tls === false ? null : (opts.tls ?? {});
    const useTls = tlsOpts !== null;

    if (!useTls && opts.verifyTlsSocket !== undefined) {
      reject(new Error('verifyTlsSocket cannot be used when tls is disabled'));
      return;
    }
    if (opts.host.length === 0 || hasInvalidPathOrHostChar(opts.host)) {
      reject(new Error('Invalid WebSocket host'));
      return;
    }
    if (!Number.isInteger(opts.port) || opts.port < 1 || opts.port > 65535) {
      reject(new RangeError(`Invalid WebSocket port: ${String(opts.port)}`));
      return;
    }
    if (!opts.path.startsWith('/') || hasInvalidPathOrHostChar(opts.path)) {
      reject(new Error('Invalid WebSocket path'));
      return;
    }

    let customHeaders: { lines: string[]; hasHost: boolean };
    let resolvedWsOpts: ResolvedWsOptions;
    try {
      customHeaders = validateAndFormatCustomHeaders(opts.headers);
      resolvedWsOpts = resolveWsOptions(opts.wsOptions);
    } catch (err) {
      reject(err instanceof Error ? err : new Error(String(err)));
      return;
    }

    const timeoutMs = opts.timeoutMs ?? DEFAULT_CONNECT_TIMEOUT_MS;
    if (!Number.isFinite(timeoutMs) || timeoutMs < 0) {
      reject(new RangeError('timeoutMs must be a non-negative number'));
      return;
    }

    if (opts.signal?.aborted === true) {
      reject(new Error('WebSocket connection aborted'));
      return;
    }

    const key = randomBytes(16).toString('base64');
    const expectedAccept = Buffer.from(computeWebSocketAccept(key), 'utf8');

    const given = opts.socket;
    const socket: Duplex =
      tlsOpts !== null
        ? tls.connect(
            given !== undefined
              ? { ...tlsOpts, socket: given }
              : {
                  host: opts.host,
                  port: opts.port,
                  ...tlsOpts,
                },
          )
        : (given ??
          net.connect({
            host: opts.host,
            port: opts.port,
          }));

    let settled = false;
    let handshakeChunks: Buffer[] = [];
    let handshakeBytes = 0;
    let timeoutTimer: ReturnType<typeof setTimeout> | null = null;

    const cleanupHandshake = (): void => {
      if (timeoutTimer !== null) {
        clearTimeout(timeoutTimer);
        timeoutTimer = null;
      }
      socket.off('secureConnect', onConnected);
      socket.off('connect', onConnected);
      socket.off('data', onData);
      socket.off('error', onError);
      socket.off('end', onEnd);
      socket.off('close', onClose);
      opts.signal?.removeEventListener('abort', onAbort);
      handshakeChunks = [];
      handshakeBytes = 0;
    };

    const fail = (err: Error): void => {
      if (settled) return;
      settled = true;
      cleanupHandshake();
      socket.once('error', () => {
        // Prevent unhandled error event after rejection triggers destroy().
      });
      if (!socket.destroyed) {
        socket.destroy();
      }
      reject(err);
    };

    const onError = (err: Error): void => {
      fail(err);
    };

    const onEnd = (): void => {
      fail(new Error('Connection closed before WebSocket upgrade completed'));
    };

    const onClose = (): void => {
      fail(new Error('Socket closed before WebSocket upgrade completed'));
    };

    const onAbort = (): void => {
      fail(new Error('WebSocket connection aborted'));
    };

    const onData = (chunk: Buffer): void => {
      if (settled) return;
      handshakeChunks.push(chunk);
      handshakeBytes += chunk.length;

      const combined =
        handshakeChunks.length === 1 ? handshakeChunks[0]! : Buffer.concat(handshakeChunks, handshakeBytes);
      const headerEnd = combined.indexOf(HEADER_TERMINATOR);

      if (headerEnd === -1) {
        if (handshakeBytes > MAX_HTTP_RESPONSE_HEADER_BYTES) {
          fail(new Error('HTTP upgrade response headers exceed 16 KiB limit'));
          return;
        }
        handshakeChunks = [combined];
        return;
      }

      if (headerEnd + HEADER_TERMINATOR.length > MAX_HTTP_RESPONSE_HEADER_BYTES) {
        fail(new Error('HTTP upgrade response headers exceed 16 KiB limit'));
        return;
      }

      let parsed: { statusCode: number; statusMessage: string; headers: IncomingHttpHeaders };
      try {
        parsed = parseUpgradeResponseHeaders(combined.subarray(0, headerEnd).toString('latin1'));
      } catch (err) {
        fail(err instanceof Error ? err : new Error(String(err)));
        return;
      }

      if (parsed.statusCode !== 101) {
        const suffix = parsed.statusMessage.length > 0 ? ` ${parsed.statusMessage}` : '';
        const bodyStart = combined
          .subarray(
            headerEnd + HEADER_TERMINATOR.length,
            headerEnd + HEADER_TERMINATOR.length + MAX_UPGRADE_ERROR_BODY_BYTES,
          )
          .toString('utf8');
        fail(
          new WebSocketUpgradeError(
            parsed.statusCode,
            `WebSocket upgrade rejected with HTTP ${String(parsed.statusCode)}${suffix}`,
            bodyStart,
          ),
        );
        return;
      }

      const upgradeHeader = headerSingleValue(parsed.headers.upgrade)?.trim().toLowerCase();
      if (upgradeHeader !== 'websocket' || !headerContainsToken(parsed.headers.connection, 'upgrade')) {
        fail(new Error('Invalid WebSocket upgrade response headers'));
        return;
      }

      const actualAccept = headerSingleValue(parsed.headers['sec-websocket-accept']);
      if (actualAccept === null) {
        fail(new Error('Missing Sec-WebSocket-Accept header'));
        return;
      }
      const actualAcceptBuf = Buffer.from(actualAccept, 'utf8');
      if (actualAcceptBuf.length !== expectedAccept.length || !timingSafeEqual(actualAcceptBuf, expectedAccept)) {
        fail(new Error('Invalid Sec-WebSocket-Accept header'));
        return;
      }

      const leftover = Buffer.from(combined.subarray(headerEnd + HEADER_TERMINATOR.length));
      settled = true;
      cleanupHandshake();

      const ws = new RemoteWebSocket(socket, true, resolvedWsOpts, leftover, true);
      resolve({ ws, socket, headers: parsed.headers });
      if (opts.manualStart === true) return;
      // Schedule start AFTER resolving so `await connectWebSocket(...)` callers
      // can attach `ws.on('message', ...)` before leftover/incoming frames emit.
      void Promise.resolve().then(() => {
        ws.start();
      });
    };

    const onConnected = (): void => {
      if (settled) return;

      if (useTls && opts.verifyTlsSocket !== undefined) {
        try {
          opts.verifyTlsSocket(socket as tls.TLSSocket);
        } catch (err) {
          fail(err instanceof Error ? err : new Error(String(err)));
          return;
        }
      }

      if (socket instanceof net.Socket) {
        socket.setNoDelay(true);
        socket.setTimeout(0);
      }

      const requestLines = [
        `GET ${opts.path} HTTP/1.1`,
        ...(customHeaders.hasHost ? [] : [`Host: ${formatHostHeader(opts.host, opts.port, useTls)}`]),
        'Upgrade: websocket',
        'Connection: Upgrade',
        `Sec-WebSocket-Key: ${key}`,
        'Sec-WebSocket-Version: 13',
        ...customHeaders.lines,
        '',
        '',
      ];

      socket.on('data', onData);
      try {
        socket.write(requestLines.join('\r\n'));
      } catch (err) {
        fail(err instanceof Error ? err : new Error(String(err)));
      }
    };

    if (timeoutMs > 0) {
      timeoutTimer = setTimeout(() => {
        fail(new Error(`WebSocket connection timed out after ${String(timeoutMs)} ms`));
      }, timeoutMs);
      timeoutTimer.unref();
    }

    socket.on('error', onError);
    socket.once('end', onEnd);
    socket.once('close', onClose);
    opts.signal?.addEventListener('abort', onAbort, { once: true });
    if (useTls) {
      socket.once('secureConnect', onConnected);
    } else if (given !== undefined) {
      if (given.destroyed) fail(new Error('Socket closed before WebSocket upgrade completed'));
      else onConnected();
    } else {
      socket.once('connect', onConnected);
    }
  });
}

/**
 * Adapt a {@link RemoteWebSocket} to the dashboard {@link RpcPort} interface.
 *
 * Outgoing messages are JSON-serialized as UTF-8 text frames. Incoming text
 * frames are parsed with `JSON.parse`; binary frames and malformed JSON are
 * safely dropped rather than throwing out of the socket's event dispatch.
 * `onClose` fires at most once per `listen()` registration, including when the
 * socket is already closed at the time `listen()` is called.
 */
export function createWsRpcPort(ws: RemoteWebSocket): RpcPort {
  return {
    postMessage(message: unknown): void {
      if (ws.readyState !== 'open') return;
      const serialized = JSON.stringify(message);
      if (serialized === undefined) {
        throw new TypeError('RPC message cannot be JSON-serialized');
      }
      ws.send(serialized);
    },

    listen(events: RpcPortEvents): () => void {
      let detached = false;
      let closeFired = false;

      const deliverClose = (): void => {
        if (detached || closeFired) return;
        closeFired = true;
        events.onClose();
      };

      if (ws.readyState === 'closed') {
        queueMicrotask(deliverClose);
        return () => {
          detached = true;
        };
      }

      const onMessage = (data: string | Buffer, isBinary: boolean): void => {
        if (detached || closeFired || isBinary || typeof data !== 'string') return;
        let parsed: unknown;
        try {
          parsed = JSON.parse(data);
        } catch {
          return;
        }
        events.onMessage(parsed);
      };

      const onClose = (): void => {
        deliverClose();
      };

      ws.on('message', onMessage);
      ws.once('close', onClose);

      return () => {
        if (detached) return;
        detached = true;
        ws.off('message', onMessage);
        ws.off('close', onClose);
      };
    },

    close(): void {
      ws.close();
    },
  };
}
