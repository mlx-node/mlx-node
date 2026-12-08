/**
 * The relay's binary frame protocol (version 1). Every WebSocket message on either leg holds one or more frames; all
 * integers are big-endian.
 *
 * - Client leg (client <-> relay): `[len u32][type u8][stream u32][payload]`
 * - Host leg (relay <-> host): `[len u32][type u8][conn u32][stream u32][payload]`
 *
 * `len` counts the bytes after itself. The relay adds `conn` on the way to the host and strips it on the way back,
 * so it keeps no per-stream state.
 */

export const RELAY_PROTOCOL_HEADER = 'x-portato-relay-protocol';
export const RELAY_PROTOCOL_VERSION = '1';
export const RELAY_ACCESS_KEY_HEADER = 'x-portato-relay-key';
export const RELAY_HOST_PATH = '/v1/host';
export const RELAY_CONNECT_PATH = '/v1/connect';

export const FRAME_OPEN = 1;
export const FRAME_DATA = 2;
export const FRAME_WINDOW = 3;
export const FRAME_FIN = 4;
export const FRAME_RESET = 5;
export const FRAME_CONN_OPEN = 6;
export const FRAME_CONN_CLOSE = 7;

/** Bytes each side may send on a stream before the other side grants more with a WINDOW frame. */
export const INITIAL_WINDOW_BYTES = 256 * 1024;
export const MAX_DATA_PAYLOAD_BYTES = 64 * 1024;
export const MAX_RESET_REASON_BYTES = 256;
export const MAX_CONN_OPEN_PAYLOAD_BYTES = 1024;
/** Cloudflare bills incoming WebSocket messages, so small frames are sent together. */
export const FLUSH_DELAY_MS = 5;
export const FLUSH_BYTES = 64 * 1024;
export const MAX_MESSAGE_BYTES = 1024 * 1024;
export const MAX_FRAMES_PER_MESSAGE = 256;
export const WINDOW_PAYLOAD_BYTES = 4;
/** The relay puts a 4-byte `conn` into each frame from a client, so the host reads messages up to this size. */
export const MAX_HOST_LEG_MESSAGE_BYTES = MAX_MESSAGE_BYTES + MAX_FRAMES_PER_MESSAGE * 4;

/** The relay closes client sockets with this code while the host is not connected. */
export const CLOSE_HOST_OFFLINE = 4004;
/** The relay closes an older host socket with this code when a newer one connects. */
export const CLOSE_HOST_REPLACED = 4000;

const CLIENT_HEADER_BYTES = 9;
const HOST_HEADER_BYTES = 13;
const MAX_U32 = 0xffff_ffff;

export type RelayLeg = 'client' | 'host';

export interface RelayFrame {
  type: number;
  /** Always 0 on the client leg. */
  conn: number;
  stream: number;
  payload: Buffer;
}

export class RelayProtocolError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RelayProtocolError';
  }
}

function headerBytes(leg: RelayLeg): number {
  return leg === 'client' ? CLIENT_HEADER_BYTES : HOST_HEADER_BYTES;
}

function isU32(value: number): boolean {
  return Number.isInteger(value) && value >= 0 && value <= MAX_U32;
}

export function isKnownFrameType(type: number): boolean {
  return type >= FRAME_OPEN && type <= FRAME_CONN_CLOSE;
}

/** Whether a frame of `type` may carry `bytes` of payload on `leg`; the relay's own frames are host-leg only. */
function frameFits(leg: RelayLeg, type: number, bytes: number): boolean {
  switch (type) {
    case FRAME_OPEN:
    case FRAME_FIN:
      return bytes === 0;
    case FRAME_DATA:
      return bytes <= MAX_DATA_PAYLOAD_BYTES;
    case FRAME_WINDOW:
      return bytes === WINDOW_PAYLOAD_BYTES;
    case FRAME_RESET:
      return bytes <= MAX_RESET_REASON_BYTES;
    case FRAME_CONN_OPEN:
      return leg === 'host' && bytes <= MAX_CONN_OPEN_PAYLOAD_BYTES;
    case FRAME_CONN_CLOSE:
      return leg === 'host' && bytes === 0;
    default:
      return false;
  }
}

/** One frame's bytes for `leg`. */
export function encodeFrame(leg: RelayLeg, type: number, conn: number, stream: number, payload?: Buffer): Buffer {
  if (!isKnownFrameType(type)) throw new RangeError(`Unknown relay frame type ${String(type)}`);
  if (!isU32(stream) || (leg === 'host' && !isU32(conn))) throw new RangeError('Relay ids must be u32');
  const body = payload ?? Buffer.alloc(0);
  const header = headerBytes(leg);
  const out = Buffer.allocUnsafe(header + body.length);
  out.writeUInt32BE(header - 4 + body.length, 0);
  out.writeUInt8(type, 4);
  if (leg === 'host') {
    out.writeUInt32BE(conn, 5);
    out.writeUInt32BE(stream, 9);
  } else {
    out.writeUInt32BE(stream, 5);
  }
  body.copy(out, header);
  return out;
}

/**
 * Every frame of one message; throws {@link RelayProtocolError} on a truncated or unknown frame, a frame over the size
 * its type allows, or more than {@link MAX_FRAMES_PER_MESSAGE} frames.
 */
export function decodeFrames(leg: RelayLeg, message: Buffer): RelayFrame[] {
  const header = headerBytes(leg);
  const frames: RelayFrame[] = [];
  let offset = 0;
  while (offset < message.length) {
    if (frames.length === MAX_FRAMES_PER_MESSAGE) throw new RelayProtocolError('Too many relay frames in a message');
    if (message.length - offset < header) throw new RelayProtocolError('Truncated relay frame header');
    const len = message.readUInt32BE(offset);
    if (len < header - 4 || len > message.length - offset - 4) throw new RelayProtocolError('Bad relay frame length');
    const type = message.readUInt8(offset + 4);
    if (!isKnownFrameType(type)) throw new RelayProtocolError(`Unknown relay frame type ${String(type)}`);
    if (!frameFits(leg, type, len + 4 - header)) {
      throw new RelayProtocolError(`Relay frame of type ${String(type)} breaks its limits`);
    }
    const conn = leg === 'host' ? message.readUInt32BE(offset + 5) : 0;
    const stream = message.readUInt32BE(offset + header - 4);
    const end = offset + 4 + len;
    frames.push({ type, conn, stream, payload: message.subarray(offset + header, end) });
    offset = end;
  }
  return frames;
}

export function encodeWindowCredit(bytes: number): Buffer {
  const out = Buffer.allocUnsafe(4);
  out.writeUInt32BE(bytes, 0);
  return out;
}

export function decodeWindowCredit(payload: Buffer): number | null {
  return payload.length === 4 ? payload.readUInt32BE(0) : null;
}

/** A reset reason cut to {@link MAX_RESET_REASON_BYTES} UTF-8 bytes without splitting a character. */
export function encodeResetReason(reason: string): Buffer {
  const buf = Buffer.from(reason, 'utf8');
  if (buf.length <= MAX_RESET_REASON_BYTES) return buf;
  let end = MAX_RESET_REASON_BYTES;
  while (end > 0 && (buf[end]! & 0xc0) === 0x80) end -= 1;
  return buf.subarray(0, end);
}

/** The client address the relay saw, from a CONN_OPEN payload; null when it is not `{ "ip": string }`. */
export function decodeConnOpen(payload: Buffer): { ip: string } | null {
  if (payload.length > MAX_CONN_OPEN_PAYLOAD_BYTES) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(payload.toString('utf8'));
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  const ip = (parsed as Record<string, unknown>).ip;
  if (typeof ip !== 'string' || ip.length === 0 || ip.length > 64) return null;
  for (let i = 0; i < ip.length; i += 1) {
    const code = ip.charCodeAt(i);
    if (code <= 0x20 || code >= 0x7f) return null;
  }
  return { ip };
}

export interface FrameWriterOptions {
  send: (message: Buffer) => void;
  flushDelayMs?: number;
  flushBytes?: number;
  maxMessageBytes?: number;
  maxFrames?: number;
}

/**
 * Collects frames into messages: a message goes out {@link FLUSH_DELAY_MS} after its first frame, or at once when it
 * reaches {@link FLUSH_BYTES} or {@link MAX_FRAMES_PER_MESSAGE} frames. A message never exceeds
 * {@link MAX_MESSAGE_BYTES}.
 */
export class FrameWriter {
  private readonly _send: (message: Buffer) => void;
  private readonly _flushDelayMs: number;
  private readonly _flushBytes: number;
  private readonly _maxMessageBytes: number;
  private readonly _maxFrames: number;
  private _pending: Buffer[] = [];
  private _pendingBytes = 0;
  private _timer: ReturnType<typeof setTimeout> | null = null;
  private _closed = false;

  constructor(opts: FrameWriterOptions) {
    this._send = opts.send;
    this._flushDelayMs = opts.flushDelayMs ?? FLUSH_DELAY_MS;
    this._flushBytes = opts.flushBytes ?? FLUSH_BYTES;
    this._maxMessageBytes = opts.maxMessageBytes ?? MAX_MESSAGE_BYTES;
    this._maxFrames = opts.maxFrames ?? MAX_FRAMES_PER_MESSAGE;
  }

  get pendingBytes(): number {
    return this._pendingBytes;
  }

  push(frame: Buffer): void {
    if (this._closed) return;
    if (frame.length > this._maxMessageBytes) throw new RangeError('Relay frame exceeds the message limit');
    if (this._pendingBytes + frame.length > this._maxMessageBytes) this.flush();
    this._pending.push(frame);
    this._pendingBytes += frame.length;
    if (this._pendingBytes >= this._flushBytes || this._pending.length >= this._maxFrames) {
      this.flush();
      return;
    }
    if (this._timer === null) {
      this._timer = setTimeout(() => {
        this._timer = null;
        this.flush();
      }, this._flushDelayMs);
      this._timer.unref?.();
    }
  }

  flush(): void {
    if (this._timer !== null) {
      clearTimeout(this._timer);
      this._timer = null;
    }
    if (this._pending.length === 0) return;
    const message = this._pending.length === 1 ? this._pending[0]! : Buffer.concat(this._pending, this._pendingBytes);
    this._pending = [];
    this._pendingBytes = 0;
    this._send(message);
  }

  /** Drops anything not yet sent. */
  close(): void {
    this._closed = true;
    if (this._timer !== null) {
      clearTimeout(this._timer);
      this._timer = null;
    }
    this._pending = [];
    this._pendingBytes = 0;
  }
}
