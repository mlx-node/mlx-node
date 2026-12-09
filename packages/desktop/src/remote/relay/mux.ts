/**
 * Byte streams over one relay connection: each stream is a `Duplex` with its own end-to-end flow control (a sender
 * may have at most the granted window in flight; the receiver grants more as its reader takes data). The session
 * never touches the WebSocket itself: it gets frames through {@link MuxSession.handleFrame} and sends them through
 * `sendFrame`.
 */

import { Duplex } from 'node:stream';

import {
  decodeWindowCredit,
  encodeResetReason,
  encodeWindowCredit,
  FRAME_DATA,
  FRAME_FIN,
  FRAME_OPEN,
  FRAME_RESET,
  FRAME_WINDOW,
  INITIAL_WINDOW_BYTES,
  MAX_DATA_PAYLOAD_BYTES,
} from './protocol.js';

export type MuxRole = 'client' | 'host';

export interface MuxSessionOptions {
  /** A client opens streams (odd ids from 1); a host accepts them. */
  role: MuxRole;
  sendFrame: (type: number, stream: number, payload?: Buffer) => void;
  /** Host role: a stream the peer opened. */
  onStream?: (stream: MuxStream) => void;
  /** Called after a stream opens or closes. */
  onStreamCountChange?: (count: number) => void;
  initialWindowBytes?: number;
  maxDataPayloadBytes?: number;
  maxStreams?: number;
}

const DEFAULT_MAX_STREAMS = 256;
const MAX_WINDOW_BYTES = 0x7fff_ffff;

/**
 * A payload is a view into its whole WebSocket message (up to 1 MiB). Until a reader takes it, it sits in this
 * stream's queue or read buffer, so it gets memory of its own: what a stalled stream holds is then what its window
 * charged, not one message per byte.
 */
function ownCopy(payload: Buffer): Buffer {
  const own = Buffer.allocUnsafeSlow(payload.length);
  payload.copy(own);
  return own;
}

interface PendingWrite {
  chunk: Buffer;
  offset: number;
  callback: (error?: Error | null) => void;
}

export class MuxStream extends Duplex {
  readonly id: number;
  private readonly _session: MuxSession;
  private _sendWindow: number;
  private _pendingWrite: PendingWrite | null = null;
  private _recvAllowance: number;
  private _unacked = 0;
  private readonly _recvQueue: Buffer[] = [];
  private _wantRead = false;
  private _remoteFin = false;
  private _endPushed = false;
  private _localFin = false;
  private _resetReceived = false;
  private _sessionGone = false;

  /** @internal */
  constructor(session: MuxSession, id: number, windowBytes: number) {
    super({ allowHalfOpen: true });
    this._session = session;
    this.id = id;
    this._sendWindow = windowBytes;
    this._recvAllowance = windowBytes;
  }

  override _write(chunk: Buffer, _encoding: BufferEncoding, callback: (error?: Error | null) => void): void {
    this._pendingWrite = { chunk, offset: 0, callback };
    this._pump();
  }

  override _final(callback: (error?: Error | null) => void): void {
    if (!this._sessionGone) {
      this._localFin = true;
      this._session._send(FRAME_FIN, this.id);
    }
    callback();
  }

  override _read(): void {
    this._wantRead = true;
    this._drainReceived();
  }

  override _destroy(error: Error | null, callback: (error?: Error | null) => void): void {
    const pending = this._pendingWrite;
    this._pendingWrite = null;
    // Like a TCP close after FIN: no reset unless something went wrong; late data from the peer is reset then.
    const quiet = this._localFin && (error === null || this._remoteFin);
    if (!this._resetReceived && !this._sessionGone && !quiet) {
      this._session._send(FRAME_RESET, this.id, encodeResetReason(error?.message ?? 'Stream closed'));
    }
    this._session._remove(this);
    pending?.callback(error ?? new Error('Relay stream closed'));
    callback(error);
  }

  /** @internal */
  _onData(payload: Buffer): void {
    if (this._remoteFin || this._endPushed) {
      this.destroy(new Error('Relay stream sent data after FIN'));
      return;
    }
    if (payload.length > this._recvAllowance) {
      this.destroy(new Error('Relay stream exceeded its flow control window'));
      return;
    }
    this._recvAllowance -= payload.length;
    if (payload.length > 0) this._recvQueue.push(ownCopy(payload));
    this._drainReceived();
  }

  /** @internal */
  _onWindow(credit: number): void {
    this._sendWindow = Math.min(MAX_WINDOW_BYTES, this._sendWindow + credit);
    this._pump();
  }

  /** @internal */
  _onFin(): void {
    this._remoteFin = true;
    this._drainReceived();
  }

  /** @internal */
  _onReset(reason: string): void {
    this._resetReceived = true;
    this.destroy(new Error(reason.length > 0 ? reason : 'Relay stream reset by peer'));
  }

  /** @internal The connection under the session is gone: nothing more can be sent. */
  _onSessionGone(error: Error): void {
    this._sessionGone = true;
    this.destroy(error);
  }

  private _pump(): void {
    const pending = this._pendingWrite;
    if (pending === null || this.destroyed) return;
    const maxPayload = this._session.maxDataPayloadBytes;
    while (pending.offset < pending.chunk.length && this._sendWindow > 0) {
      const size = Math.min(pending.chunk.length - pending.offset, this._sendWindow, maxPayload);
      this._session._send(FRAME_DATA, this.id, pending.chunk.subarray(pending.offset, pending.offset + size));
      pending.offset += size;
      this._sendWindow -= size;
    }
    if (pending.offset >= pending.chunk.length) {
      this._pendingWrite = null;
      pending.callback();
    }
  }

  private _drainReceived(): void {
    while (this._wantRead && this._recvQueue.length > 0) {
      const chunk = this._recvQueue.shift()!;
      this._unacked += chunk.length;
      this._wantRead = this.push(chunk);
    }
    if (this._remoteFin && this._recvQueue.length === 0 && !this._endPushed) {
      this._endPushed = true;
      this.push(null);
    }
    if (this._unacked > 0 && this._unacked >= this._session.windowBytes / 2 && !this.destroyed && !this._endPushed) {
      const credit = this._unacked;
      this._unacked = 0;
      this._recvAllowance += credit;
      this._session._send(FRAME_WINDOW, this.id, encodeWindowCredit(credit));
    }
  }
}

export class MuxSession {
  readonly role: MuxRole;
  readonly windowBytes: number;
  readonly maxDataPayloadBytes: number;
  private readonly _sendFrame: (type: number, stream: number, payload?: Buffer) => void;
  private readonly _onStream: ((stream: MuxStream) => void) | undefined;
  private readonly _onStreamCountChange: ((count: number) => void) | undefined;
  private readonly _maxStreams: number;
  private readonly _streams = new Map<number, MuxStream>();
  private _nextId = 1;
  private _destroyed = false;

  constructor(opts: MuxSessionOptions) {
    this.role = opts.role;
    this._sendFrame = opts.sendFrame;
    this._onStream = opts.onStream;
    this._onStreamCountChange = opts.onStreamCountChange;
    this.windowBytes = opts.initialWindowBytes ?? INITIAL_WINDOW_BYTES;
    this.maxDataPayloadBytes = opts.maxDataPayloadBytes ?? MAX_DATA_PAYLOAD_BYTES;
    this._maxStreams = opts.maxStreams ?? DEFAULT_MAX_STREAMS;
  }

  get destroyed(): boolean {
    return this._destroyed;
  }

  get streamCount(): number {
    return this._streams.size;
  }

  openStream(): MuxStream {
    if (this.role !== 'client') throw new Error('Only a client opens relay streams');
    if (this._destroyed) throw new Error('Relay session is closed');
    if (this._streams.size >= this._maxStreams) throw new Error('Too many relay streams');
    const id = this._nextId;
    this._nextId += 2;
    const stream = new MuxStream(this, id, this.windowBytes);
    this._streams.set(id, stream);
    this._sendFrame(FRAME_OPEN, id);
    this._onStreamCountChange?.(this._streams.size);
    return stream;
  }

  handleFrame(type: number, id: number, payload: Buffer): void {
    if (this._destroyed) return;
    if (type === FRAME_OPEN) {
      this._handleOpen(id);
      return;
    }
    const stream = this._streams.get(id);
    if (stream === undefined) {
      if (type === FRAME_DATA) this._sendFrame(FRAME_RESET, id, encodeResetReason('Relay stream is closed'));
      return;
    }
    switch (type) {
      case FRAME_DATA:
        stream._onData(payload);
        return;
      case FRAME_WINDOW: {
        const credit = decodeWindowCredit(payload);
        if (credit === null) stream.destroy(new Error('Bad relay WINDOW frame'));
        else stream._onWindow(credit);
        return;
      }
      case FRAME_FIN:
        stream._onFin();
        return;
      case FRAME_RESET:
        stream._onReset(payload.toString('utf8'));
        return;
      default:
        return;
    }
  }

  /** Ends every stream without telling the peer: the connection under them is gone. */
  destroy(error?: Error): void {
    if (this._destroyed) return;
    this._destroyed = true;
    const reason = error ?? new Error('Relay connection closed');
    for (const stream of Array.from(this._streams.values())) {
      stream._onSessionGone(reason);
    }
    this._streams.clear();
  }

  /** @internal */
  _send(type: number, id: number, payload?: Buffer): void {
    if (this._destroyed) return;
    this._sendFrame(type, id, payload);
  }

  /** @internal */
  _remove(stream: MuxStream): void {
    if (this._streams.get(stream.id) !== stream) return;
    this._streams.delete(stream.id);
    this._onStreamCountChange?.(this._streams.size);
  }

  private _handleOpen(id: number): void {
    if (this.role !== 'host' || id % 2 === 0 || this._streams.has(id)) {
      this._sendFrame(FRAME_RESET, id, encodeResetReason('Bad relay OPEN'));
      return;
    }
    if (this._streams.size >= this._maxStreams) {
      this._sendFrame(FRAME_RESET, id, encodeResetReason('Too many relay streams'));
      return;
    }
    const stream = new MuxStream(this, id, this.windowBytes);
    this._streams.set(id, stream);
    this._onStreamCountChange?.(this._streams.size);
    if (this._onStream === undefined) {
      stream.destroy(new Error('Relay streams are not accepted here'));
      return;
    }
    this._onStream(stream);
  }
}
