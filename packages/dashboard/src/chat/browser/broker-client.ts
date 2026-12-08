/**
 * `mlx_browser`'s side of the wire: a call is booked with the host when its frame arrives, then run by its booking in
 * its turn (the request line out, the result text and for a screenshot one JPEG back). The host drives the tab; this
 * process never touches it. Any failure is a fixed `BROWSER_ERROR` text.
 */

import { randomBytes } from 'node:crypto';
import { connect } from 'node:net';

import type { BrowserCall } from './args.js';
import {
  askLine,
  BOOK_WAIT_MS,
  CLIENT_WAIT_MS,
  dropLine,
  readReplyLine,
  REPLY_MAX_BYTES,
  reserveLine,
  type BrokerReply,
} from './broker-wire.js';
import { formatErrorText } from './result-text.js';

export interface BrokerTarget {
  /** The socket path, or the named pipe on Windows. */
  endpoint: string;
  key: string;
}

/** The reply when the host is gone, refused the connection, broke the wire or did not answer in time. */
export function lostReply(): BrokerReply {
  return { text: formatErrorText('browser-error', 'the browser stopped answering'), image: null };
}

/** A new booking id for one `tools/call` frame. */
export function newBookingId(): string {
  return randomBytes(16).toString('hex');
}

/**
 * Writes one line the host answers by closing; resolves then, or after {@link BOOK_WAIT_MS}; never rejects. A line the
 * host writes first (`off` for a key it does not know) is read and dropped: unread, the close never comes, and the
 * run that follows gets the same answer.
 */
function tell(target: BrokerTarget, line: string): Promise<void> {
  return new Promise((resolve) => {
    const socket = connect(target.endpoint);
    const done = (): void => {
      clearTimeout(timer);
      socket.destroy();
      resolve();
    };
    const timer = setTimeout(done, BOOK_WAIT_MS);
    socket.on('connect', () => socket.write(line));
    socket.on('error', done);
    socket.on('close', done);
    socket.resume();
  });
}

/** Books `call` as `id`: the host binds the grant the request `toolCallId` minted, when it is for this call. */
export function reserveCall(target: BrokerTarget, id: string, toolCallId: string, call: BrowserCall): Promise<void> {
  return tell(target, reserveLine(target.key, id, toolCallId, call));
}

/** Drops the booking `id`, so the grant bound to it covers nothing; a booking that is gone stays gone. */
export function dropCall(target: BrokerTarget, id: string): Promise<void> {
  return tell(target, dropLine(target.key, id));
}

/** One call at once: booked under the request `toolCallId`, then run. */
export async function askBroker(
  target: BrokerTarget,
  call: BrowserCall,
  toolCallId: string,
  signal?: AbortSignal,
  waitMs = CLIENT_WAIT_MS,
): Promise<BrokerReply> {
  const id = newBookingId();
  await reserveCall(target, id, toolCallId, call);
  return runCall(target, id, signal, waitMs);
}

/**
 * Asks the host to run the call booked as `id` and resolves to its reply; never rejects. `signal` closes the
 * connection, which ends the call at the host; when it aborts before the call was written, the booking is dropped.
 */
export function runCall(
  target: BrokerTarget,
  id: string,
  signal?: AbortSignal,
  waitMs = CLIENT_WAIT_MS,
): Promise<BrokerReply> {
  if (signal?.aborted === true) return dropCall(target, id).then(lostReply);
  return new Promise((resolve) => {
    let done = false;
    let sent = false;
    const parts: Buffer[] = [];
    let size = 0;
    const socket = connect(target.endpoint);
    const finish = (reply: BrokerReply): void => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      socket.destroy();
      resolve(reply);
    };
    const onAbort = (): void => {
      if (sent) {
        finish(lostReply());
        return;
      }
      done = true;
      clearTimeout(timer);
      socket.destroy();
      void dropCall(target, id).then(() => resolve(lostReply()));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    const timer = setTimeout(() => finish(lostReply()), waitMs);
    socket.on('connect', () => {
      socket.write(askLine(target.key, id));
      sent = true;
    });
    socket.on('data', (chunk: Buffer) => {
      const end = chunk.indexOf(0x0a);
      const take = end === -1 ? chunk : chunk.subarray(0, end);
      size += take.length;
      if (size + 1 > REPLY_MAX_BYTES) return finish(lostReply());
      parts.push(take);
      if (end === -1) return;
      finish(readReplyLine(Buffer.concat(parts).toString('utf8')) ?? lostReply());
    });
    socket.on('error', () => finish(lostReply()));
    socket.on('close', () => finish(lostReply()));
  });
}
