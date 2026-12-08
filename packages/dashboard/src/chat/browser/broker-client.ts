/**
 * `mlx_browser`'s side of the wire: one connection to the host's local socket per tool call, the request line out,
 * the result text (and for a screenshot one JPEG) back. The host drives the tab; this process never touches it. Any
 * failure is a fixed `BROWSER_ERROR` text.
 */

import { connect } from 'node:net';

import type { BrowserCall } from './args.js';
import {
  askLine,
  CLIENT_WAIT_MS,
  readReplyLine,
  REPLY_MAX_BYTES,
  RETIRE_WAIT_MS,
  retireLine,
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

/**
 * Tells the host that `call` will not come, so the grant it would have used covers no later call (a grant names its
 * owner, and the next identical call may be another owner's). Resolves once the host closed the connection, or after
 * {@link RETIRE_WAIT_MS}; never rejects.
 */
export function retireGrant(target: BrokerTarget, call: BrowserCall): Promise<void> {
  return new Promise((resolve) => {
    const socket = connect(target.endpoint);
    const done = (): void => {
      clearTimeout(timer);
      socket.destroy();
      resolve();
    };
    const timer = setTimeout(done, RETIRE_WAIT_MS);
    socket.on('connect', () => socket.write(retireLine(target.key, call)));
    socket.on('error', done);
    socket.on('close', done);
  });
}

/**
 * Asks the host for one call and resolves to its reply; never rejects. `signal` closes the connection, which ends the
 * call at the host; when it aborts before the call was written, the call's grant is retired first.
 */
export function askBroker(
  target: BrokerTarget,
  call: BrowserCall,
  signal?: AbortSignal,
  waitMs = CLIENT_WAIT_MS,
): Promise<BrokerReply> {
  if (signal?.aborted === true) return retireGrant(target, call).then(lostReply);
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
      void retireGrant(target, call).then(() => resolve(lostReply()));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    const timer = setTimeout(() => finish(lostReply()), waitMs);
    socket.on('connect', () => {
      socket.write(askLine(target.key, call));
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
