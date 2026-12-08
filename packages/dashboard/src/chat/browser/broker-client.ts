/**
 * `mlx_browser`'s side of the wire: one connection to the host's local socket per tool call, the request line out,
 * the result text (and for a screenshot one JPEG) back. The host drives the tab; this process never touches it. Any
 * failure is a fixed `BROWSER_ERROR` text.
 */

import { connect } from 'node:net';

import type { BrowserCall } from './args.js';
import { askLine, CLIENT_WAIT_MS, readReplyLine, REPLY_MAX_BYTES, type BrokerReply } from './broker-wire.js';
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
 * Asks the host for one call and resolves to its reply; never rejects. `signal` closes the connection, which ends the
 * call at the host.
 */
export function askBroker(
  target: BrokerTarget,
  call: BrowserCall,
  signal?: AbortSignal,
  waitMs = CLIENT_WAIT_MS,
): Promise<BrokerReply> {
  if (signal?.aborted === true) return Promise.resolve(lostReply());
  return new Promise((resolve) => {
    let done = false;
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
    const onAbort = (): void => finish(lostReply());
    signal?.addEventListener('abort', onAbort, { once: true });
    const timer = setTimeout(() => finish(lostReply()), waitMs);
    socket.on('connect', () => socket.write(askLine(target.key, call)));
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
