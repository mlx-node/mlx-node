/**
 * `mlx_gmail`'s side of the wire: one connection to the host's local socket per tool call, the request line out, the
 * result text back. The host holds the Google token and makes the Google calls; this process never sees a token. Any
 * failure is a fixed `GMAIL_ERROR` text.
 */

import { connect } from 'node:net';

import { askLine, CLIENT_WAIT_MS, readReplyLine, REPLY_MAX_BYTES, type BrokerRequest } from './broker-wire.js';
import { formatErrorText } from './result-text.js';

export interface BrokerTarget {
  /** The socket path, or the named pipe on Windows. */
  endpoint: string;
  key: string;
}

/** Asks the host for one read and resolves to its result text; never rejects. */
export function askBroker(target: BrokerTarget, request: BrokerRequest, waitMs = CLIENT_WAIT_MS): Promise<string> {
  return new Promise((resolve) => {
    let done = false;
    const parts: Buffer[] = [];
    let size = 0;
    const socket = connect(target.endpoint);
    const finish = (text: string): void => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      socket.destroy();
      resolve(text);
    };
    const timer = setTimeout(() => finish(formatErrorText('timeout')), waitMs);
    socket.on('connect', () => socket.write(askLine(target.key, request)));
    socket.on('data', (chunk: Buffer) => {
      const end = chunk.indexOf(0x0a);
      const take = end === -1 ? chunk : chunk.subarray(0, end);
      size += take.length;
      if (size > REPLY_MAX_BYTES) return finish(formatErrorText('gmail-error'));
      parts.push(take);
      if (end === -1) return;
      const text = readReplyLine(Buffer.concat(parts).toString('utf8'));
      finish(text ?? formatErrorText('gmail-error'));
    });
    // No reply line: Portato is gone or refused the connection.
    socket.on('error', () => finish(formatErrorText('gmail-error')));
    socket.on('close', () => finish(formatErrorText('gmail-error')));
  });
}
