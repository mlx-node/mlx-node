/**
 * `mlx_imessage`'s side of the wire: one connection to the host's local socket per tool call, the request line out,
 * the result text back. The host reads the message mirror and prepares drafts; this process holds no secrets and
 * touches no local database or external host. Any failure is a fixed `IMESSAGE_ERROR` text.
 */

import { connect, type Socket } from 'node:net';

import { askLine, CLIENT_WAIT_MS, readReplyLine, REPLY_MAX_BYTES, type IMessageBrokerRequest } from './broker-wire.js';
import { formatErrorText } from './result-text.js';

export interface BrokerTarget {
  /** The socket path, or the named pipe on Windows. */
  endpoint: string;
  key: string;
}

/** Asks the host for one iMessage operation and resolves to its result text; never rejects. */
export function askBroker(
  target: BrokerTarget,
  request: IMessageBrokerRequest,
  waitMs = CLIENT_WAIT_MS,
): Promise<string> {
  return new Promise((resolve) => {
    let done = false;
    const parts: Buffer[] = [];
    let size = 0;
    let socket: Socket;
    try {
      socket = connect(target.endpoint);
    } catch {
      resolve(formatErrorText('imessage-error'));
      return;
    }
    const finish = (text: string): void => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      socket.destroy();
      resolve(text);
    };
    const timer = setTimeout(() => finish(formatErrorText('imessage-error')), waitMs);
    socket.on('connect', () => {
      try {
        socket.write(askLine(target.key, request));
      } catch {
        finish(formatErrorText('imessage-error'));
      }
    });
    socket.on('data', (chunk: Buffer) => {
      const end = chunk.indexOf(0x0a);
      const take = end === -1 ? chunk : chunk.subarray(0, end);
      size += take.length;
      if (size > REPLY_MAX_BYTES) return finish(formatErrorText('imessage-error'));
      parts.push(take);
      if (end === -1) return;
      const text = readReplyLine(Buffer.concat(parts, size).toString('utf8'));
      finish(text ?? formatErrorText('imessage-error'));
    });
    // No reply line: Portato is gone or refused the connection.
    socket.on('error', () => finish(formatErrorText('imessage-error')));
    socket.on('close', () => finish(formatErrorText('imessage-error')));
  });
}
