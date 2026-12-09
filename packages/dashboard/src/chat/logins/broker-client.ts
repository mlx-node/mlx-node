/**
 * `mlx_logins`' side of the wire: one connection to the host's local socket per tool call, the request line out, the
 * answer back, read with exactly its keys for the tool asked. This process never sees a password or a code: the host
 * and MAIN fill the page. Any failure is an answer too: no reply line is `unavailable`, no reply in time `timed_out`.
 * `signal` aborting closes the connection, which ends the host's call (`unavailable`).
 */

import { connect } from 'node:net';

import {
  askLine,
  CLIENT_WAIT_MS,
  LOGINS_REPLY_MAX,
  loginsFailure,
  readReplyLine,
  type LoginsAnswer,
  type LoginsRequest,
} from './broker-wire.js';

export interface BrokerTarget {
  /** The socket path, or the named pipe on Windows. */
  endpoint: string;
  key: string;
}

/** Asks the host for one tool call and resolves to its answer; never rejects. */
export function askLogins(
  target: BrokerTarget,
  request: LoginsRequest,
  waitMs = CLIENT_WAIT_MS,
  signal?: AbortSignal,
): Promise<LoginsAnswer> {
  if (signal?.aborted === true) return Promise.resolve(loginsFailure('unavailable'));
  return new Promise((resolve) => {
    let done = false;
    const parts: Buffer[] = [];
    let size = 0;
    const socket = connect(target.endpoint);
    const stop = (): void => finish(loginsFailure('unavailable'));
    const finish = (answer: LoginsAnswer): void => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', stop);
      socket.destroy();
      resolve(answer);
    };
    const timer = setTimeout(() => finish(loginsFailure('timed_out')), waitMs);
    signal?.addEventListener('abort', stop, { once: true });
    socket.on('connect', () => socket.write(askLine(target.key, request)));
    socket.on('data', (chunk: Buffer) => {
      const end = chunk.indexOf(0x0a);
      const take = end === -1 ? chunk : chunk.subarray(0, end);
      size += take.length;
      if (size + 1 > LOGINS_REPLY_MAX) return finish(loginsFailure('unavailable'));
      parts.push(take);
      if (end === -1) return;
      const answer = readReplyLine(Buffer.concat(parts).toString('utf8'), request.tool);
      finish(answer ?? loginsFailure('unavailable'));
    });
    // No reply line: Portato is gone or refused the connection.
    socket.on('error', () => finish(loginsFailure('unavailable')));
    socket.on('close', () => finish(loginsFailure('unavailable')));
  });
}
