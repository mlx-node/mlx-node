/**
 * `mlx_personal`'s side of the wire: one connection to the host's local socket per tool call, the request line out, the
 * result text back. A failure is a result too: no reply line is `failed`, no reply in time `timeout`. `signal` aborting
 * closes the connection, which ends the host's call.
 */

import { connect } from 'node:net';

import { askLine, CLIENT_WAIT_MS, PERSONAL_REPLY_MAX, readReplyLine, type PersonalAsk } from './broker-wire.js';
import { errorText } from './result-text.js';

/** Asks the host for one call and resolves to its result text; never rejects. */
export function askPersonal(
  endpoint: string,
  ask: PersonalAsk,
  signal?: AbortSignal,
  waitMs = CLIENT_WAIT_MS,
): Promise<string> {
  if (signal?.aborted === true) return Promise.resolve(errorText('failed'));
  return new Promise((resolve) => {
    let done = false;
    const parts: Buffer[] = [];
    let size = 0;
    const socket = connect(endpoint);
    const finish = (text: string): void => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', lost);
      socket.destroy();
      resolve(text);
    };
    const lost = (): void => finish(errorText('failed'));
    const timer = setTimeout(() => finish(errorText('timeout')), waitMs);
    signal?.addEventListener('abort', lost, { once: true });
    socket.on('connect', () => socket.write(askLine(ask)));
    socket.on('data', (chunk: Buffer) => {
      const end = chunk.indexOf(0x0a);
      const take = end === -1 ? chunk : chunk.subarray(0, end);
      size += take.length;
      if (size + 1 > PERSONAL_REPLY_MAX) return lost();
      parts.push(take);
      if (end !== -1) finish(readReplyLine(Buffer.concat(parts).toString('utf8')) ?? errorText('failed'));
    });
    // No reply line: Portato is gone or refused the connection.
    socket.on('error', lost);
    socket.on('close', lost);
  });
}
