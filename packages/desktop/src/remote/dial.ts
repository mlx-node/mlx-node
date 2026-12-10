/**
 * The one way a client reaches a paired Mac: a byte stream (direct TCP, or a stream through the Mac's relay), then
 * PQ TLS over it, verified before any application byte is sent.
 */

import type { Duplex } from 'node:stream';
import tls from 'node:tls';

import { createPqTlsClientOptions, verifyPqSocket } from './pq-tls.js';
import type { RelayEndpoint } from './relay/address.js';
import type { RemoteDialer, RemotePath } from './relay/dialer.js';

/** Stands in for the Host header when the Mac is known only by its relay. Inside TLS, so never seen on the wire. */
export const RELAY_ONLY_HOST_HEADER = 'portato.invalid';

export interface RemoteRoute {
  dialer: RemoteDialer;
  hostId: string | null;
  relay: RelayEndpoint | null;
}

export interface DialPqTlsOptions {
  /** Empty when the Mac is known only by its relay. */
  host: string;
  port: number;
  expectedFingerprint256?: string;
  servername?: string;
  timeoutMs: number;
  signal?: AbortSignal;
  /** Without it the dial is a plain direct TLS connection. */
  via?: RemoteRoute | null;
}

export interface DialedPqTls {
  socket: tls.TLSSocket;
  protocol: string;
  pqGroup: string;
  fingerprint256: string;
  path: RemotePath;
}

export class PqTlsDialError extends Error {
  /** The byte stream opened, so the failure was in the TLS handshake or its verification. */
  readonly afterStream: boolean;

  constructor(message: string, afterStream: boolean) {
    super(message);
    this.name = 'PqTlsDialError';
    this.afterStream = afterStream;
  }
}

function bareHost(host: string): string {
  return host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
}

export function hostHeaderFor(host: string, port: number, defaultPort: number): string {
  if (host.length === 0) return RELAY_ONLY_HOST_HEADER;
  const bare = bareHost(host);
  const formatted = bare.includes(':') ? `[${bare}]` : bare;
  return port === defaultPort ? formatted : `${formatted}:${String(port)}`;
}

function handshake(
  socket: tls.TLSSocket,
  expectedFingerprint256: string | undefined,
  timeoutMs: number,
  signal: AbortSignal | undefined,
  path: RemotePath,
): Promise<DialedPqTls> {
  return new Promise<DialedPqTls>((resolve, reject) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const cleanup = (): void => {
      if (timer !== null) clearTimeout(timer);
      timer = null;
      socket.off('secureConnect', onSecureConnect);
      socket.off('error', onError);
      socket.off('close', onClose);
      signal?.removeEventListener('abort', onAbort);
    };

    const fail = (err: Error): void => {
      if (settled) return;
      settled = true;
      cleanup();
      socket.once('error', () => {});
      if (!socket.destroyed) socket.destroy();
      reject(err);
    };

    const onError = (err: Error): void => fail(err);
    const onClose = (): void => fail(new Error('TLS socket closed before handshake completed'));
    const onAbort = (): void => fail(new Error('PQ TLS connection aborted'));

    const onSecureConnect = (): void => {
      const check = verifyPqSocket(socket, expectedFingerprint256);
      if (!check.ok) {
        fail(new Error(`PQ TLS verification failed: ${check.reason}`));
        return;
      }
      settled = true;
      cleanup();
      resolve({
        socket,
        protocol: check.protocol,
        pqGroup: check.pqGroup,
        fingerprint256: check.fingerprint256,
        path,
      });
    };

    if (signal?.aborted === true) {
      fail(new Error('PQ TLS connection aborted'));
      return;
    }
    if (timeoutMs > 0) {
      timer = setTimeout(() => fail(new Error(`PQ TLS connection timed out after ${String(timeoutMs)} ms`)), timeoutMs);
      timer.unref();
    }
    socket.once('secureConnect', onSecureConnect);
    socket.on('error', onError);
    socket.once('close', onClose);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export async function dialVerifiedPqTls(opts: DialPqTlsOptions): Promise<DialedPqTls> {
  if (opts.signal?.aborted === true) throw new Error('PQ TLS connection aborted');
  const via = opts.via ?? null;
  if (via === null) {
    const socket = tls.connect(
      createPqTlsClientOptions({
        host: bareHost(opts.host),
        port: opts.port,
        expectedFingerprint256: opts.expectedFingerprint256,
        servername: opts.servername,
      }),
    );
    return await handshake(socket, opts.expectedFingerprint256, opts.timeoutMs, opts.signal, 'direct');
  }

  return await via.dialer.connect(
    { hostId: via.hostId, host: opts.host, port: opts.port, relay: via.relay },
    opts.timeoutMs,
    async (stream: Duplex, path: RemotePath, timeoutMs: number): Promise<DialedPqTls> => {
      // No SNI through the relay: the inner ClientHello is plaintext to Cloudflare.
      const socket = tls.connect({
        ...createPqTlsClientOptions({
          host: path === 'relay' ? '' : bareHost(opts.host),
          port: opts.port,
          expectedFingerprint256: opts.expectedFingerprint256,
          servername: path === 'relay' ? '' : opts.servername,
        }),
        socket: stream,
      });
      try {
        return await handshake(socket, opts.expectedFingerprint256, timeoutMs, opts.signal, path);
      } catch (err) {
        stream.destroy();
        throw new PqTlsDialError(err instanceof Error ? err.message : String(err), true);
      }
    },
    opts.signal,
  );
}
