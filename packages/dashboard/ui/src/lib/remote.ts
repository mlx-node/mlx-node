/**
 * Remote Access state hook and typed RPC helpers for `/api/remote/*`.
 *
 * Combines initial `GET /api/remote/state` (`useJson`) with pushed `LiveEvent { type: 'remote' }` updates
 * and mutation responses, keeping a synchronous `isRemoteControlSession()` getter in sync for `pickFolder()`.
 */

import { useCallback, useEffect, useSyncExternalStore } from 'react';

import {
  DEFAULT_REMOTE_PORT,
  isRemoteState,
  PQ_TLS_GROUP,
  type ActiveConnectionMode,
  type ActiveRemoteConnection,
  type AddManualServerRequest,
  type ConnectRemoteRequest,
  type DiscoveredPeer,
  type HostSharingMode,
  type IncomingPairRequest,
  type OutgoingPairRequest,
  type OutgoingPairStatus,
  type PairedClientDevice,
  type PairHostRequest,
  type PairingSessionInfo,
  type PairRequestStatus,
  type RemoteConnectionStatus,
  type RemoteFsEntry,
  type RemoteFsListResponse,
  type RemoteHostState,
  type RemoteScope,
  type RemoteState,
  type RequestPairRequest,
  type SavedRemoteHost,
  type StartPairingRequest,
  type UpdateHostConfigRequest,
} from '../../../src/remote/types.js';
import { setDraftHostScope } from '../pages/chat/drafts';
import { getJson, getMark, mutate, type HttpMutation } from './api';
import { getConnectionGeneration, getTransportUp, subscribeConnection } from './connection';
import { getRemoteLive, setRemoteLiveListener, useRemoteLive } from './live';
import { useJson } from './use-api';

export {
  DEFAULT_REMOTE_PORT,
  isRemoteState,
  PQ_TLS_GROUP,
  type ActiveConnectionMode,
  type ActiveRemoteConnection,
  type AddManualServerRequest,
  type ConnectRemoteRequest,
  type DiscoveredPeer,
  type HostSharingMode,
  type IncomingPairRequest,
  type OutgoingPairRequest,
  type OutgoingPairStatus,
  type PairedClientDevice,
  type PairHostRequest,
  type PairingSessionInfo,
  type PairRequestStatus,
  type RemoteConnectionStatus,
  type RemoteFsEntry,
  type RemoteFsListResponse,
  type RemoteHostState,
  type RemoteScope,
  type RemoteState,
  type RequestPairRequest,
  type SavedRemoteHost,
  type StartPairingRequest,
  type UpdateHostConfigRequest,
};

interface GenerationState {
  generation: number;
  state: RemoteState;
  seq: number;
}

let authoritative: GenerationState | null = null;
let fetchObserved: GenerationState | null = null;
let seq = 0;
let liveSeq = 0;
const listeners = new Set<() => void>();

function notify(): void {
  for (const listener of listeners) listener();
}

function subscribeStore(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Map active remote state to the Chat/Work draft bucket scope (`'local'` or `'remote:<hostId>'`). */
export function draftScopeForRemote(state: RemoteState | null): string {
  return state !== null && state.active.mode === 'remote-control' && state.active.hostId !== null
    ? `remote:${state.active.hostId}`
    : 'local';
}

function getAuthoritativeSnapshot(): GenerationState | null {
  if (!getTransportUp()) return null;
  if (authoritative !== null && authoritative.generation === getConnectionGeneration()) return authoritative;
  return null;
}

function getFetchSnapshot(): GenerationState | null {
  if (!getTransportUp()) return null;
  if (fetchObserved !== null && fetchObserved.generation === getConnectionGeneration()) return fetchObserved;
  return null;
}

function currentRemoteState(): RemoteState | null {
  if (!getTransportUp()) return null;
  const auth = getAuthoritativeSnapshot();
  if (auth !== null) return auth.state;
  const live = getRemoteLive();
  if (live !== null) return live;
  const fetched = getFetchSnapshot();
  if (fetched !== null) return fetched.state;
  return null;
}

function syncRemoteSessionFlag(): void {
  setDraftHostScope(draftScopeForRemote(currentRemoteState()));
}

function clearStaleSnapshots(): void {
  const currentGen = getConnectionGeneration();
  const up = getTransportUp();
  let changed = false;
  if (authoritative !== null && (!up || authoritative.generation !== currentGen)) {
    authoritative = null;
    changed = true;
  }
  if (fetchObserved !== null && (!up || fetchObserved.generation !== currentGen)) {
    fetchObserved = null;
    changed = true;
  }
  syncRemoteSessionFlag();
  if (changed) notify();
}

function setAuthoritative(state: RemoteState, generation: number): void {
  if (generation !== getConnectionGeneration() || !getTransportUp()) return;
  authoritative = { generation, state, seq: ++seq };
  syncRemoteSessionFlag();
  notify();
}

function recordFetchedState(generation: number, state: RemoteState): void {
  if (generation !== getConnectionGeneration() || !getTransportUp()) return;
  if (fetchObserved !== null && fetchObserved.generation === generation && fetchObserved.state === state) return;
  fetchObserved = { generation, state, seq: ++seq };
  if (getAuthoritativeSnapshot() !== null || getRemoteLive() !== null) return;
  syncRemoteSessionFlag();
  notify();
}

subscribeConnection(() => {
  clearStaleSnapshots();
});

setRemoteLiveListener((state) => {
  if (state === null) {
    clearStaleSnapshots();
    return;
  }
  if (!getTransportUp()) return;
  liveSeq += 1;
  setAuthoritative(state, getConnectionGeneration());
});

/** Synchronous check for whether the current session is controlling a remote Mac. */
export function isRemoteControlSession(): boolean {
  return currentRemoteState()?.isRemoteSession ?? false;
}

export interface UseRemoteStateResult {
  data: RemoteState | null;
  loading: boolean;
  error: Error | undefined;
  refresh: () => Promise<void>;
}

/**
 * Lightweight zero-fetch view of the latest known Remote Access state for the current connection
 * (live channel pushes plus any state already fetched or returned by mutations).
 */
export function useRemoteSnapshot(): RemoteState | null {
  useSyncExternalStore(subscribeConnection, getConnectionGeneration, getConnectionGeneration);
  const transportUp = useSyncExternalStore(subscribeConnection, getTransportUp, getTransportUp);
  const live = useRemoteLive();
  const auth = useSyncExternalStore(subscribeStore, getAuthoritativeSnapshot, getAuthoritativeSnapshot);
  const observed = useSyncExternalStore(subscribeStore, getFetchSnapshot, getFetchSnapshot);
  if (!transportUp) return null;
  return auth?.state ?? live ?? observed?.state ?? null;
}

/**
 * Shared Remote Access state for the current connection.
 * Prefers live / mutation-updated snapshots once received and resets cleanly on reconnect.
 */
export function useRemoteState(): UseRemoteStateResult {
  const connection = useSyncExternalStore(subscribeConnection, getConnectionGeneration, getConnectionGeneration);
  const transportUp = useSyncExternalStore(subscribeConnection, getTransportUp, getTransportUp);
  // Keeps the shared live subscription open while any component reads remote state.
  const live = useRemoteLive();
  const auth = useSyncExternalStore(subscribeStore, getAuthoritativeSnapshot, getAuthoritativeSnapshot);
  const observed = useSyncExternalStore(subscribeStore, getFetchSnapshot, getFetchSnapshot);
  const fetched = useJson<RemoteState>('/remote/state');

  useEffect(() => {
    if (fetched.data !== undefined && isRemoteState(fetched.data)) {
      recordFetchedState(connection, fetched.data);
    }
  }, [connection, fetched.data]);

  const refresh = useCallback(async (): Promise<void> => {
    const gen = getConnectionGeneration();
    const startedSeq = ++seq;
    const startedLiveSeq = liveSeq;
    try {
      const next = await getJson<RemoteState>('/remote/state', { after: getMark() });
      if (gen !== getConnectionGeneration() || !getTransportUp() || !isRemoteState(next)) return;
      if (liveSeq !== startedLiveSeq) return;
      if (authoritative !== null && authoritative.generation === gen && authoritative.seq > startedSeq) return;
      setAuthoritative(next, gen);
    } catch {
      // Errors on manual refresh surface through the mutation caller or existing error state.
    }
  }, []);

  if (!transportUp) {
    return { data: null, loading: false, error: fetched.error, refresh };
  }

  const data = auth?.state ?? live ?? fetched.data ?? observed?.state ?? null;
  const loading = data === null && fetched.loading;
  const error = data === null ? fetched.error : undefined;
  return { data, loading, error, refresh };
}

function maybePublish(value: unknown, startedGen: number, startedLiveSeq: number): void {
  if (startedGen !== getConnectionGeneration() || !getTransportUp()) return;
  if (liveSeq !== startedLiveSeq) return;
  if (isRemoteState(value)) setAuthoritative(value, startedGen);
}

async function mutateRemote<T>(method: HttpMutation, path: string, body?: unknown): Promise<T> {
  const startedGen = getConnectionGeneration();
  const startedLiveSeq = liveSeq;
  const result = await mutate<T>(method, path, body);
  maybePublish(result, startedGen, startedLiveSeq);
  return result;
}

/** `PUT /api/remote/host` */
export function updateRemoteHost(payload: UpdateHostConfigRequest): Promise<RemoteState> {
  return mutateRemote<RemoteState>('PUT', '/remote/host', payload);
}

/** `POST /api/remote/host/pair/start` */
export function startRemotePairing(scope: RemoteScope): Promise<PairingSessionInfo> {
  return mutateRemote<PairingSessionInfo>('POST', '/remote/host/pair/start', { scope });
}

/** `POST /api/remote/host/pair/cancel` */
export function cancelRemotePairing(): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/host/pair/cancel');
}

/** `POST /api/remote/host/pair/requests/:id/approve`: answers with the PIN session bound to that request. */
export function approvePairRequest(id: string, scope: RemoteScope): Promise<PairingSessionInfo> {
  return mutateRemote<PairingSessionInfo>('POST', `/remote/host/pair/requests/${encodeURIComponent(id)}/approve`, {
    scope,
  });
}

/** `POST /api/remote/host/pair/requests/:id/deny` */
export function denyPairRequest(id: string): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', `/remote/host/pair/requests/${encodeURIComponent(id)}/deny`);
}

/** `DELETE /api/remote/host/devices/:id` */
export function revokeRemoteDevice(deviceId: string): Promise<RemoteState> {
  return mutateRemote<RemoteState>('DELETE', `/remote/host/devices/${encodeURIComponent(deviceId)}`);
}

/** `POST /api/remote/discover` */
export function triggerRemoteDiscover(): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/discover');
}

/** `POST /api/remote/pair` */
export function pairRemoteHost(payload: PairHostRequest): Promise<SavedRemoteHost> {
  return mutateRemote<SavedRemoteHost>('POST', '/remote/pair', payload);
}

/** `POST /api/remote/pair/request`: answers once the other Mac holds the request (or failed to get it). */
export function requestRemotePair(payload: RequestPairRequest): Promise<OutgoingPairRequest> {
  return mutateRemote<OutgoingPairRequest>('POST', '/remote/pair/request', payload);
}

/** `POST /api/remote/pair/request/cancel`: only while `id` is still this Mac's outgoing request. */
export function cancelPairRequest(id: string): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/pair/request/cancel', { id });
}

/** `POST /api/remote/pair/request/clear`: drops request `id`, withdrawing it first while it is open. */
export function clearPairRequest(id: string): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/pair/request/clear', { id });
}

/** `POST /api/remote/hosts/manual` */
export function addManualRemoteHost(payload: AddManualServerRequest): Promise<SavedRemoteHost> {
  return mutateRemote<SavedRemoteHost>('POST', '/remote/hosts/manual', payload);
}

/** `DELETE /api/remote/hosts/:id` */
export function forgetRemoteHost(hostId: string): Promise<RemoteState> {
  return mutateRemote<RemoteState>('DELETE', `/remote/hosts/${encodeURIComponent(hostId)}`);
}

/** `POST /api/remote/connect` */
export function connectRemoteHost(payload: ConnectRemoteRequest): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/connect', payload);
}

/** `GET /api/remote/fs` */
export function listRemoteDirectoryApi(dirPath?: string, showHidden = false): Promise<RemoteFsListResponse> {
  const params = new URLSearchParams();
  if (dirPath !== undefined && dirPath.length > 0) params.set('path', dirPath);
  if (showHidden) params.set('hidden', '1');
  const query = params.toString();
  return getJson<RemoteFsListResponse>(query.length > 0 ? `/remote/fs?${query}` : '/remote/fs');
}

/** How long a host PIN lives (`PAIRING_TTL_MS` in packages/desktop/src/remote/store.ts). */
export const PAIRING_PIN_TTL_MS = 120_000;

/** Whole seconds until `expiresAt`, never below 0. */
export function secondsLeft(expiresAt: number, now: number): number {
  return Math.max(0, Math.ceil((expiresAt - now) / 1000));
}

/** `m:ss`, e.g. 1:52. */
export function formatMinSec(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  const rest = whole % 60;
  return `${Math.floor(whole / 60)}:${rest < 10 ? '0' : ''}${rest}`;
}

/** `A1B2-C3D4` without the hyphen, as the code cells take it. */
export function codeCells(shortCode: string): string {
  return shortCode.split('-').join('');
}

export type PairErrorKind =
  | 'wrong-pin'
  | 'code-mismatch'
  | 'no-pin'
  | 'locked'
  | 'pairing-code'
  | 'unreachable'
  | 'other';

const UNREACHABLE_MARKS: readonly string[] = [
  'timed out',
  'econnrefused',
  'econnreset',
  'ehostunreach',
  'enetunreach',
  'enotfound',
  'etimedout',
  'socket hang up',
  'failed to reach',
  'no reachable address',
];

/** What a failed pair call means for the person typing, read from the host's error text. */
export function classifyPairError(message: string): PairErrorKind {
  const text = message.toLowerCase();
  if (text.includes('locked') || text.includes('too many invalid')) return 'locked';
  if (text.includes('invalid pairing pin')) return 'wrong-pin';
  if (text.includes('does not match') && (text.includes('verification code') || text.includes('short code'))) {
    return 'code-mismatch';
  }
  if (text.includes('pairing code')) return 'pairing-code';
  if (
    text.includes('no active pairing session') ||
    text.includes('pin has expired') ||
    text.includes('issued for another device') ||
    text.includes('no longer valid')
  ) {
    return 'no-pin';
  }
  if (UNREACHABLE_MARKS.some((mark) => text.includes(mark))) return 'unreachable';
  return 'other';
}

/** Format a host/IP and port, bracketing IPv6 literals. */
export function pairedPeerHostIds(host: RemoteHostState): ReadonlySet<string> {
  const ids = new Set<string>();
  for (const device of host.devices) {
    if (device.peerHostId !== null) ids.add(device.peerHostId);
  }
  return ids;
}

export function formatHostPort(host: string, port: number): string {
  const bare = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
  return bare.includes(':') ? `[${bare}]:${port}` : `${bare}:${port}`;
}

/**
 * When entering or leaving Remote Control mode, host-specific detail routes (`/sessions/:id`, `/chat?...`)
 * point at IDs from the other Mac. Return a safe list route to navigate to, or null when the current path is safe.
 */
export function safeRemoteLeavePath(pathname: string, search: string): string | null {
  if (pathname.startsWith('/sessions/')) return '/sessions';
  if (pathname === '/chat' && search.length > 0) return '/chat';
  return null;
}
