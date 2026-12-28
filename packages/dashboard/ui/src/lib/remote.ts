/**
 * Remote Access state hook and typed RPC helpers for `/api/remote/*`.
 *
 * Combines initial `GET /api/remote/state` (`useJson`) with pushed `LiveEvent { type: 'remote' }` updates
 * and mutation responses, keeping a synchronous `isRemoteControlSession()` getter in sync for `pickFolder()`.
 */

import { useCallback, useEffect, useSyncExternalStore } from 'react';

import {
  DEFAULT_REMOTE_PORT,
  deviceKindLabel,
  deviceKindNoun,
  isRemoteState,
  PQ_TLS_GROUP,
  REMOTE_CONNECT_CALL_MS,
  REMOTE_ENGINE_START_WAIT_MS,
  type ActiveConnectionMode,
  type ActiveRemoteConnection,
  type AddManualServerRequest,
  type CloudflareAddressResponse,
  type CloudflareState,
  type CloudflareStatus,
  type ConnectRemoteRequest,
  type DeviceKind,
  type DiscoveredPeer,
  type HostSharingMode,
  type IncomingPairRequest,
  type ManagedCatalogBlocker,
  type ManagedCatalogItem,
  type ManagedCatalogResponse,
  type ManagedCatalogUpdatesResponse,
  type ManagedDownloadJob,
  type ManagedDownloadsResponse,
  type ManagedDownloadStartResponse,
  type ManagedHostInfo,
  type ManagedModelsResponse,
  type OutgoingPairRequest,
  type OutgoingPairStatus,
  type PairedApp,
  type PairedClientDevice,
  type PairHostRequest,
  type PairingSessionInfo,
  type PairRequestStatus,
  type RemoteConnectionStatus,
  type RemoteEngineOffReason,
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
  deviceKindLabel,
  deviceKindNoun,
  isRemoteState,
  PQ_TLS_GROUP,
  REMOTE_ENGINE_START_WAIT_MS,
  type ActiveConnectionMode,
  type ActiveRemoteConnection,
  type AddManualServerRequest,
  type CloudflareAddressResponse,
  type CloudflareState,
  type CloudflareStatus,
  type ConnectRemoteRequest,
  type DeviceKind,
  type DiscoveredPeer,
  type HostSharingMode,
  type IncomingPairRequest,
  type ManagedCatalogBlocker,
  type ManagedCatalogItem,
  type ManagedCatalogResponse,
  type ManagedCatalogUpdatesResponse,
  type ManagedDownloadJob,
  type ManagedDownloadsResponse,
  type ManagedDownloadStartResponse,
  type ManagedHostInfo,
  type ManagedModelsResponse,
  type OutgoingPairRequest,
  type OutgoingPairStatus,
  type PairedApp,
  type PairedClientDevice,
  type PairHostRequest,
  type PairingSessionInfo,
  type PairRequestStatus,
  type RemoteConnectionStatus,
  type RemoteEngineOffReason,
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

/** The latest known remote state, for code outside React. */
export function currentRemoteState(): RemoteState | null {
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

/** Calls `listener` each time the remote state may have changed, for code outside React. */
export function onRemoteState(listener: () => void): () => void {
  return subscribeStore(listener);
}

/** Synchronous check for whether the current session is controlling a remote host. */
export function isRemoteControlSession(): boolean {
  return currentRemoteState()?.isRemoteSession ?? false;
}

/** The kind of the saved host in use, once it has told this device. */
export function activeHostKind(remote: RemoteState): DeviceKind | undefined {
  const { hostId } = remote.active;
  return hostId === null ? undefined : remote.savedHosts.find((host) => host.hostId === hostId)?.deviceKind;
}

/** The host in use by name, by address, or as `Remote Mac`, `Remote RTX Spark`, `Remote device`. */
export function activeHostName(remote: RemoteState): string {
  const { active } = remote;
  return active.hostName ?? active.hostAddress ?? `Remote ${deviceKindNoun(activeHostKind(remote))}`;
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

async function mutateRemote<T>(method: HttpMutation, path: string, body?: unknown, timeoutMs?: number): Promise<T> {
  const startedGen = getConnectionGeneration();
  const startedLiveSeq = liveSeq;
  const result = await mutate<T>(method, path, body, timeoutMs === undefined ? {} : { timeoutMs });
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

/** `POST /api/remote/connect`: a server whose token comes from 1Password may wait for Touch ID first. */
export function connectRemoteHost(payload: ConnectRemoteRequest): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/connect', payload, REMOTE_CONNECT_CALL_MS);
}

/** `POST /api/remote/host/cloudflare/set-up`: answers once the browser is open; the rest arrives as state. */
export function setUpCloudflare(): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/host/cloudflare/set-up');
}

/** `POST /api/remote/host/cloudflare/token`: answers once the relay is deployed, or fails with the reason. */
export function setUpCloudflareWithToken(token: string): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/host/cloudflare/token', { token });
}

/** `POST /api/remote/host/cloudflare/sign-in`: like set-up, for a relay whose sign-in expired. */
export function signInToCloudflare(): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/host/cloudflare/sign-in');
}

/** `POST /api/remote/host/cloudflare/retry`: deploys the relay again with the saved sign-in. */
export function retryCloudflare(): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/host/cloudflare/retry');
}

/**
 * `POST /api/remote/host/cloudflare/pick-account`: deploys into one of `accounts`; answers once the relay is deployed,
 * and the state leaves `pick-account` as the deploy starts.
 */
export function pickCloudflareAccount(accountId: string): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/host/cloudflare/pick-account', { accountId });
}

/**
 * `POST /api/remote/host/cloudflare/cancel`: stops waiting for the browser or for an account pick, or a deploy before
 * its upload.
 */
export function cancelCloudflare(): Promise<RemoteState> {
  return mutateRemote<RemoteState>('POST', '/remote/host/cloudflare/cancel');
}

/** `DELETE /api/remote/host/cloudflare`: deletes the relay from the Cloudflare account and forgets the sign-in. */
export function turnOffCloudflare(): Promise<RemoteState> {
  return mutateRemote<RemoteState>('DELETE', '/remote/host/cloudflare');
}

/** `GET /api/remote/host/cloudflare/address`: the address to share; it holds the relay's access key. */
export function getCloudflareAddress(): Promise<CloudflareAddressResponse> {
  return getJson<CloudflareAddressResponse>('/remote/host/cloudflare/address');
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

export type CloudflareLineTone = 'quiet' | 'live' | 'warning' | 'error';

/**
 * What the Cloudflare row's button does. `via` says how to sign in: `browser`, or `token` (the API token dialog)
 * when this build has no OAuth client or the relay was set up with a token.
 */
export type CloudflareRowAction =
  | { kind: 'set-up'; label: 'Set up' | 'Try again'; via: 'browser' | 'token'; disabled: boolean }
  | { kind: 'cancel'; label: 'Cancel' }
  | { kind: 'copy-address'; label: 'Copy address' }
  | { kind: 'sign-in'; label: 'Sign in'; via: 'browser' | 'token' }
  | { kind: 'retry'; label: 'Try again' };

export interface CloudflareRowView {
  line: { text: string; tone: CloudflareLineTone };
  action: CloudflareRowAction | null;
  /** For ConnectorRow `progress`: null hides the hairline. */
  progress: number | null;
  /** "Turn off" (ConnectorRemove) applies. */
  canTurnOff: boolean;
  /** Ready details (ConnectorChecks); empty unless ready. */
  details: string[];
}

export const CLOUDFLARE_PATH_TEXT = 'Connected through Cloudflare';

/** `HH:MM` in local time, e.g. 08:00 for 00:00 UTC in UTC+8. */
export function formatLocalClock(ms: number): string {
  const date = new Date(ms);
  const pad = (n: number): string => (n < 10 ? `0${n}` : String(n));
  return `${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

/** The line, button, and hairline for the host's Cloudflare row; `self` is this device. */
export function cloudflareRowView(state: CloudflareState, self: DeviceKind): CloudflareRowView {
  const via: 'browser' | 'token' = state.oauthAvailable && state.auth !== 'token' ? 'browser' : 'token';
  const busy = state.status === 'browser' || state.status === 'deploying' || state.status === 'pick-account';
  const view = (
    text: string,
    tone: CloudflareLineTone,
    action: CloudflareRowAction | null,
    details: string[] = [],
  ): CloudflareRowView => ({
    line: { text, tone },
    action,
    progress: state.progress,
    canTurnOff: state.setUp && !busy,
    details,
  });
  switch (state.status) {
    case 'sharing-off':
      return view('Pick a sharing mode first.', 'quiet', { kind: 'set-up', label: 'Set up', via, disabled: true });
    case 'not-set-up':
      return view(`Use your free Cloudflare account to reach this ${deviceKindNoun(self)} away from home.`, 'quiet', {
        kind: 'set-up',
        label: 'Set up',
        via,
        disabled: false,
      });
    case 'browser':
      return view('Finish in your browser', 'live', { kind: 'cancel', label: 'Cancel' });
    case 'deploying':
      return view('Deploying the relay', 'live', null);
    case 'pick-account':
      return {
        ...view('Pick the Cloudflare account for the relay', 'live', { kind: 'cancel', label: 'Cancel' }),
        progress: null,
      };
    case 'connecting':
      return view('Connecting', 'live', null);
    case 'warming':
      return view('Cloudflare is setting up your address. This can take a few minutes.', 'live', null);
    case 'ready':
      return view(
        state.hostName === null ? 'Ready' : `Ready · ${state.hostName}`,
        'quiet',
        { kind: 'copy-address', label: 'Copy address' },
        [
          state.accountName === null
            ? 'Runs in your Cloudflare account'
            : `Runs in your Cloudflare account (${state.accountName})`,
          'Cloudflare carries only encrypted data',
          'Paired devices use it on their own when they are away from your network',
        ],
      );
    case 'reconnecting':
      return view('Reconnecting to Cloudflare', 'live', null);
    case 'limit':
      return view(
        state.limitResetsAt === null
          ? "Cloudflare's free daily limit is used up."
          : `Cloudflare's free daily limit is used up. It resets at ${formatLocalClock(state.limitResetsAt)}.`,
        'warning',
        null,
      );
    case 'needs-sign-in':
      return view(state.error ?? 'Sign in to Cloudflare again to update the relay.', 'warning', {
        kind: 'sign-in',
        label: 'Sign in',
        via,
      });
    case 'error':
      return view(
        state.error ?? 'Cloudflare setup did not finish.',
        'error',
        state.setUp
          ? { kind: 'retry', label: 'Try again' }
          : { kind: 'set-up', label: 'Try again', via, disabled: false },
      );
  }
}

/** The quiet line for a saved host while this Mac reaches it through its Cloudflare relay; null otherwise. */
export function savedHostPathLine(host: SavedRemoteHost): string | null {
  return host.path === 'relay' ? CLOUDFLARE_PATH_TEXT : null;
}

const CLOUDFLARE_KEY_CHARS = 43;
const WORKERS_DEV_SUFFIX = '.workers.dev';

function isBase64UrlKey(text: string): boolean {
  if (text.length !== CLOUDFLARE_KEY_CHARS) return false;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    const ok =
      (code >= 0x30 && code <= 0x39) ||
      (code >= 0x41 && code <= 0x5a) ||
      (code >= 0x61 && code <= 0x7a) ||
      code === 0x2d ||
      code === 0x5f;
    if (!ok) return false;
  }
  return true;
}

/**
 * True when the pair dialog's Address holds a Cloudflare address (`https://<name>.workers.dev/#k=<key>`), so the Port
 * field has no use. The other Mac checks it fully; a local `http://localhost` relay only works in a dev build.
 */
export function isCloudflareAddress(text: string): boolean {
  const trimmed = text.trim();
  const hashAt = trimmed.indexOf('#');
  if (hashAt === -1 || !trimmed.startsWith('k=', hashAt + 1)) return false;
  if (!isBase64UrlKey(trimmed.slice(hashAt + 3))) return false;
  let url: URL;
  try {
    url = new URL(trimmed.slice(0, hashAt));
  } catch {
    return false;
  }
  if (url.pathname !== '/' || url.search !== '' || url.username !== '' || url.password !== '') return false;
  if (url.protocol === 'https:') return url.hostname.endsWith(WORKERS_DEV_SUFFIX);
  return url.protocol === 'http:' && (url.hostname === 'localhost' || url.hostname === '127.0.0.1');
}

/**
 * The relay's name to show (`<script>.<subdomain>.workers.dev`) for a relay URL or a Cloudflare address. The access
 * key in the address never shows; text that is not a URL gives ''.
 */
export function relayHostName(urlOrAddress: string): string {
  try {
    return new URL(urlOrAddress.trim()).host;
  } catch {
    return '';
  }
}
