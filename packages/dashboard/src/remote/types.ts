/**
 * Shared JSON-serializable contracts for Portato Remote Access (both Host mode and Client mode).
 *
 * Used by MAIN (PQ TLS host/client manager), the Control Panel (`/api/remote/*` routes and live feed),
 * and the dashboard UI.
 */

export type HostSharingMode = 'off' | 'inference' | 'control';

export type RemoteScope = 'inference' | 'control';

export type ActiveConnectionMode = 'local' | 'remote-engine' | 'remote-control';

export type RemoteConnectionStatus = 'disconnected' | 'connecting' | 'connected' | 'reconnecting' | 'error';

export const DEFAULT_REMOTE_PORT = 8443;

export const PQ_TLS_GROUP = 'X25519MLKEM768';

export const REMOTE_MDNS_SERVICE_TYPE = '_portato._tcp.local';

export interface PairingSessionInfo {
  pin: string;
  scope: RemoteScope;
  expiresAt: number;
  pairingCode: string;
  shortCode: string;
  /** The approved pair request this PIN is bound to; null for a PIN this Mac made on its own. */
  requestId: string | null;
  deviceName: string | null;
}

export type PairRequestStatus = 'pending' | 'approved' | 'denied' | 'expired' | 'cancelled' | 'paired';

/** Host side: a request waiting for this Mac's user. */
export interface IncomingPairRequest {
  /** Host-side id, safe to show to the UI. Never the client's request secret. */
  id: string;
  deviceName: string;
  /** Source address as the host saw it. */
  address: string;
  createdAt: number;
  /** When a pending request expires; once approved, when its PIN expires. */
  expiresAt: number;
  status: PairRequestStatus;
  /** Set once approved. */
  scope?: RemoteScope;
  /** Set once paired. */
  pairedDeviceId?: string;
}

export type OutgoingPairStatus =
  | 'requesting'
  | 'waiting'
  | 'approved'
  | 'denied'
  | 'expired'
  | 'cancelled'
  | 'error'
  | 'paired';

/** Client side: this Mac's one outgoing request. */
export interface OutgoingPairRequest {
  /** Named by the caller of `request-pair`; cancel and clear act only on this id. */
  id: string;
  hostId: string | null;
  hostName: string;
  /** host:port, IPv6 in brackets. */
  address: string;
  status: OutgoingPairStatus;
  pinExpiresAt: number | null;
  error: string | null;
  /** Set when paired. */
  savedHostId: string | null;
}

export interface PairedClientDevice {
  id: string;
  name: string;
  scope: RemoteScope;
  createdAt: number;
  lastSeenAt: number | null;
  /** The host id the device says it has, to match it with a Nearby Mac. Never proof of who it is. */
  peerHostId: string | null;
  connected: boolean;
}

export interface DiscoveredPeer {
  hostId: string;
  name: string;
  addresses: string[];
  port: number;
  certFpPrefix: string;
  capabilities: RemoteScope[];
  hardware?: string;
  pairingOpen?: boolean;
  lastSeenAt: number;
}

export interface SavedRemoteHost {
  hostId: string;
  name: string;
  kind: 'portato' | 'mlx-serve';
  host: string;
  port: number;
  addresses: string[];
  baseUrl?: string;
  certFingerprint256?: string;
  identityPubKeyPem?: string;
  shortCode?: string;
  scope: RemoteScope;
  pqVerified: boolean;
  lastConnectedAt: number | null;
  addedAt: number;
}

export interface RemoteHostState {
  mode: HostSharingMode;
  running: boolean;
  port: number;
  boundPort: number | null;
  hostName: string;
  advertiseMdns: boolean;
  hostId: string;
  addresses: string[];
  certFingerprint256: string;
  shortCode: string;
  pqGroup: string;
  identityAlgorithm: 'ML-DSA-65';
  activePairing: PairingSessionInfo | null;
  pairRequests: IncomingPairRequest[];
  devices: PairedClientDevice[];
  activeConnections: number;
  error: string | null;
}

export interface ActiveRemoteConnection {
  mode: ActiveConnectionMode;
  status: RemoteConnectionStatus;
  hostId: string | null;
  hostName: string | null;
  hostAddress: string | null;
  pqGroup: string | null;
  error: string | null;
  localProxyUrl?: string | null;
}

export interface RemoteState {
  available: boolean;
  isRemoteSession: boolean;
  host: RemoteHostState;
  active: ActiveRemoteConnection;
  discovered: DiscoveredPeer[];
  savedHosts: SavedRemoteHost[];
  discovering: boolean;
  outgoingPair: OutgoingPairRequest | null;
}

export interface UpdateHostConfigRequest {
  mode?: HostSharingMode;
  port?: number;
  hostName?: string;
  advertiseMdns?: boolean;
}

export interface StartPairingRequest {
  scope: RemoteScope;
}

export interface PairHostRequest {
  host?: string;
  port?: number;
  pin?: string;
  pairingCode?: string;
  scope?: RemoteScope;
  expectedShortCode?: string;
}

/** Ask a Mac to pair: a nearby Mac by `hostId`, or an address. */
export interface RequestPairRequest {
  id: string;
  hostId?: string;
  host?: string;
  port?: number;
}

export interface AddManualServerRequest {
  name: string;
  url: string;
  token?: string;
}

export interface ConnectRemoteRequest {
  mode: ActiveConnectionMode;
  hostId?: string;
}

export interface RemoteFsEntry {
  name: string;
  path: string;
  isDirectory: boolean;
  isGitRepo?: boolean;
}

export interface RemoteFsListResponse {
  path: string;
  parent: string | null;
  home: string;
  entries: RemoteFsEntry[];
}

export type RemoteActionRequest =
  | { action: 'get-state' }
  | { action: 'update-host'; payload: UpdateHostConfigRequest }
  | { action: 'start-pairing'; payload: StartPairingRequest }
  | { action: 'cancel-pairing' }
  | { action: 'approve-pair-request'; id: string; scope: RemoteScope }
  | { action: 'deny-pair-request'; id: string }
  | { action: 'revoke-device'; deviceId: string }
  | { action: 'discover' }
  | { action: 'pair-host'; payload: PairHostRequest }
  | { action: 'request-pair'; payload: RequestPairRequest }
  | { action: 'cancel-pair-request'; id: string }
  | { action: 'clear-pair-request'; id: string }
  | { action: 'add-manual-host'; payload: AddManualServerRequest }
  | { action: 'forget-host'; hostId: string }
  | { action: 'connect'; payload: ConnectRemoteRequest }
  | { action: 'remote-engine-live'; hostId?: string }
  | { action: 'remote-engine-series'; from: number; to: number; bucketMs: number; hostId?: string };

const HOST_SHARING_MODES: readonly HostSharingMode[] = ['off', 'inference', 'control'];
const REMOTE_SCOPES: readonly RemoteScope[] = ['inference', 'control'];
const ACTIVE_CONNECTION_MODES: readonly ActiveConnectionMode[] = ['local', 'remote-engine', 'remote-control'];
const REMOTE_CONNECTION_STATUSES: readonly RemoteConnectionStatus[] = [
  'disconnected',
  'connecting',
  'connected',
  'reconnecting',
  'error',
];
const PAIR_REQUEST_STATUSES: readonly PairRequestStatus[] = [
  'pending',
  'approved',
  'denied',
  'expired',
  'cancelled',
  'paired',
];
const OUTGOING_PAIR_STATUSES: readonly OutgoingPairStatus[] = [
  'requesting',
  'waiting',
  'approved',
  'denied',
  'expired',
  'cancelled',
  'error',
  'paired',
];

export function isHostSharingMode(value: unknown): value is HostSharingMode {
  return typeof value === 'string' && HOST_SHARING_MODES.includes(value as HostSharingMode);
}

export function isRemoteScope(value: unknown): value is RemoteScope {
  return typeof value === 'string' && REMOTE_SCOPES.includes(value as RemoteScope);
}

export function isActiveConnectionMode(value: unknown): value is ActiveConnectionMode {
  return typeof value === 'string' && ACTIVE_CONNECTION_MODES.includes(value as ActiveConnectionMode);
}

export function isRemoteConnectionStatus(value: unknown): value is RemoteConnectionStatus {
  return typeof value === 'string' && REMOTE_CONNECTION_STATUSES.includes(value as RemoteConnectionStatus);
}

export function isPairRequestStatus(value: unknown): value is PairRequestStatus {
  return typeof value === 'string' && PAIR_REQUEST_STATUSES.includes(value as PairRequestStatus);
}

export function isOutgoingPairStatus(value: unknown): value is OutgoingPairStatus {
  return typeof value === 'string' && OUTGOING_PAIR_STATUSES.includes(value as OutgoingPairStatus);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === 'string');
}

function isStringOrNull(value: unknown): value is string | null {
  return value === null || typeof value === 'string';
}

function isOptionalString(value: unknown): value is string | undefined {
  return value === undefined || typeof value === 'string';
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isFiniteNumberOrNull(value: unknown): value is number | null {
  return value === null || isFiniteNumber(value);
}

function isPortNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= 65535;
}

function isPairingSessionInfo(value: unknown): value is PairingSessionInfo {
  if (!isRecord(value)) return false;
  return (
    typeof value.pin === 'string' &&
    isRemoteScope(value.scope) &&
    isFiniteNumber(value.expiresAt) &&
    typeof value.pairingCode === 'string' &&
    typeof value.shortCode === 'string' &&
    isStringOrNull(value.requestId) &&
    isStringOrNull(value.deviceName)
  );
}

function isIncomingPairRequest(value: unknown): value is IncomingPairRequest {
  if (!isRecord(value)) return false;
  return (
    typeof value.id === 'string' &&
    typeof value.deviceName === 'string' &&
    typeof value.address === 'string' &&
    isFiniteNumber(value.createdAt) &&
    isFiniteNumber(value.expiresAt) &&
    isPairRequestStatus(value.status) &&
    (value.scope === undefined || isRemoteScope(value.scope)) &&
    isOptionalString(value.pairedDeviceId)
  );
}

function isOutgoingPairRequest(value: unknown): value is OutgoingPairRequest {
  if (!isRecord(value)) return false;
  return (
    typeof value.id === 'string' &&
    isStringOrNull(value.hostId) &&
    typeof value.hostName === 'string' &&
    typeof value.address === 'string' &&
    isOutgoingPairStatus(value.status) &&
    isFiniteNumberOrNull(value.pinExpiresAt) &&
    isStringOrNull(value.error) &&
    isStringOrNull(value.savedHostId)
  );
}

function isPairedClientDevice(value: unknown): value is PairedClientDevice {
  if (!isRecord(value)) return false;
  return (
    typeof value.id === 'string' &&
    typeof value.name === 'string' &&
    isRemoteScope(value.scope) &&
    isFiniteNumber(value.createdAt) &&
    isFiniteNumberOrNull(value.lastSeenAt) &&
    isStringOrNull(value.peerHostId) &&
    typeof value.connected === 'boolean'
  );
}

function isDiscoveredPeer(value: unknown): value is DiscoveredPeer {
  if (!isRecord(value)) return false;
  return (
    typeof value.hostId === 'string' &&
    typeof value.name === 'string' &&
    isStringArray(value.addresses) &&
    isPortNumber(value.port) &&
    typeof value.certFpPrefix === 'string' &&
    Array.isArray(value.capabilities) &&
    value.capabilities.every(isRemoteScope) &&
    isOptionalString(value.hardware) &&
    (value.pairingOpen === undefined || typeof value.pairingOpen === 'boolean') &&
    isFiniteNumber(value.lastSeenAt)
  );
}

function isSavedRemoteHost(value: unknown): value is SavedRemoteHost {
  if (!isRecord(value)) return false;
  return (
    typeof value.hostId === 'string' &&
    typeof value.name === 'string' &&
    (value.kind === 'portato' || value.kind === 'mlx-serve') &&
    typeof value.host === 'string' &&
    isPortNumber(value.port) &&
    isStringArray(value.addresses) &&
    isOptionalString(value.baseUrl) &&
    isOptionalString(value.certFingerprint256) &&
    isOptionalString(value.identityPubKeyPem) &&
    isOptionalString(value.shortCode) &&
    isRemoteScope(value.scope) &&
    typeof value.pqVerified === 'boolean' &&
    isFiniteNumberOrNull(value.lastConnectedAt) &&
    isFiniteNumber(value.addedAt)
  );
}

function isRemoteHostState(value: unknown): value is RemoteHostState {
  if (!isRecord(value)) return false;
  const boundPortOk =
    value.boundPort === null ||
    (typeof value.boundPort === 'number' &&
      Number.isInteger(value.boundPort) &&
      value.boundPort >= 1 &&
      value.boundPort <= 65535);
  return (
    isHostSharingMode(value.mode) &&
    typeof value.running === 'boolean' &&
    isPortNumber(value.port) &&
    boundPortOk &&
    typeof value.hostName === 'string' &&
    typeof value.advertiseMdns === 'boolean' &&
    typeof value.hostId === 'string' &&
    isStringArray(value.addresses) &&
    typeof value.certFingerprint256 === 'string' &&
    typeof value.shortCode === 'string' &&
    typeof value.pqGroup === 'string' &&
    value.identityAlgorithm === 'ML-DSA-65' &&
    (value.activePairing === null || isPairingSessionInfo(value.activePairing)) &&
    Array.isArray(value.pairRequests) &&
    value.pairRequests.every(isIncomingPairRequest) &&
    Array.isArray(value.devices) &&
    value.devices.every(isPairedClientDevice) &&
    typeof value.activeConnections === 'number' &&
    Number.isInteger(value.activeConnections) &&
    value.activeConnections >= 0 &&
    isStringOrNull(value.error)
  );
}

function isActiveRemoteConnection(value: unknown): value is ActiveRemoteConnection {
  if (!isRecord(value)) return false;
  return (
    isActiveConnectionMode(value.mode) &&
    isRemoteConnectionStatus(value.status) &&
    isStringOrNull(value.hostId) &&
    isStringOrNull(value.hostName) &&
    isStringOrNull(value.hostAddress) &&
    isStringOrNull(value.pqGroup) &&
    isStringOrNull(value.error) &&
    (value.localProxyUrl === undefined || isStringOrNull(value.localProxyUrl))
  );
}

export function isRemoteState(value: unknown): value is RemoteState {
  if (!isRecord(value)) return false;
  return (
    typeof value.available === 'boolean' &&
    typeof value.isRemoteSession === 'boolean' &&
    isRemoteHostState(value.host) &&
    isActiveRemoteConnection(value.active) &&
    Array.isArray(value.discovered) &&
    value.discovered.every(isDiscoveredPeer) &&
    Array.isArray(value.savedHosts) &&
    value.savedHosts.every(isSavedRemoteHost) &&
    typeof value.discovering === 'boolean' &&
    (value.outgoingPair === null || isOutgoingPairRequest(value.outgoingPair))
  );
}
