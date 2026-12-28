/**
 * Shared JSON-serializable contracts for Portato Remote Access (both Host mode and Client mode).
 *
 * Used by MAIN (PQ TLS host/client manager), the Control Panel (`/api/remote/*` routes and live feed),
 * and the dashboard UI.
 */

import type { HostInfo } from '../api/handlers/host.js';
import type { CatalogBlocker, CatalogBuildItem, CatalogDraftItem, CatalogItem } from '../catalog.js';
import type { DownloadManager } from '../download.js';
import type { LocalCompanion, LocalModel, LocatedState, ModelsResponse } from '../models.js';

export type HostSharingMode = 'off' | 'inference' | 'control';

export type RemoteScope = 'inference' | 'control';

export type ActiveConnectionMode = 'local' | 'remote-engine' | 'remote-control';

export type RemoteConnectionStatus = 'disconnected' | 'connecting' | 'connected' | 'reconnecting' | 'error';

export const DEFAULT_REMOTE_PORT = 8443;

export const PQ_TLS_GROUP = 'X25519MLKEM768';

export const REMOTE_MDNS_SERVICE_TYPE = '_portato._tcp.local';

/**
 * What a Portato device is, as Remote names it. A token this build does not know reads as `device`; validators never
 * reject a host or a peer for one.
 */
export type DeviceKind = 'mac' | 'rtx-spark' | 'dgx-spark' | 'device';

/** `Mac`, `RTX Spark`, `DGX Spark`, or `Device` for any other kind. */
export function deviceKindLabel(kind: DeviceKind | undefined): string {
  switch (kind) {
    case 'mac':
      return 'Mac';
    case 'rtx-spark':
      return 'RTX Spark';
    case 'dgx-spark':
      return 'DGX Spark';
    default:
      return 'Device';
  }
}

/** The label mid-sentence: `Mac`, `RTX Spark`, `DGX Spark`, or `device`. */
export function deviceKindNoun(kind: DeviceKind | undefined): string {
  const label = deviceKindLabel(kind);
  return label === 'Device' ? 'device' : label;
}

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
  /**
   * The only access that is of use to the device: the Portato app of a phone runs no agent, so it asks for `control`,
   * and an app that only needs a model (Legato) asks for `inference`.
   */
  requestedScope?: RemoteScope;
  /** A phone or a tablet. It gets `control` also while this host shares its engine only. */
  mobile?: boolean;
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

/** An app on a paired phone that has a key of its own, for this computer's models only. */
export type PairedApp = 'legato';

export interface PairedClientDevice {
  id: string;
  name: string;
  scope: RemoteScope;
  /** A phone or a tablet, as it said when it paired. */
  mobile?: boolean;
  createdAt: number;
  lastSeenAt: number | null;
  /** The host id the device says it has, to match it with a Nearby Mac. Never proof of who it is. */
  peerHostId: string | null;
  connected: boolean;
  /** This computer sends it a push when a request waits for the person. */
  push?: true;
  /** Set together with `on`: this is not a device, but an app that got its key through a paired phone. */
  app?: PairedApp;
  /** The id of the phone's own record. The app loses its access with it. */
  on?: string;
}

export interface DiscoveredPeer {
  hostId: string;
  name: string;
  addresses: string[];
  port: number;
  certFpPrefix: string;
  capabilities: RemoteScope[];
  /** From the peer's mDNS `hw` label, which anyone on the network can send. */
  deviceKind: DeviceKind;
  pairingOpen?: boolean;
  lastSeenAt: number;
}

/** How this Mac last reached a saved host: on the network, or through the host's Cloudflare relay. */
export type RemotePath = 'direct' | 'relay';

/** The host's Cloudflare relay. Its access key is kept with the device token, never here. */
export interface SavedRemoteRelay {
  /** `https://<script>.<subdomain>.workers.dev` */
  url: string;
}

/**
 * Where an mlx serve server's bearer token lives in 1Password: one field of an item, by id. A null section is a built-in
 * field. MAIN reads the value on each connect and keeps it only in memory; `config.json` holds this reference, never the
 * token.
 */
export interface RemoteTokenLink {
  account: string;
  vaultId: string;
  itemId: string;
  sectionId: string | null;
  fieldId: string;
}

/** How long a connect waits for 1Password to give a linked token (Touch ID, an approval). */
export const REMOTE_TOKEN_LINK_WAIT_MS = 2 * 60_000;

/** How long a connect with `startEngine` waits for the host's engine to serve. */
export const REMOTE_ENGINE_START_WAIT_MS = 90_000;

/** One call to a paired host about its engine or models, from the dial to the answer; under the 30 s of a page call. */
export const REMOTE_HOST_API_MS = 25_000;

/**
 * How long the page and the Control Panel wait for a connect: the token wait (an mlx serve server) or the engine's
 * start (a Portato host), never both, then the server's own checks.
 */
export const REMOTE_CONNECT_CALL_MS =
  Math.max(REMOTE_TOKEN_LINK_WAIT_MS, REMOTE_HOST_API_MS + REMOTE_ENGINE_START_WAIT_MS) + 30_000;

/** The engine of a paired Portato host, as the host says it. `remote-engine`: it uses another device's engine. */
export type RemoteHostEngine = 'running' | 'stopped' | 'starting' | 'failed' | 'remote-engine';

/** Why a host that answers cannot serve a model now. */
export type RemoteEngineOffReason = 'engine-stopped' | 'engine-starting' | 'engine-failed' | 'host-uses-remote-engine';

/**
 * The `reason` this device gives a refused {@link RemoteHostApiRequest}, beside the host's own reasons
 * (`models-dir-unavailable`, `no-engine-control`).
 * - `host-too-old`: the host's Portato cannot be managed from here.
 * - `host-unreachable`: nothing was sent.
 * - `host-not-ready`: Portato on the host has no runtime to answer now.
 * - `host-busy`: the host answers too many calls at once.
 * - `sharing-off`, `not-paired`: the host refuses this device.
 * - `outcome-unknown`: the change was sent and no answer came back, so it may have been made.
 */
export type RemoteHostApiReason =
  | 'host-uses-remote-engine'
  | 'host-too-old'
  | 'host-unreachable'
  | 'host-not-ready'
  | 'host-busy'
  | 'sharing-off'
  | 'not-paired'
  | 'outcome-unknown';

/** What a paired device may ask a host about its engine and models. `path` is what follows `/remote/manage/`. */
export type RemoteHostApiRequest =
  | { method: 'GET'; path: 'host' | 'models' | 'catalog' | 'catalog/updates' | 'downloads' }
  | { method: 'POST'; path: 'engine/start' | 'engine/stop' }
  | { method: 'POST'; path: 'downloads'; body: { slug: string } }
  | { method: 'DELETE'; path: `downloads/${string}` };

/*
 * The answers of `/api/remote/hosts/:hostId/…`: the local route's shape without what names a place on the host's disk.
 */

/** `GET host`. */
export type ManagedHostInfo = HostInfo & { engine?: RemoteHostEngine };

/** `GET models`: {@link LocalModel} without `path` and `located.from`. */
export type ManagedModel = Omit<LocalModel, 'path' | 'located'> & { located: Omit<LocatedState, 'from'> | null };

export type ManagedCompanion = Omit<LocalCompanion, 'path'>;

export interface ManagedModelsResponse extends Pick<ModelsResponse, 'warnings'> {
  models: ManagedModel[];
  companions: ManagedCompanion[];
}

/** `GET catalog`: {@link CatalogBlocker} without `names` and `linkTarget`. */
export type ManagedCatalogBlocker = Omit<CatalogBlocker, 'names' | 'linkTarget'>;

export type ManagedCatalogBuild = Omit<CatalogBuildItem, 'blocker' | 'located'> & {
  blocker: ManagedCatalogBlocker | null;
  located: Pick<LocatedState, 'mode' | 'filesAvailable'> | null;
};

export type ManagedCatalogDraft = Omit<CatalogDraftItem, 'blocker'> & { blocker: ManagedCatalogBlocker | null };

export type ManagedCatalogItem = Omit<CatalogItem, 'builds' | 'draft'> & {
  builds: ManagedCatalogBuild[];
  draft?: ManagedCatalogDraft;
};

export interface ManagedCatalogResponse {
  items: ManagedCatalogItem[];
}

/** `GET catalog/updates`. */
export interface ManagedCatalogUpdatesResponse {
  items: { hfRepo: string; remoteRevision: string }[];
}

/** `GET downloads`: a job without `keptDir`. */
export type ManagedDownloadJob = Omit<ReturnType<DownloadManager['jobs']>[number], 'keptDir'>;

export interface ManagedDownloadsResponse {
  jobs: ManagedDownloadJob[];
}

/** `POST downloads`. */
export type ManagedDownloadStartResponse = Pick<ManagedDownloadJob, 'id' | 'slug' | 'repo' | 'kind'>;

/** `DELETE downloads/:id`. */
export interface ManagedDownloadCancelResponse {
  cancelled: true;
  id: string;
}

/** `POST engine/start` and `POST engine/stop`: accepted, not done; `GET host` tells the engine's state. */
export interface ManagedEngineResponse {
  requested: 'start' | 'stop';
}

export interface SavedRemoteHost {
  hostId: string;
  name: string;
  kind: 'portato' | 'mlx-serve';
  /** Empty (with `port` 0) for a host known only by its relay. */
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
  relay?: SavedRemoteRelay;
  /** From the host's pair and ping replies; absent until a host that sends it answers. */
  deviceKind?: DeviceKind;
  /** Live only, in {@link RemoteState}; never stored. Null until a connection works, and for a host without a relay. */
  path?: RemotePath | null;
  /** An mlx serve server's token from 1Password, set from the Password book; null for none. */
  tokenLink: RemoteTokenLink | null;
}

/**
 * The host's Cloudflare relay row.
 * - `sharing-off`: Sharing mode is off; the relay (if set up) is not connected.
 * - `not-set-up`: no relay.
 * - `browser`: waiting for the user to finish signing in to Cloudflare in the browser.
 * - `deploying` (progress 0.5): uploading the relay, on setup or when an update ships a new relay.
 * - `pick-account`: the first setup's sign-in reaches several Cloudflare accounts; it waits for one from `accounts`.
 * - `connecting`: reaching the relay (progress 0.85 right after a deploy, else null).
 * - `warming` (0.9): a relay deployed just now is not reachable yet (a new workers.dev name can take minutes).
 * - `ready`: the relay is connected.
 * - `reconnecting`: the relay is not reachable; trying again.
 * - `limit`: Cloudflare's free daily limit is used up until `limitResetsAt`.
 * - `needs-sign-in`: the relay needs an update and Cloudflare sign-in has expired; `error` names the relay's account
 *   when the last sign-in could not see it.
 * - `error`: setup failed or the relay refuses this Mac; `error` says why.
 */
export type CloudflareStatus =
  | 'sharing-off'
  | 'not-set-up'
  | 'browser'
  | 'deploying'
  | 'pick-account'
  | 'connecting'
  | 'warming'
  | 'ready'
  | 'reconnecting'
  | 'limit'
  | 'needs-sign-in'
  | 'error';

export interface CloudflareState {
  status: CloudflareStatus;
  /** A relay is deployed and its keys are saved ("Turn off" applies). */
  setUp: boolean;
  /** 0 to 1 while setting up, else null. */
  progress: number | null;
  /** `<script>.<subdomain>.workers.dev` once deployed. */
  hostName: string | null;
  accountName: string | null;
  /** How Portato signs in to Cloudflare for this relay. */
  auth: 'oauth' | 'token' | null;
  /** This build can sign in to Cloudflare in the browser (else only an API token works). */
  oauthAvailable: boolean;
  /** The next 00:00 UTC (ms) while `status` is `limit`. */
  limitResetsAt: number | null;
  error: string | null;
  /** Opens Cloudflare's token page with the relay's permissions filled in. */
  tokenTemplateUrl: string;
  /** The accounts to pick from while `status` is `pick-account`, else empty. */
  accounts: { id: string; name: string }[];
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
  /** Set while the host of the Remote Engine answers and its engine is off; absent while the host cannot be reached. */
  engineOff?: RemoteEngineOffReason;
}

export interface RemoteState {
  available: boolean;
  isRemoteSession: boolean;
  /** This device. */
  deviceKind: DeviceKind;
  host: RemoteHostState;
  active: ActiveRemoteConnection;
  discovered: DiscoveredPeer[];
  savedHosts: SavedRemoteHost[];
  discovering: boolean;
  outgoingPair: OutgoingPairRequest | null;
  cloudflare: CloudflareState;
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
  /** Mode `remote-engine` to a Portato host: start its engine when it is off, and wait until it serves. */
  startEngine?: true;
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
  | { action: 'set-token-link'; hostId: string; link: RemoteTokenLink | null }
  | { action: 'connect'; payload: ConnectRemoteRequest }
  | ({ action: 'host-api'; hostId: string } & RemoteHostApiRequest)
  | { action: 'remote-engine-live'; hostId?: string }
  | { action: 'remote-engine-series'; from: number; to: number; bucketMs: number; hostId?: string }
  | { action: 'cloudflare-set-up' }
  | { action: 'cloudflare-set-up-token'; token: string }
  | { action: 'cloudflare-sign-in' }
  | { action: 'cloudflare-retry' }
  | { action: 'cloudflare-pick-account'; accountId: string }
  | { action: 'cloudflare-cancel' }
  | { action: 'cloudflare-turn-off' }
  | { action: 'cloudflare-address' };

/** The answer to `cloudflare-address`. */
export interface CloudflareAddressResponse {
  /** `https://<script>.<subdomain>.workers.dev/#k=<access key>` */
  address: string;
}

export const CLOUDFLARE_STATUSES: readonly CloudflareStatus[] = [
  'sharing-off',
  'not-set-up',
  'browser',
  'deploying',
  'pick-account',
  'connecting',
  'warming',
  'ready',
  'reconnecting',
  'limit',
  'needs-sign-in',
  'error',
];

export const DEFAULT_CLOUDFLARE_STATE: CloudflareState = {
  status: 'not-set-up',
  setUp: false,
  progress: null,
  hostName: null,
  accountName: null,
  auth: null,
  oauthAvailable: false,
  limitResetsAt: null,
  error: null,
  tokenTemplateUrl: '',
  accounts: [],
};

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
const REMOTE_ENGINE_OFF_REASONS: readonly RemoteEngineOffReason[] = [
  'engine-stopped',
  'engine-starting',
  'engine-failed',
  'host-uses-remote-engine',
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

export function isRemoteEngineOffReason(value: unknown): value is RemoteEngineOffReason {
  return typeof value === 'string' && REMOTE_ENGINE_OFF_REASONS.includes(value as RemoteEngineOffReason);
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
    (value.requestedScope === undefined || isRemoteScope(value.requestedScope)) &&
    (value.mobile === undefined || typeof value.mobile === 'boolean') &&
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
    (value.mobile === undefined || typeof value.mobile === 'boolean') &&
    isFiniteNumber(value.createdAt) &&
    isFiniteNumberOrNull(value.lastSeenAt) &&
    isStringOrNull(value.peerHostId) &&
    typeof value.connected === 'boolean' &&
    (value.push === undefined || value.push === true) &&
    (value.app === undefined ? value.on === undefined : value.app === 'legato' && typeof value.on === 'string')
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
    typeof value.deviceKind === 'string' &&
    (value.pairingOpen === undefined || typeof value.pairingOpen === 'boolean') &&
    isFiniteNumber(value.lastSeenAt)
  );
}

export function isCloudflareStatus(value: unknown): value is CloudflareStatus {
  return typeof value === 'string' && CLOUDFLARE_STATUSES.includes(value as CloudflareStatus);
}

function isRemotePath(value: unknown): value is RemotePath {
  return value === 'direct' || value === 'relay';
}

function isCloudflareAccount(value: unknown): value is { id: string; name: string } {
  return isRecord(value) && typeof value.id === 'string' && value.id.length > 0 && typeof value.name === 'string';
}

function isCloudflareState(value: unknown): value is CloudflareState {
  if (!isRecord(value)) return false;
  return (
    isCloudflareStatus(value.status) &&
    typeof value.setUp === 'boolean' &&
    isFiniteNumberOrNull(value.progress) &&
    isStringOrNull(value.hostName) &&
    isStringOrNull(value.accountName) &&
    (value.auth === null || value.auth === 'oauth' || value.auth === 'token') &&
    typeof value.oauthAvailable === 'boolean' &&
    isFiniteNumberOrNull(value.limitResetsAt) &&
    isStringOrNull(value.error) &&
    typeof value.tokenTemplateUrl === 'string' &&
    Array.isArray(value.accounts) &&
    value.accounts.every(isCloudflareAccount)
  );
}

/** 1 to 128 characters with no control character, as the 1Password helper takes an account or an id. */
function isLinkText(value: unknown): value is string {
  if (typeof value !== 'string' || value === '' || value.length > 128) return false;
  for (const ch of value) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) return false;
  }
  return true;
}

/** A token link with exactly its five fields. */
export function isRemoteTokenLink(value: unknown): value is RemoteTokenLink {
  return (
    isRecord(value) &&
    Object.keys(value).length === 5 &&
    isLinkText(value.account) &&
    isLinkText(value.vaultId) &&
    isLinkText(value.itemId) &&
    (value.sectionId === null || isLinkText(value.sectionId)) &&
    isLinkText(value.fieldId)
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
    isFiniteNumber(value.addedAt) &&
    (value.relay === undefined || (isRecord(value.relay) && typeof value.relay.url === 'string')) &&
    isOptionalString(value.deviceKind) &&
    (value.path === undefined || value.path === null || isRemotePath(value.path)) &&
    (value.tokenLink === null || isRemoteTokenLink(value.tokenLink))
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
    (value.localProxyUrl === undefined || isStringOrNull(value.localProxyUrl)) &&
    (value.engineOff === undefined || isRemoteEngineOffReason(value.engineOff))
  );
}

export function isRemoteState(value: unknown): value is RemoteState {
  if (!isRecord(value)) return false;
  return (
    typeof value.available === 'boolean' &&
    typeof value.isRemoteSession === 'boolean' &&
    typeof value.deviceKind === 'string' &&
    isRemoteHostState(value.host) &&
    isActiveRemoteConnection(value.active) &&
    Array.isArray(value.discovered) &&
    value.discovered.every(isDiscoveredPeer) &&
    Array.isArray(value.savedHosts) &&
    value.savedHosts.every(isSavedRemoteHost) &&
    typeof value.discovering === 'boolean' &&
    (value.outgoingPair === null || isOutgoingPairRequest(value.outgoingPair)) &&
    isCloudflareState(value.cloudflare)
  );
}
