/**
 * Persistent configuration, paired-device registry, secret storage, and single-use
 * pairing PIN / pairing code management for Portato Remote Access.
 *
 * Strictly native-addon-free and Electron-import-free: Electron MAIN injects
 * `createSafeStorageSecretBox(safeStorage)` while tests can inject an in-memory
 * cipher or `createPlainSecretBox()`.
 */

import { createHash, randomBytes, randomInt, randomUUID, timingSafeEqual } from 'node:crypto';
import { chmod, mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { isIP } from 'node:net';
import { hostname } from 'node:os';
import { join } from 'node:path';

import type {
  ActiveConnectionMode,
  DeviceKind,
  HostSharingMode,
  IncomingPairRequest,
  PairedApp,
  PairedClientDevice,
  PairingSessionInfo,
  PairRequestStatus,
  RemoteScope,
  RemoteTokenLink,
  SavedRemoteHost,
  UpdateHostConfigRequest,
} from '@mlx-node/dashboard';

import { parseDeviceKindField } from './device-kind.js';
import { computePairingPinProof, fingerprintsEqual, normalizeFingerprint } from './pq-tls.js';
import { parsePushRegistration, type DevicePush, type PushRegistration } from './push.js';
import { isRelayKey, parseRelayUrl, type RelayEndpoint } from './relay/address.js';
import { readRemoteTokenLink } from './token-link.js';

export const DEFAULT_REMOTE_PORT = 8443;
export const CLOUDFLARE_KEYCHAIN_TEXT = 'Portato needs the system keychain to keep your Cloudflare sign-in safe.';
export const PAIRING_TTL_MS = 120_000;
export const MAX_PAIRING_ATTEMPTS = 5;
export const PAIRING_CODE_PREFIX = 'portato-pair-v1:';

export const PAIR_REQUEST_TTL_MS = 60_000;
/** An answered request stays this long so the client's last long-poll can still read the answer. */
export const PAIR_REQUEST_RETENTION_MS = 60_000;
/** The host user answers one popup at a time; more open requests than this is spam. */
export const MAX_OPEN_PAIR_REQUESTS = 3;
/** After Deny, the same address may not ask again at once, so Deny actually stops the popups. */
export const PAIR_REQUEST_DENY_COOLDOWN_MS = 30_000;
/** Every new request counts, whatever became of it: withdrawing one does not buy a fresh popup. */
export const PAIR_REQUEST_WINDOW_MS = 60_000;
export const MAX_PAIR_REQUESTS_PER_ADDRESS = 3;
export const MAX_PAIR_REQUESTS_TOTAL = 10;
/** 128 bits of client randomness as lowercase hex. */
export const PAIR_REQUEST_SECRET_HEX_CHARS = 32;
const HOST_ID_HEX_CHARS = 32;
/** Bounds memory when a peer creates and cancels requests in a loop; the oldest answered ones go first. */
const MAX_RETAINED_PAIR_REQUESTS = 32;

const DEFAULT_LAST_SEEN_DEBOUNCE_MS = 5_000;
const CONFIG_FILE = 'config.json';
const SECRETS_FILE = 'secrets.json';
const MAX_PAIRING_CODE_PAYLOAD_CHARS = 4096;
const MAX_DEVICE_NAME_LENGTH = 128;
const MAX_HOST_NAME_LENGTH = 128;
const MAX_TOKEN_LENGTH = 512;

const HEX64_RE = /^[0-9a-fA-F]{64}$/;
const PIN_RE = /^\d{6}$/;
const SHORT_CODE_RE = /^[0-9A-F]{4}-[0-9A-F]{4}$/i;
const BASE64URL_RE = /^[A-Za-z0-9_-]+$/;
const HOST_MODES: readonly HostSharingMode[] = ['off', 'inference', 'control'];
const REMOTE_SCOPES: readonly RemoteScope[] = ['inference', 'control'];
const ACTIVE_MODES: readonly ActiveConnectionMode[] = ['local', 'remote-engine', 'remote-control'];
const PAIRED_APPS: readonly PairedApp[] = ['legato'];

// ---------------------------------------------------------------------------
// SecretBox Abstraction
// ---------------------------------------------------------------------------

export interface SecretBox {
  isAvailable(): boolean;
  /** The key is held by the OS keychain (macOS Keychain, Windows DPAPI, a Linux Secret Service or KWallet). */
  isOsBacked(): boolean;
  encrypt(plaintext: string): Buffer;
  decrypt(ciphertext: Buffer): string;
}

/** Structural slice of Electron's `safeStorage` module so this file never imports `electron`. */
export interface SafeStorageLike {
  isEncryptionAvailable(): boolean;
  encryptString(plainText: string): Buffer;
  decryptString(encrypted: Buffer): string;
  /** Linux only: the password store Electron picked. */
  getSelectedStorageBackend?(): string;
}

/** Fallback SecretBox for headless or non-Electron test environments (stores unencrypted in 0o600 files). */
export function createPlainSecretBox(): SecretBox {
  return {
    isAvailable(): boolean {
      return false;
    },
    isOsBacked(): boolean {
      return false;
    },
    encrypt(plaintext: string): Buffer {
      return Buffer.from(plaintext, 'utf8');
    },
    decrypt(ciphertext: Buffer): string {
      return ciphertext.toString('utf8');
    },
  };
}

/** Adapt Electron's `safeStorage` into a {@link SecretBox}. */
export function createSafeStorageSecretBox(
  safeStorage: SafeStorageLike,
  platform: NodeJS.Platform = process.platform,
): SecretBox {
  const isAvailable = (): boolean => {
    try {
      return safeStorage.isEncryptionAvailable();
    } catch {
      return false;
    }
  };
  return {
    isAvailable,
    isOsBacked(): boolean {
      if (!isAvailable()) return false;
      if (platform !== 'linux') return true;
      // `basic_text` encrypts with a key built into Chromium; `unknown` is the answer before the app is ready.
      try {
        const backend = safeStorage.getSelectedStorageBackend?.();
        return backend !== undefined && backend !== 'basic_text' && backend !== 'unknown';
      } catch {
        return false;
      }
    },
    encrypt(plaintext: string): Buffer {
      return safeStorage.encryptString(plaintext);
    },
    decrypt(ciphertext: Buffer): string {
      return safeStorage.decryptString(ciphertext);
    },
  };
}

// ---------------------------------------------------------------------------
// Store & Pairing Data Contracts
// ---------------------------------------------------------------------------

export interface HostRemoteConfig {
  mode: HostSharingMode;
  port: number;
  hostName: string;
  advertiseMdns: boolean;
}

export interface ActiveRemotePreference {
  mode: ActiveConnectionMode;
  hostId: string | null;
}

export interface StoredDeviceRecord {
  id: string;
  name: string;
  scope: RemoteScope;
  /** Kept from the pairing only: a later call must not lift a computer over an Engine only setting. */
  mobile?: true;
  tokenHash: string;
  createdAt: number;
  lastSeenAt: number | null;
  /**
   * What the client says its own host id is. Never use it to give access. A new pairing only ends the older ones that
   * have the same id.
   */
  peerHostId: string | null;
  /** Where a phone gets its pushes: a sealed {@link PushRegistration}. In this record, it ends in the same write. */
  push?: StoredSecretEntry;
  /** Set together with `on`: an app that a paired phone got this key for. Its scope is always `inference`. */
  app?: PairedApp;
  /** The id of that phone's record. This record ends with it. */
  on?: string;
}

/** What a paired client says about itself on an authenticated call; null when it did not say. */
export interface DeviceLabelsUpdate {
  name: string | null;
  peerHostId: string | null;
}

export interface AuthenticatedDevice {
  id: string;
  name: string;
  scope: RemoteScope;
  mobile: boolean;
  /** An app on a paired phone, for the models only. */
  app?: PairedApp;
}

export interface PairingCodePayload {
  version: 1;
  hostId: string;
  hostName: string;
  addresses: string[];
  port: number;
  certFingerprint256: string;
  shortCode: string;
  pin: string;
  scope: RemoteScope;
  expiresAt: number;
  /** The host's Cloudflare relay, when it has one. */
  relay?: RelayEndpoint;
}

/** This Mac's Cloudflare relay, as deployed. */
export interface CloudflareRelayConfig {
  accountId: string;
  accountName: string;
  scriptName: string;
  subdomain: string;
  /** `https://<script>.<subdomain>.workers.dev` */
  url: string;
  /** The relay source version last deployed; null until a deploy finishes. */
  deployedVersion: string | null;
  auth: 'oauth' | 'token';
}

export interface CloudflareOAuthSecret {
  accessToken: string;
  refreshToken: string | null;
  expiresAt: number;
}

/** Kept encrypted in secrets.json. */
export interface CloudflareSecrets {
  hostKey: string;
  accessKey: string;
  oauth: CloudflareOAuthSecret | null;
  apiToken: string | null;
}

/** A Cloudflare save or forget that failed, with the files it wrote before it failed. */
export class CloudflareWriteError extends Error {
  readonly secretsWritten: boolean;
  readonly configWritten: boolean;

  constructor(cause: unknown, written: { secrets: boolean; config: boolean }) {
    super(cause instanceof Error ? cause.message : String(cause), { cause });
    this.name = 'CloudflareWriteError';
    this.secretsWritten = written.secrets;
    this.configWritten = written.config;
  }
}

export interface StartPairingOptions {
  scope: RemoteScope;
  hostId: string;
  hostName: string;
  addresses: string[];
  port: number;
  certFingerprint256: string;
  shortCode: string;
  /** Carried in the pairing code so a Mac away from this network can pair through the relay. */
  relay?: RelayEndpoint | null;
}

export interface ConsumePairingPinOptions {
  pinProof?: string;
  pin?: string;
  hostId: string;
  certFingerprint256: string;
  deviceName: string;
  deviceHostId?: unknown;
  requestedScope?: RemoteScope;
  /** The device says it is a phone or a tablet. For a bound PIN, what its approved request said counts. */
  mobile?: boolean;
  maxAllowedScope: RemoteScope;
  /** Required when the active session was made by approving a pair request. */
  requestSecret?: string;
}

export interface CreatePairRequestOptions {
  requestSecret: unknown;
  deviceName: unknown;
  deviceHostId?: unknown;
  requestedScope?: RemoteScope;
  mobile?: boolean;
  address: string;
}

export type CreatePairRequestResult =
  | { ok: true; request: IncomingPairRequest }
  | { ok: false; status: 400 | 409 | 429; error: string };

/** What the requesting client may read about its own request. */
export interface PairRequestClientView {
  id: string;
  status: PairRequestStatus;
  pinExpiresAt: number | null;
}

export type ApprovePairRequestResult =
  | { ok: true; session: PairingSessionInfo }
  | { ok: false; status: 404 | 409; error: string };

export type DenyPairRequestResult = { ok: true } | { ok: false; status: 404 | 409; error: string };

export interface NewPairedDevice {
  ok: true;
  device: PairedClientDevice;
  deviceToken: string;
  /** The older records that this one ended. Their connections must end too. */
  replacedDeviceIds: string[];
}

export type ConsumePairingResult = NewPairedDevice | { ok: false; status: 400 | 401 | 403 | 429; error: string };

export type GrantAppResult = NewPairedDevice | { ok: false; status: 400 | 401; error: string };

export type PrivateFileWriter = (filePath: string, content: string) => Promise<void>;

export interface RemoteStoreOptions {
  dir: string;
  secretBox?: SecretBox;
  now?: () => number;
  pairingTtlMs?: number;
  pairRequestTtlMs?: number;
  lastSeenDebounceMs?: number;
  /** Custom atomic private file writer seam for tests; defaults to {@link atomicWritePrivateFile}. */
  writePrivateFile?: PrivateFileWriter;
}

interface PersistedRemoteConfig {
  version: 1;
  host: HostRemoteConfig;
  devices: StoredDeviceRecord[];
  savedHosts: SavedRemoteHost[];
  activePreference: ActiveRemotePreference;
  cloudflare?: CloudflareRelayConfig;
}

interface StoredSecretEntry {
  encrypted: boolean;
  data: string;
}

interface PersistedRemoteSecrets {
  version: 1;
  tokens: Record<string, StoredSecretEntry>;
  /** Client side: the relay access key of each saved host that has a relay. */
  relayKeys?: Record<string, StoredSecretEntry>;
  /** Host side: {@link CloudflareSecrets} as JSON. */
  cloudflare?: StoredSecretEntry;
}

interface ActivePairingInternal extends Omit<PairingSessionInfo, 'requestId' | 'deviceName'> {
  hostId: string;
  certFingerprint256: string;
  failedAttempts: number;
  boundRequestId: string | null;
}

interface PairRequestRecord {
  id: string;
  secretDigest: Buffer;
  deviceName: string;
  peerHostId: string | null;
  address: string;
  createdAt: number;
  expiresAt: number;
  status: PairRequestStatus;
  requestedScope?: RemoteScope;
  mobile: boolean;
  scope?: RemoteScope;
  pairedDeviceId?: string;
  endedAt: number | null;
  /** The client read the final status once; its secret no longer finds the record. */
  clientRead: boolean;
}

const OPEN_PAIR_REQUEST_STATUSES: readonly PairRequestStatus[] = ['pending', 'approved'];

function isOpenPairRequestStatus(status: PairRequestStatus): boolean {
  return OPEN_PAIR_REQUEST_STATUSES.includes(status);
}

function isHexChar(code: number): boolean {
  return (code >= 0x30 && code <= 0x39) || (code >= 0x61 && code <= 0x66) || (code >= 0x41 && code <= 0x46);
}

function parseHex(value: unknown, chars: number): string | null {
  if (typeof value !== 'string' || value.length !== chars) return null;
  for (let i = 0; i < value.length; i += 1) {
    if (!isHexChar(value.charCodeAt(i))) return null;
  }
  return value.toLowerCase();
}

/** The request secret as lowercase hex, or null unless it is exactly 32 hex characters. */
export function parsePairRequestSecret(value: unknown): string | null {
  return parseHex(value, PAIR_REQUEST_SECRET_HEX_CHARS);
}

export function parsePeerHostId(value: unknown): string | null {
  return parseHex(value, HOST_ID_HEX_CHARS);
}

export function isPairedApp(value: unknown): value is PairedApp {
  return typeof value === 'string' && PAIRED_APPS.includes(value as PairedApp);
}

/**
 * Only a device with Full control may give an app a key, so only such a record can have app records. Never ask for
 * `mobile` here: a phone that paired before 0.0.35 has a record without it. A new pairing of a phone always has it.
 */
function mayHaveApps(device: StoredDeviceRecord): boolean {
  return device.scope === 'control';
}

function digestPairRequestSecret(secret: string): Buffer {
  return createHash('sha256').update(secret, 'utf8').digest();
}

function newDeviceToken(): { deviceToken: string; tokenDigest: Buffer } {
  const deviceToken = randomBytes(32).toString('base64url');
  return { deviceToken, tokenDigest: createHash('sha256').update(deviceToken, 'utf8').digest() };
}

function hasControlChar(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

function normalizeDeviceName(value: unknown): string | null {
  const name = typeof value === 'string' ? value.trim() : '';
  if (name.length === 0 || name.length > MAX_DEVICE_NAME_LENGTH || hasControlChar(name)) return null;
  return name;
}

// ---------------------------------------------------------------------------
// Helpers & Validation
// ---------------------------------------------------------------------------

export function defaultHostName(): string {
  const cleaned = hostname()
    .trim()
    .replace(/\.local\.?$/i, '')
    .trim();
  return cleaned.length > 0 ? cleaned.slice(0, MAX_HOST_NAME_LENGTH) : 'Portato';
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isValidHostMode(value: unknown): value is HostSharingMode {
  return typeof value === 'string' && HOST_MODES.includes(value as HostSharingMode);
}

function isValidScope(value: unknown): value is RemoteScope {
  return typeof value === 'string' && REMOTE_SCOPES.includes(value as RemoteScope);
}

function isValidActiveMode(value: unknown): value is ActiveConnectionMode {
  return typeof value === 'string' && ACTIVE_MODES.includes(value as ActiveConnectionMode);
}

function isValidPort(value: unknown, allowZero: boolean): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= (allowZero ? 0 : 1) && value <= 65535;
}

function hasControlOrWhitespace(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code <= 0x20 || code === 0x7f) return true;
  }
  return false;
}

function sanitizeAddresses(addresses: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of addresses) {
    if (typeof raw !== 'string') continue;
    const trimmed = raw.trim();
    if (trimmed.length === 0 || trimmed.length > 255 || hasControlOrWhitespace(trimmed)) continue;
    if (!seen.has(trimmed)) {
      seen.add(trimmed);
      out.push(trimmed);
    }
  }
  return out;
}

function constantTimeEqualUtf8(a: string, b: string): boolean {
  // Hash both values with SHA-256 so `timingSafeEqual` always compares fixed 32-byte
  // buffers without leaking input length differences.
  const digestA = createHash('sha256').update(a, 'utf8').digest();
  const digestB = createHash('sha256').update(b, 'utf8').digest();
  return timingSafeEqual(digestA, digestB);
}

function cloneTokenLink(link: RemoteTokenLink | null): RemoteTokenLink | null {
  if (link === null) return null;
  const { account, vaultId, itemId, sectionId, fieldId } = link;
  return { account, vaultId, itemId, sectionId, fieldId };
}

function cloneSavedHost(host: SavedRemoteHost): SavedRemoteHost {
  const copy: SavedRemoteHost = {
    hostId: host.hostId,
    name: host.name,
    kind: host.kind,
    host: host.host,
    port: host.port,
    addresses: [...host.addresses],
    scope: host.scope,
    pqVerified: host.pqVerified,
    lastConnectedAt: host.lastConnectedAt,
    addedAt: host.addedAt,
    tokenLink: cloneTokenLink(host.tokenLink),
  };
  if (host.baseUrl !== undefined) copy.baseUrl = host.baseUrl;
  if (host.certFingerprint256 !== undefined) copy.certFingerprint256 = host.certFingerprint256;
  if (host.identityPubKeyPem !== undefined) copy.identityPubKeyPem = host.identityPubKeyPem;
  if (host.shortCode !== undefined) copy.shortCode = host.shortCode;
  if (host.relay !== undefined) copy.relay = { url: host.relay.url };
  if (host.deviceKind !== undefined) copy.deviceKind = host.deviceKind;
  return copy;
}

/** A relay URL kept on disk; whether an insecure dev relay may be used is decided when dialing. */
function parseStoredRelayUrl(value: unknown): string | null {
  return parseRelayUrl(value, true)?.url ?? null;
}

const MAX_CLOUDFLARE_NAME_CHARS = 256;

function boundedText(value: unknown, maxChars: number): string | null {
  if (typeof value !== 'string' || value.length === 0 || value.length > maxChars || hasControlChar(value)) {
    return null;
  }
  return value;
}

function parseCloudflareConfig(raw: unknown): CloudflareRelayConfig | null {
  if (!isRecord(raw)) return null;
  const accountId = boundedText(raw.accountId, 64);
  const accountName = boundedText(raw.accountName, MAX_CLOUDFLARE_NAME_CHARS);
  const scriptName = boundedText(raw.scriptName, 63);
  const subdomain = boundedText(raw.subdomain, 63);
  const url = parseStoredRelayUrl(raw.url);
  const deployedVersion = raw.deployedVersion === null ? null : boundedText(raw.deployedVersion, 128);
  if (
    accountId === null ||
    accountName === null ||
    scriptName === null ||
    subdomain === null ||
    url === null ||
    (raw.deployedVersion !== null && deployedVersion === null) ||
    (raw.auth !== 'oauth' && raw.auth !== 'token')
  ) {
    return null;
  }
  return { accountId, accountName, scriptName, subdomain, url, deployedVersion, auth: raw.auth };
}

function parseCloudflareSecrets(text: string): CloudflareSecrets | null {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return null;
  }
  if (!isRecord(raw) || !isRelayKey(raw.hostKey) || !isRelayKey(raw.accessKey)) return null;
  let oauth: CloudflareOAuthSecret | null = null;
  if (raw.oauth !== null && raw.oauth !== undefined) {
    const o = raw.oauth;
    if (
      !isRecord(o) ||
      boundedText(o.accessToken, MAX_TOKEN_LENGTH * 8) === null ||
      (o.refreshToken !== null && boundedText(o.refreshToken, MAX_TOKEN_LENGTH * 8) === null) ||
      typeof o.expiresAt !== 'number' ||
      !Number.isFinite(o.expiresAt)
    ) {
      return null;
    }
    oauth = {
      accessToken: o.accessToken as string,
      refreshToken: o.refreshToken as string | null,
      expiresAt: o.expiresAt,
    };
  }
  const apiToken =
    raw.apiToken === null || raw.apiToken === undefined ? null : boundedText(raw.apiToken, MAX_TOKEN_LENGTH);
  if (raw.apiToken !== null && raw.apiToken !== undefined && apiToken === null) return null;
  return { hostKey: raw.hostKey, accessKey: raw.accessKey, oauth, apiToken };
}

function parseSecretEntries(raw: unknown): Record<string, StoredSecretEntry> {
  const out: Record<string, StoredSecretEntry> = {};
  if (!isRecord(raw)) return out;
  for (const [key, value] of Object.entries(raw)) {
    if (key.length > 0 && isStoredSecretEntry(value)) out[key] = { encrypted: value.encrypted, data: value.data };
  }
  return out;
}

function isStoredSecretEntry(value: unknown): value is StoredSecretEntry {
  return isRecord(value) && typeof value.encrypted === 'boolean' && typeof value.data === 'string';
}

function isEnoent(error: unknown): boolean {
  return typeof error === 'object' && error !== null && (error as NodeJS.ErrnoException).code === 'ENOENT';
}

async function readUtf8IfExists(filePath: string): Promise<string | null> {
  try {
    return await readFile(filePath, 'utf8');
  } catch (error) {
    if (isEnoent(error)) return null;
    throw error;
  }
}

async function ensurePrivateDir(dir: string): Promise<void> {
  await mkdir(dir, { recursive: true, mode: 0o700 });
  if (process.platform !== 'win32') {
    await chmod(dir, 0o700);
  }
}

export async function atomicWritePrivateFile(filePath: string, content: string): Promise<void> {
  const tmpPath = `${filePath}.tmp.${String(process.pid)}.${randomBytes(6).toString('hex')}`;
  try {
    await writeFile(tmpPath, content, { encoding: 'utf8', mode: 0o600, flag: 'wx' });
    if (process.platform !== 'win32') {
      await chmod(tmpPath, 0o600);
    }
    await rename(tmpPath, filePath);
  } catch (error) {
    await unlink(tmpPath).catch(() => {});
    throw error;
  }
}

function createDefaultConfig(): PersistedRemoteConfig {
  return {
    version: 1,
    host: {
      mode: 'off',
      port: DEFAULT_REMOTE_PORT,
      hostName: defaultHostName(),
      advertiseMdns: true,
    },
    devices: [],
    savedHosts: [],
    activePreference: {
      mode: 'local',
      hostId: null,
    },
  };
}

/** Null for a record with a broken `app` or `on`: read without them, it would be a device that nobody approved. */
function parseAppFields(raw: Record<string, unknown>): Pick<StoredDeviceRecord, 'app' | 'on'> | null {
  const { app, on, scope } = raw;
  if (app === undefined && on === undefined) return {};
  return isPairedApp(app) && typeof on === 'string' && scope === 'inference' ? { app, on } : null;
}

function parseDeviceRecord(raw: unknown): StoredDeviceRecord | null {
  if (!isRecord(raw)) return null;
  const appFields = parseAppFields(raw);
  if (
    appFields === null ||
    typeof raw.id !== 'string' ||
    raw.id.length === 0 ||
    typeof raw.name !== 'string' ||
    raw.name.trim().length === 0 ||
    !isValidScope(raw.scope) ||
    typeof raw.tokenHash !== 'string' ||
    !HEX64_RE.test(raw.tokenHash) ||
    typeof raw.createdAt !== 'number' ||
    !Number.isFinite(raw.createdAt) ||
    (raw.lastSeenAt !== null && (typeof raw.lastSeenAt !== 'number' || !Number.isFinite(raw.lastSeenAt)))
  ) {
    return null;
  }
  return {
    id: raw.id,
    name: raw.name.trim().slice(0, MAX_DEVICE_NAME_LENGTH),
    scope: raw.scope,
    ...(raw.mobile === true ? { mobile: true } : {}),
    tokenHash: raw.tokenHash.toLowerCase(),
    createdAt: raw.createdAt,
    lastSeenAt: raw.lastSeenAt,
    peerHostId: parsePeerHostId(raw.peerHostId),
    ...(isStoredSecretEntry(raw.push) ? { push: { encrypted: raw.push.encrypted, data: raw.push.data } } : {}),
    ...appFields,
  };
}

/** What the page may know of a record. */
function deviceView(device: StoredDeviceRecord): PairedClientDevice {
  return {
    id: device.id,
    name: device.name,
    scope: device.scope,
    ...(device.mobile === true ? { mobile: true } : {}),
    createdAt: device.createdAt,
    lastSeenAt: device.lastSeenAt,
    peerHostId: device.peerHostId,
    connected: false,
    ...(device.app !== undefined ? { app: device.app, on: device.on } : {}),
  };
}

function parseSavedHostRecord(raw: unknown): SavedRemoteHost | null {
  if (!isRecord(raw)) return null;
  // No `tokenLink` key means no link (hosts saved before links existed); a bad one drops the host like any bad field.
  const tokenLink = raw.tokenLink === undefined ? null : readRemoteTokenLink(raw.tokenLink);
  if (tokenLink === 'invalid') return null;
  if (
    typeof raw.hostId !== 'string' ||
    raw.hostId.length === 0 ||
    typeof raw.name !== 'string' ||
    raw.name.length === 0 ||
    (raw.kind !== 'portato' && raw.kind !== 'mlx-serve') ||
    typeof raw.host !== 'string' ||
    !isValidPort(raw.port, true) ||
    !Array.isArray(raw.addresses) ||
    !raw.addresses.every((item) => typeof item === 'string') ||
    (raw.baseUrl !== undefined && typeof raw.baseUrl !== 'string') ||
    (raw.certFingerprint256 !== undefined && typeof raw.certFingerprint256 !== 'string') ||
    (raw.identityPubKeyPem !== undefined && typeof raw.identityPubKeyPem !== 'string') ||
    (raw.shortCode !== undefined && typeof raw.shortCode !== 'string') ||
    !isValidScope(raw.scope) ||
    typeof raw.pqVerified !== 'boolean' ||
    (raw.lastConnectedAt !== null &&
      (typeof raw.lastConnectedAt !== 'number' || !Number.isFinite(raw.lastConnectedAt))) ||
    typeof raw.addedAt !== 'number' ||
    !Number.isFinite(raw.addedAt)
  ) {
    return null;
  }
  const relayUrl = isRecord(raw.relay) ? parseStoredRelayUrl(raw.relay.url) : null;
  const deviceKind = parseDeviceKindField(raw.deviceKind);
  const host: SavedRemoteHost = {
    hostId: raw.hostId,
    name: raw.name,
    kind: raw.kind,
    host: raw.host,
    port: raw.port,
    addresses: sanitizeAddresses(raw.addresses),
    scope: raw.scope,
    pqVerified: raw.pqVerified,
    lastConnectedAt: raw.lastConnectedAt,
    addedAt: raw.addedAt,
    tokenLink,
  };
  if (raw.baseUrl !== undefined) host.baseUrl = raw.baseUrl;
  if (raw.certFingerprint256 !== undefined) host.certFingerprint256 = raw.certFingerprint256;
  if (raw.identityPubKeyPem !== undefined) host.identityPubKeyPem = raw.identityPubKeyPem;
  if (raw.shortCode !== undefined) host.shortCode = raw.shortCode;
  if (relayUrl !== null) host.relay = { url: relayUrl };
  if (deviceKind !== null) host.deviceKind = deviceKind;
  return host;
}

function parsePersistedConfig(rawText: string): PersistedRemoteConfig {
  const defaults = createDefaultConfig();
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return defaults;
  }
  if (!isRecord(parsed) || parsed.version !== 1) {
    return defaults;
  }

  const hostRaw = isRecord(parsed.host) ? parsed.host : {};
  const hostNameRaw = typeof hostRaw.hostName === 'string' ? hostRaw.hostName.trim() : '';
  const host: HostRemoteConfig = {
    mode: isValidHostMode(hostRaw.mode) ? hostRaw.mode : defaults.host.mode,
    port: isValidPort(hostRaw.port, true) ? hostRaw.port : defaults.host.port,
    hostName: hostNameRaw.length > 0 ? hostNameRaw.slice(0, MAX_HOST_NAME_LENGTH) : defaults.host.hostName,
    advertiseMdns: typeof hostRaw.advertiseMdns === 'boolean' ? hostRaw.advertiseMdns : defaults.host.advertiseMdns,
  };

  const devices: StoredDeviceRecord[] = [];
  const seenDeviceIds = new Set<string>();
  if (Array.isArray(parsed.devices)) {
    for (const item of parsed.devices) {
      const record = parseDeviceRecord(item);
      if (record !== null && !seenDeviceIds.has(record.id)) {
        seenDeviceIds.add(record.id);
        devices.push(record);
      }
    }
  }
  const phoneIds = new Set(devices.filter(mayHaveApps).map((device) => device.id));

  const savedHosts: SavedRemoteHost[] = [];
  const seenHostIds = new Set<string>();
  if (Array.isArray(parsed.savedHosts)) {
    for (const item of parsed.savedHosts) {
      const record = parseSavedHostRecord(item);
      if (record !== null && !seenHostIds.has(record.hostId)) {
        seenHostIds.add(record.hostId);
        savedHosts.push(record);
      }
    }
  }

  const prefRaw = isRecord(parsed.activePreference) ? parsed.activePreference : {};
  const prefMode = isValidActiveMode(prefRaw.mode) ? prefRaw.mode : 'local';
  const prefHostId =
    prefMode === 'local'
      ? null
      : typeof prefRaw.hostId === 'string' && prefRaw.hostId.length > 0
        ? prefRaw.hostId
        : null;

  const cloudflare = parseCloudflareConfig(parsed.cloudflare);
  return {
    version: 1,
    host,
    devices: devices.filter((device) => device.on === undefined || phoneIds.has(device.on)),
    savedHosts,
    activePreference: {
      mode: prefMode,
      hostId: prefHostId,
    },
    ...(cloudflare !== null ? { cloudflare } : {}),
  };
}

function parsePersistedSecrets(rawText: string): PersistedRemoteSecrets {
  const empty: PersistedRemoteSecrets = { version: 1, tokens: {} };
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return empty;
  }
  if (!isRecord(parsed) || parsed.version !== 1 || !isRecord(parsed.tokens)) {
    return empty;
  }
  const tokens = parseSecretEntries(parsed.tokens);
  const relayKeys = parseSecretEntries(parsed.relayKeys);
  return {
    version: 1,
    tokens,
    ...(Object.keys(relayKeys).length > 0 ? { relayKeys } : {}),
    ...(isStoredSecretEntry(parsed.cloudflare) ? { cloudflare: { ...parsed.cloudflare } } : {}),
  };
}

// ---------------------------------------------------------------------------
// Pairing Code Codec
// ---------------------------------------------------------------------------

/** Encode a structured pairing payload into a copy-pasteable `portato-pair-v1:<base64url>` string. */
export function encodePairingCode(payload: PairingCodePayload): string {
  const json = JSON.stringify(payload);
  return `${PAIRING_CODE_PREFIX}${Buffer.from(json, 'utf8').toString('base64url')}`;
}

/**
 * Strictly parse and validate a `portato-pair-v1:<base64url>` pairing code.
 * Never throws; returns `null` for any malformed or invalid input.
 */
export function parsePairingCode(input: string): PairingCodePayload | null {
  if (typeof input !== 'string') return null;
  const trimmed = input.trim();
  if (!trimmed.startsWith(PAIRING_CODE_PREFIX)) return null;

  const encoded = trimmed.slice(PAIRING_CODE_PREFIX.length);
  if (encoded.length === 0 || encoded.length > MAX_PAIRING_CODE_PAYLOAD_CHARS || !BASE64URL_RE.test(encoded)) {
    return null;
  }

  let parsed: unknown;
  try {
    const decoded = Buffer.from(encoded, 'base64url').toString('utf8');
    parsed = JSON.parse(decoded);
  } catch {
    return null;
  }

  if (!isRecord(parsed) || parsed.version !== 1) return null;

  if (
    typeof parsed.hostId !== 'string' ||
    parsed.hostId.length === 0 ||
    parsed.hostId.length > 128 ||
    hasControlOrWhitespace(parsed.hostId)
  ) {
    return null;
  }

  if (typeof parsed.hostName !== 'string') return null;
  const hostName = parsed.hostName.trim();
  if (hostName.length === 0 || hostName.length > 256) return null;

  if (!Array.isArray(parsed.addresses) || parsed.addresses.length > 32) return null;
  const addresses: string[] = [];
  for (const entry of parsed.addresses) {
    if (typeof entry !== 'string') return null;
    const addr = entry.trim();
    if (addr.length === 0 || addr.length > 255 || hasControlOrWhitespace(addr)) return null;
    addresses.push(addr);
  }

  if (!isValidPort(parsed.port, false)) return null;

  if (typeof parsed.certFingerprint256 !== 'string') return null;
  const normFp = normalizeFingerprint(parsed.certFingerprint256);
  if (normFp.length !== 64 || !HEX64_RE.test(normFp)) return null;

  if (typeof parsed.shortCode !== 'string' || !SHORT_CODE_RE.test(parsed.shortCode.trim())) return null;
  if (typeof parsed.pin !== 'string' || !PIN_RE.test(parsed.pin)) return null;
  if (!isValidScope(parsed.scope)) return null;
  if (typeof parsed.expiresAt !== 'number' || !Number.isFinite(parsed.expiresAt) || parsed.expiresAt <= 0) {
    return null;
  }

  let relay: RelayEndpoint | undefined;
  if (parsed.relay !== undefined) {
    const url = isRecord(parsed.relay) ? parseStoredRelayUrl(parsed.relay.url) : null;
    if (url === null || !isRecord(parsed.relay) || !isRelayKey(parsed.relay.accessKey)) return null;
    relay = { url, accessKey: parsed.relay.accessKey };
  }

  return {
    version: 1,
    hostId: parsed.hostId,
    hostName,
    addresses,
    port: parsed.port,
    certFingerprint256: parsed.certFingerprint256,
    shortCode: parsed.shortCode.trim().toUpperCase(),
    pin: parsed.pin,
    scope: parsed.scope,
    expiresAt: parsed.expiresAt,
    ...(relay !== undefined ? { relay } : {}),
  };
}

// ---------------------------------------------------------------------------
// RemoteStore
// ---------------------------------------------------------------------------

export class RemoteStore {
  private readonly _dir: string;
  private readonly _configPath: string;
  private readonly _secretsPath: string;
  private readonly _secretBox: SecretBox;
  private readonly _now: () => number;
  private readonly _pairingTtlMs: number;
  private readonly _pairRequestTtlMs: number;
  private readonly _lastSeenDebounceMs: number;
  private readonly _writePrivateFile: PrivateFileWriter;

  private _config: PersistedRemoteConfig;
  private _secrets: PersistedRemoteSecrets;
  private readonly _deviceHashMap = new Map<string, Buffer>();
  private readonly _pendingRevocations = new Map<string, StoredDeviceRecord>();
  private readonly _openedPushes = new WeakMap<StoredSecretEntry, PushRegistration>();
  private _activePairing: ActivePairingInternal | null = null;

  private readonly _pairRequests = new Map<string, PairRequestRecord>();
  private readonly _deniedAddresses = new Map<string, number>();
  private readonly _admittedPairRequests: Array<{ address: string; at: number }> = [];
  /** Bound requests whose device record is being written; they read `paired` only once it is on disk. */
  private readonly _committingRequestIds = new Set<string>();
  private readonly _pairRequestListeners = new Set<() => void>();
  private _pairRequestsChanged = false;
  private _notifyingPairRequests = false;

  private _persistChain: Promise<void> = Promise.resolve();
  /** Host relay changes, each read against what the one before it wrote. */
  private _relayChain: Promise<unknown> = Promise.resolve();
  private _cloudflareRevision = 0;
  private _lastSeenDirty = false;
  private _lastSeenTimer: ReturnType<typeof setTimeout> | null = null;

  private constructor(opts: RemoteStoreOptions, config: PersistedRemoteConfig, secrets: PersistedRemoteSecrets) {
    this._dir = opts.dir;
    this._configPath = join(opts.dir, CONFIG_FILE);
    this._secretsPath = join(opts.dir, SECRETS_FILE);
    this._secretBox = opts.secretBox ?? createPlainSecretBox();
    this._now = opts.now ?? Date.now;
    this._pairingTtlMs = opts.pairingTtlMs ?? PAIRING_TTL_MS;
    this._pairRequestTtlMs = opts.pairRequestTtlMs ?? PAIR_REQUEST_TTL_MS;
    this._lastSeenDebounceMs = opts.lastSeenDebounceMs ?? DEFAULT_LAST_SEEN_DEBOUNCE_MS;
    this._writePrivateFile = opts.writePrivateFile ?? atomicWritePrivateFile;
    this._config = config;
    this._secrets = secrets;

    for (const dev of this._config.devices) {
      this._deviceHashMap.set(dev.id, Buffer.from(dev.tokenHash, 'hex'));
    }
  }

  static async open(opts: RemoteStoreOptions): Promise<RemoteStore> {
    await ensurePrivateDir(opts.dir);
    const [configText, secretsText] = await Promise.all([
      readUtf8IfExists(join(opts.dir, CONFIG_FILE)),
      readUtf8IfExists(join(opts.dir, SECRETS_FILE)),
    ]);
    const config = configText !== null ? parsePersistedConfig(configText) : createDefaultConfig();
    const secrets: PersistedRemoteSecrets =
      secretsText !== null ? parsePersistedSecrets(secretsText) : { version: 1, tokens: {} };
    return new RemoteStore(opts, config, secrets);
  }

  // -------------------------------------------------------------------------
  // Persistence Helpers
  // -------------------------------------------------------------------------

  private _enqueuePersist(task: () => Promise<void>): Promise<void> {
    const next = this._persistChain.then(task, task);
    this._persistChain = next.catch(() => {});
    return next;
  }

  private _clearLastSeenTimer(): void {
    if (this._lastSeenTimer !== null) {
      clearTimeout(this._lastSeenTimer);
      this._lastSeenTimer = null;
    }
  }

  /** `next` builds the file from the config as it is when the write runs, so a write queued before it is never undone. */
  private _persistConfig(
    next?: (current: PersistedRemoteConfig) => PersistedRemoteConfig,
    onCommitted?: () => void,
  ): Promise<void> {
    this._lastSeenDirty = false;
    this._clearLastSeenTimer();
    return this._enqueuePersist(async () => {
      await ensurePrivateDir(this._dir);
      const pendingRevocationIds = Array.from(this._pendingRevocations.keys());
      const serialized = `${JSON.stringify(next?.(this._config) ?? this._config, null, 2)}\n`;
      await this._writePrivateFile(this._configPath, serialized);
      onCommitted?.();
      for (const id of pendingRevocationIds) {
        this._pendingRevocations.delete(id);
      }
    });
  }

  private _persistSecrets(
    next?: (current: PersistedRemoteSecrets) => PersistedRemoteSecrets,
    onCommitted?: () => void,
  ): Promise<void> {
    return this._enqueuePersist(async () => {
      await ensurePrivateDir(this._dir);
      const serialized = `${JSON.stringify(next?.(this._secrets) ?? this._secrets, null, 2)}\n`;
      await this._writePrivateFile(this._secretsPath, serialized);
      onCommitted?.();
    });
  }

  private _scheduleLastSeenPersist(): void {
    this._lastSeenDirty = true;
    if (this._lastSeenTimer !== null) return;
    this._lastSeenTimer = setTimeout(() => {
      this._lastSeenTimer = null;
      if (!this._lastSeenDirty) return;
      void this._persistConfig().catch(() => {});
    }, this._lastSeenDebounceMs);
    this._lastSeenTimer.unref();
  }

  async flush(): Promise<void> {
    this._clearLastSeenTimer();
    if (this._lastSeenDirty || this._pendingRevocations.size > 0) {
      await this._persistConfig();
    } else {
      await this._persistChain;
    }
  }

  // -------------------------------------------------------------------------
  // Pairing Session Management
  // -------------------------------------------------------------------------

  startPairing(opts: StartPairingOptions): PairingSessionInfo {
    return this._startPairing(opts, null);
  }

  private _startPairing(opts: StartPairingOptions, bound: PairRequestRecord | null): PairingSessionInfo {
    if (!isValidScope(opts.scope)) {
      throw new RangeError(`Invalid pairing scope: ${String(opts.scope)}`);
    }
    if (!isValidPort(opts.port, false)) {
      throw new RangeError(`Invalid pairing port: ${String(opts.port)}`);
    }

    const pin = String(randomInt(0, 1_000_000)).padStart(6, '0');
    const expiresAt = this._now() + this._pairingTtlMs;
    const addresses = sanitizeAddresses(opts.addresses);
    const hostName = opts.hostName.trim() || defaultHostName();

    const pairingCode = encodePairingCode({
      version: 1,
      hostId: opts.hostId,
      hostName,
      addresses,
      port: opts.port,
      certFingerprint256: opts.certFingerprint256,
      shortCode: opts.shortCode,
      pin,
      scope: opts.scope,
      expiresAt,
      ...(opts.relay !== undefined && opts.relay !== null ? { relay: opts.relay } : {}),
    });

    this._endActivePairing('denied');
    this._activePairing = {
      pin,
      scope: opts.scope,
      expiresAt,
      pairingCode,
      shortCode: opts.shortCode,
      hostId: opts.hostId,
      certFingerprint256: opts.certFingerprint256,
      failedAttempts: 0,
      boundRequestId: bound?.id ?? null,
    };
    if (bound !== null) {
      bound.status = 'approved';
      bound.scope = opts.scope;
      bound.expiresAt = expiresAt;
      this._pairRequestsChanged = true;
    }
    const view = this._sessionView(this._activePairing);
    this._flushPairRequestChanges();
    return view;
  }

  getActivePairing(): PairingSessionInfo | null {
    this._expireActivePairing();
    const active = this._activePairing;
    this._flushPairRequestChanges();
    return active === null ? null : this._sessionView(active);
  }

  cancelPairing(): void {
    this._endActivePairing('denied');
    this._flushPairRequestChanges();
  }

  async consumePairingPin(opts: ConsumePairingPinOptions): Promise<ConsumePairingResult> {
    try {
      return await this._consumePairingPin(opts);
    } finally {
      this._flushPairRequestChanges();
    }
  }

  private async _consumePairingPin(opts: ConsumePairingPinOptions): Promise<ConsumePairingResult> {
    const deviceName = typeof opts.deviceName === 'string' ? opts.deviceName.trim() : '';
    if (deviceName.length === 0 || deviceName.length > MAX_DEVICE_NAME_LENGTH) {
      return { ok: false, status: 400, error: 'Device name must be between 1 and 128 characters.' };
    }
    if (typeof opts.hostId !== 'string' || opts.hostId.trim().length === 0) {
      return { ok: false, status: 400, error: 'Host ID is required for pairing verification.' };
    }
    const normFp = typeof opts.certFingerprint256 === 'string' ? normalizeFingerprint(opts.certFingerprint256) : '';
    if (normFp.length !== 64 || !HEX64_RE.test(normFp)) {
      return { ok: false, status: 400, error: 'Valid host certificate fingerprint is required for pairing.' };
    }

    const hasPinProof = opts.pinProof !== undefined;
    if (hasPinProof) {
      if (typeof opts.pinProof !== 'string' || opts.pinProof.trim().length === 0) {
        return { ok: false, status: 400, error: 'Pairing PIN proof is required.' };
      }
    } else if (typeof opts.pin !== 'string' || opts.pin.trim().length === 0) {
      return { ok: false, status: 400, error: 'Pairing PIN proof is required.' };
    }

    if (opts.requestedScope !== undefined && !isValidScope(opts.requestedScope)) {
      return { ok: false, status: 400, error: 'Invalid requested scope.' };
    }
    if (!isValidScope(opts.maxAllowedScope)) {
      return { ok: false, status: 400, error: 'Invalid maximum allowed scope.' };
    }

    const active = this._activePairing;
    if (active === null) {
      return { ok: false, status: 401, error: 'No active pairing session.' };
    }
    if (this._now() >= active.expiresAt) {
      this._endActivePairing('expired');
      return { ok: false, status: 401, error: 'Pairing PIN has expired.' };
    }

    if (opts.hostId !== active.hostId || !fingerprintsEqual(opts.certFingerprint256, active.certFingerprint256)) {
      return { ok: false, status: 401, error: 'Pairing session is no longer valid for this host certificate.' };
    }

    // Checked before the PIN and never counted as a PIN attempt: another device on the LAN
    // can neither use a PIN shown for someone else nor lock that PIN out.
    const boundRecord = active.boundRequestId === null ? undefined : this._pairRequests.get(active.boundRequestId);
    if (active.boundRequestId !== null) {
      const secret = parsePairRequestSecret(opts.requestSecret);
      const submittedDigest = digestPairRequestSecret(secret ?? '');
      const secretMatches =
        boundRecord !== undefined && timingSafeEqual(submittedDigest, boundRecord.secretDigest) && secret !== null;
      if (!secretMatches) {
        return { ok: false, status: 401, error: 'This PIN was issued for another device.' };
      }
    }

    const expectedProof = computePairingPinProof(active.pin, opts.hostId, opts.certFingerprint256);
    const submittedProof = hasPinProof
      ? opts.pinProof!.trim()
      : computePairingPinProof(opts.pin!.trim(), opts.hostId, opts.certFingerprint256);
    const proofMatches = constantTimeEqualUtf8(submittedProof, expectedProof);
    if (!proofMatches) {
      active.failedAttempts += 1;
      if (active.failedAttempts >= MAX_PAIRING_ATTEMPTS) {
        this._endActivePairing('expired');
        return {
          ok: false,
          status: 429,
          error: 'Too many invalid pairing attempts; pairing session locked.',
        };
      }
      return { ok: false, status: 401, error: 'Invalid pairing PIN.' };
    }

    const mobile = boundRecord !== undefined ? boundRecord.mobile : opts.mobile === true;
    const ceilingScope: RemoteScope =
      active.scope === 'control' && (opts.maxAllowedScope === 'control' || boundRecord?.mobile === true)
        ? 'control'
        : 'inference';
    if (opts.requestedScope === 'control' && ceilingScope !== 'control') {
      return {
        ok: false,
        status: 403,
        error: 'Requested control scope is not permitted by this host or pairing session.',
      };
    }

    const effectiveScope: RemoteScope = opts.requestedScope ?? ceilingScope;
    const id = randomUUID();

    // Consume immediately before any `await` so concurrent requests cannot reuse the PIN.
    this._activePairing = null;
    const boundRequestId = active.boundRequestId;
    if (boundRequestId !== null) this._committingRequestIds.add(boundRequestId);

    const { deviceToken, tokenDigest } = newDeviceToken();
    const record: StoredDeviceRecord = {
      id,
      name: deviceName,
      scope: effectiveScope,
      ...(mobile ? { mobile } : {}),
      tokenHash: tokenDigest.toString('hex'),
      createdAt: this._now(),
      lastSeenAt: null,
      peerHostId: parsePeerHostId(opts.deviceHostId) ?? boundRecord?.peerHostId ?? null,
    };
    // One write for both: the new pairing and the end of the older ones are on disk together, or neither is.
    const withRecord = (devices: readonly StoredDeviceRecord[]): StoredDeviceRecord[] => {
      const isReplaced = (device: StoredDeviceRecord): boolean =>
        record.peerHostId !== null && device.peerHostId === record.peerHostId;
      const replacedIds = new Set(devices.filter(isReplaced).map((device) => device.id));
      const next: StoredDeviceRecord[] = [];
      for (const device of devices) {
        if (replacedIds.has(device.id)) continue;
        if (device.on === undefined || !replacedIds.has(device.on)) next.push(device);
        else if (mobile && mayHaveApps(record)) next.push({ ...device, on: record.id });
      }
      return [...next, record];
    };
    let replacedDeviceIds: string[] = [];
    try {
      await this._persistConfig(
        (current) => ({ ...current, devices: withRecord(current.devices) }),
        () => {
          replacedDeviceIds = this._takeDevices(withRecord(this._config.devices));
          this._deviceHashMap.set(id, tokenDigest);
        },
      );
    } catch (err) {
      this._settleCommittingRequest(boundRequestId, 'expired');
      throw err;
    }
    this._settleCommittingRequest(boundRequestId, 'paired', { deviceId: id, scope: effectiveScope });

    return { ok: true, device: deviceView(record), deviceToken, replacedDeviceIds };
  }

  /** Memory takes the list that is on disk now. Gives the ids that it ended. */
  private _takeDevices(next: StoredDeviceRecord[]): string[] {
    const kept = new Set(next.map((device) => device.id));
    const ended = this._config.devices.filter((device) => !kept.has(device.id)).map((device) => device.id);
    for (const deviceId of ended) this._deviceHashMap.delete(deviceId);
    this._config.devices = next;
    return ended;
  }

  private _sessionView(active: ActivePairingInternal): PairingSessionInfo {
    const bound = active.boundRequestId === null ? undefined : this._pairRequests.get(active.boundRequestId);
    return {
      pin: active.pin,
      scope: active.scope,
      expiresAt: active.expiresAt,
      pairingCode: active.pairingCode,
      shortCode: active.shortCode,
      requestId: active.boundRequestId,
      deviceName: bound?.deviceName ?? null,
    };
  }

  private _expireActivePairing(): void {
    if (this._activePairing !== null && this._now() >= this._activePairing.expiresAt) {
      this._endActivePairing('expired');
    }
  }

  /** Clears the active session; the request it was bound to ends with `outcome`. */
  private _endActivePairing(outcome: PairRequestStatus): void {
    const active = this._activePairing;
    if (active === null) return;
    this._activePairing = null;
    this._finishBoundRequest(active.boundRequestId, outcome);
  }

  private _settleCommittingRequest(
    requestId: string | null,
    outcome: PairRequestStatus,
    paired?: { deviceId: string; scope: RemoteScope },
  ): void {
    if (requestId === null) return;
    this._committingRequestIds.delete(requestId);
    this._finishBoundRequest(requestId, outcome, paired);
  }

  private _finishBoundRequest(
    requestId: string | null,
    outcome: PairRequestStatus,
    paired?: { deviceId: string; scope: RemoteScope },
  ): void {
    if (requestId === null) return;
    const record = this._pairRequests.get(requestId);
    if (record === undefined || record.status !== 'approved') return;
    this._finishPairRequest(record, outcome);
    if (paired !== undefined) {
      record.pairedDeviceId = paired.deviceId;
      record.scope = paired.scope;
    }
  }

  // -------------------------------------------------------------------------
  // Pair Requests (a client asks, this Mac's user approves or denies)
  // -------------------------------------------------------------------------

  /** Called synchronously after any change to the pair requests or a bound session. */
  subscribePairRequests(listener: () => void): () => void {
    this._pairRequestListeners.add(listener);
    return () => {
      this._pairRequestListeners.delete(listener);
    };
  }

  createPairRequest(opts: CreatePairRequestOptions): CreatePairRequestResult {
    const secret = parsePairRequestSecret(opts.requestSecret);
    if (secret === null) {
      return {
        ok: false,
        status: 400,
        error: `Field "requestSecret" must be ${String(PAIR_REQUEST_SECRET_HEX_CHARS)} hex characters.`,
      };
    }
    const deviceName = normalizeDeviceName(opts.deviceName);
    if (deviceName === null) {
      return { ok: false, status: 400, error: 'Device name must be between 1 and 128 characters.' };
    }

    this._sweepPairRequests();
    try {
      const digest = digestPairRequestSecret(secret);
      const existing = this._findPairRequestByDigest(digest, true);
      if (existing !== null) {
        // The client sends again when it lost the answer: the same request, and no second popup.
        if (isOpenPairRequestStatus(existing.status)) return { ok: true, request: this._pairRequestView(existing) };
        return { ok: false, status: 409, error: 'This pair request already ended.' };
      }

      let openCount = 0;
      let openFromAddress = false;
      for (const record of this._pairRequests.values()) {
        if (!isOpenPairRequestStatus(record.status)) continue;
        openCount += 1;
        if (record.address === opts.address) openFromAddress = true;
      }
      if (openFromAddress) {
        return { ok: false, status: 429, error: 'This device already has a pair request open on this host.' };
      }
      if (openCount >= MAX_OPEN_PAIR_REQUESTS) {
        return { ok: false, status: 429, error: 'Too many pair requests are open on this host. Try again later.' };
      }
      const now = this._now();
      const deniedAt = this._deniedAddresses.get(opts.address);
      if (deniedAt !== undefined && now - deniedAt < PAIR_REQUEST_DENY_COOLDOWN_MS) {
        return { ok: false, status: 429, error: 'This host declined a moment ago. Try again later.' };
      }
      let fromAddress = 0;
      for (const admitted of this._admittedPairRequests) {
        if (admitted.address === opts.address) fromAddress += 1;
      }
      if (fromAddress >= MAX_PAIR_REQUESTS_PER_ADDRESS) {
        return { ok: false, status: 429, error: 'This device asked too often. Try again in a minute.' };
      }
      if (this._admittedPairRequests.length >= MAX_PAIR_REQUESTS_TOTAL) {
        return { ok: false, status: 429, error: 'Too many pair requests. Try again in a minute.' };
      }
      this._admittedPairRequests.push({ address: opts.address, at: now });

      const record: PairRequestRecord = {
        id: randomUUID(),
        secretDigest: digest,
        deviceName,
        peerHostId: parsePeerHostId(opts.deviceHostId),
        address: opts.address,
        createdAt: now,
        expiresAt: now + this._pairRequestTtlMs,
        status: 'pending',
        ...(opts.requestedScope !== undefined ? { requestedScope: opts.requestedScope } : {}),
        mobile: opts.mobile === true,
        endedAt: null,
        clientRead: false,
      };
      this._pairRequests.set(record.id, record);
      this._pairRequestsChanged = true;
      this._trimPairRequests();
      return { ok: true, request: this._pairRequestView(record) };
    } finally {
      this._flushPairRequestChanges();
    }
  }

  /** The request this secret made, unless its final status was already read once. */
  findPairRequest(requestSecret: unknown): PairRequestClientView | null {
    const secret = parsePairRequestSecret(requestSecret);
    this._sweepPairRequests();
    try {
      if (secret === null) return null;
      const record = this._findPairRequestByDigest(digestPairRequestSecret(secret), false);
      return record === null ? null : this._pairRequestClientView(record);
    } finally {
      this._flushPairRequestChanges();
    }
  }

  getPairRequestClientView(id: string): PairRequestClientView | null {
    this._sweepPairRequests();
    try {
      const record = this._pairRequests.get(id);
      return record === undefined || record.clientRead ? null : this._pairRequestClientView(record);
    } finally {
      this._flushPairRequestChanges();
    }
  }

  /** After the client read a final status once, its secret no longer finds the record. */
  acknowledgePairRequest(id: string): void {
    const record = this._pairRequests.get(id);
    if (record !== undefined && !isOpenPairRequestStatus(record.status)) {
      record.clientRead = true;
    }
  }

  /** Milliseconds until this request changes by time alone (expiry), or null when nothing is due. */
  msUntilPairRequestDeadline(id: string): number | null {
    const record = this._pairRequests.get(id);
    if (record === undefined || !isOpenPairRequestStatus(record.status)) return null;
    return Math.max(0, record.expiresAt - this._now());
  }

  /** The client withdrew its request; an approved request's PIN ends with it. */
  cancelPairRequest(requestSecret: unknown): PairRequestClientView | null {
    const secret = parsePairRequestSecret(requestSecret);
    this._sweepPairRequests();
    try {
      if (secret === null) return null;
      const record = this._findPairRequestByDigest(digestPairRequestSecret(secret), false);
      if (record === null) return null;
      if (record.status === 'approved') {
        if (this._activePairing?.boundRequestId === record.id) this._endActivePairing('cancelled');
      } else if (record.status === 'pending') {
        this._finishPairRequest(record, 'cancelled');
      }
      return this._pairRequestClientView(record);
    } finally {
      this._flushPairRequestChanges();
    }
  }

  approvePairRequest(id: string, opts: StartPairingOptions): ApprovePairRequestResult {
    this._sweepPairRequests();
    try {
      const record = this._pairRequests.get(id);
      if (record === undefined) {
        return { ok: false, status: 404, error: 'Pair request not found.' };
      }
      if (record.status !== 'pending') {
        return { ok: false, status: 409, error: 'This pair request is no longer waiting for an answer.' };
      }
      if (record.requestedScope === 'control' && opts.scope !== 'control') {
        return { ok: false, status: 409, error: 'This device pairs with Full control only.' };
      }
      return { ok: true, session: this._startPairing(opts, record) };
    } finally {
      this._flushPairRequestChanges();
    }
  }

  denyPairRequest(id: string): DenyPairRequestResult {
    this._sweepPairRequests();
    try {
      const record = this._pairRequests.get(id);
      if (record === undefined) {
        return { ok: false, status: 404, error: 'Pair request not found.' };
      }
      if (record.status === 'pending') {
        this._finishPairRequest(record, 'denied');
      } else if (record.status === 'approved' && this._activePairing?.boundRequestId === record.id) {
        this._endActivePairing('denied');
      } else {
        return { ok: false, status: 409, error: 'This pair request already ended.' };
      }
      this._deniedAddresses.set(record.address, this._now());
      return { ok: true };
    } finally {
      this._flushPairRequestChanges();
    }
  }

  /** Sharing went down to Engine only: no computer can get Full control now, and a phone still can. */
  endComputerControlPairing(): void {
    const active = this._activePairing;
    const bound = active === null ? undefined : this._pairRequests.get(active.boundRequestId ?? '');
    if (active?.scope === 'control' && bound?.mobile !== true) this._endActivePairing('denied');
    for (const record of this._pairRequests.values()) {
      if (record.status === 'pending' && record.requestedScope === 'control' && !record.mobile) {
        this._finishPairRequest(record, 'denied');
      }
    }
    this._flushPairRequestChanges();
  }

  isMobilePairRequest(id: string): boolean {
    return this._pairRequests.get(id)?.mobile === true;
  }

  listPairRequests(): IncomingPairRequest[] {
    this._sweepPairRequests();
    try {
      return Array.from(this._pairRequests.values(), (record) => this._pairRequestView(record));
    } finally {
      this._flushPairRequestChanges();
    }
  }

  sweepPairRequests(): void {
    this._sweepPairRequests();
    this._flushPairRequestChanges();
  }

  /** The next time a request or the bound session changes by time alone (store clock), or null. */
  nextPairRequestDeadline(): number | null {
    this._sweepPairRequests();
    this._flushPairRequestChanges();
    const deadlines: number[] = [];
    if (this._activePairing !== null && this._activePairing.boundRequestId !== null) {
      deadlines.push(this._activePairing.expiresAt);
    }
    for (const record of this._pairRequests.values()) {
      if (record.status === 'pending') deadlines.push(record.expiresAt);
      if (record.endedAt !== null) deadlines.push(record.endedAt + PAIR_REQUEST_RETENTION_MS);
    }
    return deadlines.length === 0 ? null : Math.min(...deadlines);
  }

  /** Sharing stopped: every request and its bound session go. */
  clearPairRequests(): void {
    const active = this._activePairing;
    if (active !== null && active.boundRequestId !== null) {
      this._activePairing = null;
    }
    if (this._pairRequests.size > 0) {
      this._pairRequests.clear();
      this._pairRequestsChanged = true;
    }
    this._deniedAddresses.clear();
    this._flushPairRequestChanges();
  }

  private _finishPairRequest(record: PairRequestRecord, status: PairRequestStatus): void {
    record.status = status;
    record.endedAt = this._now();
    this._pairRequestsChanged = true;
  }

  /** Scans every record so the time taken does not depend on which one matches. */
  private _findPairRequestByDigest(digest: Buffer, includeRead: boolean): PairRequestRecord | null {
    let matched: PairRequestRecord | null = null;
    for (const record of this._pairRequests.values()) {
      if (timingSafeEqual(digest, record.secretDigest) && (includeRead || !record.clientRead)) {
        matched = record;
      }
    }
    return matched;
  }

  private _sweepPairRequests(): void {
    const now = this._now();
    this._expireActivePairing();
    const boundId = this._activePairing?.boundRequestId ?? null;
    for (const [id, record] of this._pairRequests) {
      if (record.status === 'pending' && now >= record.expiresAt) {
        this._finishPairRequest(record, 'expired');
      } else if (record.status === 'approved' && record.id !== boundId && !this._committingRequestIds.has(record.id)) {
        this._finishPairRequest(record, 'expired');
      } else if (record.endedAt !== null && now - record.endedAt >= PAIR_REQUEST_RETENTION_MS) {
        this._pairRequests.delete(id);
        this._pairRequestsChanged = true;
      }
    }
    for (const [address, deniedAt] of this._deniedAddresses) {
      if (now - deniedAt >= PAIR_REQUEST_DENY_COOLDOWN_MS) {
        this._deniedAddresses.delete(address);
      }
    }
    while (this._admittedPairRequests.length > 0 && now - this._admittedPairRequests[0]!.at >= PAIR_REQUEST_WINDOW_MS) {
      this._admittedPairRequests.shift();
    }
  }

  private _trimPairRequests(): void {
    while (this._pairRequests.size > MAX_RETAINED_PAIR_REQUESTS) {
      let oldest: PairRequestRecord | null = null;
      for (const record of this._pairRequests.values()) {
        if (record.endedAt !== null && (oldest === null || record.endedAt < oldest.endedAt!)) {
          oldest = record;
        }
      }
      if (oldest === null) return;
      this._pairRequests.delete(oldest.id);
      this._pairRequestsChanged = true;
    }
  }

  private _flushPairRequestChanges(): void {
    if (this._notifyingPairRequests) return;
    this._notifyingPairRequests = true;
    try {
      while (this._pairRequestsChanged) {
        this._pairRequestsChanged = false;
        for (const listener of Array.from(this._pairRequestListeners)) {
          try {
            listener();
          } catch {
            // A listener fault must not stop delivery to the others.
          }
        }
      }
    } finally {
      this._notifyingPairRequests = false;
    }
  }

  private _pairRequestView(record: PairRequestRecord): IncomingPairRequest {
    return {
      id: record.id,
      deviceName: record.deviceName,
      address: record.address,
      createdAt: record.createdAt,
      expiresAt: record.expiresAt,
      status: record.status,
      ...(record.requestedScope !== undefined ? { requestedScope: record.requestedScope } : {}),
      ...(record.mobile ? { mobile: true } : {}),
      ...(record.scope !== undefined ? { scope: record.scope } : {}),
      ...(record.pairedDeviceId !== undefined ? { pairedDeviceId: record.pairedDeviceId } : {}),
    };
  }

  private _pairRequestClientView(record: PairRequestRecord): PairRequestClientView {
    return {
      id: record.id,
      status: record.status,
      pinExpiresAt: record.status === 'approved' ? record.expiresAt : null,
    };
  }

  // -------------------------------------------------------------------------
  // Device Authentication & Management
  // -------------------------------------------------------------------------

  authenticateDevice(token: string): AuthenticatedDevice | null {
    if (typeof token !== 'string' || token.length === 0 || token.length > MAX_TOKEN_LENGTH) {
      return null;
    }

    const incomingDigest = createHash('sha256').update(token, 'utf8').digest();
    let matched: StoredDeviceRecord | null = null;

    // Scan all stored devices without short-circuiting to avoid leaking device position via timing.
    for (const device of this._config.devices) {
      const storedDigest = this._deviceHashMap.get(device.id);
      if (storedDigest === undefined || storedDigest.length !== incomingDigest.length) {
        continue;
      }
      if (timingSafeEqual(incomingDigest, storedDigest)) {
        matched = device;
      }
    }

    if (matched === null) return null;

    matched.lastSeenAt = this._now();
    this._scheduleLastSeenPersist();

    return {
      id: matched.id,
      name: matched.name,
      scope: matched.scope,
      mobile: matched.mobile === true,
      ...(matched.app !== undefined ? { app: matched.app } : {}),
    };
  }

  /** Changes only the name and the host id label of an authenticated device; true when either changed. */
  updateDeviceLabels(deviceId: string, labels: DeviceLabelsUpdate): boolean {
    const device = this._config.devices.find((candidate) => candidate.id === deviceId);
    if (device === undefined) return false;
    const name = normalizeDeviceName(labels.name);
    const peerHostId = parsePeerHostId(labels.peerHostId);
    let changed = false;
    if (name !== null && name !== device.name) {
      device.name = name;
      changed = true;
    }
    if (peerHostId !== null && peerHostId !== device.peerHostId) {
      device.peerHostId = peerHostId;
      changed = true;
    }
    if (changed) this._scheduleLastSeenPersist();
    return changed;
  }

  listDevices(connectedIds?: ReadonlySet<string>): PairedClientDevice[] {
    const devices: PairedClientDevice[] = this._config.devices.map((device) => ({
      ...deviceView(device),
      ...(this._openPush(device)?.needsPerson === true ? { push: true as const } : {}),
      connected: connectedIds !== undefined ? connectedIds.has(device.id) : false,
    }));
    for (const device of this._pendingRevocations.values()) devices.push(deviceView(device));
    return devices;
  }

  /**
   * A key for an app on this phone, for the models only. Nobody at the computer approves it, so it takes the place of an
   * older key of the same app only, and never of a device that the owner approved.
   */
  async grantApp(phoneId: string, app: PairedApp, appHostId: string): Promise<GrantAppResult> {
    const gone: GrantAppResult = { ok: false, status: 401, error: 'Valid paired device token is required.' };
    const phone = this._config.devices.find((device) => device.id === phoneId);
    if (phone === undefined || !mayHaveApps(phone)) return gone;
    if (phone.peerHostId === appHostId) {
      return { ok: false, status: 400, error: 'Field "deviceHostId" must be the id of the app, not of this device.' };
    }

    const { deviceToken, tokenDigest } = newDeviceToken();
    const record: StoredDeviceRecord = {
      id: randomUUID(),
      name: phone.name,
      scope: 'inference',
      mobile: true,
      tokenHash: tokenDigest.toString('hex'),
      createdAt: this._now(),
      lastSeenAt: null,
      peerHostId: appHostId,
      app,
      on: phoneId,
    };
    const isReplaced = (device: StoredDeviceRecord): boolean =>
      (device.app === app && device.on === phoneId) ||
      (device.peerHostId === appHostId && device.mobile === true && device.scope === 'inference');
    // The phone can be revoked, or paired again, while this waits for its write and while it is written.
    const withRecord = (devices: StoredDeviceRecord[]): StoredDeviceRecord[] =>
      devices.some((device) => device.id === phoneId)
        ? [...devices.filter((device) => !isReplaced(device)), record]
        : devices;
    let replacedDeviceIds: string[] = [];
    let granted = false;
    await this._persistConfig(
      (current) => ({ ...current, devices: withRecord(current.devices) }),
      () => {
        replacedDeviceIds = this._takeDevices(withRecord(this._config.devices));
        granted = this._config.devices.includes(record);
        if (granted) this._deviceHashMap.set(record.id, tokenDigest);
      },
    );
    return granted ? { ok: true, device: deviceView(record), deviceToken, replacedDeviceIds } : gone;
  }

  /** What {@link revokeDevice} ends: this record and, for a phone, the apps on it. Ask before the revoke. */
  idsEndedWith(deviceId: string): string[] {
    return [deviceId, ...this._config.devices.filter((device) => device.on === deviceId).map((device) => device.id)];
  }

  async revokeDevice(deviceId: string): Promise<boolean> {
    const known = this._config.devices.some((device) => device.id === deviceId);
    if (!known && !this._pendingRevocations.has(deviceId)) return false;
    const ended = new Set(this.idsEndedWith(deviceId));
    this._config.devices = this._config.devices.filter((device) => {
      if (!ended.has(device.id)) return true;
      this._deviceHashMap.delete(device.id);
      this._pendingRevocations.set(device.id, device);
      return false;
    });

    await this._persistConfig();
    this._pendingRevocations.delete(deviceId);
    return true;
  }

  // -------------------------------------------------------------------------
  // Push Registrations
  // -------------------------------------------------------------------------

  /** The phones that a push can reach. One whose entry is broken, or cannot be opened now, is not registered. */
  listDevicePushes(): DevicePush[] {
    const pushes: DevicePush[] = [];
    for (const device of this._config.devices) {
      const registration = this._openPush(device);
      if (registration !== null) pushes.push({ deviceId: device.id, ...registration });
    }
    return pushes;
  }

  hasDevicePush(deviceId: string): boolean {
    const device = this._config.devices.find((candidate) => candidate.id === deviceId);
    return device !== undefined && this._openPush(device) !== null;
  }

  /** Keeps a phone's registration in place of the one it had; false when the device is gone. */
  async setDevicePush(deviceId: string, registration: PushRegistration): Promise<boolean> {
    if (!this.hasOsKeychain()) throw new Error('A push registration cannot be sealed on this computer.');
    if (!this._config.devices.some((device) => device.id === deviceId)) return false;
    const push = this._sealSecret(JSON.stringify({ v: 1, ...registration }));
    let kept = false;
    await this._persistConfig(
      (current) => ({
        ...current,
        devices: current.devices.map((device) => (device.id === deviceId ? { ...device, push } : device)),
      }),
      () => {
        const device = this._config.devices.find((candidate) => candidate.id === deviceId);
        if (device === undefined) return;
        device.push = push;
        kept = true;
      },
    );
    return kept;
  }

  /**
   * Ends a phone's registration; with `address`, only while it still has that one. True when there was one to end. It is
   * looked up as the write runs, so it also ends a registration whose own write is on its way.
   */
  async clearDevicePush(deviceId: string, address?: string): Promise<boolean> {
    if (!this._config.devices.some((device) => device.id === deviceId)) return false;
    const ends = (device: StoredDeviceRecord): boolean =>
      device.id === deviceId &&
      device.push !== undefined &&
      (address === undefined || this._openPush(device)?.address === address);
    let ended = false;
    await this._persistConfig(
      (current) => ({
        ...current,
        devices: current.devices.map((device) => {
          if (!ends(device)) return device;
          const { push: _dropped, ...rest } = device;
          return rest;
        }),
      }),
      () => {
        const device = this._config.devices.find(ends);
        if (device === undefined) return;
        delete device.push;
        ended = true;
      },
    );
    return ended;
  }

  private _openPush(device: StoredDeviceRecord): PushRegistration | null {
    const { push } = device;
    if (push === undefined) return null;
    const opened = this._openedPushes.get(push);
    if (opened !== undefined) return opened;
    const text = this._openSecret(push);
    if (text === null) return null;
    let registration: PushRegistration | null;
    try {
      registration = parsePushRegistration(JSON.parse(text));
    } catch {
      return null;
    }
    if (registration !== null) this._openedPushes.set(push, registration);
    return registration;
  }

  // -------------------------------------------------------------------------
  // Saved Remote Hosts & Secrets
  // -------------------------------------------------------------------------

  listSavedHosts(): SavedRemoteHost[] {
    return this._config.savedHosts.map(cloneSavedHost);
  }

  getSavedHost(hostId: string): SavedRemoteHost | undefined {
    const found = this._config.savedHosts.find((host) => host.hostId === hostId);
    return found !== undefined ? cloneSavedHost(found) : undefined;
  }

  async upsertSavedHost(host: SavedRemoteHost, token?: string): Promise<void> {
    const normalized = cloneSavedHost({
      ...host,
      addresses: sanitizeAddresses(host.addresses),
    });
    const idx = this._config.savedHosts.findIndex((existing) => existing.hostId === normalized.hostId);
    if (idx === -1) {
      this._config.savedHosts.push(normalized);
    } else {
      this._config.savedHosts[idx] = normalized;
    }

    let secretsChanged = false;
    if (token !== undefined) {
      if (token.length === 0) {
        if (normalized.hostId in this._secrets.tokens) {
          delete this._secrets.tokens[normalized.hostId];
          secretsChanged = true;
        }
      } else if (this._secretBox.isAvailable()) {
        const encrypted = this._secretBox.encrypt(token);
        this._secrets.tokens[normalized.hostId] = {
          encrypted: true,
          data: encrypted.toString('base64'),
        };
        secretsChanged = true;
      } else {
        this._secrets.tokens[normalized.hostId] = {
          encrypted: false,
          data: token,
        };
        secretsChanged = true;
      }
    }

    await this._persistConfig();
    if (secretsChanged) {
      await this._persistSecrets();
    }
  }

  /**
   * Sets or clears where a saved host's token lives in 1Password; false when no saved host has that id. Only the
   * reference is written: the token itself is never stored. Memory takes the link only once `config.json` has it, so a
   * failed write leaves no link a connect would read and a later write would save.
   */
  async setSavedHostTokenLink(hostId: string, link: RemoteTokenLink | null): Promise<boolean> {
    if (!this._config.savedHosts.some((entry) => entry.hostId === hostId)) return false;
    const withLink = (current: PersistedRemoteConfig): PersistedRemoteConfig => ({
      ...current,
      savedHosts: current.savedHosts.map((entry) =>
        entry.hostId === hostId ? { ...entry, tokenLink: cloneTokenLink(link) } : entry,
      ),
    });
    await this._persistConfig(withLink, () => {
      const host = this._config.savedHosts.find((entry) => entry.hostId === hostId);
      if (host !== undefined) host.tokenLink = cloneTokenLink(link);
    });
    return true;
  }

  getHostToken(hostId: string): string | null {
    return this._openSecret(this._secrets.tokens[hostId]);
  }

  private _openSecret(entry: StoredSecretEntry | undefined): string | null {
    if (entry === undefined) return null;
    if (!entry.encrypted) {
      return entry.data;
    }
    if (!this._secretBox.isAvailable()) {
      return null;
    }
    try {
      return this._secretBox.decrypt(Buffer.from(entry.data, 'base64'));
    } catch {
      return null;
    }
  }

  private _sealSecret(plaintext: string): StoredSecretEntry {
    if (this._secretBox.isAvailable()) {
      return { encrypted: true, data: this._secretBox.encrypt(plaintext).toString('base64') };
    }
    return { encrypted: false, data: plaintext };
  }

  /** A host's sealed relay key with the URL it was saved for, or null when there is none or it cannot be read. */
  private _openRelayKey(hostId: string): RelayEndpoint | null {
    const text = this._openSecret(this._secrets.relayKeys?.[hostId]);
    if (text === null) return null;
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch {
      return null;
    }
    if (!isRecord(parsed) || typeof parsed.url !== 'string' || !isRelayKey(parsed.accessKey)) return null;
    return { url: parsed.url, accessKey: parsed.accessKey };
  }

  /** A saved host's relay with its access key, or null when it has none (or the key is gone). */
  getHostRelay(hostId: string): RelayEndpoint | null {
    const host = this._config.savedHosts.find((entry) => entry.hostId === hostId);
    if (host?.relay === undefined) return null;
    // The sealed record holds the URL with its key: it is the relay to dial, also while config.json still shows the old URL.
    return this._openRelayKey(hostId);
  }

  /**
   * Sets or drops a saved host's relay. A host known only by its relay is kept as it is when the relay goes, so it
   * still shows; it cannot be reached until it has a relay or an address again. True when anything changed.
   *
   * Changes run one at a time, in the order sent. A set writes the key (sealed with its URL) first and a drop the URL
   * first, and each is read back only once its file is written: the same relay sent again after a failed write writes
   * what that write left out.
   *
   * `current` is asked as the change starts, and again before and after each of its file writes; once it says no, the
   * change stops there, leaves memory as it is and reports false. Bytes it wrote that memory never took stay on disk
   * until that file is next written from memory, so whatever makes `current` say no must write both files after it
   * (a pairing and a removal do). A set stopped after its key is taken leaves that key beside the URL the host had;
   * with none, the host reads as having no relay. The host's next set replaces the key and its next drop or removal
   * deletes it.
   */
  setHostRelay(hostId: string, relay: RelayEndpoint | null, current?: () => boolean): Promise<boolean> {
    const run = (): Promise<boolean> => this._applyHostRelay(hostId, relay, current ?? (() => true));
    const next = this._relayChain.then(run, run);
    this._relayChain = next.catch(() => {});
    return next;
  }

  private async _applyHostRelay(hostId: string, relay: RelayEndpoint | null, current: () => boolean): Promise<boolean> {
    if (!current()) return false;
    const host = this._config.savedHosts.find((entry) => entry.hostId === hostId);
    if (host === undefined) return false;
    const url = relay === null ? null : parseStoredRelayUrl(relay.url);
    if (relay !== null && (url === null || !isRelayKey(relay.accessKey))) return false;
    const saved = this._openRelayKey(hostId);
    const keyStale =
      relay === null
        ? this._secrets.relayKeys?.[hostId] !== undefined
        : saved === null || saved.url !== url || saved.accessKey !== relay.accessKey;
    const urlStale = (host.relay?.url ?? null) !== url;
    if (!keyStale && !urlStale) return false;

    const sealed = relay === null ? null : this._sealSecret(JSON.stringify({ url, accessKey: relay.accessKey }));
    const withKey = (current: PersistedRemoteSecrets): PersistedRemoteSecrets => {
      if (sealed !== null && !this._config.savedHosts.some((entry) => entry.hostId === hostId)) return current;
      const relayKeys = { ...current.relayKeys };
      if (sealed === null) delete relayKeys[hostId];
      else relayKeys[hostId] = sealed;
      return { ...current, relayKeys };
    };
    const withUrl = (current: PersistedRemoteConfig): PersistedRemoteConfig => ({
      ...current,
      savedHosts: current.savedHosts.map((entry) => {
        if (entry.hostId !== hostId) return entry;
        const { relay: _dropped, ...rest } = entry;
        return url === null ? rest : { ...rest, relay: { url } };
      }),
    });
    const writeKey = async (): Promise<boolean> => {
      let applies = false;
      await this._persistSecrets(
        (file) => {
          applies = current();
          return applies ? withKey(file) : file;
        },
        () => {
          applies = applies && current();
          if (applies) this._secrets = withKey(this._secrets);
        },
      );
      return applies;
    };
    const writeUrl = async (): Promise<boolean> => {
      let applies = false;
      await this._persistConfig(
        (file) => {
          applies = current();
          return applies ? withUrl(file) : file;
        },
        () => {
          applies = applies && current();
          const live = this._config.savedHosts.find((entry) => entry.hostId === hostId);
          if (!applies || live === undefined) return;
          if (url === null) delete live.relay;
          else live.relay = { url };
        },
      );
      return applies;
    };
    const [first, second] =
      relay === null
        ? [urlStale ? writeUrl : null, keyStale ? writeKey : null]
        : [keyStale ? writeKey : null, urlStale ? writeUrl : null];
    if (first !== null && !(await first())) return false;
    if (second !== null && (!current() || !(await second()))) return false;
    return true;
  }

  getCloudflareConfig(): CloudflareRelayConfig | null {
    const config = this._config.cloudflare;
    return config === undefined ? null : { ...config };
  }

  getCloudflareSecrets(): CloudflareSecrets | null {
    const text = this._openSecret(this._secrets.cloudflare);
    return text === null ? null : parseCloudflareSecrets(text);
  }

  /** Moves on each Cloudflare config or secrets file a save or forget writes. */
  getCloudflareRevision(): number {
    return this._cloudflareRevision;
  }

  /** Cloudflare sign-ins, relay keys and push registrations are kept only where the OS keychain holds the key. */
  hasOsKeychain(): boolean {
    return this._secretBox.isAvailable() && this._secretBox.isOsBacked();
  }

  /**
   * Saves this Mac's relay and its secrets; null for both forgets them. A save writes the secrets first and a forget the
   * config first, and each is read back only once its file is written: a failed write never leaves a relay config
   * beside secrets it was not saved with. A failure rejects with a {@link CloudflareWriteError}.
   */
  async setCloudflare(config: CloudflareRelayConfig | null, secrets: CloudflareSecrets | null): Promise<void> {
    const written = { secrets: false, config: false };
    try {
      if (secrets !== null && !this.hasOsKeychain()) throw new Error(CLOUDFLARE_KEYCHAIN_TEXT);
      const sealed = secrets === null ? null : this._sealSecret(JSON.stringify(secrets));
      const withSecrets = (current: PersistedRemoteSecrets): PersistedRemoteSecrets => {
        if (sealed !== null) return { ...current, cloudflare: sealed };
        const { cloudflare: _dropped, ...rest } = current;
        return rest;
      };
      const withConfig = (current: PersistedRemoteConfig): PersistedRemoteConfig => {
        const { cloudflare: _dropped, ...rest } = current;
        return config === null ? rest : { ...rest, cloudflare: { ...config } };
      };
      const writeSecrets = (): Promise<void> =>
        this._persistSecrets(withSecrets, () => {
          this._secrets = withSecrets(this._secrets);
          this._cloudflareRevision += 1;
          written.secrets = true;
        });
      const writeConfig = (): Promise<void> =>
        this._persistConfig(withConfig, () => {
          if (config === null) delete this._config.cloudflare;
          else this._config.cloudflare = { ...config };
          this._cloudflareRevision += 1;
          written.config = true;
        });
      if (config === null) {
        await writeConfig();
        await writeSecrets();
      } else {
        await writeSecrets();
        await writeConfig();
      }
    } catch (err) {
      throw new CloudflareWriteError(err, { ...written });
    }
  }

  /**
   * Forgets this Mac's relay and keeps its sealed secrets, which the keychain cannot read now: once it can, their
   * sign-in reads as left behind and is ended. A failure rejects with a {@link CloudflareWriteError}.
   */
  async forgetCloudflareRelay(): Promise<void> {
    try {
      await this._persistConfig(
        (current) => {
          const { cloudflare: _dropped, ...rest } = current;
          return rest;
        },
        () => {
          delete this._config.cloudflare;
          this._cloudflareRevision += 1;
        },
      );
    } catch (err) {
      throw new CloudflareWriteError(err, { secrets: false, config: false });
    }
  }

  async removeSavedHost(hostId: string): Promise<boolean> {
    const idx = this._config.savedHosts.findIndex((host) => host.hostId === hostId);
    const hadHost = idx !== -1;
    if (hadHost) {
      this._config.savedHosts.splice(idx, 1);
    }

    let prefChanged = false;
    if (this._config.activePreference.hostId === hostId) {
      this._config.activePreference = { mode: 'local', hostId: null };
      prefChanged = true;
    }

    let hadSecret = hostId in this._secrets.tokens;
    if (hadSecret) {
      delete this._secrets.tokens[hostId];
    }
    if (this._secrets.relayKeys !== undefined && hostId in this._secrets.relayKeys) {
      delete this._secrets.relayKeys[hostId];
      hadSecret = true;
    }

    if (!hadHost && !hadSecret && !prefChanged) {
      return false;
    }

    if (hadHost || prefChanged) {
      await this._persistConfig();
    }
    if (hadSecret) {
      await this._persistSecrets();
    }
    return true;
  }

  async updateHostAddresses(hostId: string, addresses: string[], port?: number): Promise<boolean> {
    const host = this._config.savedHosts.find((entry) => entry.hostId === hostId);
    if (host === undefined) return false;

    const sanitized = sanitizeAddresses(addresses);
    if (sanitized.length === 0) return false;
    if (port !== undefined && !isValidPort(port, false)) {
      throw new RangeError(`Invalid remote host port: ${String(port)}`);
    }
    // A host paired through its relay has no port until it is seen with one.
    if (host.port === 0 && port === undefined) return false;

    const addressesChanged =
      sanitized.length !== host.addresses.length || sanitized.some((addr, i) => host.addresses[i] !== addr);
    const nextPort = port ?? host.port;
    const portChanged = nextPort !== host.port;
    const shouldReplaceHost =
      !sanitized.includes(host.host) &&
      (host.host.length === 0 || isIP(host.host) !== 0 || host.addresses.includes(host.host));
    const nextHost = shouldReplaceHost ? sanitized[0]! : host.host;
    const hostChanged = nextHost !== host.host;

    if (!addressesChanged && !portChanged && !hostChanged) {
      return false;
    }

    host.addresses = sanitized;
    host.port = nextPort;
    host.host = nextHost;

    await this._persistConfig();
    return true;
  }

  /** Takes the Name a saved host reports, with the pairing name rules; true when it changed. */
  async renameSavedHost(hostId: string, name: string): Promise<boolean> {
    const host = this._config.savedHosts.find((entry) => entry.hostId === hostId);
    const nextName = normalizeDeviceName(name);
    if (host === undefined || nextName === null || nextName === host.name) return false;

    host.name = nextName;
    await this._persistConfig();
    return true;
  }

  /** True when the saved host's kind changed. */
  async setHostDeviceKind(hostId: string, kind: DeviceKind): Promise<boolean> {
    const host = this._config.savedHosts.find((entry) => entry.hostId === hostId);
    if (host === undefined || host.deviceKind === kind) return false;

    host.deviceKind = kind;
    await this._persistConfig();
    return true;
  }

  // -------------------------------------------------------------------------
  // Host Config & Active Preference
  // -------------------------------------------------------------------------

  getHostConfig(): HostRemoteConfig {
    return { ...this._config.host };
  }

  async updateHostConfig(patch: UpdateHostConfigRequest): Promise<HostRemoteConfig> {
    const nextHost: HostRemoteConfig = { ...this._config.host };

    if (patch.mode !== undefined) {
      if (!isValidHostMode(patch.mode)) {
        throw new RangeError(`Invalid host sharing mode: ${String(patch.mode)}`);
      }
      nextHost.mode = patch.mode;
    }
    if (patch.port !== undefined) {
      if (!isValidPort(patch.port, true)) {
        throw new RangeError(`Invalid remote host port: ${String(patch.port)}`);
      }
      nextHost.port = patch.port;
    }
    if (patch.hostName !== undefined) {
      const trimmed = patch.hostName.trim();
      if (trimmed.length === 0) {
        throw new RangeError('Host name cannot be empty');
      }
      nextHost.hostName = trimmed.slice(0, MAX_HOST_NAME_LENGTH);
    }
    if (patch.advertiseMdns !== undefined) {
      if (typeof patch.advertiseMdns !== 'boolean') {
        throw new RangeError('advertiseMdns must be a boolean');
      }
      nextHost.advertiseMdns = patch.advertiseMdns;
    }

    // Build candidate config without mutating `this._config.host` until the atomic
    // file rename commits, so an uncommitted or failing privilege upgrade (e.g.
    // `inference -> control`) is never exposed to live gateway checks.
    await this._persistConfig(
      (current) => ({ ...current, host: nextHost }),
      () => {
        this._config.host = nextHost;
      },
    );
    return { ...nextHost };
  }

  getActivePreference(): ActiveRemotePreference {
    return { ...this._config.activePreference };
  }

  async setActivePreference(pref: ActiveRemotePreference): Promise<ActiveRemotePreference> {
    if (!isValidActiveMode(pref.mode)) {
      throw new RangeError(`Invalid active connection mode: ${String(pref.mode)}`);
    }
    const hostId = pref.mode === 'local' ? null : pref.hostId;
    if (hostId !== null && (typeof hostId !== 'string' || hostId.length === 0)) {
      throw new RangeError('hostId must be a non-empty string or null');
    }

    this._config.activePreference = { mode: pref.mode, hostId };
    await this._persistConfig();
    return { ...this._config.activePreference };
  }
}

export async function openRemoteStore(opts: RemoteStoreOptions): Promise<RemoteStore> {
  return RemoteStore.open(opts);
}
