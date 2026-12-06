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
  HostSharingMode,
  PairedClientDevice,
  PairingSessionInfo,
  RemoteScope,
  SavedRemoteHost,
  UpdateHostConfigRequest,
} from '@mlx-node/dashboard';

import { computePairingPinProof, fingerprintsEqual, normalizeFingerprint } from './pq-tls.js';

export const DEFAULT_REMOTE_PORT = 8443;
export const PAIRING_TTL_MS = 120_000;
export const MAX_PAIRING_ATTEMPTS = 5;
export const PAIRING_CODE_PREFIX = 'portato-pair-v1:';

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

// ---------------------------------------------------------------------------
// SecretBox Abstraction
// ---------------------------------------------------------------------------

export interface SecretBox {
  isAvailable(): boolean;
  encrypt(plaintext: string): Buffer;
  decrypt(ciphertext: Buffer): string;
}

/** Structural slice of Electron's `safeStorage` module so this file never imports `electron`. */
export interface SafeStorageLike {
  isEncryptionAvailable(): boolean;
  encryptString(plainText: string): Buffer;
  decryptString(encrypted: Buffer): string;
}

/** Fallback SecretBox for headless or non-Electron test environments (stores unencrypted in 0o600 files). */
export function createPlainSecretBox(): SecretBox {
  return {
    isAvailable(): boolean {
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
export function createSafeStorageSecretBox(safeStorage: SafeStorageLike): SecretBox {
  return {
    isAvailable(): boolean {
      try {
        return safeStorage.isEncryptionAvailable();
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
  tokenHash: string;
  createdAt: number;
  lastSeenAt: number | null;
}

export interface AuthenticatedDevice {
  id: string;
  name: string;
  scope: RemoteScope;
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
}

export interface StartPairingOptions {
  scope: RemoteScope;
  hostId: string;
  hostName: string;
  addresses: string[];
  port: number;
  certFingerprint256: string;
  shortCode: string;
}

export interface ConsumePairingPinOptions {
  pinProof?: string;
  pin?: string;
  hostId: string;
  certFingerprint256: string;
  deviceName: string;
  requestedScope?: RemoteScope;
  maxAllowedScope: RemoteScope;
}

export type ConsumePairingResult =
  | { ok: true; device: PairedClientDevice; deviceToken: string }
  | { ok: false; status: 400 | 401 | 403 | 429; error: string };

export type PrivateFileWriter = (filePath: string, content: string) => Promise<void>;

export interface RemoteStoreOptions {
  dir: string;
  secretBox?: SecretBox;
  now?: () => number;
  pairingTtlMs?: number;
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
}

interface StoredSecretEntry {
  encrypted: boolean;
  data: string;
}

interface PersistedRemoteSecrets {
  version: 1;
  tokens: Record<string, StoredSecretEntry>;
}

interface ActivePairingInternal extends PairingSessionInfo {
  hostId: string;
  certFingerprint256: string;
  failedAttempts: number;
}

// ---------------------------------------------------------------------------
// Helpers & Validation
// ---------------------------------------------------------------------------

export function defaultHostName(): string {
  const cleaned = hostname()
    .trim()
    .replace(/\.local\.?$/i, '')
    .trim();
  return cleaned.length > 0 ? cleaned.slice(0, MAX_HOST_NAME_LENGTH) : 'Portato Mac';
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
  };
  if (host.baseUrl !== undefined) copy.baseUrl = host.baseUrl;
  if (host.certFingerprint256 !== undefined) copy.certFingerprint256 = host.certFingerprint256;
  if (host.identityPubKeyPem !== undefined) copy.identityPubKeyPem = host.identityPubKeyPem;
  if (host.shortCode !== undefined) copy.shortCode = host.shortCode;
  return copy;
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

function parseDeviceRecord(raw: unknown): StoredDeviceRecord | null {
  if (!isRecord(raw)) return null;
  if (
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
    tokenHash: raw.tokenHash.toLowerCase(),
    createdAt: raw.createdAt,
    lastSeenAt: raw.lastSeenAt,
  };
}

function parseSavedHostRecord(raw: unknown): SavedRemoteHost | null {
  if (!isRecord(raw)) return null;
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
  };
  if (raw.baseUrl !== undefined) host.baseUrl = raw.baseUrl;
  if (raw.certFingerprint256 !== undefined) host.certFingerprint256 = raw.certFingerprint256;
  if (raw.identityPubKeyPem !== undefined) host.identityPubKeyPem = raw.identityPubKeyPem;
  if (raw.shortCode !== undefined) host.shortCode = raw.shortCode;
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

  return {
    version: 1,
    host,
    devices,
    savedHosts,
    activePreference: {
      mode: prefMode,
      hostId: prefHostId,
    },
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
  const tokens: Record<string, StoredSecretEntry> = {};
  for (const [hostId, value] of Object.entries(parsed.tokens)) {
    if (
      hostId.length > 0 &&
      isRecord(value) &&
      typeof value.encrypted === 'boolean' &&
      typeof value.data === 'string'
    ) {
      tokens[hostId] = { encrypted: value.encrypted, data: value.data };
    }
  }
  return { version: 1, tokens };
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
  private readonly _lastSeenDebounceMs: number;
  private readonly _writePrivateFile: PrivateFileWriter;

  private _config: PersistedRemoteConfig;
  private _secrets: PersistedRemoteSecrets;
  private readonly _deviceHashMap = new Map<string, Buffer>();
  private readonly _pendingRevocations = new Map<string, StoredDeviceRecord>();
  private _activePairing: ActivePairingInternal | null = null;

  private _persistChain: Promise<void> = Promise.resolve();
  private _lastSeenDirty = false;
  private _lastSeenTimer: ReturnType<typeof setTimeout> | null = null;

  private constructor(opts: RemoteStoreOptions, config: PersistedRemoteConfig, secrets: PersistedRemoteSecrets) {
    this._dir = opts.dir;
    this._configPath = join(opts.dir, CONFIG_FILE);
    this._secretsPath = join(opts.dir, SECRETS_FILE);
    this._secretBox = opts.secretBox ?? createPlainSecretBox();
    this._now = opts.now ?? Date.now;
    this._pairingTtlMs = opts.pairingTtlMs ?? PAIRING_TTL_MS;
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

  private _persistConfig(configOverride?: PersistedRemoteConfig, onCommitted?: () => void): Promise<void> {
    this._lastSeenDirty = false;
    this._clearLastSeenTimer();
    return this._enqueuePersist(async () => {
      await ensurePrivateDir(this._dir);
      const pendingRevocationIds = Array.from(this._pendingRevocations.keys());
      const serialized = `${JSON.stringify(configOverride ?? this._config, null, 2)}\n`;
      await this._writePrivateFile(this._configPath, serialized);
      onCommitted?.();
      for (const id of pendingRevocationIds) {
        this._pendingRevocations.delete(id);
      }
    });
  }

  private _persistSecrets(): Promise<void> {
    return this._enqueuePersist(async () => {
      await ensurePrivateDir(this._dir);
      const serialized = `${JSON.stringify(this._secrets, null, 2)}\n`;
      await this._writePrivateFile(this._secretsPath, serialized);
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
    });

    this._activePairing = {
      pin,
      scope: opts.scope,
      expiresAt,
      pairingCode,
      shortCode: opts.shortCode,
      hostId: opts.hostId,
      certFingerprint256: opts.certFingerprint256,
      failedAttempts: 0,
    };

    return {
      pin,
      scope: opts.scope,
      expiresAt,
      pairingCode,
      shortCode: opts.shortCode,
    };
  }

  getActivePairing(): PairingSessionInfo | null {
    if (this._activePairing === null) return null;
    if (this._now() >= this._activePairing.expiresAt) {
      this._activePairing = null;
      return null;
    }
    const { pin, scope, expiresAt, pairingCode, shortCode } = this._activePairing;
    return { pin, scope, expiresAt, pairingCode, shortCode };
  }

  cancelPairing(): void {
    this._activePairing = null;
  }

  async consumePairingPin(opts: ConsumePairingPinOptions): Promise<ConsumePairingResult> {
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
      this._activePairing = null;
      return { ok: false, status: 401, error: 'Pairing PIN has expired.' };
    }

    if (opts.hostId !== active.hostId || !fingerprintsEqual(opts.certFingerprint256, active.certFingerprint256)) {
      return { ok: false, status: 401, error: 'Pairing session is no longer valid for this host certificate.' };
    }

    const expectedProof = computePairingPinProof(active.pin, opts.hostId, opts.certFingerprint256);
    const submittedProof = hasPinProof
      ? opts.pinProof!.trim()
      : computePairingPinProof(opts.pin!.trim(), opts.hostId, opts.certFingerprint256);
    const proofMatches = constantTimeEqualUtf8(submittedProof, expectedProof);
    if (!proofMatches) {
      active.failedAttempts += 1;
      if (active.failedAttempts >= MAX_PAIRING_ATTEMPTS) {
        this._activePairing = null;
        return {
          ok: false,
          status: 429,
          error: 'Too many invalid pairing attempts; pairing session locked.',
        };
      }
      return { ok: false, status: 401, error: 'Invalid pairing PIN.' };
    }

    const ceilingScope: RemoteScope =
      active.scope === 'control' && opts.maxAllowedScope === 'control' ? 'control' : 'inference';
    if (opts.requestedScope === 'control' && ceilingScope !== 'control') {
      return {
        ok: false,
        status: 403,
        error: 'Requested control scope is not permitted by this host or pairing session.',
      };
    }

    const effectiveScope: RemoteScope = opts.requestedScope ?? ceilingScope;

    // Consume immediately before any `await` so concurrent requests cannot reuse the PIN.
    this._activePairing = null;

    const deviceToken = randomBytes(32).toString('base64url');
    const tokenDigest = createHash('sha256').update(deviceToken, 'utf8').digest();
    const tokenHash = tokenDigest.toString('hex');
    const createdAt = this._now();
    const id = randomUUID();

    const record: StoredDeviceRecord = {
      id,
      name: deviceName,
      scope: effectiveScope,
      tokenHash,
      createdAt,
      lastSeenAt: null,
    };
    this._config.devices.push(record);
    this._deviceHashMap.set(id, tokenDigest);

    await this._persistConfig();

    return {
      ok: true,
      device: {
        id: record.id,
        name: record.name,
        scope: record.scope,
        createdAt: record.createdAt,
        lastSeenAt: record.lastSeenAt,
        connected: false,
      },
      deviceToken,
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
    };
  }

  listDevices(connectedIds?: ReadonlySet<string>): PairedClientDevice[] {
    const devices: PairedClientDevice[] = this._config.devices.map((device) => ({
      id: device.id,
      name: device.name,
      scope: device.scope,
      createdAt: device.createdAt,
      lastSeenAt: device.lastSeenAt,
      connected: connectedIds !== undefined ? connectedIds.has(device.id) : false,
    }));
    for (const device of this._pendingRevocations.values()) {
      devices.push({
        id: device.id,
        name: device.name,
        scope: device.scope,
        createdAt: device.createdAt,
        lastSeenAt: device.lastSeenAt,
        connected: false,
      });
    }
    return devices;
  }

  async revokeDevice(deviceId: string): Promise<boolean> {
    const idx = this._config.devices.findIndex((device) => device.id === deviceId);
    if (idx !== -1) {
      const [removed] = this._config.devices.splice(idx, 1);
      this._deviceHashMap.delete(deviceId);
      if (removed !== undefined) {
        this._pendingRevocations.set(deviceId, removed);
      }
    } else if (!this._pendingRevocations.has(deviceId)) {
      return false;
    }

    await this._persistConfig();
    this._pendingRevocations.delete(deviceId);
    return true;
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

  getHostToken(hostId: string): string | null {
    const entry = this._secrets.tokens[hostId];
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

    const hadSecret = hostId in this._secrets.tokens;
    if (hadSecret) {
      delete this._secrets.tokens[hostId];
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
    const candidateConfig: PersistedRemoteConfig = { ...this._config, host: nextHost };
    await this._persistConfig(candidateConfig, () => {
      this._config.host = nextHost;
    });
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
