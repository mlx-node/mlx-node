/**
 * Post-quantum TLS 1.3 transport helpers and ML-DSA-65 (FIPS 204) host identity.
 *
 * - TLS 1.3 key exchange uses the hybrid post-quantum group `X25519MLKEM768` (verified in
 *   both Electron 45 BoringSSL and Node 26 OpenSSL 3.5).
 * - TLS server certificates use self-signed ECDSA P-256 (`prime256v1`) generated in pure Node
 *   ASN.1 DER (Electron 45 BoringSSL rejects Ed25519 TLS server certs, while ECDSA P-256 works
 *   in both BoringSSL and OpenSSL).
 * - Long-term host identity is an ML-DSA-65 (FIPS 204) signing keypair that cryptographically
 *   binds the TLS certificate fingerprint via `certBindingSignature`.
 *
 * Strictly native-addon-free and uses only Node built-ins.
 */

import {
  createHash,
  createHmac,
  createPrivateKey,
  createPublicKey,
  generateKeyPairSync,
  type KeyObject,
  randomBytes,
  sign,
  timingSafeEqual,
  verify,
  X509Certificate,
} from 'node:crypto';
import { chmod, mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { isIP } from 'node:net';
import { join } from 'node:path';
import type { ConnectionOptions, TlsOptions, TLSSocket } from 'node:tls';

export const PQ_TLS_GROUP = 'X25519MLKEM768';

const CERT_COMMON_NAME_MAX = 64;
const DEFAULT_COMMON_NAME = 'Portato Remote Host';
const CLOCK_SKEW_BACKDATE_MS = 5 * 60 * 1000;
const DAY_MS = 24 * 60 * 60 * 1000;
const CERT_ROTATION_WINDOW_MS = 30 * DAY_MS;
const BINDING_PREFIX = 'portato-pq-tls-binding-v1';
const PAIRING_PIN_PROOF_PREFIX = 'portato-pair-v1';

const TLS_CERT_FILE = 'tls-cert.pem';
const TLS_KEY_FILE = 'tls-key.pem';
const IDENTITY_PUB_FILE = 'identity-mldsa65.pub.pem';
const IDENTITY_PRIV_FILE = 'identity-mldsa65.pem';

const OID_ECDSA_WITH_SHA256 = '1.2.840.10045.4.3.2';
const OID_COMMON_NAME = '2.5.4.3';
const OID_BASIC_CONSTRAINTS = '2.5.29.19';
const OID_KEY_USAGE = '2.5.29.15';
const OID_EXT_KEY_USAGE = '2.5.29.37';
const OID_SERVER_AUTH = '1.3.6.1.5.5.7.3.1';
const OID_SUBJECT_ALT_NAME = '2.5.29.17';

const HEX_RE = /^[0-9A-F]+$/;
const BASE64URL_RE = /^[A-Za-z0-9_-]+$/;
const SHORT_CODE_INPUT_RE = /^[0-9A-F]{4}-?[0-9A-F]{4}$/i;

export interface GeneratedSelfSignedCert {
  certPem: string;
  keyPem: string;
  fingerprint256: string;
  notBefore: Date;
  notAfter: Date;
}

export interface HostIdentity {
  hostId: string;
  certPem: string;
  keyPem: string;
  certFingerprint256: string;
  identityPubKeyPem: string;
  identityPrivKeyPem: string;
  certBindingSignature: string;
  shortCode: string;
}

export interface PqTlsClientOptionsInput {
  host: string;
  port: number;
  expectedFingerprint256?: string;
  servername?: string;
}

export type PqSocketVerification =
  | { ok: true; protocol: string; pqGroup: string; fingerprint256: string }
  | { ok: false; reason: string };

export type PqServerSocketVerification =
  | { ok: true; protocol: string; pqGroup: string }
  | { ok: false; reason: string };

// ---------------------------------------------------------------------------
// Minimal ASN.1 DER encoder (X.690 / RFC 5280 / RFC 5758)
// ---------------------------------------------------------------------------

function encodeDerLength(length: number): Buffer {
  if (!Number.isInteger(length) || length < 0) {
    throw new RangeError(`Invalid DER length: ${String(length)}`);
  }
  if (length < 0x80) {
    return Buffer.from([length]);
  }
  const bytes: number[] = [];
  let remaining = length;
  while (remaining > 0) {
    bytes.unshift(remaining & 0xff);
    remaining = Math.floor(remaining / 256);
  }
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}

function derTag(tag: number, content: Buffer): Buffer {
  return Buffer.concat([Buffer.from([tag]), encodeDerLength(content.length), content]);
}

function derSequence(...items: readonly Buffer[]): Buffer {
  return derTag(0x30, Buffer.concat(items));
}

function derSet(...items: readonly Buffer[]): Buffer {
  return derTag(0x31, Buffer.concat(items));
}

function derBoolean(value: boolean): Buffer {
  return Buffer.from([0x01, 0x01, value ? 0xff : 0x00]);
}

function derUnsignedInteger(bytes: Buffer): Buffer {
  let start = 0;
  while (start < bytes.length - 1 && bytes[start] === 0x00) {
    start++;
  }
  const trimmed = bytes.subarray(start);
  const needsZeroPad = trimmed.length > 0 && (trimmed[0] & 0x80) !== 0;
  const content = needsZeroPad ? Buffer.concat([Buffer.from([0x00]), trimmed]) : trimmed;
  return derTag(0x02, content);
}

function derSmallInt(value: number): Buffer {
  if (!Number.isInteger(value) || value < 0) {
    throw new RangeError(`Expected non-negative integer for DER INTEGER, got ${String(value)}`);
  }
  if (value === 0) {
    return derTag(0x02, Buffer.from([0x00]));
  }
  const bytes: number[] = [];
  let remaining = value;
  while (remaining > 0) {
    bytes.unshift(remaining & 0xff);
    remaining = Math.floor(remaining / 256);
  }
  return derUnsignedInteger(Buffer.from(bytes));
}

function derBitString(bytes: Buffer, unusedBits = 0): Buffer {
  if (!Number.isInteger(unusedBits) || unusedBits < 0 || unusedBits > 7) {
    throw new RangeError(`Invalid BIT STRING unused bits: ${String(unusedBits)}`);
  }
  return derTag(0x03, Buffer.concat([Buffer.from([unusedBits]), bytes]));
}

function derOctetString(bytes: Buffer): Buffer {
  return derTag(0x04, bytes);
}

function derUtf8String(value: string): Buffer {
  return derTag(0x0c, Buffer.from(value, 'utf8'));
}

function derOid(oid: string): Buffer {
  const parts = oid.split('.').map((segment) => {
    if (!/^\d+$/.test(segment)) {
      throw new RangeError(`Invalid OID segment "${segment}" in "${oid}"`);
    }
    return Number(segment);
  });
  if (parts.length < 2) {
    throw new RangeError(`OID must have at least two arcs: "${oid}"`);
  }
  const [first, second, ...rest] = parts;
  if (first > 2 || (first < 2 && second >= 40)) {
    throw new RangeError(`Invalid OID root arcs in "${oid}"`);
  }
  const out: number[] = [first * 40 + second];
  for (const arc of rest) {
    if (arc === 0) {
      out.push(0);
      continue;
    }
    const encoded: number[] = [];
    let remaining = arc;
    while (remaining > 0) {
      encoded.unshift(remaining & 0x7f);
      remaining = Math.floor(remaining / 128);
    }
    for (let i = 0; i < encoded.length - 1; i++) {
      encoded[i] |= 0x80;
    }
    out.push(...encoded);
  }
  return derTag(0x06, Buffer.from(out));
}

function pad2(value: number): string {
  return String(value).padStart(2, '0');
}

/**
 * RFC 5280 §4.1.2.5: years 1950..2049 MUST use UTCTime (`YYMMDDHHMMSSZ`);
 * years 2050 and later MUST use GeneralizedTime (`YYYYMMDDHHMMSSZ`).
 */
function derTime(date: Date): Buffer {
  const year = date.getUTCFullYear();
  const month = pad2(date.getUTCMonth() + 1);
  const day = pad2(date.getUTCDate());
  const hours = pad2(date.getUTCHours());
  const minutes = pad2(date.getUTCMinutes());
  const seconds = pad2(date.getUTCSeconds());
  if (year >= 1950 && year <= 2049) {
    const yy = pad2(year % 100);
    return derTag(0x17, Buffer.from(`${yy}${month}${day}${hours}${minutes}${seconds}Z`, 'ascii'));
  }
  const yyyy = String(year).padStart(4, '0');
  return derTag(0x18, Buffer.from(`${yyyy}${month}${day}${hours}${minutes}${seconds}Z`, 'ascii'));
}

function derExtension(oid: string, critical: boolean, valueDer: Buffer): Buffer {
  const fields: Buffer[] = [derOid(oid)];
  if (critical) {
    fields.push(derBoolean(true));
  }
  fields.push(derOctetString(valueDer));
  return derSequence(...fields);
}

function derToPem(label: string, der: Buffer): string {
  const base64 = der.toString('base64');
  const lines: string[] = [];
  for (let offset = 0; offset < base64.length; offset += 64) {
    lines.push(base64.slice(offset, offset + 64));
  }
  return `-----BEGIN ${label}-----\n${lines.join('\n')}\n-----END ${label}-----\n`;
}

function formatColonFingerprint256(der: Buffer): string {
  const hex = createHash('sha256').update(der).digest('hex').toUpperCase();
  const pairs: string[] = [];
  for (let i = 0; i < hex.length; i += 2) {
    pairs.push(hex.slice(i, i + 2));
  }
  return pairs.join(':');
}

function sanitizeCommonName(commonName: string): string {
  const trimmed = commonName.trim();
  const effective = trimmed.length > 0 ? trimmed : DEFAULT_COMMON_NAME;
  return effective.slice(0, CERT_COMMON_NAME_MAX);
}

/**
 * Generate a self-signed X.509 v3 TLS server certificate using ECDSA P-256 (`prime256v1`)
 * and `ecdsa-with-SHA256`, encoded directly in ASN.1 DER with zero external dependencies.
 */
export function generateSelfSignedEcCert(commonName: string, validDays = 3650): GeneratedSelfSignedCert {
  if (!Number.isFinite(validDays) || validDays <= 0) {
    throw new RangeError(`validDays must be a positive finite number, got ${String(validDays)}`);
  }

  const { publicKey, privateKey } = generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
  const cn = sanitizeCommonName(commonName);

  // Positive 16-byte serial number (MSB cleared per RFC 5280 §4.1.2.2).
  const serialBytes = randomBytes(16);
  serialBytes[0] &= 0x7f;
  if (serialBytes.every((b) => b === 0)) {
    serialBytes[serialBytes.length - 1] = 1;
  }

  // RFC 5758 §3.2: ecdsa-with-SHA256 MUST omit the parameters field (no NULL).
  const sigAlgId = derSequence(derOid(OID_ECDSA_WITH_SHA256));

  const name = derSequence(derSet(derSequence(derOid(OID_COMMON_NAME), derUtf8String(cn))));

  const nowMs = Date.now();
  const notBefore = new Date(nowMs - CLOCK_SKEW_BACKDATE_MS);
  const notAfter = new Date(nowMs + Math.round(validDays * DAY_MS));
  const validity = derSequence(derTime(notBefore), derTime(notAfter));

  const spkiDer = publicKey.export({ type: 'spki', format: 'der' });

  // X.509 v3 extensions
  const basicConstraintsExt = derExtension(OID_BASIC_CONSTRAINTS, true, derSequence());
  // KeyUsage BIT STRING: digitalSignature is bit 0 (0x80) with 7 trailing unused bits.
  const keyUsageExt = derExtension(OID_KEY_USAGE, true, derBitString(Buffer.from([0x80]), 7));
  const extKeyUsageExt = derExtension(OID_EXT_KEY_USAGE, false, derSequence(derOid(OID_SERVER_AUTH)));
  const sanExt = derExtension(
    OID_SUBJECT_ALT_NAME,
    false,
    derSequence(derTag(0x82, Buffer.from('localhost', 'ascii')), derTag(0x87, Buffer.from([127, 0, 0, 1]))),
  );
  const extensionsField = derTag(0xa3, derSequence(basicConstraintsExt, keyUsageExt, extKeyUsageExt, sanExt));

  const tbsCertificate = derSequence(
    derTag(0xa0, derSmallInt(2)), // v3
    derUnsignedInteger(serialBytes),
    sigAlgId,
    name, // issuer
    validity,
    name, // subject
    spkiDer,
    extensionsField,
  );

  const signatureDer = sign('sha256', tbsCertificate, privateKey);
  const certDer = derSequence(tbsCertificate, sigAlgId, derBitString(signatureDer, 0));

  const certPem = derToPem('CERTIFICATE', certDer);
  const keyPem = privateKey.export({ type: 'pkcs8', format: 'pem' });

  const computedFp = formatColonFingerprint256(certDer);
  const parsed = new X509Certificate(certPem);
  if (!parsed.verify(publicKey) || !parsed.checkPrivateKey(privateKey)) {
    throw new Error('Generated self-signed ECDSA certificate failed verification');
  }
  if (parsed.fingerprint256 !== computedFp) {
    throw new Error('Generated certificate SHA-256 fingerprint mismatch');
  }

  return {
    certPem,
    keyPem,
    fingerprint256: parsed.fingerprint256,
    notBefore,
    notAfter,
  };
}

// ---------------------------------------------------------------------------
// Fingerprints & ML-DSA-65 (FIPS 204) Host Identity / Cert Binding
// ---------------------------------------------------------------------------

/** Normalize a certificate SHA-256 fingerprint to uppercase hex without colons or whitespace. */
export function normalizeFingerprint(fp: string): string {
  return fp.replace(/[:\s]/g, '').toUpperCase();
}

/** Constant-time comparison of two certificate fingerprints (tolerates colon formatting & case). */
export function fingerprintsEqual(a: string, b: string): boolean {
  const normA = normalizeFingerprint(a);
  const normB = normalizeFingerprint(b);
  if (normA.length === 0 || normA.length !== normB.length) {
    return false;
  }
  if (!HEX_RE.test(normA) || !HEX_RE.test(normB)) {
    return false;
  }
  const bufA = Buffer.from(normA, 'ascii');
  const bufB = Buffer.from(normB, 'ascii');
  if (bufA.length !== bufB.length) {
    return false;
  }
  return timingSafeEqual(bufA, bufB);
}

function deriveHostIdFromKeyObject(pubKey: KeyObject): string {
  if (pubKey.asymmetricKeyType !== 'ml-dsa-65') {
    throw new Error(`Expected ml-dsa-65 public key, got ${String(pubKey.asymmetricKeyType)}`);
  }
  const spkiDer = pubKey.export({ type: 'spki', format: 'der' });
  return createHash('sha256').update(spkiDer).digest('hex').slice(0, 32);
}

/** Derive the stable 32-hex-char hostId from an ML-DSA-65 SPKI PEM public key. */
export function deriveHostId(identityPubKeyPem: string): string {
  const pubKey = createPublicKey(identityPubKeyPem);
  return deriveHostIdFromKeyObject(pubKey);
}

/** Canonical byte message signed by the host's ML-DSA-65 key to bind its current TLS certificate. */
export function certBindingMessage(hostId: string, certFingerprint256: string): Buffer {
  return Buffer.from(`${BINDING_PREFIX}|${hostId}|${normalizeFingerprint(certFingerprint256)}`, 'utf8');
}

/** Sign the TLS certificate binding with the host's ML-DSA-65 private key (base64url). */
export function signCertBinding(hostId: string, certFingerprint256: string, identityPrivKeyPem: string): string {
  const privKey = createPrivateKey(identityPrivKeyPem);
  if (privKey.asymmetricKeyType !== 'ml-dsa-65') {
    throw new Error(`Expected ml-dsa-65 private key, got ${String(privKey.asymmetricKeyType)}`);
  }
  const message = certBindingMessage(hostId, certFingerprint256);
  const signature = sign(null, message, privKey);
  return signature.toString('base64url');
}

/**
 * Verify a host's ML-DSA-65 certificate binding signature AND confirm that `hostId` matches
 * `deriveHostId(identityPubKeyPem)`. Never throws on malformed input; returns `false`.
 */
export function verifyCertBinding(
  hostId: string,
  certFingerprint256: string,
  identityPubKeyPem: string,
  signature: string,
): boolean {
  try {
    if (
      typeof hostId !== 'string' ||
      hostId.length === 0 ||
      typeof certFingerprint256 !== 'string' ||
      typeof identityPubKeyPem !== 'string' ||
      typeof signature !== 'string' ||
      signature.length === 0 ||
      !BASE64URL_RE.test(signature)
    ) {
      return false;
    }

    const normFp = normalizeFingerprint(certFingerprint256);
    if (normFp.length !== 64 || !HEX_RE.test(normFp)) {
      return false;
    }

    const pubKey = createPublicKey(identityPubKeyPem);
    if (pubKey.asymmetricKeyType !== 'ml-dsa-65') {
      return false;
    }

    const expectedHostId = deriveHostIdFromKeyObject(pubKey);
    const actualIdBuf = Buffer.from(hostId, 'utf8');
    const expectedIdBuf = Buffer.from(expectedHostId, 'utf8');
    if (actualIdBuf.length !== expectedIdBuf.length || !timingSafeEqual(actualIdBuf, expectedIdBuf)) {
      return false;
    }

    const message = certBindingMessage(hostId, certFingerprint256);
    const sigBuf = Buffer.from(signature, 'base64url');
    return verify(null, message, pubKey, sigBuf);
  } catch {
    return false;
  }
}

/** Human-verifiable `XXXX-XXXX` short code bound to both hostId and TLS cert fingerprint. */
export function formatShortCode(hostId: string, certFingerprint256: string): string {
  const digest = createHash('sha256')
    .update(`${hostId}|${normalizeFingerprint(certFingerprint256)}`, 'utf8')
    .digest('hex')
    .toUpperCase();
  return `${digest.slice(0, 4)}-${digest.slice(4, 8)}`;
}

/**
 * Normalize a user-entered host verification code to canonical `XXXX-XXXX` uppercase hex,
 * accepting 8 hex characters with or without a hyphen. Returns `null` if malformed.
 */
export function normalizeShortCode(input: string): string | null {
  if (typeof input !== 'string') return null;
  const trimmed = input.trim().toUpperCase();
  if (!SHORT_CODE_INPUT_RE.test(trimmed)) return null;
  const hex = trimmed.replace('-', '');
  return `${hex.slice(0, 4)}-${hex.slice(4, 8)}`;
}

/**
 * Compute a certificate-and-host-bound HMAC-SHA256 proof of knowledge of the 6-digit pairing PIN.
 * Sending `pinProof` instead of the raw PIN over `POST /remote/pair` ensures the raw PIN never
 * crosses the wire and a proof computed against a MITM's certificate cannot be replayed against
 * the legitimate host.
 */
export function computePairingPinProof(pin: string, hostId: string, certFingerprint256: string): string {
  return createHmac('sha256', pin.trim())
    .update(`${PAIRING_PIN_PROOF_PREFIX}|${hostId}|${normalizeFingerprint(certFingerprint256)}`, 'utf8')
    .digest('base64url');
}

// ---------------------------------------------------------------------------
// Identity Persistence
// ---------------------------------------------------------------------------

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

async function atomicWriteFile(filePath: string, content: string, mode: number): Promise<void> {
  const tmpPath = `${filePath}.tmp.${process.pid}.${randomBytes(6).toString('hex')}`;
  try {
    await writeFile(tmpPath, content, { encoding: 'utf8', mode, flag: 'wx' });
    if (process.platform !== 'win32') {
      await chmod(tmpPath, mode);
    }
    await rename(tmpPath, filePath);
  } catch (error) {
    await unlink(tmpPath).catch(() => {});
    throw error;
  }
}

function generateMlDsa65Identity(): { identityPubKeyPem: string; identityPrivKeyPem: string; hostId: string } {
  const { publicKey, privateKey } = generateKeyPairSync('ml-dsa-65');
  const identityPubKeyPem = publicKey.export({ type: 'spki', format: 'pem' });
  const identityPrivKeyPem = privateKey.export({ type: 'pkcs8', format: 'pem' });
  const hostId = deriveHostIdFromKeyObject(publicKey);
  return { identityPubKeyPem, identityPrivKeyPem, hostId };
}

function validateMlDsa65Pair(pubPem: string, privPem: string): { hostId: string } {
  const pubKey = createPublicKey(pubPem);
  const privKey = createPrivateKey(privPem);
  if (pubKey.asymmetricKeyType !== 'ml-dsa-65' || privKey.asymmetricKeyType !== 'ml-dsa-65') {
    throw new Error('Stored host identity keys must use ML-DSA-65');
  }
  const derivedPub = createPublicKey(privKey);
  const storedDer = pubKey.export({ type: 'spki', format: 'der' });
  const derivedDer = derivedPub.export({ type: 'spki', format: 'der' });
  if (!storedDer.equals(derivedDer)) {
    throw new Error('Stored ML-DSA-65 public key does not match private key');
  }
  return { hostId: deriveHostIdFromKeyObject(pubKey) };
}

function validateTlsCertAndKey(certPem: string, keyPem: string): { x509: X509Certificate } {
  const x509 = new X509Certificate(certPem);
  const privKey = createPrivateKey(keyPem);
  if (privKey.asymmetricKeyType !== 'ec' || privKey.asymmetricKeyDetails?.namedCurve !== 'prime256v1') {
    throw new Error('Stored TLS private key must be ECDSA P-256 (prime256v1)');
  }
  if (!x509.checkPrivateKey(privKey)) {
    throw new Error('Stored TLS certificate does not match private key');
  }
  if (!x509.verify(x509.publicKey)) {
    throw new Error('Stored self-signed TLS certificate signature is invalid');
  }
  return { x509 };
}

/**
 * Load an existing host identity + TLS cert from `dir`, or generate and persist fresh ones.
 *
 * - Creates `dir` with mode `0o700`, private keys with `0o600`, public certs/keys with `0o644`.
 * - Uses atomic temp+rename writes.
 * - Validates loaded files on read.
 * - Automatically rotates the ECDSA P-256 TLS certificate if it is within 30 days of expiry,
 *   preserving the ML-DSA-65 identity keypair and re-signing `certBindingSignature`.
 */
export async function loadOrCreateHostIdentity(dir: string, commonName = DEFAULT_COMMON_NAME): Promise<HostIdentity> {
  await mkdir(dir, { recursive: true, mode: 0o700 });
  if (process.platform !== 'win32') {
    await chmod(dir, 0o700);
  }

  const tlsCertPath = join(dir, TLS_CERT_FILE);
  const tlsKeyPath = join(dir, TLS_KEY_FILE);
  const idPubPath = join(dir, IDENTITY_PUB_FILE);
  const idPrivPath = join(dir, IDENTITY_PRIV_FILE);

  // 1. Load or create ML-DSA-65 long-term host identity
  const existingIdPubPem = await readUtf8IfExists(idPubPath);
  const existingIdPrivPem = await readUtf8IfExists(idPrivPath);
  let identityPubKeyPem: string;
  let identityPrivKeyPem: string;
  let hostId: string;

  if (existingIdPrivPem === null) {
    if (existingIdPubPem !== null) {
      throw new Error(`Missing ML-DSA-65 private key at ${idPrivPath}`);
    }
    const generated = generateMlDsa65Identity();
    identityPrivKeyPem = generated.identityPrivKeyPem;
    identityPubKeyPem = generated.identityPubKeyPem;
    hostId = generated.hostId;
    await atomicWriteFile(idPrivPath, identityPrivKeyPem, 0o600);
    await atomicWriteFile(idPubPath, identityPubKeyPem, 0o644);
  } else if (existingIdPubPem === null) {
    // Recover missing public key file from valid private key.
    const privKey = createPrivateKey(existingIdPrivPem);
    if (privKey.asymmetricKeyType !== 'ml-dsa-65') {
      throw new Error('Stored ML-DSA-65 private key has unexpected algorithm');
    }
    const derivedPub = createPublicKey(privKey);
    identityPrivKeyPem = existingIdPrivPem;
    identityPubKeyPem = derivedPub.export({ type: 'spki', format: 'pem' });
    hostId = deriveHostIdFromKeyObject(derivedPub);
    await atomicWriteFile(idPubPath, identityPubKeyPem, 0o644);
  } else {
    identityPrivKeyPem = existingIdPrivPem;
    identityPubKeyPem = existingIdPubPem;
    ({ hostId } = validateMlDsa65Pair(identityPubKeyPem, identityPrivKeyPem));
  }

  // 2. Load, validate, or create/rotate TLS ECDSA P-256 certificate
  const existingCertPem = await readUtf8IfExists(tlsCertPath);
  const existingKeyPem = await readUtf8IfExists(tlsKeyPath);

  let certPem: string;
  let keyPem: string;
  let certFingerprint256: string;

  if (existingCertPem !== null && existingKeyPem !== null) {
    const { x509 } = validateTlsCertAndKey(existingCertPem, existingKeyPem);
    const expiresAtMs = x509.validToDate.getTime();
    if (Number.isFinite(expiresAtMs) && expiresAtMs - Date.now() > CERT_ROTATION_WINDOW_MS) {
      certPem = existingCertPem;
      keyPem = existingKeyPem;
      certFingerprint256 = x509.fingerprint256;
    } else {
      const rotatedCert = generateSelfSignedEcCert(commonName);
      certPem = rotatedCert.certPem;
      keyPem = rotatedCert.keyPem;
      certFingerprint256 = rotatedCert.fingerprint256;
      await atomicWriteFile(tlsKeyPath, keyPem, 0o600);
      await atomicWriteFile(tlsCertPath, certPem, 0o644);
    }
  } else {
    const generatedCert = generateSelfSignedEcCert(commonName);
    certPem = generatedCert.certPem;
    keyPem = generatedCert.keyPem;
    certFingerprint256 = generatedCert.fingerprint256;
    await atomicWriteFile(tlsKeyPath, keyPem, 0o600);
    await atomicWriteFile(tlsCertPath, certPem, 0o644);
  }

  const certBindingSignature = signCertBinding(hostId, certFingerprint256, identityPrivKeyPem);
  const shortCode = formatShortCode(hostId, certFingerprint256);

  return {
    hostId,
    certPem,
    keyPem,
    certFingerprint256,
    identityPubKeyPem,
    identityPrivKeyPem,
    certBindingSignature,
    shortCode,
  };
}

// ---------------------------------------------------------------------------
// Post-Quantum TLS 1.3 Helpers
// ---------------------------------------------------------------------------

/** Build TLS 1.3 server options enforcing hybrid post-quantum `X25519MLKEM768` key exchange. */
export function createPqTlsServerOptions(identity: HostIdentity): TlsOptions {
  return {
    key: identity.keyPem,
    cert: identity.certPem,
    minVersion: 'TLSv1.3',
    maxVersion: 'TLSv1.3',
    ecdhCurve: PQ_TLS_GROUP,
  };
}

/**
 * Build TLS 1.3 client options enforcing hybrid post-quantum `X25519MLKEM768` key exchange.
 *
 * `rejectUnauthorized` is `false` because peers use self-signed certificates; callers MUST
 * immediately run `verifyPqSocket(socket, expectedFingerprint256)` on `secureConnect`
 * (or verify `shortCode` + `ML-DSA-65` + PIN during initial pairing).
 */
export function createPqTlsClientOptions(opts: PqTlsClientOptionsInput): ConnectionOptions {
  const options: ConnectionOptions = {
    host: opts.host,
    port: opts.port,
    minVersion: 'TLSv1.3',
    maxVersion: 'TLSv1.3',
    ecdhCurve: PQ_TLS_GROUP,
    rejectUnauthorized: false,
  };

  if (opts.servername !== undefined && opts.servername.length > 0 && isIP(opts.servername) === 0) {
    options.servername = opts.servername;
  } else if (opts.servername === undefined && isIP(opts.host) === 0) {
    options.servername = opts.host;
  }

  return options;
}

function extractEphemeralKeyName(socket: TLSSocket): string | null {
  const info = socket.getEphemeralKeyInfo();
  if (info === null || typeof info !== 'object') {
    return null;
  }
  const name = (info as { name?: unknown }).name;
  return typeof name === 'string' && name.length > 0 ? name : null;
}

/**
 * Verify a client-side TLS socket negotiated TLSv1.3 with `X25519MLKEM768`, and when
 * `expectedFingerprint256` is supplied, verify the server's leaf certificate fingerprint
 * matches in constant time.
 */
export function verifyPqSocket(socket: TLSSocket, expectedFingerprint256?: string): PqSocketVerification {
  const protocol = socket.getProtocol();
  if (protocol !== 'TLSv1.3') {
    return { ok: false, reason: `Expected TLSv1.3, negotiated ${String(protocol)}` };
  }

  const pqGroup = extractEphemeralKeyName(socket);
  if (pqGroup !== PQ_TLS_GROUP) {
    return { ok: false, reason: `Expected PQ group ${PQ_TLS_GROUP}, negotiated ${String(pqGroup)}` };
  }

  const peerCert = socket.getPeerCertificate(false);
  const fingerprint256 =
    peerCert !== null && typeof peerCert === 'object' && typeof peerCert.fingerprint256 === 'string'
      ? peerCert.fingerprint256
      : '';

  if (fingerprint256.length === 0) {
    return { ok: false, reason: 'Peer did not present a TLS certificate' };
  }

  if (expectedFingerprint256 !== undefined) {
    if (!fingerprintsEqual(fingerprint256, expectedFingerprint256)) {
      return {
        ok: false,
        reason: 'Peer TLS certificate fingerprint does not match pinned fingerprint',
      };
    }
  }

  return { ok: true, protocol, pqGroup, fingerprint256 };
}

function extractServerConfiguredCurve(socket: TLSSocket): string | null {
  const withServer = socket as TLSSocket & {
    server?: { ecdhCurve?: unknown };
    _tlsOptions?: { ecdhCurve?: unknown };
  };
  const fromServer = withServer.server?.ecdhCurve;
  if (typeof fromServer === 'string' && fromServer.length > 0) {
    return fromServer;
  }
  const fromOptions = withServer._tlsOptions?.ecdhCurve;
  if (typeof fromOptions === 'string' && fromOptions.length > 0) {
    return fromOptions;
  }
  return null;
}

/**
 * Verify a server-side TLS socket negotiated TLSv1.3 with `X25519MLKEM768`.
 * No client certificate is required because clients authenticate with a paired device token.
 *
 * Note: Node.js's `TLSWrap::GetEphemeralKeyInfo()` returns `null` on server sockets in both
 * OpenSSL (Node 26) and BoringSSL (Electron 45). When `getEphemeralKeyInfo()` is `null`,
 * we verify that the server's configured `ecdhCurve` is strictly equal to `X25519MLKEM768`
 * (no fallback groups), which guarantees OpenSSL/BoringSSL rejected any non-PQ ClientHello
 * during the TLS 1.3 handshake.
 */
export function verifyPqServerSocket(socket: TLSSocket): PqServerSocketVerification {
  const protocol = socket.getProtocol();
  if (protocol !== 'TLSv1.3') {
    return { ok: false, reason: `Expected TLSv1.3, negotiated ${String(protocol)}` };
  }

  const ephemeralGroup = extractEphemeralKeyName(socket);
  if (ephemeralGroup !== null) {
    if (ephemeralGroup !== PQ_TLS_GROUP) {
      return { ok: false, reason: `Expected PQ group ${PQ_TLS_GROUP}, negotiated ${ephemeralGroup}` };
    }
    return { ok: true, protocol, pqGroup: ephemeralGroup };
  }

  const serverCurve = extractServerConfiguredCurve(socket);
  if (serverCurve === PQ_TLS_GROUP) {
    return { ok: true, protocol, pqGroup: PQ_TLS_GROUP };
  }

  return {
    ok: false,
    reason: `Expected PQ group ${PQ_TLS_GROUP}, server curve is ${String(serverCurve)}`,
  };
}
