/** The sealed push address: the service gives it out and keeps no copy, so only its own key can read it again. */

export type PushEnvironment = 'production' | 'sandbox';

export interface PushAddress {
  /** Random. The database knows an address only by this. */
  id: string;
  /** The APNs device token, in hex. */
  token: string;
  environment: PushEnvironment;
  /** Milliseconds since 1970. */
  expiresAt: number;
}

export const ADDRESS_LIFE_MS = 90 * 24 * 60 * 60 * 1000;

const PREFIX = 'p1.';
const NONCE_BYTES = 12;
const KEY_BYTES = 32;

/** base64url without `=`. */
export function base64url(bytes: Uint8Array): string {
  return bytes.toBase64({ alphabet: 'base64url', omitPadding: true });
}

/** The bytes of the service's secret, or null when it is not 32 bytes in base64. */
export function keyBytes(secret: string): Uint8Array<ArrayBuffer> | null {
  try {
    const bytes = Uint8Array.fromBase64(secret.replaceAll('-', '+').replaceAll('_', '/'));
    return bytes.length === KEY_BYTES ? bytes : null;
  } catch {
    return null;
  }
}

/** The key that seals the addresses, or null when the secret is not 32 bytes in base64. */
export async function importSealKey(secret: string): Promise<CryptoKey | null> {
  const bytes = keyBytes(secret);
  return bytes && crypto.subtle.importKey('raw', bytes, 'AES-GCM', false, ['encrypt', 'decrypt']);
}

export function newAddress(token: string, environment: PushEnvironment, now: number): PushAddress {
  const id = base64url(crypto.getRandomValues(new Uint8Array(16)));
  return { id, token, environment, expiresAt: now + ADDRESS_LIFE_MS };
}

export async function sealAddress(key: CryptoKey, address: PushAddress): Promise<string> {
  const nonce = crypto.getRandomValues(new Uint8Array(NONCE_BYTES));
  const plain = new TextEncoder().encode(JSON.stringify(address));
  const sealed = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv: nonce }, key, plain));
  const bytes = new Uint8Array(NONCE_BYTES + sealed.length);
  bytes.set(nonce);
  bytes.set(sealed, NONCE_BYTES);
  return PREFIX + base64url(bytes);
}

/** Null when this service did not seal the text with this key, or when its 90 days are over. */
export async function openAddress(key: CryptoKey, text: string, now: number): Promise<PushAddress | null> {
  if (!text.startsWith(PREFIX)) return null;
  try {
    const bytes = Uint8Array.fromBase64(text.slice(PREFIX.length), { alphabet: 'base64url' });
    const plain = await crypto.subtle.decrypt(
      { name: 'AES-GCM', iv: bytes.subarray(0, NONCE_BYTES) },
      key,
      bytes.subarray(NONCE_BYTES),
    );
    // The seal proves that the service itself wrote these fields.
    const address = JSON.parse(new TextDecoder().decode(plain)) as PushAddress;
    return now < address.expiresAt ? address : null;
  } catch {
    return null;
  }
}
