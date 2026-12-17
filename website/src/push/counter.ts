/** The two tables of the push service (db/schema.ts), in plain SQL so that a test can run it. */

import { ADDRESS_LIFE_MS, base64url, keyBytes } from './address';

/** Over all addresses of the phone, so that more addresses give no more pushes. */
export const MAX_CALLS_PER_PHONE = 120;
/** A phone needs one address a week for each computer, but many phones can share one network address. */
export const MAX_ADDRESSES_PER_NETWORK = 60;

const HOUR_MS = 60 * 60 * 1000;
const hourOf = (now: number) => Math.floor(now / HOUR_MS);

/** The part of D1 that this file uses. */
export interface PushDb {
  prepare(sql: string): { bind(...values: unknown[]): { all(): Promise<{ results: unknown[] }> } };
}

// At the limit the last WHERE fails, so the call writes nothing and gives no row back.
const COUNT = `INSERT INTO push_counts (id, hour, count) VALUES (?1, ?2, 1)
ON CONFLICT (id) DO UPDATE SET count = count + 1 WHERE count < ?3
RETURNING count`;

const END = `INSERT INTO push_ended (id, hour) VALUES (?1, ?2) ON CONFLICT (id) DO NOTHING`;
const IS_ENDED = `SELECT 1 FROM push_ended WHERE id = ?1`;

const CLEAN_COUNTS = `DELETE FROM push_counts WHERE hour < ?1`;
// An address is made before it ends, so 90 days after the row's hour it has expired by itself.
const CLEAN_ENDED = `DELETE FROM push_ended WHERE hour < ?1`;

/** A key of its own from the service's secret, or null when the secret is not 32 bytes in base64. */
export async function importCountKey(secret: string): Promise<CryptoKey | null> {
  const bytes = keyBytes(secret);
  if (bytes === null) return null;
  const base = await crypto.subtle.importKey('raw', bytes, 'HKDF', false, ['deriveKey']);
  return crypto.subtle.deriveKey(
    { name: 'HKDF', hash: 'SHA-256', salt: new Uint8Array(), info: new TextEncoder().encode('portato-push-count') },
    base,
    { name: 'HMAC', hash: 'SHA-256', length: 256 },
    false,
    ['sign'],
  );
}

/**
 * Counts one call of `who` in this hour; false when it had all of them. The row's id is a keyed hash with the hour in
 * it, so the table names nobody, and the rows of two hours do not show that they are of the same one.
 */
async function count(db: PushDb, key: CryptoKey, who: string, max: number, now: number): Promise<boolean> {
  const hour = hourOf(now);
  const hash = await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(`${hour} ${who}`));
  const { results } = await db
    .prepare(COUNT)
    .bind(base64url(new Uint8Array(hash)), hour, max)
    .all();
  return results.length > 0;
}

export function countPhone(
  db: PushDb,
  key: CryptoKey,
  { token, environment }: { token: string; environment: string },
  now: number,
): Promise<boolean> {
  return count(db, key, `phone ${environment} ${token}`, MAX_CALLS_PER_PHONE, now);
}

export function countNetwork(db: PushDb, key: CryptoKey, ip: string, now: number): Promise<boolean> {
  return count(db, key, `network ${networkOf(ip)}`, MAX_ADDRESSES_PER_NETWORK, now);
}

/** The first 64 bits of an IPv6 address: one connection has all the addresses under them. An IPv4 address as it is. */
export function networkOf(ip: string): string {
  if (!ip.includes(':') || ip.includes('.')) return ip;
  const groups = (text = '') => (text === '' ? [] : text.split(':'));
  const [head, tail] = ip.split('::');
  const first = groups(head);
  const last = groups(tail);
  const zeros = Array<string>(Math.max(0, 8 - first.length - last.length)).fill('0');
  return [...first, ...zeros, ...last].slice(0, 4).join(':');
}

export async function isEnded(db: PushDb, id: string): Promise<boolean> {
  const { results } = await db.prepare(IS_ENDED).bind(id).all();
  return results.length > 0;
}

export async function endAddress(db: PushDb, id: string, now: number): Promise<void> {
  await db.prepare(END).bind(id, hourOf(now)).all();
}

/** Removes the old rows at most once an hour in each isolate: anyone can call the routes that start it. */
export class OldRows {
  private hour = -1;

  async remove(db: PushDb, now: number): Promise<void> {
    if (this.hour === hourOf(now)) return;
    this.hour = hourOf(now);
    await removeOldRows(db, now);
  }
}

export async function removeOldRows(db: PushDb, now: number): Promise<void> {
  await db.prepare(CLEAN_COUNTS).bind(hourOf(now)).all();
  await db
    .prepare(CLEAN_ENDED)
    .bind(hourOf(now) - ADDRESS_LIFE_MS / HOUR_MS)
    .all();
}
