/** The push service (docs/notifications.md, "Service"). It keeps no token and no words, and logs neither. */

import { importSealKey, newAddress, openAddress, type PushEnvironment, sealAddress } from './address';
import { type ApnsDeps, sendToApns } from './apns';
import { readJson, readRegister, readSend, readUnregister } from './body';
import { countNetwork, countPhone, endAddress, importCountKey, isEnded, type OldRows, type PushDb } from './counter';
import type { ApnsSigner } from './provider-token';

export interface PushSecrets {
  PUSH_SEAL_KEY?: string;
  APNS_TEAM_ID?: string;
  APNS_KEY_P8?: string;
  APNS_KEY_ID?: string;
  APNS_SANDBOX_KEY_P8?: string;
  APNS_SANDBOX_KEY_ID?: string;
}

export interface PushDeps extends ApnsDeps {
  secrets: PushSecrets;
  db: PushDb;
  oldRows: OldRows;
  /** Runs work on after the answer. */
  later(work: Promise<void>): void;
}

function json(status: number, body: object, headers: Record<string, string> = {}): Response {
  return Response.json(body, { status, headers: { 'Cache-Control': 'no-store', ...headers } });
}

const ok = () => json(200, { ok: true });
const badRequest = () => json(400, { error: 'bad_request' });
const gone = () => json(410, { error: 'gone' });
const tooMany = () => json(429, { error: 'too_many' });
const apnsFailed = () => json(502, { error: 'apns' });
const unavailable = () => json(503, { error: 'unavailable' });
const notAllowed = (allow: string) => json(405, { error: 'method_not_allowed' }, { Allow: allow });

async function keysOf({ PUSH_SEAL_KEY }: PushSecrets): Promise<{ seal: CryptoKey; count: CryptoKey } | null> {
  if (!PUSH_SEAL_KEY) return null;
  const seal = await importSealKey(PUSH_SEAL_KEY);
  const count = await importCountKey(PUSH_SEAL_KEY);
  if (seal !== null && count !== null) return { seal, count };
  console.error('push: PUSH_SEAL_KEY is not 32 bytes in base64');
  return null;
}

function signerOf(secrets: PushSecrets, environment: PushEnvironment): ApnsSigner | null {
  const sandbox = environment === 'sandbox';
  const p8 = sandbox ? secrets.APNS_SANDBOX_KEY_P8 : secrets.APNS_KEY_P8;
  const keyId = sandbox ? secrets.APNS_SANDBOX_KEY_ID : secrets.APNS_KEY_ID;
  const teamId = secrets.APNS_TEAM_ID;
  return p8 && keyId && teamId ? { p8, keyId, teamId } : null;
}

/** D1 names the statement's columns in its errors, never the bound values. */
function logDatabase(error: unknown): void {
  console.error('push: the database failed:', error instanceof Error ? error.message : 'unknown');
}

function cleanLater(deps: PushDeps, now: number): void {
  deps.later(deps.oldRows.remove(deps.db, now).catch(logDatabase));
}

async function register(request: Request, deps: PushDeps): Promise<Response> {
  const wanted = readRegister(await readJson(request.body));
  if (wanted === null) return badRequest();
  const keys = await keysOf(deps.secrets);
  if (keys === null || signerOf(deps.secrets, wanted.environment) === null) return unavailable();
  const now = deps.now();
  cleanLater(deps, now);
  try {
    // Cloudflare sets this header itself, over one of the caller.
    const ip = request.headers.get('cf-connecting-ip') ?? '';
    if (!(await countNetwork(deps.db, keys.count, ip, now))) return tooMany();
  } catch (error) {
    logDatabase(error);
    return unavailable();
  }
  const address = newAddress(wanted.token, wanted.environment, now);
  return json(200, { address: await sealAddress(keys.seal, address), expiresAt: address.expiresAt });
}

async function unregister(body: unknown, deps: PushDeps): Promise<Response> {
  const text = readUnregister(body);
  if (text === null) return badRequest();
  const keys = await keysOf(deps.secrets);
  if (keys === null) return unavailable();
  const now = deps.now();
  const address = await openAddress(keys.seal, text, now);
  // An address that cannot be opened cannot get a push either.
  if (address === null) return ok();
  try {
    await endAddress(deps.db, address.id, now);
  } catch (error) {
    logDatabase(error);
    return unavailable();
  }
  return ok();
}

/** `/push/register` */
export async function handleRegister(request: Request, deps: PushDeps): Promise<Response> {
  if (request.method === 'POST') return register(request, deps);
  if (request.method === 'DELETE') return unregister(await readJson(request.body), deps);
  return notAllowed('POST, DELETE');
}

/** `/push/send` */
export async function handleSend(request: Request, deps: PushDeps): Promise<Response> {
  if (request.method !== 'POST') return notAllowed('POST');
  const push = readSend(await readJson(request.body));
  if (push === null) return badRequest();
  // Before the address is judged: a computer forgets a phone on `gone`, and a missing key must not cause that.
  const keys = await keysOf(deps.secrets);
  if (keys === null) return unavailable();
  const now = deps.now();
  const address = await openAddress(keys.seal, push.address, now);
  if (address === null) return gone();
  const signer = signerOf(deps.secrets, address.environment);
  if (signer === null) return unavailable();
  cleanLater(deps, now);
  try {
    if (await isEnded(deps.db, address.id)) return gone();
    if (!(await countPhone(deps.db, keys.count, address, now))) return tooMany();
  } catch (error) {
    logDatabase(error);
    return unavailable();
  }
  switch (await sendToApns(deps, signer, address, push)) {
    case 'sent':
      return ok();
    case 'gone':
      // A made-up token then costs APNs one call for each address, and not one for each push.
      deps.later(endAddress(deps.db, address.id, now).catch(logDatabase));
      return gone();
    case 'too_many':
      return tooMany();
    case 'bad_key':
      console.error(`push: the ${address.environment} key of APNs is not a .p8 key`);
      return unavailable();
    case 'failed':
      return apnsFailed();
  }
}
