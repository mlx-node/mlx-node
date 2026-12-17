import { generateKeyPairSync, randomBytes, verify } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync, type SQLInputValue } from 'node:sqlite';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  ADDRESS_LIFE_MS,
  importSealKey,
  newAddress,
  openAddress,
  sealAddress,
} from '../../website/src/push/address.js';
import { apnsPayload } from '../../website/src/push/apns.js';
import {
  MAX_BODY_BYTES,
  MAX_SEALED_CHARS,
  readJson,
  readRegister,
  readSend,
  readUnregister,
  type SendBody,
} from '../../website/src/push/body.js';
import {
  endAddress,
  importCountKey,
  MAX_ADDRESSES_PER_NETWORK,
  MAX_CALLS_PER_PHONE,
  networkOf,
  OldRows,
  type PushDb,
} from '../../website/src/push/counter.js';
import { ProviderTokens } from '../../website/src/push/provider-token.js';
import { handleRegister, handleSend, type PushDeps, type PushSecrets } from '../../website/src/push/service.js';

const MIGRATIONS = join(import.meta.dirname, '../../website/db/migrations');
const NOW = Date.UTC(2026, 11, 17, 10, 20);
const MINUTE = 60_000;
const HOUR = 60 * MINUTE;

const apple = generateKeyPairSync('ec', { namedCurve: 'P-256' });
const P8 = apple.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
const SECRETS: PushSecrets = {
  PUSH_SEAL_KEY: randomBytes(32).toString('base64'),
  APNS_TEAM_ID: 'TEAM123456',
  APNS_KEY_P8: P8,
  APNS_KEY_ID: 'PRODKEY123',
  APNS_SANDBOX_KEY_P8: P8,
  APNS_SANDBOX_KEY_ID: 'SANDKEY123',
};

const TOKEN = 'ab'.repeat(32);
const IP = '203.0.113.7';
const TAG = 'T'.repeat(32);
const SEALED = 'Sealed-words_'.repeat(100);

/** The site's own migrations on a real SQLite, behind the calls of D1 that the service uses. */
function openDb(): { sqlite: DatabaseSync; db: PushDb } {
  const sqlite = new DatabaseSync(':memory:');
  const journal = JSON.parse(readFileSync(join(MIGRATIONS, 'meta/_journal.json'), 'utf8')) as {
    entries: { tag: string }[];
  };
  for (const { tag } of journal.entries) sqlite.exec(readFileSync(join(MIGRATIONS, `${tag}.sql`), 'utf8'));
  const db: PushDb = {
    prepare: (sql) => ({
      bind: (...values) => ({
        all: async () => ({ results: sqlite.prepare(sql).all(...(values as SQLInputValue[])) }),
      }),
    }),
  };
  return { sqlite, db };
}

interface ApnsCall {
  url: string;
  init: RequestInit;
  headers: Record<string, string>;
  payload: { aps: Record<string, unknown>; p: string };
}

/** The service with a real database and a made-up APNs that gives `answers` in turn, then 200. */
function service(secrets: PushSecrets = SECRETS) {
  const { sqlite, db } = openDb();
  const clock = { now: NOW };
  const calls: ApnsCall[] = [];
  const answers: (Response | Error)[] = [];
  const work: Promise<void>[] = [];
  const deps: PushDeps = {
    secrets,
    db,
    oldRows: new OldRows(),
    tokens: new ProviderTokens(),
    now: () => clock.now,
    later: (promise) => work.push(promise),
    fetch: async (url, init) => {
      const headers = init.headers as Record<string, string>;
      calls.push({ url, init, headers, payload: JSON.parse(init.body as string) as ApnsCall['payload'] });
      const answer = answers.shift() ?? new Response(null, { status: 200 });
      if (answer instanceof Error) throw answer;
      return answer;
    },
  };
  const caller = { ip: IP };
  const ask = async (handle: typeof handleSend, method: string, body: unknown) => {
    const text = typeof body === 'string' ? body : JSON.stringify(body);
    const headers = { 'cf-connecting-ip': caller.ip };
    const response = await handle(
      new Request('https://portato.test/push', { method, headers, ...(method === 'GET' ? {} : { body: text }) }),
      deps,
    );
    return { status: response.status, body: (await response.json()) as Record<string, unknown>, response };
  };
  const register = (body: unknown, method = 'POST') => ask(handleRegister, method, body);
  const send = (body: unknown, method = 'POST') => ask(handleSend, method, body);
  const newPhone = async (environment = 'production', token = TOKEN) => {
    const { body } = await register({ v: 1, token, environment });
    return body.address as string;
  };
  return { sqlite, db, deps, clock, caller, calls, answers, work, register, send, newPhone };
}

const show = (address: string, more: object = {}) => ({
  v: 1,
  address,
  op: 'show',
  urgent: true,
  tag: TAG,
  sealed: SEALED,
  ...more,
});

const apnsSays = (status: number, reason: string) => new Response(JSON.stringify({ reason }), { status });

/** The claims of a provider token, after its signature was checked with Apple's half of the key. */
function claimsOf(authorization: string): { kid: string; alg: string; iss: string; iat: number } {
  expect(authorization.startsWith('bearer ')).toBe(true);
  const [head = '', claims = '', signature = ''] = authorization.slice('bearer '.length).split('.');
  const signed = verify(
    'sha256',
    Buffer.from(`${head}.${claims}`),
    { key: apple.publicKey, dsaEncoding: 'ieee-p1363' },
    Buffer.from(signature, 'base64url'),
  );
  expect(signed).toBe(true);
  const read = (part: string) => JSON.parse(Buffer.from(part, 'base64url').toString('utf8')) as object;
  return { ...read(head), ...read(claims) } as ReturnType<typeof claimsOf>;
}

let logged: string[];

beforeEach(() => {
  logged = [];
  vi.spyOn(console, 'error').mockImplementation((...parts: unknown[]) => void logged.push(parts.join(' ')));
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('the sealed address', () => {
  const keyOf = async (secret: string) => (await importSealKey(secret))!;
  const secret = randomBytes(32).toString('base64');

  it('opens again with the same key, and says nothing by itself', async () => {
    const key = await keyOf(secret);
    const address = newAddress(TOKEN, 'sandbox', NOW);
    const text = await sealAddress(key, address);
    expect(text.startsWith('p1.')).toBe(true);
    expect(Buffer.from(text.slice(3), 'base64url').toString('base64url')).toBe(text.slice(3));
    expect(Buffer.from(text.slice(3), 'base64url').toString('latin1')).not.toContain(TOKEN);
    expect(await openAddress(key, text, NOW)).toEqual({
      id: address.id,
      token: TOKEN,
      environment: 'sandbox',
      expiresAt: NOW + 90 * 24 * HOUR,
    });
  });

  it('is another text with another id each time', async () => {
    const key = await keyOf(secret);
    const address = newAddress(TOKEN, 'production', NOW);
    expect(newAddress(TOKEN, 'production', NOW).id).not.toBe(address.id);
    expect(await sealAddress(key, address)).not.toBe(await sealAddress(key, address));
  });

  it('does not open after a change of any byte, with another key, or without its prefix', async () => {
    const key = await keyOf(secret);
    const text = await sealAddress(key, newAddress(TOKEN, 'production', NOW));
    const bytes = Buffer.from(text.slice(3), 'base64url');
    for (let at = 0; at < bytes.length; at++) {
      const changed = Buffer.from(bytes);
      changed[at]! ^= 1;
      expect(await openAddress(key, `p1.${changed.toString('base64url')}`, NOW)).toBeNull();
    }
    expect(await openAddress(await keyOf(randomBytes(32).toString('base64')), text, NOW)).toBeNull();
    for (const bad of ['', 'p1.', 'p1.AAAA', 'p1.%%%', text.slice(3), `p2.${text.slice(3)}`]) {
      expect(await openAddress(key, bad, NOW)).toBeNull();
    }
  });

  it('ends after 90 days', async () => {
    const key = await keyOf(secret);
    const text = await sealAddress(key, newAddress(TOKEN, 'production', NOW));
    expect(await openAddress(key, text, NOW + ADDRESS_LIFE_MS - 1)).not.toBeNull();
    expect(await openAddress(key, text, NOW + ADDRESS_LIFE_MS)).toBeNull();
  });

  it('takes a key of 32 bytes in base64 only', async () => {
    const bytes = Buffer.alloc(32, 0xfb);
    expect(await importSealKey(`${bytes.toString('base64')}\n`)).not.toBeNull();
    expect(await importSealKey(bytes.toString('base64url'))).not.toBeNull();
    expect(await importSealKey(randomBytes(31).toString('base64'))).toBeNull();
    expect(await importSealKey('not a key!')).toBeNull();
  });
});

describe('the bodies', () => {
  const stream = (...chunks: (string | Uint8Array)[]) =>
    new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) {
          controller.enqueue(typeof chunk === 'string' ? new TextEncoder().encode(chunk) : chunk);
        }
        controller.close();
      },
    });

  it('reads JSON of at most 8 KiB, also from pieces that cut a letter', async () => {
    const bytes = new TextEncoder().encode('{"a":"é"}');
    expect(await readJson(stream(bytes.slice(0, 7), bytes.slice(7)))).toEqual({ a: 'é' });
    expect(await readJson(stream(`"${'x'.repeat(MAX_BODY_BYTES - 2)}"`))).toHaveLength(MAX_BODY_BYTES - 2);
    expect(await readJson(stream(`"${'x'.repeat(MAX_BODY_BYTES - 1)}"`))).toBeUndefined();
    expect(await readJson(stream('{"a":'))).toBeUndefined();
    expect(await readJson(stream(new Uint8Array([0x22, 0xff, 0x22])))).toBeUndefined();
    expect(await readJson(null)).toBeUndefined();
  });

  it('stops to read an endless body at the limit', async () => {
    let pulled = 0;
    let cancelled = false;
    const endless = new ReadableStream<Uint8Array>(
      {
        pull(controller) {
          pulled += 1024;
          controller.enqueue(new Uint8Array(1024).fill(0x20));
        },
        cancel() {
          cancelled = true;
        },
      },
      { highWaterMark: 0 },
    );
    expect(await readJson(endless)).toBeUndefined();
    expect(pulled).toBe(MAX_BODY_BYTES + 1024);
    expect(cancelled).toBe(true);
  });

  it('takes a register body with exactly its fields', () => {
    const good = { v: 1, token: TOKEN, environment: 'production' };
    expect(readRegister(good)).toEqual({ token: TOKEN, environment: 'production' });
    expect(readRegister({ ...good, token: TOKEN.toUpperCase() })?.token).toBe(TOKEN);
    for (const bad of [
      undefined,
      null,
      [],
      'text',
      { ...good, v: 2 },
      { token: TOKEN, environment: 'production' },
      { ...good, more: 1 },
      { v: 1, token: TOKEN },
      { v: 1, token: TOKEN, environment: 'production', toString: 1 },
      { v: 1, token: TOKEN, toString: 'production' },
      { ...good, environment: 'staging' },
      { ...good, token: 7 },
      { ...good, token: TOKEN.slice(2) },
      { ...good, token: `${TOKEN}a` },
      { ...good, token: `${TOKEN.slice(1)}/` },
      { ...good, token: 'ab'.repeat(257) },
    ]) {
      expect(readRegister(bad)).toBeNull();
    }
  });

  it('takes an end body with exactly its address', () => {
    expect(readUnregister({ v: 1, address: 'p1.x' })).toBe('p1.x');
    for (const bad of [{ v: 1 }, { v: 1, address: 1 }, { v: 1, address: 'p1.x', token: TOKEN }, { address: 'p1.x' }]) {
      expect(readUnregister(bad)).toBeNull();
    }
  });

  it('takes a send body with exactly its fields', () => {
    const good = show('p1.x');
    expect(readSend(good)).toEqual({ address: 'p1.x', op: 'show', urgent: true, tag: TAG, sealed: SEALED });
    expect(readSend({ ...good, op: 'clear', sealed: 's'.repeat(MAX_SEALED_CHARS) })).not.toBeNull();
    const { sealed: _, ...without } = good;
    for (const bad of [
      without,
      { ...good, title: 'My own words' },
      { ...good, v: '1' },
      { ...good, address: null },
      { ...good, op: 'say' },
      { ...good, urgent: 1 },
      { ...good, tag: TAG.slice(1) },
      { ...good, tag: `${TAG}T` },
      { ...good, tag: `${TAG.slice(1)}\n` },
      { ...good, sealed: '' },
      { ...good, sealed: 'a+b/' },
      { ...good, sealed: 'a=' },
      { ...good, sealed: 's'.repeat(MAX_SEALED_CHARS + 1) },
    ]) {
      expect(readSend(bad)).toBeNull();
    }
  });
});

describe('the payload', () => {
  const push = (op: SendBody['op'], urgent: boolean, sealed = SEALED): SendBody => ({
    address: 'p1.x',
    op,
    urgent,
    tag: TAG,
    sealed,
  });

  it('stays under 4,096 bytes with the longest sealed words', () => {
    const sizes = [push('show', true), push('show', false), push('clear', false)].map((one) =>
      Buffer.byteLength(apnsPayload({ ...one, sealed: 's'.repeat(MAX_SEALED_CHARS) })),
    );
    expect(Math.max(...sizes)).toBeLessThan(4096);
  });

  it.each([
    {
      name: 'a request',
      body: { op: 'show', urgent: true },
      hours: 12,
      aps: {
        alert: { title: 'Portato', body: 'Your computer needs you.' },
        'interruption-level': 'time-sensitive',
        sound: 'default',
        'mutable-content': 1,
      },
    },
    {
      name: 'an end',
      body: { op: 'show', urgent: false },
      hours: 24,
      aps: {
        alert: { title: 'Portato', body: 'Your computer has something for you.' },
        'interruption-level': 'active',
        'mutable-content': 1,
      },
    },
    {
      name: 'a clear',
      body: { op: 'clear', urgent: true },
      hours: 1,
      aps: {
        alert: { title: 'Portato', body: 'This no longer waits for you.' },
        'interruption-level': 'passive',
        'mutable-content': 1,
        'content-available': 1,
      },
    },
  ])('$name goes out as the design says', async ({ body, hours, aps }) => {
    const { calls, send, newPhone } = service();
    expect(await send(show(await newPhone(), body))).toMatchObject({ status: 200, body: { ok: true } });
    expect(calls).toHaveLength(1);
    const { url, init, headers, payload } = calls[0]!;
    expect(url).toBe(`https://api.push.apple.com/3/device/${TOKEN}`);
    expect(init.method).toBe('POST');
    expect(init.redirect).not.toBe('error');
    expect(payload).toEqual({ aps, p: SEALED });
    const { authorization, ...others } = headers;
    expect(others).toEqual({
      'apns-topic': 'ai.mlxnode.ios',
      'apns-push-type': 'alert',
      'apns-priority': '10',
      'apns-expiration': String(NOW / 1000 + hours * 3600),
      'apns-collapse-id': TAG,
      'content-type': 'application/json',
    });
    expect(claimsOf(authorization!)).toEqual({ alg: 'ES256', kid: 'PRODKEY123', iss: 'TEAM123456', iat: NOW / 1000 });
  });

  it('a sandbox address goes to the sandbox with the sandbox key', async () => {
    const { calls, send, newPhone } = service();
    await send(show(await newPhone('sandbox')));
    expect(calls[0]!.url).toBe(`https://api.sandbox.push.apple.com/3/device/${TOKEN}`);
    expect(claimsOf(calls[0]!.headers.authorization!).kid).toBe('SANDKEY123');
  });
});

describe('the provider token', () => {
  const signer = { p8: P8, keyId: 'PRODKEY123', teamId: 'TEAM123456' };

  it('reads the key with real line ends, with `\\n` as two characters and without its first and last line', async () => {
    for (const p8 of [
      P8,
      P8.replaceAll('\n', '\\n'),
      P8.replaceAll('\n', '\r\n'),
      P8.split('\n').slice(1, -2).join(''),
    ]) {
      const text = await new ProviderTokens().get({ ...signer, p8 }, NOW);
      expect(claimsOf(`bearer ${text}`).iat).toBe(NOW / 1000);
    }
    await expect(new ProviderTokens().get({ ...signer, p8: 'nonsense' }, NOW)).rejects.toThrow();
  });

  it('is kept for 45 minutes, for each key', async () => {
    const tokens = new ProviderTokens();
    const first = await tokens.get(signer, NOW);
    expect(await tokens.get(signer, NOW + 45 * MINUTE - 1)).toBe(first);
    expect(await tokens.get({ ...signer, keyId: 'SANDKEY123' }, NOW)).not.toBe(first);
    const second = await tokens.get(signer, NOW + 45 * MINUTE);
    expect(claimsOf(`bearer ${second}`).iat).toBe(NOW / 1000 + 45 * 60);
  });

  it('a late refusal of the old token keeps the new one', async () => {
    const tokens = new ProviderTokens();
    const old = await tokens.get(signer, NOW);
    tokens.drop(signer, old);
    const fresh = await tokens.get(signer, NOW);
    expect(fresh).not.toBe(old);
    tokens.drop(signer, old);
    expect(await tokens.get(signer, NOW)).toBe(fresh);
  });

  it.each(['ExpiredProviderToken', 'InvalidProviderToken'])('%s: signs again and tries once more', async (reason) => {
    const { answers, calls, send, newPhone } = service();
    const address = await newPhone();
    answers.push(apnsSays(403, reason));
    expect((await send(show(address))).status).toBe(200);
    expect(calls).toHaveLength(2);
    expect(calls[1]!.headers.authorization).not.toBe(calls[0]!.headers.authorization);
    expect(calls[1]!.payload).toEqual(calls[0]!.payload);

    answers.push(apnsSays(403, reason), apnsSays(403, reason));
    expect(await send(show(address))).toMatchObject({ status: 502, body: { error: 'apns' } });
    expect(calls).toHaveLength(4);
  });
});

describe('the answers of APNs', () => {
  it.each([
    [410, 'Unregistered', 410, 'gone'],
    [410, 'ExpiredToken', 410, 'gone'],
    [400, 'BadDeviceToken', 410, 'gone'],
    [400, 'DeviceTokenNotForTopic', 410, 'gone'],
    [429, 'TooManyRequests', 429, 'too_many'],
    [429, 'TooManyProviderTokenUpdates', 502, 'apns'],
    [400, 'BadTopic', 502, 'apns'],
    [403, 'Forbidden', 502, 'apns'],
    [413, 'PayloadTooLarge', 502, 'apns'],
    [500, 'InternalServerError', 502, 'apns'],
    [503, 'ServiceUnavailable', 502, 'apns'],
  ])('%i %s gives %i %s', async (status, reason, gives, error) => {
    const { answers, calls, send, newPhone } = service();
    const address = await newPhone();
    answers.push(apnsSays(status, reason));
    expect(await send(show(address))).toMatchObject({ status: gives, body: { error } });
    expect(calls).toHaveLength(1);
    if (gives === 502) expect(logged).toEqual([`push: APNs answered ${status} ${reason}`]);
  });

  it('a body that is not JSON does not hide the status', async () => {
    const { answers, send, newPhone } = service();
    const address = await newPhone();
    answers.push(new Response('<html>', { status: 410 }), new Response(null, { status: 302 }));
    expect((await send(show(address))).status).toBe(410);
    expect((await send(show(await newPhone()))).status).toBe(502);
  });

  it('a network failure gives 502, and its log does not name the phone', async () => {
    const { answers, send, newPhone } = service();
    const address = await newPhone();
    answers.push(new TypeError(`fetch failed: https://api.push.apple.com/3/device/${TOKEN}`));
    expect(await send(show(address))).toMatchObject({ status: 502, body: { error: 'apns' } });
    expect(logged).toEqual(['push: no answer from APNs (TypeError)']);
  });

  it('no answer in 8 seconds gives 502', async () => {
    const { deps, send, newPhone } = service();
    const address = await newPhone();
    const timer = new AbortController();
    const timeout = vi.spyOn(AbortSignal, 'timeout').mockReturnValue(timer.signal);
    deps.fetch = (_, init) =>
      new Promise((_resolve, reject) => {
        init.signal!.addEventListener('abort', () => reject(init.signal!.reason as Error));
        timer.abort(new DOMException('late', 'TimeoutError'));
      });
    expect((await send(show(address))).status).toBe(502);
    expect(timeout).toHaveBeenCalledWith(8000);
    expect(logged).toEqual(['push: no answer from APNs (TimeoutError)']);
  });
});

describe('the limits and the end', () => {
  const counts = (sqlite: DatabaseSync) =>
    sqlite.prepare('SELECT * FROM push_counts ORDER BY count').all() as { id: string; hour: number; count: number }[];
  const ended = (sqlite: DatabaseSync) => sqlite.prepare('SELECT * FROM push_ended ORDER BY id').all();
  const hour = Math.floor(NOW / HOUR);

  it('120 calls an hour for each phone, over all its addresses, and a new count in the next hour', async () => {
    const { clock, calls, send, newPhone, sqlite } = service();
    const addresses = [await newPhone(), await newPhone(), await newPhone()];
    const other = await newPhone('production', 'cd'.repeat(32));
    for (let sent = 0; sent < MAX_CALLS_PER_PHONE; sent++) {
      expect((await send(show(addresses[sent % 3]!))).status).toBe(200);
    }
    for (const address of [...addresses, await newPhone()]) {
      expect(await send(show(address))).toMatchObject({ status: 429, body: { error: 'too_many' } });
    }
    expect((await send(show(other))).status).toBe(200);
    expect(calls).toHaveLength(MAX_CALLS_PER_PHONE + 1);
    expect(counts(sqlite).map(({ count }) => count)).toEqual([1, 5, MAX_CALLS_PER_PHONE]);
    clock.now = NOW + 40 * MINUTE;
    expect((await send(show(addresses[0]!))).status).toBe(200);
  });

  it('60 new addresses an hour for each network, and the end of one is always free', async () => {
    const { caller, clock, register, newPhone } = service();
    const body = { v: 1, token: TOKEN, environment: 'production' };
    const address = await newPhone();
    for (let made = 1; made < MAX_ADDRESSES_PER_NETWORK; made++) expect((await register(body)).status).toBe(200);
    expect(await register(body)).toMatchObject({ status: 429, body: { error: 'too_many' } });
    expect((await register({ ...body, token: 'cd'.repeat(32) })).status).toBe(429);
    expect((await register({ v: 1, address }, 'DELETE')).status).toBe(200);
    caller.ip = '203.0.113.8';
    expect((await register(body)).status).toBe(200);
    caller.ip = IP;
    clock.now = NOW + 40 * MINUTE;
    expect((await register(body)).status).toBe(200);
  });

  it('an IPv6 network is its first 64 bits, however the address is written', () => {
    expect(networkOf('203.0.113.7')).toBe('203.0.113.7');
    expect(networkOf('2001:db8:1:2:aaaa:bbbb:cccc:dddd')).toBe('2001:db8:1:2');
    expect(networkOf('2001:db8:1:2::1')).toBe('2001:db8:1:2');
    expect(networkOf('2001:db8::1')).toBe('2001:db8:0:0');
    expect(networkOf('2001:db8::2:3:4:5:6')).toBe('2001:db8:0:2');
    expect(networkOf('::1')).toBe('0:0:0:0');
    expect(networkOf('2001:db8::')).toBe('2001:db8:0:0');
    expect(networkOf('')).toBe('');
  });

  it('keeps a hash that changes each hour, and neither the token nor the IP address', async () => {
    const { clock, send, newPhone, sqlite } = service();
    const address = await newPhone();
    await send(show(address));
    await send(show(address));
    const first = counts(sqlite);
    expect(first).toEqual([
      { id: expect.any(String), hour, count: 1 },
      { id: expect.any(String), hour, count: 2 },
    ]);
    expect(first.every(({ id }) => Buffer.from(id, 'base64url').length === 32)).toBe(true);
    expect(JSON.stringify(first)).not.toContain(TOKEN);
    expect(JSON.stringify(first)).not.toContain(IP);
    clock.now = NOW + HOUR;
    await send(show(address));
    const ids = new Set([...first, ...counts(sqlite)].map(({ id }) => id));
    expect(ids.size).toBe(3);

    const other = service({ ...SECRETS, PUSH_SEAL_KEY: randomBytes(32).toString('base64') });
    await other.newPhone();
    expect(ids.has(counts(other.sqlite)[0]!.id)).toBe(false);
    expect(await importCountKey('c2hvcnQ=')).toBeNull();
  });

  it('an ended address gives gone and asks APNs nothing, with and without an earlier push', async () => {
    const { calls, register, send, newPhone, sqlite } = service();
    const used = await newPhone();
    const unused = await newPhone();
    await send(show(used));
    expect(ended(sqlite)).toEqual([]);
    for (const address of [used, unused]) {
      expect(await register({ v: 1, address }, 'DELETE')).toMatchObject({ status: 200, body: { ok: true } });
      expect(await send(show(address))).toMatchObject({ status: 410, body: { error: 'gone' } });
      expect((await register({ v: 1, address }, 'DELETE')).status).toBe(200);
    }
    expect(calls).toHaveLength(1);
    const { id } = (await openAddress((await importSealKey(SECRETS.PUSH_SEAL_KEY!))!, used, NOW))!;
    expect(ended(sqlite)).toHaveLength(2);
    expect(ended(sqlite)).toContainEqual({ id, hour });
  });

  it('an address whose token APNs does not know ends, so APNs hears of it once', async () => {
    const { answers, calls, work, send, newPhone } = service();
    const address = await newPhone();
    const other = await newPhone();
    answers.push(apnsSays(400, 'BadDeviceToken'));
    for (let tries = 0; tries < 3; tries++) {
      expect(await send(show(address))).toMatchObject({ status: 410, body: { error: 'gone' } });
      await Promise.all(work);
    }
    expect(calls).toHaveLength(1);
    expect((await send(show(other))).status).toBe(200);
  });

  it('an address that expired or cannot be read is gone, and to end it is fine', async () => {
    const { clock, calls, register, send, newPhone, sqlite } = service();
    const address = await newPhone();
    clock.now = NOW + ADDRESS_LIFE_MS;
    for (const text of [address, 'p1.nonsense', '']) {
      expect(await send(show(text))).toMatchObject({ status: 410, body: { error: 'gone' } });
      expect(await register({ v: 1, address: text }, 'DELETE')).toMatchObject({ status: 200, body: { ok: true } });
    }
    expect(calls).toHaveLength(0);
    expect(ended(sqlite)).toEqual([]);
  });

  it('removes the counts of past hours and the ended addresses past their life, once an hour', async () => {
    const { db, clock, work, send, newPhone, sqlite } = service();
    const address = await newPhone();
    await Promise.all(work);
    await endAddress(db, 'old', NOW);
    await endAddress(db, 'young', NOW + HOUR);
    const ids = () => ended(sqlite).map((row) => (row as { id: string }).id);

    clock.now = NOW + HOUR;
    await send(show(address));
    await Promise.all(work);
    expect(counts(sqlite)).toEqual([{ id: expect.any(String), hour: hour + 1, count: 1 }]);

    // An address can be as young as the end of its row's hour.
    clock.now = NOW + 40 * MINUTE + ADDRESS_LIFE_MS - 1;
    await newPhone();
    await Promise.all(work);
    expect(ids()).toEqual(['old', 'young']);
    clock.now += 1;
    await newPhone();
    await Promise.all(work);
    expect(ids()).toEqual(['young']);
    await endAddress(db, 'old', NOW);
    await newPhone();
    await Promise.all(work);
    expect(ids()).toEqual(['old', 'young']);
    clock.now += HOUR;
    await newPhone();
    await Promise.all(work);
    expect(ids()).toEqual([]);
  });

  it('a database that fails gives 503, no push and no address', async () => {
    const { calls, work, register, send, newPhone, sqlite } = service();
    const address = await newPhone();
    await Promise.all(work);
    sqlite.exec('DROP TABLE push_ended; DROP TABLE push_counts');
    const unavailable = { status: 503, body: { error: 'unavailable' } };
    expect(await send(show(address))).toMatchObject(unavailable);
    expect(await register({ v: 1, address }, 'DELETE')).toMatchObject(unavailable);
    expect(await register({ v: 1, token: TOKEN, environment: 'production' })).toMatchObject(unavailable);
    expect(calls).toHaveLength(0);
    expect(logged).toEqual([
      'push: the database failed: no such table: push_ended',
      'push: the database failed: no such table: push_ended',
      'push: the database failed: no such table: push_counts',
    ]);
  });
});

describe('the routes', () => {
  it('a register call gives an address for 90 days', async () => {
    const { register } = service();
    const { status, body } = await register({ v: 1, token: TOKEN, environment: 'production' });
    expect(status).toBe(200);
    expect(Object.keys(body).sort()).toEqual(['address', 'expiresAt']);
    expect(body.expiresAt).toBe(NOW + 90 * 24 * HOUR);
  });

  it('bad bodies give 400', async () => {
    const { register, send } = service();
    const bad = { status: 400, body: { error: 'bad_request' } };
    expect(await register('{')).toMatchObject(bad);
    expect(await register({ v: 1 }, 'DELETE')).toMatchObject(bad);
    expect(await send({ ...show('p1.x'), words: 'mine' })).toMatchObject(bad);
    expect(await send(show('p1.x'.repeat(2048)))).toMatchObject(bad);
  });

  it('other methods give 405', async () => {
    const { register, send } = service();
    expect((await register('', 'GET')).response.headers.get('allow')).toBe('POST, DELETE');
    expect((await register('{}', 'PUT')).status).toBe(405);
    expect((await send('{}', 'DELETE')).response.headers.get('allow')).toBe('POST');
    expect((await send('', 'GET')).status).toBe(405);
  });

  it('no answer may be kept, and none names an origin', async () => {
    const { register, send, newPhone } = service();
    const address = await newPhone();
    const answers = [
      await register({ v: 1, token: TOKEN, environment: 'production' }),
      await register('', 'GET'),
      await send(show(address)),
      await send('{'),
    ];
    for (const { response } of answers) {
      expect(response.headers.get('cache-control')).toBe('no-store');
      expect(response.headers.has('access-control-allow-origin')).toBe(false);
    }
  });

  it.each(['PUSH_SEAL_KEY', 'APNS_TEAM_ID', 'APNS_KEY_P8', 'APNS_KEY_ID'] as const)(
    'without %s, register and send give 503 and never gone',
    async (name) => {
      const address = await service().newPhone();
      const { calls, register, send } = service({ ...SECRETS, [name]: undefined });
      const unavailable = { status: 503, body: { error: 'unavailable' } };
      expect(await register({ v: 1, token: TOKEN, environment: 'production' })).toMatchObject(unavailable);
      expect(await send(show(address))).toMatchObject(unavailable);
      expect(calls).toHaveLength(0);
    },
  );

  it('without the sandbox key only the sandbox gives 503', async () => {
    const address = await service().newPhone('sandbox');
    for (const name of ['APNS_SANDBOX_KEY_P8', 'APNS_SANDBOX_KEY_ID']) {
      const { register, send, newPhone } = service({ ...SECRETS, [name]: undefined });
      expect((await register({ v: 1, token: TOKEN, environment: 'sandbox' })).status).toBe(503);
      expect((await send(show(address))).status).toBe(503);
      expect((await send(show(await newPhone()))).status).toBe(200);
    }
  });

  it('a secret that cannot be read gives 503 and a log without the secret', async () => {
    const badSeal = service({ ...SECRETS, PUSH_SEAL_KEY: 'c2hvcnQ=' });
    expect((await badSeal.register({ v: 1, token: TOKEN, environment: 'production' })).status).toBe(503);
    const badKey = service({ ...SECRETS, APNS_KEY_P8: 'c2hvcnQ=' });
    expect((await badKey.send(show(await badKey.newPhone()))).status).toBe(503);
    expect(logged).toEqual([
      'push: PUSH_SEAL_KEY is not 32 bytes in base64',
      'push: the production key of APNs is not a .p8 key',
    ]);
  });
});
