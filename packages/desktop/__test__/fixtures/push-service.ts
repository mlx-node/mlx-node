/**
 * The push service of docs/notifications.md on loopback, without Apple: it checks a call as the real one does and
 * hands over what would go to APNs. Its addresses are plain, so a restarted service still knows the ones it gave out.
 */

import { randomUUID } from 'node:crypto';
import http from 'node:http';

const ADDRESS_LIFE_MS = 90 * 24 * 3_600_000;
const ADDRESS_PREFIX = 'p1.';
const MAX_BODY_BYTES = 8 * 1024;
const TAG_CHARS = 32;
const MAX_SEALED_CHARS = 3_000;
const HEX_DIGITS = '0123456789abcdefABCDEF';

const LOOKS = {
  request: { body: 'Your computer needs you.', level: 'time-sensitive' },
  end: { body: 'Your computer has something for you.', level: 'active' },
  clear: { body: 'This no longer waits for you.', level: 'passive' },
} as const;

export interface FakePush {
  op: 'show' | 'clear';
  urgent: boolean;
  /** The words that the service chose, which Apple sees too. */
  title: string;
  body: string;
  /** The body of the APNs request. */
  payload: Record<string, unknown>;
}

export interface FakePushService {
  url: string;
  /** The next send answers 410. */
  goneNext(): void;
  close(): Promise<void>;
}

function pushOf(op: FakePush['op'], urgent: boolean, sealed: string): FakePush {
  const look = LOOKS[op === 'clear' ? 'clear' : urgent ? 'request' : 'end'];
  const title = 'Portato';
  return {
    op,
    urgent,
    title,
    body: look.body,
    payload: {
      aps: {
        alert: { title, body: look.body },
        'interruption-level': look.level,
        'mutable-content': 1,
        ...(look === LOOKS.request ? { sound: 'default' } : {}),
        ...(look === LOOKS.clear ? { 'content-available': 1 } : {}),
      },
      p: sealed,
    },
  };
}

async function readBody(req: http.IncomingMessage): Promise<Record<string, unknown> | null> {
  const chunks: Buffer[] = [];
  let bytes = 0;
  for await (const chunk of req as AsyncIterable<Buffer>) {
    bytes += chunk.length;
    if (bytes > MAX_BODY_BYTES) return null;
    chunks.push(chunk);
  }
  try {
    const value: unknown = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    return typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function hasExactly(body: Record<string, unknown>, fields: readonly string[]): boolean {
  return body.v === 1 && Object.keys(body).length === fields.length + 1 && fields.every((name) => name in body);
}

function isDeviceToken(value: unknown): boolean {
  if (typeof value !== 'string' || value.length < 64 || value.length > 512) return false;
  for (const char of value) {
    if (!HEX_DIGITS.includes(char)) return false;
  }
  return true;
}

function isText(value: unknown, minChars: number, maxChars: number): value is string {
  return typeof value === 'string' && value.length >= minChars && value.length <= maxChars;
}

function isLiveAddress(address: string): boolean {
  if (!address.startsWith(ADDRESS_PREFIX)) return false;
  try {
    const text = Buffer.from(address.slice(ADDRESS_PREFIX.length), 'base64url').toString('utf8');
    const { expiresAt } = JSON.parse(text) as { expiresAt?: unknown };
    return typeof expiresAt === 'number' && Date.now() < expiresAt;
  } catch {
    return false;
  }
}

export async function startFakePushService(port: number, onPush: (push: FakePush) => void): Promise<FakePushService> {
  const ended = new Set<string>();
  let gone = false;

  const answer = async (req: http.IncomingMessage): Promise<[number, Record<string, unknown>]> => {
    const route = `${req.method ?? ''} ${req.url ?? ''}`;
    const body = await readBody(req);
    const bad: [number, Record<string, unknown>] = [400, { error: 'bad_request' }];
    if (body === null) return bad;
    switch (route) {
      case 'POST /push/register': {
        const { token, environment } = body;
        if (!hasExactly(body, ['token', 'environment']) || !isDeviceToken(token)) return bad;
        if (environment !== 'production' && environment !== 'sandbox') return bad;
        const expiresAt = Date.now() + ADDRESS_LIFE_MS;
        const text = JSON.stringify({ id: randomUUID(), environment, expiresAt });
        return [200, { address: ADDRESS_PREFIX + Buffer.from(text).toString('base64url'), expiresAt }];
      }
      case 'DELETE /push/register':
        if (!hasExactly(body, ['address']) || typeof body.address !== 'string') return bad;
        ended.add(body.address);
        return [200, { ok: true }];
      case 'POST /push/send': {
        const { address, op, urgent, tag, sealed } = body;
        if (!hasExactly(body, ['address', 'op', 'urgent', 'tag', 'sealed'])) return bad;
        if (typeof address !== 'string' || !isText(tag, TAG_CHARS, TAG_CHARS)) return bad;
        if (!isText(sealed, 1, MAX_SEALED_CHARS)) return bad;
        if ((op !== 'show' && op !== 'clear') || typeof urgent !== 'boolean') return bad;
        if (gone || ended.has(address) || !isLiveAddress(address)) {
          gone = false;
          return [410, { error: 'gone' }];
        }
        onPush(pushOf(op, urgent, sealed));
        return [200, { ok: true }];
      }
      default:
        return [405, { error: 'method_not_allowed' }];
    }
  };

  const server = http.createServer((req, res) => {
    void answer(req).then(
      ([status, body]) => {
        res.writeHead(status, { 'content-type': 'application/json' });
        res.end(JSON.stringify(body));
      },
      () => res.destroy(),
    );
  });
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, '127.0.0.1', resolve);
  });
  return {
    url: `http://127.0.0.1:${String(port)}`,
    goneNext: () => {
      gone = true;
    },
    close: () =>
      new Promise((resolve) => {
        server.close(() => resolve());
        server.closeAllConnections();
      }),
  };
}
