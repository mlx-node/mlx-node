import { lookup as systemLookup } from 'node:dns/promises';
import { request as httpRequest, type ClientRequest, type RequestOptions } from 'node:http';
import { request as httpsRequest, type RequestOptions as HttpsRequestOptions } from 'node:https';
import { isIP } from 'node:net';

const BODY_LIMIT = 2 * 1024 * 1024;
const DIRECT_ACCEPT = 'text/html, application/xhtml+xml, text/plain, text/markdown';
const TEXT_TYPES = new Set([
  'text/html',
  'application/xhtml+xml',
  'text/plain',
  'text/markdown',
  'text/x-markdown',
  'application/markdown',
  'application/x-markdown',
]);
const CHARSETS: Readonly<Record<string, string>> = {
  ascii: 'windows-1252',
  cp1252: 'windows-1252',
  'iso-8859-1': 'windows-1252',
  latin1: 'windows-1252',
  'latin-1': 'windows-1252',
  'us-ascii': 'windows-1252',
  utf8: 'utf-8',
  'utf-8': 'utf-8',
  'windows-1252': 'windows-1252',
};

export type DirectAddress = { address: string; family: number };

export type DirectLookup = (hostname: string, options: { all: true; verbatim: boolean }) => Promise<DirectAddress[]>;

export interface DirectRequestOptions {
  url: URL;
  timeoutMs: number;
  /** Test DNS. Production calls omit this and use the system resolver. */
  lookup?: DirectLookup;
  /** Test-only dial mapping after public-address validation; lets a fake use a loopback fixture. */
  dialAddress?: string;
  /** Replaces the `Accept` header. */
  accept?: string;
  /** Media types read beside the usual text types. */
  types?: ReadonlySet<string>;
  /** Sent as `If-None-Match` and `If-Modified-Since`: values an earlier reply of the same address had. */
  validators?: { etag: string | null; lastModified: string | null };
  /** The reply gets {@link DirectHeaders}, also one that is a redirect or an error. */
  wantHeaders?: boolean;
  /** Without a charset in the header: the one the document names, and any encoding the platform can read. */
  sniffCharset?: boolean;
  /** Of a body over the limit the reply has the first part, with `isCut`. Without it such a body is a failure. */
  cut?: boolean;
  /** Aborted, the reply is `offline`. */
  signal?: AbortSignal;
}

/** The answer headers a caller may ask for. Null: not sent. */
export interface DirectHeaders {
  location: string | null;
  etag: string | null;
  lastModified: string | null;
  retryAfter: string | null;
  /** A server that packs the body although `identity` was asked for: the text is then not readable. */
  contentEncoding: string | null;
}

export type DirectTextReply =
  | { kind: 'response'; status: number; text: string; contentType: string; headers?: DirectHeaders; isCut?: true }
  | { kind: 'failed'; code: 'timeout' | 'offline' | 'provider-error' | 'blocked' };

function ipv4Blocked(address: string): boolean {
  const parts = address.split('.').map(Number);
  const [a = 0, b = 0, c = 0, d = 0] = parts;
  if (parts.length !== 4 || parts.some((part) => !Number.isInteger(part) || part < 0 || part > 255)) return true;
  return (
    a === 0 ||
    a === 10 ||
    a === 127 ||
    a >= 224 ||
    (a === 100 && b >= 64 && b <= 127) ||
    (a === 169 && b === 254) ||
    (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && b === 0 && c === 0) ||
    (a === 192 && b === 0 && c === 2) ||
    (a === 192 && b === 31 && c === 196) ||
    (a === 192 && b === 52 && c === 193) ||
    (a === 192 && b === 88 && c === 99) ||
    (a === 192 && b === 168) ||
    (a === 192 && b === 175 && c === 48) ||
    (a === 198 && (b === 18 || b === 19)) ||
    (a === 198 && b === 51 && c === 100) ||
    (a === 203 && b === 0 && c === 113) ||
    (a === 255 && b === 255 && c === 255 && d === 255)
  );
}

function ipv6Words(address: string): number[] | null {
  let text = address.toLowerCase().split('%', 1)[0]!;
  if (text.startsWith('[') && text.endsWith(']')) text = text.slice(1, -1);
  const halves = text.split('::');
  if (halves.length > 2) return null;
  const left = halves[0] === '' ? [] : halves[0]!.split(':');
  const right = halves.length === 1 || halves[1] === '' ? [] : halves[1]!.split(':');
  const dotted = right.at(-1) ?? left.at(-1);
  if (dotted?.includes('.')) {
    if (isIP(dotted) !== 4) return null;
    const quad = dotted.split('.').map(Number);
    const pair = [((quad[0]! << 8) | quad[1]!).toString(16), ((quad[2]! << 8) | quad[3]!).toString(16)];
    if (right.length > 0) right.splice(-1, 1, ...pair);
    else left.splice(-1, 1, ...pair);
  }
  const omitted = halves.length === 2 ? 8 - left.length - right.length : 0;
  if (omitted < 0 || (halves.length === 1 && left.length !== 8)) return null;
  const words = [...left, ...Array.from({ length: omitted }, () => '0'), ...right].map((part) =>
    /^[0-9a-f]{1,4}$/.test(part) ? Number.parseInt(part, 16) : -1,
  );
  return words.length === 8 && words.every((word) => word >= 0) ? words : null;
}

/** Includes IPv4-compatible, mapped, translated, NAT64 and 6to4 embedded addresses. */
function ipv6Blocked(address: string): boolean {
  const words = ipv6Words(address);
  if (words === null) return true;
  const bytes = words.flatMap((word) => [word >> 8, word & 0xff]);
  const first = bytes[0]!;
  const embedded = [bytes[12]!, bytes[13]!, bytes[14]!, bytes[15]!].join('.');
  if (words.slice(0, 6).every((word) => word === 0)) return true;
  if (words.slice(0, 5).every((word) => word === 0) && words[5] === 0xffff) return ipv4Blocked(embedded);
  if (
    words[0] === 0x64 &&
    words[1] === 0xff9b &&
    (words[2] === 1 || (words[2] === 0 && words[3] === 0 && words[4] === 0 && words[5] === 0))
  ) {
    return ipv4Blocked(embedded);
  }
  if (words[0] === 0x2002) return ipv4Blocked([bytes[2]!, bytes[3]!, bytes[4]!, bytes[5]!].join('.'));
  return (
    words[0] === 0x100 ||
    first === 0xff ||
    (first & 0xfe) === 0xfc ||
    (first === 0xfe && (bytes[1]! & 0xc0) === 0x80) ||
    (first === 0xfe && (bytes[1]! & 0xc0) === 0xc0) ||
    (words[0] === 0x2001 && words[1] === 0) ||
    (words[0] === 0x2001 && words[1] === 0xdb8) ||
    (words[0] === 0x2001 && words[1] === 0x10) ||
    (words[0] === 0x2001 && words[1] === 0x2) ||
    (words[0] === 0x2001 && words[1] === 0x20)
  );
}

export function publicAddress(address: string): boolean {
  const family = isIP(address);
  if (family === 4) return !ipv4Blocked(address);
  if (family === 6) return !ipv6Blocked(address);
  return false;
}

/**
 * What a proxy program on this computer (Surge, Clash) answers for every name: an address of 198.18.0.0/15. It looks the
 * name up itself, so nothing here can see whether the name leads to a private address.
 */
export function proxyAddress(address: string): boolean {
  return isIP(address) === 4 && (address.startsWith('198.18.') || address.startsWith('198.19.'));
}

function responseType(header: string | string[] | undefined): {
  contentType: string;
  mime: string;
  charset: string;
  /** The charset as the header names it. */
  named: string | null;
} {
  const contentType = (Array.isArray(header) ? header[0] : header)?.trim() ?? '';
  const mime = contentType.split(';', 1)[0]!.trim().toLowerCase();
  const charset = /(?:^|;)\s*charset\s*=\s*(["']?)([a-z0-9._-]+)\1(?:\s*;|\s*$)/i.exec(contentType)?.[2];
  return { contentType, mime, charset: CHARSETS[charset?.toLowerCase() ?? ''] ?? 'utf-8', named: charset ?? null };
}

function readable(mime: string, more: ReadonlySet<string> | undefined): boolean {
  return TEXT_TYPES.has(mime) || more?.has(mime) === true;
}

function requestHeaders(request: Pick<DirectRequestOptions, 'accept' | 'validators'>): Record<string, string> {
  const headers: Record<string, string> = {
    Accept: request.accept ?? DIRECT_ACCEPT,
    'Accept-Encoding': 'identity',
    'User-Agent': 'mlx-node',
  };
  const { etag = null, lastModified = null } = request.validators ?? {};
  if (etag !== null) headers['If-None-Match'] = etag;
  if (lastModified !== null) headers['If-Modified-Since'] = lastModified;
  return headers;
}

/** `{headers}` for the reply when the caller asked for it, else nothing: the reply of every other caller stays as it is. */
function replyHeaders(
  request: Pick<DirectRequestOptions, 'wantHeaders'>,
  read: (name: string) => string | null | undefined,
): { headers?: DirectHeaders } {
  if (request.wantHeaders !== true) return {};
  return {
    headers: {
      location: read('location') ?? null,
      etag: read('etag') ?? null,
      lastModified: read('last-modified') ?? null,
      retryAfter: read('retry-after') ?? null,
      contentEncoding: read('content-encoding') ?? null,
    },
  };
}

/** How far into a document its own charset is looked for, as a browser does. */
const CHARSET_HEAD_BYTES = 1024;

/** The charset of a byte order mark, an XML declaration or a `meta` tag; null when the document names none. */
function documentCharset(data: Buffer): string | null {
  if (data[0] === 0xef && data[1] === 0xbb && data[2] === 0xbf) return 'utf-8';
  if (data[0] === 0xff && data[1] === 0xfe) return 'utf-16le';
  if (data[0] === 0xfe && data[1] === 0xff) return 'utf-16be';
  const head = data.subarray(0, CHARSET_HEAD_BYTES).toString('latin1');
  const named =
    /<\?xml[^>]{0,200}?encoding\s{0,9}=\s{0,9}["']([\w.:-]{1,40})/i.exec(head)?.[1] ??
    /<meta[^>]{0,200}?charset\s{0,9}=\s{0,9}["']?([\w.:-]{1,40})/i.exec(head)?.[1] ??
    null;
  // A document that could be read this far is not in UTF-16, whatever it says.
  return named?.toLowerCase().startsWith('utf-16') === true ? 'utf-8' : named;
}

function bodyText(data: Buffer, type: ReturnType<typeof responseType>, sniff: boolean | undefined): string {
  if (sniff !== true) return decode(data, type.charset);
  const named = type.named ?? documentCharset(data);
  if (named === null) return decode(data, type.charset);
  return decode(data, CHARSETS[named.toLowerCase()] ?? named);
}

function decode(data: Buffer, charset: string): string {
  try {
    return new TextDecoder(charset).decode(data);
  } catch {
    return data.toString('utf8');
  }
}

function portOf(url: URL): number | undefined {
  return url.port === '' ? undefined : Number(url.port);
}

function socketAddress(socket: { remoteAddress?: string }): string {
  return socket.remoteAddress ?? '';
}

interface Resolved {
  addresses: DirectAddress[];
  /** The addresses are those of a proxy program. */
  byProxy: boolean;
}

/** The addresses a socket may go to, or null. */
async function resolvedAddresses(hostname: string, lookup: DirectLookup): Promise<Resolved | null> {
  const addresses = await lookup(hostname, { all: true, verbatim: true });
  if (addresses.length === 0 || addresses.some(({ address, family }) => family !== isIP(address))) return null;
  const proxy = addresses.filter(({ address }) => proxyAddress(address));
  if (proxy.length > 0) return isIP(hostname) === 0 ? { addresses: proxy, byProxy: true } : null;
  return addresses.every(({ address }) => publicAddress(address)) ? { addresses, byProxy: false } : null;
}

/**
 * Behind a proxy program only the certificate of the name proves that the page is not one of the local network, so such a
 * page is read over https. Null: this address has no https form.
 */
function certified(url: URL): URL | null {
  if (url.protocol === 'https:') return url;
  if (url.port !== '') return null;
  const secure = new URL(url);
  secure.protocol = 'https:';
  return secure;
}

function addressKey(address: string): string | null {
  const family = isIP(address);
  if (family === 4) return `4:${address}`;
  const words = family === 6 ? ipv6Words(address) : null;
  if (words === null) return null;
  if (words.slice(0, 5).every((word) => word === 0) && words[5] === 0xffff) {
    return `4:${[words[6]! >> 8, words[6]! & 0xff, words[7]! >> 8, words[7]! & 0xff].join('.')}`;
  }
  return `6:${words.map((word) => word.toString(16).padStart(4, '0')).join(':')}`;
}

function sameAddress(a: string, b: string): boolean {
  const left = addressKey(a);
  return left !== null && left === addressKey(b);
}

function loopbackAddress(address: string): boolean {
  const key = addressKey(address);
  return key === '6:0000:0000:0000:0000:0000:0000:0000:0001' || (key?.startsWith('4:127.') ?? false);
}

/** DNS is resolved and checked in full before a socket is created; the socket is pinned to those answers. */
export async function nodeDirectText(request: DirectRequestOptions): Promise<DirectTextReply> {
  let timeout: NodeJS.Timeout | undefined;
  const deadline = Date.now() + Math.max(0, request.timeoutMs);
  const remaining = (): number => Math.max(0, deadline - Date.now());
  try {
    const hostname = request.url.hostname.startsWith('[')
      ? request.url.hostname.slice(1, -1)
      : request.url.hostname.replace(/\.$/, '');
    if (hostname === '') return { kind: 'failed', code: 'blocked' };
    let resolved: Resolved | null;
    let dnsTimer: NodeJS.Timeout | undefined;
    let dnsTimedOut = false;
    try {
      resolved = await Promise.race([
        resolvedAddresses(hostname, request.lookup ?? systemLookup),
        new Promise<null>((resolve) => {
          dnsTimer = setTimeout(() => {
            dnsTimedOut = true;
            resolve(null);
          }, remaining());
        }),
      ]);
      if (resolved === null) return { kind: 'failed', code: dnsTimedOut ? 'timeout' : 'blocked' };
    } catch {
      return { kind: 'failed', code: 'offline' };
    } finally {
      clearTimeout(dnsTimer);
    }
    const { addresses, byProxy } = resolved;
    const url = byProxy ? certified(request.url) : request.url;
    if (url === null) return { kind: 'failed', code: 'blocked' };
    if (request.dialAddress !== undefined && !loopbackAddress(request.dialAddress)) {
      return { kind: 'failed', code: 'blocked' };
    }
    return await new Promise<DirectTextReply>((resolve) => {
      let done = false;
      let timedOut = false;
      let req: ClientRequest;
      let incoming: import('node:http').IncomingMessage | undefined;
      const abort = (): void => finish({ kind: 'failed', code: 'offline' });
      const finish = (reply: DirectTextReply): void => {
        if (done) return;
        done = true;
        clearTimeout(timeout);
        request.signal?.removeEventListener('abort', abort);
        incoming?.destroy();
        req.destroy();
        resolve(reply);
      };
      const pinnedLookup: RequestOptions['lookup'] = (_host, options, callback) => {
        const pinned =
          request.dialAddress === undefined
            ? addresses
            : [{ address: request.dialAddress, family: isIP(request.dialAddress) }];
        if (typeof options === 'object' && options.all === true) callback(null, pinned);
        else callback(null, pinned[0]!.address, pinned[0]!.family);
      };
      const options: HttpsRequestOptions = {
        protocol: url.protocol,
        hostname,
        port: portOf(url),
        method: 'GET',
        path: `${url.pathname}${url.search}`,
        agent: false,
        headers: requestHeaders(request),
        lookup: pinnedLookup,
        servername: hostname,
        // Nothing else proves the page here, so no setting of the environment may switch the check off.
        ...(byProxy ? { rejectUnauthorized: true } : {}),
      };
      try {
        req = (url.protocol === 'https:' ? httpsRequest : httpRequest)(options);
      } catch {
        resolve({ kind: 'failed', code: 'offline' });
        return;
      }
      timeout = setTimeout(() => {
        timedOut = true;
        finish({ kind: 'failed', code: 'timeout' });
      }, remaining());
      request.signal?.addEventListener('abort', abort, { once: true });
      req.on('socket', (socket) => {
        const verifyPeer = (): void => {
          const remote = socketAddress(socket);
          const valid =
            remote === '' ||
            (request.dialAddress !== undefined
              ? sameAddress(remote, request.dialAddress)
              : addresses.some(({ address }) => sameAddress(remote, address)) && (byProxy || publicAddress(remote)));
          if (!valid) finish({ kind: 'failed', code: 'blocked' });
        };
        verifyPeer();
        socket.on('connect', verifyPeer);
        socket.on('secureConnect', verifyPeer);
      });
      req.on('response', (response) => {
        incoming = response;
        const status = response.statusCode ?? 0;
        const type = responseType(response.headers['content-type']);
        const more = replyHeaders(request, (name) => {
          const value = response.headers[name];
          return Array.isArray(value) ? value[0] : value;
        });
        if (status >= 300 && status < 400) {
          finish({ kind: 'response', status, text: '', contentType: type.contentType, ...more });
          return;
        }
        if (status >= 200 && status < 300 && !readable(type.mime, request.types)) {
          finish({ kind: 'response', status, text: '', contentType: type.contentType, ...more });
          return;
        }
        const declared = Number(response.headers['content-length']);
        if (request.cut !== true && Number.isFinite(declared) && declared > BODY_LIMIT) {
          finish({ kind: 'failed', code: 'provider-error' });
          return;
        }
        const chunks: Buffer[] = [];
        let size = 0;
        const read = (isCut: boolean): void =>
          finish({
            kind: 'response',
            status,
            text:
              status >= 200 && status < 300
                ? bodyText(Buffer.concat(chunks, Math.min(size, BODY_LIMIT)), type, request.sniffCharset)
                : '',
            contentType: type.contentType,
            ...(isCut ? { isCut } : {}),
            ...more,
          });
        response.on('data', (chunk: Buffer | string) => {
          const data = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          size += data.byteLength;
          chunks.push(data);
          if (size <= BODY_LIMIT) return;
          if (request.cut === true) read(true);
          else finish({ kind: 'failed', code: 'provider-error' });
        });
        response.on('end', () => read(false));
        response.on('aborted', () => finish({ kind: 'failed', code: timedOut ? 'timeout' : 'offline' }));
        response.on('error', () => finish({ kind: 'failed', code: timedOut ? 'timeout' : 'offline' }));
      });
      req.on('error', () => finish({ kind: 'failed', code: timedOut ? 'timeout' : 'offline' }));
      if (request.signal?.aborted === true) abort();
      else req.end();
    });
  } catch {
    return { kind: 'failed', code: 'offline' };
  } finally {
    clearTimeout(timeout);
  }
}

/** An explicit test-only WHATWG-fetch path used by adapter fakes. */
export async function fetchDirectText(
  request: Omit<DirectRequestOptions, 'lookup' | 'dialAddress'> & { fetch: typeof fetch },
): Promise<DirectTextReply> {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, request.timeoutMs);
  const abort = (): void => controller.abort();
  if (request.signal?.aborted === true) abort();
  request.signal?.addEventListener('abort', abort, { once: true });
  try {
    let response: Response;
    try {
      response = await request.fetch(request.url, {
        method: 'GET',
        headers: requestHeaders(request),
        redirect: 'manual',
        signal: controller.signal,
      });
    } catch {
      return { kind: 'failed', code: timedOut ? 'timeout' : 'offline' };
    }
    const type = responseType(response.headers.get('content-type') ?? undefined);
    const more = replyHeaders(request, (name) => response.headers.get(name));
    if (response.type === 'opaqueredirect' || (response.status >= 300 && response.status < 400)) {
      controller.abort();
      return { kind: 'response', status: response.status, text: '', contentType: type.contentType, ...more };
    }
    if (response.status >= 200 && response.status < 300 && !readable(type.mime, request.types)) {
      controller.abort();
      return { kind: 'response', status: response.status, text: '', contentType: type.contentType, ...more };
    }
    if (response.body === null) {
      return { kind: 'response', status: response.status, text: '', contentType: type.contentType, ...more };
    }
    const reader = response.body.getReader();
    const parts: Uint8Array[] = [];
    let size = 0;
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        size += value.byteLength;
        parts.push(value);
        if (size <= BODY_LIMIT) continue;
        await reader.cancel().catch(() => {});
        if (request.cut !== true) return { kind: 'failed', code: 'provider-error' };
        break;
      }
    } catch {
      return { kind: 'failed', code: timedOut ? 'timeout' : 'offline' };
    }
    return {
      kind: 'response',
      status: response.status,
      text:
        response.status >= 200 && response.status < 300
          ? bodyText(Buffer.concat(parts, Math.min(size, BODY_LIMIT)), type, request.sniffCharset)
          : '',
      contentType: type.contentType,
      ...(size > BODY_LIMIT ? { isCut: true } : {}),
      ...more,
    };
  } catch {
    return { kind: 'failed', code: timedOut ? 'timeout' : 'offline' };
  } finally {
    clearTimeout(timer);
    request.signal?.removeEventListener('abort', abort);
  }
}
