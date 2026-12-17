/**
 * Relay addresses. A relay lives at `https://<script>.<subdomain>.workers.dev`; the "Cloudflare address" a host
 * shares adds the client access key as a fragment (`/#k=<key>`), which a browser never sends to a server.
 */

import { randomBytes } from 'node:crypto';

/** Lets a relay be a local `http://localhost:<port>` (a `wrangler dev` relay). Never on in a release. */
export const RELAY_INSECURE_ENV = 'MLX_REMOTE_RELAY_ALLOW_INSECURE';

/** 32 random bytes as base64url without padding. */
export const RELAY_KEY_CHARS = 43;

const WORKERS_DEV_SUFFIX = '.workers.dev';
const KEY_FRAGMENT_PREFIX = 'k=';
const MAX_ADDRESS_CHARS = 512;
const LOCAL_HOSTS: readonly string[] = ['localhost', '127.0.0.1', '[::1]'];

export interface RelayEndpoint {
  /** The relay origin, e.g. `https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev`. */
  url: string;
  accessKey: string;
}

export interface RelayUrlParts {
  /** The normalized origin. */
  url: string;
  host: string;
  port: number;
  secure: boolean;
}

export function allowInsecureRelay(env: NodeJS.ProcessEnv = process.env): boolean {
  return env[RELAY_INSECURE_ENV] === '1';
}

export function newRelayKey(): string {
  return randomBytes(32).toString('base64url');
}

export function isBase64UrlChar(code: number): boolean {
  return (
    (code >= 0x30 && code <= 0x39) ||
    (code >= 0x41 && code <= 0x5a) ||
    (code >= 0x61 && code <= 0x7a) ||
    code === 0x2d ||
    code === 0x5f
  );
}

export function isRelayKey(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== RELAY_KEY_CHARS) return false;
  for (let i = 0; i < value.length; i += 1) {
    if (!isBase64UrlChar(value.charCodeAt(i))) return false;
  }
  return true;
}

function isDnsLabel(label: string): boolean {
  if (label.length === 0 || label.length > 63) return false;
  for (let i = 0; i < label.length; i += 1) {
    const code = label.charCodeAt(i);
    const alnum = (code >= 0x30 && code <= 0x39) || (code >= 0x61 && code <= 0x7a);
    if (!alnum && !(code === 0x2d && i > 0 && i < label.length - 1)) return false;
  }
  return true;
}

/** `<script>.<subdomain>.workers.dev`, lowercase. */
function isWorkersDevHost(host: string): boolean {
  if (!host.endsWith(WORKERS_DEV_SUFFIX)) return false;
  const labels = host.slice(0, -WORKERS_DEV_SUFFIX.length).split('.');
  return labels.length === 2 && labels.every(isDnsLabel);
}

/** The origin of a relay URL, or null unless it is a workers.dev https origin (or a local dev relay when allowed). */
export function parseRelayUrl(text: unknown, allowInsecure: boolean): RelayUrlParts | null {
  if (typeof text !== 'string' || text.length === 0 || text.length > MAX_ADDRESS_CHARS) return null;
  let parsed: URL;
  try {
    parsed = new URL(text);
  } catch {
    return null;
  }
  if (parsed.username !== '' || parsed.password !== '' || parsed.search !== '' || parsed.hash !== '') return null;
  if (parsed.pathname !== '/' && parsed.pathname !== '') return null;
  const host = parsed.hostname.toLowerCase();
  if (parsed.protocol === 'https:') {
    if (!isWorkersDevHost(host) || (parsed.port !== '' && parsed.port !== '443')) return null;
    return { url: `https://${host}`, host, port: 443, secure: true };
  }
  if (parsed.protocol === 'http:' && allowInsecure && LOCAL_HOSTS.includes(host)) {
    const port = parsed.port === '' ? 80 : Number(parsed.port);
    const bare = host.startsWith('[') ? host.slice(1, -1) : host;
    return { url: `http://${host}${parsed.port === '' ? '' : `:${parsed.port}`}`, host: bare, port, secure: false };
  }
  return null;
}

/** A Cloudflare address (`<relay origin>/#k=<access key>`), or null. */
export function parseCloudflareAddress(text: unknown, allowInsecure: boolean): RelayEndpoint | null {
  if (typeof text !== 'string') return null;
  const trimmed = text.trim();
  if (trimmed.length === 0 || trimmed.length > MAX_ADDRESS_CHARS) return null;
  const hashAt = trimmed.indexOf('#');
  if (hashAt === -1) return null;
  const fragment = trimmed.slice(hashAt + 1);
  if (!fragment.startsWith(KEY_FRAGMENT_PREFIX)) return null;
  const accessKey = fragment.slice(KEY_FRAGMENT_PREFIX.length);
  if (!isRelayKey(accessKey)) return null;
  const relay = parseRelayUrl(trimmed.slice(0, hashAt), allowInsecure);
  return relay === null ? null : { url: relay.url, accessKey };
}

export function formatCloudflareAddress(endpoint: RelayEndpoint): string {
  return `${endpoint.url}/#${KEY_FRAGMENT_PREFIX}${endpoint.accessKey}`;
}

/** The relay's host name for the UI, e.g. `portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev`. */
export function relayHostName(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}
