/**
 * One read of a public address from this computer, under the address rules of `web_fetch`: redirects are followed by
 * hand and each target is checked again, one read at a time goes to one host, and a site that asked to be left alone
 * is not asked again before its time.
 */

import type { DirectRequestOptions } from '../../chat/web/direct-transport.js';
import type { HttpTextReply } from '../../chat/web/http.js';
import { fetchAllowed, forwardedAddress } from '../../chat/web/url-policy.js';
import { type Failed, failed, siteFailure, statusReason, stopped } from './failure.js';

export const MAX_REDIRECTS = 5;
const REDIRECTS: ReadonlySet<number> = new Set([301, 302, 303, 307, 308]);
const DAY_MS = 86_400_000;
/** What a site may ask for with `Retry-After`: at least the shortest interval of a page, at most a week. */
const MIN_WAIT_MS = 15 * 60_000;
const MAX_WAIT_MS = 7 * DAY_MS;
const MAX_HOLDS = 200;
const VALIDATOR_CHARS = 300;

/** What the server gave to ask "did it change?" next time, and the address that gave it. */
export interface Validators {
  url: string;
  etag: string | null;
  lastModified: string | null;
}

export interface SiteText {
  type: 'text';
  /** The address after its redirects. */
  url: string;
  text: string;
  contentType: string;
  /** The text is the first part of one that is too big to read whole. */
  isCut: boolean;
  validators: Validators;
}

export interface ReadRequest {
  address: string;
  timeoutMs: number;
  signal: AbortSignal;
  accept?: string;
  types?: ReadonlySet<string>;
  known?: Validators | null;
}

export type DirectRequest = (request: DirectRequestOptions) => Promise<HttpTextReply>;

export interface SiteReaderOptions {
  request: DirectRequest;
  now: () => number;
  /** This computer is on the internet. Tells "you are offline" from "the site does not answer". */
  online: () => Promise<boolean>;
}

export class SiteReader {
  private readonly options: SiteReaderOptions;
  /** The end of the last read of each host. */
  private readonly lines = new Map<string, Promise<unknown>>();
  /** A host or an address, and the failure that holds until its `retryAt`. */
  private readonly holds = new Map<string, Failed>();

  constructor(options: SiteReaderOptions) {
    this.options = options;
  }

  /** `unchanged`: the server says that the text is the one `known` came with. */
  async read(request: ReadRequest): Promise<SiteText | { type: 'unchanged' } | Failed> {
    const start = forwardedAddress(request.address);
    if (!fetchAllowed(start)) return siteFailure('blocked');
    const host = new URL(start).hostname;
    const turn = (this.lines.get(host) ?? Promise.resolve()).then(() => this.follow(start, request));
    const settled = turn.catch(() => {});
    this.lines.set(host, settled);
    try {
      return await turn;
    } finally {
      if (this.lines.get(host) === settled) this.lines.delete(host);
    }
  }

  private async follow(start: string, request: ReadRequest): Promise<SiteText | { type: 'unchanged' } | Failed> {
    const deadline = performance.now() + request.timeoutMs;
    let url = start;
    for (let step = 0; step <= MAX_REDIRECTS; step++) {
      if (request.signal.aborted) return stopped();
      const held = this.held(url);
      if (held !== null) return held;
      const left = deadline - performance.now();
      if (left <= 0) return siteFailure('timeout');
      const known = request.known?.url === url ? request.known : undefined;
      const reply = await this.options.request({
        url: new URL(url),
        timeoutMs: left,
        accept: request.accept,
        types: request.types,
        validators: known,
        wantHeaders: true,
        sniffCharset: true,
        cut: true,
        signal: request.signal,
      });
      if (request.signal.aborted) return stopped();
      if (reply.kind === 'failed') return await this.broken(reply.code);
      const headers = reply.headers;
      if (REDIRECTS.has(reply.status)) {
        const next = redirectTarget(url, headers?.location ?? null);
        if (next === null) return siteFailure('redirect');
        url = next;
        continue;
      }
      if (reply.status === 304 && known !== undefined) return { type: 'unchanged' };
      if (reply.status < 200 || reply.status > 299) return this.refused(url, reply.status, headers?.retryAfter ?? null);
      if (isPacked(headers?.contentEncoding ?? null)) return siteFailure('no-text');
      return {
        type: 'text',
        url,
        text: reply.text,
        contentType: reply.contentType,
        isCut: reply.isCut === true,
        validators: {
          url,
          etag: sendable(headers?.etag ?? null),
          lastModified: sendable(headers?.lastModified ?? null),
        },
      };
    }
    return siteFailure('redirect');
  }

  private async broken(code: 'timeout' | 'offline' | 'provider-error' | 'blocked'): Promise<Failed> {
    // A transport that knows no `cut` fails with this for a body over its limit.
    if (code === 'provider-error') return siteFailure('too-big');
    // Without the internet a name can also hang, or lead to the sign-in page of a hotel.
    if (!(await this.options.online())) return siteFailure('offline');
    return siteFailure(code === 'offline' ? 'no-answer' : code);
  }

  private refused(url: string, status: number, retryAfter: string | null): Failed {
    const now = this.options.now();
    const asked = askedWait(retryAfter, now);
    const closed = status === 401 || status === 403 || status === 429;
    if (asked === null && !closed) return failed(`http-${status}`, statusReason(status));
    const wait = Math.min(MAX_WAIT_MS, Math.max(MIN_WAIT_MS, asked ?? DAY_MS));
    const failure = failed(`http-${status}`, statusReason(status), now + wait);
    // A page can be closed while the rest of its site is open; "too many requests" is about the site.
    this.hold(status === 401 || status === 403 ? url : hostKey(url), failure);
    return failure;
  }

  private hold(key: string, failure: Failed): void {
    this.holds.delete(key);
    this.holds.set(key, failure);
    if (this.holds.size > MAX_HOLDS) this.holds.delete(this.holds.keys().next().value!);
  }

  private held(url: string): Failed | null {
    for (const key of [url, hostKey(url)]) {
      const failure = this.holds.get(key);
      if (failure === undefined) continue;
      const left = (failure.retryAt ?? 0) - this.options.now();
      // More than a hold can last: the clock of the computer was set back.
      if (left > 0 && left <= MAX_WAIT_MS) return failure;
      this.holds.delete(key);
    }
    return null;
  }
}

function hostKey(url: string): string {
  return `host:${new URL(url).hostname}`;
}

/** The next address of a redirect, or null when it may not be opened. A page over https never leads to one over http. */
export function redirectTarget(from: string, location: string | null): string | null {
  if (location === null || location === '') return null;
  let next: URL;
  try {
    next = new URL(headerText(location), from);
  } catch {
    return null;
  }
  if (from.startsWith('https:') && next.protocol !== 'https:') return null;
  next.hash = '';
  return fetchAllowed(next.href) ? next.href : null;
}

/** Node reads a header as Latin-1; an address with raw UTF-8 in it is put right again. */
function headerText(value: string): string {
  for (let i = 0; i < value.length; i++) {
    if (value.charCodeAt(i) > 0x7f) {
      const text = Buffer.from(value, 'latin1').toString('utf8');
      return text.includes('\ufffd') ? value : text;
    }
  }
  return value;
}

/** How long `Retry-After` asks to wait: seconds or a date. Null: not there, or not readable. */
export function askedWait(value: string | null, now: number): number | null {
  const text = value?.trim() ?? '';
  if (text === '' || text.length > 60) return null;
  if (/^\d{1,9}$/.test(text)) return Number(text) * 1_000;
  const at = /[a-z]/i.test(text) ? Date.parse(text) : Number.NaN;
  return Number.isNaN(at) ? null : Math.max(0, at - now);
}

function isPacked(encoding: string | null): boolean {
  const name = encoding?.trim().toLowerCase() ?? '';
  return name !== '' && name !== 'identity';
}

/** A value that may go back in a request header: short and printable. */
function sendable(value: string | null): string | null {
  if (value === null || value === '' || value.length > VALIDATOR_CHARS) return null;
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code < 0x20 || code > 0x7e) return null;
  }
  return value;
}

/** The validators in a remembered state. */
export function readValidators(seen: Record<string, unknown> | null): Validators | null {
  if (seen === null || typeof seen.url !== 'string') return null;
  const etag = sendable(typeof seen.etag === 'string' ? seen.etag : null);
  const lastModified = sendable(typeof seen.modified === 'string' ? seen.modified : null);
  return etag === null && lastModified === null ? null : { url: seen.url, etag, lastModified };
}

export function writeValidators(validators: Validators): Record<string, string | null> {
  return { url: validators.url, etag: validators.etag, modified: validators.lastModified };
}
