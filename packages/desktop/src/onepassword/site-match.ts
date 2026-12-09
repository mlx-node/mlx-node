/**
 * Which websites a 1Password login may fill. Two copies of this file exist: `packages/desktop/src/onepassword/` (MAIN
 * and the helper decide with it) and `packages/dashboard/src/onepassword/` (the Control Panel's hints). They must stay
 * byte-equal; `packages/desktop/__test__/site-match.test.ts` checks that and runs one case table on both.
 */

import { parse } from 'tldts';

/** An item website's autofill rule, as the helper reads it. */
export type Autofill = 'anywhere' | 'exact' | 'never';

/** One website of an item. */
export interface SiteRule {
  url: string;
  autofill: Autofill;
}

/** An origin a login may be filled into. */
export interface FillableOrigin {
  /** As `URL` serializes it: lower case, ASCII, no default port. */
  origin: string;
  /** `loopback` for localhost, 127.0.0.1 and [::1], over http or https. */
  scheme: 'https' | 'loopback';
  /** As `URL` gives it; an IPv6 host keeps its brackets. */
  host: string;
  /** Empty for the scheme's default port. */
  port: string;
  /** {@link registrableDomain} of the host. */
  site: string | null;
}

export type SiteVerdict = 'match' | 'not-https' | 'not-for-site' | 'never';

/** Hosts where plain http may fill: the page runs on this device. */
const LOOPBACK_HOSTS: ReadonlySet<string> = new Set(['localhost', '127.0.0.1', '[::1]']);

/** The part of a URL a rule is about. */
interface Place {
  origin: string;
  protocol: 'http:' | 'https:';
  host: string;
  port: string;
}

/** An http(s) URL with a host and no user name or password, else null. */
function placeOf(url: URL | null): Place | null {
  if (url === null || url.hostname === '' || url.username !== '' || url.password !== '') return null;
  const protocol = url.protocol === 'https:' ? 'https:' : url.protocol === 'http:' ? 'http:' : null;
  if (protocol === null) return null;
  return { origin: url.origin, protocol, host: url.hostname, port: url.port };
}

/** True when the text starts with `scheme://`. A bare `host:port` has a colon but no scheme. */
function hasScheme(text: string): boolean {
  const end = text.indexOf('://');
  if (end <= 0) return false;
  for (let i = 0; i < end; i += 1) {
    const ch = text.charAt(i);
    const letter = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
    if (i === 0 && !letter) return false;
    if (!letter && !(ch >= '0' && ch <= '9') && ch !== '+' && ch !== '-' && ch !== '.') return false;
  }
  return true;
}

/** A website as a rule reads it: with no scheme it is https. `null` is the opaque origin, not a host. */
function readSite(text: string): Place | null {
  const trimmed = text.trim();
  if (trimmed === '' || trimmed === 'null') return null;
  return placeOf(URL.parse(hasScheme(trimmed) ? trimmed : `https://${trimmed}`));
}

/** A frame's origin: scheme, host and port only. A path, query, fragment or user name means it is not an origin. */
function readOrigin(origin: string): Place | null {
  const url = URL.parse(origin);
  if (url === null || url.href !== `${url.origin}/`) return null;
  return placeOf(url);
}

function fillable(place: Place): boolean {
  return place.protocol === 'https:' || LOOPBACK_HOSTS.has(place.host);
}

/**
 * The registrable domain under the public suffix list, private section included (`a.github.io` and `b.github.io` are
 * two sites). Null for an IP, a loopback host, a host that is itself a public suffix, a suffix the list does not know,
 * and a host with a trailing dot (tldts would drop the dot, but `URL` keeps it, so it stays its own host).
 */
export function registrableDomain(host: string): string | null {
  if (host === '' || host.at(-1) === '.' || LOOPBACK_HOSTS.has(host)) return null;
  const parsed = parse(host, { allowPrivateDomains: true });
  // Neither flag: an IP, or tldts fell back to the list's default `*` rule because it does not know the suffix.
  if (parsed.isIcann !== true && parsed.isPrivate !== true) return null;
  return parsed.domain;
}

/** The origin, when a login may be filled there: https, or http(s) on a loopback host. */
export function fillableOrigin(origin: string): FillableOrigin | null {
  const place = readOrigin(origin);
  if (place === null || !fillable(place)) return null;
  return {
    origin: place.origin,
    scheme: LOOPBACK_HOSTS.has(place.host) ? 'loopback' : 'https',
    host: place.host,
    port: place.port,
    site: registrableDomain(place.host),
  };
}

/** Whether a fillable rule covers the origin. `anywhere` with no registrable domain on both sides is `exact`. */
function covers(rule: Place, autofill: 'exact' | 'anywhere', target: Place): boolean {
  if (rule.protocol === target.protocol && rule.host === target.host && rule.port === target.port) return true;
  if (autofill !== 'anywhere') return false;
  const site = registrableDomain(target.host);
  return site !== null && registrableDomain(rule.host) === site;
}

/** Same host, or the same registrable domain; scheme and port aside. */
function namesSite(rule: Place, target: Place): boolean {
  if (rule.host === target.host) return true;
  const site = registrableDomain(target.host);
  return site !== null && registrableDomain(rule.host) === site;
}

/**
 * Whether an item with these websites may fill the origin. `match` when one rule covers it; else `never` when every rule
 * that names the site says never; else `not-https` when the origin is not fillable, or an http rule would cover it if it
 * were https; else `not-for-site`. An autofill value outside {@link Autofill} reads as never.
 */
export function siteVerdict(websites: readonly SiteRule[], origin: string): SiteVerdict {
  const target = readOrigin(origin);
  if (target === null) return 'not-https';
  const targetFillable = fillable(target);
  let named = false;
  let onlyNever = true;
  let httpRule = false;
  for (const website of websites) {
    const rule = readSite(website.url);
    if (rule === null) continue;
    const autofill = website.autofill === 'exact' || website.autofill === 'anywhere' ? website.autofill : null;
    if (autofill !== null && targetFillable) {
      if (fillable(rule)) {
        if (covers(rule, autofill, target)) return 'match';
      } else if (covers({ ...rule, protocol: 'https:' }, autofill, target)) {
        httpRule = true;
      }
    }
    if (namesSite(rule, target)) {
      named = true;
      if (autofill !== null) onlyNever = false;
    }
  }
  if (named && onlyNever) return 'never';
  if (!targetFillable || httpRule) return 'not-https';
  return 'not-for-site';
}

/**
 * The origin a website names, as a rule reads it (no path, query or fragment), or null when no rule could read it. A
 * rule over this origin decides every page as one over the website does.
 */
export function siteOrigin(url: string): string | null {
  return readSite(url)?.origin ?? null;
}

/** The host a website or origin names, ASCII as `URL` gives it, or null when no rule could read it. */
export function shownHost(urlOrOrigin: string): string | null {
  return readSite(urlOrOrigin)?.host ?? null;
}

/** False when the rule can never fill: not http(s), or plain http on a host that is not loopback. */
export function ruleHttps(rule: SiteRule): boolean {
  const place = readSite(rule.url);
  return place !== null && fillable(place);
}
