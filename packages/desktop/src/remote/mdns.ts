/**
 * Pure-Node Bonjour / mDNS + DNS-SD implementation (RFC 6762 / RFC 6763) for
 * `_portato._tcp.local.` LAN discovery and advertising.
 *
 * Zero external dependencies, native-addon-free, and uses an injectable
 * {@link MdnsSocket} seam for deterministic in-memory unit testing.
 */

import { createSocket } from 'node:dgram';
import { EventEmitter } from 'node:events';
import { type NetworkInterfaceInfo, networkInterfaces } from 'node:os';

export const MDNS_ADDR = '224.0.0.251';
export const MDNS_PORT = 5353;
export const PORTATO_SERVICE_TYPE = '_portato._tcp.local';

export const DNS_TYPE_A = 1;
export const DNS_TYPE_PTR = 12;
export const DNS_TYPE_TXT = 16;
export const DNS_TYPE_AAAA = 28;
export const DNS_TYPE_SRV = 33;
export const DNS_TYPE_ANY = 255;

export const DNS_CLASS_IN = 1;
export const DNS_CLASS_FLUSH = 0x8000;
export const DNS_CLASS_UNICAST_RESPONSE = 0x8000;

export const DEFAULT_MDNS_TTL = 120;

const DNS_HEADER_LENGTH = 12;
const DNS_FLAG_RESPONSE = 0x8000;
const DNS_FLAG_AUTHORITATIVE = 0x0400;
const DNS_FLAG_TRUNCATED = 0x0200;
const DNS_OPCODE_MASK = 0x7800;
const DNS_RCODE_MASK = 0x000f;
const MAX_DNS_LABEL_BYTES = 63;
const MAX_DNS_NAME_WIRE_BYTES = 255;
const MAX_POINTER_JUMPS = 32;
const MAX_TXT_ENTRY_BYTES = 255;

const ANNOUNCE_DELAYS_MS = [1000, 3000] as const;
const DEFAULT_GOODBYE_DELAY_MS = 150;
const DEFAULT_QUERY_INTERVAL_MS = 15_000;
const DEFAULT_SWEEP_INTERVAL_MS = 5_000;
const FOLLOW_UP_QUERY_COOLDOWN_MS = 500;
const MAX_SENDER_MATCH_TTL_MS = 45_000;
const MAX_MDNS_CACHE_ENTRIES = 512;
const MAX_UDP_SEND_QUEUE = 64;
const DEFAULT_UDP_CLOSE_DRAIN_TIMEOUT_MS = 250;

// ---------------------------------------------------------------------------
// DNS / mDNS Wire Types
// ---------------------------------------------------------------------------

export interface DnsQuestion {
  name: string;
  type: number;
  class?: number;
  unicastResponse?: boolean;
}

export interface DnsSrvData {
  priority: number;
  weight: number;
  port: number;
  target: string;
}

export interface DnsRecordBase {
  name: string;
  ttl: number;
  class?: number;
  flush?: boolean;
}

export interface DnsARecord extends DnsRecordBase {
  type: typeof DNS_TYPE_A;
  data: string;
}

export interface DnsAaaaRecord extends DnsRecordBase {
  type: typeof DNS_TYPE_AAAA;
  data: string;
}

export interface DnsPtrRecord extends DnsRecordBase {
  type: typeof DNS_TYPE_PTR;
  data: string;
}

export interface DnsTxtRecord extends DnsRecordBase {
  type: typeof DNS_TYPE_TXT;
  data: Record<string, string>;
}

export interface DnsSrvRecord extends DnsRecordBase {
  type: typeof DNS_TYPE_SRV;
  data: DnsSrvData;
}

export type DnsRecord = DnsARecord | DnsAaaaRecord | DnsPtrRecord | DnsTxtRecord | DnsSrvRecord;

export interface DnsPacket {
  id: number;
  flags: number;
  isResponse: boolean;
  authoritative: boolean;
  truncated: boolean;
  questions: DnsQuestion[];
  answers: DnsRecord[];
  authorities: DnsRecord[];
  additionals: DnsRecord[];
}

export interface LocalLanAddresses {
  ipv4: string[];
  ipv6: string[];
}

// ---------------------------------------------------------------------------
// Name & Label Utilities
// ---------------------------------------------------------------------------

function stripTrailingDots(name: string): string {
  let end = name.length;
  while (end > 0 && name.charCodeAt(end - 1) === 0x2e) {
    end--;
  }
  return end === name.length ? name : name.slice(0, end);
}

function normalizeDnsName(name: string): string {
  return stripTrailingDots(name).toLowerCase();
}

function truncateUtf8(input: string, maxBytes: number): string {
  if (Buffer.byteLength(input, 'utf8') <= maxBytes) return input;
  let result = '';
  let byteCount = 0;
  for (const ch of input) {
    const chBytes = Buffer.byteLength(ch, 'utf8');
    if (byteCount + chBytes > maxBytes) break;
    result += ch;
    byteCount += chBytes;
  }
  return result;
}

/**
 * Sanitize a DNS-SD instance label per RFC 6763: strips control characters and
 * dots, trims whitespace, and truncates on UTF-8 codepoint boundaries to <= 63 bytes.
 */
export function sanitizeDnsLabel(input: string, fallback = 'portato'): string {
  let cleaned = '';
  for (const ch of input) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f || ch === '.') continue;
    cleaned += ch;
  }
  const truncated = truncateUtf8(cleaned.trim(), MAX_DNS_LABEL_BYTES).trim();
  return truncated.length > 0 ? truncated : fallback;
}

function buildHostTarget(hostId: string): string {
  const sanitizedPrefix = hostId
    .slice(0, 8)
    .toLowerCase()
    .replace(/[^a-z0-9-]/g, '')
    .replace(/^-+|-+$/g, '');
  return `portato-${sanitizedPrefix || 'host'}.local`;
}

// ---------------------------------------------------------------------------
// IPv4 / IPv6 Wire Helpers
// ---------------------------------------------------------------------------

function parseIpv4Bytes(ip: string): Buffer | null {
  const parts = ip.split('.');
  if (parts.length !== 4) return null;
  const out = Buffer.allocUnsafe(4);
  for (let i = 0; i < 4; i++) {
    const part = parts[i]!;
    if (!/^(0|[1-9]\d{0,2})$/.test(part)) return null;
    const n = Number(part);
    if (n < 0 || n > 255) return null;
    out[i] = n;
  }
  return out;
}

function encodeIpv4(ip: string): Buffer {
  const buf = parseIpv4Bytes(ip);
  if (buf === null) throw new Error(`Invalid IPv4 address: ${ip}`);
  return buf;
}

function decodeIpv4(buf: Buffer, start: number, end: number): string | null {
  if (end - start !== 4) return null;
  return `${buf[start]!}.${buf[start + 1]!}.${buf[start + 2]!}.${buf[start + 3]!}`;
}

function parseIpv6GroupList(section: string): number[] | null {
  if (section === '') return [];
  const rawParts = section.split(':');
  const groups: number[] = [];
  for (let i = 0; i < rawParts.length; i++) {
    const part = rawParts[i]!;
    if (part === '') return null;
    if (part.includes('.')) {
      // Embedded IPv4 tail is only valid in the final position.
      if (i !== rawParts.length - 1) return null;
      const v4 = parseIpv4Bytes(part);
      if (v4 === null) return null;
      groups.push((v4[0]! << 8) | v4[1]!, (v4[2]! << 8) | v4[3]!);
    } else {
      if (!/^[0-9a-fA-F]{1,4}$/.test(part)) return null;
      groups.push(Number.parseInt(part, 16));
    }
  }
  return groups;
}

function parseIpv6Bytes(ip: string): Buffer | null {
  // Strip optional zone index (e.g. fe80::1%en0).
  const zoneIdx = ip.indexOf('%');
  const bare = zoneIdx >= 0 ? ip.slice(0, zoneIdx) : ip;
  if (bare.length === 0) return null;

  const doubleColonParts = bare.split('::');
  if (doubleColonParts.length > 2) return null;

  let groups: number[];
  if (doubleColonParts.length === 1) {
    const parsed = parseIpv6GroupList(doubleColonParts[0]!);
    if (parsed === null || parsed.length !== 8) return null;
    groups = parsed;
  } else {
    const left = parseIpv6GroupList(doubleColonParts[0]!);
    const right = parseIpv6GroupList(doubleColonParts[1]!);
    if (left === null || right === null) return null;
    const missing = 8 - (left.length + right.length);
    if (missing < 1) return null;
    groups = [...left, ...Array.from({ length: missing }, () => 0), ...right];
  }

  const out = Buffer.allocUnsafe(16);
  for (let i = 0; i < 8; i++) {
    out.writeUInt16BE(groups[i]!, i * 2);
  }
  return out;
}

function encodeIpv6(ip: string): Buffer {
  const buf = parseIpv6Bytes(ip);
  if (buf === null) throw new Error(`Invalid IPv6 address: ${ip}`);
  return buf;
}

function decodeIpv6(buf: Buffer, start: number, end: number): string | null {
  if (end - start !== 16) return null;
  const groups: number[] = [];
  for (let i = 0; i < 8; i++) {
    groups.push(buf.readUInt16BE(start + i * 2));
  }

  // RFC 5952 §4.2: compress the longest run of >= 2 consecutive zero groups (leftmost on tie).
  let bestStart = -1;
  let bestLen = 0;
  let curStart = -1;
  let curLen = 0;
  for (let i = 0; i < 8; i++) {
    if (groups[i] === 0) {
      if (curStart === -1) curStart = i;
      curLen++;
      if (curLen > bestLen) {
        bestStart = curStart;
        bestLen = curLen;
      }
    } else {
      curStart = -1;
      curLen = 0;
    }
  }

  if (bestLen < 2) {
    return groups.map((g) => g.toString(16)).join(':');
  }

  const left = groups
    .slice(0, bestStart)
    .map((g) => g.toString(16))
    .join(':');
  const right = groups
    .slice(bestStart + bestLen)
    .map((g) => g.toString(16))
    .join(':');
  return `${left}::${right}`;
}

// ---------------------------------------------------------------------------
// DNS Name & TXT Wire Codec
// ---------------------------------------------------------------------------

function encodeDnsName(name: string): Buffer {
  const trimmed = stripTrailingDots(name);
  if (trimmed === '') return Buffer.from([0x00]);

  const labels = trimmed.split('.');
  const chunks: Buffer[] = [];
  let wireLen = 1; // terminating 0x00

  for (const label of labels) {
    const labelBuf = Buffer.from(label, 'utf8');
    if (labelBuf.length === 0 || labelBuf.length > MAX_DNS_LABEL_BYTES) {
      throw new Error(`Invalid DNS label length (${labelBuf.length}) in name "${name}"`);
    }
    wireLen += 1 + labelBuf.length;
    if (wireLen > MAX_DNS_NAME_WIRE_BYTES) {
      throw new Error(`DNS name exceeds ${MAX_DNS_NAME_WIRE_BYTES} wire bytes: "${name}"`);
    }
    chunks.push(Buffer.from([labelBuf.length]), labelBuf);
  }

  chunks.push(Buffer.from([0x00]));
  return Buffer.concat(chunks);
}

interface DecodedDnsName {
  name: string;
  nextOffset: number;
}

function decodeDnsName(buf: Buffer, startOffset: number, maxInlineEnd: number): DecodedDnsName | null {
  if (startOffset < 0 || startOffset >= maxInlineEnd || maxInlineEnd > buf.length) {
    return null;
  }

  const labels: string[] = [];
  const visited = new Set<number>();
  let offset = startOffset;
  let endOffset = startOffset;
  let jumped = false;
  let jumps = 0;
  let wireLen = 0;

  while (true) {
    const limit = jumped ? buf.length : maxInlineEnd;
    if (offset < 0 || offset >= limit) return null;
    if (visited.has(offset)) return null;
    visited.add(offset);

    const len = buf[offset]!;
    const tag = len & 0xc0;

    if (tag === 0x00) {
      if (len === 0) {
        if (!jumped) endOffset = offset + 1;
        break;
      }
      const next = offset + 1 + len;
      if (next > limit) return null;
      wireLen += 1 + len;
      if (wireLen > MAX_DNS_NAME_WIRE_BYTES - 1) return null;
      labels.push(buf.subarray(offset + 1, next).toString('utf8'));
      offset = next;
    } else if (tag === 0xc0) {
      if (offset + 2 > limit) return null;
      jumps++;
      if (jumps > MAX_POINTER_JUMPS) return null;
      const ptr = ((len & 0x3f) << 8) | buf[offset + 1]!;
      if (ptr < DNS_HEADER_LENGTH || ptr >= buf.length) return null;
      if (visited.has(ptr)) return null;
      if (!jumped) {
        endOffset = offset + 2;
        jumped = true;
      }
      offset = ptr;
    } else {
      // Reserved/extended label types (0x40, 0x80) are not valid in mDNS.
      return null;
    }
  }

  return { name: labels.join('.'), nextOffset: endOffset };
}

/**
 * Encode a DNS-SD TXT record dictionary into RFC 6763 length-prefixed
 * `key=value` strings. Entries whose UTF-8 `key=value` representation exceeds
 * 255 bytes are skipped cleanly.
 */
export function encodeTxtData(entries: Record<string, string>): Buffer {
  const chunks: Buffer[] = [];
  for (const [key, value] of Object.entries(entries)) {
    if (key.length === 0 || key.includes('=')) continue;
    const entryBuf = Buffer.from(`${key}=${value}`, 'utf8');
    if (entryBuf.length === 0 || entryBuf.length > MAX_TXT_ENTRY_BYTES) continue;
    chunks.push(Buffer.from([entryBuf.length]), entryBuf);
  }
  if (chunks.length === 0) {
    // RFC 6763 §6.1: an empty TXT record MUST contain a single zero byte.
    return Buffer.from([0x00]);
  }
  return Buffer.concat(chunks);
}

/**
 * Decode RFC 6763 length-prefixed TXT strings from `buf[start..end]` into a
 * `Record<string, string>`. Returns `null` if any string is truncated.
 */
export function decodeTxtData(buf: Buffer, start = 0, end = buf.length): Record<string, string> | null {
  if (start < 0 || end < start || end > buf.length) return null;
  const result: Record<string, string> = Object.create(null) as Record<string, string>;
  let offset = start;
  while (offset < end) {
    const len = buf[offset++]!;
    if (offset + len > end) return null;
    if (len === 0) continue;
    const raw = buf.subarray(offset, offset + len).toString('utf8');
    offset += len;
    const eq = raw.indexOf('=');
    if (eq === 0) continue; // RFC 6763 §6.4: leading '=' with empty key is ignored
    const key = eq === -1 ? raw : raw.slice(0, eq);
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') continue;
    const val = eq === -1 ? '' : raw.slice(eq + 1);
    // RFC 6763 §6.4: if a key appears more than once, only the first occurrence counts.
    if (!Object.hasOwn(result, key)) {
      result[key] = val;
    }
  }
  return result;
}

function encodeUint16(value: number, label: string): void {
  if (!Number.isInteger(value) || value < 0 || value > 0xffff) {
    throw new Error(`Invalid uint16 for ${label}: ${value}`);
  }
}

function encodeRdata(record: DnsRecord): Buffer {
  switch (record.type) {
    case DNS_TYPE_A:
      return encodeIpv4(record.data);
    case DNS_TYPE_AAAA:
      return encodeIpv6(record.data);
    case DNS_TYPE_PTR:
      return encodeDnsName(record.data);
    case DNS_TYPE_TXT:
      return encodeTxtData(record.data);
    case DNS_TYPE_SRV: {
      encodeUint16(record.data.priority, 'SRV priority');
      encodeUint16(record.data.weight, 'SRV weight');
      encodeUint16(record.data.port, 'SRV port');
      const header = Buffer.allocUnsafe(6);
      header.writeUInt16BE(record.data.priority, 0);
      header.writeUInt16BE(record.data.weight, 2);
      header.writeUInt16BE(record.data.port, 4);
      return Buffer.concat([header, encodeDnsName(record.data.target)]);
    }
  }
}

function encodeRecord(record: DnsRecord): Buffer {
  const nameBuf = encodeDnsName(record.name);
  const rdata = encodeRdata(record);
  if (rdata.length > 0xffff) {
    throw new Error(`DNS RDATA exceeds 65535 bytes for ${record.name}`);
  }
  const meta = Buffer.allocUnsafe(10);
  const rawClass = ((record.class ?? DNS_CLASS_IN) & 0x7fff) | (record.flush ? DNS_CLASS_FLUSH : 0);
  const ttl = Math.max(0, Math.min(0xffffffff, Math.floor(record.ttl))) >>> 0;
  meta.writeUInt16BE(record.type, 0);
  meta.writeUInt16BE(rawClass, 2);
  meta.writeUInt32BE(ttl, 4);
  meta.writeUInt16BE(rdata.length, 8);
  return Buffer.concat([nameBuf, meta, rdata]);
}

/**
 * Encode a standard mDNS query packet (RFC 6762).
 */
export function encodeDnsQuery(questions: DnsQuestion[]): Buffer {
  encodeUint16(questions.length, 'qdcount');
  const header = Buffer.alloc(DNS_HEADER_LENGTH);
  header.writeUInt16BE(questions.length, 4);

  const chunks: Buffer[] = [header];
  for (const q of questions) {
    encodeUint16(q.type, 'question type');
    const nameBuf = encodeDnsName(q.name);
    const tail = Buffer.allocUnsafe(4);
    const rawClass = ((q.class ?? DNS_CLASS_IN) & 0x7fff) | (q.unicastResponse ? DNS_CLASS_UNICAST_RESPONSE : 0);
    tail.writeUInt16BE(q.type, 0);
    tail.writeUInt16BE(rawClass, 2);
    chunks.push(nameBuf, tail);
  }
  return Buffer.concat(chunks);
}

/**
 * Encode an authoritative mDNS response packet (`QR=1, AA=1`) with answers and
 * optional additional records.
 */
export function encodeDnsResponse(answers: DnsRecord[], additionals: DnsRecord[] = []): Buffer {
  encodeUint16(answers.length, 'ancount');
  encodeUint16(additionals.length, 'arcount');
  const header = Buffer.alloc(DNS_HEADER_LENGTH);
  header.writeUInt16BE(DNS_FLAG_RESPONSE | DNS_FLAG_AUTHORITATIVE, 2);
  header.writeUInt16BE(answers.length, 6);
  header.writeUInt16BE(additionals.length, 10);

  const chunks: Buffer[] = [header];
  for (const rec of answers) {
    chunks.push(encodeRecord(rec));
  }
  for (const rec of additionals) {
    chunks.push(encodeRecord(rec));
  }
  return Buffer.concat(chunks);
}

interface DecodedSection {
  records: DnsRecord[];
  nextOffset: number;
}

function decodeResourceSection(buf: Buffer, startOffset: number, count: number): DecodedSection | null {
  const records: DnsRecord[] = [];
  let offset = startOffset;

  for (let i = 0; i < count; i++) {
    const decodedName = decodeDnsName(buf, offset, buf.length);
    if (decodedName === null) return null;
    offset = decodedName.nextOffset;

    if (offset + 10 > buf.length) return null;
    const type = buf.readUInt16BE(offset);
    const rawClass = buf.readUInt16BE(offset + 2);
    const ttl = buf.readUInt32BE(offset + 4);
    const rdlength = buf.readUInt16BE(offset + 8);
    const rdataStart = offset + 10;
    const rdataEnd = rdataStart + rdlength;
    if (rdataEnd > buf.length) return null;

    const cls = rawClass & 0x7fff;
    const flush = (rawClass & DNS_CLASS_FLUSH) !== 0;

    switch (type) {
      case DNS_TYPE_A: {
        const ip = decodeIpv4(buf, rdataStart, rdataEnd);
        if (ip === null) return null;
        records.push({ name: decodedName.name, type: DNS_TYPE_A, class: cls, flush, ttl, data: ip });
        break;
      }
      case DNS_TYPE_AAAA: {
        const ip = decodeIpv6(buf, rdataStart, rdataEnd);
        if (ip === null) return null;
        records.push({ name: decodedName.name, type: DNS_TYPE_AAAA, class: cls, flush, ttl, data: ip });
        break;
      }
      case DNS_TYPE_PTR: {
        const target = decodeDnsName(buf, rdataStart, rdataEnd);
        if (target === null || target.nextOffset !== rdataEnd) return null;
        records.push({ name: decodedName.name, type: DNS_TYPE_PTR, class: cls, flush, ttl, data: target.name });
        break;
      }
      case DNS_TYPE_TXT: {
        const txt = decodeTxtData(buf, rdataStart, rdataEnd);
        if (txt === null) return null;
        records.push({ name: decodedName.name, type: DNS_TYPE_TXT, class: cls, flush, ttl, data: txt });
        break;
      }
      case DNS_TYPE_SRV: {
        if (rdlength < 7) return null;
        const priority = buf.readUInt16BE(rdataStart);
        const weight = buf.readUInt16BE(rdataStart + 2);
        const port = buf.readUInt16BE(rdataStart + 4);
        const target = decodeDnsName(buf, rdataStart + 6, rdataEnd);
        if (target === null || target.nextOffset !== rdataEnd) return null;
        records.push({
          name: decodedName.name,
          type: DNS_TYPE_SRV,
          class: cls,
          flush,
          ttl,
          data: { priority, weight, port, target: target.name },
        });
        break;
      }
      default:
        // Unsupported RR types (e.g. NSEC, OPT, HINFO from other LAN devices):
        // bounds were validated above, skip cleanly so sibling records still parse.
        break;
    }

    offset = rdataEnd;
  }

  return { records, nextOffset: offset };
}

/**
 * Safely decode an untrusted DNS / mDNS UDP datagram. Never throws; returns
 * `null` on truncated headers/labels/rdata, invalid label lengths, out-of-bounds
 * offsets, or compression pointer loops.
 */
export function decodeDnsPacket(buf: Buffer): DnsPacket | null {
  if (!Buffer.isBuffer(buf) || buf.length < DNS_HEADER_LENGTH) return null;

  const id = buf.readUInt16BE(0);
  const flags = buf.readUInt16BE(2);
  const qdcount = buf.readUInt16BE(4);
  const ancount = buf.readUInt16BE(6);
  const nscount = buf.readUInt16BE(8);
  const arcount = buf.readUInt16BE(10);

  let offset = DNS_HEADER_LENGTH;
  const questions: DnsQuestion[] = [];
  for (let i = 0; i < qdcount; i++) {
    const decodedName = decodeDnsName(buf, offset, buf.length);
    if (decodedName === null) return null;
    offset = decodedName.nextOffset;
    if (offset + 4 > buf.length) return null;
    const type = buf.readUInt16BE(offset);
    const rawClass = buf.readUInt16BE(offset + 2);
    offset += 4;
    questions.push({
      name: decodedName.name,
      type,
      class: rawClass & 0x7fff,
      unicastResponse: (rawClass & DNS_CLASS_UNICAST_RESPONSE) !== 0,
    });
  }

  const answers = decodeResourceSection(buf, offset, ancount);
  if (answers === null) return null;
  const authorities = decodeResourceSection(buf, answers.nextOffset, nscount);
  if (authorities === null) return null;
  const additionals = decodeResourceSection(buf, authorities.nextOffset, arcount);
  if (additionals === null) return null;

  return {
    id,
    flags,
    isResponse: (flags & DNS_FLAG_RESPONSE) !== 0,
    authoritative: (flags & DNS_FLAG_AUTHORITATIVE) !== 0,
    truncated: (flags & DNS_FLAG_TRUNCATED) !== 0,
    questions,
    answers: answers.records,
    authorities: authorities.records,
    additionals: additionals.records,
  };
}

// ---------------------------------------------------------------------------
// Local LAN Address Discovery
// ---------------------------------------------------------------------------

function ipv4Priority(ip: string): number {
  const bytes = parseIpv4Bytes(ip);
  if (bytes === null) return -1;
  const a = bytes[0]!;
  const b = bytes[1]!;
  // Skip unspecified (0.0.0.0/8), loopback (127.0.0.0/8), multicast (224.0.0.0/4), reserved (240.0.0.0/4).
  if (a === 0 || a === 127 || a >= 224) return -1;
  // Tier 0: RFC1918 private LAN (10/8, 172.16/12, 192.168/16)
  if (a === 10 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)) return 0;
  // Tier 2: Link-local (169.254/16, e.g. Thunderbolt Bridge / auto-IP)
  if (a === 169 && b === 254) return 2;
  // Tier 1: Other unicast (e.g. CGNAT/Tailscale 100.64/10 or routed subnets)
  return 1;
}

function isIpv6LinkLocal(ip: string): boolean {
  const bytes = parseIpv6Bytes(ip);
  if (bytes === null) return false;
  return bytes[0] === 0xfe && (bytes[1]! & 0xc0) === 0x80;
}

function ipv6Priority(ip: string): number {
  const bytes = parseIpv6Bytes(ip);
  if (bytes === null) return -1;
  // Skip unspecified (::) and loopback (::1)
  let allZeroPrefix = true;
  for (let i = 0; i < 15; i++) {
    if (bytes[i] !== 0) {
      allZeroPrefix = false;
      break;
    }
  }
  if (allZeroPrefix && (bytes[15] === 0 || bytes[15] === 1)) return -1;
  // Skip IPv4-mapped (::ffff:0:0/96)
  const isV4Mapped = bytes.subarray(0, 10).every((b) => b === 0) && bytes[10] === 0xff && bytes[11] === 0xff;
  if (isV4Mapped) return -1;
  // Skip multicast (ff00::/8)
  if (bytes[0] === 0xff) return -1;
  // Skip link-local (fe80::/10) — bare fe80:: without a client-side %zone cannot be dialed across hosts.
  if (bytes[0] === 0xfe && (bytes[1]! & 0xc0) === 0x80) return -1;
  // Tier 0: Unique local (fc00::/7)
  if ((bytes[0]! & 0xfe) === 0xfc) return 0;
  // Tier 1: Global unicast (2000::/3)
  if ((bytes[0]! & 0xe0) === 0x20) return 1;
  // Tier 2: Other valid non-special unicast
  return 2;
}

function isIgnoredLocalInterface(ifaceName: string, platform: NodeJS.Platform = process.platform): boolean {
  const lower = ifaceName.toLowerCase();
  if (lower.startsWith('awdl') || lower.startsWith('llw') || /^gif\d*$/.test(lower) || /^stf\d*$/.test(lower)) {
    return true;
  }
  if (platform === 'darwin') {
    return lower.startsWith('anpi') || /^ap\d+$/.test(lower) || lower.startsWith('vmenet') || lower.startsWith('feth');
  }
  return false;
}

function interfacePriority(ifaceName: string): number {
  const lower = ifaceName.toLowerCase();
  // Tier 0: primary LAN interfaces (macOS en*, Linux eth*/en*/wlan*/wl*)
  if (lower.startsWith('en') || lower.startsWith('eth') || lower.startsWith('wlan') || lower.startsWith('wl')) {
    return 0;
  }
  // Tier 2: VM / container / Internet Sharing virtual bridges
  if (
    /^bridge\d{3,}$/.test(lower) ||
    lower.startsWith('vmnet') ||
    lower.startsWith('vboxnet') ||
    lower.startsWith('docker') ||
    lower.startsWith('veth') ||
    lower.startsWith('virbr') ||
    lower.startsWith('podman')
  ) {
    return 2;
  }
  // Tier 1: general/other (including utun* VPNs and bridge0 Thunderbolt Bridge)
  return 1;
}

/**
 * List local non-internal unicast LAN addresses from `os.networkInterfaces()`,
 * skipping bare IPv6 link-local (`fe80::/10`) and Apple/VM-internal pseudo-interfaces,
 * and ordering by `(ipPriority, interfacePriority)` so primary LAN interfaces
 * (e.g. `en0`) precede VM/sharing bridges (e.g. `bridge100`) and Thunderbolt
 * link-local (`169.254.x.x`) addresses.
 */
export function listLocalLanAddresses(
  interfaces: NodeJS.Dict<NetworkInterfaceInfo[]> = networkInterfaces(),
  platform: NodeJS.Platform = process.platform,
): LocalLanAddresses {
  const v4Entries: Array<{ ip: string; ipPriority: number; ifacePriority: number }> = [];
  const v6Entries: Array<{ ip: string; ipPriority: number; ifacePriority: number }> = [];
  const seenV4 = new Set<string>();
  const seenV6 = new Set<string>();

  for (const [ifaceName, infos] of Object.entries(interfaces)) {
    if (!infos || isIgnoredLocalInterface(ifaceName, platform)) continue;
    const ifacePrio = interfacePriority(ifaceName);
    for (const info of infos) {
      if (info.internal) continue;
      if (info.family === 'IPv4') {
        const ipPrio = ipv4Priority(info.address);
        if (ipPrio < 0 || seenV4.has(info.address)) continue;
        seenV4.add(info.address);
        v4Entries.push({ ip: info.address, ipPriority: ipPrio, ifacePriority: ifacePrio });
      } else if (info.family === 'IPv6') {
        const zoneIdx = info.address.indexOf('%');
        const bare = zoneIdx >= 0 ? info.address.slice(0, zoneIdx) : info.address;
        const ipPrio = ipv6Priority(bare);
        if (ipPrio < 0) continue;
        const parsed = parseIpv6Bytes(bare);
        if (parsed === null) continue;
        const canonical = decodeIpv6(parsed, 0, 16);
        if (canonical === null || seenV6.has(canonical)) continue;
        seenV6.add(canonical);
        v6Entries.push({ ip: canonical, ipPriority: ipPrio, ifacePriority: ifacePrio });
      }
    }
  }

  const compareEntries = (
    a: { ipPriority: number; ifacePriority: number },
    b: { ipPriority: number; ifacePriority: number },
  ): number => a.ipPriority - b.ipPriority || a.ifacePriority - b.ifacePriority;

  v4Entries.sort(compareEntries);
  v6Entries.sort(compareEntries);

  return {
    ipv4: v4Entries.map((e) => e.ip),
    ipv6: v6Entries.map((e) => e.ip),
  };
}

// ---------------------------------------------------------------------------
// Injectable Socket Seam & Default UDP Multicast Socket
// ---------------------------------------------------------------------------

export interface MdnsRemoteInfo {
  address: string;
  port: number;
}

export type MdnsMessageHandler = (buf: Buffer, rinfo: MdnsRemoteInfo) => void;

export interface MdnsSocket {
  send(buf: Buffer, port: number, address: string): void;
  onMessage(cb: MdnsMessageHandler): () => void;
  close(): Promise<void>;
}

export interface UdpDgramSocket {
  once(event: 'error', listener: (err: Error) => void): unknown;
  once(event: 'listening', listener: () => void): unknown;
  off(event: 'error', listener: (err: Error) => void): unknown;
  on(event: 'error', listener: (err: Error) => void): unknown;
  on(event: 'message', listener: (msg: Buffer, rinfo: MdnsRemoteInfo) => void): unknown;
  bind(port: number): unknown;
  setMulticastTTL(ttl: number): unknown;
  setMulticastLoopback(flag: boolean): unknown;
  addMembership(multicastAddress: string, multicastInterface?: string): unknown;
  dropMembership?(multicastAddress: string, multicastInterface?: string): unknown;
  setMulticastInterface(multicastInterface: string): unknown;
  send(msg: Buffer, port: number, address: string, callback?: (error: Error | null, bytes: number) => void): unknown;
  close(callback?: () => void): unknown;
  unref(): unknown;
}

export interface CreateUdpMdnsSocketOptions {
  port?: number;
  multicastAddress?: string;
  onError?: (err: Error) => void;
  getLocalIpv4?: () => string[];
  dgramSocketFactory?: () => UdpDgramSocket;
  closeDrainTimeoutMs?: number;
  platform?: NodeJS.Platform;
}

interface QueuedUdpSend {
  buf: Buffer;
  port: number;
  address: string;
}

interface ActiveUdpSend {
  entry: QueuedUdpSend;
  mode: 'unicast' | 'multicast-ifaces' | 'multicast-fallback';
  ifaces: string[];
  ifaceIndex: number;
  sentAny: boolean;
}

type SendCallOutcome = 'async' | 'sync-ok' | 'sync-err' | 'sync-throw';

function isErrnoCode(err: unknown, code: string): boolean {
  return typeof err === 'object' && err !== null && 'code' in err && (err as { code?: unknown }).code === code;
}

/**
 * Create a UDPv4 multicast socket bound to port 5353 (`reuseAddr: true`) with
 * dynamic multicast membership across active IPv4 interfaces and a serialized
 * send queue so `IP_MULTICAST_IF` is never overwritten while an async `send()`
 * is still in flight on multi-homed hosts.
 */
export function createUdpMdnsSocket(options: CreateUdpMdnsSocketOptions = {}): Promise<MdnsSocket> {
  const bindPort = options.port ?? MDNS_PORT;
  const multicastAddress = options.multicastAddress ?? MDNS_ADDR;
  const onError = options.onError;
  const getLocalIpv4 = options.getLocalIpv4 ?? (() => listLocalLanAddresses().ipv4);
  const dgramSocketFactory =
    options.dgramSocketFactory ?? (() => createSocket({ type: 'udp4', reuseAddr: true }) as UdpDgramSocket);
  const closeDrainTimeoutMs = options.closeDrainTimeoutMs ?? DEFAULT_UDP_CLOSE_DRAIN_TIMEOUT_MS;
  const platform = options.platform ?? process.platform;

  return new Promise<MdnsSocket>((resolve, reject) => {
    const sock = dgramSocketFactory();
    const handlers = new Set<MdnsMessageHandler>();
    const joinedIps = new Set<string>();
    const sendQueue: QueuedUdpSend[] = [];
    const drainResolvers: Array<() => void> = [];

    let joinedDefault = false;
    let activeSend: ActiveUdpSend | null = null;
    let inFlight = false;
    let closing = false;
    let closed = false;
    let closePromise: Promise<void> | null = null;

    const readLocalIpv4 = (): string[] => {
      try {
        return Array.from(new Set(getLocalIpv4()));
      } catch {
        return [];
      }
    };

    const ensureMemberships = (localV4: readonly string[]): void => {
      const activeSet = new Set(localV4);
      for (const ip of joinedIps) {
        if (!activeSet.has(ip)) {
          // On macOS/XNU (in_mcast.c), calling IP_DROP_MEMBERSHIP with an IP that no longer
          // resolves to any interface falls back to ifp = NULL and silently drops a surviving
          // interface's multicast membership (e.g. en0). Only issue dropMembership on non-darwin
          // kernels where IP_DROP_MEMBERSHIP strictly matches the target interface.
          if (platform !== 'darwin') {
            try {
              sock.dropMembership?.(multicastAddress, ip);
            } catch {
              // best-effort: kernel may have already released membership when the interface went down
            }
          }
          joinedIps.delete(ip);
        }
      }
      for (const ip of activeSet) {
        if (joinedIps.has(ip)) continue;
        try {
          sock.addMembership(multicastAddress, ip);
          joinedIps.add(ip);
        } catch (err) {
          if (isErrnoCode(err, 'EADDRINUSE')) {
            joinedIps.add(ip);
          }
          // Otherwise leave unjoined to retry on a future send.
        }
      }
      if (joinedIps.size === 0 && !joinedDefault) {
        try {
          sock.addMembership(multicastAddress);
          joinedDefault = true;
        } catch (err) {
          if (isErrnoCode(err, 'EADDRINUSE')) {
            joinedDefault = true;
          }
        }
      }
    };

    const finishDrainIfIdle = (): void => {
      if (!inFlight && activeSend === null && sendQueue.length === 0 && drainResolvers.length > 0) {
        const resolvers = drainResolvers.slice();
        drainResolvers.length = 0;
        for (const resolveDrain of resolvers) {
          resolveDrain();
        }
      }
    };

    const trySocketSend = (
      buf: Buffer,
      port: number,
      address: string,
      onAsyncDone: (err: Error | null) => void,
    ): SendCallOutcome => {
      let completed = false;
      let syncErr: Error | null = null;
      let returned = false;
      try {
        sock.send(buf, port, address, (err?: Error | null) => {
          if (completed) return;
          completed = true;
          const normalizedErr = err ?? null;
          if (returned) {
            onAsyncDone(normalizedErr);
          } else {
            syncErr = normalizedErr;
          }
        });
        returned = true;
        if (!completed) return 'async';
        return syncErr === null ? 'sync-ok' : 'sync-err';
      } catch {
        completed = true;
        return 'sync-throw';
      }
    };

    const pumpQueue = (): void => {
      if (inFlight) return;
      if (closed) {
        activeSend = null;
        sendQueue.length = 0;
        finishDrainIfIdle();
        return;
      }

      while (!closed) {
        if (activeSend === null) {
          const next = sendQueue.shift();
          if (next === undefined) {
            finishDrainIfIdle();
            return;
          }
          if (next.address === multicastAddress) {
            const localV4 = readLocalIpv4();
            ensureMemberships(localV4);
            activeSend = {
              entry: next,
              mode: localV4.length > 0 ? 'multicast-ifaces' : 'multicast-fallback',
              ifaces: localV4,
              ifaceIndex: 0,
              sentAny: false,
            };
          } else {
            activeSend = {
              entry: next,
              mode: 'unicast',
              ifaces: [],
              ifaceIndex: 0,
              sentAny: false,
            };
          }
        }

        const current = activeSend;

        if (current.mode === 'multicast-ifaces') {
          if (current.ifaceIndex >= current.ifaces.length) {
            if (current.sentAny) {
              activeSend = null;
              continue;
            }
            current.mode = 'multicast-fallback';
            continue;
          }

          const ip = current.ifaces[current.ifaceIndex]!;
          current.ifaceIndex++;

          try {
            sock.setMulticastInterface(ip);
          } catch {
            continue;
          }

          const outcome = trySocketSend(current.entry.buf, current.entry.port, current.entry.address, (err) => {
            if (closed) return;
            inFlight = false;
            if (err === null) current.sentAny = true;
            pumpQueue();
          });
          if (outcome === 'async') {
            inFlight = true;
            return;
          }
          if (outcome === 'sync-ok') {
            current.sentAny = true;
          }
          continue;
        }

        if (current.mode === 'multicast-fallback') {
          try {
            sock.setMulticastInterface('0.0.0.0');
          } catch {
            // best-effort reset to default multicast interface
          }
          const outcome = trySocketSend(current.entry.buf, current.entry.port, current.entry.address, () => {
            if (closed) return;
            inFlight = false;
            activeSend = null;
            pumpQueue();
          });
          if (outcome === 'async') {
            inFlight = true;
            return;
          }
          activeSend = null;
          continue;
        }

        // Unicast send
        const outcome = trySocketSend(current.entry.buf, current.entry.port, current.entry.address, () => {
          if (closed) return;
          inFlight = false;
          activeSend = null;
          pumpQueue();
        });
        if (outcome === 'async') {
          inFlight = true;
          return;
        }
        activeSend = null;
      }

      finishDrainIfIdle();
    };

    const waitForDrain = (): Promise<void> => {
      if (!inFlight && activeSend === null && sendQueue.length === 0) {
        return Promise.resolve();
      }
      return new Promise<void>((resolveDrain) => {
        let settled = false;
        const done = (): void => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          const idx = drainResolvers.indexOf(done);
          if (idx >= 0) drainResolvers.splice(idx, 1);
          resolveDrain();
        };
        const timer = setTimeout(done, closeDrainTimeoutMs);
        timer.unref();
        drainResolvers.push(done);
      });
    };

    const finalizeClose = (): Promise<void> => {
      closed = true;
      inFlight = false;
      activeSend = null;
      sendQueue.length = 0;
      drainResolvers.length = 0;
      handlers.clear();
      return new Promise<void>((res) => {
        let resolved = false;
        const done = (): void => {
          if (resolved) return;
          resolved = true;
          res();
        };
        try {
          sock.close(done);
        } catch {
          done();
        }
      });
    };

    const cleanupOnStartupError = (err: Error): void => {
      if (closed) return;
      closing = true;
      closed = true;
      try {
        sock.close();
      } catch {
        // ignore secondary close error
      }
      reject(err);
    };

    sock.once('error', cleanupOnStartupError);

    sock.once('listening', () => {
      sock.off('error', cleanupOnStartupError);
      sock.on('error', (err) => {
        onError?.(err);
      });

      try {
        sock.setMulticastTTL(255);
      } catch {
        // best-effort
      }
      try {
        sock.setMulticastLoopback(true);
      } catch {
        // best-effort
      }

      ensureMemberships(readLocalIpv4());

      sock.on('message', (msg, rinfo) => {
        if (closed) return;
        const info: MdnsRemoteInfo = { address: rinfo.address, port: rinfo.port };
        for (const cb of handlers) {
          cb(msg, info);
        }
      });

      sock.unref();

      const mdnsSocket: MdnsSocket = {
        send(buf: Buffer, port: number, address: string): void {
          if (closing || closed) return;
          if (sendQueue.length >= MAX_UDP_SEND_QUEUE) {
            sendQueue.shift();
          }
          sendQueue.push({ buf: Buffer.from(buf), port, address });
          pumpQueue();
        },
        onMessage(cb: MdnsMessageHandler): () => void {
          handlers.add(cb);
          return () => {
            handlers.delete(cb);
          };
        },
        close(): Promise<void> {
          if (closePromise !== null) return closePromise;
          closing = true;
          if (!inFlight && activeSend === null && sendQueue.length === 0) {
            closePromise = finalizeClose();
          } else {
            closePromise = waitForDrain().then(finalizeClose);
          }
          return closePromise;
        },
      };

      resolve(mdnsSocket);
    });

    try {
      sock.bind(bindPort);
    } catch (err) {
      cleanupOnStartupError(err instanceof Error ? err : new Error(String(err)));
    }
  });
}

// ---------------------------------------------------------------------------
// MdnsAdvertiser
// ---------------------------------------------------------------------------

export type MdnsCapability = 'inference' | 'control';

export interface MdnsAdvertiserConfig {
  hostId: string;
  instanceName: string;
  port: number;
  certFpPrefix: string;
  capabilities: MdnsCapability[];
  hardware?: string;
  pairingOpen?: boolean;
  serviceType?: string;
  ttl?: number;
  goodbyeDelayMs?: number;
  socketFactory?: () => Promise<MdnsSocket>;
  getAddresses?: () => LocalLanAddresses;
}

export interface MdnsAdvertiserUpdate {
  instanceName?: string;
  port?: number;
  capabilities?: MdnsCapability[];
  pairingOpen?: boolean;
  certFpPrefix?: string;
  hardware?: string;
}

type LifecycleState = 'idle' | 'starting' | 'running' | 'stopping';

function recordDedupKey(record: DnsRecord): string {
  const base = `${normalizeDnsName(record.name)}|${record.type}`;
  switch (record.type) {
    case DNS_TYPE_A:
    case DNS_TYPE_AAAA:
      return `${base}|${record.data}`;
    case DNS_TYPE_PTR:
      return `${base}|${normalizeDnsName(record.data)}`;
    case DNS_TYPE_SRV:
      return `${base}|${record.data.port}|${normalizeDnsName(record.data.target)}`;
    case DNS_TYPE_TXT:
      return base;
  }
}

export class MdnsAdvertiser {
  private readonly hostId: string;
  private readonly serviceType: string;
  private readonly hostTarget: string;
  private readonly ttl: number;
  private readonly goodbyeDelayMs: number;
  private readonly socketFactory: () => Promise<MdnsSocket>;
  private readonly getAddresses: () => LocalLanAddresses;

  private instanceName: string;
  private instanceFqdn: string;
  private port: number;
  private certFpPrefix: string;
  private capabilities: MdnsCapability[];
  private hardware: string | undefined;
  private pairingOpen: boolean;

  private state: LifecycleState = 'idle';
  private generation = 0;
  private socket: MdnsSocket | null = null;
  private unsubscribe: (() => void) | null = null;
  private readonly timers = new Set<ReturnType<typeof setTimeout>>();
  private startPromise: Promise<void> | null = null;
  private stopPromise: Promise<void> | null = null;

  constructor(config: MdnsAdvertiserConfig) {
    this.hostId = config.hostId;
    this.serviceType = stripTrailingDots(config.serviceType ?? PORTATO_SERVICE_TYPE);
    this.hostTarget = buildHostTarget(config.hostId);
    this.ttl = config.ttl ?? DEFAULT_MDNS_TTL;
    this.goodbyeDelayMs = config.goodbyeDelayMs ?? DEFAULT_GOODBYE_DELAY_MS;
    this.socketFactory = config.socketFactory ?? (() => createUdpMdnsSocket());
    this.getAddresses = config.getAddresses ?? (() => listLocalLanAddresses());

    this.instanceName = config.instanceName;
    this.instanceFqdn = this.computeInstanceFqdn(config.instanceName);
    this.port = config.port;
    this.certFpPrefix = config.certFpPrefix;
    this.capabilities = [...config.capabilities];
    this.hardware = config.hardware;
    this.pairingOpen = config.pairingOpen ?? false;
  }

  getInstanceFqdn(): string {
    return this.instanceFqdn;
  }

  getHostTarget(): string {
    return this.hostTarget;
  }

  private computeInstanceFqdn(name: string): string {
    const label = sanitizeDnsLabel(name, `portato-${this.hostId.slice(0, 8) || 'host'}`);
    return `${label}.${this.serviceType}`;
  }

  private buildTxtEntries(): Record<string, string> {
    const entries: Record<string, string> = {
      v: '1',
      id: this.hostId,
      fp: this.certFpPrefix,
      cap: this.capabilities.join(','),
      name: truncateUtf8(this.instanceName, MAX_TXT_ENTRY_BYTES - 'name='.length),
      pair: this.pairingOpen ? '1' : '0',
    };
    if (this.hardware !== undefined && this.hardware.length > 0) {
      entries.hw = truncateUtf8(this.hardware, MAX_TXT_ENTRY_BYTES - 'hw='.length);
    }
    return entries;
  }

  private buildPtrRecord(ttl: number, fqdn = this.instanceFqdn): DnsPtrRecord {
    return {
      name: this.serviceType,
      type: DNS_TYPE_PTR,
      class: DNS_CLASS_IN,
      flush: false,
      ttl,
      data: fqdn,
    };
  }

  private buildSrvRecord(ttl: number, fqdn = this.instanceFqdn): DnsSrvRecord {
    return {
      name: fqdn,
      type: DNS_TYPE_SRV,
      class: DNS_CLASS_IN,
      flush: ttl > 0,
      ttl,
      data: { priority: 0, weight: 0, port: this.port, target: this.hostTarget },
    };
  }

  private buildTxtRecord(ttl: number, fqdn = this.instanceFqdn): DnsTxtRecord {
    return {
      name: fqdn,
      type: DNS_TYPE_TXT,
      class: DNS_CLASS_IN,
      flush: ttl > 0,
      ttl,
      data: this.buildTxtEntries(),
    };
  }

  private buildAddressRecords(ttl: number, addresses: LocalLanAddresses): { a: DnsARecord[]; aaaa: DnsAaaaRecord[] } {
    const flush = ttl > 0;
    const a: DnsARecord[] = [];
    for (const ip of addresses.ipv4) {
      if (parseIpv4Bytes(ip) === null) continue;
      a.push({ name: this.hostTarget, type: DNS_TYPE_A, class: DNS_CLASS_IN, flush, ttl, data: ip });
    }
    const aaaa: DnsAaaaRecord[] = [];
    for (const ip of addresses.ipv6) {
      if (parseIpv6Bytes(ip) === null) continue;
      aaaa.push({ name: this.hostTarget, type: DNS_TYPE_AAAA, class: DNS_CLASS_IN, flush, ttl, data: ip });
    }
    return { a, aaaa };
  }

  private scheduleTimer(delayMs: number, fn: () => void): ReturnType<typeof setTimeout> {
    const timer = setTimeout(() => {
      this.timers.delete(timer);
      fn();
    }, delayMs);
    timer.unref();
    this.timers.add(timer);
    return timer;
  }

  private clearTimers(): void {
    for (const timer of this.timers) {
      clearTimeout(timer);
    }
    this.timers.clear();
  }

  private sendAnnouncement(): void {
    if (this.state !== 'running' || this.socket === null) return;
    const { a, aaaa } = this.buildAddressRecords(this.ttl, this.getAddresses());
    const answers: DnsRecord[] = [
      this.buildPtrRecord(this.ttl),
      this.buildSrvRecord(this.ttl),
      this.buildTxtRecord(this.ttl),
      ...a,
      ...aaaa,
    ];
    this.socket.send(encodeDnsResponse(answers), MDNS_PORT, MDNS_ADDR);
  }

  private sendGoodbye(fqdn = this.instanceFqdn, includeAddresses = true): void {
    if (this.socket === null) return;
    const records: DnsRecord[] = [
      this.buildPtrRecord(0, fqdn),
      this.buildSrvRecord(0, fqdn),
      this.buildTxtRecord(0, fqdn),
    ];
    if (includeAddresses) {
      const { a, aaaa } = this.buildAddressRecords(0, this.getAddresses());
      records.push(...a, ...aaaa);
    }
    this.socket.send(encodeDnsResponse(records), MDNS_PORT, MDNS_ADDR);
  }

  private handleMessage(buf: Buffer): void {
    if (this.state !== 'running' || this.socket === null) return;
    try {
      this.handleMessageInner(buf);
    } catch {
      // Never allow an untrusted LAN UDP datagram to throw out of the socket listener.
    }
  }

  private handleMessageInner(buf: Buffer): void {
    if (this.state !== 'running' || this.socket === null) return;
    const packet = decodeDnsPacket(buf);
    if (packet === null || packet.isResponse) return;
    if ((packet.flags & DNS_OPCODE_MASK) !== 0) return;
    if (packet.questions.length === 0) return;

    const serviceKey = normalizeDnsName(this.serviceType);
    const instanceKey = normalizeDnsName(this.instanceFqdn);
    const hostKey = normalizeDnsName(this.hostTarget);

    let addresses: LocalLanAddresses | null = null;
    const getAddrRecords = (): { a: DnsARecord[]; aaaa: DnsAaaaRecord[] } => {
      if (addresses === null) addresses = this.getAddresses();
      return this.buildAddressRecords(this.ttl, addresses);
    };

    const answerList: DnsRecord[] = [];
    const additionalList: DnsRecord[] = [];
    const answerKeys = new Set<string>();
    const additionalKeys = new Set<string>();

    const addAnswer = (rec: DnsRecord): void => {
      const key = recordDedupKey(rec);
      if (answerKeys.has(key)) return;
      answerKeys.add(key);
      answerList.push(rec);
    };

    const addAdditional = (rec: DnsRecord): void => {
      const key = recordDedupKey(rec);
      if (answerKeys.has(key) || additionalKeys.has(key)) return;
      additionalKeys.add(key);
      additionalList.push(rec);
    };

    for (const q of packet.questions) {
      const qClass = q.class ?? DNS_CLASS_IN;
      if (qClass !== DNS_CLASS_IN && qClass !== DNS_TYPE_ANY) continue;
      const qName = normalizeDnsName(q.name);

      if (qName === serviceKey && (q.type === DNS_TYPE_PTR || q.type === DNS_TYPE_ANY)) {
        addAnswer(this.buildPtrRecord(this.ttl));
        addAdditional(this.buildSrvRecord(this.ttl));
        addAdditional(this.buildTxtRecord(this.ttl));
        const { a, aaaa } = getAddrRecords();
        for (const rec of a) addAdditional(rec);
        for (const rec of aaaa) addAdditional(rec);
      } else if (qName === instanceKey) {
        if (q.type === DNS_TYPE_SRV || q.type === DNS_TYPE_ANY) {
          addAnswer(this.buildSrvRecord(this.ttl));
          const { a, aaaa } = getAddrRecords();
          for (const rec of a) addAdditional(rec);
          for (const rec of aaaa) addAdditional(rec);
        }
        if (q.type === DNS_TYPE_TXT || q.type === DNS_TYPE_ANY) {
          addAnswer(this.buildTxtRecord(this.ttl));
        }
      } else if (qName === hostKey) {
        if (q.type === DNS_TYPE_A || q.type === DNS_TYPE_ANY) {
          const { a } = getAddrRecords();
          for (const rec of a) addAnswer(rec);
        }
        if (q.type === DNS_TYPE_AAAA || q.type === DNS_TYPE_ANY) {
          const { aaaa } = getAddrRecords();
          for (const rec of aaaa) addAnswer(rec);
        }
      }
    }

    if (answerList.length === 0) return;
    // Remove any additional that was promoted to an answer by a later question in the same packet.
    const filteredAdditionals = additionalList.filter((rec) => !answerKeys.has(recordDedupKey(rec)));
    this.socket.send(encodeDnsResponse(answerList, filteredAdditionals), MDNS_PORT, MDNS_ADDR);
  }

  /**
   * Bind the mDNS socket, send the RFC 6762 §8.3 announcement burst (0ms, 1s, 3s),
   * and start answering incoming queries.
   */
  async start(): Promise<void> {
    if (this.state === 'running') return;
    if (this.state === 'starting' && this.startPromise !== null) return this.startPromise;
    if (this.state === 'stopping' && this.stopPromise !== null) {
      await this.stopPromise;
    }

    this.state = 'starting';
    const gen = ++this.generation;
    const promise = (async () => {
      let sock: MdnsSocket;
      try {
        sock = await this.socketFactory();
      } catch (err) {
        if (this.generation === gen) this.state = 'idle';
        throw err;
      }

      if (this.state !== 'starting' || this.generation !== gen) {
        await sock.close();
        return;
      }

      this.socket = sock;
      this.unsubscribe = sock.onMessage((buf) => this.handleMessage(buf));
      this.state = 'running';

      this.sendAnnouncement();
      for (const delay of ANNOUNCE_DELAYS_MS) {
        this.scheduleTimer(delay, () => this.sendAnnouncement());
      }
    })();

    this.startPromise = promise;
    try {
      await promise;
    } finally {
      if (this.startPromise === promise) this.startPromise = null;
    }
  }

  /**
   * Update advertised metadata and re-announce immediately if running.
   */
  update(partial: MdnsAdvertiserUpdate): void {
    const oldFqdn = this.instanceFqdn;
    if (partial.instanceName !== undefined) {
      this.instanceName = partial.instanceName;
      this.instanceFqdn = this.computeInstanceFqdn(partial.instanceName);
    }
    if (partial.port !== undefined) this.port = partial.port;
    if (partial.capabilities !== undefined) this.capabilities = [...partial.capabilities];
    if (partial.pairingOpen !== undefined) this.pairingOpen = partial.pairingOpen;
    if (partial.certFpPrefix !== undefined) this.certFpPrefix = partial.certFpPrefix;
    if ('hardware' in partial) this.hardware = partial.hardware;

    if (this.state === 'running') {
      // Announce new state first so peers updating by hostId never flicker out,
      // then retire the old instance name if the sanitized DNS label changed.
      this.sendAnnouncement();
      if (normalizeDnsName(oldFqdn) !== normalizeDnsName(this.instanceFqdn)) {
        this.sendGoodbye(oldFqdn, false);
      }
    }
  }

  /**
   * Send TTL=0 goodbye packets twice (0ms, 150ms), clear all timers, and close
   * the socket cleanly.
   */
  async stop(): Promise<void> {
    if (this.state === 'idle') return;
    if (this.state === 'stopping' && this.stopPromise !== null) return this.stopPromise;

    const wasRunning = this.state === 'running';
    this.state = 'stopping';
    this.generation++;
    this.clearTimers();

    const promise = (async () => {
      if (this.unsubscribe !== null) {
        this.unsubscribe();
        this.unsubscribe = null;
      }

      const sock = this.socket;
      if (wasRunning && sock !== null) {
        this.sendGoodbye();
        if (this.goodbyeDelayMs > 0) {
          await new Promise<void>((resolve) => {
            const timer = setTimeout(() => {
              this.timers.delete(timer);
              resolve();
            }, this.goodbyeDelayMs);
            timer.unref();
            this.timers.add(timer);
          });
        }
        this.sendGoodbye();
      }

      this.clearTimers();
      this.socket = null;
      if (sock !== null) {
        await sock.close();
      }
      this.state = 'idle';
    })();

    this.stopPromise = promise;
    try {
      await promise;
    } finally {
      if (this.stopPromise === promise) this.stopPromise = null;
    }
  }
}

// ---------------------------------------------------------------------------
// MdnsBrowser
// ---------------------------------------------------------------------------

export interface DiscoveredMdnsPeer {
  hostId: string;
  name: string;
  addresses: string[];
  port: number;
  certFpPrefix: string;
  capabilities: MdnsCapability[];
  hardware?: string;
  pairingOpen?: boolean;
  lastSeenAt: number;
}

export interface MdnsBrowserConfig {
  selfHostId?: string;
  serviceType?: string;
  socketFactory?: () => Promise<MdnsSocket>;
  now?: () => number;
  queryIntervalMs?: number;
  sweepIntervalMs?: number;
}

interface PtrEntry {
  instanceName: string;
  expiresAt: number;
  seenAt: number;
  seq: number;
}

interface SrvEntry {
  port: number;
  target: string;
  targetKey: string;
  expiresAt: number;
  seenAt: number;
  seq: number;
}

interface TxtEntry {
  data: Record<string, string>;
  expiresAt: number;
  seenAt: number;
  seq: number;
}

interface AddressEntry {
  family: 4 | 6;
  expiresAt: number;
  seenAt: number;
  order: number;
  matchedSenderUntil: number;
}

interface PeerAddressCandidate {
  ip: string;
  family: 4 | 6;
  order: number;
  matchedSender: boolean;
}

function normalizeRemoteIp(address: string | undefined): string | null {
  if (!address) return null;
  const trimmed = address.trim();
  if (trimmed.length === 0) return null;
  if (parseIpv4Bytes(trimmed) !== null) return trimmed;
  const zoneIdx = trimmed.indexOf('%');
  const bare = zoneIdx >= 0 ? trimmed.slice(0, zoneIdx) : trimmed;
  const v6Bytes = parseIpv6Bytes(bare);
  if (v6Bytes === null) return null;
  const isV4Mapped = v6Bytes.subarray(0, 10).every((b) => b === 0) && v6Bytes[10] === 0xff && v6Bytes[11] === 0xff;
  if (isV4Mapped) {
    return decodeIpv4(v6Bytes, 12, 16);
  }
  return decodeIpv6(v6Bytes, 0, 16);
}

function txtGet(data: Record<string, string>, key: string): string | undefined {
  if (key in data) return data[key];
  const lower = key.toLowerCase();
  for (const [k, v] of Object.entries(data)) {
    if (k.toLowerCase() === lower) return v;
  }
  return undefined;
}

interface MdnsBrowserEvents {
  change: [peers: DiscoveredMdnsPeer[]];
}

function parseCapabilities(raw: string | undefined): MdnsCapability[] {
  if (!raw) return [];
  const caps: MdnsCapability[] = [];
  for (const token of raw.split(',')) {
    const trimmed = token.trim();
    if ((trimmed === 'inference' || trimmed === 'control') && !caps.includes(trimmed)) {
      caps.push(trimmed);
    }
  }
  return caps;
}

function parsePairingOpen(raw: string | undefined): boolean | undefined {
  if (raw === '1' || raw === 'true') return true;
  if (raw === '0' || raw === 'false') return false;
  return undefined;
}

function sortPeerAddresses(entries: PeerAddressCandidate[]): string[] {
  const ranked = entries
    .filter((e) => !(e.family === 6 && isIpv6LinkLocal(e.ip)))
    .map((e) => ({
      ip: e.ip,
      matchedSender: e.matchedSender ? 0 : 1,
      group: e.family === 4 ? 0 : 1,
      priority: e.family === 4 ? ipv4Priority(e.ip) : ipv6Priority(e.ip),
      order: e.order,
    }));
  ranked.sort((a, b) => {
    if (a.matchedSender !== b.matchedSender) return a.matchedSender - b.matchedSender;
    if (a.group !== b.group) return a.group - b.group;
    const pa = a.priority < 0 ? 99 : a.priority;
    const pb = b.priority < 0 ? 99 : b.priority;
    if (pa !== pb) return pa - pb;
    if (a.order !== b.order) return a.order - b.order;
    return a.ip.localeCompare(b.ip);
  });
  return ranked.map((r) => r.ip);
}

function clonePeer(peer: DiscoveredMdnsPeer): DiscoveredMdnsPeer {
  const copy: DiscoveredMdnsPeer = {
    hostId: peer.hostId,
    name: peer.name,
    addresses: [...peer.addresses],
    port: peer.port,
    certFpPrefix: peer.certFpPrefix,
    capabilities: [...peer.capabilities],
    lastSeenAt: peer.lastSeenAt,
  };
  if (peer.hardware !== undefined) copy.hardware = peer.hardware;
  if (peer.pairingOpen !== undefined) copy.pairingOpen = peer.pairingOpen;
  return copy;
}

function peersSemanticallyEqual(a: DiscoveredMdnsPeer, b: DiscoveredMdnsPeer): boolean {
  if (
    a.hostId !== b.hostId ||
    a.name !== b.name ||
    a.port !== b.port ||
    a.certFpPrefix !== b.certFpPrefix ||
    a.hardware !== b.hardware ||
    a.pairingOpen !== b.pairingOpen
  ) {
    return false;
  }
  if (a.addresses.length !== b.addresses.length) return false;
  for (let i = 0; i < a.addresses.length; i++) {
    if (a.addresses[i] !== b.addresses[i]) return false;
  }
  if (a.capabilities.length !== b.capabilities.length) return false;
  for (let i = 0; i < a.capabilities.length; i++) {
    if (a.capabilities[i] !== b.capabilities[i]) return false;
  }
  return true;
}

function instanceDisplayFallback(instanceName: string, serviceType: string): string {
  const normInstance = normalizeDnsName(instanceName);
  const suffix = `.${normalizeDnsName(serviceType)}`;
  if (normInstance.endsWith(suffix)) {
    const trimmed = stripTrailingDots(instanceName);
    return trimmed.slice(0, trimmed.length - suffix.length) || trimmed;
  }
  return stripTrailingDots(instanceName);
}

export class MdnsBrowser extends EventEmitter<MdnsBrowserEvents> {
  private readonly selfHostId: string | undefined;
  private readonly serviceType: string;
  private readonly serviceKey: string;
  private readonly socketFactory: () => Promise<MdnsSocket>;
  private readonly now: () => number;
  private readonly queryIntervalMs: number;
  private readonly sweepIntervalMs: number;

  private readonly ptrCache = new Map<string, PtrEntry>();
  private readonly srvCache = new Map<string, SrvEntry>();
  private readonly txtCache = new Map<string, TxtEntry>();
  private readonly addrCache = new Map<string, Map<string, AddressEntry>>();
  private readonly followUpSentAt = new Map<string, number>();

  private peersByHostId = new Map<string, DiscoveredMdnsPeer>();
  private rxSeq = 0;
  private state: LifecycleState = 'idle';
  private generation = 0;
  private socket: MdnsSocket | null = null;
  private unsubscribe: (() => void) | null = null;
  private readonly timers = new Set<ReturnType<typeof setTimeout>>();
  private queryInterval: ReturnType<typeof setInterval> | null = null;
  private sweepInterval: ReturnType<typeof setInterval> | null = null;
  private startPromise: Promise<void> | null = null;
  private stopPromise: Promise<void> | null = null;

  constructor(config: MdnsBrowserConfig = {}) {
    super();
    this.selfHostId = config.selfHostId;
    this.serviceType = stripTrailingDots(config.serviceType ?? PORTATO_SERVICE_TYPE);
    this.serviceKey = normalizeDnsName(this.serviceType);
    this.socketFactory = config.socketFactory ?? (() => createUdpMdnsSocket());
    this.now = config.now ?? (() => Date.now());
    this.queryIntervalMs = config.queryIntervalMs ?? DEFAULT_QUERY_INTERVAL_MS;
    this.sweepIntervalMs = config.sweepIntervalMs ?? Math.min(this.queryIntervalMs, DEFAULT_SWEEP_INTERVAL_MS);
  }

  /**
   * Bind the mDNS socket, send the initial PTR query burst (0ms, 1s, 3s), and
   * begin periodic querying and TTL expiration sweeps.
   */
  async start(): Promise<void> {
    if (this.state === 'running') return;
    if (this.state === 'starting' && this.startPromise !== null) return this.startPromise;
    if (this.state === 'stopping' && this.stopPromise !== null) {
      await this.stopPromise;
    }

    this.state = 'starting';
    const gen = ++this.generation;
    const promise = (async () => {
      let sock: MdnsSocket;
      try {
        sock = await this.socketFactory();
      } catch (err) {
        if (this.generation === gen) this.state = 'idle';
        throw err;
      }

      if (this.state !== 'starting' || this.generation !== gen) {
        await sock.close();
        return;
      }

      this.socket = sock;
      this.unsubscribe = sock.onMessage((buf, rinfo) => this.handleMessage(buf, rinfo));
      this.state = 'running';

      this.sendPtrQuery();
      for (const delay of ANNOUNCE_DELAYS_MS) {
        const timer = setTimeout(() => {
          this.timers.delete(timer);
          this.sendPtrQuery();
        }, delay);
        timer.unref();
        this.timers.add(timer);
      }

      if (this.queryIntervalMs > 0) {
        this.queryInterval = setInterval(() => {
          this.sendPtrQuery();
        }, this.queryIntervalMs);
        this.queryInterval.unref();
      }

      if (this.sweepIntervalMs > 0) {
        this.sweepInterval = setInterval(() => {
          this.pruneExpired();
        }, this.sweepIntervalMs);
        this.sweepInterval.unref();
      }
    })();

    this.startPromise = promise;
    try {
      await promise;
    } finally {
      if (this.startPromise === promise) this.startPromise = null;
    }
  }

  /**
   * Send an immediate PTR query right now (and prune expired peers).
   */
  refresh(): void {
    this.pruneExpired();
    this.sendPtrQuery();
  }

  /**
   * Return the current list of resolved, non-expired peers (pruning stale
   * records against `now()` first).
   */
  getPeers(): DiscoveredMdnsPeer[] {
    this.pruneExpired();
    return this.snapshotPeers();
  }

  /**
   * Clear all timers and close the mDNS socket cleanly.
   */
  async stop(): Promise<void> {
    if (this.state === 'idle') return;
    if (this.state === 'stopping' && this.stopPromise !== null) return this.stopPromise;

    this.state = 'stopping';
    this.generation++;
    this.clearTimers();

    const promise = (async () => {
      if (this.unsubscribe !== null) {
        this.unsubscribe();
        this.unsubscribe = null;
      }
      const sock = this.socket;
      this.socket = null;
      if (sock !== null) {
        await sock.close();
      }
      this.state = 'idle';
    })();

    this.stopPromise = promise;
    try {
      await promise;
    } finally {
      if (this.stopPromise === promise) this.stopPromise = null;
    }
  }

  private clearTimers(): void {
    for (const timer of this.timers) {
      clearTimeout(timer);
    }
    this.timers.clear();
    if (this.queryInterval !== null) {
      clearInterval(this.queryInterval);
      this.queryInterval = null;
    }
    if (this.sweepInterval !== null) {
      clearInterval(this.sweepInterval);
      this.sweepInterval = null;
    }
  }

  private sendPtrQuery(): void {
    if (this.state !== 'running' || this.socket === null) return;
    this.socket.send(encodeDnsQuery([{ name: this.serviceType, type: DNS_TYPE_PTR }]), MDNS_PORT, MDNS_ADDR);
  }

  private maybeSendFollowUp(key: string, questions: DnsQuestion[], nowMs: number): void {
    if (this.state !== 'running' || this.socket === null || questions.length === 0) return;
    const last = this.followUpSentAt.get(key);
    if (last !== undefined && nowMs - last < FOLLOW_UP_QUERY_COOLDOWN_MS) return;
    let encoded: Buffer;
    try {
      encoded = encodeDnsQuery(questions);
    } catch {
      // Untrusted peer names containing literal dots or non-UTF-8 expansion bytes
      // cannot be re-encoded as dot-separated DNS names; ignore safely.
      return;
    }
    if (this.followUpSentAt.size >= MAX_MDNS_CACHE_ENTRIES && !this.followUpSentAt.has(key)) {
      const oldestKey = this.followUpSentAt.keys().next().value;
      if (oldestKey !== undefined) this.followUpSentAt.delete(oldestKey);
    }
    this.followUpSentAt.set(key, nowMs);
    this.socket.send(encoded, MDNS_PORT, MDNS_ADDR);
  }

  private setBounded<K, V>(map: Map<K, V>, key: K, value: V): void {
    if (map.size >= MAX_MDNS_CACHE_ENTRIES && !map.has(key)) {
      const oldestKey = map.keys().next().value;
      if (oldestKey !== undefined) map.delete(oldestKey);
    }
    map.set(key, value);
  }

  private handleMessage(buf: Buffer, rinfo?: MdnsRemoteInfo): void {
    if (this.state !== 'running') return;
    try {
      this.handleMessageInner(buf, rinfo);
    } catch {
      // Never allow an untrusted LAN UDP datagram to throw out of the socket listener.
    }
  }

  private handleMessageInner(buf: Buffer, rinfo?: MdnsRemoteInfo): void {
    if (this.state !== 'running') return;
    const packet = decodeDnsPacket(buf);
    if (packet === null || !packet.isResponse) return;
    if ((packet.flags & DNS_OPCODE_MASK) !== 0 || (packet.flags & DNS_RCODE_MASK) !== 0) return;

    const nowMs = this.now();
    const seq = ++this.rxSeq;
    const senderIp = normalizeRemoteIp(rinfo?.address);
    const records = [...packet.answers, ...packet.additionals];
    if (records.length === 0) return;

    // Track per-(hostTarget, family) cache-flush updates within this single packet
    // so multi-IP announcements keep all IPs from the packet while dropping stale IPs.
    const flushedV4 = new Map<string, Set<string>>();
    const flushedV6 = new Map<string, Set<string>>();
    const touchedPtrInstances = new Set<string>();
    const touchedSrvTargets = new Set<string>();

    for (let wireOrder = 0; wireOrder < records.length; wireOrder++) {
      const rec = records[wireOrder]!;
      if ((rec.class ?? DNS_CLASS_IN) !== DNS_CLASS_IN) continue;
      const ownerKey = normalizeDnsName(rec.name);

      switch (rec.type) {
        case DNS_TYPE_PTR: {
          if (ownerKey !== this.serviceKey) break;
          const instanceKey = normalizeDnsName(rec.data);
          if (instanceKey === '') break;
          if (rec.ttl === 0) {
            this.ptrCache.delete(instanceKey);
            this.srvCache.delete(instanceKey);
            this.txtCache.delete(instanceKey);
            touchedPtrInstances.delete(instanceKey);
          } else {
            this.setBounded(this.ptrCache, instanceKey, {
              instanceName: stripTrailingDots(rec.data),
              expiresAt: nowMs + rec.ttl * 1000,
              seenAt: nowMs,
              seq,
            });
            touchedPtrInstances.add(instanceKey);
          }
          break;
        }

        case DNS_TYPE_SRV: {
          if (rec.ttl === 0) {
            this.srvCache.delete(ownerKey);
            this.ptrCache.delete(ownerKey);
            this.txtCache.delete(ownerKey);
          } else {
            const target = stripTrailingDots(rec.data.target);
            const targetKey = normalizeDnsName(target);
            this.setBounded(this.srvCache, ownerKey, {
              port: rec.data.port,
              target,
              targetKey,
              expiresAt: nowMs + rec.ttl * 1000,
              seenAt: nowMs,
              seq,
            });
            if (targetKey !== '') touchedSrvTargets.add(targetKey);
          }
          break;
        }

        case DNS_TYPE_TXT: {
          if (rec.ttl === 0) {
            this.txtCache.delete(ownerKey);
          } else {
            this.setBounded(this.txtCache, ownerKey, {
              data: { ...rec.data },
              expiresAt: nowMs + rec.ttl * 1000,
              seenAt: nowMs,
              seq,
            });
          }
          break;
        }

        case DNS_TYPE_A: {
          let map = this.addrCache.get(ownerKey);
          if (rec.ttl === 0) {
            if (map !== undefined) {
              map.delete(rec.data);
              if (map.size === 0) this.addrCache.delete(ownerKey);
            }
          } else {
            if (map === undefined) {
              map = new Map<string, AddressEntry>();
              this.setBounded(this.addrCache, ownerKey, map);
            }
            if (rec.flush) {
              let kept = flushedV4.get(ownerKey);
              if (kept === undefined) {
                kept = new Set<string>();
                flushedV4.set(ownerKey, kept);
              }
              kept.add(rec.data);
            }
            const prev = map.get(rec.data);
            const ttlMs = rec.ttl * 1000;
            const prevMatchedUntil = prev !== undefined && prev.expiresAt > nowMs ? prev.matchedSenderUntil : 0;
            map.set(rec.data, {
              family: 4,
              expiresAt: nowMs + ttlMs,
              seenAt: nowMs,
              order: wireOrder,
              matchedSenderUntil:
                senderIp !== null && rec.data === senderIp
                  ? nowMs + Math.min(ttlMs, MAX_SENDER_MATCH_TTL_MS)
                  : prevMatchedUntil,
            });
          }
          break;
        }

        case DNS_TYPE_AAAA: {
          let map = this.addrCache.get(ownerKey);
          if (rec.ttl === 0) {
            if (map !== undefined) {
              map.delete(rec.data);
              if (map.size === 0) this.addrCache.delete(ownerKey);
            }
          } else {
            const isLinkLocal = isIpv6LinkLocal(rec.data);
            if (rec.flush) {
              let kept = flushedV6.get(ownerKey);
              if (kept === undefined) {
                kept = new Set<string>();
                flushedV6.set(ownerKey, kept);
              }
              if (!isLinkLocal) {
                kept.add(rec.data);
              }
            }
            if (!isLinkLocal) {
              if (map === undefined) {
                map = new Map<string, AddressEntry>();
                this.setBounded(this.addrCache, ownerKey, map);
              }
              const prev = map.get(rec.data);
              const ttlMs = rec.ttl * 1000;
              const prevMatchedUntil = prev !== undefined && prev.expiresAt > nowMs ? prev.matchedSenderUntil : 0;
              map.set(rec.data, {
                family: 6,
                expiresAt: nowMs + ttlMs,
                seenAt: nowMs,
                order: wireOrder,
                matchedSenderUntil:
                  senderIp !== null && rec.data === senderIp
                    ? nowMs + Math.min(ttlMs, MAX_SENDER_MATCH_TTL_MS)
                    : prevMatchedUntil,
              });
            }
          }
          break;
        }
      }
    }

    // Apply per-packet RFC 6762 §10.2 cache-flush replacements per (target, family).
    for (const [targetKey, keptIps] of flushedV4) {
      const map = this.addrCache.get(targetKey);
      if (!map) continue;
      for (const [ip, entry] of map) {
        if (entry.family === 4 && !keptIps.has(ip)) {
          map.delete(ip);
        }
      }
      if (map.size === 0) this.addrCache.delete(targetKey);
    }
    for (const [targetKey, keptIps] of flushedV6) {
      const map = this.addrCache.get(targetKey);
      if (!map) continue;
      for (const [ip, entry] of map) {
        if (entry.family === 6 && !keptIps.has(ip)) {
          map.delete(ip);
        }
      }
      if (map.size === 0) this.addrCache.delete(targetKey);
    }

    // Reconcile state first so changes emit promptly, then query any missing follow-up records.
    this.reconcile(nowMs);

    // Follow-up queries when PTR arrived without SRV/TXT or SRV arrived without A/AAAA.
    for (const instanceKey of touchedPtrInstances) {
      const ptr = this.ptrCache.get(instanceKey);
      if (!ptr) continue;
      const srv = this.srvCache.get(instanceKey);
      const txt = this.txtCache.get(instanceKey);
      const questions: DnsQuestion[] = [];
      if (!srv || srv.expiresAt <= nowMs) {
        questions.push({ name: ptr.instanceName, type: DNS_TYPE_SRV });
      }
      if (!txt || txt.expiresAt <= nowMs) {
        questions.push({ name: ptr.instanceName, type: DNS_TYPE_TXT });
      }
      if (questions.length > 0) {
        this.maybeSendFollowUp(`inst:${instanceKey}`, questions, nowMs);
      } else if (srv && !this.hasLiveAddress(srv.targetKey, nowMs)) {
        touchedSrvTargets.add(srv.targetKey);
      }
    }

    for (const targetKey of touchedSrvTargets) {
      if (this.hasLiveAddress(targetKey, nowMs)) continue;
      // Only query targets referenced by a known service instance.
      let targetName: string | null = null;
      for (const [instanceKey, srv] of this.srvCache) {
        if (srv.targetKey === targetKey && this.ptrCache.has(instanceKey)) {
          targetName = srv.target;
          break;
        }
      }
      if (targetName !== null) {
        this.maybeSendFollowUp(
          `addr:${targetKey}`,
          [
            { name: targetName, type: DNS_TYPE_A },
            { name: targetName, type: DNS_TYPE_AAAA },
          ],
          nowMs,
        );
      }
    }
  }

  private hasLiveAddress(targetKey: string, nowMs: number): boolean {
    const map = this.addrCache.get(targetKey);
    if (!map) return false;
    for (const [ip, entry] of map) {
      if (entry.expiresAt > nowMs && !(entry.family === 6 && isIpv6LinkLocal(ip))) return true;
    }
    return false;
  }

  private pruneExpired(): void {
    this.reconcile(this.now());
  }

  private reconcile(nowMs: number): void {
    for (const [key, entry] of this.ptrCache) {
      if (entry.expiresAt <= nowMs) this.ptrCache.delete(key);
    }
    for (const [key, entry] of this.srvCache) {
      if (entry.expiresAt <= nowMs) this.srvCache.delete(key);
    }
    for (const [key, entry] of this.txtCache) {
      if (entry.expiresAt <= nowMs) this.txtCache.delete(key);
    }
    for (const [targetKey, addrMap] of this.addrCache) {
      for (const [ip, entry] of addrMap) {
        if (entry.expiresAt <= nowMs) addrMap.delete(ip);
      }
      if (addrMap.size === 0) this.addrCache.delete(targetKey);
    }

    for (const [key, sentAt] of this.followUpSentAt) {
      if (nowMs - sentAt >= FOLLOW_UP_QUERY_COOLDOWN_MS * 2) {
        this.followUpSentAt.delete(key);
      }
    }

    const nextPeers = new Map<string, { peer: DiscoveredMdnsPeer; freshness: number }>();

    for (const [instanceKey, ptr] of this.ptrCache) {
      const srv = this.srvCache.get(instanceKey);
      const txt = this.txtCache.get(instanceKey);
      if (!srv || !txt) continue;

      if (txtGet(txt.data, 'v') !== '1') continue;
      const hostId = txtGet(txt.data, 'id')?.trim();
      if (!hostId) continue;
      if (this.selfHostId !== undefined && hostId === this.selfHostId) continue;
      if (!Number.isInteger(srv.port) || srv.port < 1 || srv.port > 0xffff) continue;

      const addrMap = this.addrCache.get(srv.targetKey);
      if (!addrMap || addrMap.size === 0) continue;

      const liveAddrs: PeerAddressCandidate[] = [];
      let latestAddrSeen = 0;
      for (const [ip, entry] of addrMap) {
        if (entry.expiresAt > nowMs) {
          if (entry.family === 6 && isIpv6LinkLocal(ip)) continue;
          liveAddrs.push({
            ip,
            family: entry.family,
            order: entry.order,
            matchedSender: entry.matchedSenderUntil > nowMs,
          });
          if (entry.seenAt > latestAddrSeen) latestAddrSeen = entry.seenAt;
        }
      }
      if (liveAddrs.length === 0) continue;

      const lastSeenAt = Math.max(ptr.seenAt, srv.seenAt, txt.seenAt, latestAddrSeen);
      const freshness = Math.max(ptr.seq, srv.seq, txt.seq);
      const existing = nextPeers.get(hostId);
      if (
        existing !== undefined &&
        (existing.peer.lastSeenAt > lastSeenAt ||
          (existing.peer.lastSeenAt === lastSeenAt && existing.freshness > freshness))
      ) {
        continue;
      }

      const txtName = txtGet(txt.data, 'name');
      const txtHw = txtGet(txt.data, 'hw');
      const peer: DiscoveredMdnsPeer = {
        hostId,
        name:
          txtName !== undefined && txtName.length > 0
            ? txtName
            : instanceDisplayFallback(ptr.instanceName, this.serviceType),
        addresses: sortPeerAddresses(liveAddrs),
        port: srv.port,
        certFpPrefix: txtGet(txt.data, 'fp') ?? '',
        capabilities: parseCapabilities(txtGet(txt.data, 'cap')),
        lastSeenAt,
      };
      if (txtHw !== undefined && txtHw.length > 0) {
        peer.hardware = txtHw;
      }
      const pairingOpen = parsePairingOpen(txtGet(txt.data, 'pair'));
      if (pairingOpen !== undefined) {
        peer.pairingOpen = pairingOpen;
      }

      nextPeers.set(hostId, { peer, freshness });
    }

    let changed = nextPeers.size !== this.peersByHostId.size;
    if (!changed) {
      for (const [hostId, { peer: nextPeer }] of nextPeers) {
        const prevPeer = this.peersByHostId.get(hostId);
        if (prevPeer === undefined || !peersSemanticallyEqual(prevPeer, nextPeer)) {
          changed = true;
          break;
        }
      }
    }

    const updatedMap = new Map<string, DiscoveredMdnsPeer>();
    for (const [hostId, { peer }] of nextPeers) {
      updatedMap.set(hostId, peer);
    }
    this.peersByHostId = updatedMap;
    if (changed) {
      this.emit('change', this.snapshotPeers());
    }
  }

  private snapshotPeers(): DiscoveredMdnsPeer[] {
    return Array.from(this.peersByHostId.values())
      .sort((a, b) => a.hostId.localeCompare(b.hostId))
      .map(clonePeer);
  }
}
