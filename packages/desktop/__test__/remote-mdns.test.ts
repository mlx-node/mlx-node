import { EventEmitter } from 'node:events';
import type { NetworkInterfaceInfo } from 'node:os';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  DEFAULT_MDNS_TTL,
  DNS_CLASS_FLUSH,
  DNS_CLASS_IN,
  DNS_TYPE_A,
  DNS_TYPE_AAAA,
  DNS_TYPE_ANY,
  DNS_TYPE_PTR,
  DNS_TYPE_SRV,
  DNS_TYPE_TXT,
  type DiscoveredMdnsPeer,
  type DnsRecord,
  type LocalLanAddresses,
  MDNS_ADDR,
  MDNS_PORT,
  MdnsAdvertiser,
  MdnsBrowser,
  type MdnsMessageHandler,
  type MdnsSocket,
  PORTATO_SERVICE_TYPE,
  type UdpDgramSocket,
  createUdpMdnsSocket,
  decodeDnsPacket,
  decodeTxtData,
  encodeDnsQuery,
  encodeDnsResponse,
  encodeTxtData,
  listLocalLanAddresses,
  sanitizeDnsLabel,
} from '../src/remote/mdns.js';

interface RecordedDatagram {
  from: string;
  buf: Buffer;
  port: number;
  address: string;
}

interface MockMdnsBus {
  createSocketFactory: (peerAddress?: string) => () => Promise<MdnsSocket>;
  inject: (buf: Buffer, fromAddress?: string, fromPort?: number) => void;
  sent: RecordedDatagram[];
  openCount: () => number;
}

/**
 * In-memory multicast bus implementing the `MdnsSocket` seam, including
 * multicast loopback (senders also receive their own datagrams, matching
 * `multicastLoopback = true` on real UDP sockets).
 */
function createMockMdnsBus(): MockMdnsBus {
  const endpoints = new Set<{
    address: string;
    handlers: Set<MdnsMessageHandler>;
    closed: boolean;
  }>();
  const sent: RecordedDatagram[] = [];
  let nextIpOctet = 10;

  const deliver = (buf: Buffer, fromAddress: string, fromPort: number): void => {
    const copy = Buffer.from(buf);
    for (const ep of Array.from(endpoints)) {
      if (ep.closed) continue;
      for (const cb of Array.from(ep.handlers)) {
        cb(copy, { address: fromAddress, port: fromPort });
      }
    }
  };

  return {
    sent,
    openCount: () => endpoints.size,
    inject(buf: Buffer, fromAddress = '192.168.1.99', fromPort = MDNS_PORT): void {
      deliver(buf, fromAddress, fromPort);
    },
    createSocketFactory(peerAddress?: string): () => Promise<MdnsSocket> {
      return async () => {
        const address = peerAddress ?? `192.168.1.${nextIpOctet++}`;
        const endpoint = {
          address,
          handlers: new Set<MdnsMessageHandler>(),
          closed: false,
        };
        endpoints.add(endpoint);

        return {
          send(buf: Buffer, port: number, dstAddress: string): void {
            if (endpoint.closed) return;
            const copy = Buffer.from(buf);
            sent.push({ from: address, buf: copy, port, address: dstAddress });
            deliver(copy, address, MDNS_PORT);
          },
          onMessage(cb: MdnsMessageHandler): () => void {
            endpoint.handlers.add(cb);
            return () => {
              endpoint.handlers.delete(cb);
            };
          },
          async close(): Promise<void> {
            endpoint.closed = true;
            endpoint.handlers.clear();
            endpoints.delete(endpoint);
          },
        };
      };
    },
  };
}

function makeIface(address: string, family: 'IPv4' | 'IPv6', internal = false): NetworkInterfaceInfo {
  if (family === 'IPv4') {
    return {
      address,
      netmask: '255.255.255.0',
      family: 'IPv4',
      mac: '00:11:22:33:44:55',
      internal,
      cidr: `${address}/24`,
    };
  }
  return {
    address,
    netmask: 'ffff:ffff:ffff:ffff::',
    family: 'IPv6',
    mac: '00:11:22:33:44:55',
    internal,
    scopeid: 0,
    cidr: `${address}/64`,
  };
}

function encodeRawLabel(label: string): Buffer {
  const b = Buffer.from(label, 'utf8');
  return Buffer.concat([Buffer.from([b.length]), b]);
}

afterEach(() => {
  vi.useRealTimers();
});

// ---------------------------------------------------------------------------
// 1. Wire Codec Round-Trip & Compression Pointers
// ---------------------------------------------------------------------------

describe('DNS / mDNS wire codec', () => {
  it('round-trips queries with PTR, SRV, TXT, A, AAAA, ANY and QU bit', () => {
    const packet = encodeDnsQuery([
      { name: `${PORTATO_SERVICE_TYPE}.`, type: DNS_TYPE_PTR },
      { name: 'Studio._portato._tcp.local', type: DNS_TYPE_ANY, unicastResponse: true },
      { name: 'portato-abcd1234.local', type: DNS_TYPE_A },
      { name: 'portato-abcd1234.local', type: DNS_TYPE_AAAA },
    ]);

    const decoded = decodeDnsPacket(packet);
    expect(decoded).not.toBeNull();
    expect(decoded!.isResponse).toBe(false);
    expect(decoded!.authoritative).toBe(false);
    expect(decoded!.questions).toEqual([
      { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, class: DNS_CLASS_IN, unicastResponse: false },
      { name: 'Studio._portato._tcp.local', type: DNS_TYPE_ANY, class: DNS_CLASS_IN, unicastResponse: true },
      { name: 'portato-abcd1234.local', type: DNS_TYPE_A, class: DNS_CLASS_IN, unicastResponse: false },
      { name: 'portato-abcd1234.local', type: DNS_TYPE_AAAA, class: DNS_CLASS_IN, unicastResponse: false },
    ]);
  });

  it('round-trips responses with PTR, SRV, TXT, A, AAAA and cache-flush bit', () => {
    const answers: DnsRecord[] = [
      {
        name: PORTATO_SERVICE_TYPE,
        type: DNS_TYPE_PTR,
        ttl: 120,
        flush: false,
        data: 'Mac Studio._portato._tcp.local',
      },
    ];
    const additionals: DnsRecord[] = [
      {
        name: 'Mac Studio._portato._tcp.local',
        type: DNS_TYPE_SRV,
        ttl: 120,
        flush: true,
        data: { priority: 0, weight: 5, port: 8443, target: 'portato-a1b2c3d4.local' },
      },
      {
        name: 'Mac Studio._portato._tcp.local',
        type: DNS_TYPE_TXT,
        ttl: 120,
        flush: true,
        data: {
          v: '1',
          id: 'a1b2c3d4e5f6',
          fp: 'deadbeef01',
          cap: 'inference,control',
          name: 'Mac Studio (M4 Max) v2.0 = fast',
          hw: 'Apple M4 Max 128GB',
          pair: '1',
        },
      },
      {
        name: 'portato-a1b2c3d4.local',
        type: DNS_TYPE_A,
        ttl: 120,
        flush: true,
        data: '192.168.1.42',
      },
      {
        name: 'portato-a1b2c3d4.local',
        type: DNS_TYPE_AAAA,
        ttl: 120,
        flush: true,
        data: 'fe80::1',
      },
      {
        name: 'portato-a1b2c3d4.local',
        type: DNS_TYPE_AAAA,
        ttl: 120,
        flush: true,
        data: '2001:db8:0:1:2:3:4:5',
      },
      {
        name: 'portato-a1b2c3d4.local',
        type: DNS_TYPE_AAAA,
        ttl: 120,
        flush: true,
        data: '::1',
      },
    ];

    const wire = encodeDnsResponse(answers, additionals);
    const decoded = decodeDnsPacket(wire);
    expect(decoded).not.toBeNull();
    expect(decoded!.isResponse).toBe(true);
    expect(decoded!.authoritative).toBe(true);
    expect(decoded!.answers).toEqual([
      {
        name: PORTATO_SERVICE_TYPE,
        type: DNS_TYPE_PTR,
        class: DNS_CLASS_IN,
        flush: false,
        ttl: 120,
        data: 'Mac Studio._portato._tcp.local',
      },
    ]);
    expect(decoded!.additionals).toEqual([
      {
        name: 'Mac Studio._portato._tcp.local',
        type: DNS_TYPE_SRV,
        class: DNS_CLASS_IN,
        flush: true,
        ttl: 120,
        data: { priority: 0, weight: 5, port: 8443, target: 'portato-a1b2c3d4.local' },
      },
      {
        name: 'Mac Studio._portato._tcp.local',
        type: DNS_TYPE_TXT,
        class: DNS_CLASS_IN,
        flush: true,
        ttl: 120,
        data: {
          v: '1',
          id: 'a1b2c3d4e5f6',
          fp: 'deadbeef01',
          cap: 'inference,control',
          name: 'Mac Studio (M4 Max) v2.0 = fast',
          hw: 'Apple M4 Max 128GB',
          pair: '1',
        },
      },
      {
        name: 'portato-a1b2c3d4.local',
        type: DNS_TYPE_A,
        class: DNS_CLASS_IN,
        flush: true,
        ttl: 120,
        data: '192.168.1.42',
      },
      {
        name: 'portato-a1b2c3d4.local',
        type: DNS_TYPE_AAAA,
        class: DNS_CLASS_IN,
        flush: true,
        ttl: 120,
        data: 'fe80::1',
      },
      {
        name: 'portato-a1b2c3d4.local',
        type: DNS_TYPE_AAAA,
        class: DNS_CLASS_IN,
        flush: true,
        ttl: 120,
        data: '2001:db8:0:1:2:3:4:5',
      },
      {
        name: 'portato-a1b2c3d4.local',
        type: DNS_TYPE_AAAA,
        class: DNS_CLASS_IN,
        flush: true,
        ttl: 120,
        data: '::1',
      },
    ]);
  });

  it('skips TXT entries exceeding 255 UTF-8 bytes cleanly and preserves empty TXT', () => {
    const oversized = 'x'.repeat(252); // "big=" (4) + 252 = 256 bytes > 255
    const maxAllowed = 'y'.repeat(251); // "ok=" (3) + 251 = 254 bytes <= 255
    const encoded = encodeTxtData({
      big: oversized,
      ok: maxAllowed,
      v: '1',
    });
    const decoded = decodeTxtData(encoded);
    expect(decoded).toEqual({ ok: maxAllowed, v: '1' });

    // Only oversized entry -> valid RFC 6763 single 0x00 empty TXT
    const emptyBuf = encodeTxtData({ huge: 'z'.repeat(300) });
    expect(emptyBuf).toEqual(Buffer.from([0x00]));
    expect(decodeTxtData(emptyBuf)).toEqual({});
  });

  it('decodes DNS compression pointers across owner names, PTR rdata, and SRV targets', () => {
    // Construct a compressed response packet manually:
    // Offset 12: "_portato._tcp.local\0" (service name)
    //   12: 0x08 "_portato" (9 bytes -> 21)
    //   21: 0x04 "_tcp" (5 bytes -> 26)
    //   26: 0x05 "local" (6 bytes -> 32)
    //   32: 0x00 (1 byte -> 33)
    const header = Buffer.alloc(12);
    header.writeUInt16BE(0x8400, 2); // QR=1, AA=1
    header.writeUInt16BE(2, 6); // ANCOUNT=2 (PTR + SRV)
    header.writeUInt16BE(1, 10); // ARCOUNT=1 (unknown OPT/NSEC to verify graceful skipping)

    const serviceName = Buffer.concat([
      encodeRawLabel('_portato'),
      encodeRawLabel('_tcp'),
      encodeRawLabel('local'),
      Buffer.from([0x00]),
    ]);
    const localOffset = 12 + 9 + 5; // 26
    const ptrOffset = 12; // 12

    // PTR rdata: "Studio" + pointer to offset 12 ("_portato._tcp.local")
    const ptrRdata = Buffer.concat([encodeRawLabel('Studio'), Buffer.from([0xc0, ptrOffset])]);
    const ptrMeta = Buffer.alloc(10);
    ptrMeta.writeUInt16BE(DNS_TYPE_PTR, 0);
    ptrMeta.writeUInt16BE(DNS_CLASS_IN, 2);
    ptrMeta.writeUInt32BE(120, 4);
    ptrMeta.writeUInt16BE(ptrRdata.length, 8);

    // PTR record ends at: 12 + serviceName.length + 10 + ptrRdata.length
    const instanceNameOffset = 12 + serviceName.length + 10;

    // SRV owner name: pointer to instanceNameOffset ("Studio._portato._tcp.local")
    // SRV target: "portato-12345678" + pointer to localOffset ("local")
    const srvOwner = Buffer.from([0xc0, instanceNameOffset]);
    const srvHeader = Buffer.alloc(6);
    srvHeader.writeUInt16BE(0, 0);
    srvHeader.writeUInt16BE(0, 2);
    srvHeader.writeUInt16BE(9443, 4);
    const srvTarget = Buffer.concat([encodeRawLabel('portato-12345678'), Buffer.from([0xc0, localOffset])]);
    const srvRdata = Buffer.concat([srvHeader, srvTarget]);
    const srvMeta = Buffer.alloc(10);
    srvMeta.writeUInt16BE(DNS_TYPE_SRV, 0);
    srvMeta.writeUInt16BE(DNS_CLASS_IN | DNS_CLASS_FLUSH, 2);
    srvMeta.writeUInt32BE(120, 4);
    srvMeta.writeUInt16BE(srvRdata.length, 8);

    // Additional NSEC (type 47) record to verify unknown RR types are skipped safely.
    const nsecOwner = Buffer.from([0xc0, instanceNameOffset]);
    const nsecRdata = Buffer.from([0xc0, instanceNameOffset, 0x00, 0x01, 0x40]);
    const nsecMeta = Buffer.alloc(10);
    nsecMeta.writeUInt16BE(47, 0);
    nsecMeta.writeUInt16BE(DNS_CLASS_IN | DNS_CLASS_FLUSH, 2);
    nsecMeta.writeUInt32BE(120, 4);
    nsecMeta.writeUInt16BE(nsecRdata.length, 8);

    const packet = Buffer.concat([
      header,
      serviceName,
      ptrMeta,
      ptrRdata,
      srvOwner,
      srvMeta,
      srvRdata,
      nsecOwner,
      nsecMeta,
      nsecRdata,
    ]);

    const decoded = decodeDnsPacket(packet);
    expect(decoded).not.toBeNull();
    expect(decoded!.answers).toEqual([
      {
        name: PORTATO_SERVICE_TYPE,
        type: DNS_TYPE_PTR,
        class: DNS_CLASS_IN,
        flush: false,
        ttl: 120,
        data: 'Studio._portato._tcp.local',
      },
      {
        name: 'Studio._portato._tcp.local',
        type: DNS_TYPE_SRV,
        class: DNS_CLASS_IN,
        flush: true,
        ttl: 120,
        data: { priority: 0, weight: 0, port: 9443, target: 'portato-12345678.local' },
      },
    ]);
    expect(decoded!.additionals).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// 2. Malformed, Truncated & Adversarial Packets
// ---------------------------------------------------------------------------

describe('decodeDnsPacket safety against untrusted packets', () => {
  it('returns null on empty and truncated headers', () => {
    expect(decodeDnsPacket(Buffer.alloc(0))).toBeNull();
    expect(decodeDnsPacket(Buffer.alloc(11))).toBeNull();

    // Header claiming 1 question with no question bytes
    const qHeader = Buffer.alloc(12);
    qHeader.writeUInt16BE(1, 4);
    expect(decodeDnsPacket(qHeader)).toBeNull();

    // Header claiming 1 answer with no answer bytes
    const aHeader = Buffer.alloc(12);
    aHeader.writeUInt16BE(0x8400, 2);
    aHeader.writeUInt16BE(1, 6);
    expect(decodeDnsPacket(aHeader)).toBeNull();
  });

  it('returns null on truncated labels, invalid label type bits, and truncated rdata', () => {
    const valid = encodeDnsResponse([
      {
        name: 'host.local',
        type: DNS_TYPE_A,
        ttl: 60,
        data: '10.0.0.5',
      },
    ]);
    // Every prefix of a valid packet shorter than full length must return null.
    for (let len = 0; len < valid.length; len++) {
      if (len === 12) continue; // 12-byte header with ancount=1 is also invalid!
      expect(decodeDnsPacket(valid.subarray(0, len))).toBeNull();
    }
    expect(decodeDnsPacket(valid.subarray(0, 12))).toBeNull();

    // Invalid label high bits (0x40 and 0x80)
    for (const badTag of [0x41, 0x81]) {
      const buf = Buffer.alloc(18);
      buf.writeUInt16BE(1, 4); // 1 question
      buf[12] = badTag;
      expect(decodeDnsPacket(buf)).toBeNull();
    }

    // Wrong rdlength for A (3 bytes instead of 4)
    const badA = Buffer.alloc(12 + 1 + 10 + 3);
    badA.writeUInt16BE(0x8400, 2);
    badA.writeUInt16BE(1, 6);
    badA[12] = 0x00;
    badA.writeUInt16BE(DNS_TYPE_A, 13);
    badA.writeUInt16BE(DNS_CLASS_IN, 15);
    badA.writeUInt32BE(60, 17);
    badA.writeUInt16BE(3, 21);
    expect(decodeDnsPacket(badA)).toBeNull();

    // Wrong rdlength for AAAA (15 bytes instead of 16)
    const badAAAA = Buffer.alloc(12 + 1 + 10 + 15);
    badAAAA.writeUInt16BE(0x8400, 2);
    badAAAA.writeUInt16BE(1, 6);
    badAAAA[12] = 0x00;
    badAAAA.writeUInt16BE(DNS_TYPE_AAAA, 13);
    badAAAA.writeUInt16BE(DNS_CLASS_IN, 15);
    badAAAA.writeUInt32BE(60, 17);
    badAAAA.writeUInt16BE(15, 21);
    expect(decodeDnsPacket(badAAAA)).toBeNull();

    // Truncated TXT string inside rdata (declares 20-byte string inside 5-byte rdata)
    const badTxt = Buffer.alloc(12 + 1 + 10 + 5);
    badTxt.writeUInt16BE(0x8400, 2);
    badTxt.writeUInt16BE(1, 6);
    badTxt[12] = 0x00;
    badTxt.writeUInt16BE(DNS_TYPE_TXT, 13);
    badTxt.writeUInt16BE(DNS_CLASS_IN, 15);
    badTxt.writeUInt32BE(60, 17);
    badTxt.writeUInt16BE(5, 21);
    badTxt[23] = 20;
    expect(decodeDnsPacket(badTxt)).toBeNull();

    // SRV rdata too short (6 bytes with no target name)
    const badSrv = Buffer.alloc(12 + 1 + 10 + 6);
    badSrv.writeUInt16BE(0x8400, 2);
    badSrv.writeUInt16BE(1, 6);
    badSrv[12] = 0x00;
    badSrv.writeUInt16BE(DNS_TYPE_SRV, 13);
    badSrv.writeUInt16BE(DNS_CLASS_IN, 15);
    badSrv.writeUInt32BE(60, 17);
    badSrv.writeUInt16BE(6, 21);
    expect(decodeDnsPacket(badSrv)).toBeNull();
  });

  it('returns null on DNS compression pointer loops, out-of-bounds pointers, and jump limits', () => {
    // 1. Self-pointing pointer at offset 12 -> 12
    const selfLoop = Buffer.alloc(18);
    selfLoop.writeUInt16BE(1, 4);
    selfLoop[12] = 0xc0;
    selfLoop[13] = 0x0c;
    expect(decodeDnsPacket(selfLoop)).toBeNull();

    // 2. Mutual 2-node loop: offset 12 -> 14 -> 12
    const mutualLoop = Buffer.alloc(20);
    mutualLoop.writeUInt16BE(1, 4);
    mutualLoop[12] = 0xc0;
    mutualLoop[13] = 0x0e;
    mutualLoop[14] = 0xc0;
    mutualLoop[15] = 0x0c;
    expect(decodeDnsPacket(mutualLoop)).toBeNull();

    // 3. Label followed by backward pointer to itself: offset 12: 0x01 'a' 0xc0 0x0c
    const labelLoop = Buffer.alloc(20);
    labelLoop.writeUInt16BE(1, 4);
    labelLoop[12] = 0x01;
    labelLoop[13] = 0x61; // 'a'
    labelLoop[14] = 0xc0;
    labelLoop[15] = 0x0c;
    expect(decodeDnsPacket(labelLoop)).toBeNull();

    // 4. Pointer into 12-byte DNS header (ptr = 4)
    const headerPtr = Buffer.alloc(18);
    headerPtr.writeUInt16BE(1, 4);
    headerPtr[12] = 0xc0;
    headerPtr[13] = 0x04;
    expect(decodeDnsPacket(headerPtr)).toBeNull();

    // 5. Out-of-bounds pointer (ptr = 99)
    const oobPtr = Buffer.alloc(18);
    oobPtr.writeUInt16BE(1, 4);
    oobPtr[12] = 0xc0;
    oobPtr[13] = 99;
    expect(decodeDnsPacket(oobPtr)).toBeNull();

    // 6. Truncated 1-byte pointer at end of buffer
    const truncatedPtr = Buffer.alloc(13);
    truncatedPtr.writeUInt16BE(1, 4);
    truncatedPtr[12] = 0xc0;
    expect(decodeDnsPacket(truncatedPtr)).toBeNull();

    // 7. Chain of 35 pointer jumps (exceeds MAX_POINTER_JUMPS = 32)
    const chainLen = 35;
    const chainBuf = Buffer.alloc(12 + chainLen * 2 + 1 + 4);
    chainBuf.writeUInt16BE(1, 4);
    for (let i = 0; i < chainLen; i++) {
      const pos = 12 + i * 2;
      const target = pos + 2;
      chainBuf[pos] = 0xc0 | ((target >> 8) & 0x3f);
      chainBuf[pos + 1] = target & 0xff;
    }
    chainBuf[12 + chainLen * 2] = 0x00;
    expect(decodeDnsPacket(chainBuf)).toBeNull();

    // 8. Compression bomb expanding past 255 wire bytes without looping
    const label60 = encodeRawLabel('a'.repeat(60));
    // 5 labels * 61 bytes = 305 bytes > 254 limit, linked via non-looping forward pointers
    const bombHeader = Buffer.alloc(12);
    bombHeader.writeUInt16BE(1, 4);
    const bombParts: Buffer[] = [bombHeader];
    let curOff = 12;
    for (let i = 0; i < 5; i++) {
      const nextOff = curOff + label60.length + 2;
      if (i < 4) {
        bombParts.push(label60, Buffer.from([0xc0 | ((nextOff >> 8) & 0x3f), nextOff & 0xff]));
        curOff = nextOff;
      } else {
        bombParts.push(label60, Buffer.from([0x00, 0x00, 0x01, 0x00, 0x01]));
      }
    }
    expect(decodeDnsPacket(Buffer.concat(bombParts))).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// 3. Label Sanitization & Local LAN Addresses
// ---------------------------------------------------------------------------

describe('sanitizeDnsLabel and listLocalLanAddresses', () => {
  it('strips dots and control chars and truncates safely on UTF-8 boundaries to <= 63 bytes', () => {
    expect(sanitizeDnsLabel("Brooklyn's Mac Studio v2.0\x00\r\n")).toBe("Brooklyn's Mac Studio v20");
    expect(sanitizeDnsLabel('...\x01\x1f...')).toBe('portato');

    // 30 4-byte emoji = 120 bytes -> truncated to 15 emoji = 60 bytes without breaking UTF-8
    const emojis = '🚀'.repeat(30);
    const sanitized = sanitizeDnsLabel(emojis);
    expect(Buffer.byteLength(sanitized, 'utf8')).toBeLessThanOrEqual(63);
    expect(sanitized).toBe('🚀'.repeat(15));
  });

  it('filters fe80:: and ignored Apple/VM interfaces, and orders primary en* before bridge100 and Thunderbolt', () => {
    // Deliberately put bridge100 BEFORE en0 to verify sorting by interfacePriority, not insertion order.
    const interfaces: NodeJS.Dict<NetworkInterfaceInfo[]> = {
      lo0: [makeIface('127.0.0.1', 'IPv4', true), makeIface('::1', 'IPv6', true)],
      awdl0: [makeIface('fe80::aede:48ff:fe00:1122', 'IPv6', false), makeIface('fd00:a0::1', 'IPv6', false)],
      llw0: [makeIface('fe80::1234', 'IPv6', false), makeIface('fd00:11::1', 'IPv6', false)],
      anpi0: [makeIface('169.254.99.1', 'IPv4', false), makeIface('fd99::1', 'IPv6', false)],
      ap1: [makeIface('192.168.2.1', 'IPv4', false), makeIface('fd00:a1::1', 'IPv6', false)],
      vmenet0: [makeIface('192.168.64.2', 'IPv4', false), makeIface('fd64::2', 'IPv6', false)],
      feth0: [makeIface('192.168.77.1', 'IPv4', false)],
      gif0: [makeIface('192.168.78.1', 'IPv4', false)],
      stf0: [makeIface('2002::1', 'IPv6', false)],
      utun0: [makeIface('fe80::aaaa:1', 'IPv6', false)],
      bridge100: [
        makeIface('192.168.139.3', 'IPv4', false),
        makeIface('fe80::b100%bridge100', 'IPv6', false),
        makeIface('fd00:b100::3', 'IPv6', false),
      ],
      bridge0: [makeIface('169.254.10.20', 'IPv4', false)],
      utun3: [
        makeIface('100.64.0.5', 'IPv4', false),
        makeIface('fd7a::1', 'IPv6', false),
        makeIface('fe80::3333%utun3', 'IPv6', false),
      ],
      en0: [
        makeIface('192.168.31.108', 'IPv4', false),
        makeIface('fe80::abcd%en0', 'IPv6', false),
        makeIface('2001:db8::5', 'IPv6', false),
        makeIface('fd12:3456::1', 'IPv6', false),
      ],
      en1: [makeIface('10.0.0.12', 'IPv4', false), makeIface('0.0.0.0', 'IPv4', false)],
    };

    const result = listLocalLanAddresses(interfaces, 'darwin');
    expect(result.ipv4).toEqual(['192.168.31.108', '10.0.0.12', '192.168.139.3', '100.64.0.5', '169.254.10.20']);
    expect(result.ipv6).toEqual(['fd12:3456::1', 'fd7a::1', 'fd00:b100::3', '2001:db8::5']);

    // Thunderbolt-only host still advertises its 169.254.x.x link-local address.
    const thunderboltOnly = listLocalLanAddresses(
      {
        lo0: [makeIface('127.0.0.1', 'IPv4', true)],
        bridge0: [makeIface('169.254.42.7', 'IPv4', false)],
      },
      'darwin',
    );
    expect(thunderboltOnly.ipv4).toEqual(['169.254.42.7']);
  });

  it('preserves Linux ap0 access-point interfaces while still skipping awdl/llw/gif/stf on non-darwin platforms', () => {
    const interfaces: NodeJS.Dict<NetworkInterfaceInfo[]> = {
      lo: [makeIface('127.0.0.1', 'IPv4', true), makeIface('::1', 'IPv6', true)],
      awdl0: [makeIface('192.168.90.1', 'IPv4', false)],
      llw0: [makeIface('192.168.91.1', 'IPv4', false)],
      gif0: [makeIface('192.168.92.1', 'IPv4', false)],
      stf0: [makeIface('2002::1', 'IPv6', false)],
      ap0: [makeIface('192.168.4.1', 'IPv4', false), makeIface('fd40::1', 'IPv6', false)],
      eth0: [makeIface('192.168.1.20', 'IPv4', false)],
      docker0: [makeIface('172.17.0.1', 'IPv4', false)],
    };

    const result = listLocalLanAddresses(interfaces, 'linux');
    // eth0 (tier 0) precedes ap0 (tier 1) which precedes docker0 (tier 2)
    expect(result.ipv4).toEqual(['192.168.1.20', '192.168.4.1', '172.17.0.1']);
    expect(result.ipv6).toEqual(['fd40::1']);
  });
});

// ---------------------------------------------------------------------------
// 4. MdnsAdvertiser + MdnsBrowser Integration on In-Memory Multicast Bus
// ---------------------------------------------------------------------------

describe('MdnsAdvertiser and MdnsBrowser', () => {
  it('announces on start, responds to PTR queries, and resolves full peer details', async () => {
    const bus = createMockMdnsBus();
    let nowMs = 1_000_000;

    const advertiser = new MdnsAdvertiser({
      hostId: 'studio-a1b2c3d4e5f6',
      instanceName: 'Mac Studio (v2.0) ⚡',
      port: 8443,
      certFpPrefix: '0123456789abcdef',
      capabilities: ['inference', 'control'],
      hardware: 'Apple M4 Max 128GB',
      pairingOpen: false,
      goodbyeDelayMs: 10,
      socketFactory: bus.createSocketFactory('192.168.1.40'),
      getAddresses: () => ({ ipv4: ['192.168.1.40'], ipv6: ['fd00::40'] }),
    });

    // Start advertiser first so its initial announcement fires BEFORE browser joins.
    await advertiser.start();
    expect(advertiser.getHostTarget()).toBe('portato-studio-a.local');
    expect(advertiser.getInstanceFqdn()).toBe('Mac Studio (v20) ⚡._portato._tcp.local');

    const changes: DiscoveredMdnsPeer[][] = [];
    const browser = new MdnsBrowser({
      selfHostId: 'laptop-self',
      socketFactory: bus.createSocketFactory('192.168.1.50'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
    });
    browser.on('change', (peers) => changes.push(peers));

    // Browser starts and sends PTR query -> Advertiser responds immediately.
    await browser.start();

    expect(bus.sent.every((d) => d.address === MDNS_ADDR && d.port === MDNS_PORT)).toBe(true);
    expect(changes).toHaveLength(1);
    expect(browser.getPeers()).toEqual([
      {
        hostId: 'studio-a1b2c3d4e5f6',
        name: 'Mac Studio (v2.0) ⚡',
        addresses: ['192.168.1.40', 'fd00::40'],
        port: 8443,
        certFpPrefix: '0123456789abcdef',
        capabilities: ['inference', 'control'],
        hardware: 'Apple M4 Max 128GB',
        pairingOpen: false,
        lastSeenAt: nowMs,
      },
    ]);

    await browser.stop();
    await advertiser.stop();
    expect(bus.openCount()).toBe(0);
  });

  it('sends 3 RFC 6762 §8.3 announcement bursts at 0ms, 1000ms, and 3000ms', async () => {
    vi.useFakeTimers();
    const bus = createMockMdnsBus();

    const advertiser = new MdnsAdvertiser({
      hostId: 'burst-12345678',
      instanceName: 'Studio Burst',
      port: 8443,
      certFpPrefix: 'aaaa',
      capabilities: ['inference'],
      goodbyeDelayMs: 0,
      socketFactory: bus.createSocketFactory('192.168.1.41'),
      getAddresses: () => ({ ipv4: ['192.168.1.41'], ipv6: [] }),
    });

    await advertiser.start();
    expect(bus.sent).toHaveLength(1);

    await vi.advanceTimersByTimeAsync(999);
    expect(bus.sent).toHaveLength(1);

    await vi.advanceTimersByTimeAsync(1);
    expect(bus.sent).toHaveLength(2);

    await vi.advanceTimersByTimeAsync(1999);
    expect(bus.sent).toHaveLength(2);

    await vi.advanceTimersByTimeAsync(1);
    expect(bus.sent).toHaveLength(3);

    // No further unprompted bursts after 3000ms
    await vi.advanceTimersByTimeAsync(10_000);
    expect(bus.sent).toHaveLength(3);

    await advertiser.stop();
  });

  it('sends Browser PTR query bursts at 0ms, 1000ms, 3000ms and periodically at queryIntervalMs', async () => {
    vi.useFakeTimers();
    const bus = createMockMdnsBus();

    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.1.42'),
      queryIntervalMs: 15_000,
    });

    await browser.start();
    expect(bus.sent).toHaveLength(1);

    await vi.advanceTimersByTimeAsync(1_000);
    expect(bus.sent).toHaveLength(2);

    await vi.advanceTimersByTimeAsync(2_000);
    expect(bus.sent).toHaveLength(3);

    // Periodic interval fires at t = 15s (12s after t = 3s)
    await vi.advanceTimersByTimeAsync(12_000);
    expect(bus.sent).toHaveLength(4);

    // Every sent packet is a PTR query to 224.0.0.251:5353
    for (const d of bus.sent) {
      expect(d.address).toBe(MDNS_ADDR);
      expect(d.port).toBe(MDNS_PORT);
      const pkt = decodeDnsPacket(d.buf)!;
      expect(pkt.isResponse).toBe(false);
      expect(pkt.questions).toEqual([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, class: DNS_CLASS_IN, unicastResponse: false },
      ]);
    }

    await browser.stop();
    // No further queries after stop()
    await vi.advanceTimersByTimeAsync(30_000);
    expect(bus.sent).toHaveLength(4);
  });

  it('updates Browser peer live when Advertiser calls update({ pairingOpen: true }) or renames', async () => {
    const bus = createMockMdnsBus();
    let nowMs = 50_000;

    const advertiser = new MdnsAdvertiser({
      hostId: 'host-live-01',
      instanceName: 'Mac Studio',
      port: 8443,
      certFpPrefix: 'fp-1',
      capabilities: ['inference'],
      pairingOpen: false,
      goodbyeDelayMs: 10,
      socketFactory: bus.createSocketFactory('192.168.1.60'),
      getAddresses: () => ({ ipv4: ['192.168.1.60'], ipv6: [] }),
    });
    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.1.61'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
    });

    const snapshots: DiscoveredMdnsPeer[][] = [];
    browser.on('change', (peers) => snapshots.push(peers));

    await browser.start();
    await advertiser.start();

    expect(browser.getPeers()).toHaveLength(1);
    expect(browser.getPeers()[0]!.pairingOpen).toBe(false);

    nowMs += 500;
    advertiser.update({ pairingOpen: true });
    expect(browser.getPeers()).toHaveLength(1);
    expect(browser.getPeers()[0]!.pairingOpen).toBe(true);

    // Renaming + port + capability change updates the same hostId in place without flicker or duplicates.
    nowMs += 500;
    advertiser.update({
      instanceName: 'Office Studio.Pro',
      port: 9443,
      capabilities: ['inference', 'control'],
      certFpPrefix: 'fp-2',
    });

    const peers = browser.getPeers();
    expect(peers).toHaveLength(1);
    expect(peers[0]).toMatchObject({
      hostId: 'host-live-01',
      name: 'Office Studio.Pro',
      port: 9443,
      certFpPrefix: 'fp-2',
      capabilities: ['inference', 'control'],
      pairingOpen: true,
    });
    // Ensure the peer list never briefly dropped to empty during the rename.
    expect(snapshots.every((s) => s.length === 1)).toBe(true);

    await browser.stop();
    await advertiser.stop();
  });

  it('handles IP changes on Advertiser by updating existing hostId entry without duplicates', async () => {
    const bus = createMockMdnsBus();
    let nowMs = 10_000;
    let currentAddresses: LocalLanAddresses = { ipv4: ['192.168.1.10'], ipv6: [] };

    const advertiser = new MdnsAdvertiser({
      hostId: 'studio-ip-change',
      instanceName: 'Mac Studio',
      port: 8443,
      certFpPrefix: 'fp-ip',
      capabilities: ['inference'],
      goodbyeDelayMs: 10,
      socketFactory: bus.createSocketFactory('192.168.1.10'),
      getAddresses: () => currentAddresses,
    });
    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.1.20'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
    });

    const changes: DiscoveredMdnsPeer[][] = [];
    browser.on('change', (peers) => changes.push(peers));

    await browser.start();
    await advertiser.start();
    expect(browser.getPeers()).toHaveLength(1);
    expect(browser.getPeers()[0]!.addresses).toEqual(['192.168.1.10']);

    // Simulate DHCP lease change on Mac Studio; Browser refreshes -> Advertiser replies dynamically.
    currentAddresses = { ipv4: ['192.168.1.88'], ipv6: [] };
    nowMs += 2_000;
    browser.refresh();

    const peers = browser.getPeers();
    expect(peers).toHaveLength(1);
    expect(peers[0]!.hostId).toBe('studio-ip-change');
    expect(peers[0]!.addresses).toEqual(['192.168.1.88']);
    expect(changes).toHaveLength(2);

    // Multi-NIC: adding Thunderbolt link-local keeps RFC1918 first.
    currentAddresses = { ipv4: ['169.254.5.6', '192.168.1.88'], ipv6: ['fd00::1'] };
    nowMs += 2_000;
    browser.refresh();
    expect(browser.getPeers()[0]!.addresses).toEqual(['192.168.1.88', '169.254.5.6', 'fd00::1']);

    // IPv6 change replaces old IPv6 via cache-flush without leaving stale address.
    currentAddresses = { ipv4: ['192.168.1.88'], ipv6: ['fd00::2'] };
    nowMs += 2_000;
    browser.refresh();
    expect(browser.getPeers()[0]!.addresses).toEqual(['192.168.1.88', 'fd00::2']);

    // Mutating returned peer snapshot does not corrupt internal browser state.
    const snapshot = browser.getPeers();
    snapshot[0]!.addresses.push('1.2.3.4');
    snapshot[0]!.capabilities.push('control');
    expect(browser.getPeers()[0]!.addresses).toEqual(['192.168.1.88', 'fd00::2']);
    expect(browser.getPeers()[0]!.capabilities).toEqual(['inference']);

    await browser.stop();
    await advertiser.stop();
  });

  it('sends TTL=0 goodbye packets twice on Advertiser stop() and Browser removes peer immediately', async () => {
    vi.useFakeTimers();
    const bus = createMockMdnsBus();
    let nowMs = 100_000;

    const advertiser = new MdnsAdvertiser({
      hostId: 'studio-goodbye',
      instanceName: 'Studio Goodbye',
      port: 8443,
      certFpPrefix: 'fp-gb',
      capabilities: ['inference'],
      socketFactory: bus.createSocketFactory('192.168.1.70'),
      getAddresses: () => ({ ipv4: ['192.168.1.70'], ipv6: [] }),
    });
    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.1.71'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
    });

    const events: DiscoveredMdnsPeer[][] = [];
    browser.on('change', (peers) => events.push(peers));

    await browser.start();
    await advertiser.start();
    expect(browser.getPeers()).toHaveLength(1);
    expect(events).toHaveLength(1);

    const beforeStopSent = bus.sent.length;
    const stopPromise = advertiser.stop();

    // First goodbye (0ms) immediately removes the peer before the 150ms second goodbye fires.
    expect(browser.getPeers()).toEqual([]);
    expect(events).toHaveLength(2);
    expect(events[1]).toEqual([]);

    // Advance 150ms to flush the second goodbye packet and close the socket.
    await vi.advanceTimersByTimeAsync(150);
    await stopPromise;

    const goodbyeDatagrams = bus.sent.slice(beforeStopSent);
    expect(goodbyeDatagrams).toHaveLength(2);
    for (const dgram of goodbyeDatagrams) {
      const decoded = decodeDnsPacket(dgram.buf);
      expect(decoded).not.toBeNull();
      expect(decoded!.answers.length).toBeGreaterThanOrEqual(3);
      expect(decoded!.answers.every((r) => r.ttl === 0)).toBe(true);
    }
    // Second goodbye does not emit a duplicate empty change event.
    expect(events).toHaveLength(2);

    await browser.stop();
  });

  it('filters out selfHostId and peers missing required fields', async () => {
    const bus = createMockMdnsBus();
    const nowMs = 20_000;

    const selfAdvertiser = new MdnsAdvertiser({
      hostId: 'my-own-host-id',
      instanceName: 'My Own Mac',
      port: 8443,
      certFpPrefix: 'fp-self',
      capabilities: ['inference'],
      goodbyeDelayMs: 0,
      socketFactory: bus.createSocketFactory('192.168.1.80'),
      getAddresses: () => ({ ipv4: ['192.168.1.80'], ipv6: [] }),
    });
    const peerAdvertiser = new MdnsAdvertiser({
      hostId: 'remote-host-id',
      instanceName: 'Remote Studio',
      port: 8443,
      certFpPrefix: 'fp-remote',
      capabilities: ['inference'],
      goodbyeDelayMs: 0,
      socketFactory: bus.createSocketFactory('192.168.1.81'),
      getAddresses: () => ({ ipv4: ['192.168.1.81'], ipv6: [] }),
    });
    const browser = new MdnsBrowser({
      selfHostId: 'my-own-host-id',
      socketFactory: bus.createSocketFactory('192.168.1.80'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
    });

    await browser.start();
    await selfAdvertiser.start();
    await peerAdvertiser.start();

    // Inject invalid peers: wrong v, missing id, port=0, missing address
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'BadVer._portato._tcp.local' },
        {
          name: 'BadVer._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          data: { priority: 0, weight: 0, port: 8443, target: 'badver.local' },
        },
        { name: 'BadVer._portato._tcp.local', type: DNS_TYPE_TXT, ttl: 120, data: { v: '2', id: 'bad-v' } },
        { name: 'badver.local', type: DNS_TYPE_A, ttl: 120, data: '192.168.1.200' },
      ]),
    );
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'NoId._portato._tcp.local' },
        {
          name: 'NoId._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          data: { priority: 0, weight: 0, port: 8443, target: 'noid.local' },
        },
        { name: 'NoId._portato._tcp.local', type: DNS_TYPE_TXT, ttl: 120, data: { v: '1' } },
        { name: 'noid.local', type: DNS_TYPE_A, ttl: 120, data: '192.168.1.201' },
      ]),
    );
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'ZeroPort._portato._tcp.local' },
        {
          name: 'ZeroPort._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          data: { priority: 0, weight: 0, port: 0, target: 'zeroport.local' },
        },
        { name: 'ZeroPort._portato._tcp.local', type: DNS_TYPE_TXT, ttl: 120, data: { v: '1', id: 'zero-port' } },
        { name: 'zeroport.local', type: DNS_TYPE_A, ttl: 120, data: '192.168.1.202' },
      ]),
    );
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'NoAddr._portato._tcp.local' },
        {
          name: 'NoAddr._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          data: { priority: 0, weight: 0, port: 8443, target: 'noaddr.local' },
        },
        { name: 'NoAddr._portato._tcp.local', type: DNS_TYPE_TXT, ttl: 120, data: { v: '1', id: 'no-addr' } },
      ]),
    );

    expect(browser.getPeers().map((p) => p.hostId)).toEqual(['remote-host-id']);

    await browser.stop();
    await selfAdvertiser.stop();
    await peerAdvertiser.stop();
  });

  it('correlates PTR, SRV, TXT, and A records arriving in separate packets and queries missing additionals', async () => {
    const bus = createMockMdnsBus();
    const nowMs = 30_000;

    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.1.90'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
    });

    await browser.start();
    const sentAfterStart = bus.sent.length;

    // 1. PTR arrives alone without additionals -> Browser queries SRV + TXT
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'SplitHost._portato._tcp.local' },
      ]),
    );
    expect(browser.getPeers()).toEqual([]);
    const followUp1 = decodeDnsPacket(bus.sent[sentAfterStart]!.buf)!;
    expect(followUp1.isResponse).toBe(false);
    expect(followUp1.questions.map((q) => [q.name, q.type])).toEqual([
      ['SplitHost._portato._tcp.local', DNS_TYPE_SRV],
      ['SplitHost._portato._tcp.local', DNS_TYPE_TXT],
    ]);

    // 2. SRV arrives alone -> Browser queries A + AAAA for target
    const sentBeforeSrv = bus.sent.length;
    bus.inject(
      encodeDnsResponse([
        {
          name: 'SplitHost._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          flush: true,
          data: { priority: 0, weight: 0, port: 7777, target: 'portato-split001.local' },
        },
      ]),
    );
    expect(browser.getPeers()).toEqual([]);
    const followUp2 = decodeDnsPacket(bus.sent[sentBeforeSrv]!.buf)!;
    expect(followUp2.questions.map((q) => [q.name, q.type])).toEqual([
      ['portato-split001.local', DNS_TYPE_A],
      ['portato-split001.local', DNS_TYPE_AAAA],
    ]);

    // 3. TXT arrives in a separate packet
    bus.inject(
      encodeDnsResponse([
        {
          name: 'SplitHost._portato._tcp.local',
          type: DNS_TYPE_TXT,
          ttl: 120,
          flush: true,
          data: { v: '1', id: 'split-host-1', fp: 'cafebabe', cap: 'control', name: 'Split Studio', pair: '1' },
        },
      ]),
    );
    expect(browser.getPeers()).toEqual([]);

    // 4. A record arrives in a separate packet -> peer resolves!
    bus.inject(
      encodeDnsResponse([
        { name: 'portato-split001.local', type: DNS_TYPE_A, ttl: 120, flush: true, data: '10.1.2.3' },
      ]),
    );
    expect(browser.getPeers()).toEqual([
      {
        hostId: 'split-host-1',
        name: 'Split Studio',
        addresses: ['10.1.2.3'],
        port: 7777,
        certFpPrefix: 'cafebabe',
        capabilities: ['control'],
        pairingOpen: true,
        lastSeenAt: nowMs,
      },
    ]);

    // Goodbye with TTL=0 on SRV alone removes the peer immediately.
    bus.inject(
      encodeDnsResponse([
        {
          name: 'SplitHost._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 0,
          data: { priority: 0, weight: 0, port: 7777, target: 'portato-split001.local' },
        },
      ]),
    );
    expect(browser.getPeers()).toEqual([]);

    // Re-add peer, then verify standalone PTR TTL=0 goodbye also removes it immediately.
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'SplitHost._portato._tcp.local' },
        {
          name: 'SplitHost._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          flush: true,
          data: { priority: 0, weight: 0, port: 7777, target: 'portato-split001.local' },
        },
        {
          name: 'SplitHost._portato._tcp.local',
          type: DNS_TYPE_TXT,
          ttl: 120,
          flush: true,
          data: { v: '1', id: 'split-host-1', fp: 'cafebabe', cap: 'control', name: 'Split Studio', pair: '1' },
        },
        { name: 'portato-split001.local', type: DNS_TYPE_A, ttl: 120, flush: true, data: '10.1.2.3' },
      ]),
    );
    expect(browser.getPeers()).toHaveLength(1);

    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 0, data: 'SplitHost._portato._tcp.local' },
      ]),
    );
    expect(browser.getPeers()).toEqual([]);

    await browser.stop();
  });

  it('expires stale peers after TTL using injected now()', async () => {
    vi.useFakeTimers();
    const bus = createMockMdnsBus();
    let nowMs = 500_000;

    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.1.95'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
      sweepIntervalMs: 5_000,
    });

    const events: DiscoveredMdnsPeer[][] = [];
    browser.on('change', (peers) => events.push(peers));

    await browser.start();

    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: DEFAULT_MDNS_TTL, data: 'Expiring._portato._tcp.local' },
        {
          name: 'Expiring._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: DEFAULT_MDNS_TTL,
          flush: true,
          data: { priority: 0, weight: 0, port: 8443, target: 'portato-expire01.local' },
        },
        {
          name: 'Expiring._portato._tcp.local',
          type: DNS_TYPE_TXT,
          ttl: DEFAULT_MDNS_TTL,
          flush: true,
          data: { v: '1', id: 'expiring-host', fp: 'ff00', cap: 'inference', name: 'Expiring Studio' },
        },
        { name: 'portato-expire01.local', type: DNS_TYPE_A, ttl: DEFAULT_MDNS_TTL, flush: true, data: '192.168.1.123' },
      ]),
    );

    expect(browser.getPeers()).toHaveLength(1);
    expect(events).toHaveLength(1);

    // Just before TTL (120s): peer is still alive
    nowMs += DEFAULT_MDNS_TTL * 1000 - 1;
    await vi.advanceTimersByTimeAsync(5_000);
    expect(browser.getPeers()).toHaveLength(1);
    expect(events).toHaveLength(1);

    // Cross TTL boundary -> periodic sweep removes stale peer and emits 'change'
    nowMs += 1;
    await vi.advanceTimersByTimeAsync(5_000);
    expect(browser.getPeers()).toEqual([]);
    expect(events).toHaveLength(2);
    expect(events[1]).toEqual([]);

    await browser.stop();
  });

  it('answers direct SRV, TXT, ANY, A, and AAAA queries with case-insensitive matching', async () => {
    const bus = createMockMdnsBus();
    const advertiser = new MdnsAdvertiser({
      hostId: 'direct-99887766',
      instanceName: 'Direct Box',
      port: 8888,
      certFpPrefix: 'abcd',
      capabilities: ['inference'],
      goodbyeDelayMs: 0,
      socketFactory: bus.createSocketFactory('192.168.1.33'),
      getAddresses: () => ({ ipv4: ['192.168.1.33'], ipv6: ['fd00::33'] }),
    });

    await advertiser.start();

    const queryAndGetReply = (questions: Array<{ name: string; type: number }>) => {
      const before = bus.sent.length;
      bus.inject(encodeDnsQuery(questions));
      expect(bus.sent.length).toBe(before + 1);
      return decodeDnsPacket(bus.sent[before]!.buf)!;
    };

    const srvReply = queryAndGetReply([{ name: 'DIRECT BOX._PORTATO._TCP.LOCAL', type: DNS_TYPE_SRV }]);
    expect(srvReply.answers.map((r) => r.type)).toEqual([DNS_TYPE_SRV]);
    expect(srvReply.additionals.map((r) => r.type)).toEqual([DNS_TYPE_A, DNS_TYPE_AAAA]);

    const txtReply = queryAndGetReply([{ name: 'direct box._portato._tcp.local', type: DNS_TYPE_TXT }]);
    expect(txtReply.answers.map((r) => r.type)).toEqual([DNS_TYPE_TXT]);

    const anyReply = queryAndGetReply([{ name: 'Direct Box._portato._tcp.local', type: DNS_TYPE_ANY }]);
    expect(anyReply.answers.map((r) => r.type)).toEqual([DNS_TYPE_SRV, DNS_TYPE_TXT]);
    expect(anyReply.additionals.map((r) => r.type)).toEqual([DNS_TYPE_A, DNS_TYPE_AAAA]);

    const aReply = queryAndGetReply([{ name: 'PORTATO-DIRECT-9.LOCAL', type: DNS_TYPE_A }]);
    expect(aReply.answers).toEqual([
      {
        name: 'portato-direct-9.local',
        type: DNS_TYPE_A,
        class: DNS_CLASS_IN,
        flush: true,
        ttl: DEFAULT_MDNS_TTL,
        data: '192.168.1.33',
      },
    ]);

    const aaaaReply = queryAndGetReply([{ name: 'portato-direct-9.local', type: DNS_TYPE_AAAA }]);
    expect(aaaaReply.answers).toEqual([
      {
        name: 'portato-direct-9.local',
        type: DNS_TYPE_AAAA,
        class: DNS_CLASS_IN,
        flush: true,
        ttl: DEFAULT_MDNS_TTL,
        data: 'fd00::33',
      },
    ]);

    await advertiser.stop();
  });

  it('recovers cleanly if socketFactory rejects on first start()', async () => {
    const bus = createMockMdnsBus();
    let failNext = true;
    const flakyFactory = async (): Promise<MdnsSocket> => {
      if (failNext) {
        failNext = false;
        throw new Error('EACCES bind failed');
      }
      return bus.createSocketFactory('192.168.1.44')();
    };

    const advertiser = new MdnsAdvertiser({
      hostId: 'retry-host-1',
      instanceName: 'Retry Studio',
      port: 8443,
      certFpPrefix: '1111',
      capabilities: ['inference'],
      goodbyeDelayMs: 0,
      socketFactory: flakyFactory,
      getAddresses: () => ({ ipv4: ['192.168.1.44'], ipv6: [] }),
    });

    await expect(advertiser.start()).rejects.toThrow('EACCES bind failed');
    // Subsequent retry succeeds cleanly.
    await expect(advertiser.start()).resolves.toBeUndefined();
    expect(bus.openCount()).toBe(1);

    await advertiser.stop();
    expect(bus.openCount()).toBe(0);
  });

  it('closes socket cleanly when stop() is called while start() is still pending', async () => {
    const bus = createMockMdnsBus();
    let resolveSocket!: (sock: MdnsSocket) => void;
    const deferredFactory = (): Promise<MdnsSocket> =>
      new Promise<MdnsSocket>((resolve) => {
        resolveSocket = resolve;
      });

    const browser = new MdnsBrowser({
      socketFactory: deferredFactory,
      queryIntervalMs: 60_000,
    });

    const startPromise = browser.start();
    const stopPromise = browser.stop();
    resolveSocket(await bus.createSocketFactory('192.168.1.45')());

    await Promise.all([startPromise, stopPromise]);
    expect(bus.openCount()).toBe(0);
    expect(bus.sent).toHaveLength(0);
  });

  it('does not throw or crash MdnsBrowser on untrusted LAN PTR packets with literal dots or invalid UTF-8 expansion labels', async () => {
    const bus = createMockMdnsBus();
    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.1.46'),
      queryIntervalMs: 60_000,
    });

    await browser.start();
    const sentBefore = bus.sent.length;

    // Build a raw DNS response packet whose PTR answer points to a raw wire label containing
    // literal dots ("a..b"), decoding to "a..b._portato._tcp.local" (empty label when re-encoded).
    const buildRawPtrResponse = (instanceLabelBytes: Buffer): Buffer => {
      const header = Buffer.alloc(12);
      header.writeUInt16BE(0x8400, 2); // QR=1, AA=1
      header.writeUInt16BE(1, 6); // ANCOUNT=1

      const ownerName = Buffer.concat([
        encodeRawLabel('_portato'),
        encodeRawLabel('_tcp'),
        encodeRawLabel('local'),
        Buffer.from([0x00]),
      ]);
      const rdata = Buffer.concat([
        Buffer.from([instanceLabelBytes.length]),
        instanceLabelBytes,
        encodeRawLabel('_portato'),
        encodeRawLabel('_tcp'),
        encodeRawLabel('local'),
        Buffer.from([0x00]),
      ]);
      const rrMeta = Buffer.alloc(10);
      rrMeta.writeUInt16BE(DNS_TYPE_PTR, 0);
      rrMeta.writeUInt16BE(DNS_CLASS_IN, 2);
      rrMeta.writeUInt32BE(120, 4);
      rrMeta.writeUInt16BE(rdata.length, 8);

      return Buffer.concat([header, ownerName, rrMeta, rdata]);
    };

    // 1. Literal dots inside a single wire label ("a..b")
    const dotPacket = buildRawPtrResponse(Buffer.from('a..b', 'ascii'));
    expect(decodeDnsPacket(dotPacket)?.answers[0]?.data).toBe('a..b._portato._tcp.local');
    expect(() => bus.inject(dotPacket)).not.toThrow();

    // 2. Invalid UTF-8 bytes (63 x 0x80) expanding to 189 UTF-8 bytes of U+FFFD (> 63-byte label limit)
    const invalidUtf8Label = Buffer.alloc(63, 0x80);
    const utf8Packet = buildRawPtrResponse(invalidUtf8Label);
    expect(decodeDnsPacket(utf8Packet)).not.toBeNull();
    expect(() => bus.inject(utf8Packet)).not.toThrow();

    // Neither malformed PTR packet should have crashed the listener or emitted malformed follow-up queries.
    expect(bus.sent.length).toBe(sentBefore);

    // Legitimate peers still resolve cleanly afterward.
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'Healthy._portato._tcp.local' },
        {
          name: 'Healthy._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          flush: true,
          data: { priority: 0, weight: 0, port: 8443, target: 'portato-healthy1.local' },
        },
        {
          name: 'Healthy._portato._tcp.local',
          type: DNS_TYPE_TXT,
          ttl: 120,
          flush: true,
          data: { v: '1', id: 'healthy-host', fp: 'abcd', cap: 'inference', name: 'Healthy Studio' },
        },
        { name: 'portato-healthy1.local', type: DNS_TYPE_A, ttl: 120, flush: true, data: '192.168.1.77' },
      ]),
    );
    expect(browser.getPeers().map((p) => p.hostId)).toEqual(['healthy-host']);

    await browser.stop();
  });

  it('decodeTxtData ignores __proto__, constructor, and prototype keys safely', () => {
    const entries = ['__proto__=polluted', 'constructor=evil', 'prototype=bad', 'v=1', 'id=safe-host'];
    const rawBuf = Buffer.concat(
      entries.map((entry) => {
        const b = Buffer.from(entry, 'utf8');
        return Buffer.concat([Buffer.from([b.length]), b]);
      }),
    );

    const decoded = decodeTxtData(rawBuf);
    expect(decoded).not.toBeNull();
    expect(Object.getPrototypeOf(decoded)).toBeNull();
    expect(Object.hasOwn(decoded!, '__proto__')).toBe(false);
    expect(Object.hasOwn(decoded!, 'constructor')).toBe(false);
    expect(Object.hasOwn(decoded!, 'prototype')).toBe(false);
    expect(decoded!.v).toBe('1');
    expect(decoded!.id).toBe('safe-host');
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
  });

  it('drops bare fe80:: AAAA records from discovered peers and omits peers with only fe80:: while preserving loopback', async () => {
    const bus = createMockMdnsBus();
    const nowMs = 40_000;

    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.31.50'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
    });

    await browser.start();

    // 1. Peer advertising both valid IPv4/ULA and bare fe80:: -> fe80:: stripped cleanly.
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'Mixed._portato._tcp.local' },
        {
          name: 'Mixed._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          flush: true,
          data: { priority: 0, weight: 0, port: 8443, target: 'portato-mixed001.local' },
        },
        {
          name: 'Mixed._portato._tcp.local',
          type: DNS_TYPE_TXT,
          ttl: 120,
          flush: true,
          data: { v: '1', id: 'mixed-host', fp: 'aaaa', cap: 'inference', name: 'Mixed Studio' },
        },
        { name: 'portato-mixed001.local', type: DNS_TYPE_A, ttl: 120, flush: true, data: '192.168.31.108' },
        { name: 'portato-mixed001.local', type: DNS_TYPE_AAAA, ttl: 120, flush: true, data: 'fe80::1' },
        { name: 'portato-mixed001.local', type: DNS_TYPE_AAAA, ttl: 120, flush: true, data: 'febf::dead:beef' },
        { name: 'portato-mixed001.local', type: DNS_TYPE_AAAA, ttl: 120, flush: true, data: 'fd12::108' },
      ]),
    );

    // 2. Peer advertising ONLY bare fe80:: -> undialable, must NOT be emitted.
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'LinkOnly._portato._tcp.local' },
        {
          name: 'LinkOnly._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          flush: true,
          data: { priority: 0, weight: 0, port: 8443, target: 'portato-linkonly.local' },
        },
        {
          name: 'LinkOnly._portato._tcp.local',
          type: DNS_TYPE_TXT,
          ttl: 120,
          flush: true,
          data: { v: '1', id: 'link-only-host', fp: 'bbbb', cap: 'inference', name: 'Link Only' },
        },
        { name: 'portato-linkonly.local', type: DNS_TYPE_AAAA, ttl: 120, flush: true, data: 'fe80::abcd' },
      ]),
    );

    // 3. Local loopback peer (127.0.0.1 / ::1) -> still preserved for local loopback tests.
    bus.inject(
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'Loopback._portato._tcp.local' },
        {
          name: 'Loopback._portato._tcp.local',
          type: DNS_TYPE_SRV,
          ttl: 120,
          flush: true,
          data: { priority: 0, weight: 0, port: 8443, target: 'portato-loopback.local' },
        },
        {
          name: 'Loopback._portato._tcp.local',
          type: DNS_TYPE_TXT,
          ttl: 120,
          flush: true,
          data: { v: '1', id: 'loopback-host', fp: 'cccc', cap: 'inference', name: 'Loopback Studio' },
        },
        { name: 'portato-loopback.local', type: DNS_TYPE_A, ttl: 120, flush: true, data: '127.0.0.1' },
        { name: 'portato-loopback.local', type: DNS_TYPE_AAAA, ttl: 120, flush: true, data: '::1' },
      ]),
    );

    const peers = browser.getPeers();
    expect(peers.map((p) => ({ hostId: p.hostId, addresses: p.addresses }))).toEqual([
      { hostId: 'loopback-host', addresses: ['127.0.0.1', '::1'] },
      { hostId: 'mixed-host', addresses: ['192.168.31.108', 'fd12::108'] },
    ]);

    // 4. Cache-flush AAAA packet containing only fe80:: flushes stale fd12::108 while keeping IPv4.
    bus.inject(
      encodeDnsResponse([
        { name: 'portato-mixed001.local', type: DNS_TYPE_AAAA, ttl: 120, flush: true, data: 'fe80::2' },
      ]),
    );
    expect(browser.getPeers().find((p) => p.hostId === 'mixed-host')?.addresses).toEqual(['192.168.31.108']);

    await browser.stop();
  });

  it('prefers reachable sender IP and preserves advertiser wire order without dual-homed oscillation', async () => {
    const bus = createMockMdnsBus();
    let nowMs = 60_000;

    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.31.50'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
    });

    const changeSnapshots: DiscoveredMdnsPeer[][] = [];
    browser.on('change', (peers) => changeSnapshots.push(peers));

    await browser.start();

    const buildMultiNicResponse = (hostId: string, instance: string, target: string, ips: string[]): Buffer =>
      encodeDnsResponse([
        { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: instance },
        {
          name: instance,
          type: DNS_TYPE_SRV,
          ttl: 120,
          flush: true,
          data: { priority: 0, weight: 0, port: 8443, target },
        },
        {
          name: instance,
          type: DNS_TYPE_TXT,
          ttl: 120,
          flush: true,
          data: { v: '1', id: hostId, fp: 'abcd', cap: 'inference', name: hostId },
        },
        ...ips.map((ip): DnsRecord => ({
          name: target,
          type: DNS_TYPE_A,
          ttl: 120,
          flush: true,
          data: ip,
        })),
      ]);

    // 1. Even without a sender IP match, advertiser wire order keeps en0 (192.168.31.108) before
    //    bridge100 (192.168.139.3) instead of alphabetical localeCompare ordering.
    const wireOrderPkt = buildMultiNicResponse(
      'wire-order-host',
      'WireOrder._portato._tcp.local',
      'portato-wire0001.local',
      ['192.168.31.108', '192.168.139.3'],
    );
    bus.inject(wireOrderPkt, '192.168.99.1');
    expect(browser.getPeers().find((p) => p.hostId === 'wire-order-host')?.addresses).toEqual([
      '192.168.31.108',
      '192.168.139.3',
    ]);

    // 2. Dual-homed receipt: first packet arrives from en0 (including IPv4-mapped ::ffff: format),
    //    second arrives from bridge100 -> stays stable with en0 first (no oscillation or extra change events).
    const dualHomedPkt = buildMultiNicResponse(
      'dual-homed-host',
      'DualHomed._portato._tcp.local',
      'portato-dual0001.local',
      ['192.168.31.108', '192.168.139.3'],
    );
    bus.inject(dualHomedPkt, '::ffff:192.168.31.108');
    expect(browser.getPeers().find((p) => p.hostId === 'dual-homed-host')?.addresses).toEqual([
      '192.168.31.108',
      '192.168.139.3',
    ]);

    const changesBeforeSecondNic = changeSnapshots.length;
    nowMs += 500;
    bus.inject(dualHomedPkt, '192.168.139.3');
    expect(browser.getPeers().find((p) => p.hostId === 'dual-homed-host')?.addresses).toEqual([
      '192.168.31.108',
      '192.168.139.3',
    ]);
    nowMs += 500;
    bus.inject(dualHomedPkt, '192.168.31.108');
    expect(browser.getPeers().find((p) => p.hostId === 'dual-homed-host')?.addresses).toEqual([
      '192.168.31.108',
      '192.168.139.3',
    ]);
    expect(changeSnapshots).toHaveLength(changesBeforeSecondNic);

    // 3. Thunderbolt-only client receives packet from 169.254.10.20 advertising RFC1918 + Thunderbolt ->
    //    reachable sender 169.254.10.20 sorts first ahead of unreachable 192.168.31.108.
    const tbPkt = buildMultiNicResponse(
      'thunderbolt-host',
      'Thunderbolt._portato._tcp.local',
      'portato-tb000001.local',
      ['192.168.31.108', '169.254.10.20'],
    );
    bus.inject(tbPkt, '169.254.10.20');
    expect(browser.getPeers().find((p) => p.hostId === 'thunderbolt-host')?.addresses).toEqual([
      '169.254.10.20',
      '192.168.31.108',
    ]);

    await browser.stop();
  });

  it('hands off preferred address when sender match expires on a lost route while alternate NIC keeps refreshing', async () => {
    const bus = createMockMdnsBus();
    let nowMs = 100_000;

    const browser = new MdnsBrowser({
      socketFactory: bus.createSocketFactory('192.168.31.50'),
      now: () => nowMs,
      queryIntervalMs: 60_000,
    });

    const changeSnapshots: DiscoveredMdnsPeer[][] = [];
    browser.on('change', (peers) => changeSnapshots.push(peers));

    await browser.start();

    const pkt = encodeDnsResponse([
      { name: PORTATO_SERVICE_TYPE, type: DNS_TYPE_PTR, ttl: 120, data: 'Handoff._portato._tcp.local' },
      {
        name: 'Handoff._portato._tcp.local',
        type: DNS_TYPE_SRV,
        ttl: 120,
        flush: true,
        data: { priority: 0, weight: 0, port: 8443, target: 'portato-handoff1.local' },
      },
      {
        name: 'Handoff._portato._tcp.local',
        type: DNS_TYPE_TXT,
        ttl: 120,
        flush: true,
        data: { v: '1', id: 'handoff-host', fp: 'abcd', cap: 'inference', name: 'Handoff Studio' },
      },
      { name: 'portato-handoff1.local', type: DNS_TYPE_A, ttl: 120, flush: true, data: '192.168.31.108' },
      { name: 'portato-handoff1.local', type: DNS_TYPE_A, ttl: 120, flush: true, data: '192.168.139.3' },
    ]);

    // Initially packets arrive from both NICs -> primary en0 (.108) is first.
    bus.inject(pkt, '192.168.31.108');
    bus.inject(pkt, '192.168.139.3');
    expect(browser.getPeers()[0]?.addresses).toEqual(['192.168.31.108', '192.168.139.3']);
    expect(changeSnapshots).toHaveLength(1);

    // Client loses route to .108 while host keeps advertising both A records and only .139.3 arrives.
    // Within MAX_SENDER_MATCH_TTL_MS (45s), .108 stays ranked first without flapping.
    nowMs += 20_000;
    bus.inject(pkt, '192.168.139.3');
    expect(browser.getPeers()[0]?.addresses).toEqual(['192.168.31.108', '192.168.139.3']);
    expect(changeSnapshots).toHaveLength(1);

    nowMs += 20_000;
    bus.inject(pkt, '192.168.139.3');
    expect(browser.getPeers()[0]?.addresses).toEqual(['192.168.31.108', '192.168.139.3']);
    expect(changeSnapshots).toHaveLength(1);

    // Once past 45s without a packet from .108, .108's sender match expires and .139.3 takes over + emits 'change'.
    nowMs += 10_000;
    bus.inject(pkt, '192.168.139.3');
    expect(browser.getPeers()[0]?.addresses).toEqual(['192.168.139.3', '192.168.31.108']);
    expect(changeSnapshots).toHaveLength(2);
    expect(changeSnapshots[1]![0]?.addresses).toEqual(['192.168.139.3', '192.168.31.108']);

    await browser.stop();
  });
});

// ---------------------------------------------------------------------------
// 5. createUdpMdnsSocket Serialized Multicast Queue & Dynamic Membership
// ---------------------------------------------------------------------------

interface PendingMockSend {
  buf: Buffer;
  port: number;
  address: string;
  multicastInterfaceAtCall: string;
  callback: ((error: Error | null, bytes: number) => void) | undefined;
}

interface TransmittedMockSend {
  payload: string;
  port: number;
  address: string;
  multicastInterfaceAtCall: string;
  multicastInterfaceAtTransmit: string;
}

class FakeDgramSocket extends EventEmitter implements UdpDgramSocket {
  currentMulticastInterface = '0.0.0.0';
  interfaceHistory: string[] = [];
  membershipCalls: Array<{ multicastAddress: string; iface: string | undefined }> = [];
  dropMembershipCalls: Array<{ multicastAddress: string; iface: string | undefined }> = [];
  pendingSends: PendingMockSend[] = [];
  transmitted: TransmittedMockSend[] = [];
  inFlightCount = 0;
  maxConcurrentInFlight = 0;
  closeCalls = 0;
  isClosed = false;
  sendAfterCloseCalls = 0;
  setIfaceAfterCloseCalls = 0;

  onAddMembership?: (multicastAddress: string, iface?: string) => void;
  onDropMembership?: (multicastAddress: string, iface?: string) => void;
  onSetMulticastInterface?: (iface: string) => void;
  onSend?: (buf: Buffer, port: number, address: string, iface: string) => void;

  bind(_port: number): void {
    queueMicrotask(() => {
      this.emit('listening');
    });
  }

  setMulticastTTL(_ttl: number): void {
    // no-op
  }

  setMulticastLoopback(_flag: boolean): void {
    // no-op
  }

  addMembership(multicastAddress: string, multicastInterface?: string): void {
    this.membershipCalls.push({ multicastAddress, iface: multicastInterface });
    this.onAddMembership?.(multicastAddress, multicastInterface);
  }

  dropMembership(multicastAddress: string, multicastInterface?: string): void {
    this.dropMembershipCalls.push({ multicastAddress, iface: multicastInterface });
    this.onDropMembership?.(multicastAddress, multicastInterface);
  }

  setMulticastInterface(multicastInterface: string): void {
    if (this.isClosed) {
      this.setIfaceAfterCloseCalls++;
      throw new Error('socket already closed');
    }
    this.onSetMulticastInterface?.(multicastInterface);
    this.currentMulticastInterface = multicastInterface;
    this.interfaceHistory.push(multicastInterface);
  }

  send(msg: Buffer, port: number, address: string, callback?: (error: Error | null, bytes: number) => void): void {
    if (this.isClosed) {
      this.sendAfterCloseCalls++;
      throw new Error('socket already closed');
    }
    this.onSend?.(msg, port, address, this.currentMulticastInterface);
    this.inFlightCount++;
    if (this.inFlightCount > this.maxConcurrentInFlight) {
      this.maxConcurrentInFlight = this.inFlightCount;
    }
    this.pendingSends.push({
      buf: Buffer.from(msg),
      port,
      address,
      multicastInterfaceAtCall: this.currentMulticastInterface,
      callback,
    });
  }

  flushNextSend(err: Error | null = null): TransmittedMockSend {
    const next = this.pendingSends.shift();
    if (!next) {
      throw new Error('No pending send to flush');
    }
    this.inFlightCount--;
    const record: TransmittedMockSend = {
      payload: next.buf.toString('utf8'),
      port: next.port,
      address: next.address,
      multicastInterfaceAtCall: next.multicastInterfaceAtCall,
      multicastInterfaceAtTransmit: this.currentMulticastInterface,
    };
    this.transmitted.push(record);
    next.callback?.(err, next.buf.length);
    return record;
  }

  flushAllSends(): void {
    while (this.pendingSends.length > 0) {
      this.flushNextSend();
    }
  }

  close(callback?: () => void): void {
    this.closeCalls++;
    this.isClosed = true;
    callback?.();
  }

  unref(): void {
    // no-op
  }
}

describe('createUdpMdnsSocket', () => {
  it('serializes setMulticastInterface and async send() across multi-homed NICs and back-to-back sends', async () => {
    const fakeSock = new FakeDgramSocket();
    const mdnsSock = await createUdpMdnsSocket({
      dgramSocketFactory: () => fakeSock,
      getLocalIpv4: () => ['192.168.31.108', '192.168.139.3'],
    });

    // Enqueue two multicast packets back-to-back before any async send completes.
    mdnsSock.send(Buffer.from('pkt-1'), MDNS_PORT, MDNS_ADDR);
    mdnsSock.send(Buffer.from('pkt-2'), MDNS_PORT, MDNS_ADDR);

    // Only the FIRST NIC for pkt-1 may be in flight; IP_MULTICAST_IF must NOT be overwritten yet.
    expect(fakeSock.pendingSends).toHaveLength(1);
    expect(fakeSock.currentMulticastInterface).toBe('192.168.31.108');
    expect(fakeSock.interfaceHistory).toEqual(['192.168.31.108']);

    // Flush pkt-1 on en0 -> advances to pkt-1 on bridge100.
    fakeSock.flushNextSend();
    expect(fakeSock.pendingSends).toHaveLength(1);
    expect(fakeSock.currentMulticastInterface).toBe('192.168.139.3');

    // Flush pkt-1 on bridge100 -> advances to pkt-2 on en0.
    fakeSock.flushNextSend();
    expect(fakeSock.pendingSends).toHaveLength(1);
    expect(fakeSock.currentMulticastInterface).toBe('192.168.31.108');

    // Flush pkt-2 on en0 -> advances to pkt-2 on bridge100.
    fakeSock.flushNextSend();
    expect(fakeSock.pendingSends).toHaveLength(1);
    expect(fakeSock.currentMulticastInterface).toBe('192.168.139.3');

    // Flush pkt-2 on bridge100 -> queue empty.
    fakeSock.flushNextSend();
    expect(fakeSock.pendingSends).toHaveLength(0);

    expect(fakeSock.maxConcurrentInFlight).toBe(1);
    expect(fakeSock.transmitted).toEqual([
      {
        payload: 'pkt-1',
        port: MDNS_PORT,
        address: MDNS_ADDR,
        multicastInterfaceAtCall: '192.168.31.108',
        multicastInterfaceAtTransmit: '192.168.31.108',
      },
      {
        payload: 'pkt-1',
        port: MDNS_PORT,
        address: MDNS_ADDR,
        multicastInterfaceAtCall: '192.168.139.3',
        multicastInterfaceAtTransmit: '192.168.139.3',
      },
      {
        payload: 'pkt-2',
        port: MDNS_PORT,
        address: MDNS_ADDR,
        multicastInterfaceAtCall: '192.168.31.108',
        multicastInterfaceAtTransmit: '192.168.31.108',
      },
      {
        payload: 'pkt-2',
        port: MDNS_PORT,
        address: MDNS_ADDR,
        multicastInterfaceAtCall: '192.168.139.3',
        multicastInterfaceAtTransmit: '192.168.139.3',
      },
    ]);

    await mdnsSock.close();
  });

  it('continues past synchronous throws on individual interfaces and falls back to 0.0.0.0 if all interfaces fail', async () => {
    const fakeSock = new FakeDgramSocket();
    let failAll = false;
    fakeSock.onSetMulticastInterface = (iface) => {
      if (iface === '192.168.31.108') {
        throw new Error('ENETDOWN');
      }
      if (failAll && iface === '192.168.139.3') {
        throw new Error('EHOSTUNREACH');
      }
    };
    fakeSock.onSend = (_buf, _port, _addr, iface) => {
      if (failAll && iface === '10.0.0.5') {
        throw new Error('ENETUNREACH');
      }
    };

    let currentIfaces = ['192.168.31.108', '192.168.139.3'];
    const mdnsSock = await createUdpMdnsSocket({
      dgramSocketFactory: () => fakeSock,
      getLocalIpv4: () => currentIfaces,
    });

    // First NIC throws in setMulticastInterface -> second NIC still transmits cleanly.
    mdnsSock.send(Buffer.from('partial-ok'), MDNS_PORT, MDNS_ADDR);
    expect(fakeSock.pendingSends).toHaveLength(1);
    expect(fakeSock.currentMulticastInterface).toBe('192.168.139.3');
    fakeSock.flushAllSends();
    expect(fakeSock.transmitted.map((t) => [t.payload, t.multicastInterfaceAtTransmit])).toEqual([
      ['partial-ok', '192.168.139.3'],
    ]);

    // All NICs throw synchronously (one in setMulticastInterface, one in send) -> falls back to 0.0.0.0.
    failAll = true;
    currentIfaces = ['192.168.31.108', '192.168.139.3', '10.0.0.5'];
    mdnsSock.send(Buffer.from('fallback-pkt'), MDNS_PORT, MDNS_ADDR);
    expect(fakeSock.pendingSends).toHaveLength(1);
    expect(fakeSock.currentMulticastInterface).toBe('0.0.0.0');
    fakeSock.flushAllSends();
    expect(fakeSock.transmitted.map((t) => [t.payload, t.multicastInterfaceAtTransmit])).toEqual([
      ['partial-ok', '192.168.139.3'],
      ['fallback-pkt', '0.0.0.0'],
    ]);

    // Queue remains healthy for subsequent sends.
    failAll = false;
    currentIfaces = ['192.168.139.3'];
    mdnsSock.send(Buffer.from('after-fallback'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.transmitted.at(-1)?.payload).toBe('after-fallback');

    await mdnsSock.close();
  });

  it('dynamically joins newly-appearing IPv4 interfaces, re-joins returning IPs, and handles EADDRINUSE vs transient errors', async () => {
    const fakeSock = new FakeDgramSocket();
    let failIpOnce: string | null = '10.0.0.9';
    let eaddrInUseIp: string | null = '192.168.139.3';

    fakeSock.onAddMembership = (_group, iface) => {
      if (iface === failIpOnce) {
        failIpOnce = null;
        const err = Object.assign(new Error('ENETDOWN'), { code: 'ENETDOWN' });
        throw err;
      }
      if (iface === eaddrInUseIp) {
        const err = Object.assign(new Error('EADDRINUSE'), { code: 'EADDRINUSE' });
        throw err;
      }
    };

    let currentIfaces: string[] = ['192.168.31.108', '192.168.139.3'];
    const mdnsSock = await createUdpMdnsSocket({
      dgramSocketFactory: () => fakeSock,
      getLocalIpv4: () => currentIfaces,
    });

    // Startup joined both active NICs explicitly (no default fallback call since joinedIps.size > 0).
    expect(fakeSock.membershipCalls).toEqual([
      { multicastAddress: MDNS_ADDR, iface: '192.168.31.108' },
      { multicastAddress: MDNS_ADDR, iface: '192.168.139.3' },
    ]);

    // Sending with unchanged NICs does not re-call addMembership (including the EADDRINUSE IP).
    mdnsSock.send(Buffer.from('s1'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.membershipCalls).toHaveLength(2);

    // New NIC appears (10.0.0.9 fails first with ENETDOWN -> must retry on next send).
    currentIfaces = ['192.168.31.108', '192.168.139.3', '10.0.0.9'];
    mdnsSock.send(Buffer.from('s2'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.membershipCalls).toHaveLength(3);
    expect(fakeSock.membershipCalls[2]).toEqual({ multicastAddress: MDNS_ADDR, iface: '10.0.0.9' });

    // Next send retries 10.0.0.9 and succeeds, then stops retrying.
    mdnsSock.send(Buffer.from('s3'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.membershipCalls).toHaveLength(4);
    expect(fakeSock.membershipCalls[3]).toEqual({ multicastAddress: MDNS_ADDR, iface: '10.0.0.9' });

    mdnsSock.send(Buffer.from('s4'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.membershipCalls).toHaveLength(4);

    // 192.168.31.108 disappears and later returns with the same IP -> must re-join cleanly!
    currentIfaces = ['192.168.139.3', '10.0.0.9'];
    mdnsSock.send(Buffer.from('s5'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.membershipCalls).toHaveLength(4);

    currentIfaces = ['192.168.31.108', '192.168.139.3', '10.0.0.9'];
    mdnsSock.send(Buffer.from('s6'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.membershipCalls).toHaveLength(5);
    expect(fakeSock.membershipCalls[4]).toEqual({ multicastAddress: MDNS_ADDR, iface: '192.168.31.108' });

    await mdnsSock.close();

    // Offline boot: no NICs at startup -> joins default multicast membership once, then joins NIC when online.
    const offlineSock = new FakeDgramSocket();
    let offlineIfaces: string[] = [];
    const offlineMdns = await createUdpMdnsSocket({
      dgramSocketFactory: () => offlineSock,
      getLocalIpv4: () => offlineIfaces,
    });
    expect(offlineSock.membershipCalls).toEqual([{ multicastAddress: MDNS_ADDR, iface: undefined }]);

    offlineMdns.send(Buffer.from('still-offline'), MDNS_PORT, MDNS_ADDR);
    offlineSock.flushAllSends();
    expect(offlineSock.membershipCalls).toHaveLength(1);

    offlineIfaces = ['192.168.31.108'];
    offlineMdns.send(Buffer.from('now-online'), MDNS_PORT, MDNS_ADDR);
    offlineSock.flushAllSends();
    expect(offlineSock.membershipCalls).toEqual([
      { multicastAddress: MDNS_ADDR, iface: undefined },
      { multicastAddress: MDNS_ADDR, iface: '192.168.31.108' },
    ]);

    await offlineMdns.close();
  });

  it('drops stale kernel multicast memberships on non-darwin when transient interfaces disappear repeatedly', async () => {
    const fakeSock = new FakeDgramSocket();
    fakeSock.onDropMembership = (_group, iface) => {
      if (iface === '10.99.1.1') {
        // Best-effort: kernel errors on already-vanished NIC must not break cleanup.
        throw Object.assign(new Error('EADDRNOTAVAIL'), { code: 'EADDRNOTAVAIL' });
      }
    };

    let currentIfaces = ['192.168.31.108', '10.99.0.1'];
    const mdnsSock = await createUdpMdnsSocket({
      dgramSocketFactory: () => fakeSock,
      getLocalIpv4: () => currentIfaces,
      platform: 'linux',
    });

    // Rotate transient bridge/container IPs across multiple sends.
    const transientIps = ['10.99.1.1', '10.99.2.1', '10.99.3.1'];
    for (const nextIp of transientIps) {
      currentIfaces = ['192.168.31.108', nextIp];
      mdnsSock.send(Buffer.from(`rotate-${nextIp}`), MDNS_PORT, MDNS_ADDR);
      fakeSock.flushAllSends();
    }

    // Finally remove the last transient IP.
    currentIfaces = ['192.168.31.108'];
    mdnsSock.send(Buffer.from('rotate-done'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();

    expect(fakeSock.dropMembershipCalls).toEqual([
      { multicastAddress: MDNS_ADDR, iface: '10.99.0.1' },
      { multicastAddress: MDNS_ADDR, iface: '10.99.1.1' },
      { multicastAddress: MDNS_ADDR, iface: '10.99.2.1' },
      { multicastAddress: MDNS_ADDR, iface: '10.99.3.1' },
    ]);

    // If a previously-dropped transient IP returns later (including the one whose drop threw), it re-joins cleanly.
    currentIfaces = ['192.168.31.108', '10.99.1.1'];
    mdnsSock.send(Buffer.from('rejoin'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.membershipCalls.at(-1)).toEqual({ multicastAddress: MDNS_ADDR, iface: '10.99.1.1' });

    await mdnsSock.close();
  });

  it('skips dropMembership on darwin when a secondary IP vanishes so XNU cannot drop surviving en0 membership, while still re-joining returning IPs', async () => {
    const fakeSock = new FakeDgramSocket();
    let currentIfaces = ['192.168.31.108', '192.168.139.3'];
    const mdnsSock = await createUdpMdnsSocket({
      dgramSocketFactory: () => fakeSock,
      getLocalIpv4: () => currentIfaces,
      platform: 'darwin',
    });

    expect(fakeSock.membershipCalls).toEqual([
      { multicastAddress: MDNS_ADDR, iface: '192.168.31.108' },
      { multicastAddress: MDNS_ADDR, iface: '192.168.139.3' },
    ]);

    // Secondary VM bridge IP vanishes -> must NOT call dropMembership on darwin.
    currentIfaces = ['192.168.31.108'];
    mdnsSock.send(Buffer.from('bridge-gone'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.dropMembershipCalls).toEqual([]);

    // Returning IP still re-joins cleanly because it was removed from joinedIps.
    currentIfaces = ['192.168.31.108', '192.168.139.3'];
    mdnsSock.send(Buffer.from('bridge-back'), MDNS_PORT, MDNS_ADDR);
    fakeSock.flushAllSends();
    expect(fakeSock.dropMembershipCalls).toEqual([]);
    expect(fakeSock.membershipCalls).toEqual([
      { multicastAddress: MDNS_ADDR, iface: '192.168.31.108' },
      { multicastAddress: MDNS_ADDR, iface: '192.168.139.3' },
      { multicastAddress: MDNS_ADDR, iface: '192.168.139.3' },
    ]);

    await mdnsSock.close();
  });

  it('waits for queued goodbye sends to flush on close(), rejects new sends, and bounds stalled sends', async () => {
    // Part A: close() drains in-flight + queued sends before closing underlying socket.
    const fakeSock = new FakeDgramSocket();
    const mdnsSock = await createUdpMdnsSocket({
      dgramSocketFactory: () => fakeSock,
      getLocalIpv4: () => ['192.168.31.108', '192.168.139.3'],
    });

    mdnsSock.send(Buffer.from('goodbye-1'), MDNS_PORT, MDNS_ADDR);
    mdnsSock.send(Buffer.from('goodbye-2'), MDNS_PORT, MDNS_ADDR);

    const closeP1 = mdnsSock.close();
    const closeP2 = mdnsSock.close();

    // New sends after close() starts are ignored.
    mdnsSock.send(Buffer.from('after-close'), MDNS_PORT, MDNS_ADDR);
    expect(fakeSock.isClosed).toBe(false);

    // Drain all 4 transmissions (2 packets x 2 NICs).
    fakeSock.flushNextSend();
    expect(fakeSock.isClosed).toBe(false);
    fakeSock.flushNextSend();
    expect(fakeSock.isClosed).toBe(false);
    fakeSock.flushNextSend();
    expect(fakeSock.isClosed).toBe(false);
    fakeSock.flushNextSend();

    await Promise.all([closeP1, closeP2]);
    expect(fakeSock.isClosed).toBe(true);
    expect(fakeSock.closeCalls).toBe(1);
    expect(fakeSock.transmitted.map((t) => `${t.payload}@${t.multicastInterfaceAtTransmit}`)).toEqual([
      'goodbye-1@192.168.31.108',
      'goodbye-1@192.168.139.3',
      'goodbye-2@192.168.31.108',
      'goodbye-2@192.168.139.3',
    ]);

    // Part B: stalled send callback never fires -> close() finishes within bounded timeout and late callback is ignored.
    vi.useFakeTimers();
    const stalledSock = new FakeDgramSocket();
    const stalledMdns = await createUdpMdnsSocket({
      dgramSocketFactory: () => stalledSock,
      getLocalIpv4: () => ['192.168.31.108', '192.168.139.3'],
      closeDrainTimeoutMs: 250,
    });

    stalledMdns.send(Buffer.from('stalled-goodbye'), MDNS_PORT, MDNS_ADDR);
    expect(stalledSock.pendingSends).toHaveLength(1);

    let closeDone = false;
    const stalledClose = stalledMdns.close().then(() => {
      closeDone = true;
    });

    await vi.advanceTimersByTimeAsync(249);
    expect(closeDone).toBe(false);
    expect(stalledSock.isClosed).toBe(false);

    await vi.advanceTimersByTimeAsync(1);
    await stalledClose;
    expect(closeDone).toBe(true);
    expect(stalledSock.isClosed).toBe(true);
    expect(stalledSock.closeCalls).toBe(1);

    // Late callback arriving after close must not call setMulticastInterface or send on the closed socket.
    stalledSock.flushNextSend();
    expect(stalledSock.setIfaceAfterCloseCalls).toBe(0);
    expect(stalledSock.sendAfterCloseCalls).toBe(0);
  });

  it('bounds the pending send queue to 64 entries by dropping oldest queued packets', async () => {
    const fakeSock = new FakeDgramSocket();
    const mdnsSock = await createUdpMdnsSocket({
      dgramSocketFactory: () => fakeSock,
      getLocalIpv4: () => ['192.168.31.108'],
    });

    // Send 70 packets while packet 0 stays in flight -> packets 1..5 dropped, packets 6..69 kept (64 queued).
    for (let i = 0; i < 70; i++) {
      mdnsSock.send(Buffer.from(`p-${i}`), MDNS_PORT, MDNS_ADDR);
    }

    fakeSock.flushAllSends();
    expect(fakeSock.transmitted).toHaveLength(65); // 1 in-flight (p-0) + 64 queued (p-6..p-69)
    expect(fakeSock.transmitted[0]!.payload).toBe('p-0');
    expect(fakeSock.transmitted[1]!.payload).toBe('p-6');
    expect(fakeSock.transmitted.at(-1)!.payload).toBe('p-69');

    await mdnsSock.close();
  });
});
