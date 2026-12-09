import { createPrivateKey, generateKeyPairSync, X509Certificate } from 'node:crypto';
import { mkdtemp, readdir, rm, stat, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import tls from 'node:tls';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import {
  DEFAULT_CLOUDFLARE_STATE,
  DEFAULT_REMOTE_PORT,
  deviceKindLabel,
  deviceKindNoun,
  type DeviceKind,
  isActiveConnectionMode,
  isHostSharingMode,
  isRemoteConnectionStatus,
  isRemoteScope,
  isRemoteState,
  PQ_TLS_GROUP as DASHBOARD_PQ_TLS_GROUP,
  REMOTE_MDNS_SERVICE_TYPE,
  type RemoteState,
} from '../../dashboard/src/remote/types.js';
import {
  certBindingMessage,
  createPqTlsClientOptions,
  createPqTlsServerOptions,
  deriveHostId,
  fingerprintsEqual,
  formatShortCode,
  generateSelfSignedEcCert,
  loadOrCreateHostIdentity,
  normalizeFingerprint,
  PQ_TLS_GROUP,
  signCertBinding,
  verifyCertBinding,
  verifyPqServerSocket,
  verifyPqSocket,
  type HostIdentity,
} from '../src/remote/pq-tls.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix = 'portato-pq-tls-'): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir !== undefined) {
      await rm(dir, { recursive: true, force: true });
    }
  }
});

async function listenTlsServer(server: tls.Server): Promise<number> {
  return await new Promise<number>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', reject);
      const addr = server.address();
      if (addr === null || typeof addr === 'string') {
        reject(new Error('Expected TCP address from TLS server'));
        return;
      }
      resolve(addr.port);
    });
  });
}

async function closeTlsServer(server: tls.Server): Promise<void> {
  await new Promise<void>((resolve) => {
    server.close(() => resolve());
  });
}

describe('generateSelfSignedEcCert', () => {
  it('produces a standards-compliant self-signed X.509 v3 ECDSA P-256 certificate', () => {
    const generated = generateSelfSignedEcCert('Mac Studio Host');
    const x509 = new X509Certificate(generated.certPem);
    const privKey = createPrivateKey(generated.keyPem);

    expect(generated.certPem.startsWith('-----BEGIN CERTIFICATE-----\n')).toBe(true);
    expect(generated.certPem.endsWith('-----END CERTIFICATE-----\n')).toBe(true);
    expect(generated.keyPem.startsWith('-----BEGIN PRIVATE KEY-----\n')).toBe(true);

    expect(x509.subject).toBe('CN=Mac Studio Host');
    expect(x509.issuer).toBe('CN=Mac Studio Host');
    expect(x509.publicKey.asymmetricKeyType).toBe('ec');
    expect(x509.publicKey.asymmetricKeyDetails?.namedCurve).toBe('prime256v1');
    expect(privKey.asymmetricKeyType).toBe('ec');
    expect(privKey.asymmetricKeyDetails?.namedCurve).toBe('prime256v1');
    expect(x509.checkPrivateKey(privKey)).toBe(true);
    expect(x509.verify(x509.publicKey)).toBe(true);
    expect(x509.ca).toBe(false);
    expect(x509.keyUsage).toContain('1.3.6.1.5.5.7.3.1');
    expect(x509.subjectAltName).toContain('DNS:localhost');
    expect(x509.subjectAltName).toContain('IP Address:127.0.0.1');
    expect(generated.fingerprint256).toBe(x509.fingerprint256);
    expect(x509.serialNumber).toMatch(/^[0-9A-Fa-f]+$/);
    expect(x509.validFromDate.getTime()).toBeLessThan(Date.now());
    expect(x509.validToDate.getTime()).toBeGreaterThan(Date.now() + 3600 * 24 * 1000);
  });

  it('encodes UTCTime (< 2050) and GeneralizedTime (>= 2050) per RFC 5280', () => {
    const utcCert = generateSelfSignedEcCert('utc-host', 365);
    const utcX509 = new X509Certificate(utcCert.certPem);
    expect(utcX509.validToDate.getUTCFullYear()).toBeLessThan(2050);

    // 15,000 days (~41 years) guarantees validTo >= 2050 -> GeneralizedTime (tag 0x18).
    const genCert = generateSelfSignedEcCert('gen-host', 15000);
    const genX509 = new X509Certificate(genCert.certPem);
    expect(genX509.validToDate.getUTCFullYear()).toBeGreaterThanOrEqual(2050);
    expect(genX509.verify(genX509.publicKey)).toBe(true);
  });

  it('sanitizes empty and overly long common names and rejects invalid validDays', () => {
    const emptyCn = generateSelfSignedEcCert('   ');
    expect(new X509Certificate(emptyCn.certPem).subject).toBe('CN=Portato Remote Host');

    const longCn = generateSelfSignedEcCert('a'.repeat(120));
    expect(new X509Certificate(longCn.certPem).subject).toBe(`CN=${'a'.repeat(64)}`);

    expect(() => generateSelfSignedEcCert('host', 0)).toThrow(RangeError);
    expect(() => generateSelfSignedEcCert('host', -5)).toThrow(RangeError);
    expect(() => generateSelfSignedEcCert('host', Number.NaN)).toThrow(RangeError);
  });

  it('generates unique serial numbers and keys across calls', () => {
    const first = generateSelfSignedEcCert('host');
    const second = generateSelfSignedEcCert('host');
    expect(new X509Certificate(first.certPem).serialNumber).not.toBe(new X509Certificate(second.certPem).serialNumber);
    expect(first.fingerprint256).not.toBe(second.fingerprint256);
  });
});

describe('ML-DSA-65 identity and certificate binding', () => {
  it('normalizes and compares fingerprints in constant time', () => {
    const cert = generateSelfSignedEcCert('fp-host');
    const normalized = normalizeFingerprint(cert.fingerprint256);

    expect(normalized).toMatch(/^[0-9A-F]{64}$/);
    expect(fingerprintsEqual(cert.fingerprint256, normalized)).toBe(true);
    expect(fingerprintsEqual(cert.fingerprint256, normalized.toLowerCase())).toBe(true);
    expect(
      fingerprintsEqual(cert.fingerprint256, `${normalized.slice(0, -1)}${normalized.endsWith('0') ? '1' : '0'}`),
    ).toBe(false);
    expect(fingerprintsEqual('', '')).toBe(false);
    expect(fingerprintsEqual('NOTHEX', 'NOTHEX')).toBe(false);
    expect(fingerprintsEqual('AABB', 'AABBCC')).toBe(false);
  });

  it('signs and verifies ML-DSA-65 cert bindings and rejects tampered inputs without throwing', () => {
    const kp1 = generateKeyPairSync('ml-dsa-65');
    const kp2 = generateKeyPairSync('ml-dsa-65');
    const ecKp = generateKeyPairSync('ec', { namedCurve: 'prime256v1' });

    const pub1Pem = kp1.publicKey.export({ type: 'spki', format: 'pem' }).toString();
    const priv1Pem = kp1.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
    const pub2Pem = kp2.publicKey.export({ type: 'spki', format: 'pem' }).toString();
    const ecPubPem = ecKp.publicKey.export({ type: 'spki', format: 'pem' }).toString();

    const cert = generateSelfSignedEcCert('bind-host');
    const hostId = deriveHostId(pub1Pem);
    expect(hostId).toMatch(/^[0-9a-f]{32}$/);
    expect(deriveHostId(pub1Pem)).toBe(hostId);
    expect(() => deriveHostId(ecPubPem)).toThrow();

    const msg = certBindingMessage(hostId, cert.fingerprint256);
    expect(msg.toString('utf8')).toBe(
      `portato-pq-tls-binding-v1|${hostId}|${normalizeFingerprint(cert.fingerprint256)}`,
    );

    const sig = signCertBinding(hostId, cert.fingerprint256, priv1Pem);
    expect(sig).toMatch(/^[A-Za-z0-9_-]+$/);

    // Valid with colon-separated and raw lowercase fingerprint
    expect(verifyCertBinding(hostId, cert.fingerprint256, pub1Pem, sig)).toBe(true);
    expect(verifyCertBinding(hostId, normalizeFingerprint(cert.fingerprint256).toLowerCase(), pub1Pem, sig)).toBe(true);

    // Tampered signature
    const flipped = `${sig[0] === 'A' ? 'B' : 'A'}${sig.slice(1)}`;
    expect(verifyCertBinding(hostId, cert.fingerprint256, pub1Pem, flipped)).toBe(false);

    // Wrong hostId (even if signed for a forged hostId, deriveHostId check catches it)
    const forgedId = '0'.repeat(32);
    const forgedSig = signCertBinding(forgedId, cert.fingerprint256, priv1Pem);
    expect(verifyCertBinding(forgedId, cert.fingerprint256, pub1Pem, forgedSig)).toBe(false);

    // Wrong cert fingerprint
    const otherCert = generateSelfSignedEcCert('other-host');
    expect(verifyCertBinding(hostId, otherCert.fingerprint256, pub1Pem, sig)).toBe(false);

    // Wrong ML-DSA-65 public key
    expect(verifyCertBinding(hostId, cert.fingerprint256, pub2Pem, sig)).toBe(false);

    // Non-ML-DSA-65 public key and malformed inputs never throw
    expect(verifyCertBinding(hostId, cert.fingerprint256, ecPubPem, sig)).toBe(false);
    expect(verifyCertBinding(hostId, cert.fingerprint256, 'not-a-pem', sig)).toBe(false);
    expect(verifyCertBinding('', cert.fingerprint256, pub1Pem, sig)).toBe(false);
    expect(verifyCertBinding(hostId, 'short-fp', pub1Pem, sig)).toBe(false);
    expect(verifyCertBinding(hostId, cert.fingerprint256, pub1Pem, 'invalid+base64/==')).toBe(false);
  });

  it('formats deterministic XXXX-XXXX short codes', () => {
    const cert = generateSelfSignedEcCert('short-code-host');
    const kp = generateKeyPairSync('ml-dsa-65');
    const hostId = deriveHostId(kp.publicKey.export({ type: 'spki', format: 'pem' }).toString());

    const code1 = formatShortCode(hostId, cert.fingerprint256);
    const code2 = formatShortCode(hostId, normalizeFingerprint(cert.fingerprint256).toLowerCase());
    expect(code1).toMatch(/^[0-9A-F]{4}-[0-9A-F]{4}$/);
    expect(code1).toBe(code2);

    const otherCert = generateSelfSignedEcCert('short-code-host-2');
    expect(formatShortCode(hostId, otherCert.fingerprint256)).not.toBe(code1);
  });
});

describe('loadOrCreateHostIdentity', () => {
  it('generates, persists with strict permissions, and reloads identically', async () => {
    const dir = join(await makeTempDir(), 'identity');
    const created = await loadOrCreateHostIdentity(dir, 'Studio M4');

    expect(created.hostId).toMatch(/^[0-9a-f]{32}$/);
    expect(created.shortCode).toMatch(/^[0-9A-F]{4}-[0-9A-F]{4}$/);
    expect(
      verifyCertBinding(
        created.hostId,
        created.certFingerprint256,
        created.identityPubKeyPem,
        created.certBindingSignature,
      ),
    ).toBe(true);

    const files = (await readdir(dir)).sort();
    expect(files).toEqual(['identity-mldsa65.pem', 'identity-mldsa65.pub.pem', 'tls-cert.pem', 'tls-key.pem']);

    if (process.platform !== 'win32') {
      expect((await stat(dir)).mode & 0o777).toBe(0o700);
      expect((await stat(join(dir, 'tls-key.pem'))).mode & 0o777).toBe(0o600);
      expect((await stat(join(dir, 'identity-mldsa65.pem'))).mode & 0o777).toBe(0o600);
    }

    const reloaded = await loadOrCreateHostIdentity(dir, 'Studio M4');
    expect(reloaded.hostId).toBe(created.hostId);
    expect(reloaded.certFingerprint256).toBe(created.certFingerprint256);
    expect(reloaded.certPem).toBe(created.certPem);
    expect(reloaded.keyPem).toBe(created.keyPem);
    expect(reloaded.identityPubKeyPem).toBe(created.identityPubKeyPem);
    expect(reloaded.identityPrivKeyPem).toBe(created.identityPrivKeyPem);
    expect(reloaded.shortCode).toBe(created.shortCode);
    expect(
      verifyCertBinding(
        reloaded.hostId,
        reloaded.certFingerprint256,
        reloaded.identityPubKeyPem,
        reloaded.certBindingSignature,
      ),
    ).toBe(true);
  });

  it('rotates TLS cert within 30 days of expiry while preserving ML-DSA-65 identity', async () => {
    const dir = await makeTempDir();
    const initial = await loadOrCreateHostIdentity(dir, 'Rotating Host');

    // Replace TLS cert/key with a valid short-lived cert expiring in 10 days (< 30 day window).
    const expiringSoon = generateSelfSignedEcCert('Rotating Host', 10);
    await writeFile(join(dir, 'tls-cert.pem'), expiringSoon.certPem, 'utf8');
    await writeFile(join(dir, 'tls-key.pem'), expiringSoon.keyPem, { encoding: 'utf8', mode: 0o600 });

    const rotated = await loadOrCreateHostIdentity(dir, 'Rotating Host');
    expect(rotated.hostId).toBe(initial.hostId);
    expect(rotated.identityPubKeyPem).toBe(initial.identityPubKeyPem);
    expect(rotated.identityPrivKeyPem).toBe(initial.identityPrivKeyPem);
    expect(rotated.certFingerprint256).not.toBe(expiringSoon.fingerprint256);
    expect(rotated.certFingerprint256).not.toBe(initial.certFingerprint256);
    expect(
      verifyCertBinding(
        rotated.hostId,
        rotated.certFingerprint256,
        rotated.identityPubKeyPem,
        rotated.certBindingSignature,
      ),
    ).toBe(true);

    // Subsequent load keeps the newly rotated cert without rotating again.
    const stable = await loadOrCreateHostIdentity(dir, 'Rotating Host');
    expect(stable.certFingerprint256).toBe(rotated.certFingerprint256);
  });

  it('recovers missing ML-DSA-65 public key file from private key and rejects corrupted/mismatched files', async () => {
    const dir = await makeTempDir();
    const initial = await loadOrCreateHostIdentity(dir, 'Recover Host');

    await unlink(join(dir, 'identity-mldsa65.pub.pem'));
    const recovered = await loadOrCreateHostIdentity(dir, 'Recover Host');
    expect(recovered.hostId).toBe(initial.hostId);
    expect(recovered.identityPubKeyPem).toBe(initial.identityPubKeyPem);

    // Mismatched TLS cert and key
    const otherCert = generateSelfSignedEcCert('Mismatch');
    await writeFile(join(dir, 'tls-cert.pem'), otherCert.certPem, 'utf8');
    await expect(loadOrCreateHostIdentity(dir)).rejects.toThrow(/does not match private key/);

    // Restore valid TLS cert, corrupt ML-DSA-65 public key with a different keypair
    await writeFile(join(dir, 'tls-cert.pem'), initial.certPem, 'utf8');
    const otherId = generateKeyPairSync('ml-dsa-65');
    await writeFile(
      join(dir, 'identity-mldsa65.pub.pem'),
      otherId.publicKey.export({ type: 'spki', format: 'pem' }).toString(),
      'utf8',
    );
    await expect(loadOrCreateHostIdentity(dir)).rejects.toThrow(/does not match private key/);
  });
});

describe('PQ TLS 1.3 handshake and socket verification', () => {
  async function createIdentity(): Promise<HostIdentity> {
    return await loadOrCreateHostIdentity(await makeTempDir(), 'PQ TLS Test Host');
  }

  it('negotiates TLS 1.3 with X25519MLKEM768 and passes both client and server verification', async () => {
    const identity = await createIdentity();
    let resolveServerCheck!: (value: ReturnType<typeof verifyPqServerSocket>) => void;
    const serverCheckPromise = new Promise<ReturnType<typeof verifyPqServerSocket>>((resolve) => {
      resolveServerCheck = resolve;
    });

    const server = tls.createServer(createPqTlsServerOptions(identity), (socket) => {
      resolveServerCheck(verifyPqServerSocket(socket));
      socket.end('pong-pq');
    });

    const port = await listenTlsServer(server);
    try {
      const clientOpts = createPqTlsClientOptions({
        host: '127.0.0.1',
        port,
        expectedFingerprint256: identity.certFingerprint256,
      });
      // RFC 6066: IP literal host must not be sent as SNI servername.
      expect(clientOpts.servername).toBeUndefined();

      const result = await new Promise<{
        pinned: ReturnType<typeof verifyPqSocket>;
        unpinned: ReturnType<typeof verifyPqSocket>;
        wrongPin: ReturnType<typeof verifyPqSocket>;
        payload: string;
      }>((resolve, reject) => {
        const chunks: Buffer[] = [];
        const client = tls.connect(clientOpts, () => {
          const pinned = verifyPqSocket(client, identity.certFingerprint256);
          const unpinned = verifyPqSocket(client);
          const wrongPin = verifyPqSocket(client, '00:'.repeat(31) + '00');
          client.on('data', (chunk: Buffer) => chunks.push(chunk));
          client.once('end', () => {
            resolve({ pinned, unpinned, wrongPin, payload: Buffer.concat(chunks).toString('utf8') });
          });
        });
        client.once('error', reject);
      });

      const serverVerification = await serverCheckPromise;

      expect(result.payload).toBe('pong-pq');
      expect(result.pinned).toEqual({
        ok: true,
        protocol: 'TLSv1.3',
        pqGroup: PQ_TLS_GROUP,
        fingerprint256: identity.certFingerprint256,
      });
      expect(result.unpinned).toEqual({
        ok: true,
        protocol: 'TLSv1.3',
        pqGroup: PQ_TLS_GROUP,
        fingerprint256: identity.certFingerprint256,
      });
      expect(result.wrongPin.ok).toBe(false);
      expect(serverVerification).toEqual({
        ok: true,
        protocol: 'TLSv1.3',
        pqGroup: PQ_TLS_GROUP,
      });
    } finally {
      await closeTlsServer(server);
    }
  });

  it('sets SNI servername for DNS hostnames and skips it for IP literals', () => {
    expect(createPqTlsClientOptions({ host: 'studio.local', port: 8443 }).servername).toBe('studio.local');
    expect(createPqTlsClientOptions({ host: '127.0.0.1', port: 8443 }).servername).toBeUndefined();
    expect(createPqTlsClientOptions({ host: '::1', port: 8443 }).servername).toBeUndefined();
    expect(createPqTlsClientOptions({ host: '127.0.0.1', port: 8443, servername: 'localhost' }).servername).toBe(
      'localhost',
    );
  });

  it('rejects classical-only (X25519) and TLS 1.2 clients at the TLS handshake layer', async () => {
    const identity = await createIdentity();
    let acceptedCount = 0;

    const server = tls.createServer(createPqTlsServerOptions(identity), (socket) => {
      acceptedCount++;
      socket.destroy();
    });
    server.on('tlsClientError', () => {});

    const port = await listenTlsServer(server);
    try {
      await expect(
        new Promise<void>((resolve, reject) => {
          const client = tls.connect(
            {
              host: '127.0.0.1',
              port,
              minVersion: 'TLSv1.3',
              maxVersion: 'TLSv1.3',
              ecdhCurve: 'X25519',
              rejectUnauthorized: false,
            },
            () => {
              client.destroy();
              resolve();
            },
          );
          client.once('error', reject);
        }),
      ).rejects.toThrow();

      await expect(
        new Promise<void>((resolve, reject) => {
          const client = tls.connect(
            {
              host: '127.0.0.1',
              port,
              minVersion: 'TLSv1.2',
              maxVersion: 'TLSv1.2',
              rejectUnauthorized: false,
            },
            () => {
              client.destroy();
              resolve();
            },
          );
          client.once('error', reject);
        }),
      ).rejects.toThrow();

      expect(acceptedCount).toBe(0);
    } finally {
      await closeTlsServer(server);
    }
  });

  it('fails verifyPqSocket and verifyPqServerSocket when a classical X25519 TLS 1.3 group is negotiated', async () => {
    const identity = await createIdentity();
    let resolveServerCheck!: (value: ReturnType<typeof verifyPqServerSocket>) => void;
    const serverCheckPromise = new Promise<ReturnType<typeof verifyPqServerSocket>>((resolve) => {
      resolveServerCheck = resolve;
    });

    const classicalServer = tls.createServer(
      {
        key: identity.keyPem,
        cert: identity.certPem,
        minVersion: 'TLSv1.3',
        maxVersion: 'TLSv1.3',
        ecdhCurve: 'X25519',
      },
      (socket) => {
        resolveServerCheck(verifyPqServerSocket(socket));
        socket.end();
      },
    );

    const port = await listenTlsServer(classicalServer);
    try {
      const clientCheck = await new Promise<ReturnType<typeof verifyPqSocket>>((resolve, reject) => {
        const client = tls.connect(
          {
            host: '127.0.0.1',
            port,
            minVersion: 'TLSv1.3',
            maxVersion: 'TLSv1.3',
            ecdhCurve: 'X25519',
            rejectUnauthorized: false,
          },
          () => {
            const check = verifyPqSocket(client, identity.certFingerprint256);
            client.resume();
            client.once('end', () => resolve(check));
            client.end();
          },
        );
        client.once('error', reject);
      });

      const serverCheck = await serverCheckPromise;

      expect(clientCheck.ok).toBe(false);
      if (!clientCheck.ok) {
        expect(clientCheck.reason).toContain('X25519');
      }
      expect(serverCheck.ok).toBe(false);
    } finally {
      await closeTlsServer(classicalServer);
    }
  });
});

describe('remote dashboard types and guards', () => {
  it('exports matching constants and validates RemoteState structures', () => {
    expect(DEFAULT_REMOTE_PORT).toBe(8443);
    expect(DASHBOARD_PQ_TLS_GROUP).toBe(PQ_TLS_GROUP);
    expect(REMOTE_MDNS_SERVICE_TYPE).toBe('_portato._tcp.local');

    expect(isHostSharingMode('off')).toBe(true);
    expect(isHostSharingMode('inference')).toBe(true);
    expect(isHostSharingMode('control')).toBe(true);
    expect(isHostSharingMode('admin')).toBe(false);

    expect(isRemoteScope('inference')).toBe(true);
    expect(isRemoteScope('control')).toBe(true);
    expect(isRemoteScope('off')).toBe(false);

    expect(isActiveConnectionMode('local')).toBe(true);
    expect(isActiveConnectionMode('remote-engine')).toBe(true);
    expect(isActiveConnectionMode('remote-control')).toBe(true);
    expect(isActiveConnectionMode('remote')).toBe(false);

    expect(isRemoteConnectionStatus('connected')).toBe(true);
    expect(isRemoteConnectionStatus('unknown')).toBe(false);

    const validState: RemoteState = {
      available: true,
      isRemoteSession: false,
      deviceKind: 'mac',
      host: {
        mode: 'control',
        running: true,
        port: DEFAULT_REMOTE_PORT,
        boundPort: DEFAULT_REMOTE_PORT,
        hostName: 'Mac Studio',
        advertiseMdns: true,
        hostId: 'a'.repeat(32),
        addresses: ['192.168.1.10'],
        certFingerprint256: 'AA:'.repeat(31) + 'AA',
        shortCode: 'ABCD-1234',
        pqGroup: DASHBOARD_PQ_TLS_GROUP,
        identityAlgorithm: 'ML-DSA-65',
        activePairing: {
          pin: '123456',
          scope: 'control',
          expiresAt: Date.now() + 60_000,
          pairingCode: 'portato://pair?...',
          shortCode: 'ABCD-1234',
          requestId: 'req-1',
          deviceName: 'MacBook Air',
        },
        pairRequests: [
          {
            id: 'req-1',
            deviceName: 'MacBook Air',
            address: '192.168.1.20',
            createdAt: Date.now(),
            expiresAt: Date.now() + 60_000,
            status: 'approved',
            scope: 'control',
          },
        ],
        devices: [
          {
            id: 'dev-1',
            name: 'MacBook Air',
            scope: 'control',
            createdAt: Date.now(),
            lastSeenAt: null,
            peerHostId: null,
            connected: true,
          },
        ],
        activeConnections: 1,
        error: null,
      },
      active: {
        mode: 'local',
        status: 'disconnected',
        hostId: null,
        hostName: null,
        hostAddress: null,
        pqGroup: null,
        error: null,
        localProxyUrl: null,
      },
      discovered: [
        {
          hostId: 'b'.repeat(32),
          name: 'Mac mini',
          addresses: ['192.168.1.20'],
          port: 8443,
          certFpPrefix: 'AABBCCDD',
          capabilities: ['inference', 'control'],
          deviceKind: 'mac',
          pairingOpen: true,
          lastSeenAt: Date.now(),
        },
      ],
      savedHosts: [
        {
          hostId: 'b'.repeat(32),
          name: 'Mac mini',
          kind: 'portato',
          host: '192.168.1.20',
          port: 8443,
          addresses: ['192.168.1.20'],
          certFingerprint256: 'BB:'.repeat(31) + 'BB',
          identityPubKeyPem: '-----BEGIN PUBLIC KEY-----\n...\n-----END PUBLIC KEY-----\n',
          shortCode: '1234-ABCD',
          scope: 'control',
          pqVerified: true,
          lastConnectedAt: Date.now(),
          addedAt: Date.now(),
          tokenLink: null,
        },
      ],
      discovering: false,
      outgoingPair: {
        id: 'out-1',
        hostId: 'b'.repeat(32),
        hostName: 'Mac mini',
        address: '192.168.1.20:8443',
        status: 'waiting',
        pinExpiresAt: null,
        error: null,
        savedHostId: null,
      },
      cloudflare: { ...DEFAULT_CLOUDFLARE_STATE },
    };

    expect(isRemoteState(validState)).toBe(true);
    const relayHost = {
      ...validState.savedHosts[0]!,
      host: '',
      port: 0,
      relay: { url: 'https://portato-relay-bbbbbbbbbbbbbbbb.alice.workers.dev' },
      path: 'relay' as const,
    };
    expect(isRemoteState({ ...validState, savedHosts: [relayHost] })).toBe(true);
    expect(isRemoteState({ ...validState, savedHosts: [{ ...relayHost, path: 'tunnel' }] })).toBe(false);
    expect(isRemoteState({ ...validState, savedHosts: [{ ...relayHost, relay: { url: 7 } }] })).toBe(false);
    expect(isRemoteState({ ...validState, savedHosts: [{ ...relayHost, deviceKind: 'rtx-spark' }] })).toBe(true);
    expect(isRemoteState({ ...validState, savedHosts: [{ ...relayHost, deviceKind: 'jetson' }] })).toBe(true);
    expect(isRemoteState({ ...validState, savedHosts: [{ ...relayHost, deviceKind: 7 }] })).toBe(false);
    const peer = validState.discovered[0]!;
    expect(isRemoteState({ ...validState, discovered: [{ ...peer, deviceKind: 'jetson' }] })).toBe(true);
    const peerWithoutKind: Record<string, unknown> = { ...peer };
    delete peerWithoutKind.deviceKind;
    expect(isRemoteState({ ...validState, discovered: [peerWithoutKind] })).toBe(false);
    expect(isRemoteState({ ...validState, deviceKind: 'dgx-spark' })).toBe(true);
    const withoutKind: Record<string, unknown> = { ...validState };
    delete withoutKind.deviceKind;
    expect(isRemoteState(withoutKind)).toBe(false);
    const withoutCloudflare: Record<string, unknown> = { ...validState };
    delete withoutCloudflare.cloudflare;
    expect(isRemoteState(withoutCloudflare)).toBe(false);
    expect(isRemoteState({ ...validState, cloudflare: { ...DEFAULT_CLOUDFLARE_STATE, status: 'deployed' } })).toBe(
      false,
    );
    expect(
      isRemoteState({
        ...validState,
        cloudflare: { ...DEFAULT_CLOUDFLARE_STATE, status: 'limit', limitResetsAt: Date.UTC(2026, 11, 9) },
      }),
    ).toBe(true);
    expect(isRemoteState({ ...validState, outgoingPair: null })).toBe(true);
    const withoutOutgoing: Record<string, unknown> = { ...validState };
    delete withoutOutgoing.outgoingPair;
    expect(isRemoteState(withoutOutgoing)).toBe(false);
    expect(isRemoteState({ ...validState, outgoingPair: { ...validState.outgoingPair, status: 'pending' } })).toBe(
      false,
    );
    expect(isRemoteState({ ...validState, outgoingPair: { ...validState.outgoingPair, id: undefined } })).toBe(false);
    expect(isRemoteState({ ...validState, host: { ...validState.host, pairRequests: undefined } })).toBe(false);
    expect(
      isRemoteState({
        ...validState,
        host: { ...validState.host, pairRequests: [{ ...validState.host.pairRequests[0], status: 'waiting' }] },
      }),
    ).toBe(false);
    expect(
      isRemoteState({
        ...validState,
        host: { ...validState.host, activePairing: { ...validState.host.activePairing, requestId: undefined } },
      }),
    ).toBe(false);
    expect(isRemoteState(null)).toBe(false);
    expect(isRemoteState({})).toBe(false);
    expect(isRemoteState({ ...validState, host: { ...validState.host, identityAlgorithm: 'Ed25519' } })).toBe(false);
    expect(isRemoteState({ ...validState, active: { ...validState.active, mode: 'bogus' } })).toBe(false);
    expect(isRemoteState({ ...validState, savedHosts: [{ ...validState.savedHosts[0], kind: 'other' }] })).toBe(false);
  });
});

describe('device kind labels', () => {
  it('names each kind, and a token this build does not know as a device', () => {
    const unknown = 'jetson' as DeviceKind;
    expect([deviceKindLabel('mac'), deviceKindLabel('rtx-spark'), deviceKindLabel('dgx-spark')]).toEqual([
      'Mac',
      'RTX Spark',
      'DGX Spark',
    ]);
    expect([deviceKindLabel('device'), deviceKindLabel(unknown), deviceKindLabel(undefined)]).toEqual([
      'Device',
      'Device',
      'Device',
    ]);
    expect([deviceKindNoun('rtx-spark'), deviceKindNoun('device'), deviceKindNoun(unknown)]).toEqual([
      'RTX Spark',
      'device',
      'device',
    ]);
  });
});
