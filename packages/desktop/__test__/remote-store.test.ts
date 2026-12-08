import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { newRelayKey, type RelayEndpoint } from '../src/remote/relay/address.js';
import { atomicWritePrivateFile, openRemoteStore, type RemoteStore, type SecretBox } from '../src/remote/store.js';

const HOST_ID = 'd'.repeat(32);
const OLD_URL = 'https://portato-relay-a1b2c3d4.alice.workers.dev';
const NEW_URL = 'https://portato-relay-a1b2c3d4.bob.workers.dev';
const WRITE_FAILED = 'disk full';

type StoreFile = 'config.json' | 'secrets.json';

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanups.length > 0) await cleanups.pop()?.();
});

/** Encrypts by reversing the bytes, so a test can tell sealed text from plain text on disk. */
function reversingSecretBox(): SecretBox {
  return {
    isAvailable: () => true,
    isOsBacked: () => true,
    encrypt: (plaintext: string) => Buffer.from(plaintext, 'utf8').reverse(),
    decrypt: (ciphertext: Buffer) => Buffer.from(ciphertext).reverse().toString('utf8'),
  };
}

interface Disk {
  dir: string;
  store: RemoteStore;
  /** Files written (or tried) since the last {@link Disk.take}, in order. */
  take: () => string[];
  /** The next write of this file fails. */
  failNext: (file: StoreFile) => void;
  /** The next write of this file waits until the returned release is called. */
  holdNext: (file: StoreFile) => { reached: Promise<void>; release: () => void };
  reopen: () => Promise<RemoteStore>;
}

async function openDisk(): Promise<Disk> {
  const root = await mkdtemp(join(tmpdir(), 'portato-store-'));
  cleanups.push(() => rm(root, { recursive: true, force: true }));
  const dir = join(root, 'remote');
  let writes: string[] = [];
  let failing: StoreFile | null = null;
  let held: { file: StoreFile; reached: () => void; release: Promise<void> } | null = null;
  const store = await openRemoteStore({
    dir,
    secretBox: reversingSecretBox(),
    writePrivateFile: async (file, content) => {
      const name = basename(file);
      writes.push(name);
      if (failing === name) {
        failing = null;
        throw new Error(WRITE_FAILED);
      }
      const hold = held;
      if (hold !== null && hold.file === name) {
        held = null;
        hold.reached();
        await hold.release;
      }
      await atomicWritePrivateFile(file, content);
    },
  });
  cleanups.push(() => store.flush());
  await store.upsertSavedHost(
    {
      hostId: HOST_ID,
      name: 'Studio',
      kind: 'portato',
      host: '',
      port: 0,
      addresses: [],
      certFingerprint256: 'AB'.repeat(32),
      scope: 'control',
      pqVerified: true,
      lastConnectedAt: null,
      addedAt: 1,
    },
    'device-token',
  );
  writes = [];
  return {
    dir,
    store,
    take: () => {
      const taken = writes;
      writes = [];
      return taken;
    },
    failNext: (file) => {
      failing = file;
    },
    holdNext: (file) => {
      let release!: () => void;
      const releasePromise = new Promise<void>((resolve) => (release = resolve));
      const reached = new Promise<void>((resolve) => {
        held = { file, reached: resolve, release: releasePromise };
      });
      cleanups.push(async () => release());
      return { reached, release };
    },
    reopen: () => openRemoteStore({ dir, secretBox: reversingSecretBox() }),
  };
}

/** Host ids that have a relay key in secrets.json. */
async function relayKeyIds(disk: Disk): Promise<string[]> {
  const secrets = JSON.parse(await readFile(join(disk.dir, 'secrets.json'), 'utf8')) as {
    relayKeys?: Record<string, unknown>;
  };
  return Object.keys(secrets.relayKeys ?? {});
}

async function expectRelay(disk: Disk, relay: RelayEndpoint | null): Promise<void> {
  expect(disk.store.getHostRelay(HOST_ID)).toEqual(relay);
  expect((await disk.reopen()).getHostRelay(HOST_ID)).toEqual(relay);
}

describe('RemoteStore.setHostRelay', () => {
  it('keeps the old relay on disk and in memory when its new key cannot be written, and writes both when the same relay comes again', async () => {
    const disk = await openDisk();
    const before = { url: OLD_URL, accessKey: newRelayKey() };
    const after = { url: NEW_URL, accessKey: newRelayKey() };
    expect(await disk.store.setHostRelay(HOST_ID, before)).toBe(true);
    disk.take();

    disk.failNext('secrets.json');
    await expect(disk.store.setHostRelay(HOST_ID, after)).rejects.toThrow(WRITE_FAILED);
    expect(disk.take()).toEqual(['secrets.json']);
    expect(disk.store.getSavedHost(HOST_ID)?.relay).toEqual({ url: OLD_URL });
    await expectRelay(disk, before);

    expect(await disk.store.setHostRelay(HOST_ID, after)).toBe(true);
    expect(disk.take()).toEqual(['secrets.json', 'config.json']);
    await expectRelay(disk, after);
  });

  it('dials the new relay while its URL waits to be written, writes the URL when the same relay comes again, and nothing once it is on disk', async () => {
    const disk = await openDisk();
    const before = { url: OLD_URL, accessKey: newRelayKey() };
    const after = { url: NEW_URL, accessKey: newRelayKey() };
    expect(await disk.store.setHostRelay(HOST_ID, before)).toBe(true);
    disk.take();

    disk.failNext('config.json');
    await expect(disk.store.setHostRelay(HOST_ID, after)).rejects.toThrow(WRITE_FAILED);
    expect(disk.take()).toEqual(['secrets.json', 'config.json']);
    expect(disk.store.getSavedHost(HOST_ID)?.relay).toEqual({ url: OLD_URL });
    await expectRelay(disk, after);

    expect(await disk.store.setHostRelay(HOST_ID, after)).toBe(true);
    expect(disk.take()).toEqual(['config.json']);
    await expectRelay(disk, after);

    expect(await disk.store.setHostRelay(HOST_ID, after)).toBe(false);
    expect(disk.take()).toEqual([]);
  });

  it('moves a relay to a new URL that keeps its key', async () => {
    const disk = await openDisk();
    const accessKey = newRelayKey();
    expect(await disk.store.setHostRelay(HOST_ID, { url: OLD_URL, accessKey })).toBe(true);
    disk.take();

    expect(await disk.store.setHostRelay(HOST_ID, { url: NEW_URL, accessKey })).toBe(true);
    expect(disk.take()).toEqual(['secrets.json', 'config.json']);
    await expectRelay(disk, { url: NEW_URL, accessKey });
  });

  it('a first relay whose URL write failed reads as none until the same relay comes again', async () => {
    const disk = await openDisk();
    const relay = { url: OLD_URL, accessKey: newRelayKey() };

    disk.failNext('config.json');
    await expect(disk.store.setHostRelay(HOST_ID, relay)).rejects.toThrow(WRITE_FAILED);
    expect(disk.store.getSavedHost(HOST_ID)?.relay).toBeUndefined();
    await expectRelay(disk, null);

    expect(await disk.store.setHostRelay(HOST_ID, relay)).toBe(true);
    expect(disk.take()).toEqual(['secrets.json', 'config.json', 'config.json']);
    await expectRelay(disk, relay);
  });

  it('drops the URL before the key, and drops a key whose write failed when the removal comes again', async () => {
    const disk = await openDisk();
    const relay = { url: OLD_URL, accessKey: newRelayKey() };
    expect(await disk.store.setHostRelay(HOST_ID, relay)).toBe(true);
    disk.take();

    disk.failNext('config.json');
    await expect(disk.store.setHostRelay(HOST_ID, null)).rejects.toThrow(WRITE_FAILED);
    expect(disk.take()).toEqual(['config.json']);
    await expectRelay(disk, relay);

    disk.failNext('secrets.json');
    await expect(disk.store.setHostRelay(HOST_ID, null)).rejects.toThrow(WRITE_FAILED);
    expect(disk.take()).toEqual(['config.json', 'secrets.json']);
    expect(disk.store.getSavedHost(HOST_ID)?.relay).toBeUndefined();
    await expectRelay(disk, null);
    expect(await relayKeyIds(disk)).toEqual([HOST_ID]);

    expect(await disk.store.setHostRelay(HOST_ID, null)).toBe(true);
    expect(disk.take()).toEqual(['secrets.json']);
    expect(await relayKeyIds(disk)).toEqual([]);
    expect(await disk.store.setHostRelay(HOST_ID, null)).toBe(false);
    expect(disk.take()).toEqual([]);
  });

  it('applies relay changes sent before the last one ended in the order they were sent', async () => {
    const cases = [
      'drop, then set the same URL',
      'drop, then set a new URL',
      'set from none, then drop',
      'set a new URL, then drop',
    ] as const;
    for (const order of cases) {
      const disk = await openDisk();
      const first = { url: OLD_URL, accessKey: newRelayKey() };
      if (order !== 'set from none, then drop') expect(await disk.store.setHostRelay(HOST_ID, first)).toBe(true);
      const next = { url: order === 'drop, then set the same URL' ? OLD_URL : NEW_URL, accessKey: newRelayKey() };
      const sent: Array<RelayEndpoint | null> = order.startsWith('drop') ? [null, next] : [next, null];
      const answers = await Promise.all(sent.map((relay) => disk.store.setHostRelay(HOST_ID, relay)));
      expect([order, answers]).toEqual([order, [true, true]]);
      const last = sent[1] ?? null;
      expect([order, disk.store.getHostRelay(HOST_ID)]).toEqual([order, last]);
      expect([order, disk.store.getSavedHost(HOST_ID)?.relay]).toEqual([
        order,
        last === null ? undefined : { url: last.url },
      ]);
      const reopened = await disk.reopen();
      expect([order, reopened.getHostRelay(HOST_ID)]).toEqual([order, last]);
      expect([order, reopened.getSavedHost(HOST_ID)?.relay]).toEqual([
        order,
        last === null ? undefined : { url: last.url },
      ]);
      expect([order, await relayKeyIds(disk)]).toEqual([order, last === null ? [] : [HOST_ID]]);
    }
  });

  it('keeps no relay key for a host removed while its key is written', async () => {
    const disk = await openDisk();
    const held = disk.holdNext('secrets.json');
    const saving = disk.store.setHostRelay(HOST_ID, { url: OLD_URL, accessKey: newRelayKey() });
    await held.reached;
    const removing = disk.store.removeSavedHost(HOST_ID);
    held.release();
    await Promise.all([saving, removing]);
    await disk.store.flush();

    expect(disk.store.getSavedHost(HOST_ID)).toBeUndefined();
    expect(await relayKeyIds(disk)).toEqual([]);
    expect((await disk.reopen()).getSavedHost(HOST_ID)).toBeUndefined();
  });
});
