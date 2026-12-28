import { randomBytes } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import type { RemoteScope } from '../../dashboard/src/remote/types.js';
import type { PushRegistration } from '../src/remote/push.js';
import { newRelayKey, type RelayEndpoint } from '../src/remote/relay/address.js';
import {
  atomicWritePrivateFile,
  createPlainSecretBox,
  openRemoteStore,
  type RemoteStore,
  type SecretBox,
} from '../src/remote/store.js';

const HOST_ID = 'd'.repeat(32);
const OLD_URL = 'https://portato-relay-a1b2c3d4e5f6a7b8.alice.workers.dev';
const NEW_URL = 'https://portato-relay-a1b2c3d4e5f6a7b8.bob.workers.dev';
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
      tokenLink: null,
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

  it('gives a host removed and saved again while its key is written no relay from a change that is no longer current, and a later change for it applies', async () => {
    for (const later of ['set', 'drop'] as const) {
      const disk = await openDisk();
      const saved = disk.store.getSavedHost(HOST_ID)!;
      let pairing = 1;
      const sentUnder = pairing;
      const held = disk.holdNext('secrets.json');
      const stale = disk.store.setHostRelay(
        HOST_ID,
        { url: OLD_URL, accessKey: newRelayKey() },
        () => pairing === sentUnder,
      );
      await held.reached;
      pairing += 1;
      const removing = disk.store.removeSavedHost(HOST_ID);
      pairing += 1;
      const pairingAgain = disk.store.upsertSavedHost(saved, 'device-token-2');
      held.release();
      const [applied] = await Promise.all([stale, removing, pairingAgain]);
      await disk.store.flush();

      expect([later, disk.store.getSavedHost(HOST_ID)?.relay]).toEqual([later, undefined]);
      expect([later, disk.store.getHostRelay(HOST_ID)]).toEqual([later, null]);
      const reopened = await disk.reopen();
      expect([later, reopened.getSavedHost(HOST_ID)?.relay]).toEqual([later, undefined]);
      expect([later, reopened.getHostRelay(HOST_ID)]).toEqual([later, null]);
      expect([later, applied]).toEqual([later, false]);
      expect([later, await relayKeyIds(disk)]).toEqual([later, []]);

      const current = pairing;
      const next = later === 'set' ? { url: NEW_URL, accessKey: newRelayKey() } : null;
      expect([later, await disk.store.setHostRelay(HOST_ID, next, () => pairing === current)]).toEqual([
        later,
        next !== null,
      ]);
      await expectRelay(disk, next);
      expect([later, await relayKeyIds(disk)]).toEqual([later, next === null ? [] : [HOST_ID]]);
    }
  });

  it('writes nothing for a change that is no longer current when it starts', async () => {
    const disk = await openDisk();
    let current = true;
    const held = disk.holdNext('config.json');
    const first = disk.store.setHostRelay(HOST_ID, { url: OLD_URL, accessKey: newRelayKey() });
    await held.reached;
    const second = disk.store.setHostRelay(HOST_ID, { url: NEW_URL, accessKey: newRelayKey() }, () => current);
    current = false;
    held.release();
    expect(await first).toBe(true);
    expect(await second).toBe(false);
    expect(disk.take()).toEqual(['secrets.json', 'config.json']);
    expect(disk.store.getHostRelay(HOST_ID)?.url).toBe(OLD_URL);
  });

  it('writes no URL for a change that stops being current while its URL write waits behind another write', async () => {
    const disk = await openDisk();
    const saved = disk.store.getSavedHost(HOST_ID)!;
    let pairing = 1;
    const heldKey = disk.holdNext('secrets.json');
    const stale = disk.store.setHostRelay(HOST_ID, { url: OLD_URL, accessKey: newRelayKey() }, () => pairing === 1);
    await heldKey.reached;
    const heldRename = disk.holdNext('config.json');
    const renaming = disk.store.renameSavedHost(HOST_ID, 'Studio 2');
    heldKey.release();
    await heldRename.reached;
    pairing += 1;
    const removing = disk.store.removeSavedHost(HOST_ID);
    pairing += 1;
    const pairingAgain = disk.store.upsertSavedHost(saved, 'device-token-2');
    heldRename.release();
    const [applied] = await Promise.all([stale, renaming, removing, pairingAgain]);
    await disk.store.flush();

    expect(applied).toBe(false);
    expect(disk.store.getSavedHost(HOST_ID)?.relay).toBeUndefined();
    const reopened = await disk.reopen();
    expect(reopened.getSavedHost(HOST_ID)?.relay).toBeUndefined();
    expect(reopened.getHostRelay(HOST_ID)).toBeNull();
  });

  it('leaves a host paired again as the pairing saved it, in memory and on disk, when a relay change stops being current while its own write is on the way to disk', async () => {
    const cases = [
      { change: 'drop', held: 'config.json', again: 'pair' },
      { change: 'drop', held: 'config.json', again: 'forget, then pair' },
      { change: 'set', held: 'secrets.json', again: 'pair' },
      { change: 'set', held: 'secrets.json', again: 'forget, then pair' },
      { change: 'set', held: 'config.json', again: 'pair' },
      { change: 'set', held: 'config.json', again: 'forget, then pair' },
    ] as const;
    for (const { change, held: file, again } of cases) {
      const label = `${change} with its ${file} write held, ${again}`;
      const disk = await openDisk();
      const before = { url: OLD_URL, accessKey: newRelayKey() };
      expect(await disk.store.setHostRelay(HOST_ID, before)).toBe(true);
      const sent = change === 'set' ? { url: NEW_URL, accessKey: newRelayKey() } : null;
      let pairing = 1;
      const held = disk.holdNext(file);
      const stale = disk.store.setHostRelay(HOST_ID, sent, () => pairing === 1);
      await held.reached;

      const steps: Array<Promise<unknown>> = [];
      const { relay: _left, ...bare } = disk.store.getSavedHost(HOST_ID)!;
      if (again === 'pair') {
        pairing += 1;
        steps.push(disk.store.upsertSavedHost(disk.store.getSavedHost(HOST_ID)!, 'device-token-2'));
      } else {
        pairing += 1;
        steps.push(disk.store.removeSavedHost(HOST_ID));
        pairing += 1;
        steps.push(disk.store.upsertSavedHost(bare, 'device-token-2'));
      }
      held.release();
      const [applied] = await Promise.all([stale, ...steps]);
      await disk.store.flush();

      // A key written before the pairing is the host's key when the pairing keeps its relay.
      const keyBeforePairing = file === 'config.json' && sent !== null ? sent : before;
      const want =
        again === 'pair'
          ? { marker: { url: OLD_URL }, relay: keyBeforePairing, keys: [HOST_ID] }
          : { marker: undefined, relay: null, keys: [] };
      expect([label, applied]).toEqual([label, false]);
      for (const store of [disk.store, await disk.reopen()]) {
        expect([label, store.getSavedHost(HOST_ID)?.relay]).toEqual([label, want.marker]);
        expect([label, store.getHostRelay(HOST_ID)]).toEqual([label, want.relay]);
      }
      expect([label, await relayKeyIds(disk)]).toEqual([label, want.keys]);
    }
  });

  it('writes no key for a change that stops being current while its key write waits behind another write', async () => {
    const disk = await openDisk();
    const kept = { url: NEW_URL, accessKey: newRelayKey() };
    expect(await disk.store.setHostRelay(HOST_ID, kept)).toBe(true);
    let pairing = 1;
    const held = disk.holdNext('config.json');
    const renaming = disk.store.renameSavedHost(HOST_ID, 'Studio 2');
    await held.reached;
    const stale = disk.store.setHostRelay(HOST_ID, { url: OLD_URL, accessKey: newRelayKey() }, () => pairing === 1);
    await new Promise<void>((resolve) => setImmediate(resolve));
    pairing += 1;
    held.release();
    expect(await stale).toBe(false);
    await renaming;

    await expectRelay(disk, kept);
  });
});

describe('RemoteStore push registrations', () => {
  const PHONE_HOST_ID = 'e'.repeat(32);

  const newRegistration = (): PushRegistration => ({
    address: `p1.${randomBytes(120).toString('base64url')}`,
    key: randomBytes(32).toString('base64url'),
    needsPerson: true,
    finished: false,
    tells: 'fixed',
  });

  async function pairPhone(store: RemoteStore, deviceHostId = PHONE_HOST_ID): Promise<string> {
    const certFingerprint256 = 'AB'.repeat(32);
    const session = store.startPairing({
      scope: 'control',
      hostId: HOST_ID,
      hostName: 'Studio',
      addresses: ['127.0.0.1'],
      port: 8443,
      certFingerprint256,
      shortCode: 'ABCD-1234',
    });
    const paired = await store.consumePairingPin({
      pin: session.pin,
      hostId: HOST_ID,
      certFingerprint256,
      deviceName: 'iPhone',
      deviceHostId,
      mobile: true,
      maxAllowedScope: 'control',
    });
    if (!paired.ok) throw new Error(paired.error);
    return paired.device.id;
  }

  /** Every file of the store as text, with each sealed text in it opened too. */
  async function onDisk(disk: Disk): Promise<{ plain: string; opened: string }> {
    const texts = await Promise.all(
      ['config.json', 'secrets.json'].map((file) => readFile(join(disk.dir, file), 'utf8')),
    );
    const opened: string[] = [];
    const open = (value: unknown): void => {
      if (typeof value !== 'object' || value === null) return;
      const { encrypted, data } = value as { encrypted?: unknown; data?: unknown };
      if (encrypted === true && typeof data === 'string') {
        opened.push(reversingSecretBox().decrypt(Buffer.from(data, 'base64')));
      } else {
        for (const entry of Object.values(value)) open(entry);
      }
    };
    for (const text of texts) open(JSON.parse(text));
    return { plain: texts.join('\n'), opened: opened.join('\n') };
  }

  it('keeps a registration sealed in one write, over a restart, and shows no more than that there is one', async () => {
    const disk = await openDisk();
    const phone = await pairPhone(disk.store);
    const other = await pairPhone(disk.store, 'f'.repeat(32));
    const registration = newRegistration();
    expect(disk.store.listDevicePushes()).toEqual([]);
    expect(disk.store.listDevices().every((device) => !('push' in device))).toBe(true);

    disk.take();
    expect(await disk.store.setDevicePush(phone, registration)).toBe(true);
    expect(disk.take()).toEqual(['config.json']);
    expect(await disk.store.setDevicePush('no such device', registration)).toBe(false);
    expect(disk.take()).toEqual([]);

    const { plain, opened } = await onDisk(disk);
    for (const secret of [registration.address, registration.key]) {
      expect(plain).not.toContain(secret);
      expect(plain).not.toContain(Buffer.from(secret).toString('base64'));
      expect(opened).toContain(secret);
    }
    for (const store of [disk.store, await disk.reopen()]) {
      expect(store.listDevicePushes()).toEqual([{ deviceId: phone, ...registration }]);
      expect([store.hasDevicePush(phone), store.hasDevicePush(other)]).toEqual([true, false]);
      const rows = store.listDevices();
      expect(rows.map((device) => device.push)).toEqual([true, undefined]);
      expect(JSON.stringify(rows)).not.toContain(registration.key);
      expect(JSON.stringify(rows)).not.toContain(registration.address);
    }

    const next = { ...newRegistration(), needsPerson: false, finished: true };
    expect(await disk.store.setDevicePush(phone, next)).toBe(true);
    expect((await disk.reopen()).listDevicePushes()).toEqual([{ deviceId: phone, ...next }]);
    expect((await onDisk(disk)).opened).not.toContain(registration.key);
    await disk.store.setDevicePush(phone, { ...registration, needsPerson: false, finished: true });
    expect(disk.store.hasDevicePush(phone)).toBe(true);
    expect(disk.store.listDevices().some((device) => 'push' in device)).toBe(false);
  });

  it('deletes the registration in the write that ends the device: revoked, or paired again', async () => {
    for (const way of ['revoke', 'pair again'] as const) {
      const disk = await openDisk();
      const phone = await pairPhone(disk.store);
      const registration = newRegistration();
      await disk.store.setDevicePush(phone, registration);
      disk.take();
      if (way === 'revoke') await disk.store.revokeDevice(phone);
      else await pairPhone(disk.store);
      expect([way, disk.take()]).toEqual([way, ['config.json']]);
      expect([way, (await onDisk(disk)).opened.includes(registration.key)]).toEqual([way, false]);
      for (const store of [disk.store, await disk.reopen()]) {
        expect([way, store.listDevicePushes()]).toEqual([way, []]);
        expect([way, store.listDevices().filter((device) => 'push' in device)]).toEqual([way, []]);
      }
    }
  });

  it('never pushes to a device whose revocation waits to be written', async () => {
    const disk = await openDisk();
    const phone = await pairPhone(disk.store);
    await disk.store.setDevicePush(phone, newRegistration());
    disk.failNext('config.json');
    await expect(disk.store.revokeDevice(phone)).rejects.toThrow(WRITE_FAILED);
    expect(disk.store.listDevices().map((device) => [device.id, 'push' in device])).toEqual([[phone, false]]);
    expect(disk.store.listDevicePushes()).toEqual([]);
    expect(disk.store.hasDevicePush(phone)).toBe(false);
    expect(await disk.store.setDevicePush(phone, newRegistration())).toBe(false);
  });

  it('keeps nothing for a device revoked while its registration is written', async () => {
    const disk = await openDisk();
    const phone = await pairPhone(disk.store);
    const held = disk.holdNext('config.json');
    const keeping = disk.store.setDevicePush(phone, newRegistration());
    await held.reached;
    const revoking = disk.store.revokeDevice(phone);
    held.release();
    expect(await keeping).toBe(false);
    await revoking;
    expect(disk.store.listDevicePushes()).toEqual([]);
    expect((await disk.reopen()).listDevices()).toEqual([]);
  });

  it('ends a registration, also one still on its way to disk, and with an address only that one', async () => {
    const disk = await openDisk();
    const phone = await pairPhone(disk.store);
    const first = newRegistration();
    const second = newRegistration();
    await disk.store.setDevicePush(phone, first);
    await disk.store.setDevicePush(phone, second);
    expect(await disk.store.clearDevicePush(phone, first.address)).toBe(false);
    expect(disk.store.listDevicePushes()).toEqual([{ deviceId: phone, ...second }]);
    expect(await disk.store.clearDevicePush(phone, second.address)).toBe(true);
    expect(disk.store.listDevicePushes()).toEqual([]);

    const [kept, ended] = await Promise.all([
      disk.store.setDevicePush(phone, first),
      disk.store.clearDevicePush(phone),
    ]);
    expect([kept, ended]).toEqual([true, true]);
    expect(await disk.store.clearDevicePush(phone)).toBe(false);
    expect(await disk.store.clearDevicePush('no such device')).toBe(false);
    const reopened = await disk.reopen();
    expect(reopened.listDevicePushes()).toEqual([]);
    expect(reopened.listDevices().map((device) => device.id)).toEqual([phone]);
    expect((await onDisk(disk)).opened).not.toContain(first.key);
  });

  it('leaves the registration as it is when a write fails', async () => {
    const disk = await openDisk();
    const phone = await pairPhone(disk.store);
    const first = newRegistration();
    await disk.store.setDevicePush(phone, first);
    disk.failNext('config.json');
    await expect(disk.store.setDevicePush(phone, newRegistration())).rejects.toThrow(WRITE_FAILED);
    disk.failNext('config.json');
    await expect(disk.store.clearDevicePush(phone)).rejects.toThrow(WRITE_FAILED);
    for (const store of [disk.store, await disk.reopen()]) {
      expect(store.listDevicePushes()).toEqual([{ deviceId: phone, ...first }]);
    }
  });

  it('drops an entry it does not know or cannot open, and keeps the pairing', async () => {
    const disk = await openDisk();
    const phone = await pairPhone(disk.store);
    await disk.store.setDevicePush(phone, newRegistration());
    const path = join(disk.dir, 'config.json');
    const good = JSON.parse(await readFile(path, 'utf8')) as { devices: Array<Record<string, unknown>> };
    const seal = (text: string) => ({
      encrypted: true,
      data: reversingSecretBox().encrypt(text).toString('base64'),
    });
    const registration = newRegistration();
    const entries: unknown[] = [
      null,
      'text',
      { encrypted: 'yes', data: 'x' },
      { encrypted: true, data: '' },
      { encrypted: true, data: 'not what the box wrote' },
      seal('not json'),
      seal(JSON.stringify({ v: 2, ...registration })),
      seal(JSON.stringify({ v: 1, ...registration, key: 'short' })),
      undefined,
    ];
    for (const push of entries) {
      await writeFile(path, JSON.stringify({ ...good, devices: [{ ...good.devices[0], push }] }));
      const store = await disk.reopen();
      expect(store.listDevicePushes(), JSON.stringify(push)).toEqual([]);
      expect(store.listDevices().map((device) => [device.id, 'push' in device])).toEqual([[phone, false]]);
      expect(await store.setDevicePush(phone, registration)).toBe(true);
      expect(store.listDevicePushes()).toEqual([{ deviceId: phone, ...registration }]);
    }
  });

  it('takes no registration where the box has a key that is no secret, as on Linux without a keyring', async () => {
    const disk = await openDisk();
    const phone = await pairPhone(disk.store);
    const open = await openRemoteStore({
      dir: disk.dir,
      secretBox: { ...reversingSecretBox(), isOsBacked: () => false },
    });
    await expect(open.setDevicePush(phone, newRegistration())).rejects.toThrow('cannot be sealed');
    expect(open.listDevicePushes()).toEqual([]);
  });

  it('takes no registration where nothing can be sealed, and reads none then', async () => {
    const disk = await openDisk();
    const phone = await pairPhone(disk.store);
    await disk.store.setDevicePush(phone, newRegistration());
    const locked = await openRemoteStore({ dir: disk.dir, secretBox: createPlainSecretBox() });
    expect(locked.listDevicePushes()).toEqual([]);
    const registration = newRegistration();
    await expect(locked.setDevicePush(phone, registration)).rejects.toThrow('cannot be sealed');
    expect(await readFile(join(disk.dir, 'config.json'), 'utf8')).not.toContain(registration.address);
  });
});

describe('RemoteStore apps on a paired phone', () => {
  const PHONE_HOST_ID = 'e'.repeat(32);
  const APP_HOST_ID = 'a'.repeat(32);
  const FINGERPRINT = 'AB'.repeat(32);

  interface Key {
    id: string;
    token: string;
    replaced: string[];
  }

  async function pair(
    store: RemoteStore,
    { hostId = PHONE_HOST_ID, scope = 'control' as RemoteScope, mobile = true } = {},
  ): Promise<Key> {
    const session = store.startPairing({
      scope,
      hostId: HOST_ID,
      hostName: 'Studio',
      addresses: ['127.0.0.1'],
      port: 8443,
      certFingerprint256: FINGERPRINT,
      shortCode: 'ABCD-1234',
    });
    const paired = await store.consumePairingPin({
      pin: session.pin,
      hostId: HOST_ID,
      certFingerprint256: FINGERPRINT,
      deviceName: 'iPhone',
      deviceHostId: hostId,
      mobile,
      maxAllowedScope: scope,
    });
    if (!paired.ok) throw new Error(paired.error);
    return { id: paired.device.id, token: paired.deviceToken, replaced: paired.replacedDeviceIds };
  }

  async function grant(store: RemoteStore, phone: Key, hostId = APP_HOST_ID): Promise<Key> {
    const granted = await store.grantApp(phone.id, 'legato', hostId);
    if (!granted.ok) throw new Error(granted.error);
    return { id: granted.device.id, token: granted.deviceToken, replaced: granted.replacedDeviceIds };
  }

  const rows = (store: RemoteStore) => store.listDevices().map(({ id, app, on }) => ({ id, app, on }));
  const phoneRow = ({ id }: Key) => ({ id, app: undefined, on: undefined });
  const appRow = ({ id }: Key, phone: Key) => ({ id, app: 'legato', on: phone.id });
  const works = (store: RemoteStore, ...keys: Key[]): boolean[] =>
    keys.map(({ id, token }) => store.authenticateDevice(token)?.id === id);

  it('gives the models only, in one write, and over a restart', async () => {
    const disk = await openDisk();
    const phone = await pair(disk.store);
    disk.take();
    const app = await grant(disk.store, phone);
    expect(disk.take()).toEqual(['config.json']);
    expect(app.replaced).toEqual([]);
    for (const store of [disk.store, await disk.reopen()]) {
      expect(rows(store)).toEqual([phoneRow(phone), appRow(app, phone)]);
      expect(store.authenticateDevice(app.token)).toEqual({
        id: app.id,
        name: 'iPhone',
        scope: 'inference',
        mobile: true,
        app: 'legato',
      });
    }
    expect(disk.store.authenticateDevice(phone.token)).not.toHaveProperty('app');
  });

  it('knows only a device with Full control as the phone of an app', async () => {
    const disk = await openDisk();
    const phone = await pair(disk.store);
    const app = await grant(disk.store, phone);
    const engineOnly = await pair(disk.store, { hostId: '1'.repeat(32), scope: 'inference' });
    disk.take();
    for (const id of [app.id, engineOnly.id, 'no such device']) {
      expect(await disk.store.grantApp(id, 'legato', '3'.repeat(32))).toMatchObject({ ok: false, status: 401 });
    }
    expect(await disk.store.grantApp(phone.id, 'legato', PHONE_HOST_ID)).toMatchObject({ ok: false, status: 400 });
    expect(disk.take()).toEqual([]);
  });

  it('gives a key through a phone that paired before the host saved what is a phone, and over a restart', async () => {
    const disk = await openDisk();
    const phone = await pair(disk.store, { mobile: false });
    const app = await grant(disk.store, phone);
    for (const store of [disk.store, await disk.reopen()]) {
      expect(rows(store)).toEqual([phoneRow(phone), appRow(app, phone)]);
      expect(works(store, app)).toEqual([true]);
    }
    const again = await pair(disk.store);
    expect(rows(disk.store)).toEqual([appRow(app, again), phoneRow(again)]);
  });

  it('replaces an older key of the app, and no device that the owner approved', async () => {
    const disk = await openDisk();
    const { store } = disk;
    const phone = await pair(store);
    const otherPhone = await pair(store, { hostId: 'f'.repeat(32) });
    const otherApp = await grant(store, otherPhone, '1'.repeat(32));

    const withPin = await pair(store, { hostId: APP_HOST_ID, scope: 'inference' });
    const first = await grant(store, phone);
    expect(first.replaced).toEqual([withPin.id]);
    const second = await grant(store, phone, '2'.repeat(32));
    expect(second.replaced).toEqual([first.id]);

    // Three devices of the owner say the id that the app will have. A label gives no right to end one of them.
    const computer = await pair(store, { hostId: '3'.repeat(32), scope: 'inference', mobile: false });
    const controller = await pair(store, { hostId: '4'.repeat(32), mobile: false });
    const tablet = await pair(store, { hostId: '5'.repeat(32) });
    for (const device of [computer, controller, tablet]) {
      store.updateDeviceLabels(device.id, { name: null, peerHostId: APP_HOST_ID });
    }
    const third = await grant(store, phone);
    expect(third.replaced).toEqual([second.id]);

    for (const open of [store, await disk.reopen()]) {
      expect(rows(open)).toEqual([
        phoneRow(phone),
        phoneRow(otherPhone),
        appRow(otherApp, otherPhone),
        phoneRow(computer),
        phoneRow(controller),
        phoneRow(tablet),
        appRow(third, phone),
      ]);
      expect(works(open, withPin, first, second)).toEqual([false, false, false]);
      expect(works(open, phone, otherPhone, otherApp, computer, controller, tablet, third)).not.toContain(false);
    }

    // The other way round, a PIN pairing of the app ends its key from the phone.
    const withPinAgain = await pair(store, { hostId: '1'.repeat(32), scope: 'inference' });
    expect(withPinAgain.replaced).toEqual([otherApp.id]);
  });

  it('keeps one key when two requests overlap', async () => {
    const disk = await openDisk();
    const phone = await pair(disk.store);
    const [early, late] = await Promise.all([grant(disk.store, phone), grant(disk.store, phone, '1'.repeat(32))]);
    expect(late.replaced).toEqual([early.id]);
    for (const store of [disk.store, await disk.reopen()]) {
      expect(rows(store)).toEqual([phoneRow(phone), appRow(late, phone)]);
      expect(works(store, early, late)).toEqual([false, true]);
    }
  });

  it('keeps the older key when the write fails', async () => {
    const disk = await openDisk();
    const phone = await pair(disk.store);
    const app = await grant(disk.store, phone);
    disk.failNext('config.json');
    await expect(grant(disk.store, phone, '1'.repeat(32))).rejects.toThrow(WRITE_FAILED);
    for (const store of [disk.store, await disk.reopen()]) {
      expect(rows(store)).toEqual([phoneRow(phone), appRow(app, phone)]);
      expect(works(store, app)).toEqual([true]);
    }
  });

  it('moves the app to the new record of a phone that pairs again, in the same write', async () => {
    const disk = await openDisk();
    const phone = await pair(disk.store);
    const app = await grant(disk.store, phone);
    disk.take();
    const again = await pair(disk.store);
    expect(disk.take()).toEqual(['config.json']);
    expect(again.replaced).toEqual([phone.id]);
    for (const store of [disk.store, await disk.reopen()]) {
      expect(rows(store)).toEqual([appRow(app, again), phoneRow(again)]);
      expect(works(store, phone, app, again)).toEqual([false, true, true]);
    }
    expect((await grant(disk.store, again)).replaced).toEqual([app.id]);
  });

  it('ends the app when the new record of its phone may not have one', async () => {
    for (const now of [{ scope: 'inference' as const }, { mobile: false }]) {
      const disk = await openDisk();
      const other = await pair(disk.store, { hostId: 'f'.repeat(32) });
      const otherApp = await grant(disk.store, other, '1'.repeat(32));
      const phone = await pair(disk.store);
      const app = await grant(disk.store, phone);
      const again = await pair(disk.store, now);
      expect(again.replaced).toEqual([phone.id, app.id]);
      for (const store of [disk.store, await disk.reopen()]) {
        expect(rows(store)).toEqual([phoneRow(other), appRow(otherApp, other), phoneRow(again)]);
        expect(works(store, app, otherApp)).toEqual([false, true]);
      }
    }
  });

  it('ends the apps with their phone: before the write ends, and in the same write', async () => {
    const disk = await openDisk();
    const other = await pair(disk.store, { hostId: 'f'.repeat(32) });
    const otherApp = await grant(disk.store, other, '1'.repeat(32));
    const phone = await pair(disk.store);
    const app = await grant(disk.store, phone);
    expect(disk.store.idsEndedWith(phone.id)).toEqual([phone.id, app.id]);
    disk.take();

    const held = disk.holdNext('config.json');
    const revoking = disk.store.revokeDevice(phone.id);
    expect(works(disk.store, phone, app)).toEqual([false, false]);
    await held.reached;
    // Until the write ends, the page still shows what it revokes.
    expect(rows(disk.store)).toContainEqual(appRow(app, phone));
    held.release();
    expect(await revoking).toBe(true);
    expect(disk.take()).toEqual(['config.json']);
    for (const store of [disk.store, await disk.reopen()]) {
      expect(rows(store)).toEqual([phoneRow(other), appRow(otherApp, other)]);
      expect(works(store, other, otherApp, app)).toEqual([true, true, false]);
    }
  });

  it('shows a phone and its app until their revoke is on disk, and takes both with the next try', async () => {
    const disk = await openDisk();
    const phone = await pair(disk.store);
    const app = await grant(disk.store, phone);
    disk.failNext('config.json');
    await expect(disk.store.revokeDevice(phone.id)).rejects.toThrow(WRITE_FAILED);
    expect(rows(disk.store)).toEqual([phoneRow(phone), appRow(app, phone)]);
    expect(works(disk.store, phone, app)).toEqual([false, false]);
    expect(await disk.store.revokeDevice(phone.id)).toBe(true);
    for (const store of [disk.store, await disk.reopen()]) expect(rows(store)).toEqual([]);
  });

  it('ends an app alone', async () => {
    const disk = await openDisk();
    const phone = await pair(disk.store);
    const app = await grant(disk.store, phone);
    expect(disk.store.idsEndedWith(app.id)).toEqual([app.id]);
    expect(await disk.store.revokeDevice(app.id)).toBe(true);
    for (const store of [disk.store, await disk.reopen()]) {
      expect(rows(store)).toEqual([phoneRow(phone)]);
      expect(works(store, phone, app)).toEqual([true, false]);
    }
  });

  it('gives no key when the phone ends while the key waits for its write, or while it is written', async () => {
    for (const when of ['waiting', 'written'] as const) {
      const disk = await openDisk();
      const phone = await pair(disk.store);
      const held = disk.holdNext('config.json');
      const before = when === 'waiting' ? disk.store.setActivePreference({ mode: 'local', hostId: null }) : null;
      const granting = disk.store.grantApp(phone.id, 'legato', APP_HOST_ID);
      await held.reached;
      const revoking = disk.store.revokeDevice(phone.id);
      held.release();
      await before;
      expect([when, await granting]).toEqual([when, expect.objectContaining({ ok: false, status: 401 })]);
      await revoking;
      for (const store of [disk.store, await disk.reopen()]) expect([when, rows(store)]).toEqual([when, []]);
    }
  });

  it('reads an app only whole, for the models only, and with its phone', async () => {
    const disk = await openDisk();
    const phone = await pair(disk.store);
    const app = await grant(disk.store, phone);
    const path = join(disk.dir, 'config.json');
    const good = JSON.parse(await readFile(path, 'utf8')) as { devices: Array<Record<string, unknown>> };
    const [savedPhone, savedApp] = good.devices;
    const read = async (devices: unknown[]) => {
      await writeFile(path, JSON.stringify({ ...good, devices }));
      const store = await disk.reopen();
      return { rows: rows(store), appWorks: works(store, app)[0] };
    };

    // The phone comes after its app once it paired again.
    expect(await read([savedApp, savedPhone])).toEqual({ rows: [appRow(app, phone), phoneRow(phone)], appWorks: true });
    for (const broken of [
      { app: undefined },
      { on: undefined },
      { app: null },
      { app: 'notes' },
      { on: 7 },
      { on: 'no such device' },
      { on: app.id },
      { scope: 'control' },
    ]) {
      expect(await read([savedPhone, { ...savedApp, ...broken }]), JSON.stringify(broken)).toEqual({
        rows: [phoneRow(phone)],
        appWorks: false,
      });
    }
    expect(await read([savedApp])).toEqual({ rows: [], appWorks: false });
    expect(await read([{ ...savedPhone, scope: 'inference' }, savedApp])).toEqual({
      rows: [phoneRow(phone)],
      appWorks: false,
    });
  });
});
