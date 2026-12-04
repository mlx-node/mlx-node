/**
 * Where the Gmail refresh token lives: the OS secret store through the same `@napi-rs/keyring` as the provider keys,
 * service `mlx-node`, account `gmail`. macOS: the login Keychain. Windows: Credential Manager, a generic credential
 * `gmail.mlx-node` of the signed-in user. Linux: the Secret Service over D-Bus (gnome-keyring, KWallet, KeePassXC),
 * pinned: the binding's default would fall back to the kernel keyring, which forgets the token at reboot. With no
 * Secret Service the entry cannot be made and every call fails. Nothing else in the app stores the token: no file, no
 * log, no reply to the page.
 */

import { randomUUID } from 'node:crypto';

import { KEYCHAIN_SERVICE } from '../providers/secrets.js';

export const GMAIL_KEYCHAIN_ACCOUNT = 'gmail';
/** The throwaway item a sign-in writes and deletes before the browser opens. */
export const GMAIL_PROBE_ACCOUNT = 'gmail-probe';

/** The platform's store, as a sentence starts with it. */
export function secretStoreName(platform: NodeJS.Platform = process.platform): string {
  if (platform === 'darwin') return 'The macOS Keychain';
  if (platform === 'win32') return 'Windows Credential Manager';
  return 'The system keyring';
}

export interface GmailSecretStore {
  get(): Promise<string | null>;
  set(token: string): Promise<void>;
  delete(): Promise<void>;
  /** Resolves when the store takes a write and a delete now; a sign-in asks before it opens the browser. */
  probe(): Promise<void>;
}

interface KeyringEntry {
  getPassword(): Promise<string | undefined | null>;
  setPassword(password: string): Promise<void>;
  deletePassword(): Promise<boolean>;
}

interface KeyringOptions {
  linux: { store: 'secret-service' };
}

type KeyringModule = {
  AsyncEntry: new (service: string, account: string, options: KeyringOptions) => KeyringEntry;
};

/** Ignored off Linux. On Linux the constructor throws when no Secret Service answers on the session bus. */
export const KEYRING_OPTIONS: KeyringOptions = { linux: { store: 'secret-service' } };

/** The store's item, loaded on first use: a load failure, or no store to talk to, is a failed call. */
export class KeyringGmailSecretStore implements GmailSecretStore {
  private module: Promise<KeyringModule> | null = null;

  private async entry(account = GMAIL_KEYCHAIN_ACCOUNT): Promise<KeyringEntry> {
    this.module ??= import('@napi-rs/keyring') as Promise<KeyringModule>;
    const { AsyncEntry } = await this.module;
    return new AsyncEntry(KEYCHAIN_SERVICE, account, KEYRING_OPTIONS);
  }

  async get(): Promise<string | null> {
    const value = await (await this.entry()).getPassword();
    return typeof value === 'string' && value !== '' ? value : null;
  }

  async set(token: string): Promise<void> {
    await (await this.entry()).setPassword(token);
  }

  async delete(): Promise<void> {
    await (await this.entry()).deletePassword();
  }

  /** The write path itself: a missing default collection or a locked store fails here, not after Google. */
  async probe(): Promise<void> {
    const entry = await this.entry(GMAIL_PROBE_ACCOUNT);
    await entry.setPassword(randomUUID());
    await entry.deletePassword();
  }
}

/** The refresh token in memory: tests and the dev harness. `down`: every call fails, as with no store to talk to. */
export class MemoryGmailSecretStore implements GmailSecretStore {
  value: string | null = null;
  down = false;
  probes = 0;

  get(): Promise<string | null> {
    return this.down ? Promise.reject(new Error('no store')) : Promise.resolve(this.value);
  }

  set(token: string): Promise<void> {
    if (this.down) return Promise.reject(new Error('no store'));
    this.value = token;
    return Promise.resolve();
  }

  delete(): Promise<void> {
    if (this.down) return Promise.reject(new Error('no store'));
    this.value = null;
    return Promise.resolve();
  }

  probe(): Promise<void> {
    this.probes += 1;
    return this.down ? Promise.reject(new Error('no store')) : Promise.resolve();
  }
}
