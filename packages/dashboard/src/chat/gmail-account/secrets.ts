/**
 * Where the Gmail refresh tokens live: the OS secret store through the same `@napi-rs/keyring` as the provider keys,
 * service `mlx-node`, one item per account, `gmail:<address>`. macOS: the login Keychain. Windows: Credential
 * Manager, a generic credential `gmail:<address>.mlx-node` of the signed-in user. Linux: the Secret Service over D-Bus (gnome-keyring, KWallet, KeePassXC),
 * pinned: the binding's default would fall back to the kernel keyring, which forgets the token at reboot. With no
 * Secret Service the entry cannot be made and every call fails. Nothing else in the app stores the token: no file, no
 * log, no reply to the page.
 */

import { randomUUID } from 'node:crypto';

import { KEYCHAIN_SERVICE } from '../providers/secrets.js';

/** The item of the single-account build: read once to end its sign-in, then deleted. */
export const GMAIL_LEGACY_ACCOUNT = 'gmail';
/** The throwaway item a sign-in writes and deletes before the browser opens. */
export const GMAIL_PROBE_ACCOUNT = 'gmail-probe';

/** The platform's store, as a sentence starts with it. */
export function secretStoreName(platform: NodeJS.Platform = process.platform): string {
  if (platform === 'darwin') return 'The macOS Keychain';
  if (platform === 'win32') return 'Windows Credential Manager';
  return 'The system keyring';
}

/** The store item of one account (its lowercased address). */
export function gmailKeychainAccount(email: string): string {
  return `gmail:${email}`;
}

/** `item`: {@link gmailKeychainAccount} of an account, or {@link GMAIL_LEGACY_ACCOUNT}. */
export interface GmailSecretStore {
  get(item: string): Promise<string | null>;
  set(item: string, token: string): Promise<void>;
  delete(item: string): Promise<void>;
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

  private async entry(account: string): Promise<KeyringEntry> {
    this.module ??= import('@napi-rs/keyring') as Promise<KeyringModule>;
    const { AsyncEntry } = await this.module;
    return new AsyncEntry(KEYCHAIN_SERVICE, account, KEYRING_OPTIONS);
  }

  async get(item: string): Promise<string | null> {
    const value = await (await this.entry(item)).getPassword();
    return typeof value === 'string' && value !== '' ? value : null;
  }

  async set(item: string, token: string): Promise<void> {
    await (await this.entry(item)).setPassword(token);
  }

  async delete(item: string): Promise<void> {
    await (await this.entry(item)).deletePassword();
  }

  /** The write path itself: a missing default collection or a locked store fails here, not after Google. */
  async probe(): Promise<void> {
    const entry = await this.entry(GMAIL_PROBE_ACCOUNT);
    await entry.setPassword(randomUUID());
    await entry.deletePassword();
  }
}

/** The refresh tokens in memory: tests and the dev harness. `down`: every call fails, as with no store to talk to. */
export class MemoryGmailSecretStore implements GmailSecretStore {
  readonly items = new Map<string, string>();
  down = false;
  probes = 0;

  get(item: string): Promise<string | null> {
    return this.down ? Promise.reject(new Error('no store')) : Promise.resolve(this.items.get(item) ?? null);
  }

  set(item: string, token: string): Promise<void> {
    if (this.down) return Promise.reject(new Error('no store'));
    this.items.set(item, token);
    return Promise.resolve();
  }

  delete(item: string): Promise<void> {
    if (this.down) return Promise.reject(new Error('no store'));
    this.items.delete(item);
    return Promise.resolve();
  }

  probe(): Promise<void> {
    this.probes += 1;
    return this.down ? Promise.reject(new Error('no store')) : Promise.resolve();
  }
}
