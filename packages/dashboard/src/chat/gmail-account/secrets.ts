/**
 * Where the Gmail refresh token lives: the macOS Keychain, service `mlx-node`, account `gmail`, through the same
 * `@napi-rs/keyring` as the provider keys. Nothing else in the app stores it: no file, no log, no reply to the page.
 */

import { KEYCHAIN_SERVICE } from '../providers/secrets.js';

export const GMAIL_KEYCHAIN_ACCOUNT = 'gmail';

export interface GmailSecretStore {
  get(): Promise<string | null>;
  set(token: string): Promise<void>;
  delete(): Promise<void>;
}

interface KeyringEntry {
  getPassword(): Promise<string | undefined | null>;
  setPassword(password: string): Promise<void>;
  deletePassword(): Promise<boolean>;
}

type KeyringModule = { AsyncEntry: new (service: string, account: string) => KeyringEntry };

/** The Keychain item, loaded on first use: a load failure is a failed call. */
export class KeyringGmailSecretStore implements GmailSecretStore {
  private module: Promise<KeyringModule> | null = null;

  private async entry(): Promise<KeyringEntry> {
    this.module ??= import('@napi-rs/keyring') as Promise<KeyringModule>;
    const { AsyncEntry } = await this.module;
    return new AsyncEntry(KEYCHAIN_SERVICE, GMAIL_KEYCHAIN_ACCOUNT);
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
}

/** The refresh token in memory: tests and the dev harness. */
export class MemoryGmailSecretStore implements GmailSecretStore {
  value: string | null = null;

  get(): Promise<string | null> {
    return Promise.resolve(this.value);
  }

  set(token: string): Promise<void> {
    this.value = token;
    return Promise.resolve();
  }

  delete(): Promise<void> {
    this.value = null;
    return Promise.resolve();
  }
}
