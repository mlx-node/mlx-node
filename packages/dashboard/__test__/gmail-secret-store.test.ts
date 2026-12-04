/**
 * The Gmail refresh token's store over a stubbed `@napi-rs/keyring`: every entry pins the Linux Secret Service (the
 * binding's default falls back to the kernel keyring, which forgets the token at reboot), the probe writes and deletes
 * its own item, and with no Secret Service (the constructor throws) every call, the probe first, fails.
 */

import { beforeEach, describe, expect, it, vi } from 'vite-plus/test';

const keyring = vi.hoisted(() => ({
  made: [] as { service: string; account: string; options: unknown }[],
  items: new Map<string, string>(),
  noStore: false,
}));

vi.mock('@napi-rs/keyring', () => ({
  AsyncEntry: class {
    private readonly key: string;
    constructor(service: string, account: string, options: unknown) {
      if (keyring.noStore) throw new Error('org.freedesktop.DBus.Error.ServiceUnknown');
      keyring.made.push({ service, account, options });
      this.key = `${service}/${account}`;
    }
    getPassword(): Promise<string | undefined> {
      return Promise.resolve(keyring.items.get(this.key));
    }
    setPassword(password: string): Promise<void> {
      keyring.items.set(this.key, password);
      return Promise.resolve();
    }
    deletePassword(): Promise<boolean> {
      return Promise.resolve(keyring.items.delete(this.key));
    }
  },
}));

const { gmailKeychainAccount, KeyringGmailSecretStore, secretStoreName } =
  await import('../src/chat/gmail-account/secrets.js');
const { sendError } = await import('../src/chat/gmail-account/service.js');

beforeEach(() => {
  keyring.made.length = 0;
  keyring.items.clear();
  keyring.noStore = false;
});

describe('KeyringGmailSecretStore', () => {
  it('pins the Secret Service on every entry and keeps each token under mlx-node / gmail:<address>', async () => {
    const store = new KeyringGmailSecretStore();
    await store.set(gmailKeychainAccount('dana@example.com'), '1//refresh');
    await store.set(gmailKeychainAccount('sam@example.com'), '1//other');
    expect(await store.get('gmail:dana@example.com')).toBe('1//refresh');
    expect([...keyring.items.keys()]).toEqual(['mlx-node/gmail:dana@example.com', 'mlx-node/gmail:sam@example.com']);
    await store.delete('gmail:dana@example.com');
    expect(await store.get('gmail:dana@example.com')).toBeNull();
    expect(await store.get('gmail:sam@example.com')).toBe('1//other');
    expect(keyring.made.every((m) => JSON.stringify(m.options) === '{"linux":{"store":"secret-service"}}')).toBe(true);
  });

  it('probes with its own item and leaves nothing behind', async () => {
    const store = new KeyringGmailSecretStore();
    await store.probe();
    expect(keyring.made.map((m) => m.account)).toEqual(['gmail-probe']);
    expect(keyring.items.size).toBe(0);
  });

  it('fails every call, the probe first, when no Secret Service answers', async () => {
    keyring.noStore = true;
    const store = new KeyringGmailSecretStore();
    await expect(store.probe()).rejects.toThrow();
    await expect(store.get('gmail:dana@example.com')).rejects.toThrow();
    await expect(store.set('gmail:dana@example.com', '1//refresh')).rejects.toThrow();
    expect(keyring.items.size).toBe(0);
  });
});

describe('the store name', () => {
  it('names the platform store, and the refused Send says it', () => {
    expect(secretStoreName('darwin')).toBe('The macOS Keychain');
    expect(secretStoreName('win32')).toBe('Windows Credential Manager');
    expect(secretStoreName('linux')).toBe('The system keyring');
    expect(sendError('keychain-unavailable').message).toBe(`${secretStoreName()} cannot be reached.`);
  });
});
