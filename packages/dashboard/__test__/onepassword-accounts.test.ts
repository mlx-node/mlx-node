/**
 * The 1Password account list (`src/onepassword/accounts.ts`): the field checks, the file read with bad entries
 * dropped, and the store writing `onepassword.json` whole, 0600, in call order. A temp folder; no 1Password.
 */

import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import {
  AccountStore,
  isAccountText,
  isSignInAddress,
  parseAccounts,
  serializeAccounts,
  type StoredAccount,
} from '../src/onepassword/accounts.js';
import { ONEPASSWORD_ACCOUNTS_MAX } from '../src/onepassword/types.js';

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function storePath(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-onepassword-'));
  dirs.push(dir);
  return join(dir, 'chat', 'onepassword.json');
}

const account = (id: string, extra: Partial<StoredAccount> = {}): StoredAccount => ({
  id,
  label: id,
  url: null,
  addedAt: 1,
  ...extra,
});

describe('field checks', () => {
  it('takes a name or UUID of printable text with no edge spaces', () => {
    expect(isAccountText('Personal')).toBe(true);
    expect(isAccountText('My Team')).toBe(true);
    for (const bad of ['', ' Personal', 'Personal ', 'a\nb', 'x'.repeat(129), 3, null]) {
      expect(isAccountText(bad)).toBe(false);
    }
  });

  it('takes a host name as a sign-in address', () => {
    expect(isSignInAddress('my.1password.com')).toBe(true);
    expect(isSignInAddress('team-x.1password.eu')).toBe(true);
    for (const bad of ['', 'https://my.1password.com', 'my.1password.com/', '.x.com', 'x.com.', '-x.com', 'a b']) {
      expect(isSignInAddress(bad)).toBe(false);
    }
  });
});

describe('parseAccounts', () => {
  it('reads version 1 and drops bad and repeated entries', () => {
    const text = JSON.stringify({
      version: 1,
      accounts: [
        account('Personal', { addedAt: 5 }),
        { id: 'NoTime', label: 'NoTime', url: null },
        { id: 'Bad url', label: 'x', url: 'https://x', addedAt: 1 },
        account('Personal', { addedAt: 9 }),
        account('ABCDEF', { label: 'my.1password.com', url: 'my.1password.com' }),
      ],
    });
    expect(parseAccounts(text)).toEqual([
      account('Personal', { addedAt: 5 }),
      account('ABCDEF', { label: 'my.1password.com', url: 'my.1password.com' }),
    ]);
  });

  it('reads anything else as no accounts', () => {
    for (const text of ['', '{', 'null', '[]', '{"version":2,"accounts":[]}', '{"version":1}']) {
      expect(parseAccounts(text)).toEqual([]);
    }
  });

  it('keeps at most the limit', () => {
    const many = Array.from({ length: ONEPASSWORD_ACCOUNTS_MAX + 3 }, (_, i) => account(`A${i}`));
    expect(parseAccounts(serializeAccounts(many))).toHaveLength(ONEPASSWORD_ACCOUNTS_MAX);
  });
});

describe('AccountStore', () => {
  it('reads a missing file as empty, writes 0600, and keeps order and the added time on replace', async () => {
    const path = storePath();
    const store = new AccountStore(path);
    expect(await store.list()).toEqual([]);
    expect(await store.put(account('Personal'))).toBe(true);
    expect(await store.put(account('Work'))).toBe(true);
    expect(await store.put(account('Personal', { label: 'Home', addedAt: 99 }))).toBe(true);
    expect((await store.list()).map((a) => [a.label, a.addedAt])).toEqual([
      ['Home', 1],
      ['Work', 1],
    ]);
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(parseAccounts(readFileSync(path, 'utf8'))).toEqual(await store.list());
    expect(await new AccountStore(path).list()).toEqual(await store.list());
  });

  it('refuses one past the limit and removes by id', async () => {
    const store = new AccountStore(storePath());
    for (let i = 0; i < ONEPASSWORD_ACCOUNTS_MAX; i += 1) expect(await store.put(account(`A${i}`))).toBe(true);
    expect(await store.put(account('One more'))).toBe(false);
    expect(await store.remove('A0')).toBe(true);
    expect(await store.remove('A0')).toBe(false);
    expect(await store.put(account('One more'))).toBe(true);
  });

  it('writes in call order when calls overlap', async () => {
    const path = storePath();
    const store = new AccountStore(path);
    await Promise.all([store.put(account('A')), store.put(account('B')), store.remove('A'), store.put(account('C'))]);
    expect(parseAccounts(readFileSync(path, 'utf8')).map((a) => a.id)).toEqual(['B', 'C']);
  });

  it('reads a damaged file as empty and replaces it on the next write', async () => {
    const path = storePath();
    const store0 = new AccountStore(path);
    await store0.put(account('Seed'));
    writeFileSync(path, '{not json');
    const store = new AccountStore(path);
    expect(await store.list()).toEqual([]);
    await store.put(account('Fresh'));
    expect(parseAccounts(readFileSync(path, 'utf8')).map((a) => a.id)).toEqual(['Fresh']);
  });
});
