/**
 * `ROOT/onepassword.json` (0600): the 1Password accounts Portato connects to. Each is the string DesktopAuth gets (a
 * typed account name or an account UUID), the label the row shows and the sign-in address 1Password CLI listed. No
 * secret, no email, no item. A missing or unreadable file reads as no accounts.
 */

import { mkdir, readFile } from 'node:fs/promises';
import { dirname } from 'node:path';

import { writeFileAtomic } from '../chat/paths.js';
import { ONEPASSWORD_ACCOUNTS_MAX, ONEPASSWORD_FIELD_MAX } from './types.js';

export interface StoredAccount {
  id: string;
  label: string;
  url: string | null;
  addedAt: number;
}

/** A name, UUID or label: 1 to 128 characters, no control character, no leading or trailing space. */
export function isAccountText(value: unknown): value is string {
  if (typeof value !== 'string' || value === '' || value.length > ONEPASSWORD_FIELD_MAX) return false;
  if (value.trim() !== value) return false;
  for (const ch of value) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) return false;
  }
  return true;
}

/** A sign-in address as 1Password CLI prints it: a host name of letters, digits, dots and hyphens. */
export function isSignInAddress(value: unknown): value is string {
  if (typeof value !== 'string' || value === '' || value.length > ONEPASSWORD_FIELD_MAX) return false;
  for (const ch of value) {
    const lower = ch.toLowerCase();
    const ok = (lower >= 'a' && lower <= 'z') || (ch >= '0' && ch <= '9') || ch === '.' || ch === '-';
    if (!ok) return false;
  }
  return !value.startsWith('.') && !value.endsWith('.') && !value.startsWith('-');
}

function readAccount(value: unknown): StoredAccount | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const v = value as Record<string, unknown>;
  if (!isAccountText(v.id) || !isAccountText(v.label)) return null;
  if (v.url !== null && !isSignInAddress(v.url)) return null;
  if (typeof v.addedAt !== 'number' || !Number.isFinite(v.addedAt)) return null;
  return { id: v.id, label: v.label, url: v.url, addedAt: v.addedAt };
}

/** Only `version: 1` is read; a bad entry is dropped, a repeated id keeps its first entry. */
export function parseAccounts(text: string): StoredAccount[] {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return [];
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return [];
  const r = raw as Record<string, unknown>;
  if (r.version !== 1 || !Array.isArray(r.accounts)) return [];
  const out: StoredAccount[] = [];
  for (const entry of r.accounts) {
    const account = readAccount(entry);
    if (account === null || out.some((kept) => kept.id === account.id)) continue;
    out.push(account);
    if (out.length === ONEPASSWORD_ACCOUNTS_MAX) break;
  }
  return out;
}

export function serializeAccounts(accounts: readonly StoredAccount[]): string {
  return `${JSON.stringify({ version: 1, accounts })}\n`;
}

/** The file, read once and written whole; each change reads, edits and writes before the next starts. */
export class AccountStore {
  readonly #path: string;
  #accounts: StoredAccount[] | null = null;
  #loading: Promise<StoredAccount[]> | null = null;
  #changes: Promise<unknown> = Promise.resolve();

  constructor(path: string) {
    this.#path = path;
  }

  async list(): Promise<StoredAccount[]> {
    if (this.#accounts !== null) return [...this.#accounts];
    this.#loading ??= readFile(this.#path, 'utf8').then(parseAccounts, () => []);
    const loaded = await this.#loading;
    this.#accounts ??= loaded;
    return [...this.#accounts];
  }

  /** Adds `account`, or replaces the entry with its id keeping where it stood and when it was added. False when full. */
  put(account: StoredAccount): Promise<boolean> {
    return this.#change((accounts) => {
      const at = accounts.findIndex((kept) => kept.id === account.id);
      if (at >= 0) accounts[at] = { ...account, addedAt: accounts[at]?.addedAt ?? account.addedAt };
      else if (accounts.length >= ONEPASSWORD_ACCOUNTS_MAX) return null;
      else accounts.push(account);
      return accounts;
    });
  }

  /** False when no account has that id. */
  remove(id: string): Promise<boolean> {
    return this.#change((accounts) => {
      const kept = accounts.filter((account) => account.id !== id);
      return kept.length === accounts.length ? null : kept;
    });
  }

  /** Runs `edit` on the list after every earlier change; null from it means no change. */
  #change(edit: (accounts: StoredAccount[]) => StoredAccount[] | null): Promise<boolean> {
    const run = this.#changes.then(async () => {
      const next = edit(await this.list());
      if (next === null) return false;
      await mkdir(dirname(this.#path), { recursive: true, mode: 0o700 });
      await writeFileAtomic(this.#path, serializeAccounts(next));
      this.#accounts = next;
      return true;
    });
    this.#changes = run.catch(() => {});
    return run;
  }
}
