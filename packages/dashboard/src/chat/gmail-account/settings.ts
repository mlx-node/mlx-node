/**
 * `ROOT/gmail.json` (0600): the one setting for all accounts ("Ask before web search") and, per account, its address,
 * granted scopes, last check, switches and state. No token and no part of one. A missing or unreadable file reads as
 * the defaults. A file of the single-account build (version 1) reads as {@link parseGmailSettings}'s `legacy`: the
 * service then ends that sign-in and starts empty.
 */

import { readFile } from 'node:fs/promises';

import { writeFileAtomic } from '../paths.js';
import { GMAIL_ACCOUNTS_MAX } from './types.js';

export interface GmailAccountSettings {
  /** The account id: the address Gmail's profile gave, lowercased. */
  email: string;
  scopes: string[];
  checkedAt: number | null;
  useInChat: boolean;
  useInWork: boolean;
  /** It stays through an end of access: signing in again must not turn Personal on when the user had it off. */
  useInPersonal: boolean;
  /** Google ended this account's sign-in; cleared by signing in again or by Disconnect. */
  ended: boolean;
  /**
   * Disconnected, but the grant may still be live: Google has not confirmed the revoke, or the refresh token is still
   * in the secret store. Such an entry is not an account any more: it is only the cleanup still to do.
   */
  cleanup: boolean;
  /** Epoch ms. */
  addedAt: number;
}

export interface GmailSettings {
  version: 2;
  /**
   * Chat: a web call of a conversation that read mail waits for the user. On by default; the first account added, the
   * last one disconnected and the end of access of the last connected one set it on again. Only the person turns it
   * off (the switch, or Always allow on a web card).
   */
  askBeforeWeb: boolean;
  /** Accounts and pending cleanups, in add order, one entry per address. */
  accounts: GmailAccountSettings[];
}

export function defaultGmailSettings(): GmailSettings {
  return { version: 2, askBeforeWeb: true, accounts: [] };
}

const EMAIL_MAX = 320;
const SCOPE_MAX = 200;
const SCOPES_MAX = 20;
/** Accounts, and as many cleanups again: an Add waits for every cleanup, so a file never holds more. */
const ENTRIES_MAX = GMAIL_ACCOUNTS_MAX * 2;

/** An address as Gmail's profile gives it: printable ASCII without spaces, one `@`. */
export function isEmailText(value: unknown): value is string {
  if (typeof value !== 'string' || value.length < 3 || value.length > EMAIL_MAX) return false;
  let at = 0;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f || c === 0x3c || c === 0x3e || c === 0x22 || c === 0x2c) return false;
    if (c === 0x40) at += 1;
  }
  return at === 1 && !value.startsWith('@') && !value.endsWith('@');
}

/** The account id of an address as a person, the model or Google wrote it; null when it is not one. */
export function accountId(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const id = value.trim().toLowerCase();
  return isEmailText(id) ? id : null;
}

/** An entry that holds an account (not only a cleanup). */
export function isAccount(entry: GmailAccountSettings): boolean {
  return !entry.cleanup;
}

function readAccount(value: unknown): GmailAccountSettings | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const r = value as Record<string, unknown>;
  const email = accountId(r.email);
  if (email === null) return null;
  const scopes: string[] = [];
  if (Array.isArray(r.scopes)) {
    for (const scope of r.scopes.slice(0, SCOPES_MAX)) {
      if (typeof scope === 'string' && scope !== '' && scope.length <= SCOPE_MAX && !scopes.includes(scope)) {
        scopes.push(scope);
      }
    }
  }
  const cleanup = r.cleanup === true;
  const ended = !cleanup && r.ended === true;
  const on = !cleanup && !ended;
  return {
    email,
    scopes,
    checkedAt: typeof r.checkedAt === 'number' && Number.isFinite(r.checkedAt) ? r.checkedAt : null,
    useInChat: on && r.useInChat === true,
    useInWork: on && r.useInWork === true,
    useInPersonal: !cleanup && r.useInPersonal === true,
    ended,
    cleanup,
    addedAt: typeof r.addedAt === 'number' && Number.isFinite(r.addedAt) && r.addedAt >= 0 ? r.addedAt : 0,
  };
}

/**
 * Only the known fields with known values survive; anything else is dropped, and so is a second entry of one address
 * or an account past {@link GMAIL_ACCOUNTS_MAX}. `legacy`: the file is the single-account build's.
 */
export function parseGmailSettings(text: string): { settings: GmailSettings; legacy: boolean } {
  const empty = { settings: defaultGmailSettings(), legacy: false };
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return empty;
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return empty;
  const r = raw as Record<string, unknown>;
  if (r.version === 1) return { settings: defaultGmailSettings(), legacy: true };
  if (r.version !== 2) return empty;
  const s = defaultGmailSettings();
  s.askBeforeWeb = r.askBeforeWeb !== false;
  let held = 0;
  if (Array.isArray(r.accounts)) {
    for (const value of r.accounts.slice(0, ENTRIES_MAX)) {
      const entry = readAccount(value);
      if (entry === null || s.accounts.some((a) => a.email === entry.email)) continue;
      if (isAccount(entry)) {
        if (held >= GMAIL_ACCOUNTS_MAX) continue;
        held += 1;
      }
      s.accounts.push(entry);
    }
  }
  return { settings: s, legacy: false };
}

export async function readGmailSettings(path: string): Promise<{ settings: GmailSettings; legacy: boolean }> {
  try {
    return parseGmailSettings(await readFile(path, 'utf8'));
  } catch {
    return { settings: defaultGmailSettings(), legacy: false };
  }
}

export async function writeGmailSettings(path: string, settings: GmailSettings): Promise<void> {
  const clean: GmailSettings = {
    version: 2,
    askBeforeWeb: settings.askBeforeWeb,
    accounts: settings.accounts.map((a) => ({
      email: a.email,
      scopes: [...a.scopes],
      checkedAt: a.checkedAt,
      useInChat: a.useInChat,
      useInWork: a.useInWork,
      useInPersonal: a.useInPersonal,
      ended: a.ended,
      cleanup: a.cleanup,
      addedAt: a.addedAt,
    })),
  };
  await writeFileAtomic(path, `${JSON.stringify(clean)}\n`);
}
