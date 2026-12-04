/**
 * `ROOT/gmail.json` (0600): whether Gmail is connected, the account email, the granted scopes, the last check and the
 * switches. No token and no part of one. A missing or unreadable file reads as the defaults.
 */

import { readFile } from 'node:fs/promises';

import { writeFileAtomic } from '../paths.js';

export interface GmailSettings {
  version: 1;
  connected: boolean;
  /** Google ended the sign-in while connected; cleared by the next Connect or by Disconnect. */
  ended: boolean;
  email: string | null;
  scopes: string[];
  checkedAt: number | null;
  useInChat: boolean;
  useInWork: boolean;
  /**
   * Chat: a web call of a conversation that read mail waits for the user. On by default; Connect, Disconnect and the
   * end of access set it on again. Only the person turns it off (the switch, or Always allow on a web card).
   */
  askBeforeWeb: boolean;
  /**
   * Disconnected, but the grant may still be live: Google has not confirmed the revoke, or the refresh token is still
   * in the secret store. Never set while connected.
   */
  cleanup: boolean;
}

export function defaultGmailSettings(): GmailSettings {
  return {
    version: 1,
    connected: false,
    ended: false,
    email: null,
    scopes: [],
    checkedAt: null,
    useInChat: false,
    useInWork: false,
    askBeforeWeb: true,
    cleanup: false,
  };
}

const EMAIL_MAX = 320;
const SCOPE_MAX = 200;
const SCOPES_MAX = 20;

/** An address as Gmail's profile gives it: printable ASCII without spaces, one `@`. */
export function isEmailText(value: unknown): value is string {
  if (typeof value !== 'string' || value.length < 3 || value.length > EMAIL_MAX) return false;
  let at = 0;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f || c === 0x3c || c === 0x3e || c === 0x22) return false;
    if (c === 0x40) at += 1;
  }
  return at === 1 && !value.startsWith('@') && !value.endsWith('@');
}

/** Only the known fields with known values survive; anything else is dropped. */
export function parseGmailSettings(text: string): GmailSettings {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return defaultGmailSettings();
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return defaultGmailSettings();
  const r = raw as Record<string, unknown>;
  if (r.version !== 1) return defaultGmailSettings();
  const s = defaultGmailSettings();
  s.connected = r.connected === true;
  s.ended = !s.connected && r.ended === true;
  s.email = isEmailText(r.email) ? r.email : null;
  if (Array.isArray(r.scopes)) {
    for (const scope of r.scopes.slice(0, SCOPES_MAX)) {
      if (typeof scope === 'string' && scope !== '' && scope.length <= SCOPE_MAX && !s.scopes.includes(scope)) {
        s.scopes.push(scope);
      }
    }
  }
  s.checkedAt = typeof r.checkedAt === 'number' && Number.isFinite(r.checkedAt) ? r.checkedAt : null;
  s.useInChat = s.connected && r.useInChat === true;
  s.useInWork = s.connected && r.useInWork === true;
  s.askBeforeWeb = r.askBeforeWeb !== false;
  s.cleanup = !s.connected && r.cleanup === true;
  return s;
}

export async function readGmailSettings(path: string): Promise<GmailSettings> {
  try {
    return parseGmailSettings(await readFile(path, 'utf8'));
  } catch {
    return defaultGmailSettings();
  }
}

export async function writeGmailSettings(path: string, settings: GmailSettings): Promise<void> {
  const clean: GmailSettings = {
    version: 1,
    connected: settings.connected,
    ended: settings.ended,
    email: settings.email,
    scopes: [...settings.scopes],
    checkedAt: settings.checkedAt,
    useInChat: settings.useInChat,
    useInWork: settings.useInWork,
    askBeforeWeb: settings.askBeforeWeb,
    cleanup: settings.cleanup,
  };
  await writeFileAtomic(path, `${JSON.stringify(clean)}\n`);
}
