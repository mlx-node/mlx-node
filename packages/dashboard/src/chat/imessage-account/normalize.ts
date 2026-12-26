/**
 * Normalization helpers for macOS iMessage `chat.db` rows, handles, timestamps, chat GUIDs,
 * date filters, FTS5 queries, and echo deduplication.
 *
 * Pure TypeScript, zero Node imports, zero regular expressions.
 */

/** Milliseconds between Unix epoch (1970-01-01) and Apple Core Data epoch (2001-01-01). */
export const APPLE_EPOCH_MS = 978_307_200_000;

/** Values above this threshold in `message.date` are nanoseconds (macOS 10.13+); smaller values are seconds. */
const NANOSECOND_THRESHOLD = 1_000_000_000_000;

/**
 * Converts an Apple Core Data timestamp (`message.date`, `date_edited`, `date_retracted`) into Unix epoch ms.
 * Handles both modern nanosecond timestamps (macOS 10.13+) and legacy second timestamps.
 */
export function appleDateToUnixMs(raw: number | bigint | null | undefined): number {
  if (raw === null || raw === undefined) return 0;
  if (typeof raw === 'bigint') {
    if (raw === 0n) return 0;
    const abs = raw < 0n ? -raw : raw;
    const deltaMs = abs > BigInt(NANOSECOND_THRESHOLD) ? Number(raw / 1_000_000n) : Number(raw * 1_000n);
    return deltaMs + APPLE_EPOCH_MS;
  }
  if (!Number.isFinite(raw) || raw === 0) return 0;
  const deltaMs = Math.abs(raw) > NANOSECOND_THRESHOLD ? Math.trunc(raw / 1_000_000) : Math.trunc(raw * 1_000);
  return deltaMs + APPLE_EPOCH_MS;
}

/** Converts Unix epoch ms into Apple Core Data nanoseconds. */
export function unixMsToAppleNs(ms: number): bigint {
  if (!Number.isFinite(ms)) return 0n;
  return BigInt(Math.trunc(ms) - APPLE_EPOCH_MS) * 1_000_000n;
}

function isDigit(code: number): boolean {
  return code >= 48 && code <= 57;
}

function isWhitespace(code: number): boolean {
  return code === 32 || code === 9 || code === 10 || code === 13 || code === 0xa0;
}

export interface NormalizedPhone {
  /** E.164 form (`+15551234567`) when enough digits are present, else null. */
  e164: string | null;
  /** Trailing 10 digits when >= 10 digits exist (for US/international fuzzy matching), else null. */
  last10: string | null;
  /** Raw ASCII digits stripped of formatting. */
  digits: string;
}

/**
 * Extracts digits and normalizes phone numbers without regexes.
 * Handles `+1 (555) 123-4567`, `001-555-123-4567`, `(555) 123-4567`, international `+44 20 7946 0958`, etc.
 */
export function normalizePhone(raw: string): NormalizedPhone {
  const trimmed = raw.trim();
  if (trimmed === '' || trimmed.includes('@')) {
    return { e164: null, last10: null, digits: '' };
  }

  let hasPlus = false;
  let digits = '';
  for (let i = 0; i < trimmed.length; i++) {
    const c = trimmed.charCodeAt(i);
    if (c === 43 && digits === '' && !hasPlus) {
      hasPlus = true;
    } else if (isDigit(c)) {
      digits += trimmed[i]!;
    } else if (
      c === 32 ||
      c === 45 || // -
      c === 40 || // (
      c === 41 || // )
      c === 46 || // .
      c === 0xa0 ||
      c === 0x200e ||
      c === 0x200f ||
      c === 0x202a ||
      c === 0x202c
    ) {
      continue;
    } else {
      // Letters or unexpected characters -> not a phone number (e.g. short alphanumeric sender ID)
      return { e164: null, last10: null, digits: '' };
    }
  }

  if (digits.length < 7 || digits.length > 15) {
    return { e164: null, last10: null, digits };
  }

  // Strip international exit prefix `00` when no leading `+`.
  let normalizedDigits = digits;
  if (!hasPlus && normalizedDigits.startsWith('00') && normalizedDigits.length >= 9) {
    normalizedDigits = normalizedDigits.slice(2);
    hasPlus = true;
  }

  let e164: string | null = null;
  if (hasPlus) {
    e164 = `+${normalizedDigits}`;
  } else if (normalizedDigits.length === 10) {
    // Assume NANP (+1) for 10-digit bare numbers (last10 also catches non-NANP local numbers).
    e164 = `+1${normalizedDigits}`;
  } else if (normalizedDigits.length === 11 && normalizedDigits.startsWith('1')) {
    e164 = `+${normalizedDigits}`;
  } else {
    e164 = `+${normalizedDigits}`;
  }

  const last10 = normalizedDigits.length >= 10 ? normalizedDigits.slice(-10) : null;
  return { e164, last10, digits: normalizedDigits };
}

/** Canonical normalized form of a handle (lowercased email or E.164 phone or trimmed string). */
export function normalizeHandle(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed === '') return '';
  if (trimmed.includes('@')) return trimmed.toLowerCase();
  const phone = normalizePhone(trimmed);
  if (phone.e164 !== null) return phone.e164;
  return trimmed.toLowerCase();
}

/**
 * Exact canonical handle equality (`normalizeHandle(a) === normalizeHandle(b)` when both are non-empty).
 * NEVER uses `last10:` suffix matching, so `+44 5551234567` never matches `+1 5551234567`.
 * Use for security boundaries (Remote Control allowlists, Self-chat detection).
 */
export function canonicalHandlesEqual(a: string, b: string): boolean {
  const normA = normalizeHandle(a);
  if (normA === '') return false;
  const normB = normalizeHandle(b);
  if (normB === '') return false;
  return normA === normB;
}

/**
 * Returns all normalized lookup keys for a handle so contact books and `chat.db` match cleanly
 * even across formatting differences (`(555) 123-4567` vs `+15551234567`).
 */
export function handleLookupKeys(raw: string): string[] {
  const trimmed = raw.trim();
  if (trimmed === '') return [];
  const keys = new Set<string>();
  const lower = trimmed.toLowerCase();
  keys.add(lower);

  if (trimmed.includes('@')) {
    return [...keys];
  }

  const phone = normalizePhone(trimmed);
  if (phone.e164 !== null) keys.add(phone.e164);
  if (phone.digits !== '') keys.add(phone.digits);
  if (phone.last10 !== null) keys.add(`last10:${phone.last10}`);
  return [...keys];
}

/** True when two raw handles refer to the same email address or phone number. */
export function handlesMatch(a: string, b: string): boolean {
  const keysA = handleLookupKeys(a);
  if (keysA.length === 0) return false;
  const setB = new Set(handleLookupKeys(b));
  for (const key of keysA) {
    if (setB.has(key)) return true;
  }
  return false;
}

export interface ParsedChatGuid {
  service: string;
  isGroup: boolean;
  identifier: string;
}

/**
 * Parses a macOS `chat.guid` such as:
 * - `iMessage;-;+15551234567` (1:1 iMessage)
 * - `iMessage;+;chat1234567890` (group iMessage)
 * - `SMS;-;+15551234567` (1:1 SMS)
 * - `RCS;-;+15551234567` (1:1 RCS)
 * - `any;-;+15551234567` or `any;+;chat123` (unified macOS 14/15+ GUID)
 */
export function parseChatGuid(guid: string): ParsedChatGuid | null {
  const firstSemi = guid.indexOf(';');
  if (firstSemi <= 0) return null;
  const secondSemi = guid.indexOf(';', firstSemi + 1);
  if (secondSemi !== firstSemi + 2) return null;

  const service = guid.slice(0, firstSemi);
  const sep = guid[firstSemi + 1]!;
  const identifier = guid.slice(secondSemi + 1);
  if ((sep !== '-' && sep !== '+') || identifier === '') return null;
  return { service, isGroup: sep === '+', identifier };
}

export function isChatGuid(value: string): boolean {
  return parseChatGuid(value) !== null;
}

/**
 * Tapback reaction ranges in `message.associated_message_type`:
 * - 2000..2005: classic Tapback add (Loved, Liked, Disliked, Laughed, Emphasized, Questioned)
 * - 2006: custom emoji Tapback add (macOS 15 / iOS 18+)
 * - 2007: sticker Tapback add
 * - 3000..3007: corresponding Tapback removals
 */
export function isTapbackType(associatedMessageType: number | null | undefined): boolean {
  if (associatedMessageType === null || associatedMessageType === undefined) return false;
  return associatedMessageType >= 2000 && associatedMessageType <= 3999;
}

/** Returns true for Tapbacks and group membership/rename system events (`item_type !== 0`). */
export function isNonMessageEvent(row: { itemType: number; associatedMessageType: number }): boolean {
  return row.itemType !== 0 || isTapbackType(row.associatedMessageType);
}

/** Strips the leading `E:` / `P:` prefix macOS writes on `chat.account_login` (e.g. `E:me@icloud.com`, `P:+1555...`). */
export function stripAccountLoginPrefix(accountLogin: string | null | undefined): string | null {
  if (accountLogin === null || accountLogin === undefined) return null;
  const trimmed = accountLogin.trim();
  if (trimmed === '') return null;
  if (
    trimmed.length >= 2 &&
    trimmed[1] === ':' &&
    (trimmed[0] === 'E' || trimmed[0] === 'e' || trimmed[0] === 'P' || trimmed[0] === 'p')
  ) {
    return trimmed.slice(2).trim() || null;
  }
  return trimmed;
}

/** True when a 1:1 chat targets the Mac owner's own iMessage account handle (Self-chat). */
export function isSelfChatCandidate(chat: {
  isGroup: boolean;
  identifier: string;
  accountLogin: string;
  participants: readonly string[];
  ownerHandles?: readonly string[];
}): boolean {
  if (chat.isGroup) return false;
  const owners: string[] = [];
  const rowOwner = stripAccountLoginPrefix(chat.accountLogin);
  if (rowOwner !== null) owners.push(rowOwner);
  if (chat.ownerHandles !== undefined) {
    for (const h of chat.ownerHandles) {
      const stripped = stripAccountLoginPrefix(h);
      if (stripped !== null) owners.push(stripped);
    }
  }
  if (owners.length === 0) return false;
  for (const owner of owners) {
    if (canonicalHandlesEqual(chat.identifier, owner)) return true;
    if (chat.participants.length === 1 && canonicalHandlesEqual(chat.participants[0]!, owner)) return true;
  }
  return false;
}

function parseUnsignedInt(text: string): number | null {
  if (text === '' || text.length > 16) return null;
  for (let i = 0; i < text.length; i++) {
    if (!isDigit(text.charCodeAt(i))) return null;
  }
  const n = Number(text);
  return Number.isSafeInteger(n) ? n : null;
}

/**
 * Parses a date/time filter string or number into Unix epoch ms.
 * Accepts:
 * - Epoch ms (`>= 1e11`) or epoch seconds (`>= 1e9`)
 * - ISO date (`YYYY-MM-DD`) or ISO timestamp (`YYYY-MM-DDTHH:MM:SSZ` / with offset)
 * - Relative shorthand (`30m`, `24h`, `7d`, `2w` relative to `now`)
 */
export function parseDateFilter(raw: string | number | null | undefined, now = Date.now()): number | null {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'number') {
    if (!Number.isFinite(raw) || raw < 0) return null;
    return raw >= 100_000_000_000 ? Math.trunc(raw) : Math.trunc(raw * 1000);
  }
  const trimmed = raw.trim();
  if (trimmed === '') return null;

  // Pure numeric string
  const numeric = parseUnsignedInt(trimmed);
  if (numeric !== null) {
    return numeric >= 100_000_000_000 ? numeric : numeric * 1000;
  }

  // Relative duration: `<digits><m|h|d|w>`
  const unit = trimmed[trimmed.length - 1]!.toLowerCase();
  if (unit === 'm' || unit === 'h' || unit === 'd' || unit === 'w') {
    const qty = parseUnsignedInt(trimmed.slice(0, -1));
    if (qty !== null && qty > 0) {
      const mult = unit === 'm' ? 60_000 : unit === 'h' ? 3_600_000 : unit === 'd' ? 86_400_000 : 7 * 86_400_000;
      return Math.max(0, now - qty * mult);
    }
  }

  // Date-only `YYYY-MM-DD` -> local midnight
  if (
    trimmed.length === 10 &&
    trimmed[4] === '-' &&
    trimmed[7] === '-' &&
    parseUnsignedInt(trimmed.slice(0, 4)) !== null &&
    parseUnsignedInt(trimmed.slice(5, 7)) !== null &&
    parseUnsignedInt(trimmed.slice(8, 10)) !== null
  ) {
    const year = Number(trimmed.slice(0, 4));
    const month = Number(trimmed.slice(5, 7));
    const day = Number(trimmed.slice(8, 10));
    if (month < 1 || month > 12 || day < 1 || day > 31) return null;
    const local = new Date(year, month - 1, day, 0, 0, 0, 0).getTime();
    return Number.isFinite(local) ? local : null;
  }

  // General ISO-8601 timestamp
  const parsed = Date.parse(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : `${n}`;
}

/** Formats Unix epoch ms as `YYYY-MM-DD HH:MM` in the local time zone, or `''` for invalid/zero dates. */
export function formatLocalDateTime(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '';
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return '';
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

/**
 * Escapes arbitrary user/LLM search text into a safe SQLite FTS5 `MATCH` expression without regexes.
 * Quoted phrases stay phrases; bare tokens are individually double-quoted so operators (`OR`, `NOT`,
 * `NEAR`, `*`, `-`, `@`, `+`) never trigger FTS5 syntax errors.
 */
export function buildFtsQuery(raw: string): string | null {
  const tokens: string[] = [];
  let i = 0;
  while (i < raw.length) {
    while (i < raw.length && isWhitespace(raw.charCodeAt(i))) i++;
    if (i >= raw.length) break;

    if (raw[i] === '"') {
      i++;
      let phrase = '';
      while (i < raw.length && raw[i] !== '"') {
        phrase += raw[i]!;
        i++;
      }
      if (i < raw.length && raw[i] === '"') i++;
      const clean = phrase.trim();
      if (clean !== '') {
        tokens.push(`"${clean.split('"').join('""')}"`);
      }
      continue;
    }

    let word = '';
    while (i < raw.length && !isWhitespace(raw.charCodeAt(i)) && raw[i] !== '"') {
      word += raw[i]!;
      i++;
    }
    if (word !== '') {
      tokens.push(`"${word.split('"').join('""')}"`);
    }
  }
  return tokens.length === 0 ? null : tokens.join(' ');
}

/** Normalizes message text for echo-loop comparison (trims and collapses all whitespace runs to single spaces). */
export function normalizeEchoText(text: string): string {
  let out = '';
  let inSpace = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    const code = ch.charCodeAt(0);
    if (isWhitespace(code) || code === 0x2028 || code === 0x2029) {
      if (out !== '') inSpace = true;
    } else {
      if (inSpace) {
        out += ' ';
        inSpace = false;
      }
      out += ch;
    }
  }
  return out;
}
