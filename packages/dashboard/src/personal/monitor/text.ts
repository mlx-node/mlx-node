/** Small text work the four kinds of looks share. Everything here gets text of pages: linear scans, no trust. */

import { createHash } from 'node:crypto';

import { normalizeAddress } from '../../chat/web/ledger-file.js';
import { capChars, oneLineField } from '../../chat/web/normalize.js';

/** The most a run gets through `job_data`. */
export const DATA_CHARS = 12_000;

/** How much of the tags of `html` a look reads: more than an honest page needs, and never a time without end. */
export function tagLimit(html: string): number {
  return 10 * html.length;
}

/** 66 bits of SHA-256, short enough for thousands of them in one record. */
export function shortHash(text: string): string {
  return createHash('sha256').update(text).digest('base64url').slice(0, 11);
}

/** One line of at most `max` characters, without control characters. */
export function line(text: string, max: number): string {
  // The cut comes first, so a huge text costs no more than its start.
  const flat = oneLineField(capChars(text, max * 4)).trim();
  return flat.length <= max ? flat : `${capChars(flat, max - 1).trimEnd()}…`;
}

export function quoted(text: string, max: number): string {
  return `“${line(text, max)}”`;
}

/** The rows that fit into `max` characters, and how many did not. A row alone never breaks the limit. */
export function rowsWithin(rows: readonly string[], max: number): string {
  const kept: string[] = [];
  let left = max;
  for (const [i, row] of rows.entries()) {
    const rest = rows.length - i;
    const more = `- and ${rest} more`;
    // The last row needs no room for the line that counts the others.
    if (row.length + 1 + (rest > 1 ? more.length + 1 : 0) > left) {
      kept.push(more);
      break;
    }
    kept.push(row);
    left -= row.length + 1;
  }
  return kept.join('\n');
}

/** What `job_data` gives a run: the change, then what was there before. */
export function changeData(input: { head: string; changed: readonly string[]; before: readonly string[] }): string {
  const head = line(input.head, 300);
  const before = `Before:\n${rowsWithin(input.before, 3_500)}`;
  const changed = `Changed:\n${rowsWithin(input.changed, DATA_CHARS - head.length - before.length - 20)}`;
  return `${head}\n\n${changed}\n\n${before}`;
}

/** The same for a first look, which has nothing to compare with. */
export function firstData(input: { head: string; rows: readonly string[] }): string {
  const head = `${line(input.head, 300)}\n\nFirst look: nothing to compare with.\n\nNow:\n`;
  return head + rowsWithin(input.rows, DATA_CHARS - head.length);
}

/** "“a”, “b” and 3 more". */
export function namesOf(names: readonly string[], shown: number, max = 80): string {
  const first = names.slice(0, shown).map((name) => quoted(name, max));
  const rest = names.length - first.length;
  if (rest > 0) return `${first.join(', ')} and ${rest} more`;
  if (first.length < 2) return first.join('');
  return `${first.slice(0, -1).join(', ')} and ${first.at(-1)}`;
}

/** Search parameters that name the way to a page, not the page. */
const CAMPAIGN = new Set(['fbclid', 'gclid', 'dclid', 'msclkid', 'mc_cid', 'mc_eid', 'igshid', 'yclid']);

/** One key for every spelling of an address: without the scheme, `www.`, the fragment and what campaigns add. */
export function addressKey(address: string): string {
  let url: URL;
  try {
    url = new URL(normalizeAddress(address) ?? address);
  } catch {
    return address;
  }
  const params = [...url.searchParams].filter(([name]) => !CAMPAIGN.has(name) && !name.startsWith('utm_'));
  url.search = new URLSearchParams(params).toString();
  url.searchParams.sort();
  const host = url.host.startsWith('www.') ? url.host.slice(4) : url.host;
  const path = url.pathname.endsWith('/') ? url.pathname.slice(0, -1) : url.pathname;
  return `${host}${path}${url.search}`;
}

/**
 * The remembered state as an object, when it is of this version and of this target. Null reads as a first look: a job
 * whose target changed, a damaged record, a record of another version.
 */
export function readSeen(seen: string | null, version: number, of: string): Record<string, unknown> | null {
  if (seen === null) return null;
  let raw: unknown;
  try {
    raw = JSON.parse(seen);
  } catch {
    return null;
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return null;
  const record = raw as Record<string, unknown>;
  return record.v === version && record.of === of ? record : null;
}

export function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : [];
}
